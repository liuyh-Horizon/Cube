"""Cube activation, value, and input quantization layers.

The forward pass uses floating-point tensors containing integer values. An
exported MultiThresholds module compares integer-valued inputs with frozen
integer thresholds; it does not depend on BatchNorm or floating-point math.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .int_quant import _fake_quant_activ_int_ste


_BN_TYPES = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)
_ACTIVATIONS = {
    "relu": nn.ReLU,
    "sigmoid": nn.Sigmoid,
    "tanh": nn.Tanh,
    "silu": nn.SiLU,
    "gelu": nn.GELU,
}
_INPUT_MIN = -(2 ** 31 - 1)
_INPUT_MAX = 2 ** 31 - 1


def _bn_dim_from_module(bn: nn.Module) -> int:
    for dim, cls in enumerate(_BN_TYPES, start=1):
        if isinstance(bn, cls):
            return dim
    raise TypeError("bn must be BatchNorm1d, BatchNorm2d, or BatchNorm3d.")


def _output_levels(bits: int, is_signed: bool, device: torch.device) -> torch.Tensor:
    if bits == 1:
        return torch.tensor([-1, 1], dtype=torch.int64, device=device)
    if bits == 2:
        return torch.tensor([-1, 0, 1], dtype=torch.int64, device=device)
    qmin = -(2 ** (bits - 1)) if is_signed else 0
    qmax = 2 ** (bits - 1) - 1 if is_signed else 2 ** bits - 1
    return torch.arange(qmin, qmax + 1, dtype=torch.int64, device=device)


class MultiThresholds(nn.Module):
    """Frozen integer comparison layer for a symmetric int32 input domain.

    Thresholds are [C, K] for per-channel BN or [K] for a shared value layer.
    Each output level after the first has one threshold. Always/never flags
    represent comparisons with no transition in [-2**31+1, 2**31-1],
    without thresholds outside int32. use_negative negates inputs per channel.
    """

    def __init__(
        self,
        thresholds: torch.Tensor,
        levels: torch.Tensor,
        use_negative: torch.Tensor,
        always_mask: torch.Tensor,
        never_mask: torch.Tensor,
    ):
        super().__init__()
        if thresholds.ndim not in (1, 2):
            raise ValueError("thresholds must have shape [K] or [C, K].")
        if levels.ndim != 1 or levels.numel() != thresholds.shape[-1] + 1:
            raise ValueError("levels must contain exactly one more value than thresholds.")
        expected_channels = thresholds.shape[0] if thresholds.ndim == 2 else 1
        if use_negative.numel() != expected_channels:
            raise ValueError("use_negative must contain one flag per channel.")
        if always_mask.shape != thresholds.shape or never_mask.shape != thresholds.shape:
            raise ValueError("always_mask and never_mask must match thresholds.")
        if (always_mask & never_mask).any():
            raise ValueError("A comparison cannot be both always and never true.")
        if ((thresholds < _INPUT_MIN) | (thresholds > _INPUT_MAX)).any():
            raise ValueError("All thresholds must fit the symmetric int32 input domain.")
        if not (thresholds[..., 1:] >= thresholds[..., :-1]).all():
            raise ValueError("Thresholds must be nondecreasing.")

        self.register_buffer("thresholds", thresholds.detach().to(torch.int32).contiguous().clone())
        self.register_buffer("levels", levels.detach().to(torch.int64).clone())
        self.register_buffer("use_negative", use_negative.detach().to(torch.bool).reshape(-1).clone())
        self.register_buffer("always_mask", always_mask.detach().to(torch.bool).clone())
        self.register_buffer("never_mask", never_mask.detach().to(torch.bool).clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.is_complex():
            raise TypeError("MultiThresholds does not accept complex inputs.")
        if torch.is_floating_point(x):
            # Ordinary Cube layers compute in floating dtype but carry integers.
            if not torch.isfinite(x).all() or not torch.eq(x, torch.round(x)).all():
                raise ValueError("MultiThresholds requires integer-valued inputs.")
            range_values = x.to(torch.float64)
        elif x.dtype == torch.uint64:
            range_values = x.to(torch.float64)
        else:
            range_values = x.to(torch.int64)
        if not ((range_values >= _INPUT_MIN) & (range_values <= _INPUT_MAX)).all():
            raise ValueError("Input is outside the symmetric int32 range.")
        values = x.to(torch.int32)
        k = self.thresholds.shape[-1]
        if self.thresholds.ndim == 2:
            if values.ndim < 2 or values.shape[1] != self.thresholds.shape[0]:
                raise ValueError("Expected an input with matching channels at dimension 1.")
            trailing = (1,) * (values.ndim - 2)
            negative = self.use_negative.reshape(1, -1, *trailing)
            values = torch.where(negative, -values, values)
            channel_first = values.movedim(1, 0)
            flat = channel_first.reshape(self.thresholds.shape[0], -1).contiguous()
            counts = torch.searchsorted(self.thresholds, flat, side="right")
            max_count = k - self.never_mask.sum(dim=-1, keepdim=True)
            counts = torch.minimum(counts, max_count)
            counts = counts.reshape(channel_first.shape).movedim(0, 1)
        else:
            values = torch.where(self.use_negative[0], -values, values)
            counts = torch.searchsorted(self.thresholds, values.reshape(-1).contiguous(), side="right")
            counts = torch.minimum(counts, k - self.never_mask.sum())
            counts = counts.reshape(values.shape)

        output = self.levels[counts]
        return output.to(dtype=x.dtype if torch.is_floating_point(x) else torch.float32)


class CubeQuant_INT(nn.Module):
    """Shared integer-valued simulation for activation, value, and input roles.

    With role='activation', supply a BN or both input_channels and input_dim.
    A supplied BN uses ReLU by default. When BN and func are both omitted,
    use CubeValueQuant or CubeInputQuant instead.
    """

    def __init__(
        self,
        output_bits: int,
        *,
        role: str,
        bn: nn.Module | None = None,
        func: str | None = None,
        input_channels: int | None = None,
        input_dim: int | None = None,
        ste_mode: str = "identity",
        ste_beta: float = 2.0,
        ternary_threshold: float = 0.5,
    ):
        super().__init__()
        if role not in ("activation", "value", "input"):
            raise ValueError("role must be activation, value, or input.")
        if not isinstance(output_bits, int) or not 1 <= output_bits <= 8:
            raise ValueError("output_bits must be an integer from 1 to 8.")
        if ternary_threshold <= 0:
            raise ValueError("ternary_threshold must be positive.")
        if ste_mode not in ("identity", "hardtanh", "tanh"):
            raise ValueError("ste_mode must be identity, hardtanh, or tanh.")
        if output_bits >= 3 and ste_mode != "identity":
            raise ValueError("3-8 bit quantization supports only ste_mode='identity'.")
        if role == "activation":
            if bn is None and func is None:
                raise ValueError("CubeActivQuant requires a BN or a func name.")
            if func is not None and not isinstance(func, str):
                raise TypeError("func must be a supported activation name.")
            func = "relu" if func is None else func.lower()
            if func not in _ACTIVATIONS:
                raise ValueError(f"Unsupported activation function: {func!r}.")
            if bn is not None and not isinstance(bn, _BN_TYPES):
                raise TypeError("bn must be BatchNorm1d, BatchNorm2d, or BatchNorm3d.")
            if bn is not None:
                bn_dim = _bn_dim_from_module(bn)
                if input_channels is not None and bn.num_features != input_channels:
                    raise ValueError("input_channels does not match the supplied BN.")
                if input_dim is not None and input_dim != bn_dim:
                    raise ValueError("input_dim does not match the supplied BN.")
                input_channels = bn.num_features
                input_dim = bn_dim
            elif input_channels is None or input_dim is None:
                raise ValueError("Without bn, provide both input_channels and input_dim.")
            if input_dim is not None and input_dim not in (1, 2, 3):
                raise ValueError("input_dim must be 1, 2, or 3.")
            if input_channels is not None and input_channels <= 0:
                raise ValueError("input_channels must be positive.")
        else:
            if bn is not None or func is not None:
                raise ValueError("Value and input quantization do not accept BN or func.")
            if input_channels is not None or input_dim is not None:
                raise ValueError("Value and input quantization do not need BN dimensions.")

        self.output_bits = output_bits
        self.role = role
        self.func = func
        self.input_channels = input_channels
        self.input_dim = input_dim
        self.bn = bn
        self.activ = _ACTIVATIONS[func]() if role == "activation" else None
        self.ste_mode = ste_mode
        self.ste_beta = ste_beta
        self.ternary_threshold = ternary_threshold

        if role == "activation" and bn is None and input_channels is not None and input_dim is not None:
            self.bn = _BN_TYPES[input_dim - 1](input_channels)

        self.scale = nn.Parameter(torch.tensor(1.0))
        self.bias = nn.Parameter(torch.tensor(0.0))
        self.register_buffer("_initialized", torch.tensor(False, dtype=torch.bool))
        initial_signed = output_bits <= 2 or func not in ("relu", "sigmoid")
        self.register_buffer("_signed", torch.tensor(initial_signed, dtype=torch.bool))

    @property
    def is_signed(self) -> bool:
        return bool(self._signed.item())

    @torch.no_grad()
    def _initialize_affine(self, values: torch.Tensor, raw_input: torch.Tensor) -> None:
        if values.numel() == 0:
            raise ValueError("Cannot initialize quantization from an empty batch.")
        if not torch.isfinite(values).all():
            raise ValueError("Cannot initialize quantization from nonfinite values.")
        if self.role != "activation" and self.output_bits >= 3:
            self._signed.fill_(bool((raw_input.detach() < 0).any().item()))

        low = values.detach().amin().item()
        high = values.detach().amax().item()
        if high == low:
            gain, offset = 1.0, -low
        elif self.output_bits == 1:
            gain = 2.0 / (high - low)
            offset = -gain * ((high + low) / 2.0)
        elif self.output_bits == 2:
            gain = 4.0 * self.ternary_threshold / (high - low)
            offset = -gain * ((high + low) / 2.0)
        else:
            qmin = -(2 ** (self.output_bits - 1)) if self.is_signed else 0
            qmax = 2 ** (self.output_bits - 1) - 1 if self.is_signed else 2 ** self.output_bits - 1
            gain = (qmax - qmin) / (high - low)
            offset = qmin - gain * low

        self.scale.fill_(gain)
        self.bias.fill_(offset)
        self._initialized.fill_(True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.role == "activation":
            values = self.activ(self.bn(x))
        else:
            values = x

        if not self._initialized:
            self._initialize_affine(values, x)
        adjusted = self.scale * values + self.bias
        return _fake_quant_activ_int_ste(
            adjusted,
            activ_bits=self.output_bits,
            is_signed=self.is_signed,
            ste_mode=self.ste_mode,
            ste_beta=self.ste_beta,
            ternary_threshold=self.ternary_threshold,
        )

    @torch.no_grad()
    def export_multi_thres(self) -> MultiThresholds:
        """Export a frozen comparison layer for signed int32 input values."""
        if self.role == "input":
            raise NotImplementedError("CubeInputQuant does not export integer thresholds.")
        if self.role == "activation" and self.func not in ("relu", "sigmoid", "tanh"):
            raise NotImplementedError("Only ReLU, Sigmoid, and Tanh support threshold export.")
        if not self._initialized:
            raise RuntimeError("Run at least one input batch before exporting thresholds.")
        if self.training:
            raise RuntimeError("Call eval() after training before exporting thresholds.")
        if self.bn is not None and (
            not self.bn.track_running_stats or self.bn.running_mean is None
            or self.bn.running_var is None
        ):
            raise ValueError("Threshold export requires BN running statistics.")

        device = self.scale.device
        channels = self.bn.num_features if self.bn is not None else 1
        levels = _output_levels(self.output_bits, self.is_signed, device)
        k = levels.numel() - 1

        gamma = (self.bn.weight.detach().to(torch.float64)
                 if self.bn is not None and self.bn.affine
                 else torch.ones(channels, device=device, dtype=torch.float64))
        use_negative = gamma * self.scale.detach().to(torch.float64) < 0

        def quantized_at(u: torch.Tensor) -> torch.Tensor:
            """u has shape [C, K] in the (possibly negated) input domain."""
            original = torch.where(use_negative[:, None], -u, u).transpose(0, 1)
            value = original.to(dtype=torch.float64)
            if self.bn is not None:
                spatial = (1,) * self.input_dim
                value = F.batch_norm(
                    value.reshape(k, channels, *spatial),
                    self.bn.running_mean.to(torch.float64),
                    self.bn.running_var.to(torch.float64),
                    self.bn.weight.to(torch.float64) if self.bn.affine else None,
                    self.bn.bias.to(torch.float64) if self.bn.affine else None,
                    training=False, eps=self.bn.eps,
                ).reshape(k, channels)
                value = self.activ(value)
            value = self.scale.to(torch.float64) * value + self.bias.to(torch.float64)
            q = _fake_quant_activ_int_ste(
                value,
                activ_bits=self.output_bits,
                is_signed=self.is_signed,
                ste_mode=self.ste_mode,
                ste_beta=self.ste_beta,
                ternary_threshold=self.ternary_threshold,
            )
            return q.to(torch.int64).transpose(0, 1)

        min_u = torch.full((channels, k), _INPUT_MIN, device=device, dtype=torch.int64)
        max_u = torch.full((channels, k), _INPUT_MAX, device=device, dtype=torch.int64)
        target = levels[1:][None, :]
        at_min = quantized_at(min_u)
        at_max = quantized_at(max_u)
        if not (at_min <= at_max).all():
            raise RuntimeError("The exported function is not monotone after input negation.")
        always = at_min >= target
        never = at_max < target
        searchable = ~(always | never)
        left, right = min_u.clone(), max_u.clone()

        # The inclusive int32 search interval contains at most 2**32 values.
        for _ in range(33):
            mid = left + (right - left) // 2
            high_enough = quantized_at(mid) >= target
            right = torch.where(searchable & high_enough, mid, right)
            left = torch.where(searchable & ~high_enough, mid + 1, left)

        thresholds = torch.where(always, min_u, torch.where(never, max_u, left))
        if searchable.any():
            high = quantized_at(thresholds.clamp(min=min_u, max=max_u))
            low = quantized_at((thresholds - 1).clamp(min=min_u, max=max_u))
            if not ((high[searchable] >= target.expand_as(high)[searchable]) &
                    (low[searchable] < target.expand_as(low)[searchable])).all():
                raise RuntimeError("Could not locate exact integer transition thresholds.")
        if self.bn is None:
            thresholds = thresholds.squeeze(0)
            always = always.squeeze(0)
            never = never.squeeze(0)
        return MultiThresholds(thresholds, levels, use_negative, always, never).eval()

    def extra_repr(self) -> str:
        return (
            f"role={self.role}, output_bits={self.output_bits}, func={self.func}, "
            f"ste_mode={self.ste_mode}, ste_beta={self.ste_beta}, "
            f"ternary_threshold={self.ternary_threshold}"
        )


def CubeQuant(output_bits: int, *, type: str = "int", role: str = "activation", **kwargs) -> nn.Module:
    """Factory for Cube quantization formats (currently only INT)."""
    formats = {
        "int": CubeQuant_INT,
        # PoT, APoT, and other formats can register their concrete classes here.
    }
    if type not in formats:
        raise ValueError(f"Unsupported CubeQuant type={type!r}.")
    return formats[type](output_bits, role=role, **kwargs)


def CubeActivQuant(output_bits: int, *, type: str = "int", **kwargs) -> nn.Module:
    """BN + named activation + quantization; supply BN or BN dimensions."""
    return CubeQuant(output_bits, type=type, role="activation", **kwargs)


def CubeValueQuant(output_bits: int, *, type: str = "int", **kwargs) -> nn.Module:
    """Quantize values without BN or activation; integer input is needed for threshold inference."""
    return CubeQuant(output_bits, type=type, role="value", **kwargs)


def CubeInputQuant(output_bits: int, *, type: str = "int", **kwargs) -> nn.Module:
    """Quantize arbitrary floating input data without BN or activation."""
    return CubeQuant(output_bits, type=type, role="input", **kwargs)
