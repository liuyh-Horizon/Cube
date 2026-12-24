"""Cube activation, value, and input quantization layers.

The forward pass uses floating-point tensors containing integer values. An
exported MultiThresholds module compares integer-valued inputs with frozen
integer thresholds; it does not depend on BatchNorm or floating-point math.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .int_quant import _fake_quant_activ_int_ste, _integer_bounds


_BN_TYPES = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)
_ACTIVATIONS = {
    "relu": nn.ReLU,
    "sigmoid": nn.Sigmoid,
    "tanh": nn.Tanh,
    "silu": nn.SiLU,
    "gelu": nn.GELU,
}
_THRESHOLD_ACTIVATIONS = ("relu", "sigmoid", "tanh")
_INPUT_MAX = 2 ** 31 - 2
_INPUT_MIN = -_INPUT_MAX
_THRESHOLD_MAX = _INPUT_MAX + 1


def _low_bit_func(bits: int, func: str) -> str:
    """Resolve low-bit aliases before entering the original activation path."""
    aliases = {1: {"binary": "relu", "bipolar": "tanh"},
               2: {"ternary": "relu", "tripolar": "tanh"}}
    func = aliases[bits].get(func, func)
    if func not in ("relu", "tanh"):
        raise ValueError(f"{bits}-bit func must be one of {tuple(aliases[bits])}, relu or tanh.")
    return func


def _bn_dim_from_module(bn: nn.Module) -> int:
    for dim, cls in enumerate(_BN_TYPES, start=1):
        if isinstance(bn, cls):
            return dim
    raise TypeError("bn must be BatchNorm1d, BatchNorm2d, or BatchNorm3d.")


class MultiThresholds(nn.Module):
    """Frozen integer comparison layer for a symmetric int32 input domain.

    Thresholds are [C, K] for per-channel BN or [K] for a shared value layer.
    Inputs are within [-2**31+2, 2**31-2]. A threshold of 2**31-1
    never fires; a threshold at the input minimum always fires. All
    comparisons use >=, and use_negative negates inputs per channel.
    """

    def __init__(
        self,
        thresholds: torch.Tensor,
        output_bits: int,
        is_signed: bool,
        use_negative: torch.Tensor,
    ):
        super().__init__()
        if not isinstance(output_bits, int) or not 1 <= output_bits <= 8:
            raise ValueError("output_bits must be an integer from 1 to 8.")
        if thresholds.ndim not in (1, 2):
            raise ValueError("thresholds must have shape [K] or [C, K].")
        expected_thresholds = output_bits if output_bits <= 2 else 2 ** output_bits - 1
        if thresholds.shape[-1] != expected_thresholds:
            raise ValueError("threshold count does not match output_bits.")
        expected_channels = thresholds.shape[0] if thresholds.ndim == 2 else 1
        if use_negative.numel() != expected_channels:
            raise ValueError("use_negative must contain one flag per channel.")
        if ((thresholds < _INPUT_MIN) | (thresholds > _THRESHOLD_MAX)).any():
            raise ValueError("All thresholds must fit the int32 threshold domain.")
        if not (thresholds[..., 1:] >= thresholds[..., :-1]).all():
            raise ValueError("Thresholds must be nondecreasing.")

        self.output_bits = output_bits
        self.is_signed = bool(is_signed)
        self.register_buffer("thresholds", thresholds.detach().to(torch.int32).contiguous().clone())
        self.register_buffer("use_negative", use_negative.detach().to(torch.bool).reshape(-1).clone())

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
        if self.thresholds.ndim == 2:
            if values.ndim < 2 or values.shape[1] != self.thresholds.shape[0]:
                raise ValueError("Expected an input with matching channels at dimension 1.")
            trailing = (1,) * (values.ndim - 2)
            negative = self.use_negative.reshape(1, -1, *trailing)
            values = torch.where(negative, -values, values)
            channel_first = values.movedim(1, 0)
            flat = channel_first.reshape(self.thresholds.shape[0], -1).contiguous()
            counts = torch.searchsorted(self.thresholds, flat, side="right")
            counts = counts.reshape(channel_first.shape).movedim(0, 1)
        else:
            values = torch.where(self.use_negative[0], -values, values)
            counts = torch.searchsorted(self.thresholds, values.reshape(-1).contiguous(), side="right")
            counts = counts.reshape(values.shape)

        if self.is_signed and self.output_bits == 1:
            output = 2 * counts - 1
        else:
            qmin, _ = _integer_bounds(self.output_bits, self.is_signed)
            output = qmin + counts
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
            if output_bits <= 2:
                func = _low_bit_func(output_bits, func)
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
        unsigned = func in ("relu", "sigmoid") or (
            output_bits <= 2 and func in ("silu", "gelu")
        )
        self.register_buffer("_signed", torch.tensor(not unsigned, dtype=torch.bool))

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
        signed = self.is_signed
        qmin, qmax = _integer_bounds(self.output_bits, signed)
        if self.role == "activation" and not signed:
            max_gain = torch.finfo(self.scale.dtype).max
            gain = qmax / high if high > 0 else 1.0
            if self.output_bits == 1 and self.func == "relu" and high > 0:
                # Keep the initial 0.5 crossing within the typical positive
                # responses so rare maxima do not silence binary features.
                positive_median = values[values > 0].median().item()
                gain = max(gain, 0.5 / positive_median)
            elif self.output_bits == 2 and self.func == "relu" and high > 0:
                # Use the nearest-rank P95 of positive responses so rare
                # maxima do not push both ternary thresholds too high.
                positive = values[values > 0]
                rank = (95 * positive.numel() + 99) // 100
                positive_p95 = positive.kthvalue(rank).values.item()
                gain = qmax / positive_p95
            gain, offset = min(gain, max_gain), 0.0
        elif high == low:
            gain, offset = 1.0, -low
        elif signed and self.output_bits == 1:
            gain = 2.0 / (high - low)
            offset = -gain * ((high + low) / 2.0)
        elif signed and self.output_bits == 2:
            gain = 4.0 * self.ternary_threshold / (high - low)
            offset = -gain * ((high + low) / 2.0)
        else:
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
        if self.role == "activation" and self.func not in _THRESHOLD_ACTIVATIONS:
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
        if self.is_signed and self.output_bits == 1:
            target = torch.tensor([1], device=device, dtype=torch.int64)
        else:
            qmin, qmax = _integer_bounds(self.output_bits, self.is_signed)
            target = torch.arange(qmin + 1, qmax + 1, device=device, dtype=torch.int64)
        k = target.numel()

        gamma = (self.bn.weight.detach().to(torch.float64)
                 if self.bn is not None and self.bn.affine
                 else torch.ones(channels, device=device, dtype=torch.float64))
        use_negative = gamma * self.scale.detach().to(torch.float64) < 0

        def quantized_at(u: torch.Tensor) -> torch.Tensor:
            """u has shape [C, K] in the (possibly negated) input domain."""
            original = torch.where(use_negative[:, None], -u, u).transpose(0, 1)
            value = original.to(dtype=self.scale.dtype)
            if self.bn is not None:
                value = value.reshape(k, channels, *((1,) * self.input_dim))
            # Match the trained forward path, including BN and affine rounding
            # at its original dtype, rather than recomputing an idealized FP64
            # function that can move transitions by one integer code.
            return self(value).reshape(k, channels).to(torch.int64).transpose(0, 1)

        min_u = torch.full((channels, k), _INPUT_MIN, device=device, dtype=torch.int64)
        max_u = torch.full((channels, k), _INPUT_MAX, device=device, dtype=torch.int64)
        target = target[None, :]
        at_min = quantized_at(min_u)
        at_max = quantized_at(max_u)
        if not (at_min <= at_max).all():
            raise RuntimeError("The exported function is not monotone after input negation.")
        # These endpoint cases are temporary search results, not exported state.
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

        thresholds = torch.where(always, min_u, torch.where(never, max_u + 1, left))
        if searchable.any():
            high = quantized_at(thresholds.clamp(min=min_u, max=max_u))
            low = quantized_at((thresholds - 1).clamp(min=min_u, max=max_u))
            if not ((high[searchable] >= target.expand_as(high)[searchable]) &
                    (low[searchable] < target.expand_as(low)[searchable])).all():
                raise RuntimeError("Could not locate exact integer transition thresholds.")
        if self.bn is None:
            thresholds = thresholds.squeeze(0)
        return MultiThresholds(thresholds, self.output_bits, self.is_signed, use_negative).eval()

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
    """BN + named activation + integer quantization with inferred signedness."""
    return CubeQuant(output_bits, type=type, role="activation", **kwargs)


def CubeValueQuant(output_bits: int, *, type: str = "int", **kwargs) -> nn.Module:
    """Quantize values without BN or activation; integer input is needed for threshold inference."""
    return CubeQuant(output_bits, type=type, role="value", **kwargs)


def CubeInputQuant(output_bits: int, *, type: str = "int", **kwargs) -> nn.Module:
    """Quantize arbitrary floating input data without BN or activation."""
    return CubeQuant(output_bits, type=type, role="input", **kwargs)
