"""Cube 2D convolution layers for integer-valued weight simulation."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .int_quant import _export_quant_weight_int, _fake_quant_weight_int_ste, _round_ste


class CubeConv2d_INT(nn.Module):
    """Conv2d counterpart of CubeLinear_INT, without a convolution bias.

    Basic trains W_o directly. The Per* modes require a source Conv2d,
    freeze its W_o, and train broadcastable W_scale and W_bias instead.
    Weight quantization produces integer values stored in floating tensors.
    """

    def __init__(
        self,
        layer: nn.Conv2d | None = None,
        *,
        in_channels: int | None = None,
        out_channels: int | None = None,
        kernel_size: int | tuple[int, int] | None = None,
        stride: int | tuple[int, int] | None = None,
        padding: int | tuple[int, int] | str | None = None,
        dilation: int | tuple[int, int] | None = None,
        groups: int | None = None,
        padding_mode: str | None = None,
        weight_bits: int = 8,
        quant_mode: str = "Basic",
        ste_mode: str = "identity",
        ste_beta: float = 2.0,
        use_scale: bool = True,
    ):
        super().__init__()

        if layer is not None and not isinstance(layer, nn.Conv2d):
            raise TypeError(f"CubeConv2d_INT expects an nn.Conv2d or None, got {type(layer)}.")
        if quant_mode not in ("Basic", "PerTensor", "PerChannel", "PerWeight"):
            raise ValueError("quant_mode must be Basic, PerTensor, PerChannel, or PerWeight.")
        if layer is None and quant_mode != "Basic":
            raise ValueError("PerTensor, PerChannel, and PerWeight require a source layer.")
        if not 1 <= weight_bits <= 8:
            raise ValueError("weight_bits must be between 1 and 8.")
        if ste_mode not in ("identity", "hardtanh", "tanh"):
            raise ValueError("ste_mode must be identity, hardtanh, or tanh.")
        if weight_bits >= 3 and ste_mode != "identity":
            raise ValueError("3-8 bit quantization supports only ste_mode='identity'.")

        if layer is None:
            if in_channels is None or out_channels is None or kernel_size is None:
                raise ValueError("in_channels, out_channels, and kernel_size are required without a layer.")
            # Let PyTorch validate the convolution geometry and initialize W_o.
            source = nn.Conv2d(
                in_channels, out_channels, kernel_size,
                stride=1 if stride is None else stride,
                padding=0 if padding is None else padding,
                dilation=1 if dilation is None else dilation,
                groups=1 if groups is None else groups,
                bias=False,
                padding_mode="zeros" if padding_mode is None else padding_mode,
            )
        else:
            if in_channels is not None and in_channels != layer.in_channels:
                raise ValueError("in_channels does not match the source layer.")
            if out_channels is not None and out_channels != layer.out_channels:
                raise ValueError("out_channels does not match the source layer.")
            if any(value is not None for value in (kernel_size, stride, padding, dilation, groups, padding_mode)):
                raise ValueError("Convolution geometry comes from the source layer; do not pass geometry arguments.")
            source = layer

        self.in_channels = source.in_channels
        self.out_channels = source.out_channels
        self.kernel_size = source.kernel_size
        self.stride = source.stride
        self.padding = source.padding
        self.dilation = source.dilation
        self.groups = source.groups
        self.padding_mode = source.padding_mode
        # F.pad needs left/right/top/bottom when padding_mode is not 'zeros'.
        if isinstance(self.padding, str):
            amounts = (
                self.dilation[dim] * (self.kernel_size[dim] - 1)
                if self.padding == "same" else 0
                for dim in (1, 0)
            )
            explicit_padding = []
            for amount in amounts:
                explicit_padding.extend((amount // 2, amount - amount // 2))
        else:
            explicit_padding = [p for amount in reversed(self.padding) for p in (amount, amount)]
        self._reversed_padding_repeated_twice = tuple(explicit_padding)

        if quant_mode == "Basic":
            self.W_o = nn.Parameter(source.weight.detach().clone())
            self.W_scale = None
            self.W_bias = None
        else:
            self.register_buffer("W_o", source.weight.detach().clone())
            if quant_mode == "PerTensor":
                shape = (1, 1, 1, 1)
            elif quant_mode == "PerChannel":
                shape = (self.out_channels, 1, 1, 1)
            else:
                shape = self.W_o.shape
            self.W_scale = nn.Parameter(self.W_o.new_ones(shape))
            self.W_bias = nn.Parameter(self.W_o.new_full(shape, 1e-6))

        self.weight_bits = weight_bits
        self.quant_mode = quant_mode
        self.ste_mode = ste_mode
        self.ste_beta = ste_beta
        self.use_scale = use_scale

    def get_float_weight(self) -> torch.Tensor:
        """Return the latent weight before integer quantization."""
        if self.W_scale is None:
            return self.W_o
        return self.W_scale * self.W_o + self.W_bias

    def get_quant_weight(self) -> torch.Tensor:
        """Return integer-valued weights in a floating tensor for training."""
        return _fake_quant_weight_int_ste(
            self.get_float_weight(),
            weight_bits=self.weight_bits,
            ste_mode=self.ste_mode,
            ste_beta=self.ste_beta,
            use_scale=self.use_scale,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q_weight = self.get_quant_weight()
        if self.padding_mode != "zeros":
            x = F.pad(x, self._reversed_padding_repeated_twice, mode=self.padding_mode)
            padding = (0, 0)
        else:
            padding = self.padding
        out = F.conv2d(
            x, q_weight, bias=None, stride=self.stride, padding=padding,
            dilation=self.dilation, groups=self.groups,
        )
        # Floating-point convolution kernels can produce fractional roundoff
        # even with integer-valued inputs and weights. Hardware MAC outputs are
        # integers; keep that forward contract while passing gradients via STE.
        return _round_ste(out)

    @torch.no_grad()
    def export_quant_layer(self) -> nn.Conv2d:
        """Return a frozen Conv2d with integer-valued floating weights."""
        q_int = _export_quant_weight_int(
            self.get_float_weight(), self.weight_bits, use_scale=self.use_scale
        )
        exported = nn.Conv2d(
            self.in_channels,
            self.out_channels,
            self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
            bias=False,
            padding_mode=self.padding_mode,
            device=q_int.device,
            dtype=self.W_o.dtype,
        )
        exported.weight.copy_(q_int.to(dtype=exported.weight.dtype))
        exported.requires_grad_(False)
        return exported.eval()

    def extra_repr(self) -> str:
        return (
            f"in_channels={self.in_channels}, out_channels={self.out_channels}, "
            f"kernel_size={self.kernel_size}, stride={self.stride}, "
            f"padding={self.padding}, dilation={self.dilation}, groups={self.groups}, "
            f"padding_mode={self.padding_mode!r}, weight_bits={self.weight_bits}, "
            f"quant_mode={self.quant_mode}, ste_mode={self.ste_mode}, "
            f"ste_beta={self.ste_beta}, use_scale={self.use_scale}, bias=False"
        )


def CubeConv2d(layer: nn.Conv2d | None = None, *, type: str = "int", **kwargs) -> nn.Module:
    """Construct the selected Cube 2D convolution format (currently INT)."""
    formats = {
        "int": CubeConv2d_INT,
        # Register CubeConv2d_PoT, CubeConv2d_APoT, or other formats here.
    }
    if type not in formats:
        raise ValueError(f"Unsupported CubeConv2d type={type!r}.")
    return formats[type](layer=layer, **kwargs)
