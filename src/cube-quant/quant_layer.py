import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import _export_quant_int_and_scale, _fake_quant_weight_ste


# ============================================================
# PTRQuantLinear
# ============================================================

class PTRQuantLinear(nn.Module):
    """
    PTR-Q Linear layer.

    Frozen original weight:
        W_o: [out_features, in_features]

    Trainable element-wise re-tuning parameters:
        W_n: multiplicative parameter
        B_n: additive parameter

    Re-tuned latent weight:
        W_new = W_n * W_o + B_n

    Quantized weight:
        W_q = Q(W_new)

    Bias:
        bias=True:
            keep the original bias as a frozen bias

        bias=False:
            discard the original bias

    Bias is never trained or quantized.
    """

    def __init__(
        self,
        layer: nn.Linear,
        weight_bits: int,
        bias: bool = False,
        ste_mode: str = "identity",
        ste_beta: float = 2.0,
        use_scale: bool = True,
    ):
        super().__init__()

        if not isinstance(layer, nn.Linear):
            raise TypeError(
                f"PTRQuantLinear expects nn.Linear, got {type(layer)}."
            )

        self.in_features = layer.in_features
        self.out_features = layer.out_features

        self.weight_bits = int(weight_bits)
        self.keep_bias = bool(bias)

        self.ste_mode = ste_mode
        self.ste_beta = float(ste_beta)
        self.use_scale = bool(use_scale)

        # Frozen original weight W_o
        self.register_buffer("W_o", layer.weight.detach().clone())

        # Frozen original bias, or discard it
        if layer.bias is not None and self.keep_bias:
            self.register_buffer("bias", layer.bias.detach().clone())
        else:
            self.bias = None

        # Element-wise PTR-Q parameters
        # Initialize so that W_new = W_o.
        self.W_n = nn.Parameter(torch.ones_like(self.W_o))
        self.B_n = nn.Parameter(torch.zeros_like(self.W_o))

    def get_float_weight(self) -> torch.Tensor:
        """Return the re-tuned latent weight before fake quantization."""
        return self.W_n * self.W_o + self.B_n

    def get_quant_weight(self) -> torch.Tensor:
        """Return the fake-quantized weight used in the forward pass."""
        W_new = self.get_float_weight()
        return _fake_quant_weight_ste(
            W_new,
            weight_bits=self.weight_bits,
            ste_mode=self.ste_mode,
            ste_beta=self.ste_beta,
            use_scale=self.use_scale,
        )

    def export_quant_weight(self):
        """Export the integer quantized weight and its scale."""
        W_new = self.get_float_weight().detach()
        return _export_quant_int_and_scale(
            W_new,
            weight_bits=self.weight_bits,
            use_scale=self.use_scale,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        W_q = self.get_quant_weight()
        return F.linear(x, W_q, self.bias)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, "
            f"out_features={self.out_features}, "
            f"weight_bits={self.weight_bits}, "
            f"bias={self.keep_bias and self.bias is not None}, "
            f"ste_mode={self.ste_mode}, "
            f"ste_beta={self.ste_beta}, "
            f"use_scale={self.use_scale}"
        )


# ============================================================
# PTRQuantConv2d
# ============================================================

class PTRQuantConv2d(nn.Module):
    """
    PTR-Q Conv2d layer.

    Frozen original weight:
        W_o: [out_channels, in_channels/groups, kh, kw]

    Trainable element-wise re-tuning parameters:
        W_n: multiplicative parameter
        B_n: additive parameter

    Re-tuned latent weight:
        W_new = W_n * W_o + B_n

    Quantized weight:
        W_q = Q(W_new)

    Bias:
        bias=True:
            keep the original bias as a frozen bias

        bias=False:
            discard the original bias

    Bias is never trained or quantized.
    """

    def __init__(
        self,
        layer: nn.Conv2d,
        weight_bits: int,
        bias: bool = False,
        ste_mode: str = "identity",
        ste_beta: float = 2.0,
        use_scale: bool = True,
    ):
        super().__init__()

        if not isinstance(layer, nn.Conv2d):
            raise TypeError(
                f"PTRQuantConv2d expects nn.Conv2d, got {type(layer)}."
            )

        self.in_channels = layer.in_channels
        self.out_channels = layer.out_channels
        self.kernel_size = layer.kernel_size
        self.stride = layer.stride
        self.padding = layer.padding
        self.dilation = layer.dilation
        self.groups = layer.groups
        self.padding_mode = layer.padding_mode

        self.weight_bits = int(weight_bits)
        self.keep_bias = bool(bias)

        self.ste_mode = ste_mode
        self.ste_beta = float(ste_beta)
        self.use_scale = bool(use_scale)

        # Frozen original weight W_o
        self.register_buffer("W_o", layer.weight.detach().clone())

        # Frozen original bias, or discard it
        if layer.bias is not None and self.keep_bias:
            self.register_buffer("bias", layer.bias.detach().clone())
        else:
            self.bias = None

        # Element-wise PTR-Q parameters
        # Initialize so that W_new = W_o.
        self.W_n = nn.Parameter(torch.ones_like(self.W_o))
        self.B_n = nn.Parameter(torch.zeros_like(self.W_o))

    def get_float_weight(self) -> torch.Tensor:
        """Return the re-tuned latent weight before fake quantization."""
        return self.W_n * self.W_o + self.B_n

    def get_quant_weight(self) -> torch.Tensor:
        """Return the fake-quantized weight used in the forward pass."""
        W_new = self.get_float_weight()
        return _fake_quant_weight_ste(
            W_new,
            weight_bits=self.weight_bits,
            ste_mode=self.ste_mode,
            ste_beta=self.ste_beta,
            use_scale=self.use_scale,
        )

    def export_quant_weight(self):
        """Export the integer quantized weight and its scale."""
        W_new = self.get_float_weight().detach()
        return _export_quant_int_and_scale(
            W_new,
            weight_bits=self.weight_bits,
            use_scale=self.use_scale,
        )

    @property
    def _reversed_padding_repeated_twice(self):
        if isinstance(self.padding, str):
            raise ValueError(
                "String padding modes such as 'same' are not handled in this "
                "minimal PTRQuantConv2d implementation."
            )

        padding = []
        for p in reversed(self.padding):
            padding.extend([p, p])
        return tuple(padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        W_q = self.get_quant_weight()

        if self.padding_mode != "zeros":
            x = F.pad(
                x,
                self._reversed_padding_repeated_twice,
                mode=self.padding_mode,
            )
            padding = (0, 0)
        else:
            padding = self.padding

        return F.conv2d(
            x,
            W_q,
            self.bias,
            stride=self.stride,
            padding=padding,
            dilation=self.dilation,
            groups=self.groups,
        )

    def extra_repr(self) -> str:
        return (
            f"in_channels={self.in_channels}, "
            f"out_channels={self.out_channels}, "
            f"kernel_size={self.kernel_size}, "
            f"stride={self.stride}, "
            f"padding={self.padding}, "
            f"dilation={self.dilation}, "
            f"groups={self.groups}, "
            f"weight_bits={self.weight_bits}, "
            f"bias={self.keep_bias and self.bias is not None}, "
            f"ste_mode={self.ste_mode}, "
            f"ste_beta={self.ste_beta}, "
            f"use_scale={self.use_scale}"
        )
