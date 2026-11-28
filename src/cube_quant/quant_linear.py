"""Cube linear layers for quantization-aware training.

CubeLinear selects a concrete weight format at construction time. Only the
integer format is implemented; other formats can be added as separate classes.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .int_quant import _export_quant_weight_int, _fake_quant_weight_int_ste, _round_ste


class CubeLinear_INT(nn.Module):
    """Integer-valued weight simulation with a floating-point Linear kernel.

    Basic trains W_o directly, initialized randomly or copied from a Linear.
    PerTensor/PerChannel/PerWeight require an existing Linear and freeze W_o;
    their trainable W_scale/W_bias produce W_new = W_scale * W_o + W_bias.

    The Per* modes control how the retuning parameters broadcast over W_o;
    use_scale independently controls weight normalization in int_quant.py.
    Original Linear output bias is always discarded.
    """

    def __init__(
        self,
        layer: nn.Linear | None = None,
        *,
        in_features: int | None = None,
        out_features: int | None = None,
        weight_bits: int = 8,
        quant_mode: str = "Basic",
        ste_mode: str = "identity",
        ste_beta: float = 2.0,
        use_scale: bool = True,
    ):
        super().__init__()

        if layer is not None and not isinstance(layer, nn.Linear):
            raise TypeError(f"CubeLinear_INT expects an nn.Linear or None, got {type(layer)}.")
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
            if in_features is None or out_features is None:
                raise ValueError("in_features and out_features are required without a layer.")
            if in_features <= 0 or out_features <= 0:
                raise ValueError("in_features and out_features must be positive.")
            self.in_features = in_features
            self.out_features = out_features
            self.W_o = nn.Parameter(torch.empty(out_features, in_features))
            nn.init.kaiming_uniform_(self.W_o, a=math.sqrt(5))
        else:
            if in_features is not None and in_features != layer.in_features:
                raise ValueError("in_features does not match the source layer.")
            if out_features is not None and out_features != layer.out_features:
                raise ValueError("out_features does not match the source layer.")
            self.in_features = layer.in_features
            self.out_features = layer.out_features
            if quant_mode == "Basic":
                self.W_o = nn.Parameter(layer.weight.detach().clone())
            else:
                self.register_buffer("W_o", layer.weight.detach().clone())

        if quant_mode == "Basic":
            self.W_scale = None
            self.W_bias = None
        else:
            if quant_mode == "PerTensor":
                shape = (1, 1)
            elif quant_mode == "PerChannel":
                shape = (self.out_features, 1)
            else:
                shape = (self.out_features, self.in_features)

            self.W_scale = nn.Parameter(self.W_o.new_ones(shape))
            # Small nonzero initialization requested for every retuning mode.
            self.W_bias = nn.Parameter(self.W_o.new_full(shape, 1e-6))

        self.weight_bits = weight_bits
        self.quant_mode = quant_mode
        self.ste_mode = ste_mode
        self.ste_beta = ste_beta
        self.use_scale = use_scale

    def get_float_weight(self) -> torch.Tensor:
        """Return the trainable latent weight before integer fake quantization."""
        if self.W_scale is None:
            return self.W_o
        return self.W_scale * self.W_o + self.W_bias

    def get_quant_weight(self) -> torch.Tensor:
        """Return floating-dtype weights whose forward values are integers."""
        return _fake_quant_weight_int_ste(
            self.get_float_weight(),
            weight_bits=self.weight_bits,
            ste_mode=self.ste_mode,
            ste_beta=self.ste_beta,
            use_scale=self.use_scale,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Floating-point matrix multiplication is not guaranteed to preserve
        # integer-valued accumulations. Keep the forward output integral while
        # using an identity STE for its gradient.
        return _round_ste(F.linear(x, self.get_quant_weight(), bias=None))

    @torch.no_grad()
    def export_quant_layer(self) -> nn.Linear:
        """Return a frozen ordinary Linear with integer-valued float weights.

        The result is a simulation layer, not an int8 execution kernel.
        """
        q_int = _export_quant_weight_int(
            self.get_float_weight(), self.weight_bits, use_scale=self.use_scale
        )
        exported = nn.Linear(
            self.in_features,
            self.out_features,
            bias=False,
            device=q_int.device,
            dtype=self.W_o.dtype,
        )
        exported.weight.copy_(q_int.to(dtype=exported.weight.dtype))
        exported.requires_grad_(False)
        return exported.eval()

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"weight_bits={self.weight_bits}, quant_mode={self.quant_mode}, "
            f"ste_mode={self.ste_mode}, ste_beta={self.ste_beta}, "
            f"use_scale={self.use_scale}, bias=False"
        )


def CubeLinear(layer: nn.Linear | None = None, *, type: str = "int", **kwargs) -> nn.Module:
    """Construct the selected Cube linear weight format."""
    formats = {
        "int": CubeLinear_INT,
        # Register CubeLinear_PoT, CubeLinear_APoT, or CubeLinear_Posit here
        # after their distinct weight formats have been implemented.
    }
    if type not in formats:
        raise ValueError(f"Unsupported CubeLinear type={type!r}.")
    return formats[type](layer=layer, **kwargs)
