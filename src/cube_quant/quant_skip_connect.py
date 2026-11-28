"""Quantized residual addition for integer-valued Cube tensors."""

from __future__ import annotations

import torch
import torch.nn as nn

from .quant_activation import CubeValueQuant, MultiThresholds


class SkipConnect_INT(nn.Module):
    """Add two residual branches, then quantize their integer-valued sum.

    Inputs and output use floating-point tensors that carry integer values.
    In hardware, add the branches and pass the sum to the exported thresholds.
    """

    def __init__(self, output_bits: int, *, validate_inputs: bool = True, **kwargs):
        super().__init__()
        if not isinstance(validate_inputs, bool):
            raise TypeError("validate_inputs must be a bool.")
        self.validate_inputs = validate_inputs
        self.value_quant = CubeValueQuant(output_bits, type="int", **kwargs)

    def forward(self, x: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        if not isinstance(x, torch.Tensor) or not isinstance(residual, torch.Tensor):
            raise TypeError("SkipConnect_INT requires two tensors.")
        if x.shape != residual.shape:
            raise ValueError("SkipConnect_INT requires inputs with identical shapes.")
        for name, value in (("x", x), ("residual", residual)):
            if not torch.is_floating_point(value):
                raise TypeError(f"{name} must be a floating-point tensor containing integers.")
            if self.validate_inputs and (
                not torch.isfinite(value).all() or not torch.eq(value, torch.round(value)).all()
            ):
                raise ValueError(f"{name} must contain finite integer values.")
        return self.value_quant(x + residual)

    def export_multi_thres(self) -> MultiThresholds:
        """Export only the thresholds applied after ordinary residual addition."""
        return self.value_quant.export_multi_thres()


def SkipConnect(output_bits: int, *, type: str = "int", **kwargs) -> nn.Module:
    """Construct the selected Cube residual addition format."""
    formats = {
        "int": SkipConnect_INT,
    }
    if type not in formats:
        raise ValueError(f"Unsupported SkipConnect type={type!r}.")
    return formats[type](output_bits, **kwargs)
