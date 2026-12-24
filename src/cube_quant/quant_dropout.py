"""Unscaled dropout for Cube QAT (Python 3.9+).

    self.drop = CubeDropout(p=0.1)                 # active throughout training
    self.drop2d = CubeDropout2d(p=0.1, lr_ratio=0.2)

For scheduled layers, call update_cube_dropout(model, lr, lr_max) after
setting the learning rate and before the next training forward. Repeat after
resuming a checkpoint. Pass the configured peak LR, including during warmup.

Dropout only replaces values with zero. Bipolar activations may temporarily
contain zero during training. Evaluation passes x through unchanged.
"""

import math

import torch
from torch import nn


__all__ = ["CubeDropout", "CubeDropout2d", "update_cube_dropout"]


class CubeDropout(nn.Module):
    """Independently zero each element with probability p, without rescaling.

    lr_ratio=0 disables LR control. For a positive ratio, dropout starts
    enabled and each update_lr call enables it when lr >= lr_max * lr_ratio.
    This also works with increasing or cyclic schedules. The switch is
    independent of train()/eval() and adds no checkpoint parameters.
    """

    def __init__(self, p: float = 0.1, lr_ratio: float = 0.0):
        super().__init__()
        if not 0.0 <= p <= 1.0:
            raise ValueError("p must be in [0, 1].")
        if not 0.0 <= lr_ratio <= 1.0:
            raise ValueError("lr_ratio must be in [0, 1].")
        self.p = float(p)
        self.lr_ratio = float(lr_ratio)
        self.enabled = True

    def update_lr(self, lr: float, lr_max: float) -> None:
        """Update the training switch for this layer using the current LR."""
        if self.lr_ratio == 0.0:
            self.enabled = True
            return
        lr, lr_max = float(lr), float(lr_max)
        if not math.isfinite(lr) or lr < 0:
            raise ValueError("lr must be finite and nonnegative.")
        if not math.isfinite(lr_max) or lr_max <= 0:
            raise ValueError("lr_max must be finite and positive.")
        self.enabled = lr >= self.lr_ratio * lr_max

    def _mask_shape(self, x: torch.Tensor):
        return x.shape

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or not self.enabled or self.p == 0.0:
            return x
        shape = self._mask_shape(x)
        # Sample in FP32 even for tensors carrying integer codes.
        drop = torch.rand(shape, device=x.device, dtype=torch.float32) < self.p
        return x.masked_fill(drop, 0)

    def extra_repr(self) -> str:
        return f"p={self.p}, lr_ratio={self.lr_ratio}, enabled={self.enabled}"


class CubeDropout2d(CubeDropout):
    """Zero whole feature maps independently per sample (NCHW or CHW)."""

    def _mask_shape(self, x: torch.Tensor):
        if x.ndim not in (3, 4):
            raise ValueError("CubeDropout2d expects NCHW or CHW input.")
        return (*x.shape[:-2], 1, 1)


def update_cube_dropout(model: nn.Module, lr: float, lr_max: float) -> None:
    """Update all CubeDropout and CubeDropout2d layers in a model."""
    for module in model.modules():
        if isinstance(module, CubeDropout):
            module.update_lr(lr, lr_max)
