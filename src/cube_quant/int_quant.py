"""Integer-valued fake quantization for PTR-Q/Cube training.

The returned fake-quantized tensors keep a floating dtype for autograd, but
their forward values are integers. Weight quantization can use a per-tensor
scale to choose those integer values; activation quantization uses no scale.
Scale is never multiplied back into the forward result.
"""

import math

import torch


def _surrogate(x: torch.Tensor, mode: str = "identity", beta: float = 2.0) -> torch.Tensor:
    """Differentiable surrogate used only in the backward pass."""
    if mode == "identity":
        return x
    if mode == "hardtanh":
        return torch.clamp(x, -1.0, 1.0)
    if mode == "tanh":
        denom = math.tanh(beta)
        if abs(denom) < 1e-8:
            return x
        return torch.tanh(beta * x) / denom
    raise ValueError(f"Unsupported ste_mode={mode}. Expected identity, hardtanh, or tanh.")


def _round_ste(x: torch.Tensor, mode: str = "identity", beta: float = 2.0) -> torch.Tensor:
    q = torch.round(x)
    s = _surrogate(x, mode=mode, beta=beta)
    return q.detach() + (s - s.detach())


def _sign_ste(x: torch.Tensor, mode: str = "identity", beta: float = 2.0) -> torch.Tensor:
    q = torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))
    s = _surrogate(x, mode=mode, beta=beta)
    # Form the zero-valued surrogate first to preserve small codes at large x.
    return q + (s - s.detach())


def _ternary_ste(
    x: torch.Tensor,
    threshold: float = 0.5,
    mode: str = "identity",
    beta: float = 2.0,
) -> torch.Tensor:
    q = torch.where(
        x > threshold,
        torch.ones_like(x),
        torch.where(x < -threshold, -torch.ones_like(x), torch.zeros_like(x)),
    )
    s = _surrogate(x, mode=mode, beta=beta)
    return q + (s - s.detach())


def _integer_bounds(bits: int, is_signed: bool) -> tuple[int, int]:
    """Return the smallest and largest Cube codes for a given format."""
    if bits <= 2:
        return (-1, 1) if is_signed else (0, bits)
    if is_signed:
        return -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
    return 0, 2 ** bits - 1


def _fake_quant_int_ste(
    x: torch.Tensor,
    bits: int,
    is_signed: bool = True,
    use_scale: bool = True,
    eps: float = 1e-8,
    ste_mode: str = "identity",
    ste_beta: float = 2.0,
    ternary_threshold: float = 0.5,
) -> torch.Tensor:
    """Shared integer fake quantizer; the forward result is never rescaled.

    Signed 2-bit quantization uses the weight TWN threshold and scale when
    use_scale=True. Otherwise it applies ternary_threshold without statistics.
    Unsigned formats use round and clamp, with a maximum code of 2 at 2 bits.
    """
    bits = int(bits)
    if not 1 <= bits <= 8:
        raise ValueError(f"Unsupported bits={bits}. Expected an integer from 1 to 8.")
    if ste_mode not in ("identity", "hardtanh", "tanh"):
        raise ValueError("ste_mode must be identity, hardtanh, or tanh.")
    if bits >= 3 and ste_mode != "identity":
        raise ValueError("3-8 bit quantization supports only ste_mode='identity'.")

    if is_signed and bits == 1:
        # BNN: the zero input maps to +1, as in the original implementation.
        if use_scale:
            scale = x.detach().abs().mean().clamp(min=eps)
            x = x / scale
        return _sign_ste(x, mode=ste_mode, beta=ste_beta)

    if is_signed and bits == 2:
        if use_scale:
            # Weight TWN: threshold at 0.7 times the mean absolute value.
            abs_x = x.detach().abs()
            delta = (0.7 * abs_x.mean()).clamp(min=eps)
            nonzero = abs_x > delta
            scale = (abs_x[nonzero].mean() if nonzero.any() else abs_x.mean()).clamp(min=eps)
            x = x / scale
            delta = delta / scale
            return _ternary_ste(x, threshold=delta, mode=ste_mode, beta=ste_beta)
        if ternary_threshold <= 0:
            raise ValueError("ternary_threshold must be positive.")
        return _ternary_ste(x, threshold=ternary_threshold, mode=ste_mode, beta=ste_beta)

    qmin, qmax = _integer_bounds(bits, is_signed)
    if use_scale:
        max_magnitude = x.detach().abs().max() if is_signed else x.detach().clamp(min=0).max()
        scale = (max_magnitude / float(qmax)).clamp(min=eps)
        x = x / scale
    return _round_ste(torch.clamp(x, qmin, qmax), mode=ste_mode, beta=ste_beta)


def _fake_quant_weight_int_ste(
    w: torch.Tensor,
    weight_bits: int,
    eps: float = 1e-8,
    ste_mode: str = "identity",
    ste_beta: float = 2.0,
    use_scale: bool = True,
) -> torch.Tensor:
    """Quantize weights as signed integers, using TWN at 2 bits."""
    return _fake_quant_int_ste(
        w, weight_bits, is_signed=True, use_scale=use_scale,
        eps=eps, ste_mode=ste_mode, ste_beta=ste_beta,
    )


def _fake_quant_activ_int_ste(
    a: torch.Tensor,
    activ_bits: int,
    is_signed: bool = True,
    ste_mode: str = "identity",
    ste_beta: float = 2.0,
    ternary_threshold: float = 0.5,
) -> torch.Tensor:
    """Quantize activations to integer-valued outputs with STE.

    At 1 bit the codes are {-1, +1} or {0, 1}, and at 2 bits they are
    {-1, 0, +1} or {0, 1, 2}, depending on signedness. For signed 2-bit
    output, ternary_threshold is configurable and defaults to 0.5. No
    activation scale or batch statistic is computed here.
    """
    return _fake_quant_int_ste(
        a, activ_bits, is_signed=is_signed, use_scale=False,
        ste_mode=ste_mode, ste_beta=ste_beta,
        ternary_threshold=ternary_threshold,
    )


@torch.no_grad()
def _export_quant_weight_int(
    w: torch.Tensor,
    weight_bits: int,
    eps: float = 1e-8,
    use_scale: bool = True,
) -> torch.Tensor:
    """Export integer weights using the same scale choice as training."""
    q = _fake_quant_int_ste(
        w, weight_bits, is_signed=True, use_scale=use_scale, eps=eps,
    )
    return q.to(torch.int8)
