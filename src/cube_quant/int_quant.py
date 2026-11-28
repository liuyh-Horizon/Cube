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


def _check_bits(bits: int, is_signed: bool) -> int:
    bits = int(bits)
    if not 1 <= bits <= 8:
        raise ValueError(f"Unsupported bits={bits}. Expected an integer from 1 to 8.")
    if bits <= 2 and not is_signed:
        raise ValueError("Unsigned quantization is supported only for 3-8 bits.")
    return bits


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

    At 2 bits, use_scale=True uses the weight TWN threshold and scale;
    use_scale=False applies the fixed ternary_threshold without statistics.
    """
    bits = _check_bits(bits, is_signed)
    if ste_mode not in ("identity", "hardtanh", "tanh"):
        raise ValueError("ste_mode must be identity, hardtanh, or tanh.")
    if bits >= 3 and ste_mode != "identity":
        raise ValueError("3-8 bit quantization supports only ste_mode='identity'.")

    if bits == 1:
        # BNN: the zero input maps to +1, as in the original implementation.
        if use_scale:
            scale = x.detach().abs().mean().clamp(min=eps)
            x = x / scale
        return _sign_ste(x, mode=ste_mode, beta=ste_beta)

    if bits == 2:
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

    qmin = -(2 ** (bits - 1)) if is_signed else 0
    qmax = 2 ** (bits - 1) - 1 if is_signed else 2 ** bits - 1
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

    1 bit is signed BNN and 2 bits is signed TWN. At 3-8 bits, is_signed
    selects the signed range or the unsigned range [0, 2**bits - 1].
    Unsigned quantization clips negative activations to zero. At 2 bits,
    ternary_threshold is configurable and defaults to 0.5. No activation
    scale or batch statistic is computed.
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
