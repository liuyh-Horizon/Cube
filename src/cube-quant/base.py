import math
import torch

# ============================================================
# STE utilities
# ============================================================

def _surrogate(
    x: torch.Tensor,
    mode: str = "identity",
    beta: float = 2.0,
) -> torch.Tensor:
    """
    Surrogate function used only for backward.

    Forward hard quantization is still used in the quantizers.
    """
    if mode == "identity":
        return x

    if mode == "hardtanh":
        return torch.clamp(x, -1.0, 1.0)

    if mode == "tanh":
        denom = math.tanh(beta)
        if abs(denom) < 1e-8:
            return x
        return torch.tanh(beta * x) / denom

    raise ValueError(
        f"Unsupported ste_mode={mode}. "
        "Expected one of: identity, hardtanh, tanh."
    )


def _round_ste(
    x: torch.Tensor,
    mode: str = "identity",
    beta: float = 2.0,
) -> torch.Tensor:
    """
    Forward: round(x)
    Backward: surrogate gradient
    """
    q = torch.round(x)
    s = _surrogate(x, mode=mode, beta=beta)
    return (q - s).detach() + s


def _sign_ste(
    x: torch.Tensor,
    mode: str = "identity",
    beta: float = 2.0,
) -> torch.Tensor:
    """
    Forward: {-1, +1}
    Backward: surrogate gradient
    """
    q = torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))
    s = _surrogate(x, mode=mode, beta=beta)
    return (q - s).detach() + s


def _ternary_ste(
    x: torch.Tensor,
    threshold: float = 0.5,
    mode: str = "identity",
    beta: float = 2.0,
) -> torch.Tensor:
    """
    Forward: {-1, 0, +1}
    Backward: surrogate gradient
    """
    q = torch.where(
        x > threshold,
        torch.ones_like(x),
        torch.where(x < -threshold, -torch.ones_like(x), torch.zeros_like(x)),
    )
    s = _surrogate(x, mode=mode, beta=beta)
    return (q - s).detach() + s


# ============================================================
# Quantization
# ============================================================

def _fake_quant_weight_ste(
    w: torch.Tensor,
    weight_bits: int,
    eps: float = 1e-8,
    ste_mode: str = "identity",
    ste_beta: float = 2.0,
    use_scale: bool = True,
) -> torch.Tensor:
    """
    Weight fake quantization with STE.

    Convention:
        weight_bits = 0:
            BNN, {-1, +1}

        weight_bits = 1:
            TNN, {-1, 0, +1}

        weight_bits >= 2:
            signed integer range:
            [-2^(bits-1), 2^(bits-1)-1]

    During training this returns dequantized weights:
        W_q = scale * q_int

    For deployment, q_int and scale can be exported separately.
    """
    weight_bits = int(weight_bits)

    if weight_bits == 0:
        # BNN: {-s, +s}
        if use_scale:
            scale = w.detach().abs().mean().clamp(min=eps)
        else:
            scale = torch.ones((), device=w.device, dtype=w.dtype)

        x = w / scale
        q = _sign_ste(x, mode=ste_mode, beta=ste_beta)
        return q * scale

    if weight_bits == 1:
        # Symmetric ternary quantization: {-scale, 0, +scale}
        abs_w = w.detach().abs()
    
        # Absolute threshold for selecting non-zero weights
        delta = (0.7 * abs_w.mean()).clamp(min=eps)
        nonzero_mask = abs_w > delta
    
        # Scale is the mean magnitude of selected non-zero weights
        if nonzero_mask.any():
            scale = abs_w[nonzero_mask].mean().clamp(min=eps)
        else:
            scale = abs_w.mean().clamp(min=eps)
    
        # Convert the absolute threshold into normalized coordinates
        x = w / scale
        normalized_threshold = delta / scale
    
        q = _ternary_ste(
            x,
            threshold=normalized_threshold,
            mode=ste_mode,
            beta=ste_beta,
        )
        return q * scale

    if weight_bits >= 2:
        qmin = -(2 ** (weight_bits - 1))
        qmax = 2 ** (weight_bits - 1) - 1

        if use_scale:
            scale = (w.detach().abs().max() / float(qmax)).clamp(min=eps)
        else:
            scale = torch.ones((), device=w.device, dtype=w.dtype)

        x = torch.clamp(w / scale, qmin, qmax)
        q = _round_ste(x, mode=ste_mode, beta=ste_beta)
        return q * scale

    raise ValueError(
        f"Unsupported weight_bits={weight_bits}. "
        "Use 0 for BNN, 1 for TNN, or >=2 for signed integer quantization."
    )


@torch.no_grad()
def _export_quant_int_and_scale(
    w: torch.Tensor,
    weight_bits: int,
    eps: float = 1e-8,
    use_scale: bool = True,
):
    """
    Export hard integer weight and scale.

    Returns:
        q_int: integer-valued tensor
        scale: scalar tensor
    """
    weight_bits = int(weight_bits)

    if weight_bits == 0:
        scale = w.abs().mean().clamp(min=eps) if use_scale else torch.ones((), device=w.device, dtype=w.dtype)
        q_int = torch.where(w >= 0, torch.ones_like(w), -torch.ones_like(w))
        return q_int.to(torch.int8), scale

    if weight_bits == 1:
        abs_w = w.abs()
    
        delta = (0.7 * abs_w.mean()).clamp(min=eps)
        nonzero_mask = abs_w > delta
    
        if use_scale:
            if nonzero_mask.any():
                scale = abs_w[nonzero_mask].mean().clamp(min=eps)
            else:
                scale = abs_w.mean().clamp(min=eps)
        else:
            scale = torch.ones((), device=w.device, dtype=w.dtype)
    
        q_int = torch.where(
            w > delta,
            torch.ones_like(w),
            torch.where(
                w < -delta,
                -torch.ones_like(w),
                torch.zeros_like(w),
            ),
        )
    
        return q_int.to(torch.int8), scale

    if weight_bits >= 2:
        qmin = -(2 ** (weight_bits - 1))
        qmax = 2 ** (weight_bits - 1) - 1

        scale = (w.abs().max() / float(qmax)).clamp(min=eps) if use_scale else torch.ones((), device=w.device, dtype=w.dtype)
        q_int = torch.round(torch.clamp(w / scale, qmin, qmax))

        dtype = torch.int8 if weight_bits <= 8 else torch.int32
        return q_int.to(dtype), scale

    raise ValueError(f"Unsupported weight_bits={weight_bits}.")