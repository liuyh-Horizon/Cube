import copy
from typing import Optional

import torch
import torch.nn as nn

from .quant_layer import PTRQuantConv2d, PTRQuantLinear

@torch.no_grad()
def make_quant_conv2d_with_ptrq(
    m: nn.Conv2d,
    weight_bits: int = 8,
    train_mode: str = "high_rank",
    rank: int = 8,
    bias: bool = False,
    ste_mode: str = "identity",
    ste_beta: float = 2.0,
    use_scale: bool = True,
    init_std: float = 1e-3,
    lowrank_alpha: float = 1.0,
):
    q = PTRQuantConv2d(
        layer=m,
        weight_bits=weight_bits,
        train_mode=train_mode,
        rank=rank,
        bias=bias,
        ste_mode=ste_mode,
        ste_beta=ste_beta,
        use_scale=use_scale,
        init_std=init_std,
        lowrank_alpha=lowrank_alpha,
    )

    return q


@torch.no_grad()
def make_quant_linear_with_ptrq(
    m: nn.Linear,
    weight_bits: int = 8,
    train_mode: str = "high_rank",
    rank: int = 8,
    bias: bool = False,
    ste_mode: str = "identity",
    ste_beta: float = 2.0,
    use_scale: bool = True,
    init_std: float = 1e-3,
    lowrank_alpha: float = 1.0,
):
    q = PTRQuantLinear(
        layer=m,
        weight_bits=weight_bits,
        train_mode=train_mode,
        rank=rank,
        bias=bias,
        ste_mode=ste_mode,
        ste_beta=ste_beta,
        use_scale=use_scale,
        init_std=init_std,
        lowrank_alpha=lowrank_alpha,
    )

    return q


def collect_conv_linear_names(module: nn.Module):
    """
    Collect all Conv2d and Linear layer names in model traversal order.
    This is used to identify the first and last quantizable layers.
    """
    layer_names = []

    for name, child in module.named_modules():
        if isinstance(child, (nn.Conv2d, nn.Linear)):
            layer_names.append(name)

    return layer_names


def replace_conv_linear_with_ptrq(
    module: nn.Module,
    weight_bits: int = 8,
    train_mode: str = "high_rank",
    rank: int = 8,
    bias: bool = False,
    ste_mode: str = "identity",
    ste_beta: float = 2.0,
    use_scale: bool = True,
    init_std: float = 1e-3,
    lowrank_alpha: float = 1.0,
    skip_layer_names: Optional[set[str]] = None,
    prefix: str = "",
):
    """
    Recursively replace nn.Conv2d and nn.Linear with PTR-Q layers.

    skip_layer_names:
        A set of full module names that should remain FP32.
        For example: {"conv1", "fc"} for torchvision ResNet.
    """

    if skip_layer_names is None:
        skip_layer_names = set()

    for name, child in list(module.named_children()):
        full_name = f"{prefix}.{name}" if prefix else name

        if full_name in skip_layer_names:
            continue

        if isinstance(child, nn.Conv2d):
            setattr(
                module,
                name,
                make_quant_conv2d_with_ptrq(
                    child,
                    weight_bits=weight_bits,
                    train_mode=train_mode,
                    rank=rank,
                    bias=bias,
                    ste_mode=ste_mode,
                    ste_beta=ste_beta,
                    use_scale=use_scale,
                    init_std=init_std,
                    lowrank_alpha=lowrank_alpha,
                ),
            )

        elif isinstance(child, nn.Linear):
            setattr(
                module,
                name,
                make_quant_linear_with_ptrq(
                    child,
                    weight_bits=weight_bits,
                    train_mode=train_mode,
                    rank=rank,
                    bias=bias,
                    ste_mode=ste_mode,
                    ste_beta=ste_beta,
                    use_scale=use_scale,
                    init_std=init_std,
                    lowrank_alpha=lowrank_alpha,
                ),
            )

        else:
            replace_conv_linear_with_ptrq(
                child,
                weight_bits=weight_bits,
                train_mode=train_mode,
                rank=rank,
                bias=bias,
                ste_mode=ste_mode,
                ste_beta=ste_beta,
                use_scale=use_scale,
                init_std=init_std,
                lowrank_alpha=lowrank_alpha,
                skip_layer_names=skip_layer_names,
                prefix=full_name,
            )

    return module


def PTRQuantWrapper(
    model: nn.Module,
    weight_bits: int = 8,
    train_mode: str = "high_rank",
    rank: int = 8,
    bias: bool = False,
    ste_mode: str = "identity",
    ste_beta: float = 2.0,
    use_scale: bool = True,
    init_std: float = 1e-3,
    lowrank_alpha: float = 1.0,
    first_layer: bool = True,
    last_layer: bool = True,
):
    """
    Convert a pretrained FP32 model into a PTR-Q model.

    first_layer:
        If True, quantize the first Conv2d/Linear layer.
        If False, keep the first Conv2d/Linear layer in FP32.

    last_layer:
        If True, quantize the last Conv2d/Linear layer.
        If False, keep the last Conv2d/Linear layer in FP32.
    """

    q_model = copy.deepcopy(model)

    layer_names = collect_conv_linear_names(q_model)

    skip_layer_names = set()

    if len(layer_names) > 0:
        if not first_layer:
            skip_layer_names.add(layer_names[0])

        if not last_layer:
            skip_layer_names.add(layer_names[-1])

    q_model = replace_conv_linear_with_ptrq(
        q_model,
        weight_bits=weight_bits,
        train_mode=train_mode,
        rank=rank,
        bias=bias,
        ste_mode=ste_mode,
        ste_beta=ste_beta,
        use_scale=use_scale,
        init_std=init_std,
        lowrank_alpha=lowrank_alpha,
        skip_layer_names=skip_layer_names,
    )

    return q_model

def print_ptrq_modules(model):
    n_ptrq_conv = 0
    n_ptrq_linear = 0
    n_fp_conv = 0
    n_fp_linear = 0

    print("=== PTR-Q modules ===")

    for name, m in model.named_modules():
        if isinstance(m, PTRQuantConv2d):
            n_ptrq_conv += 1
            print(
                f"[PTRQ Conv] {name}: "
                f"bits={m.weight_bits}, mode={m.train_mode}, "
                f"rank={m.rank}, bias={m.bias is not None}"
            )

        elif isinstance(m, PTRQuantLinear):
            n_ptrq_linear += 1
            print(
                f"[PTRQ Linear] {name}: "
                f"bits={m.weight_bits}, mode={m.train_mode}, "
                f"rank={m.rank}, bias={m.bias is not None}"
            )

    print()
    print("=== FP32 Conv/Linear modules kept ===")

    for name, m in model.named_modules():
        if isinstance(m, nn.Conv2d):
            n_fp_conv += 1
            print(
                f"[FP32 Conv] {name}: "
                f"weight_shape={tuple(m.weight.shape)}, "
                f"bias={m.bias is not None}"
            )

        elif isinstance(m, nn.Linear):
            n_fp_linear += 1
            print(
                f"[FP32 Linear] {name}: "
                f"weight_shape={tuple(m.weight.shape)}, "
                f"bias={m.bias is not None}"
            )

    print()
    print("=== Summary ===")
    print(f"Total PTRQuantConv2d: {n_ptrq_conv}")
    print(f"Total PTRQuantLinear: {n_ptrq_linear}")
    print(f"Total FP32 Conv2d kept: {n_fp_conv}")
    print(f"Total FP32 Linear kept: {n_fp_linear}")

def check_ptrq_init(model, atol: float = 1e-7):
    max_err = 0.0
    failed = False

    for name, m in model.named_modules():
        if isinstance(m, (PTRQuantConv2d, PTRQuantLinear)):
            W_new = m.get_float_weight().detach()
            W_o = m.W_o.detach()

            err = (W_new - W_o).abs().max().item()
            print(f"{name}: max |W_new - W_o| = {err:.6e}")

            max_err = max(max_err, err)

            if err > atol:
                failed = True

    print()
    print(f"Global max init error: {max_err:.6e}")

    if failed:
        print(f"[Warning] Some PTR-Q layers have init error > {atol}.")
    else:
        print("[OK] All PTR-Q layers are initialized to the original FP32 weights.")