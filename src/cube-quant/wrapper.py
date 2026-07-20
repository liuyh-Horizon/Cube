import copy
from typing import Optional, Set

import torch
import torch.nn as nn

from .quant_layer import PTRQuantConv2d, PTRQuantLinear


@torch.no_grad()
def make_quant_conv2d_with_ptrq(
    m: nn.Conv2d,
    weight_bits: int = 8,
    bias: bool = False,
    ste_mode: str = "identity",
    ste_beta: float = 2.0,
    use_scale: bool = True,
) -> PTRQuantConv2d:
    """Create a PTR-Q Conv2d layer from an existing FP32 Conv2d layer."""
    return PTRQuantConv2d(
        layer=m,
        weight_bits=weight_bits,
        bias=bias,
        ste_mode=ste_mode,
        ste_beta=ste_beta,
        use_scale=use_scale,
    )


@torch.no_grad()
def make_quant_linear_with_ptrq(
    m: nn.Linear,
    weight_bits: int = 8,
    bias: bool = False,
    ste_mode: str = "identity",
    ste_beta: float = 2.0,
    use_scale: bool = True,
) -> PTRQuantLinear:
    """Create a PTR-Q Linear layer from an existing FP32 Linear layer."""
    return PTRQuantLinear(
        layer=m,
        weight_bits=weight_bits,
        bias=bias,
        ste_mode=ste_mode,
        ste_beta=ste_beta,
        use_scale=use_scale,
    )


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
    bias: bool = False,
    ste_mode: str = "identity",
    ste_beta: float = 2.0,
    use_scale: bool = True,
    skip_layer_names: Optional[Set[str]] = None,
    prefix: str = "",
):
    """
    Recursively replace nn.Conv2d and nn.Linear layers with PTR-Q layers.

    Args:
        skip_layer_names:
            Full module names that should remain FP32.
            For example, {"conv1", "fc"} for torchvision ResNet.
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
                    bias=bias,
                    ste_mode=ste_mode,
                    ste_beta=ste_beta,
                    use_scale=use_scale,
                ),
            )

        elif isinstance(child, nn.Linear):
            setattr(
                module,
                name,
                make_quant_linear_with_ptrq(
                    child,
                    weight_bits=weight_bits,
                    bias=bias,
                    ste_mode=ste_mode,
                    ste_beta=ste_beta,
                    use_scale=use_scale,
                ),
            )

        else:
            replace_conv_linear_with_ptrq(
                child,
                weight_bits=weight_bits,
                bias=bias,
                ste_mode=ste_mode,
                ste_beta=ste_beta,
                use_scale=use_scale,
                skip_layer_names=skip_layer_names,
                prefix=full_name,
            )

    return module


def PTRQuantWrapper(
    model: nn.Module,
    weight_bits: int = 8,
    bias: bool = False,
    ste_mode: str = "identity",
    ste_beta: float = 2.0,
    use_scale: bool = True,
    first_layer: bool = True,
    last_layer: bool = True,
):
    """
    Convert a pretrained FP32 model into a PTR-Q model.

    Args:
        first_layer:
            If True, quantize the first Conv2d/Linear layer.
            If False, keep it in FP32.

        last_layer:
            If True, quantize the last Conv2d/Linear layer.
            If False, keep it in FP32.
    """
    q_model = copy.deepcopy(model)

    layer_names = collect_conv_linear_names(q_model)
    skip_layer_names = set()

    if layer_names:
        if not first_layer:
            skip_layer_names.add(layer_names[0])

        if not last_layer:
            skip_layer_names.add(layer_names[-1])

    return replace_conv_linear_with_ptrq(
        q_model,
        weight_bits=weight_bits,
        bias=bias,
        ste_mode=ste_mode,
        ste_beta=ste_beta,
        use_scale=use_scale,
        skip_layer_names=skip_layer_names,
    )


def print_ptrq_modules(model: nn.Module) -> None:
    """Print all PTR-Q modules and all Conv2d/Linear layers kept in FP32."""
    n_ptrq_conv = 0
    n_ptrq_linear = 0
    n_fp_conv = 0
    n_fp_linear = 0

    print("=== PTR-Q modules ===")

    for name, module in model.named_modules():
        if isinstance(module, PTRQuantConv2d):
            n_ptrq_conv += 1
            print(
                f"[PTRQ Conv] {name}: "
                f"bits={module.weight_bits}, "
                f"bias={module.bias is not None}"
            )

        elif isinstance(module, PTRQuantLinear):
            n_ptrq_linear += 1
            print(
                f"[PTRQ Linear] {name}: "
                f"bits={module.weight_bits}, "
                f"bias={module.bias is not None}"
            )

    print()
    print("=== FP32 Conv/Linear modules kept ===")

    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            n_fp_conv += 1
            print(
                f"[FP32 Conv] {name}: "
                f"weight_shape={tuple(module.weight.shape)}, "
                f"bias={module.bias is not None}"
            )

        elif isinstance(module, nn.Linear):
            n_fp_linear += 1
            print(
                f"[FP32 Linear] {name}: "
                f"weight_shape={tuple(module.weight.shape)}, "
                f"bias={module.bias is not None}"
            )

    print()
    print("=== Summary ===")
    print(f"Total PTRQuantConv2d: {n_ptrq_conv}")
    print(f"Total PTRQuantLinear: {n_ptrq_linear}")
    print(f"Total FP32 Conv2d kept: {n_fp_conv}")
    print(f"Total FP32 Linear kept: {n_fp_linear}")


def check_ptrq_init(model: nn.Module, atol: float = 1e-7) -> None:
    """
    Verify that every PTR-Q layer initially satisfies W_new = W_o.
    """
    max_err = 0.0
    failed = False

    for name, module in model.named_modules():
        if isinstance(module, (PTRQuantConv2d, PTRQuantLinear)):
            W_new = module.get_float_weight().detach()
            W_o = module.W_o.detach()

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
