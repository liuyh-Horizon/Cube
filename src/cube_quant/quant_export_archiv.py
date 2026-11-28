"""Export trained Cube parameters and integer thresholds as a hardware-readable JSON file."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import torch
from torch import fx, nn

from .quant_activation import (
    _INPUT_MAX, _INPUT_MIN, _THRESHOLD_MAX, CubeQuant_INT, MultiThresholds,
)
from .quant_wrapper import _export_quant_model, export_quant_model


__all__ = ["export_cube_parameters"]


def _output_codes(bits: int, signed: bool) -> list[int]:
    if bits == 1:
        return [-1, 1]
    if bits == 2:
        return [-1, 0, 1]
    first = -(2 ** (bits - 1)) if signed else 0
    return list(range(first, first + 2 ** bits))


def _weight_parameters(layer: nn.Linear | nn.Conv2d, weight_bits: int) -> dict:
    # Cube's converted layers store integer codes in a floating tensor.
    codes = layer.weight.detach().to(device="cpu", dtype=torch.int8)
    if isinstance(layer, nn.Conv2d):
        geometry = {
            "in_channels": layer.in_channels,
            "out_channels": layer.out_channels,
            "kernel_size": layer.kernel_size,
            "stride": layer.stride,
            "padding": layer.padding,
            "dilation": layer.dilation,
            "groups": layer.groups,
            "padding_mode": layer.padding_mode,
        }
        layout = "OIHW"
    else:
        geometry = {"in_features": layer.in_features, "out_features": layer.out_features}
        layout = "OI"
    return {
        "operation": "conv2d" if isinstance(layer, nn.Conv2d) else "linear",
        "weight_bits": weight_bits,
        "weight_shape": list(codes.shape),
        "weight_layout": layout,
        "weight_signed": True,
        "weights": codes.cpu().tolist(),
        **geometry,
    }


def _threshold_parameters(layer: MultiThresholds) -> dict:
    per_channel = layer.thresholds.ndim == 2
    rows = layer.thresholds if per_channel else layer.thresholds.unsqueeze(0)
    return {
        "operation": "multi_thresholds",
        "mode": "multi_thresholds",
        "thresholds": rows.cpu().tolist(),
        "channel_axis": 1 if per_channel else None,
        "use_negative": layer.use_negative.cpu().tolist(),
        "comparison": ">=",
        "input_min": _INPUT_MIN,
        "input_max": _INPUT_MAX,
        "always_fire_threshold": _INPUT_MIN,
        "never_fire_threshold": _THRESHOLD_MAX,
        "output_codes_by_count": _output_codes(layer.output_bits, layer.is_signed),
    }


def _affine_parameters(layer: CubeQuant_INT, name: str, reason: str) -> dict:
    bn = layer.bn
    folded_bn = None
    if bn is not None:
        if bn.running_mean is None or bn.running_var is None or not bn.track_running_stats:
            raise ValueError(f"Layer {name!r} needs BatchNorm running statistics to export.")
        mean = bn.running_mean.detach().to(torch.float64)
        variance = bn.running_var.detach().to(torch.float64)
        gamma = bn.weight.detach().to(torch.float64) if bn.affine else torch.ones_like(mean)
        beta = bn.bias.detach().to(torch.float64) if bn.affine else torch.zeros_like(mean)
        gamma_fused = gamma * torch.rsqrt(variance + bn.eps)
        beta_fused = beta - mean * gamma_fused
        folded_bn = {
            "channel_axis": 1,
            "gamma_fused": gamma_fused.cpu().tolist(),
            "beta_fused": beta_fused.cpu().tolist(),
        }

    bits = layer.output_bits
    signed = layer.is_signed
    codes = _output_codes(bits, signed)
    quantization = {"scale": layer.scale.item(), "bias": layer.bias.item()}
    if bits == 1:
        quantization.update(rule="binary", threshold=0, comparison=">=")
    elif bits == 2:
        quantization.update(rule="ternary", threshold=layer.ternary_threshold, comparison="strict")
    else:
        quantization.update(rule="clamp_and_round", qmin=codes[0], qmax=codes[-1], rounding="nearest_even")
    return {
        "mode": "affine_activation_quantization",
        "reason": reason,
        "batch_norm": folded_bn,
        "activation": layer.func or "identity",
        "quantization": quantization,
        "output_codes": codes,
        "output_activation_bits": bits,
        "output_signed": signed,
    }


def _graph_argument(value):
    if isinstance(value, fx.Node):
        return {"node": value.name}
    if isinstance(value, (tuple, list)):
        return [_graph_argument(item) for item in value]
    if isinstance(value, dict):
        return {key: _graph_argument(item) for key, item in value.items()}
    if isinstance(value, slice):
        return {"slice": [_graph_argument(value.start), _graph_argument(value.stop), _graph_argument(value.step)]}
    if isinstance(value, torch.memory_format):
        return str(value)
    return value


def _graph_parameters(model: fx.GraphModule) -> tuple[list[dict], list[dict]]:
    layers = {}
    execution_order = []
    for node in model.graph.nodes:
        step = {
            "node": node.name,
            "op": node.op,
            "args": _graph_argument(node.args),
            "kwargs": _graph_argument(node.kwargs),
        }
        if node.op != "call_module":
            step["operation"] = node.target.__name__ if node.op == "call_function" else node.target
            execution_order.append(step)
            continue

        layer = model.get_submodule(node.target)
        info = node.meta.get("cube_export", {})
        if info or isinstance(layer, MultiThresholds):
            name = info.get("name", node.target)
            if name not in layers:
                entry = {
                    "name": name,
                    "type": type(layer).__name__,
                    "weight_bits": None,
                    "output_activation_bits": None,
                }
                if "weight_bits" in info:
                    entry.update(_weight_parameters(layer, info["weight_bits"]))
                elif isinstance(layer, MultiThresholds):
                    entry.update(
                        output_activation_bits=layer.output_bits, output_signed=layer.is_signed,
                        **_threshold_parameters(layer),
                    )
                else:
                    entry.update(_affine_parameters(layer, name, info["affine_reason"]))
                    entry["operation"] = "affine_activation_quantization"
                layers[name] = entry
            step.update(layer=name, operation=layers[name]["operation"])
        else:
            step.update(target=node.target, operation=type(layer).__name__)
            if isinstance(layer, (nn.MaxPool1d, nn.MaxPool2d, nn.MaxPool3d)):
                step["parameters"] = {
                    "kernel_size": layer.kernel_size, "stride": layer.stride,
                    "padding": layer.padding, "dilation": layer.dilation,
                    "ceil_mode": layer.ceil_mode, "return_indices": layer.return_indices,
                }
            elif isinstance(layer, nn.Flatten):
                step["parameters"] = {"start_dim": layer.start_dim, "end_dim": layer.end_dim}
            elif isinstance(layer, nn.Unflatten):
                step["parameters"] = {"dim": layer.dim, "unflattened_size": layer.unflattened_size}
        execution_order.append(step)
    return list(layers.values()), execution_order


def _input_parameters(model: nn.Module, graph: fx.GraphModule) -> list[dict]:
    parameters = []
    for reference in graph.meta["cube_input_quantizers"]:
        if isinstance(model, CubeQuant_INT) and model.role == "input":
            quantizer, name = model, "<root>"
        else:
            name = reference["name"]
            quantizer = model.get_submodule(name)
        parameters.append({
            **reference,
            "name": name,
            "operation": "input_quantization",
            **_affine_parameters(quantizer, name, "CubeInputQuant runs before the integer graph."),
        })
    return parameters


@torch.no_grad()
def export_cube_parameters(
    model: nn.Module,
    path: str | os.PathLike = ".",
    filename: str | None = None,
    *,
    indent: int | None = None,
    strict: bool = True,
) -> Path:
    """Write trained Cube layer parameters to JSON and return the file path.

    Pass a directory and filename, or pass the full JSON path as path. If both
    are omitted, write cube_parameters.json in the current directory. Use
    indent=2 for a human-readable layout. The default is compact.

    Pass the original trained Cube model. Integer conversion validates the
    graph, and execution_order lists the converted FX nodes in topological
    order. Shared modules have one parameter entry and one step per call.
    Input quantization parameters are listed separately in input_quantizers.

    For each threshold row, optionally negate the input using use_negative,
    count thresholds <= the input (including duplicates), and index
    output_codes_by_count. A single row with channel_axis=null is shared.
    With strict=False, a quantizer without a threshold representation can
    fall back to BN (when present), activation, scale*x+bias, and quantization.
    """
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module.")
    path = Path(path)
    if filename is not None:
        if not filename or Path(filename).name != filename or filename in (".", ".."):
            raise ValueError("filename must be a file name without a directory.")
        destination = path / filename
    elif path.suffix.lower() == ".json" and not path.is_dir():
        destination = path
    else:
        destination = path / "cube_parameters.json"

    graph = export_quant_model(model) if strict else _export_quant_model(model, allow_affine=True)
    input_quantizers = _input_parameters(model, graph)
    if not input_quantizers and not any("cube_export" in node.meta for node in graph.graph.nodes):
        raise ValueError("Pass the trained Cube model to export_cube_parameters.")
    layers, execution_order = _graph_parameters(graph)
    payload = {
        "schema_version": 2,
        "model": type(model).__name__,
        "input_quantizers": input_quantizers,
        "layers": layers,
        "execution_order": execution_order,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=destination.parent,
            suffix=".tmp", delete=False,
        ) as output:
            temporary_path = Path(output.name)
            json.dump(payload, output, ensure_ascii=False, allow_nan=False, indent=indent)
            output.write("\n")
        temporary_path.replace(destination)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return destination
