"""Export trained Cube weights and thresholds as JSON or integer text files."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from urllib.parse import quote

import torch
from torch import fx, nn

from .quant_activation import (
    _INPUT_MAX, _INPUT_MIN, _THRESHOLD_MAX, CubeQuant_INT, MultiThresholds,
)
from .int_quant import _integer_bounds
from .quant_wrapper import _export_quant_model, export_quant_model


__all__ = ["export_cube_parameters"]


def _output_codes(bits: int, signed: bool) -> list[int]:
    if signed and bits == 1:
        return [-1, 1]
    qmin, qmax = _integer_bounds(bits, signed)
    return list(range(qmin, qmax + 1))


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
    if signed and bits == 1:
        quantization.update(rule="binary", threshold=0, comparison=">=")
    elif signed and bits == 2:
        quantization.update(rule="ternary", threshold=layer.ternary_threshold, comparison="strict")
    else:
        quantization.update(rule="clamp_and_round", qmin=codes[0], qmax=codes[-1], rounding="nearest_even")
    parameters = {
        "mode": "affine_activation_quantization",
        "reason": reason,
        "batch_norm": folded_bn,
        "activation": layer.func or "identity",
        "quantization": quantization,
        "output_codes": codes,
        "output_activation_bits": bits,
        "output_signed": signed,
    }
    if layer.func == "gelu" and layer.activ.approximate != "none":
        parameters["activation_parameters"] = {"approximate": layer.activ.approximate}
    return parameters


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


def _graph_parameters(model: fx.GraphModule, *, detailed: bool) -> tuple[list[dict], list[dict]]:
    layers = {}
    execution_order = []
    for node in model.graph.nodes:
        if not detailed and node.op != "call_module":
            continue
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
        if detailed:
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


def _compact_parameters(layers: list[dict], input_quantizers: list[dict]) -> dict:
    weight_layers = [layer for layer in layers if "weights" in layer]
    threshold_layers = [layer for layer in layers if "thresholds" in layer]
    payload = {
        "weights": {layer["name"]: layer["weights"] for layer in weight_layers},
        "thresholds": {layer["name"]: layer["thresholds"] for layer in threshold_layers},
        "weight_bits": {layer["name"]: layer["weight_bits"] for layer in weight_layers},
        "activation_bits": {
            layer["name"]: layer["output_activation_bits"]
            for layer in layers if layer["output_activation_bits"] is not None
        },
        "threshold_options": {
            layer["name"]: {
                "signed": layer["output_signed"],
                "channel_axis": layer["channel_axis"],
                "use_negative": layer["use_negative"],
            }
            for layer in threshold_layers
        },
        "input_quantizers": {
            layer["name"]: {
                "bits": layer["output_activation_bits"],
                "signed": layer["output_signed"],
                **layer["quantization"],
            }
            for layer in input_quantizers
        },
    }
    affine_layers = {
        layer["name"]: {
            "signed": layer["output_signed"],
            "activation": layer["activation"],
            "batch_norm": layer["batch_norm"],
            "quantization": layer["quantization"],
            **({"activation_parameters": layer["activation_parameters"]}
               if "activation_parameters" in layer else {}),
        }
        for layer in layers if layer["operation"] == "affine_activation_quantization"
    }
    if affine_layers:
        payload["affine_layers"] = affine_layers
    return payload


def _txt_layer_dir(root: Path, group: str, layer_name: str) -> Path:
    # Keep each qualified module name in a single, safe directory name.
    name = quote(layer_name, safe="")
    if name in (".", ".."):
        name = name.replace(".", "%2E")
    directory = root / group / name
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _write_integer_file(path: Path, values) -> None:
    path.write_text("".join(f"{value}\n" for value in values), encoding="utf-8")


def _write_text_parameters(destination: Path, layers: list[dict], input_quantizers: list[dict]) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink() or (destination.exists() and (
        not destination.is_dir() or any(destination.iterdir())
    )):
        raise FileExistsError(f"TXT export needs a new or empty directory: {destination}")

    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".cube-export-") as staging:
        root = Path(staging) / "parameters"
        root.mkdir()
        for layer in layers:
            name = layer["name"]
            if "weights" in layer:
                folder = _txt_layer_dir(root, "weights", name)
                for index, weights in enumerate(layer["weights"]):
                    if layer["operation"] == "conv2d":
                        values = (value for channel in weights for row in channel for value in row)
                        prefix = "kernel"
                    else:
                        values = weights
                        prefix = "neuron"
                    _write_integer_file(folder / f"{prefix}_{index:04d}.txt", values)
            elif "thresholds" in layer:
                rows = layer["thresholds"]
                negative_flags = layer["use_negative"]
                if len(rows) != len(negative_flags):
                    raise ValueError(f"Layer {name!r} must have one use_negative flag per threshold row.")
                folder = _txt_layer_dir(root, "thresholds", name)
                for index, row in enumerate(rows):
                    channel_file = "shared.txt" if layer["channel_axis"] is None else f"channel_{index:04d}.txt"
                    _write_integer_file(folder / channel_file, row)
                with (folder / "negative.txt").open("w", encoding="utf-8") as output:
                    for start in range(0, len(negative_flags), 8):
                        flags = negative_flags[start:start + 8]
                        byte = sum(int(flag) << bit for bit, flag in enumerate(flags))
                        output.write(f"{byte:08b}\n")

        compact = _compact_parameters(layers, input_quantizers)
        metadata = {
            "weight_bits": compact["weight_bits"],
            "activation_bits": compact["activation_bits"],
            "threshold_signed": {
                layer["name"]: layer["output_signed"] for layer in layers if "thresholds" in layer
            },
            "input_quantizers": compact["input_quantizers"],
        }
        if "affine_layers" in compact:
            metadata["affine_layers"] = compact["affine_layers"]
        with (root / "metadata.txt").open("w", encoding="utf-8") as output:
            for key, values in metadata.items():
                if values:
                    output.write(f"[{key}]\n")
                    for name, value in values.items():
                        encoded = json.dumps(value, ensure_ascii=False, allow_nan=False)
                        output.write(f"{name} = {encoded}\n")
                    output.write("\n")
        root.rename(destination)


@torch.no_grad()
def export_cube_parameters(
    model: nn.Module,
    path: str | os.PathLike = ".",
    file_name: str | None = None,
    file_type: str = "json",
    *,
    indent: int | None = None,
    strict: bool = True,
    detailed: bool = False,
    filename: str | None = None,
) -> Path:
    """Export Cube parameters and return the JSON file or TXT directory path.

    Pass an output directory as path and a base name as file_name.
    file_type="json" writes <file_name>.json. The default name is
    cube_parameters. Use indent=2 for a human-readable JSON layout.
    file_type="txt" creates <path>/<file_name>/ with one vector per file:
    Conv2d weights per output kernel in input-channel, row, column order,
    Linear weights per output neuron in input-feature order, and thresholds
    per channel (or one shared.txt). Each threshold file contains only the
    sorted thresholds. Each threshold layer also has a negative.txt with
    one byte written as eight binary digits per line. The first channel of
    each group occupies the least significant bit; unused high bits are 0.
    TXT export needs an empty or new directory. indent and detailed apply
    only to JSON.

    Pass the original trained Cube model. The default JSON stores weights
    and thresholds directly under their layer names. Each mapping follows
    first use in the converted FX graph. Input parameters live separately in
    input_quantizers. Set detailed=True for the schema v2 layout with the full
    execution_order and one step for each call to a shared layer.

    For each threshold row, negate the input if use_negative is true and
    count thresholds <= the resulting value, including duplicates. A row is
    shared when channel_axis is null. For unsigned output, the count is the
    code itself, including 0/1 at 1 bit and 0/1/2 at 2 bits. For signed
    output, use 2*count-1 at 1 bit, count-1 at 2 bits, and
    count-2**(bits-1) at higher precisions.
    With strict=False, a quantizer without a threshold representation can
    fall back to BN (when present), activation, scale*x+bias, and quantization.
    """
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module.")
    if not isinstance(file_type, str) or file_type.lower() not in ("json", "txt"):
        raise ValueError("file_type must be 'json' or 'txt'.")
    file_type = file_type.lower()
    if filename is not None:  # Preserve existing JSON callers.
        if file_name is not None:
            raise TypeError("Specify either file_name or filename.")
        file_name = filename

    path = Path(path)
    if file_name is None and file_type == "json" and path.suffix.lower() == ".json" and not path.is_dir():
        destination = path
    else:
        if file_name is None:
            file_name = "cube_parameters"
        if not isinstance(file_name, str) or not file_name or any(char in file_name for char in ("/", "\\", "\x00")):
            raise ValueError("file_name must be a base name without a directory.")
        suffix = f".{file_type}"
        if file_name.lower().endswith(suffix):
            file_name = file_name[:-len(suffix)]
        if file_name in ("", ".", ".."):
            raise ValueError("file_name must be a base name without a directory.")
        destination = path / (file_name + suffix if file_type == "json" else file_name)

    graph = export_quant_model(model) if strict else _export_quant_model(model, allow_affine=True)
    input_quantizers = _input_parameters(model, graph)
    if not input_quantizers and not any("cube_export" in node.meta for node in graph.graph.nodes):
        raise ValueError("Pass the trained Cube model to export_cube_parameters.")
    layers, execution_order = _graph_parameters(graph, detailed=detailed and file_type == "json")
    if file_type == "txt":
        _write_text_parameters(destination, layers, input_quantizers)
        return destination
    if detailed:
        payload = {
            "schema_version": 2,
            "model": type(model).__name__,
            "input_quantizers": input_quantizers,
            "layers": layers,
            "execution_order": execution_order,
        }
    else:
        payload = _compact_parameters(layers, input_quantizers)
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
