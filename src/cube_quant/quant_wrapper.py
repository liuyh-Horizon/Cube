"""Convert pretrained models to Cube QAT and export integer-valued simulation."""

from __future__ import annotations

import copy
import operator

import torch
from torch import fx, nn
from torch.nn import functional as F
from torch.fx.passes.shape_prop import ShapeProp

from .quant_activation import (
    _ACTIVATIONS, _THRESHOLD_ACTIVATIONS, CubeActivQuant, CubeInputQuant,
    CubeQuant_INT, MultiThresholds, _low_bit_func,
)
from .quant_conv2d import CubeConv2d, CubeConv2d_INT
from .quant_dropout import CubeDropout, CubeDropout2d
from .quant_linear import CubeLinear, CubeLinear_INT
from .quant_skip_connect import SkipConnect, SkipConnect_INT


__all__ = ["import_pretrained_model", "export_quant_model"]

_BATCH_NORM = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)
_MAX_POOL = (nn.MaxPool1d, nn.MaxPool2d, nn.MaxPool3d)
_DROPOUT_MODULES = {nn.Dropout: CubeDropout, nn.Dropout2d: CubeDropout2d}
_DROPOUT_FUNCTIONS = {F.dropout: CubeDropout, F.dropout2d: CubeDropout2d}
_SHAPE_MODULES = (nn.Flatten, nn.Unflatten, nn.Identity)
_SHAPE_FUNCTIONS = (torch.flatten, torch.reshape)
_SHAPE_METHODS = ("flatten", "reshape", "view", "contiguous", "unflatten")
_ACTIVATION_MODULES = {activation: name for name, activation in _ACTIVATIONS.items()}
_ACTIVATION_FUNCTIONS = {
    torch.relu: "relu", F.relu: "relu",
    torch.sigmoid: "sigmoid", F.sigmoid: "sigmoid",
    torch.tanh: "tanh", F.tanh: "tanh",
    F.silu: "silu", F.gelu: "gelu",
}
_MAX_POOL_FUNCTIONS = tuple(
    function
    for dim in (1, 2, 3)
    for function in (getattr(F, f"max_pool{dim}d"), getattr(torch, f"max_pool{dim}d"))
)
_CUBE_MODULES = (CubeConv2d_INT, CubeLinear_INT, CubeQuant_INT, SkipConnect_INT, MultiThresholds)


class _CubeTracer(fx.Tracer):
    def is_leaf_module(self, module: nn.Module, qualified_name: str) -> bool:
        return isinstance(module, _CUBE_MODULES) or super().is_leaf_module(module, qualified_name)


class _SkipRoot(nn.Module):
    def __init__(self, layer: SkipConnect_INT):
        super().__init__()
        self.layer = layer

    def forward(self, x, residual):
        return self.layer(x, residual)


def _trace(model: nn.Module, *, exporting: bool = False) -> fx.GraphModule:
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module.")
    source = copy.deepcopy(model)
    if exporting:
        source.eval()
    if isinstance(source, SkipConnect_INT):
        source = _SkipRoot(source).train(source.training)
    elif type(source) in (nn.Linear, nn.Conv2d, *_BATCH_NORM, *_MAX_POOL,
                        *_SHAPE_MODULES, *_ACTIVATION_MODULES, *_DROPOUT_MODULES) or isinstance(source, _CUBE_MODULES):
        source = nn.Sequential(source).train(source.training)
    try:
        traced = fx.GraphModule(source, _CubeTracer().trace(source))
    except fx.proxy.TraceError as exc:
        raise ValueError("Cube requires an FX-traceable forward graph.") from exc
    traced.training = source.training
    return traced


def _precision_pair(precision: int | list[int] | tuple[int, int]) -> tuple[int, int]:
    if type(precision) is int:
        pair = (precision, precision)
    elif isinstance(precision, (list, tuple)) and len(precision) == 2:
        pair = tuple(precision)
    else:
        raise ValueError("precision must be one bit width or [weight_bits, activation_bits].")
    if any(type(bits) is not int or not 1 <= bits <= 8 for bits in pair):
        raise ValueError("Weight and activation bit widths must be integers from 1 to 8.")
    return pair


def _arg(node: fx.Node, index: int, key: str, default=None):
    return node.args[index] if index < len(node.args) else node.kwargs.get(key, default)


def _unsupported(node: fx.Node, reason: str) -> ValueError:
    return ValueError(f"Node {node.name!r} ({node.target}): {reason}")


def _add_module(model: fx.GraphModule, name: str, module: nn.Module) -> str:
    candidate = name
    index = 1
    while hasattr(model, candidate):
        candidate = f"{name}_{index}"
        index += 1
    model.add_module(candidate, module)
    return candidate


def _replace_call(node: fx.Node, target: str, *args: fx.Node) -> None:
    node.op = "call_module"
    node.target = target
    node.args = args
    node.kwargs = {}


def _finish(model: fx.GraphModule) -> fx.GraphModule:
    model.delete_all_unused_submodules()
    model.graph.lint()
    model.recompile()
    return model


def _classify(model: fx.GraphModule, *, exporting: bool = False, allow_affine: bool = False):
    """Identify supported operations and separate shape values from tensor data."""
    kinds, inplace_activations = {}, set()
    for node in model.graph.nodes:
        if node.op in ("placeholder", "output"):
            kinds[node] = node.op
            continue
        first = _arg(node, 0, "input")
        if node.op == "call_module":
            layer = model.get_submodule(node.target)
            if exporting and isinstance(layer, _CUBE_MODULES):
                if (not allow_affine and isinstance(layer, CubeQuant_INT) and layer.role == "activation"
                        and layer.func not in _THRESHOLD_ACTIVATIONS):
                    raise _unsupported(node, f"activation {layer.func!r} has no threshold export.")
                first = _arg(node, 0, "x")
                kind = "cube"
            elif type(layer) in (nn.Conv2d, nn.Linear):
                kind = "weight"
            elif type(layer) in _BATCH_NORM:
                kind = "bn"
            elif type(layer) in _DROPOUT_MODULES:
                kind = "dropout"
                if layer.inplace:
                    inplace_activations.add(node)
            elif type(layer) in _ACTIVATION_MODULES:
                kind = "activation"
                if getattr(layer, "inplace", False):
                    inplace_activations.add(node)
            elif type(layer) in _MAX_POOL and not layer.return_indices:
                kind = "pool"
            elif type(layer) in _SHAPE_MODULES:
                kind = "passthrough" if type(layer) is nn.Identity else "reshape"
            else:
                raise _unsupported(node, f"unsupported layer {type(layer).__name__}.")
        elif node.op == "call_function" and node.target in _DROPOUT_FUNCTIONS:
            if exporting and _arg(node, 2, "training", True):
                raise _unsupported(node, "functional dropout is active during inference.")
            kind = "dropout"
            if _arg(node, 3, "inplace", False):
                inplace_activations.add(node)
        elif node.op == "call_function" and node.target in _ACTIVATION_FUNCTIONS:
            kind = "activation"
            if _ACTIVATION_FUNCTIONS[node.target] in ("relu", "silu") and _arg(node, 1, "inplace", False):
                inplace_activations.add(node)
        elif node.op == "call_method" and node.target in ("relu", "sigmoid", "tanh"):
            kind = "activation"
        elif node.op == "call_function" and node.target in _MAX_POOL_FUNCTIONS:
            if _arg(node, 6, "return_indices", False):
                raise _unsupported(node, "MaxPool must return only pooled values.")
            kind = "pool"
        elif (
            (node.op == "call_function" and node.target in _SHAPE_FUNCTIONS)
            or (node.op == "call_method" and node.target in _SHAPE_METHODS)
        ):
            kind = "passthrough" if node.target == "contiguous" else "reshape"
        elif (
            (node.op == "call_function" and node.target is getattr
             and _arg(node, 1, "name") in ("shape", "ndim"))
            or (node.op == "call_method" and node.target in ("size", "dim"))
        ):
            kind = "shape"
        elif (
            node.op == "call_function" and node.target is operator.getitem
            and isinstance(first, fx.Node) and kinds.get(first) == "shape"
        ):
            kind = "shape"
        elif (
            (node.op == "call_function" and node.target in (operator.add, torch.add))
            or (node.op == "call_method" and node.target == "add")
        ):
            other = _arg(node, 1, "other")
            if any(not isinstance(value, fx.Node) or kinds.get(value) == "shape"
                   for value in (first, other)):
                raise _unsupported(node, "residual addition needs two tensor operands.")
            if len(node.args) > 2 or node.kwargs.get("alpha", 1) != 1 or "out" in node.kwargs:
                raise _unsupported(node, "residual addition must use alpha=1 with no out argument.")
            kind = "residual"
        elif exporting and (
            (node.op == "call_function" and node.target is torch.round)
            or (node.op == "call_method" and node.target == "round")
        ):
            if len(node.args) > 1 or node.kwargs.get("decimals", 0) != 0 or "out" in node.kwargs:
                raise _unsupported(node, "round must use decimals=0 with no out argument.")
            kind = "round"
        else:
            raise _unsupported(node, "unsupported operation.")
        if exporting and kind in ("weight", "bn", "activation"):
            raise _unsupported(node, "requires a Cube layer before export.")
        if not isinstance(first, fx.Node) or (kinds.get(first) == "shape" and kind != "shape"):
            raise _unsupported(node, "expected a tensor input from the forward graph.")
        kinds[node] = kind
    return kinds, inplace_activations


def _infer_layouts(model: fx.GraphModule, kinds: dict):
    """Infer (rank, channels) for activations that need a new BatchNorm."""
    layouts = {}
    for node, kind in kinds.items():
        if kind in ("shape", "output"):
            continue
        meta = node.meta.get("tensor_meta")
        if meta is not None and hasattr(meta, "shape"):
            shape = meta.shape
            layouts[node] = (len(shape), shape[1] if len(shape) >= 2 else None)
            continue
        previous = layouts.get(_arg(node, 0, "input"), (None, None))
        if kind == "weight":
            layer = model.get_submodule(node.target)
            if type(layer) is nn.Conv2d:
                layout = (4, layer.out_channels)
            else:
                rank = previous[0] or 2
                layout = (rank, layer.out_features if rank == 2 else previous[1])
        elif kind == "bn":
            layer = model.get_submodule(node.target)
            rank = previous[0] or _BATCH_NORM.index(type(layer)) + 2
            layout = (rank, layer.num_features)
        elif kind == "residual":
            other = layouts.get(_arg(node, 1, "other"), (None, None))
            if any(a is not None and b is not None and a != b for a, b in zip(previous, other)):
                raise _unsupported(node, "SkipConnect requires identical operand shapes.")
            layout = tuple(a if a is not None else b for a, b in zip(previous, other))
        elif kind in ("activation", "dropout", "pool", "passthrough"):
            layout = previous
        else:
            layout = (None, None)
        layouts[node] = layout
    return layouts


def import_pretrained_model(
    model: nn.Module,
    precision: int | list[int] | tuple[int, int] = 8,
    *,
    type: str = "int",
    quant_mode: str = "Basic",
    func: str | None = "relu",
    weight_ste_mode: str = "identity",
    activ_ste_mode: str = "identity",
    ste_beta: float = 2.0,
    use_scale: bool = True,
    ternary_threshold: float = 0.5,
    dp_lr_ratio: float = 0.0,
    validate_inputs: bool = True,
    example_inputs: torch.Tensor | tuple[torch.Tensor, ...] | None = None,
) -> fx.GraphModule:
    """Copy an FX-traceable model and initialize its Cube QAT layers.

    The imported graph has one batched floating tensor input. Use example_inputs
    when a standalone activation's layout is ambiguous. A new CubeInputQuant
    uses activation_bits at the graph input, and the first QAT forward
    initializes the quantizers. The Cube weight layers discard source biases.
    Standalone BatchNorms keep their parameters and use the same activation
    bit width as the model input and residual branches. Use func to select an
    activation for all CubeActivQuant layers. With func=None, keep the source
    activations and use ReLU for standalone BatchNorms.

    Dropout and Dropout2d keep their original p and use unscaled Cube masks.
    Functional dropout calls also follow the converted model's train/eval mode.
    With dp_lr_ratio > 0, call update_cube_dropout(model, lr, lr_max) before
    training forwards whenever the learning rate changes. Zero keeps dropout
    active throughout training without any updates.
    """
    weight_bits, activation_bits = _precision_pair(precision)
    if not 0.0 <= dp_lr_ratio <= 1.0:
        raise ValueError("dp_lr_ratio must be in [0, 1].")
    if func is not None:
        if not isinstance(func, str):
            raise TypeError("func must be an activation name or None.")
        func = func.lower()
        if activation_bits <= 2:
            func = _low_bit_func(activation_bits, func)
        if func not in _ACTIVATION_MODULES.values():
            raise ValueError("func must be 'relu', 'sigmoid', 'tanh', 'silu', 'gelu', or None.")
    graph_model = _trace(model)
    graph = graph_model.graph
    kinds, inplace_activations = _classify(graph_model)
    inputs = [node for node, kind in kinds.items() if kind == "placeholder"]
    if len(inputs) != 1:
        raise ValueError("Pretrained model import requires one batched tensor input.")

    if example_inputs is not None:
        examples = (example_inputs,) if isinstance(example_inputs, torch.Tensor) else example_inputs
        if not isinstance(examples, (tuple, list)) or len(examples) != 1 or not isinstance(examples[0], torch.Tensor):
            raise ValueError("example_inputs must contain one tensor on the source model's device.")
        modes = [(layer, layer.training) for layer in graph_model.modules()]
        try:
            with torch.no_grad():
                ShapeProp(graph_model.eval()).propagate(examples[0].detach().clone())
        finally:
            for layer, training in modes:
                layer.training = training
        for node, kind in kinds.items():
            if kind == "residual":
                left = _arg(node, 0, "input").meta["tensor_meta"]
                right = _arg(node, 1, "other").meta["tensor_meta"]
                if left.shape != right.shape:
                    raise _unsupported(node, "SkipConnect requires identical operand shapes.")

    layouts = _infer_layouts(graph_model, kinds)
    reference = next(
        (value for value in (*graph_model.parameters(), *graph_model.buffers())
         if value.is_floating_point()),
        None,
    )
    if reference is None and example_inputs is not None:
        reference = examples[0]

    quant_args = {
        "type": type, "output_bits": activation_bits, "ste_mode": activ_ste_mode,
        "ste_beta": ste_beta, "ternary_threshold": ternary_threshold,
    }

    def place_quantizer(layer: nn.Module) -> nn.Module:
        if reference is not None:
            layer.to(device=reference.device, dtype=reference.dtype)
        layer.training = graph_model.training
        return layer

    # Build a fusion plan before changing any uses of BatchNorm nodes.
    fused = {}
    for node, kind in kinds.items():
        if kind == "bn":
            if len(node.users) > 1:
                raise _unsupported(node, "a BatchNorm output must not have multiple consumers.")
            consumer = next(iter(node.users), None)
            if kinds.get(consumer) == "activation":
                fused[consumer] = node
        if node in inplace_activations:
            source = _arg(node, 0, "input")
            if len(source.users) > 1 or kinds[source] in ("placeholder", "reshape", "passthrough"):
                raise _unsupported(node, f"in-place {kind} on a shared input or view is unsupported.")

    fused_bn_nodes = set(fused.values())
    replaced_weights = {}
    replaced_dropouts = {}
    for node, kind in kinds.items():
        value = _arg(node, 0, "input")
        if kind == "weight":
            name = node.target
            if name not in replaced_weights:
                layer = graph_model.get_submodule(name)
                factory = CubeConv2d if isinstance(layer, nn.Conv2d) else CubeLinear
                quantized = factory(
                    layer=layer, type=type, weight_bits=weight_bits, quant_mode=quant_mode,
                    ste_mode=weight_ste_mode, ste_beta=ste_beta, use_scale=use_scale,
                ).train(layer.training)
                replaced_weights[name] = _add_module(graph_model, f"cube_{node.name}", quantized)
            _replace_call(node, replaced_weights[name], value)
        elif kind == "dropout":
            # Share a replacement for repeated module calls, not functional calls.
            key = node.target if node.op == "call_module" else node
            if key not in replaced_dropouts:
                if node.op == "call_module":
                    layer = graph_model.get_submodule(node.target)
                    factory = _DROPOUT_MODULES[layer.__class__]
                    p, training = layer.p, layer.training
                else:
                    factory = _DROPOUT_FUNCTIONS[node.target]
                    p, training = _arg(node, 1, "p", 0.5), graph_model.training
                    if isinstance(p, fx.Node):
                        raise _unsupported(node, "dropout probability must be constant.")
                dropout = factory(p=p, lr_ratio=dp_lr_ratio).train(training)
                replaced_dropouts[key] = _add_module(graph_model, f"cube_{node.name}", dropout)
            _replace_call(node, replaced_dropouts[key], value)
        elif kind == "bn" and node not in fused_bn_nodes:
            bn = graph_model.get_submodule(node.target)
            layer = place_quantizer(CubeActivQuant(func=func or "relu", bn=bn, **quant_args))
            name = _add_module(graph_model, f"cube_{node.name}", layer)
            _replace_call(node, name, value)
        elif kind == "activation":
            if node.op == "call_module":
                source_activation = graph_model.get_submodule(node.target)
                source_func = _ACTIVATION_MODULES[source_activation.__class__]
                approximate = getattr(source_activation, "approximate", "none")
            elif node.op == "call_function":
                source_func = _ACTIVATION_FUNCTIONS[node.target]
                approximate = _arg(node, 1, "approximate", "none") if source_func == "gelu" else "none"
            else:
                source_func = node.target
                approximate = "none"
            activation_func = func or source_func
            bn_node = fused.get(node)
            if bn_node is not None:
                bn = graph_model.get_submodule(bn_node.target)
                layer = CubeActivQuant(func=activation_func, bn=bn, **quant_args)
                value = _arg(bn_node, 0, "input")
            else:
                rank, channels = layouts[node]
                if channels is None or rank not in (2, 3, 4, 5):
                    raise _unsupported(node, "cannot infer BatchNorm layout; supply example_inputs.")
                layer = CubeActivQuant(
                    func=activation_func, input_channels=channels,
                    input_dim=max(1, rank - 2), **quant_args,
                )
                layer.bn.train(graph_model.training)
            if activation_func == "gelu":
                layer.activ.approximate = approximate
            name = _add_module(graph_model, f"cube_{node.name}", place_quantizer(layer))
            _replace_call(node, name, value)
            if bn_node is not None:
                graph.erase_node(bn_node)
        elif kind == "residual":
            layer = place_quantizer(SkipConnect(validate_inputs=validate_inputs, **quant_args))
            layer.value_quant.train(graph_model.training)
            name = _add_module(graph_model, f"cube_{node.name}", layer)
            _replace_call(node, name, value, _arg(node, 1, "other"))

    input_node = inputs[0]
    input_quant = place_quantizer(CubeInputQuant(**quant_args))
    name = _add_module(graph_model, "cube_input_quant", input_quant)
    users = list(input_node.users)
    with graph.inserting_after(input_node):
        quantized_input = graph.call_module(name, (input_node,))
    for user in users:
        user.replace_input_with(input_node, quantized_input)
    return _finish(graph_model)


def _input_source(model: fx.GraphModule, node: fx.Node) -> fx.Node | None:
    """Allow input quantization after shape-only preprocessing such as flatten."""
    while isinstance(node, fx.Node):
        if node.op == "placeholder":
            return node
        if not (
            (node.op == "call_module" and type(model.get_submodule(node.target)) in _SHAPE_MODULES)
            or (node.op == "call_function" and node.target in _SHAPE_FUNCTIONS)
            or (node.op == "call_method" and node.target in _SHAPE_METHODS)
        ):
            break
        node = _arg(node, 0, "input")
    return None


@torch.no_grad()
def export_quant_model(model: nn.Module) -> fx.GraphModule:
    """Export a trained Cube model for inference on prequantized input codes.

    Supply integer-valued floating tensors of the model's dtype. Use the
    original model's CubeInputQuant separately to prepare those codes.
    The traced graph is checked for unsupported operations before conversion.
    """
    return _export_quant_model(model, allow_affine=False)


def _export_quant_model(model: nn.Module, *, allow_affine: bool) -> fx.GraphModule:
    """Share graph conversion with parameter export, which can keep affine activations."""
    graph_model = _trace(model, exporting=True)
    kinds, _ = _classify(graph_model, exporting=True, allow_affine=allow_affine)
    graph = graph_model.graph
    # CubeDropout traces as identity in eval. Remove any remaining PyTorch dropout.
    for node, kind in kinds.items():
        if kind == "dropout":
            node.replace_all_uses_with(_arg(node, 0, "input"))
            graph.erase_node(node)
    input_quantizers = {}
    graph_model.meta["cube_input_quantizers"] = []
    for node in graph.nodes:
        if node.op != "call_module":
            continue
        layer = graph_model.get_submodule(node.target)
        if not isinstance(layer, CubeQuant_INT) or layer.role != "input":
            continue
        source = _input_source(graph_model, _arg(node, 0, "x"))
        if source is None:
            raise _unsupported(node, "CubeInputQuant may only quantize a model input.")
        if source in input_quantizers and input_quantizers[source] != node.target:
            raise _unsupported(node, "One input cannot use multiple CubeInputQuant modules.")
        if not layer._initialized:
            raise _unsupported(node, "CubeInputQuant must be initialized before export.")
        input_quantizers[source] = node.target
        graph_model.meta["cube_input_quantizers"].append({
            "name": node.target,
            "node": node.name,
            "input_node": source.name,
        })

    exported_targets = {}
    export_info = {}
    for node in list(graph.nodes):
        if node.op != "call_module":
            continue
        layer = graph_model.get_submodule(node.target)
        if isinstance(layer, CubeQuant_INT) and layer.role == "input":
            node.replace_all_uses_with(_arg(node, 0, "x"))
            graph.erase_node(node)
            continue
        is_weight = isinstance(layer, (CubeLinear_INT, CubeConv2d_INT))
        is_residual = isinstance(layer, SkipConnect_INT)
        if not (is_weight or is_residual or isinstance(layer, CubeQuant_INT)):
            continue

        name = node.target
        if name not in exported_targets:
            info = {"name": "<root>" if isinstance(model, _CUBE_MODULES) else name}
            if is_weight:
                if not torch.isfinite(layer.get_float_weight()).all():
                    raise _unsupported(node, "weight parameters must be finite.")
                exported = layer.export_quant_layer()
                info["weight_bits"] = layer.weight_bits
            else:
                quantizer = layer.value_quant if is_residual else layer
                if not quantizer._initialized:
                    raise _unsupported(node, "quantizer must be initialized before export.")
                if not torch.isfinite(quantizer.scale) or not torch.isfinite(quantizer.bias):
                    raise _unsupported(node, "quantization scale and bias must be finite.")
                try:
                    exported = layer.export_multi_thres()
                except (ValueError, RuntimeError) as exc:
                    unsupported_thresholds = isinstance(exc, NotImplementedError) or str(exc) in (
                        "The exported function is not monotone after input negation.",
                        "Could not locate exact integer transition thresholds.",
                    )
                    if not (allow_affine and unsupported_thresholds):
                        raise _unsupported(node, str(exc)) from exc
                    exported = quantizer
                    info["affine_reason"] = str(exc)
            export_info[name] = info
            exported_targets[name] = _add_module(graph_model, f"integer_{node.name}", exported)
        if is_residual:
            with graph.inserting_before(node):
                value = graph.call_function(operator.add, (_arg(node, 0, "x"), _arg(node, 1, "residual")))
        else:
            value = _arg(node, 0, "x")
        _replace_call(node, exported_targets[name], value)
        node.meta["cube_export"] = export_info[name]
        if is_weight:
            users = list(node.users)
            with graph.inserting_after(node):
                rounded = graph.call_function(torch.round, (node,))
            for user in users:
                user.replace_input_with(node, rounded)

    return _finish(graph_model).eval()
