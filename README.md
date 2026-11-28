# Cube: A Lightweight Library for Hardware-Oriented Quantized Neural Network Training

Cube is a PyTorch library for quantization-aware training (QAT) and integer inference simulation. It connects model training to hardware development by exporting the same integer weight codes and activation thresholds used in the inference model.

## Why Cube?

Cube was built to make quantized models easier to reproduce in hardware. The forward pass uses integer-valued weights and activations, so hardware can accumulate integer products and implement supported activations with integer comparisons. PyTorch stores those values in floating-point tensors for training and simulation, and training uses straight-through estimators (STE) for gradients.

- **1–8-bit quantization** with independently configurable weight and activation widths. The 1-bit format uses `{-1, +1}` and the 2-bit format uses `{-1, 0, +1}`.
- **Integer threshold export** for supported activation layers. Batch normalization, activation, and quantization are combined into per-channel threshold tables.
- **Hardware testbench export** to JSON or plain text. TXT export writes one file per convolution output kernel, linear output neuron, or threshold channel. Each threshold layer also has a `negative.txt` with the channel negation flags packed eight per line.

On a W8A8 VGG9 checkpoint, the QAT model and Cube's exported inference model produced exactly the same logits on all 10,000 CIFAR-10 test images. This comparison checks agreement between the two PyTorch models. The exported parameters can then be used to check an RTL implementation.

## Installation

Cube is packaged with `pyproject.toml`. From the repository root, activate your Conda environment and install Cube into it:

```bash
conda activate your-env
python -m pip install -e .
```

## Numerical precision

> **Use FP32 for training and inference comparisons.** Keep mixed-precision autocast disabled and avoid converting the model or its inputs to FP16. Reduced precision can round or overflow integer-valued accumulations, changing which activation thresholds they cross.

Disable TF32 for both matrix multiplications and convolutions before CUDA training or inference comparisons:

```python
import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
```

## Quick usage

```python
from cube_quant.quant_linear import CubeLinear
from cube_quant.quant_conv2d import CubeConv2d
from cube_quant.quant_activation import CubeActivQuant, CubeValueQuant, CubeInputQuant
```

**Quantize floating-point input** with `CubeInputQuant`.

```python
input_quant = CubeInputQuant(output_bits=8)
x_codes = input_quant(x)
```

**Quantize linear weights** with `CubeLinear`.

```python
fc = CubeLinear(in_features=784, out_features=128, weight_bits=4)
acc = fc(x_codes)
```

**Quantize convolution weights** with `CubeConv2d`.

```python
conv = CubeConv2d(in_channels=3, out_channels=16, kernel_size=3, padding=1, weight_bits=8)
conv_acc = conv(image_codes)
```

**Apply batch normalization, activation, and quantization** with `CubeActivQuant`. For 1- or 2-bit activation output, set `func="tanh"`.

```python
act = CubeActivQuant(output_bits=4, func="relu", input_channels=16, input_dim=2)
conv_codes = act(conv_acc)
```

**Quantize values directly** with `CubeValueQuant`, for example after adding two residual branches.

```python
requantize = CubeValueQuant(output_bits=4)
output_codes = requantize(main_codes + residual_codes)
```

## Export

Pass your trained Cube model to the export functions. The model returned by `export_quant_model` expects prequantized input codes.

```python
from cube_quant.quant_wrapper import export_quant_model
integer_model = export_quant_model(qat_model.eval())
```

```python
from cube_quant.quant_export import export_cube_parameters
export_cube_parameters(qat_model, path="./hardware", file_name="vgg9", file_type="txt")
```

Use `file_type="json"` for a single JSON file. Add `indent=2` for readable JSON formatting.

## Experiments

See [`experiment/`](experiment/) for the complete **MLP on MNIST** and **VGG9 on CIFAR-10** examples, including training, evaluation, and export.
