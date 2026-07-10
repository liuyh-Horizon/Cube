import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import _fake_quant_weight_ste, _export_quant_int_and_scale

# ============================================================
# PTRQuantLinear
# ============================================================

class PTRQuantLinear(nn.Module):
    """
    Unified PTR-Q Linear layer.

    Frozen original weight:
        W_o: [out_features, in_features]

    train_mode="high_rank":
        W_new = W_n * W_o + B_n

    train_mode="low_rank":
        W_new = W_o
              + scale * W_o @ W_r @ W_l
              + scale * B_r @ B_l

        where:
            W_r: [in_features, rank]
            W_l: [rank, in_features]
            B_r: [out_features, rank]
            B_l: [rank, in_features]
            scale = lowrank_alpha / rank

    Quantized weight:
        W_q = Q(W_new)

    Bias:
        bias=True:
            keep original bias as frozen bias

        bias=False:
            discard original bias

    Bias is never trained or quantized.
    """

    def __init__(
        self,
        layer: nn.Linear,
        weight_bits: int,
        train_mode: str = "low_rank",
        rank: int = 8,
        bias: bool = False,
        ste_mode: str = "identity",
        ste_beta: float = 2.0,
        use_scale: bool = True,
        init_std: float = 1e-3,
        lowrank_alpha: float = 1.0,
    ):
        super().__init__()

        if not isinstance(layer, nn.Linear):
            raise TypeError(f"PTRQuantLinear expects nn.Linear, got {type(layer)}.")

        if train_mode not in ("high_rank", "low_rank"):
            raise ValueError(
                f"Unsupported train_mode={train_mode}. "
                "Expected 'high_rank' or 'low_rank'."
            )

        if rank <= 0:
            raise ValueError(f"rank must be positive, got {rank}.")

        self.in_features = layer.in_features
        self.out_features = layer.out_features

        self.weight_bits = int(weight_bits)
        self.train_mode = train_mode
        self.rank = int(rank)
        self.keep_bias = bool(bias)

        self.ste_mode = ste_mode
        self.ste_beta = float(ste_beta)
        self.use_scale = bool(use_scale)

        self.lowrank_alpha = float(lowrank_alpha)
        self.lowrank_scale = self.lowrank_alpha / float(self.rank)

        # Frozen original weight W_o
        self.register_buffer("W_o", layer.weight.detach().clone())

        # Frozen original bias, or discard
        if layer.bias is not None and self.keep_bias:
            self.register_buffer("bias", layer.bias.detach().clone())
        else:
            self.bias = None

        # ====================================================
        # High-rank PTR-Q parameters
        # ====================================================
        if self.train_mode == "high_rank":
            # W_new = W_n * W_o + B_n
            self.W_n = nn.Parameter(torch.ones_like(self.W_o))
            self.B_n = nn.Parameter(torch.zeros_like(self.W_o))

            # Low-rank parameters are not used in this mode
            self.W_r = None
            self.W_l = None
            self.B_r = None
            self.B_l = None

        # ====================================================
        # Low-rank PTR-Q parameters
        # ====================================================
        else:
            # W_o @ W_r @ W_l branch
            self.W_r = nn.Parameter(torch.empty(self.in_features, self.rank))
            self.W_l = nn.Parameter(torch.empty(self.rank, self.in_features))

            # B_r @ B_l additive branch
            self.B_r = nn.Parameter(torch.empty(self.out_features, self.rank))
            self.B_l = nn.Parameter(torch.empty(self.rank, self.in_features))

            # Initialize so W_new = W_o at start
            nn.init.normal_(self.W_r, mean=0.0, std=init_std)
            nn.init.zeros_(self.W_l)

            nn.init.normal_(self.B_r, mean=0.0, std=init_std)
            nn.init.zeros_(self.B_l)

            # High-rank parameters are not used in this mode
            self.W_n = None
            self.B_n = None

    def get_float_weight(self) -> torch.Tensor:
        """
        Return W_new before fake quantization.
        """
        if self.train_mode == "high_rank":
            return self.W_n * self.W_o + self.B_n

        # low_rank
        multiplicative_delta = (self.W_o @ self.W_r) @ self.W_l
        additive_delta = self.B_r @ self.B_l

        W_new = (
            self.W_o
            + self.lowrank_scale * multiplicative_delta
            + self.lowrank_scale * additive_delta
        )
        return W_new

    def get_quant_weight(self) -> torch.Tensor:
        W_new = self.get_float_weight()
        W_q = _fake_quant_weight_ste(
            W_new,
            weight_bits=self.weight_bits,
            ste_mode=self.ste_mode,
            ste_beta=self.ste_beta,
            use_scale=self.use_scale,
        )
        return W_q

    def export_quant_weight(self):
        W_new = self.get_float_weight().detach()
        return _export_quant_int_and_scale(
            W_new,
            weight_bits=self.weight_bits,
            use_scale=self.use_scale,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        W_q = self.get_quant_weight()
        return F.linear(x, W_q, self.bias)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, "
            f"out_features={self.out_features}, "
            f"weight_bits={self.weight_bits}, "
            f"train_mode={self.train_mode}, "
            f"rank={self.rank}, "
            f"bias={self.keep_bias and self.bias is not None}, "
            f"ste_mode={self.ste_mode}, "
            f"ste_beta={self.ste_beta}, "
            f"use_scale={self.use_scale}, "
            f"lowrank_alpha={self.lowrank_alpha}"
        )


class PTRQuantConv2d(nn.Module):
    """
    Unified PTR-Q Conv2d layer.

    Frozen original weight:
        W_o: [out_channels, in_channels/groups, kh, kw]

    train_mode="high_rank":
        W_new = W_n * W_o + B_n

    train_mode="low_rank":
        Flatten Conv weight:
            W_o_flat: [out_channels, D]

        where:
            D = in_channels/groups * kh * kw

        W_new_flat = W_o_flat
                   + scale * W_o_flat @ W_r @ W_l
                   + scale * B_r @ B_l

        where:
            W_r: [D, rank]
            W_l: [rank, D]
            B_r: [out_channels, rank]
            B_l: [rank, D]
            scale = lowrank_alpha / rank

        Then reshape W_new_flat back to Conv2d kernel shape.

    Quantized weight:
        W_q = Q(W_new)

    Bias:
        bias=True:
            keep original bias as frozen bias

        bias=False:
            discard original bias

    Bias is never trained or quantized.
    """

    def __init__(
        self,
        layer: nn.Conv2d,
        weight_bits: int,
        train_mode: str = "low_rank",
        rank: int = 8,
        bias: bool = False,
        ste_mode: str = "identity",
        ste_beta: float = 2.0,
        use_scale: bool = True,
        init_std: float = 1e-3,
        lowrank_alpha: float = 1.0,
    ):
        super().__init__()

        if not isinstance(layer, nn.Conv2d):
            raise TypeError(f"PTRQuantConv2d expects nn.Conv2d, got {type(layer)}.")

        if train_mode not in ("high_rank", "low_rank"):
            raise ValueError(
                f"Unsupported train_mode={train_mode}. "
                "Expected 'high_rank' or 'low_rank'."
            )

        if rank <= 0:
            raise ValueError(f"rank must be positive, got {rank}.")

        self.in_channels = layer.in_channels
        self.out_channels = layer.out_channels
        self.kernel_size = layer.kernel_size
        self.stride = layer.stride
        self.padding = layer.padding
        self.dilation = layer.dilation
        self.groups = layer.groups
        self.padding_mode = layer.padding_mode

        self.weight_bits = int(weight_bits)
        self.train_mode = train_mode
        self.rank = int(rank)
        self.keep_bias = bool(bias)

        self.ste_mode = ste_mode
        self.ste_beta = float(ste_beta)
        self.use_scale = bool(use_scale)

        self.lowrank_alpha = float(lowrank_alpha)
        self.lowrank_scale = self.lowrank_alpha / float(self.rank)

        # Frozen original weight W_o
        self.register_buffer("W_o", layer.weight.detach().clone())

        # Frozen original bias, or discard
        if layer.bias is not None and self.keep_bias:
            self.register_buffer("bias", layer.bias.detach().clone())
        else:
            self.bias = None

        self.flat_dim = (
            layer.in_channels // layer.groups
            * layer.kernel_size[0]
            * layer.kernel_size[1]
        )

        # ====================================================
        # High-rank PTR-Q parameters
        # ====================================================
        if self.train_mode == "high_rank":
            # W_new = W_n * W_o + B_n
            self.W_n = nn.Parameter(torch.ones_like(self.W_o))
            self.B_n = nn.Parameter(torch.zeros_like(self.W_o))

            # Low-rank parameters are not used in this mode
            self.W_r = None
            self.W_l = None
            self.B_r = None
            self.B_l = None

        # ====================================================
        # Low-rank PTR-Q parameters
        # ====================================================
        else:
            # W_o_flat @ W_r @ W_l branch
            self.W_r = nn.Parameter(torch.empty(self.flat_dim, self.rank))
            self.W_l = nn.Parameter(torch.empty(self.rank, self.flat_dim))

            # B_r @ B_l additive branch
            self.B_r = nn.Parameter(torch.empty(self.out_channels, self.rank))
            self.B_l = nn.Parameter(torch.empty(self.rank, self.flat_dim))

            # Initialize so W_new = W_o at start
            nn.init.normal_(self.W_r, mean=0.0, std=init_std)
            nn.init.zeros_(self.W_l)

            nn.init.normal_(self.B_r, mean=0.0, std=init_std)
            nn.init.zeros_(self.B_l)

            # High-rank parameters are not used in this mode
            self.W_n = None
            self.B_n = None

    def get_float_weight(self) -> torch.Tensor:
        """
        Return W_new before fake quantization.
        """
        if self.train_mode == "high_rank":
            return self.W_n * self.W_o + self.B_n

        # low_rank
        W_o_flat = self.W_o.view(self.out_channels, self.flat_dim)

        multiplicative_delta = (W_o_flat @ self.W_r) @ self.W_l
        additive_delta = self.B_r @ self.B_l

        W_new_flat = (
            W_o_flat
            + self.lowrank_scale * multiplicative_delta
            + self.lowrank_scale * additive_delta
        )

        return W_new_flat.view_as(self.W_o)

    def get_quant_weight(self) -> torch.Tensor:
        W_new = self.get_float_weight()
        W_q = _fake_quant_weight_ste(
            W_new,
            weight_bits=self.weight_bits,
            ste_mode=self.ste_mode,
            ste_beta=self.ste_beta,
            use_scale=self.use_scale,
        )
        return W_q

    def export_quant_weight(self):
        W_new = self.get_float_weight().detach()
        return _export_quant_int_and_scale(
            W_new,
            weight_bits=self.weight_bits,
            use_scale=self.use_scale,
        )

    @property
    def _reversed_padding_repeated_twice(self):
        if isinstance(self.padding, str):
            raise ValueError(
                "String padding modes like 'same' are not handled in this "
                "minimal PTRQuantConv2d implementation."
            )

        padding = []
        for p in reversed(self.padding):
            padding.extend([p, p])
        return tuple(padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        W_q = self.get_quant_weight()

        if self.padding_mode != "zeros":
            x = F.pad(
                x,
                self._reversed_padding_repeated_twice,
                mode=self.padding_mode,
            )
            padding = (0, 0)
        else:
            padding = self.padding

        return F.conv2d(
            x,
            W_q,
            self.bias,
            stride=self.stride,
            padding=padding,
            dilation=self.dilation,
            groups=self.groups,
        )

    def extra_repr(self) -> str:
        return (
            f"in_channels={self.in_channels}, "
            f"out_channels={self.out_channels}, "
            f"kernel_size={self.kernel_size}, "
            f"stride={self.stride}, "
            f"padding={self.padding}, "
            f"dilation={self.dilation}, "
            f"groups={self.groups}, "
            f"weight_bits={self.weight_bits}, "
            f"train_mode={self.train_mode}, "
            f"rank={self.rank}, "
            f"bias={self.keep_bias and self.bias is not None}, "
            f"ste_mode={self.ste_mode}, "
            f"ste_beta={self.ste_beta}, "
            f"use_scale={self.use_scale}, "
            f"lowrank_alpha={self.lowrank_alpha}"
        )