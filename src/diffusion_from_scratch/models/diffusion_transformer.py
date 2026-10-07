import torch
from torch import Tensor
from torch.nn import (
    Linear,
    Module,
    ModuleList,
    LayerNorm,
    Dropout,
    SiLU,
    init,
)
from diffusion_from_scratch.models.embedding import NoiseEmbedding, TwoDimSinPosEncoding
from diffusion_from_scratch.models.attention import SelfAttention


class ViTTokenizer(Module):
    def __init__(self, num_channels: int, patch_res: int, hidden_dim: int):
        super().__init__()
        self.num_channels = num_channels
        self.patch_res = patch_res
        self.linear = Linear(patch_res**2 * num_channels, hidden_dim)

    def forward(self, x: Tensor) -> Tensor:
        B, C, H, W = x.shape
        if H % self.patch_res != 0 or W % self.patch_res != 0:
            raise ValueError("H, W must be divisible by patch_res")
        if C != self.num_channels:
            raise ValueError("C must be equal to num_channels")
        x = x.reshape(
            B,
            C,
            H // self.patch_res,
            self.patch_res,
            W // self.patch_res,
            self.patch_res,
        )
        x = x.permute(0, 2, 4, 1, 3, 5)
        x = x.reshape(
            B, (H // self.patch_res) * (W // self.patch_res), self.patch_res**2 * C
        )
        return self.linear(x)


class FeedForward(Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.up_proj = Linear(in_features=hidden_dim, out_features=hidden_dim * 4)
        self.act = SiLU()
        self.down_proj = Linear(in_features=hidden_dim * 4, out_features=hidden_dim)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(self.act(self.up_proj(x)))


class AdaLNZero(Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.linear = Linear(in_features=hidden_dim, out_features=6 * hidden_dim)
        init.zeros_(self.linear.weight)
        init.zeros_(self.linear.bias)
        self.act = SiLU()

    def forward(
        self, cond: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        B, D = cond.shape
        x = self.linear(self.act(cond)).reshape(B, 6, D)
        return x[:, 0, :], x[:, 1, :], x[:, 2, :], x[:, 3, :], x[:, 4, :], x[:, 5, :]


class DiTBlock(Module):
    """DiT block with adaLN-Zero"""

    def __init__(self, hidden_dim: int, num_heads: int, residual_dropout: float = 0.0):
        super().__init__()
        self.ada_ln = AdaLNZero(hidden_dim=hidden_dim)
        self.norm = LayerNorm(
            normalized_shape=hidden_dim, elementwise_affine=False
        )  # scale, shift supplied by AdaLNZero instead
        self.attention = SelfAttention(
            embed_dim=hidden_dim, head_dim=hidden_dim // num_heads, num_heads=num_heads
        )
        self.ffn = FeedForward(hidden_dim=hidden_dim)
        self.residual_dropout = Dropout(residual_dropout)

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        # x: (B, N, hidden_dim); cond: (B, hidden_dim)
        shift_attn, scale_attn, gate_attn, shift_ffn, scale_ffn, gate_ffn = self.ada_ln(
            cond
        )
        x = x + (
            self.residual_dropout(
                self.attention(
                    (1 + scale_attn[:, None, :]) * self.norm(x) + shift_attn[:, None, :]
                )
            )
            * gate_attn[:, None, :]
        )
        return x + (
            self.residual_dropout(
                self.ffn(
                    (1 + scale_ffn[:, None, :]) * self.norm(x) + shift_ffn[:, None, :]
                )
            )
            * gate_ffn[:, None, :]
        )


class OutputLayer(Module):
    def __init__(self, hidden_dim: int, num_channels: int, patch_res: int):
        super().__init__()
        self.adaln_proj = Linear(in_features=hidden_dim, out_features=2 * hidden_dim)
        self.act = SiLU()
        self.norm = LayerNorm(normalized_shape=hidden_dim, elementwise_affine=False)
        self.patch_proj = Linear(
            in_features=hidden_dim, out_features=patch_res**2 * num_channels
        )
        init.zeros_(self.adaln_proj.weight)
        init.zeros_(self.adaln_proj.bias)
        init.zeros_(self.patch_proj.weight)
        init.zeros_(self.patch_proj.bias)

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        B, D = cond.shape
        adaln_proj_cond = self.adaln_proj(self.act(cond)).reshape(B, 2, D)
        shift_output, scale_output = adaln_proj_cond[:, 0, :], adaln_proj_cond[:, 1, :]
        return self.patch_proj(
            (1 + scale_output[:, None, :]) * self.norm(x) + shift_output[:, None, :]
        )


class DiffusionTransformer(Module):
    def __init__(
        self,
        num_channels: int,
        hidden_dim: int = 256,
        num_layers: int = 6,
        patch_res: int = 2,
        num_heads: int = 4,
        residual_dropout: float = 0.0,
    ):
        super().__init__()
        if hidden_dim % 2 != 0:
            raise ValueError("hidden dim must be divisible by 2")
        self.patch_res = patch_res
        self.noise_embedding = NoiseEmbedding(emb_dim=hidden_dim)
        self.pos_encoding = TwoDimSinPosEncoding(emb_dim=hidden_dim)
        self.tokenizer = ViTTokenizer(
            num_channels=num_channels, patch_res=patch_res, hidden_dim=hidden_dim
        )
        self.dit_blocks = ModuleList(
            [
                DiTBlock(
                    hidden_dim=hidden_dim,
                    num_heads=num_heads,
                    residual_dropout=residual_dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.output_layer = OutputLayer(
            hidden_dim=hidden_dim, num_channels=num_channels, patch_res=patch_res
        )

    def forward(self, x: Tensor, c_noise: Tensor) -> Tensor:
        # x: (B, C, H, W) ; sigma: (B)
        B, C, H, W = x.shape
        noise_emb = self.noise_embedding(c_noise=c_noise)
        # (B, hidden_dim)
        x = self.tokenizer(x)
        # (B, N, hidden_dim)

        x = x + self.pos_encoding(
            torch.arange(H // self.patch_res, device=x.device),  # heights
            torch.arange(W // self.patch_res, device=x.device),  # widths
        )
        # (B, N, hidden_dim)
        for dit_block in self.dit_blocks:
            x = dit_block(x, noise_emb)

        # (B, N, hidden_dim)
        x = self.output_layer(x, noise_emb)
        # (B, N, P^2*C)
        x = x.reshape(
            B,
            H // self.patch_res,
            W // self.patch_res,
            C,
            self.patch_res,
            self.patch_res,
        )
        # (B, H//P, W//P, C, P, P)
        x = x.permute(0, 3, 1, 4, 2, 5)
        # (B, C, H//P, P, W//P, P)
        return x.reshape(B, C, H, W)
