import torch
from torch import Tensor
from torch.nn import (
    Linear,
    Module,
    ModuleList,
    LayerNorm,
    Sequential,
    SiLU,
    init,
    Identity,
)
from diffusion_from_scratch.diffusion_unet import NoiseEmbedding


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


class AdaLNZero(Module):
    def __init__(self, noise_emb_dim: int, hidden_dim: int, layer_norm: bool):
        self.layer_norm = (
            LayerNorm(normalized_shape=hidden_dim) if layer_norm else Identity()
        )
        self.mlp = Sequential(
            Linear(in_features=noise_emb_dim, out_features=noise_emb_dim),
            SiLU(),
            Linear(
                in_features=noise_emb_dim,
                out_features=2 * hidden_dim if layer_norm else hidden_dim,
            ),
        )
        init.zeros_(self.mlp[2].weight)  # ty:ignore[invalid-argument-type]
        init.zeros_(self.mlp[2].bias)  # ty:ignore[invalid-argument-type]

    def forward(self, x: Tensor, c: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        B, D = c.shape
        c_proj = self.mlp(c).reshape(B, 1, 2, D)
        gamma, beta = c_proj[:, :, 0, :], c_proj[:, :, 1, :]
        return (1 + gamma) * self.layer_norm(x) + beta


class DiTBlock(Module):
    """DiT block with adaLN-Zero"""

    def __init__(self, noise_emb_dim: int, hidden_dim: int):
        self.adaln_zero_pre_attn = AdaLNZero(
            noise_emb_dim=noise_emb_dim, hidden_dim=hideen_dim, layer_norm=True
        )

        # self.ada_ln_zero_attention = AdaLNZero(n_tokens=

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:

        x = self.layer_norm(x)

        pass


class DiffusionTransformer(Module):
    def __init__(
        self,
        noise_emb_dim: int,
        num_channels: int,
        patch_res: int,
        hidden_dim: int,
        num_layers: int,
    ):
        super().__init__()
        self.noise_embedding = NoiseEmbedding(emb_dim=noise_emb_dim)
        self.tokenizer = ViTTokenizer(
            num_channels=num_channels, patch_res=patch_res, hidden_dim=hidden_dim
        )
        self.dit_blocks = ModuleList([])

    def forward(self, x: Tensor, c_noise: Tensor) -> Tensor:
        # x: (B, C, H, W) ; sigma: (B)
        noise_emb = self.noise_embedding(c_noise=c_noise)
        # (B, emb_dim)
        x = self.tokenizer(x)
        # (B, N, hidden_dim)
