import torch
from torch import Tensor
from torch.nn import (
    MaxPool2d,
    ConvTranspose2d,
    Linear,
    Module,
    ModuleList,
    LayerNorm,
    Sequential,
    SiLU,
)


class NoiseEmbedding(Module):
    def __init__(self, emb_dim: int):
        super().__init__()
        if emb_dim <= 0:
            raise ValueError("d must be positive")
        self.emb_dim = emb_dim
        self.register_buffer(
            name="denom",
            tensor=torch.full(size=(self.emb_dim,), fill_value=10000).pow(
                (torch.arange(start=0, end=self.emb_dim) // 2) * 2 / self.emb_dim
            ),
        )
        self.register_buffer(name="idx", tensor=torch.arange(start=0, end=self.emb_dim))
        self.mlp = Sequential(
            Linear(in_features=emb_dim, out_features=emb_dim * 2),
            SiLU(),
            Linear(in_features=emb_dim * 2, out_features=emb_dim),
        )

    def forward(self, c_noise: Tensor) -> Tensor:
        if c_noise.ndim != 1:
            raise ValueError("c_noise can only have one dimension")
        sin_emb = c_noise[:, None] / self.get_buffer("denom")
        sin_emb = torch.where(
            self.get_buffer("idx")[None, :] % 2 == 0, sin_emb.sin(), sin_emb.cos()
        )
        return self.mlp(sin_emb)


class ViTTokenizer(Module):
    def __init__(self, num_channels: int, patch_res: int, d_model: int):
        super().__init__()
        self.num_channels = num_channels
        self.patch_res = patch_res
        self.linear = Linear(patch_res**2 * num_channels, d_model)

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
    def __init__(self, n_tokens: int, d_model: int):
        self.n_tokens = n_tokens
        self.d_model = d_model
        self.mlp = Sequential(
            Linear(in_features=n_tokens, out_features=d_model),
            SiLU(),
            Linear(in_features=d_model, out_features=3 * d_model),
        )

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        B, N, D = x.shape
        x = self.mlp(x)
        x = x.reshape(B, N, 3, D)
        return x[:, :, 0, :], x[:, :, 1, :], x[:, :, 2, :]


class DiTBlock(Module):
    """DiT block with adaLN-Zero"""

    def __init__(self, d_model: int):
        self.layer_norm = LayerNorm(normalized_shape=d_model)

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        x = self.layer_norm(x)

        pass


class DiffusionTransformer(Module):
    def __init__(
        self,
        emb_dim: int,
        num_channels: int,
        patch_res: int,
        d_model: int,
        num_layers: int,
    ):
        super().__init__()
        self.noise_embedding = NoiseEmbedding(emb_dim)
        self.tokenizer = ViTTokenizer(
            num_channels=num_channels, patch_res=patch_res, d_model=d_model
        )
        self.dit_blocks = ModuleList([])

    def forward(self, x: Tensor, sigma: Tensor) -> Tensor:
        # x: (B, C, H, W) ; sigma: (B)
        noise_emb = self.noise_embedding(sigma)
        # (B, emb_dim)
        x = self.tokenizer(x)
        # (B, N, d_model)
