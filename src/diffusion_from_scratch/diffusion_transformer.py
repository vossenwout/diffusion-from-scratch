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
from diffusion_from_scratch.attention import SelfAttention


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
        super().__init__()
        self.hidden_dim = hidden_dim
        self.use_layer_norm = layer_norm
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

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        B, _ = cond.shape
        if self.use_layer_norm:
            c_proj = self.mlp(cond).reshape(B, 1, 2, self.hidden_dim)
            gamma, beta = c_proj[:, :, 0, :], c_proj[:, :, 1, :]
            return (1 + gamma) * self.layer_norm(x) + beta
        else:
            c_proj = self.mlp(cond).reshape(B, 1, 1, self.hidden_dim)
            alpha = c_proj[:, :, 0, :]
            return alpha * x


class FeedForward(Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.up_proj = Linear(in_features=hidden_dim, out_features=hidden_dim * 4)
        self.act = SiLU()
        self.down_proj = Linear(in_features=hidden_dim * 4, out_features=hidden_dim)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(self.act(self.up_proj(x)))


class DiTBlock(Module):
    """DiT block with adaLN-Zero"""

    def __init__(self, noise_emb_dim: int, hidden_dim: int, num_heads: int):
        super().__init__()
        self.adaln_zero_pre_attn = AdaLNZero(
            noise_emb_dim=noise_emb_dim, hidden_dim=hidden_dim, layer_norm=True
        )
        self.attention = SelfAttention(
            embed_dim=hidden_dim, head_dim=hidden_dim // num_heads, num_heads=num_heads
        )
        self.adaln_zero_post_attn = AdaLNZero(
            noise_emb_dim=noise_emb_dim, hidden_dim=hidden_dim, layer_norm=False
        )
        self.adaln_zero_pre_ffn = AdaLNZero(
            noise_emb_dim=noise_emb_dim, hidden_dim=hidden_dim, layer_norm=True
        )
        self.ffn = FeedForward(hidden_dim=hidden_dim)
        self.adaln_zero_post_ffn = AdaLNZero(
            noise_emb_dim=noise_emb_dim, hidden_dim=hidden_dim, layer_norm=False
        )

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        res_x = x
        x = self.adaln_zero_pre_attn(x, cond)
        x = self.attention(x)
        x = self.adaln_zero_post_attn(x, cond)
        x = res_x + x
        res_x = x
        x = self.adaln_zero_pre_ffn(x, cond)
        x = self.ffn(x)
        x = self.adaln_zero_post_ffn(x, cond)
        return res_x + x


class DiffusionTransformer(Module):
    def __init__(
        self,
        num_channels: int,
        hidden_dim: int = 1024,
        num_layers: int = 8,
        patch_res: int = 2,
        noise_emb_dim: int = 64,
        num_heads: int = 4,
    ):
        super().__init__()
        self.patch_res = patch_res
        self.noise_embedding = NoiseEmbedding(emb_dim=noise_emb_dim)
        self.tokenizer = ViTTokenizer(
            num_channels=num_channels, patch_res=patch_res, hidden_dim=hidden_dim
        )
        self.dit_blocks = ModuleList(
            [
                DiTBlock(
                    noise_emb_dim=noise_emb_dim,
                    hidden_dim=hidden_dim,
                    num_heads=num_heads,
                )
                for _ in range(num_layers)
            ]
        )
        self.layer_norm = LayerNorm(normalized_shape=hidden_dim)
        self.output = Linear(
            in_features=hidden_dim, out_features=patch_res**2 * num_channels
        )

    def forward_2(self, x: Tensor, c_noise: Tensor) -> Tensor:
        # x: (B, C, H, W) ; sigma: (B)
        B, C, H, W = x.shape
        noise_emb = self.noise_embedding(c_noise=c_noise)
        # (B, emb_dim)
        x = self.tokenizer(x)
        # (B, N, hidden_dim)
        for dit_block in self.dit_blocks:
            x = dit_block(x, noise_emb)

        # (B, N, hidden_dim)
        x = self.output(x)
        # (B, (H*W)/P^2 = N, P^2*c)
        x = x.reshape(B, (H * W) // self.patch_res**2, C, self.patch_res**2)
        # (B, N, C, P^2)
        x = x.permute(0, 2, 1, 3)
        # (B, C, N, P^2)
        x = x.reshape(
            B,
            C,
            H // self.patch_res,
            W // self.patch_res,
            self.patch_res,
            self.patch_res,
        )
        # (B, C, H/P, W/P, P, P)
        x = x.permute(0, 1, 2, 4, 3, 5)
        # (B, C, H/P, P, W/P, P)
        return x.reshape(B, C, H, W)

    def forward(self, x: Tensor, c_noise: Tensor) -> Tensor:
        # x: (B, C, H, W) ; sigma: (B)
        B, C, H, W = x.shape
        noise_emb = self.noise_embedding(c_noise=c_noise)
        # (B, emb_dim)
        x = self.tokenizer(x)
        # (B, N, hidden_dim)
        for dit_block in self.dit_blocks:
            x = dit_block(x, noise_emb)

        # (B, N, hidden_dim)
        x = self.output(x)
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
