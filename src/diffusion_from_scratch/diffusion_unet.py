import torch
from torch import Tensor
from torch.nn import (
    Module,
    Conv2d,
    MaxPool2d,
    ConvTranspose2d,
    GroupNorm,
    SiLU,
    Linear,
    Identity,
    Sequential,
    ModuleList,
)


class ResBlock(Module):
    def __init__(self, in_channels: int, out_channels: int, emb_dim: int):
        super().__init__()
        self.norm_1 = GroupNorm(num_channels=in_channels, num_groups=32)
        self.act = SiLU()
        self.conv_1 = Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=3,
            padding=1,
        )
        self.norm_2 = GroupNorm(num_channels=out_channels, num_groups=32)
        self.conv_2 = Conv2d(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=3,
            padding=1,
        )
        self.emb_proj = Linear(in_features=emb_dim, out_features=out_channels)
        self.skip_proj = Identity()
        if in_channels != out_channels:
            self.skip_proj = Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=1,
            )

    def forward(self, x: Tensor, emb: Tensor) -> Tensor:
        # x: [B, C, H, W]
        # emb: [B, emb_dim]
        h = self.conv_1(self.act(self.norm_1(x)))
        h = h + self.emb_proj(emb)[:, :, None, None]
        h = self.conv_2(self.act(self.norm_2(h)))
        return h + self.skip_proj(x)


class ResStage(Module):
    def __init__(
        self, in_channels: int, out_channels: int, emb_dim: int, num_res_blocks: int
    ):
        super().__init__()
        self.res_stage = ModuleList(
            [
                ResBlock(
                    in_channels=in_channels if i == 0 else out_channels,
                    out_channels=out_channels,
                    emb_dim=emb_dim,
                )
                for i in range(num_res_blocks)
            ]
        )

    def forward(self, x: Tensor, emb: Tensor) -> Tensor:
        for res_block in self.res_stage:
            x = res_block(x=x, emb=emb)
        return x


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


class SelfAttention(Module):
    def __init__(self, num_channels: int, head_dim: int, num_heads: int):
        super().__init__()
        self.head_dim = head_dim
        self.num_heads = num_heads
        self.norm = GroupNorm(
            num_channels=num_channels, num_groups=min(32, num_channels)
        )
        self.q_w = Linear(
            in_features=num_channels, out_features=head_dim * num_heads, bias=False
        )
        self.k_w = Linear(
            in_features=num_channels, out_features=head_dim * num_heads, bias=False
        )
        self.v_w = Linear(
            in_features=num_channels, out_features=head_dim * num_heads, bias=False
        )
        self.o_w = Linear(
            in_features=head_dim * num_heads, out_features=num_channels, bias=False
        )

    def forward(self, x: Tensor) -> Tensor:
        # (B, C, H, W) -> (B, C, H, W)
        B, C, H, W = x.shape
        residual = x
        x = self.norm(x)
        x = x.reshape(B, C, H * W).transpose(1, 2)
        # x: (B, H*W, C)
        q, k, v = self.q_w(x), self.k_w(x), self.v_w(x)
        # (B, H*W, D)
        q, k, v = (
            q.reshape(B, H * W, self.num_heads, self.head_dim),
            k.reshape(B, H * W, self.num_heads, self.head_dim),
            v.reshape(B, H * W, self.num_heads, self.head_dim),
        )
        # (B, H*W, n_heads, d)
        q, k, v = (
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
        )
        # (B, n_heads, H*W, d)
        attention = (q @ k.transpose(2, 3)) / self.head_dim**0.5
        # (B, n_heads, H*W, H*W)
        attention = attention.softmax(dim=-1)
        attention = attention @ v
        # (B, n_heads, H*W, d)
        attention = attention.transpose(1, 2).reshape(
            B, H * W, self.num_heads * self.head_dim
        )
        # (B, H*W, D)
        attention = self.o_w(attention)
        # (B, H*W, c)
        return residual + attention.transpose(1, 2).reshape(B, C, H, W)


class DiffusionUnet(Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_res_blocks: int = 2,
        emb_dim: int = 64,
        head_dim: int = 64,
        num_heads: int = 4,
    ):
        super().__init__()
        self.noise_embedding = NoiseEmbedding(emb_dim=emb_dim)
        self.input_conv = Conv2d(
            in_channels=in_channels, out_channels=64, kernel_size=3, padding=1
        )
        self.enc_res_stage_1 = ResStage(
            in_channels=64,
            out_channels=128,
            emb_dim=emb_dim,
            num_res_blocks=num_res_blocks,
        )
        self.enc_downsample_1 = MaxPool2d(kernel_size=2)
        self.enc_res_stage_2 = ResStage(
            in_channels=128,
            out_channels=256,
            emb_dim=emb_dim,
            num_res_blocks=num_res_blocks,
        )
        self.enc_self_attention_1 = SelfAttention(
            num_channels=256, head_dim=head_dim, num_heads=num_heads
        )
        self.enc_downsample_2 = MaxPool2d(kernel_size=2)
        self.enc_res_stage_3 = ResStage(
            in_channels=256,
            out_channels=512,
            emb_dim=emb_dim,
            num_res_blocks=num_res_blocks,
        )
        self.enc_downsample_3 = MaxPool2d(kernel_size=2)
        self.bottleneck_res_stage = ResStage(
            in_channels=512,
            out_channels=1024,
            emb_dim=emb_dim,
            num_res_blocks=num_res_blocks,
        )
        self.dec_upsample_3 = ConvTranspose2d(
            in_channels=1024, out_channels=512, kernel_size=2, stride=2
        )
        self.dec_res_stage_3 = ResStage(
            in_channels=1024,
            out_channels=512,
            emb_dim=emb_dim,
            num_res_blocks=num_res_blocks,
        )
        self.dec_upsample_2 = ConvTranspose2d(
            in_channels=512, out_channels=256, kernel_size=2, stride=2
        )
        self.dec_res_stage_2 = ResStage(
            in_channels=512,
            out_channels=256,
            emb_dim=emb_dim,
            num_res_blocks=num_res_blocks,
        )
        self.dec_self_attention_1 = SelfAttention(
            num_channels=256, head_dim=head_dim, num_heads=num_heads
        )
        self.dec_upsample_1 = ConvTranspose2d(
            in_channels=256, out_channels=128, kernel_size=2, stride=2
        )
        self.dec_res_stage_1 = ResStage(
            in_channels=256,
            out_channels=128,
            emb_dim=emb_dim,
            num_res_blocks=num_res_blocks,
        )
        self.output_conv = Conv2d(
            in_channels=128, out_channels=out_channels, kernel_size=3, padding=1
        )

    def forward(self, x: Tensor, c_noise: Tensor) -> Tensor:
        # x: [B, 3, 32, 32], c_noise = [B]
        noise_emb = self.noise_embedding(c_noise=c_noise)
        # noise_emb: [B, d]
        skip_32 = self.enc_res_stage_1(self.input_conv(x), noise_emb)
        # x: [B, 128, 32, 32]
        skip_16 = self.enc_self_attention_1(
            self.enc_res_stage_2(self.enc_downsample_1(skip_32), noise_emb)
        )
        # x: [B, 256, 16, 16]
        skip_8 = self.enc_res_stage_3(self.enc_downsample_2(skip_16), noise_emb)
        # x: [B, 512, 8, 8]
        x = self.bottleneck_res_stage(self.enc_downsample_3(skip_8), noise_emb)
        # x: [B, 1024, 4, 4]
        x = self.dec_res_stage_3(
            torch.concat(tensors=(skip_8, self.dec_upsample_3(x)), dim=1), noise_emb
        )
        # x: [B, 512, 8, 8]
        x = self.dec_self_attention_1(
            self.dec_res_stage_2(
                torch.concat(tensors=(skip_16, self.dec_upsample_2(x)), dim=1),
                noise_emb,
            )
        )
        # x: [B, 256, 16, 16]
        x = self.dec_res_stage_1(
            torch.concat(tensors=(skip_32, self.dec_upsample_1(x)), dim=1), noise_emb
        )
        # x: [B, 128, 32, 32]
        return self.output_conv(x)
