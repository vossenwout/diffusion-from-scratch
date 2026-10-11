import torch
from torch import Tensor
from torch.nn import (
    Module,
    Conv2d,
    MaxPool2d,
    ConvTranspose2d,
    GroupNorm,
    Dropout,
    SiLU,
    Linear,
    Identity,
    ModuleList,
)

from diffusion_from_scratch.models.attention import SelfAttention
from diffusion_from_scratch.models.embedding import NoiseEmbedding


class ResBlock(Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        noise_emb_dim: int,
        residual_dropout: float = 0.0,
    ):
        super().__init__()
        self.norm_1 = GroupNorm(num_channels=in_channels, num_groups=32)
        self.act = SiLU()
        self.dropout = Dropout(residual_dropout)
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
        self.noise_emb_proj = Linear(
            in_features=noise_emb_dim, out_features=out_channels
        )
        self.skip_proj = Identity()
        if in_channels != out_channels:
            self.skip_proj = Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=1,
            )

    def forward(self, x: Tensor, noise_emb: Tensor) -> Tensor:
        # x: [B, C, H, W]; noise_emb: [B, noise_emb_dim]
        h = self.conv_1(self.act(self.norm_1(x)))
        h = h + self.noise_emb_proj(noise_emb)[:, :, None, None]
        h = self.conv_2(self.dropout(self.act(self.norm_2(h))))
        return h + self.skip_proj(x)


class ResStage(Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        noise_emb_dim: int,
        num_res_blocks: int,
        residual_dropout: float = 0.0,
    ):
        super().__init__()
        self.res_stage = ModuleList(
            [
                ResBlock(
                    in_channels=in_channels if i == 0 else out_channels,
                    out_channels=out_channels,
                    noise_emb_dim=noise_emb_dim,
                    residual_dropout=residual_dropout,
                )
                for i in range(num_res_blocks)
            ]
        )

    def forward(self, x: Tensor, noise_emb: Tensor) -> Tensor:
        for res_block in self.res_stage:
            x = res_block(x=x, noise_emb=noise_emb)
        return x


class SpatialAttention(Module):
    def __init__(self, channels: int, head_dim: int, num_heads: int):
        super().__init__()
        self.norm = GroupNorm(num_channels=channels, num_groups=32)
        self.attention = SelfAttention(
            embed_dim=channels,
            head_dim=head_dim,
            num_heads=num_heads,
        )

    def forward(self, x: Tensor) -> Tensor:
        B, C, H, W = x.shape
        tokens = self.norm(x).reshape(B, C, H * W).transpose(1, 2)
        attended = self.attention(tokens)
        attended = attended.transpose(1, 2).reshape(B, C, H, W)
        return x + attended


class DiffusionUnet(Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_res_blocks: int = 2,
        noise_emb_dim: int = 64,
        head_dim: int = 64,
        num_heads: int = 4,
        level_channels: tuple[int, ...] = (128, 256, 512),
        attention_levels: tuple[int, ...] = (2,),
        residual_dropout: float = 0.1,
    ):
        super().__init__()
        if not level_channels:
            raise ValueError("level_channels must contain at least one level")
        invalid_attention_levels = set(attention_levels) - set(
            range(len(level_channels))
        )
        if invalid_attention_levels:
            raise ValueError(
                f"attention levels out of range: {sorted(invalid_attention_levels)}"
            )

        self.num_levels = len(level_channels)
        self.noise_embedding = NoiseEmbedding(emb_dim=noise_emb_dim)
        self.input_conv = Conv2d(
            in_channels=in_channels, out_channels=64, kernel_size=3, padding=1
        )

        self.encoder_blocks = ModuleList()
        self.encoder_attentions = ModuleList()
        self.downsamplers = ModuleList()

        current_channels = 64
        for level, output_channels in enumerate(level_channels):
            self.encoder_blocks.append(
                ResStage(
                    in_channels=current_channels,
                    out_channels=output_channels,
                    noise_emb_dim=noise_emb_dim,
                    num_res_blocks=num_res_blocks,
                    residual_dropout=residual_dropout,
                )
            )
            self.encoder_attentions.append(
                SpatialAttention(output_channels, head_dim, num_heads)
                if level in attention_levels
                else Identity()
            )
            self.downsamplers.append(MaxPool2d(kernel_size=2))
            current_channels = output_channels

        bottleneck_channels = level_channels[-1] * 2
        self.middle_block = ResStage(
            in_channels=level_channels[-1],
            out_channels=bottleneck_channels,
            noise_emb_dim=noise_emb_dim,
            num_res_blocks=num_res_blocks,
            residual_dropout=residual_dropout,
        )

        self.upsamplers = ModuleList()
        self.decoder_blocks = ModuleList()
        self.decoder_attentions = ModuleList()

        current_channels = bottleneck_channels
        for level in reversed(range(len(level_channels))):
            skip_channels = level_channels[level]
            self.upsamplers.append(
                ConvTranspose2d(
                    in_channels=current_channels,
                    out_channels=skip_channels,
                    kernel_size=2,
                    stride=2,
                )
            )
            self.decoder_blocks.append(
                ResStage(
                    in_channels=skip_channels * 2,
                    out_channels=skip_channels,
                    noise_emb_dim=noise_emb_dim,
                    num_res_blocks=num_res_blocks,
                    residual_dropout=residual_dropout,
                )
            )
            self.decoder_attentions.append(
                SpatialAttention(skip_channels, head_dim, num_heads)
                if level in attention_levels
                else Identity()
            )
            current_channels = skip_channels

        self.output_conv = Conv2d(
            in_channels=level_channels[0],
            out_channels=out_channels,
            kernel_size=3,
            padding=1,
        )

    def forward(self, x: Tensor, c_noise: Tensor) -> Tensor:
        # x: [B, in_channels, H, W]; c_noise: [B]
        # H and W must be divisible by 2 ** num_levels.
        input_height, input_width = x.shape[-2:]
        divisor = 2**self.num_levels
        if input_height % divisor != 0 or input_width % divisor != 0:
            raise ValueError(f"H and W must be divisible by {divisor}")

        noise_emb = self.noise_embedding(c_noise=c_noise)
        x = self.input_conv(x)
        skips: list[Tensor] = []

        for encoder_block, attention, downsample in zip(
            self.encoder_blocks,
            self.encoder_attentions,
            self.downsamplers,
        ):
            x = encoder_block(x, noise_emb)
            x = attention(x)
            skips.append(x)
            x = downsample(x)

        x = self.middle_block(x, noise_emb)

        for upsample, decoder_block, attention in zip(
            self.upsamplers,
            self.decoder_blocks,
            self.decoder_attentions,
        ):
            x = upsample(x)
            skip = skips.pop()
            if x.shape[-2:] != skip.shape[-2:]:
                raise ValueError(
                    f"upsampled shape {x.shape[-2:]} does not match "
                    f"skip shape {skip.shape[-2:]}"
                )
            x = decoder_block(torch.cat((x, skip), dim=1), noise_emb)
            x = attention(x)

        return self.output_conv(x)
