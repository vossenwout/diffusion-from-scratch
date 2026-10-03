from typing import assert_never

from torch.nn import Module

from diffusion_from_scratch.config import (
    DenoiserConfig,
    ModelConfig,
    TransformerConfig,
    UnetConfig,
)
from diffusion_from_scratch.denoiser import Denoiser
from diffusion_from_scratch.diffusion_transformer import DiffusionTransformer
from diffusion_from_scratch.diffusion_unet import DiffusionUnet


def build_model(config: ModelConfig) -> Module:
    if isinstance(config, TransformerConfig):
        return DiffusionTransformer(
            num_channels=config.num_channels,
            hidden_dim=config.hidden_dim,
            num_layers=config.num_layers,
            patch_res=config.patch_res,
            num_heads=config.num_heads,
            residual_dropout=config.residual_dropout,
        )

    if isinstance(config, UnetConfig):
        return DiffusionUnet(
            in_channels=config.in_channels,
            out_channels=config.out_channels,
            num_res_blocks=config.num_res_blocks,
            noise_emb_dim=config.noise_emb_dim,
            head_dim=config.head_dim,
            num_heads=config.num_heads,
            level_channels=config.level_channels,
            attention_levels=config.attention_levels,
            residual_dropout=config.residual_dropout,
        )

    assert_never(config)


def build_denoiser(config: DenoiserConfig) -> Denoiser:
    return Denoiser(
        model=build_model(config.model),
        sigma_data=config.sigma_data,
    )
