from dataclasses import dataclass
from typing import Any, Literal, TypeAlias


@dataclass(frozen=True)
class TransformerConfig:
    architecture: Literal["transformer"] = "transformer"
    num_channels: int = 3
    hidden_dim: int = 256
    num_layers: int = 6
    patch_res: int = 2
    num_heads: int = 4
    residual_dropout: float = 0.0


@dataclass(frozen=True)
class UnetConfig:
    architecture: Literal["unet"] = "unet"
    in_channels: int = 3
    out_channels: int = 3
    num_res_blocks: int = 2
    noise_emb_dim: int = 64
    head_dim: int = 64
    num_heads: int = 4
    level_channels: tuple[int, ...] = (128, 256, 512)
    attention_levels: tuple[int, ...] = (2,)
    residual_dropout: float = 0.0


ModelConfig: TypeAlias = TransformerConfig | UnetConfig


@dataclass(frozen=True)
class DenoiserConfig:
    model: ModelConfig
    sigma_data: float = 0.5


def config_from_dict(data: dict[str, Any]) -> DenoiserConfig:
    """Reconstruct a typed config loaded from a checkpoint."""
    model_data = dict(data["model"])
    architecture = model_data.pop("architecture")

    if architecture == "transformer":
        model_config: ModelConfig = TransformerConfig(**model_data)
    elif architecture == "unet":
        model_config = UnetConfig(**model_data)
    else:
        raise ValueError(f"Unknown model architecture: {architecture!r}")

    return DenoiserConfig(
        model=model_config,
        sigma_data=data["sigma_data"],
    )
