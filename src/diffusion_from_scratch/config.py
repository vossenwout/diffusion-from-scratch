import yaml
from dataclasses import dataclass, asdict
from typing import Any, Literal
from pathlib import Path
from torch import nn
from typing import Protocol
from diffusion_from_scratch.sampler import (
    DiffusionSampler,
    FlowMatchingSampler,
    DDPMSampler,
    EDMSampler,
)
from diffusion_from_scratch.loss import DiffusionLoss, DDPMLoss, EDMLoss, CFMLoss
from diffusion_from_scratch.models.diffusion_transformer import DiffusionTransformer
from diffusion_from_scratch.models.diffusion_unet import DiffusionUnet

# Model configs / actual nn architectures


class ModelConfig(Protocol):
    def build(
        self,
    ) -> nn.Module: ...
    def to_dict(self) -> dict[str, Any]: ...


@dataclass(frozen=True)
class TransformerConfig(ModelConfig):
    architecture: Literal["transformer"] = "transformer"
    num_channels: int = 3
    hidden_dim: int = 256
    num_layers: int = 6
    patch_res: int = 2
    num_heads: int = 4
    residual_dropout: float = 0.0

    def build(
        self,
    ) -> nn.Module:
        return DiffusionTransformer(
            num_channels=self.num_channels,
            hidden_dim=self.hidden_dim,
            num_layers=self.num_layers,
            patch_res=self.patch_res,
            num_heads=self.num_heads,
            residual_dropout=self.residual_dropout,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class UnetConfig(ModelConfig):
    architecture: Literal["unet"] = "unet"
    in_channels: int = 3
    out_channels: int = 3
    num_res_blocks: int = 2
    noise_emb_dim: int = 64
    head_dim: int = 64
    num_heads: int = 4
    level_channels: tuple[int, ...] = (
        128,
        256,
        512,
    )
    attention_levels: tuple[int, ...] = (2,)
    residual_dropout: float = 0.0

    def build(
        self,
    ) -> nn.Module:
        return DiffusionUnet(
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            num_res_blocks=self.num_res_blocks,
            noise_emb_dim=self.noise_emb_dim,
            head_dim=self.head_dim,
            num_heads=self.num_heads,
            level_channels=self.level_channels,
            attention_levels=self.attention_levels,
            residual_dropout=self.residual_dropout,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Diffusion formulations


class FormulationConfig(Protocol):
    def build_sampler(self, num_steps: int) -> DiffusionSampler: ...
    def build_loss(self) -> DiffusionLoss: ...
    def to_dict(self) -> dict[str, Any]: ...


@dataclass(frozen=True)
class DDPMConfig(FormulationConfig):
    architecture: Literal["ddpm"] = "ddpm"
    T: int = 1000
    beta_1: float = 1e-4
    beta_t: float = 0.02

    def build_sampler(self, num_steps: int) -> DDPMSampler:
        if num_steps != self.T:
            raise ValueError(
                f"For standard ddpm sampling num_steps must be == T. But found num_steps={num_steps} and T={self.T}"
            )
        return DDPMSampler(
            num_steps=num_steps,
            beta_1=self.beta_1,
            beta_t=self.beta_t,
        )

    def build_loss(self) -> DiffusionLoss:
        return DDPMLoss(T=self.T, beta_1=self.beta_1, beta_t=self.beta_t)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EDMConfig(FormulationConfig):
    architecture: Literal["edm"] = "edm"
    sigma_data: float = 0.5
    p_mean: float = -1.2
    p_std: float = 1.2
    # sampling timestep params are saved in config to replicate val losses
    # init an EDMSampler yourself to try different timesteps during sampling
    sigma_max: int = 80
    sigma_min: float = 0.002
    rho: int = 7

    def build_sampler(self, num_steps: int) -> EDMSampler:
        return EDMSampler(
            num_steps=num_steps,
            sigma_data=self.sigma_data,
            sigma_max=self.sigma_max,
            sigma_min=self.sigma_min,
            rho=self.rho,
        )

    def build_loss(self) -> DiffusionLoss:
        return EDMLoss(p_mean=self.p_mean, p_std=self.p_std, sigma_data=self.sigma_data)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FlowMatchingConfig(FormulationConfig):
    architecture: Literal["flow_matching"] = "flow_matching"
    sigma_min: float = 1e-5
    time_embedding_scale: float = 1.0  # 1.0 in paper but I also see 1000.0 often

    def build_sampler(self, num_steps: int) -> FlowMatchingSampler:
        return FlowMatchingSampler(
            num_steps=num_steps, time_embedding_scale=self.time_embedding_scale
        )

    def build_loss(self) -> DiffusionLoss:
        return CFMLoss(
            sigma_min=self.sigma_min, time_embedding_scale=self.time_embedding_scale
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Utilitiy methods for loading configs from checkpoint dicts / config yamls


def load_model_config_dict(data: dict[str, Any]) -> ModelConfig:
    model = data["architecture"]
    if model == "transformer":
        model_config = TransformerConfig(**data)
    elif model == "unet":
        model_config = UnetConfig(**data)
    else:
        raise ValueError(f"Unknown model architecture: {model!r}")
    return model_config


def load_formulation_config_dict(data: dict[str, Any]) -> FormulationConfig:
    formulation = data["architecture"]
    if formulation == "ddpm":
        formulation_config = DDPMConfig(**data)
    elif formulation == "edm":
        formulation_config = EDMConfig(**data)
    elif formulation == "flow_matching":
        formulation_config = FlowMatchingConfig(**data)
    else:
        raise ValueError(f"Unknown formulation: {formulation!r}")
    return formulation_config


def load_model_config_yaml(model_config: Path) -> ModelConfig:
    with open(model_config) as f:
        config = yaml.safe_load(f)
    return load_model_config_dict(config["model"])


def load_formulation_config_yaml(formulation_config: Path) -> FormulationConfig:
    with open(formulation_config) as f:
        config = yaml.safe_load(f)
    return load_formulation_config_dict(config["formulation"])
