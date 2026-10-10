import torch
from torch import Tensor, nn

from diffusion_from_scratch.config import (
    DDPMConfig,
    EDMConfig,
    FlowMatchingConfig,
    FormulationConfig,
    load_model_config_dict,
    load_formulation_config_dict,
)
from diffusion_from_scratch.sampler import (
    DDPMSampler,
    EDMSampler,
    FlowMatchingSampler,
)
from diffusion_from_scratch.utils import fetch_device, draw_trajectory

MODEL_PATH = "model/2026-10-02_19-28-34/best.pt"


def sample(
    model: nn.Module, noise: Tensor, config: FormulationConfig
) -> tuple[list[Tensor], list[float]]:
    # Edit each branch to experiment with its sampling settings and solver.
    if isinstance(config, EDMConfig):
        sampler = EDMSampler(
            num_steps=50,
            sigma_data=config.sigma_data,
            sigma_min=0.002,
            sigma_max=80,
            rho=7,
        )
        trajectory = sampler.stochastic_heun(
            x=noise,
            model=model,
            S_noise=1.003,
            S_tmin=0.05,
            S_tmax=200,
            S_churn=40,
        )
        return trajectory, sampler.timesteps.cpu().tolist()

    if isinstance(config, DDPMConfig):
        sampler = DDPMSampler(
            num_steps=config.T,
            beta_1=config.beta_1,
            beta_t=config.beta_t,
        )
        trajectory = sampler(x=noise, model=model)
        return trajectory, (sampler.timesteps + 1).cpu().tolist() + [0]

    if isinstance(config, FlowMatchingConfig):
        sampler = FlowMatchingSampler(num_steps=50)
        trajectory = sampler.heun(x=noise, model=model)
        return trajectory, sampler.timesteps.cpu().tolist()

    raise ValueError(f"Unsupported formulation: {type(config).__name__}")


def main():
    device = fetch_device()
    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=True)
    model_config = load_model_config_dict(checkpoint["model_config"])
    formulation_config = load_formulation_config_dict(checkpoint["formulation_config"])

    model = model_config.build().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    noise = torch.randn((1, *checkpoint["image_shape"]), device=device)
    trajectory, timesteps = sample(model, noise, formulation_config)
    draw_trajectory(states=trajectory, sigmas=timesteps)


if __name__ == "__main__":
    main()
