import torch
from torch import Tensor
from diffusion_from_scratch.denoiser import Denoiser
from diffusion_from_scratch.utils import fetch_device, draw_images
from abc import ABC, abstractmethod


MODEL_PATH = "model/2026-09-18_20-49-50/best.pt"
device = fetch_device()
model_checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)

denoiser = Denoiser(in_channels=3, out_channels=3).to(device)
denoiser.load_state_dict(model_checkpoint["model_state_dict"])
denoiser.eval()


class NoiseSchedule(ABC):
    @abstractmethod
    def __call__(self, t: float, device: torch.device) -> Tensor:
        pass


class EDMSchedule(NoiseSchedule):
    def __init__(self):
        pass

    def __call__(self, t: float, device: torch.device) -> Tensor:
        return torch.tensor([t], device=device)


# EDM params
sigma_max = 80
sigma_min = 0.002
rho = 7


def edm_time_step(i: int, sigma_max: float, sigma_min: float, rho: float, N: int):
    return (
        sigma_max ** (1 / rho)
        + (i / (N - 1)) * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))
    ) ** rho


def euler_sampler(
    denoiser: Denoiser,
    noise_schedule: NoiseSchedule,
    time_steps: list[float],
    batch_size: int,
    image_shape: tuple[int, int, int],
    device: torch.device,
):
    with torch.no_grad():
        x_i = noise_schedule(t=time_steps[0], device=device) * torch.randn(
            size=(batch_size, image_shape[0], image_shape[1], image_shape[2]),
            device=device,
        )
        for i in range(len(time_steps) - 1):
            d_i = (
                x_i
                - denoiser(x=x_i, sigma=noise_schedule(t=time_steps[i], device=device))
            ) / time_steps[i]
            x_i = x_i + (time_steps[i + 1] - time_steps[i]) * d_i
        return x_i


N = 5

time_steps = [
    edm_time_step(i=i, sigma_max=sigma_max, sigma_min=sigma_min, rho=rho, N=N)
    for i in range(N)
]
time_steps.append(0.0)  # ! don't forget to include 0 timestep
edm_schedule = EDMSchedule()
image_shape = (3, 32, 32)
sampled_images = euler_sampler(
    denoiser=denoiser,
    noise_schedule=edm_schedule,
    time_steps=time_steps,
    batch_size=1,
    image_shape=image_shape,
    device=device,
)
print(sampled_images.shape)
draw_images(images=sampled_images)
