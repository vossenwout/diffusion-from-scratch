import torch
from torch import Tensor
from diffusion_from_scratch.utils import center_crop
from diffusion_from_scratch.diffusion_unet import DiffusionUnet
from torch.nn import MaxPool2d, ConvTranspose2d, Linear, Module

sigma_max = 80
sigma_min = 0.002
rho = 7
N = 10


def edm_time_step(i: int, sigma_max: float, sigma_min: float, rho: float, N: int):
    return (
        sigma_max ** (1 / rho)
        + (i / (N - 1)) * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))
    ) ** rho


time_steps = [
    edm_time_step(i=i, sigma_max=sigma_max, sigma_min=sigma_min, rho=rho, N=N)
    for i in range(N)
]


print(time_steps)
