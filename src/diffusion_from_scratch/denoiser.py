from torch import Tensor
from torch.nn import Module
from diffusion_from_scratch.diffusion_unet import DiffusionUnet


class Denoiser(Module):
    def __init__(self, in_channels: int, out_channels: int, sigma_data: float = 0.5):
        super().__init__()
        self.sigma_data = sigma_data
        self.unet = DiffusionUnet(in_channels=in_channels, out_channels=out_channels)

    def c_skip(self, sigma: Tensor) -> Tensor:
        return self.sigma_data**2 / (sigma**2 + self.sigma_data**2)

    def c_out(self, sigma: Tensor) -> Tensor:
        return sigma * self.sigma_data / ((self.sigma_data**2 + sigma**2) ** 0.5)

    def c_in(self, sigma: Tensor) -> Tensor:
        return 1 / (sigma**2 + self.sigma_data**2) ** 0.5

    def c_noise(self, sigma: Tensor) -> Tensor:
        return sigma.log() / 4

    def forward(self, x: Tensor, sigma: Tensor) -> Tensor:
        return self.c_skip(sigma=sigma)[:, None, None, None] * x + self.c_out(
            sigma=sigma
        )[:, None, None, None] * self.unet(
            x=self.c_in(sigma=sigma)[:, None, None, None] * x,
            c_noise=self.c_noise(sigma),
        )
