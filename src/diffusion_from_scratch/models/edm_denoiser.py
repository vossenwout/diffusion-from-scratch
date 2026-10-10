from torch import Tensor, nn


class EDMDenoiser(nn.Module):
    """
    Denoiser as defined in EDM paper:
    https://arxiv.org/pdf/2206.00364
    """

    def __init__(
        self,
        model: nn.Module,
        sigma_data: float = 0.5,
    ):
        super().__init__()
        self.sigma_data = sigma_data
        self.model = model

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
        )[:, None, None, None] * self.model(
            x=self.c_in(sigma=sigma)[:, None, None, None] * x,
            c_noise=self.c_noise(sigma),
        )


def edm_denoise(
    x: Tensor, model: nn.Module, sigma: Tensor, sigma_data: float
) -> Tensor:
    c_skip = (sigma_data**2 / (sigma**2 + sigma_data**2))[:, None, None, None]
    c_out = (sigma * sigma_data / ((sigma_data**2 + sigma**2) ** 0.5))[
        :, None, None, None
    ]
    c_in = (1 / (sigma**2 + sigma_data**2) ** 0.5)[:, None, None, None]
    c_noise = sigma.log() / 4
    return c_skip * x + c_out * model(x=c_in * x, c_noise=c_noise)
