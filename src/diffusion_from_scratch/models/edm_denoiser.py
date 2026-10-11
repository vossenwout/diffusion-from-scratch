from torch import Tensor, nn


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
