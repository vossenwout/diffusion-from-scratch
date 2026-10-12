from typing import Protocol
import torch
from torch import Tensor, nn
from diffusion_from_scratch.models.edm_denoiser import edm_denoise


class DiffusionLoss(Protocol):
    def __call__(
        self, images: Tensor, model: nn.Module, generator: torch.Generator | None = None
    ) -> Tensor: ...


class DDPMLoss(DiffusionLoss):
    """Loss as described in DDPM https://arxiv.org/pdf/2006.11239"""

    def __init__(self, T: int = 1000, beta_1: float = 1e-4, beta_t: float = 0.02):
        self.betas = torch.linspace(start=beta_1, end=beta_t, steps=T)
        self.T = T

    def _alpha_h(self, t: Tensor) -> Tensor:
        return (1 - self.betas).cumprod(dim=0)[t]

    def __call__(
        self, images: Tensor, model: nn.Module, generator: torch.Generator | None = None
    ) -> Tensor:
        self.betas = self.betas.to(images.device)
        t = torch.randint(
            low=0,
            high=self.T,
            size=(images.size(0),),
            device=images.device,
            generator=generator,
        )
        alpha_h = self._alpha_h(t)[:, None, None, None]
        eps = torch.randn(
            images.shape,
            device=images.device,
            dtype=images.dtype,
            generator=generator,
        )
        eps_theta = model(
            x=((alpha_h**0.5) * images) + (((1 - alpha_h) ** 0.5) * eps), c_noise=t
        )
        return ((eps - eps_theta) ** 2).sum(dim=(1, 2, 3)).mean()


class EDMLoss(DiffusionLoss):
    """Loss as described in EDM https://arxiv.org/pdf/2206.00364"""

    def __init__(
        self, p_mean: float = -1.2, p_std: float = 1.2, sigma_data: float = 0.5
    ):
        self.p_mean = p_mean
        self.p_std = p_std
        self.sigma_data = sigma_data

    def __call__(
        self, images: Tensor, model: nn.Module, generator: torch.Generator | None = None
    ) -> Tensor:
        # corrupt clean samples by sampling noise
        sigma = (
            self.p_mean
            + self.p_std
            * torch.randn(
                size=(images.size(0),), device=images.device, generator=generator
            )
        ).exp()
        noise = sigma[:, None, None, None] * torch.randn(
            images.shape,
            device=images.device,
            dtype=images.dtype,
            generator=generator,
        )
        loss_w = (sigma**2 + self.sigma_data**2) / ((sigma * self.sigma_data) ** 2)
        # predict clean image from noisy images
        images_pred = edm_denoise(
            x=images + noise,
            model=model,
            sigma=sigma,
            sigma_data=self.sigma_data,
        )
        # calculate error
        return (loss_w * ((images - images_pred) ** 2).sum(dim=(1, 2, 3))).mean()


class CFMLoss(DiffusionLoss):
    """CFM Loss as described in Flow Matching for Generative Modeling https://arxiv.org/pdf/2210.02747"""

    def __init__(self, sigma_min: float = 1e-5, time_embedding_scale: float = 1000.0):
        self.sigma_min = sigma_min
        self.time_embedding_scale = time_embedding_scale

    def _c_flow(self, t: Tensor, x: Tensor, x1: Tensor) -> Tensor:
        t = t[:, None, None, None]
        return ((1 - (1 - self.sigma_min) * t) * x) + (t * x1)

    def __call__(
        self, images: Tensor, model: nn.Module, generator: torch.Generator | None = None
    ) -> Tensor:
        x0 = torch.randn(
            images.shape,
            device=images.device,
            dtype=images.dtype,
            generator=generator,
        )
        x1 = images
        t = torch.rand(
            size=(images.size(0),), device=images.device, generator=generator
        )

        return (
            (
                (
                    model(
                        x=self._c_flow(t=t, x=x0, x1=x1),
                        c_noise=t * self.time_embedding_scale,
                    )
                    - (x1 - ((1 - self.sigma_min) * x0))
                )
                ** 2
            )
            .sum(dim=(1, 2, 3))
            .mean()
        )
