import torch
from torch.optim import AdamW
from torch import Tensor, nn
from diffusion_from_scratch.dataset import get_pokemon_sprites_dataset, split_dataset
from torch.utils.data import DataLoader
from diffusion_from_scratch.diffusion_unet import DiffusionUnet


dataset = get_pokemon_sprites_dataset(num_samples=16, only_gen2=True, grayscale=True)
train, val = split_dataset(dataset)
train_set = DataLoader(train, batch_size=2)


class DDPMLoss:
    def __init__(self, T: int = 1000, beta_1: float = 1e-4, beta_t: float = 0.02):
        self.betas = torch.linspace(start=beta_1, end=beta_t, steps=T)
        self.T = T

    def _alpha_h(self, t: Tensor) -> Tensor:
        return (1 - self.betas).cumprod(dim=0)[t]

    def __call__(self, images: Tensor, model: nn.Module) -> Tensor:
        t = torch.randint(
            low=0, high=self.T, size=(images.size(0),), device=images.device
        )
        alpha_h = self._alpha_h(t)[:, None, None, None]
        eps = torch.randn_like(images)
        eps_theta = model(
            x=((alpha_h**0.5) * images) + (((1 - alpha_h) ** 0.5) * eps), c_noise=t
        )
        return ((eps - eps_theta) ** 2).sum(dim=(1, 2, 3)).mean()


model = DiffusionUnet(in_channels=1, out_channels=1)
C, H, W = dataset[0][0].shape


def dummy_ddpm_train():
    lossfn = DDPMLoss()
    optimizer = AdamW(model.parameters())
    for images, _ in train_set:
        loss = lossfn(images=images, model=model)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


class DDPMSampler:
    def __init__(self, T: int, beta_1: float = 1e-4, beta_t: float = 0.02):
        self.betas = torch.linspace(start=beta_1, end=beta_t, steps=T)
        self.T = T

    def _alpha(self, t: Tensor) -> Tensor:
        return (1 - self.betas)[t]

    def _alpha_h(self, t: Tensor) -> Tensor:
        return (1 - self.betas).cumprod(dim=0)[t]

    def _posterior_var(self, t: Tensor) -> Tensor:
        # posterior variance == beta_h
        if t[0] == 0:
            # catch t == 0 case else would be t-1 = -1
            # ! we assume every time step the same
            return torch.zeros_like(self.betas[t])
        return ((1 - self._alpha_h(t - 1)) / (1 - self._alpha_h(t))) * self.betas[t]

    def __call__(self, batch_size: int, image_shape: tuple, model: nn.Module) -> Tensor:
        x_t = torch.randn(size=(batch_size, *image_shape))
        t = torch.tensor([self.T])
        for _ in range(self.T):
            t -= 1
            if t == 0:
                z = torch.zeros_like(x_t)
            else:
                z = torch.randn_like(x_t)
            x_t = (self._alpha(t) ** -0.5) * (
                x_t
                - (
                    ((1 - self._alpha(t)) / ((1 - self._alpha_h(t)) ** 0.5))
                    * model(x=x_t, c_noise=t)
                )
            ) + (self._posterior_var(t)[:, None, None, None] ** 0.5 * z)

        return x_t


sampler = DDPMSampler(T=10)


def dummy_ddpm_inference():
    image = sampler(batch_size=1, image_shape=(C, H, W), model=model)


dummy_ddpm_inference()
