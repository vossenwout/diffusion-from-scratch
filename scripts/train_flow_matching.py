from typing import Protocol
import torch
from torch.optim import AdamW
from torch import Tensor, nn
from diffusion_from_scratch.dataset import get_pokemon_sprites_dataset, split_dataset
from torch.utils.data import DataLoader
from diffusion_from_scratch.diffusion_unet import DiffusionUnet


class CFMLoss:
    def __init__(self, sigma_min: float = 1e-5):
        self.sigma_min = sigma_min

    def _c_flow(self, t: Tensor, x: Tensor, x1: Tensor) -> Tensor:
        t = t[:, None, None, None]
        return ((1 - (1 - self.sigma_min) * t) * x) + (t * x1)

    def __call__(self, images: Tensor, model: nn.Module) -> Tensor:
        x0 = torch.randn_like(images)
        x1 = images
        t = torch.rand(size=(images.size(0),))

        return (
            (
                (
                    model(x=self._c_flow(t=t, x=x0, x1=x1), c_noise=t)
                    - (x1 - ((1 - self.sigma_min) * x0))
                )
                ** 2
            )
            .sum(dim=(1, 2, 3))
            .mean()
        )


dataset = get_pokemon_sprites_dataset(num_samples=16, only_gen2=True, grayscale=True)
train, val = split_dataset(dataset)
train_set = DataLoader(train, batch_size=2)

model = DiffusionUnet(in_channels=1, out_channels=1)
C, H, W = dataset[0][0].shape


def dummy_fm_train():
    lossfn = CFMLoss()
    optimizer = AdamW(model.parameters())
    for images, _ in train_set:
        loss = lossfn(images=images, model=model)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


class ODEFn(Protocol):
    def __call__(self, x: Tensor, t: Tensor) -> Tensor: ...


class FlowMatchingODEFn(ODEFn):
    def __init__(self, model: nn.Module):
        self.model = model

    def __call__(self, x: Tensor, t: Tensor) -> Tensor:
        return self.model(x=x, c_noise=t)


# levels:
# solvers
# samplers that make use of solvers.


def euler(ode_fn: ODEFn, x: Tensor, timesteps: Tensor) -> list[Tensor]:
    trajectory = []
    for i in range(len(timesteps) - 1):
        d = ode_fn(x=x, t=timesteps[i])
        x = x + (timesteps[i + 1] - timesteps[i]) * d
        trajectory.append(x.cpu())
    return trajectory


def heun(ode_fn: ODEFn, x: Tensor, timesteps: Tensor) -> list[Tensor]:
    trajectory = []
    for i in range(len(timesteps) - 1):
        d_i = ode_fn(x=x, t=timesteps[i])
        x_pred = x + (timesteps[i + 1] - timesteps[i]) * d_i
        # in paper of edm they don't apply heun correction if sigma(t_i+1) == 0
        # but don't know what to do here.
        d_i_1 = ode_fn(x=x_pred, t=timesteps[i + 1])
        x = x + (timesteps[i + 1] - timesteps[i]) * ((d_i + d_i_1) / 2)
        trajectory.append(x.cpu())
    return trajectory
