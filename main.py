from torch.utils.data import DataLoader
import torch
from torch import Tensor
from torchvision import datasets, transforms
from torchvision.utils import make_grid
import matplotlib.pyplot as plt

torch.random.manual_seed(7)


def draw_images(images: Tensor):
    images = (images * 0.5) + 0.5
    grid = make_grid(images[:16], nrow=4)
    plt.imshow(grid.permute(1, 2, 0).clamp(0, 1))
    plt.axis("off")
    plt.show()


def print_stats(data_loader: DataLoader):
    data_iterator = iter(data_loader)
    sample_tuple: tuple[Tensor, Tensor] = next(data_iterator)
    images, _ = sample_tuple
    print(images.shape)

    # 3 x 32 x 32
    print(images.max())
    print(images.min())
    print(images.mean())
    print(images.std())
    images.min()


#  Elucidating the Design Space of Diffusion-Based Generative Models
P_mean = -1.2
P_std = 1.2
sigma_data = 0.5


train_dataset = datasets.CIFAR10(
    root="./data",
    train=True,
    download=True,
    transform=transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.5,) * 3, (0.5,) * 3),
        ]
    ),
)

data_loader = DataLoader(dataset=train_dataset, batch_size=8)


def c_skip(sigma: Tensor, sigma_data: float = sigma_data) -> Tensor:
    return sigma_data**2 / (sigma**2 + sigma_data**2)


def c_out(sigma: Tensor, sigma_data: float = sigma_data) -> Tensor:
    return sigma * sigma_data / ((sigma_data**2 + sigma**2) ** 0.5)


def c_in(sigma: Tensor, sigma_data: float = sigma_data) -> Tensor:
    return 1 / (sigma**2 + sigma_data**2) ** 0.5


def c_noise(sigma: Tensor) -> Tensor:
    return sigma.log() / 4


def F_theta(x: Tensor, sigma: Tensor) -> Tensor:
    return torch.zeros_like(x)


def D_theta(x: Tensor, sigma: Tensor) -> Tensor:
    return c_skip(sigma=sigma)[:, None, None, None] * x + c_out(sigma=sigma)[
        :, None, None, None
    ] * F_theta(x=c_in(sigma=sigma)[:, None, None, None] * x, sigma=c_noise(sigma))


def loss_w(sigma: Tensor, sigma_data: float = sigma_data) -> Tensor:
    return (sigma**2 + sigma_data**2) / (sigma * sigma_data) ** 2


def weighted_mse(loss_w: Tensor, y: Tensor, y_pred: Tensor) -> Tensor:
    return (loss_w * ((y - y_pred) ** 2).sum(dim=(1, 2, 3))).mean()


for y, _ in data_loader:
    y: Tensor
    B, C, H, W = y.shape

    # corrupt clean samples by sampling noise
    sigma = (P_mean + P_std * torch.randn(B)).exp()
    noise = sigma[:, None, None, None] * torch.randn_like(y)
    x = y + noise

    # predict clean y
    y_pred = D_theta(x=x, sigma=sigma)
    assert y_pred.shape == (B, C, H, W)
    test = loss_w(sigma=sigma)

    loss = weighted_mse(loss_w=loss_w(sigma=sigma), y=y, y_pred=y_pred)
    print(loss)
    break
