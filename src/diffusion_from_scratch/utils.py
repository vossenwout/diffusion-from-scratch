import torch
from pathlib import Path
from torch import Tensor
from torch.utils.data import DataLoader
from torchvision.utils import make_grid
import matplotlib.pyplot as plt


def center_crop(x: Tensor, target_shape: tuple[int, ...]):
    if len(target_shape) != 2:
        raise ValueError("Invalid target_shape")
    if len(x.shape) != 4:
        raise ValueError("Invalid amount of input dims")

    _, _, H, W = x.shape
    TH, TW = target_shape

    top = (H - TH) // 2
    left = (W - TW) // 2

    return x[:, :, top : top + TH, left : left + TW]


def draw_images(images: Tensor):
    images = images.to("cpu")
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


def plot_losses(losses: list[float], run_dir: Path):
    window = min(50, len(losses))
    smoothed = [
        sum(losses[max(0, j - window + 1) : j + 1])
        / len(losses[max(0, j - window + 1) : j + 1])
        for j in range(len(losses))
    ]

    plt.figure()
    plt.plot(losses, alpha=0.25, label="Raw loss")
    plt.plot(smoothed, label=f"{window}-step moving average")
    plt.yscale("log")
    plt.xlabel("Training step")
    plt.ylabel("Weighted MSE")
    plt.legend()
    plt.tight_layout()
    plt.savefig(run_dir / "loss.png")
    plt.close()


def fetch_device() -> torch.device:
    device = torch.device("cpu")
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.mps.is_available():
        device = torch.device("mps")
    return device
