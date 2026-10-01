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


def draw_trajectory(
    states: list[Tensor],
    sigmas: list[float],
    num_snapshots: int = 10,
):
    indices = (
        torch.linspace(0, len(states) - 1, min(num_snapshots, len(states)))
        .round()
        .int()
        .tolist()
    )
    selected_states = [states[i] for i in indices]
    selected_sigmas = [sigmas[i] for i in indices]

    fig, axes = plt.subplots(
        1, len(selected_states), figsize=(2 * len(selected_states), 2.3)
    )
    axes = [axes] if len(selected_states) == 1 else axes

    for axis, state, sigma in zip(axes, selected_states, selected_sigmas):
        image = state[0].permute(1, 2, 0)
        image = (image * 0.5 + 0.5).clamp(0, 1)
        axis.imshow(image, cmap="gray", vmin=0, vmax=1)
        axis.set_title(f"σ={sigma:.3g}")
        axis.axis("off")

    plt.tight_layout()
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


def plot_losses(
    train_losses: list[float],
    val_losses: list[float],
    val_steps: list[int],
    run_dir: Path,
):
    window = min(50, len(train_losses))
    smoothed = [
        sum(train_losses[max(0, j - window + 1) : j + 1])
        / len(train_losses[max(0, j - window + 1) : j + 1])
        for j in range(len(train_losses))
    ]
    train_steps = range(1, len(train_losses) + 1)

    plt.figure()
    plt.plot(train_steps, train_losses, alpha=0.25, label="Training loss")
    plt.plot(train_steps, smoothed, label=f"{window}-step moving average")
    plt.plot(val_steps, val_losses, marker="o", label="Validation loss")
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
