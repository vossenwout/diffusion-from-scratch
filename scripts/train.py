from torch.utils.data import DataLoader, random_split
from dataclasses import asdict
from pathlib import Path
import torch
from torch import Tensor
from torchvision import datasets, transforms
from diffusion_from_scratch.config import DenoiserConfig, TransformerConfig
from diffusion_from_scratch.denoiser import Denoiser
from diffusion_from_scratch.model_factory import build_denoiser
from torch.optim import Adam
from diffusion_from_scratch.utils import plot_losses
from datetime import datetime
from diffusion_from_scratch.utils import fetch_device

torch.random.manual_seed(7)

device = fetch_device()

#  Elucidating the Design Space of Diffusion-Based Generative Models
P_mean = -1.2
P_std = 1.2
model_config = DenoiserConfig(
    model=TransformerConfig(num_channels=3),
    sigma_data=0.5,
)


full_train_dataset = datasets.CIFAR10(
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

train_dataset, val_dataset = random_split(
    full_train_dataset,
    [49800, 200],
    generator=torch.Generator().manual_seed(7),  # make split reproducable
)

batch_size = 32
train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)


def loss_w(sigma: Tensor, sigma_data: float) -> Tensor:
    return (sigma**2 + sigma_data**2) / (sigma * sigma_data) ** 2


def weighted_mse(loss_w: Tensor, y: Tensor, y_pred: Tensor) -> Tensor:
    return (loss_w * ((y - y_pred) ** 2).sum(dim=(1, 2, 3))).mean()


denoiser = build_denoiser(model_config).to(device)
optimizer = Adam(denoiser.parameters())
n_train_steps = 20000
validation_steps = 500
log_steps = 50
best_val_loss = float("inf")

run_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
run_dir = Path("model") / run_id
run_dir.mkdir(parents=True, exist_ok=True)

train_losses = []
val_losses = []
val_steps = []


def validate(denoiser: Denoiser, val_loader: DataLoader, device: torch.device):
    denoiser.eval()
    total_loss = 0.0
    total_samples = 0
    with torch.no_grad():
        for y, _ in val_loader:
            B, _, _, _ = y.shape
            y = y.to(device)

            sigma = (P_mean + P_std * torch.randn(B, device=device)).exp()
            noise = sigma[:, None, None, None] * torch.randn_like(y, device=device)
            x = y + noise

            y_pred = denoiser(x=x, sigma=sigma)
            loss = weighted_mse(
                loss_w=loss_w(sigma=sigma, sigma_data=denoiser.sigma_data),
                y=y,
                y_pred=y_pred,
            )

            total_loss += loss.item() * B
            total_samples += B
    denoiser.train()
    return total_loss / total_samples


epoch = 0
total_steps = 0
while total_steps < n_train_steps:  # we control this with steps
    epoch += 1
    print(f"Starting epoch: {epoch}")
    for y, _ in train_loader:
        total_steps += 1
        step = total_steps

        B, C, H, W = y.shape
        y = y.to(device)

        # corrupt clean samples by sampling noise
        sigma = (P_mean + P_std * torch.randn(B, device=device)).exp()
        noise = sigma[:, None, None, None] * torch.randn_like(y, device=device)
        x = y + noise

        # predict clean y
        y_pred = denoiser(x=x, sigma=sigma)
        assert y_pred.shape == (B, C, H, W)
        loss = weighted_mse(
            loss_w=loss_w(sigma=sigma, sigma_data=denoiser.sigma_data),
            y=y,
            y_pred=y_pred,
        )

        # optimize
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # training stats
        train_losses.append(loss.item())

        if step % log_steps == 0:
            print(f"step: {step}: train loss = {loss:.4f}")
        # checkpoints
        if step % validation_steps == 0:
            val_loss = validate(denoiser=denoiser, val_loader=val_loader, device=device)
            val_steps.append(step)
            val_losses.append(val_loss)
            print(f"step: {step}: validation loss = {val_loss:.4f}")
            if val_loss < best_val_loss:
                print(f"step: {step}: new best loss!")
                best_val_loss = val_loss
                torch.save(
                    {
                        "checkpoint_version": 1,
                        "model_config": asdict(model_config),
                        "step": step,
                        "model_state_dict": denoiser.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "train_losses": train_losses,
                        "val_losses": val_losses,
                        "val_steps": val_steps,
                        "best_val_loss": best_val_loss,
                    },
                    run_dir / "best.pt",
                )
        if step >= n_train_steps:
            break

plot_losses(
    train_losses=train_losses,
    val_losses=val_losses,
    val_steps=val_steps,
    run_dir=run_dir,
)
