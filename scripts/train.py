from torch.utils.data import DataLoader, random_split
from dataclasses import asdict
from pathlib import Path
import torch
from torch import Tensor
from diffusion_from_scratch.config import (
    DenoiserConfig,
    TransformerConfig,
    config_from_dict,
)
from diffusion_from_scratch.dataset import pokemon_sprite_dataset
from diffusion_from_scratch.denoiser import Denoiser
from diffusion_from_scratch.model_factory import build_denoiser
from torch.optim import Adam
from diffusion_from_scratch.utils import plot_losses
from datetime import datetime
from diffusion_from_scratch.utils import fetch_device

# Training configuration
SEED = 7
RESUME_FROM: Path | None = Path(
    "model/2026-09-25_21-28-28/best.pt"
)  # if filled in we will resume
N_TRAIN_STEPS = 50_000
VALIDATION_STEPS = 500
LOG_STEPS = 50
BATCH_SIZE = 32
VAL_SIZE = 100
LEARNING_RATE = 1e-4

# Elucidating the Design Space of Diffusion-Based Generative Models
P_MEAN = -1.2
P_STD = 1.2

# this is ignore if resume from is filled in
NEW_MODEL_CONFIG = DenoiserConfig(
    model=TransformerConfig(num_channels=3, patch_res=4),
    sigma_data=0.5,
)


torch.random.manual_seed(SEED)
device = fetch_device()
full_train_dataset = pokemon_sprite_dataset

train_size = len(full_train_dataset) - VAL_SIZE
train_dataset, val_dataset = random_split(
    full_train_dataset,
    [train_size, VAL_SIZE],
    generator=torch.Generator().manual_seed(SEED),
)

train_loader = DataLoader(dataset=train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)


def loss_w(sigma: Tensor, sigma_data: float) -> Tensor:
    return (sigma**2 + sigma_data**2) / (sigma * sigma_data) ** 2


def weighted_mse(loss_w: Tensor, y: Tensor, y_pred: Tensor) -> Tensor:
    return (loss_w * ((y - y_pred) ** 2).sum(dim=(1, 2, 3))).mean()


if RESUME_FROM is None:
    model_config = NEW_MODEL_CONFIG
    denoiser = build_denoiser(model_config).to(device)
    optimizer = Adam(denoiser.parameters(), lr=LEARNING_RATE)

    total_steps = 0
    best_val_loss = float("inf")
    train_losses = []
    val_losses = []
    val_steps = []

    run_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = Path("model") / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
else:
    checkpoint = torch.load(RESUME_FROM, map_location=device, weights_only=False)
    model_config = config_from_dict(checkpoint["model_config"])

    denoiser = build_denoiser(model_config).to(device)
    optimizer = Adam(denoiser.parameters(), lr=LEARNING_RATE)
    denoiser.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    total_steps = checkpoint["step"]
    best_val_loss = checkpoint["best_val_loss"]
    train_losses = checkpoint["train_losses"]
    val_losses = checkpoint["val_losses"]
    val_steps = checkpoint["val_steps"]
    run_dir = RESUME_FROM.parent

    print(f"Resuming {run_dir} from step {total_steps}")


def make_checkpoint(
    model_config: DenoiserConfig,
    denoiser: Denoiser,
    optimizer: Adam,
    step: int,
    train_losses: list[float],
    val_losses: list[float],
    val_steps: list[int],
    best_val_loss: float,
) -> dict:
    return {
        "checkpoint_version": 1,
        "model_config": asdict(model_config),
        "step": step,
        "model_state_dict": denoiser.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "train_losses": train_losses,
        "val_losses": val_losses,
        "val_steps": val_steps,
        "best_val_loss": best_val_loss,
    }


def validate(denoiser: Denoiser, val_loader: DataLoader, device: torch.device):
    denoiser.eval()
    total_loss = 0.0
    total_samples = 0
    with torch.no_grad():
        for y, _ in val_loader:
            B, _, _, _ = y.shape
            y = y.to(device)

            sigma = (P_MEAN + P_STD * torch.randn(B, device=device)).exp()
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
while total_steps < N_TRAIN_STEPS:  # we control this with steps
    epoch += 1
    print(f"Starting epoch: {epoch}")
    for y, _ in train_loader:
        total_steps += 1
        step = total_steps

        B, C, H, W = y.shape
        y = y.to(device)

        # corrupt clean samples by sampling noise
        sigma = (P_MEAN + P_STD * torch.randn(B, device=device)).exp()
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

        if step % LOG_STEPS == 0:
            print(f"step: {step}: train loss = {loss:.4f}")
        # checkpoints
        if step % VALIDATION_STEPS == 0:
            val_loss = validate(denoiser=denoiser, val_loader=val_loader, device=device)
            val_steps.append(step)
            val_losses.append(val_loss)
            print(f"step: {step}: validation loss = {val_loss:.4f}")
            is_best = val_loss < best_val_loss
            if is_best:
                print(f"step: {step}: new best loss!")
                best_val_loss = val_loss

            checkpoint = make_checkpoint(
                model_config=model_config,
                denoiser=denoiser,
                optimizer=optimizer,
                step=step,
                train_losses=train_losses,
                val_losses=val_losses,
                val_steps=val_steps,
                best_val_loss=best_val_loss,
            )
            torch.save(checkpoint, run_dir / "latest.pt")
            if is_best:
                torch.save(checkpoint, run_dir / "best.pt")
        if step >= N_TRAIN_STEPS:
            break

plot_losses(
    train_losses=train_losses,
    val_losses=val_losses,
    val_steps=val_steps,
    run_dir=run_dir,
)
