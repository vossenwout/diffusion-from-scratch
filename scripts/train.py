from torch.utils.data import DataLoader
from dataclasses import asdict
from pathlib import Path
import time
import torch
import wandb
from torch import Tensor
from diffusion_from_scratch.config import (
    DenoiserConfig,
    TransformerConfig,
    UnetConfig,
    config_from_dict,
)
from diffusion_from_scratch.dataset import (
    get_pokemon_sprites_dataset,
    split_dataset,
)
from diffusion_from_scratch.denoiser import Denoiser
from diffusion_from_scratch.model_factory import build_denoiser
from torch.optim import AdamW, Adam
from torchvision.utils import make_grid
from diffusion_from_scratch.sampler import EDMSchedule, edm_time_step, euler_sampler
from diffusion_from_scratch.utils import plot_losses
from datetime import datetime
from diffusion_from_scratch.utils import fetch_device
from dotenv import load_dotenv


"""
Train script following train procedure of  
Elucidating the Design Space of Diffusion-Based Generative Models
https://arxiv.org/abs/2206.00364
"""

load_dotenv(".env")

# Training configuration
SEED = 7
RESUME_FROM: Path | None = Path(
    "model/2026-10-04_22-35-03/latest.pt"
)  # if filled in we will resume
# RESUME_FROM: Path | None = None
N_TRAIN_STEPS = 200_000
VALIDATION_STEPS = 1000
VALIDATION_DRAWS = 4
LOG_STEPS = 50
BATCH_SIZE = 16
VAL_FRACTION = 0.1
LEARNING_RATE = 1e-4

# W&B logging
USE_WANDB = True
WANDB_PROJECT = "diffusion-from-scratch"
SAMPLE_EVERY_STEPS = 1000
SAMPLE_BATCH_SIZE = 16
SAMPLE_N_STEPS = 50

# Elucidating the Design Space of Diffusion-Based Generative Models
P_MEAN = -1.2
P_STD = 1.2

# Ignored when resuming from a checkpoint.
NEW_MODEL_CONFIG = DenoiserConfig(
    model=TransformerConfig(num_channels=1, patch_res=2, residual_dropout=0.1),
    sigma_data=0.5,
)
# NEW_MODEL_CONFIG = DenoiserConfig(
#    model=UnetConfig(
#        in_channels=1,
#        out_channels=1,
#        level_channels=(64, 128, 256),
#        residual_dropout=0.1,
#    ),
#    sigma_data=0.5,
# )


torch.random.manual_seed(SEED)
device = fetch_device()
full_train_dataset = get_pokemon_sprites_dataset(only_gen2=True, grayscale=True)

train_dataset, val_dataset = split_dataset(
    full_train_dataset, val_fraction=VAL_FRACTION
)
print(
    f"Dataset split: {len(train_dataset)} training, {len(val_dataset)} validation images"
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
    optimizer = AdamW(denoiser.parameters(), lr=LEARNING_RATE)

    total_steps = 0
    best_val_loss = float("inf")
    train_losses = []
    val_losses = []
    val_steps = []

    run_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = Path("model") / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    print(f"Training new {model_config.model.architecture}")
else:
    checkpoint = torch.load(RESUME_FROM, map_location=device, weights_only=False)
    model_config = config_from_dict(checkpoint["model_config"])

    denoiser = build_denoiser(model_config).to(device)
    optimizer = AdamW(denoiser.parameters(), lr=LEARNING_RATE)
    denoiser.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    total_steps = checkpoint["step"]
    best_val_loss = checkpoint["best_val_loss"]
    train_losses = checkpoint["train_losses"]
    val_losses = checkpoint["val_losses"]
    val_steps = checkpoint["val_steps"]
    run_dir = RESUME_FROM.parent

    print(f"Resuming {run_dir} from step {total_steps}")

wandb_run = None
if USE_WANDB:
    wandb_run = wandb.init(
        project=WANDB_PROJECT,
        id=run_dir.name,
        resume="allow",
        name=run_dir.name,
        config={
            "model": asdict(model_config),
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "optimizer": type(optimizer).__name__,
            "weight_decay": optimizer.param_groups[0]["weight_decay"],
            "target_steps": N_TRAIN_STEPS,
            "validation_steps": VALIDATION_STEPS,
            "validation_draws": VALIDATION_DRAWS,
            "dataset_size": len(full_train_dataset),
            "val_fraction": VAL_FRACTION,
            "train_size": len(train_dataset),
            "val_size": len(val_dataset),
        },
    )


def make_checkpoint(
    model_config: DenoiserConfig,
    denoiser: Denoiser,
    optimizer: Adam,
    step: int,
    train_losses: list[float],
    val_losses: list[float],
    val_steps: list[int],
    best_val_loss: float,
    image_shape: tuple[int, int, int],
) -> dict:
    return {
        "checkpoint_version": 2,
        "image_shape": image_shape,
        "model_config": asdict(model_config),
        "step": step,
        "model_state_dict": denoiser.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "train_losses": train_losses,
        "val_losses": val_losses,
        "val_steps": val_steps,
        "best_val_loss": best_val_loss,
    }


def log_generated_samples(
    denoiser: Denoiser,
    fixed_noise: Tensor,
    image_shape: tuple[int, int, int],
    step: int,
):
    if wandb_run is not None:
        time_steps = [
            edm_time_step(
                i=i,
                sigma_max=80,
                sigma_min=0.002,
                rho=7,
                N=SAMPLE_N_STEPS,
            )
            for i in range(SAMPLE_N_STEPS)
        ]
        time_steps.append(0.0)

        denoiser.eval()
        images, _, _ = euler_sampler(
            denoiser=denoiser,
            noise_schedule=EDMSchedule(),
            time_steps=time_steps,
            batch_size=SAMPLE_BATCH_SIZE,
            image_shape=image_shape,
            device=device,
            initial_noise=fixed_noise,
        )
        denoiser.train()

        images = (images.cpu() * 0.5 + 0.5).clamp(0, 1)
        grid = (make_grid(images, nrow=4) * 255).round().to(torch.uint8)
        wandb_run.log({"samples/generated": wandb.Image(grid)}, step=step)


def validate(denoiser: Denoiser, val_loader: DataLoader, device: torch.device):
    denoiser.eval()
    total_loss = 0.0
    total_samples = 0
    # we want each validation run to sample the same noise to compare checkpoints
    generator = torch.Generator(device=device).manual_seed(SEED)
    with torch.no_grad():
        for y, _ in val_loader:
            B, _, _, _ = y.shape
            y = y.to(device)

            for _ in range(VALIDATION_DRAWS):
                sigma = (
                    P_MEAN + P_STD * torch.randn(B, device=device, generator=generator)
                ).exp()
                noise = sigma[:, None, None, None] * torch.randn(
                    y.shape, device=device, dtype=y.dtype, generator=generator
                )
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
    return total_loss / max(1, total_samples)


image_shape = tuple(full_train_dataset[0][0].shape)
fixed_sample_noise = torch.randn(
    (SAMPLE_BATCH_SIZE, *image_shape),
    generator=torch.Generator().manual_seed(SEED),
).to(device)

log_start = time.perf_counter()
log_loss = 0.0
log_images = 0
log_steps = 0

epoch = 0
while total_steps < N_TRAIN_STEPS:  # we control this with steps
    epoch += 1
    print(f"Starting epoch: {epoch}")
    for y, _ in train_loader:
        total_steps += 1
        step = total_steps

        B, C, H, W = y.shape
        y = y.to(device)

        # Independently flip each training image horizontally with probability 0.5.
        flip_mask = torch.rand(B, device=device) < 0.5
        y = torch.where(flip_mask[:, None, None, None], y.flip(-1), y)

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
        loss_value = loss.item()
        train_losses.append(loss_value)
        log_loss += loss_value
        log_images += B
        log_steps += 1

        if step % LOG_STEPS == 0:
            elapsed = time.perf_counter() - log_start
            mean_loss = log_loss / log_steps
            seconds_per_step = elapsed / log_steps
            images_per_second = log_images / elapsed
            print(
                f"step: {step}: train loss = {mean_loss:.4f}, "
                f"step time = {seconds_per_step:.3f}s, "
                f"images/s = {images_per_second:.1f}"
            )
            if wandb_run is not None:
                wandb_run.log(
                    {
                        "train/loss": mean_loss,
                        "train/seconds_per_step": seconds_per_step,
                        "train/images_per_second": images_per_second,
                        "train/learning_rate": optimizer.param_groups[0]["lr"],
                    },
                    step=step,
                )
            log_start = time.perf_counter()
            log_loss = 0.0
            log_images = 0
            log_steps = 0
        # checkpoints
        if step % VALIDATION_STEPS == 0:
            val_loss = validate(denoiser=denoiser, val_loader=val_loader, device=device)
            val_steps.append(step)
            val_losses.append(val_loss)
            print(f"step: {step}: validation loss = {val_loss:.4f}")
            if wandb_run is not None:
                wandb_run.log(
                    {
                        "validation/loss": val_loss,
                        "validation/best_loss": min(best_val_loss, val_loss),
                    },
                    step=step,
                )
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
                image_shape=image_shape,
            )
            torch.save(checkpoint, run_dir / "latest.pt")
            if is_best:
                torch.save(checkpoint, run_dir / "best.pt")
            # Exclude validation time from training throughput.
            log_start = time.perf_counter()

        if wandb_run is not None and step % SAMPLE_EVERY_STEPS == 0:
            log_generated_samples(
                denoiser=denoiser,
                fixed_noise=fixed_sample_noise,
                image_shape=image_shape,
                step=step,
            )
            # Exclude sampling and upload time from training throughput.
            log_start = time.perf_counter()

        if step >= N_TRAIN_STEPS:
            break

if wandb_run is None:
    plot_losses(
        train_losses=train_losses,
        val_losses=val_losses,
        val_steps=val_steps,
        run_dir=run_dir,
    )
else:
    wandb_run.finish()
