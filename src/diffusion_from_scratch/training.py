from torch.utils.data import DataLoader
from pathlib import Path
import time
import torch
import wandb
from torch import Tensor
from diffusion_from_scratch.dataset import (
    get_pokemon_sprites_dataset,
    split_dataset,
)
from torch.optim import AdamW
from torchvision.utils import make_grid
from datetime import datetime
from diffusion_from_scratch.utils import fetch_device
from diffusion_from_scratch.config import (
    DDPMConfig,
    load_formulation_config_yaml,
    load_model_config_yaml,
    load_model_config_dict,
    load_formulation_config_dict,
)
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from diffusion_from_scratch.sampler import evaluation_mode


class ModelTrainer:
    def __init__(
        self,
        model_config_path: Path,
        formulation_config_path: Path,
        resume_from: None | Path,
        # train params
        val_steps: int,
        val_draws: int,
        log_steps: int,
        batch_size: int,
        val_fraction: float,
        lr: float | None,
        ema_decay: float | None,
        # checkpoints
        model_dir: Path,
        run_id: None | str,
        # dataset (hardcoded pokemon for my setup :))
        gray_scale: bool,
        num_samples: None | int,
        extra_sprites: bool,
        # wandb
        use_wandb: bool,
        wandb_project: str,
        sample_steps: int,
        sample_timesteps: int | None,
        # seed
        seed: int,
        horizontal_flip: bool = True,
    ):
        self.seed = seed
        self.horizontal_flip = horizontal_flip
        torch.random.manual_seed(seed)
        self.device = fetch_device()

        # Init model, optimizer, training stats... new or from checkpoint
        if resume_from is None:
            self._init_new_run(
                model_config_path=model_config_path,
                formulation_config_path=formulation_config_path,
                model_dir=model_dir,
                run_id=run_id,
                lr=1e-4 if lr is None else lr,
                ema_decay=0.999 if ema_decay is None else ema_decay,
                device=self.device,
            )
        else:
            print("Resuming run, will ignore passed model and formulation config")
            self._init_resumed_run(
                resume_from=resume_from, device=self.device, lr=lr, ema_decay=ema_decay
            )

        dataset_generator = torch.Generator().manual_seed(seed)
        self.batch_size = batch_size
        full_train_dataset = get_pokemon_sprites_dataset(
            num_samples=num_samples,
            extra_sprites=extra_sprites,
            grayscale=gray_scale,
            generator=dataset_generator,
        )
        train_dataset, val_dataset = split_dataset(
            full_train_dataset,
            val_fraction=val_fraction,
            generator=dataset_generator,
        )
        self.train_loader = DataLoader(
            dataset=train_dataset, batch_size=batch_size, shuffle=True
        )
        self.val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        self.image_shape = full_train_dataset[0][0].shape

        # Loss and sampling functions
        self.loss_fn = self.formulation_config.build_loss()
        # edge case for DDPM which requires timesteps to be equal to the config T
        if sample_timesteps is None:
            sample_timesteps = (
                self.formulation_config.T
                if isinstance(self.formulation_config, DDPMConfig)
                else 50
            )
        self.sampler = self.formulation_config.build_sampler(num_steps=sample_timesteps)

        # checkpointing / logging steps steps
        self.val_steps = val_steps
        self.val_draws = val_draws
        self.log_steps = log_steps
        self.sample_steps = sample_steps

        self.wandb_run = None
        if use_wandb:
            self.wandb_run = wandb.init(
                project=wandb_project,
                id=self.run_dir.name,
                resume="allow",
                allow_val_change=True,
                name=self.run_dir.name,
                config={
                    "model": self.model_config.to_dict(),
                    "formulation": self.formulation_config.to_dict(),
                    "batch_size": batch_size,
                    "learning_rate": self.optimizer.param_groups[0]["lr"],
                    "ema_decay": self.ema_decay,
                    "optimizer": type(self.optimizer).__name__,
                    "weight_decay": self.optimizer.param_groups[0]["weight_decay"],
                    "validation_steps": val_steps,
                    "validation_draws": val_draws,
                    "log_steps": log_steps,
                    "val_fraction": val_fraction,
                    "horizontal_flip": horizontal_flip,
                    "extra_sprites": extra_sprites,
                    "datset_size": len(full_train_dataset),
                    "train_size": len(train_dataset),
                    "val_size": len(val_dataset),
                    "image_shape": self.image_shape,
                },
            )

    def _init_new_run(
        self,
        model_config_path: Path,
        formulation_config_path: Path,
        model_dir: Path,
        run_id: None | str,
        lr: float,
        ema_decay: float,
        device: torch.device,
    ):
        self.model_config = load_model_config_yaml(model_config_path)
        self.formulation_config = load_formulation_config_yaml(formulation_config_path)
        self.model = self.model_config.build().to(device)
        self.ema_decay = ema_decay
        self.ema_model = AveragedModel(
            model=self.model,
            device=self.device,
            multi_avg_fn=get_ema_multi_avg_fn(decay=self.ema_decay),
        )
        self.ema_model.requires_grad_(False)
        self.optimizer = AdamW(self.model.parameters(), lr=lr)
        self.step: int = 0
        self.best_val_loss: float = float("inf")
        self.best_ema_val_loss: float = float("inf")
        self.train_losses: list[float] = []
        self.val_losses: list[float] = []
        self.ema_val_losses: list[float] = []
        if run_id is None:
            run_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.run_dir = model_dir / run_id
        self.run_dir.mkdir(parents=True, exist_ok=False)

    def _init_resumed_run(
        self,
        resume_from: Path,
        device: torch.device,
        lr: float | None = None,
        ema_decay: float | None = None,
    ):
        checkpoint = torch.load(resume_from, map_location=device, weights_only=False)
        self.model_config = load_model_config_dict(checkpoint["model_config"])
        self.formulation_config = load_formulation_config_dict(
            checkpoint["formulation_config"]
        )
        self.model = self.model_config.build().to(device)
        self.ema_decay = ema_decay if ema_decay is not None else checkpoint["ema_decay"]
        self.ema_model = AveragedModel(
            model=self.model,
            device=self.device,
            multi_avg_fn=get_ema_multi_avg_fn(decay=self.ema_decay),
        )
        self.ema_model.requires_grad_(False)
        self.optimizer = AdamW(self.model.parameters())
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.ema_model.load_state_dict(checkpoint["ema_model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if lr is not None:
            for group in self.optimizer.param_groups:
                group["lr"] = lr
        self.step = checkpoint["step"]
        self.best_val_loss = checkpoint["best_val_loss"]
        self.best_ema_val_loss = checkpoint["best_ema_val_loss"]
        self.train_losses = checkpoint["train_losses"]
        self.val_losses = checkpoint["val_losses"]
        self.ema_val_losses = checkpoint["ema_val_losses"]
        self.run_dir = resume_from.parent

    def _horizontal_flip(self, images: Tensor) -> Tensor:
        # Dataset augmentation by horizontally flipping with prob 0.5
        flip_mask = torch.rand(images.size(0), device=self.device) < 0.5
        return torch.where(flip_mask[:, None, None, None], images.flip(-1), images)

    def _log_train_stats(
        self, log_start: float, log_steps: int, log_images: int, log_loss: float
    ):
        elapsed = time.perf_counter() - log_start
        mean_loss = log_loss / log_steps
        seconds_per_step = elapsed / log_steps
        images_per_second = log_images / elapsed
        print(
            f"step: {self.step}: train loss = {mean_loss:.4f}, "
            f"step time = {seconds_per_step:.3f}s, "
            f"images/s = {images_per_second:.1f}"
        )
        if self.wandb_run is not None:
            self.wandb_run.log(
                {
                    "train/loss": mean_loss,
                    "train/seconds_per_step": seconds_per_step,
                    "train/images_per_second": images_per_second,
                    "train/learning_rate": self.optimizer.param_groups[0]["lr"],
                },
                step=self.step,
            )

    def _calculate_val_loss(self, use_ema_model: bool = False) -> float:
        model = self.model
        if use_ema_model:
            model = self.ema_model

        # sample the same noise each val run to compare checkpoints
        generator = torch.Generator(device=self.device).manual_seed(self.seed)

        # Validate model against holdout validation set
        total_loss = 0.0
        total_samples = 0

        with evaluation_mode(model):
            for images, _ in self.val_loader:
                images = images.to(self.device)
                for _ in range(self.val_draws):
                    loss = self.loss_fn(images=images, model=model, generator=generator)
                    total_loss += loss.item() * images.size(0)
                    total_samples += images.size(0)

        return total_loss / max(1, total_samples)

    def _validate_model(self):
        val_loss = self._calculate_val_loss(use_ema_model=False)
        ema_val_loss = self._calculate_val_loss(use_ema_model=True)

        self.val_losses.append(val_loss)
        self.ema_val_losses.append(ema_val_loss)
        print(f"step: {self.step}: validation loss = {val_loss:.4f}")
        print(f"step: {self.step}: ema_validation loss = {ema_val_loss:.4f}")

        # log new validation loss
        if self.wandb_run is not None:
            self.wandb_run.log(
                {
                    "validation/loss": val_loss,
                    "validation/best_loss": min(self.best_val_loss, val_loss),
                    "validation/ema_loss": ema_val_loss,
                    "validation/ema_best_loss": min(
                        self.best_ema_val_loss, ema_val_loss
                    ),
                },
                step=self.step,
            )

        # log best / latest checkpoint
        is_best = val_loss < self.best_val_loss
        if is_best:
            print(f"step: {self.step}: new best loss!")
            self.best_val_loss = val_loss

        is_best_ema = ema_val_loss < self.best_ema_val_loss
        if is_best_ema:
            print(f"step: {self.step}: new best ema loss!")
            self.best_ema_val_loss = ema_val_loss

        checkpoint = {
            "checkpoint_version": 2,
            "image_shape": self.image_shape,
            "model_config": self.model_config.to_dict(),
            "formulation_config": self.formulation_config.to_dict(),
            "step": self.step,
            "model_state_dict": self.model.state_dict(),
            "ema_model_state_dict": self.ema_model.state_dict(),
            "ema_decay": self.ema_decay,
            "optimizer_state_dict": self.optimizer.state_dict(),
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
            "best_val_loss": self.best_val_loss,
            "ema_val_losses": self.ema_val_losses,
            "best_ema_val_loss": self.best_ema_val_loss,
        }
        torch.save(checkpoint, self.run_dir / "latest.pt")
        if is_best_ema:
            torch.save(checkpoint, self.run_dir / "best.pt")

    def sample_images(self, fixed_sample_noise: Tensor):
        if self.wandb_run is not None:
            for variant, model in [("", self.model), ("ema-", self.ema_model)]:
                generator = torch.Generator(device=self.device).manual_seed(self.seed)
                images = self.sampler(
                    x=fixed_sample_noise, model=model, generator=generator
                )[-1]
                images = (images.cpu() * 0.5 + 0.5).clamp(0, 1)
                grid = (make_grid(images, nrow=4) * 255).round().to(torch.uint8)
                self.wandb_run.log(
                    {f"samples/{variant}generated": wandb.Image(grid)}, step=self.step
                )

    def train(self, target_step: int):
        fixed_sample_noise = torch.randn(
            (self.batch_size, *self.image_shape),
            generator=torch.Generator().manual_seed(self.seed),
        ).to(self.device)

        log_start = time.perf_counter()
        log_loss = 0.0
        log_images = 0
        log_steps = 0

        epoch = 0
        while self.step < target_step:
            epoch += 1
            print(f"Starting epoch: {epoch}")
            for images, _ in self.train_loader:
                # dataset augmentation
                images = images.to(self.device)
                if self.horizontal_flip:
                    images = self._horizontal_flip(images)

                # optimize model
                loss = self.loss_fn(images=images, model=self.model)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                self.ema_model.update_parameters(self.model)
                self.step += 1

                # update training stats
                loss_value = loss.item()
                self.train_losses.append(loss_value)
                log_loss += loss_value
                log_images += images.size(0)
                log_steps += 1

                # log train stats
                if self.step % self.log_steps == 0:
                    self._log_train_stats(
                        log_start=log_start,
                        log_steps=log_steps,
                        log_images=log_images,
                        log_loss=log_loss,
                    )
                    log_start = time.perf_counter()
                    log_loss = 0.0
                    log_images = 0
                    log_steps = 0

                # validate / checkpoint model
                if self.step % self.val_steps == 0:
                    self._validate_model()
                    log_start = time.perf_counter()

                # sample images to track progress in wandb
                if self.wandb_run is not None and self.step % self.sample_steps == 0:
                    self.sample_images(fixed_sample_noise)
                    log_start = time.perf_counter()

                if self.step >= target_step:
                    break

        if self.wandb_run is not None:
            self.wandb_run.finish()
