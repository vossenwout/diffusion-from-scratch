from pathlib import Path
from dotenv import load_dotenv
import typer

from diffusion_from_scratch.training import ModelTrainer


def train(
    # model/formulation
    model_config_path: Path = Path("configs/model/transformer.yaml"),
    formulation_config_path: Path = Path("configs/formulation/edm.yaml"),
    resume_from: None | Path = None,
    # train params
    target_step: int = 100_000,
    val_steps: int = 1000,
    val_draws: int = 4,
    log_steps: int = 50,
    batch_size: int = 16,
    val_fraction: float = 0.1,
    lr: float | None = None,
    ema_decay: float | None = None,
    # checkpoints
    model_dir: Path = Path("./model"),
    run_id: None | str = None,
    # dataset (hardcoded pokemon for my setup :))
    gray_scale: bool = False,
    extra_sprites: bool = False,
    num_samples: None | int = None,
    horizontal_flip: bool = True,
    # wandb
    use_wandb: bool = True,
    wandb_project: str = "diffusion-from-scratch",
    sample_steps: int = 1000,
    sample_timesteps: int | None = None,
    # seed
    seed: int = 7,
):
    # Secret loading
    load_dotenv(".env")

    # Init trainer
    trainer = ModelTrainer(
        model_config_path=model_config_path,
        formulation_config_path=formulation_config_path,
        resume_from=resume_from,
        val_steps=val_steps,
        val_draws=val_draws,
        log_steps=log_steps,
        batch_size=batch_size,
        val_fraction=val_fraction,
        lr=lr,
        ema_decay=ema_decay,
        model_dir=model_dir,
        run_id=run_id,
        gray_scale=gray_scale,
        extra_sprites=extra_sprites,
        num_samples=num_samples,
        horizontal_flip=horizontal_flip,
        use_wandb=use_wandb,
        wandb_project=wandb_project,
        sample_steps=sample_steps,
        sample_timesteps=sample_timesteps,
        seed=seed,
    )

    trainer.train(target_step)


if __name__ == "__main__":
    typer.run(train)
