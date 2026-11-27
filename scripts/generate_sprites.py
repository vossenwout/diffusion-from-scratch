"""Generate sprites: python scripts/generate_sprites.py --num-sprites 100"""

import argparse
from pathlib import Path
from time import monotonic

import torch
from torchvision.utils import save_image

from inference import MODEL_PATH, sample
from diffusion_from_scratch.config import (
    load_formulation_config_dict,
    load_model_config_dict,
)
from diffusion_from_scratch.utils import fetch_device


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description="Generate individual sprite PNGs.")
    parser.add_argument("--model-path", type=Path, default=Path(MODEL_PATH))
    parser.add_argument("--num-sprites", "-n", type=positive_int, default=100)
    parser.add_argument("--batch-size", type=positive_int, default=1)
    args = parser.parse_args()

    started = monotonic()
    device = fetch_device()
    print(f"Loading {args.model_path} on {device}...", flush=True)
    checkpoint = torch.load(args.model_path, map_location=device, weights_only=True)
    model_config = load_model_config_dict(checkpoint["model_config"])
    formulation_config = load_formulation_config_dict(checkpoint["formulation_config"])
    model = model_config.build().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    output_dir = Path("data/output") / args.model_path.parent.name
    output_dir.mkdir(parents=True, exist_ok=True)
    # Continue numbering on subsequent runs rather than overwriting sprites.
    next_index = max(
        (int(p.stem) for p in output_dir.glob("*.png") if p.stem.isdigit()),
        default=-1,
    ) + 1
    print(
        f"Generating {args.num_sprites} sprites in batches of {args.batch_size} "
        f"-> {output_dir} (loading took {monotonic() - started:.1f}s)",
        flush=True,
    )

    generation_started = monotonic()
    completed = 0
    while completed < args.num_sprites:
        batch_size = min(args.batch_size, args.num_sprites - completed)
        print(f"Sampling sprites {completed + 1}-{completed + batch_size}...", flush=True)
        noise = torch.randn((batch_size, *checkpoint["image_shape"]), device=device)
        trajectory, _ = sample(model, noise, formulation_config)
        images = (trajectory[-1].detach().cpu() * 0.5 + 0.5).clamp(0, 1)
        for image in images:
            save_image(image, output_dir / f"{next_index:06d}.png")
            next_index += 1
        del trajectory, images, noise
        completed += batch_size
        elapsed = monotonic() - generation_started
        eta = elapsed / completed * (args.num_sprites - completed)
        print(
            f"[{completed}/{args.num_sprites}] {completed / args.num_sprites:.0%} | "
            f"elapsed {elapsed:.1f}s | ETA {eta:.1f}s",
            flush=True,
        )

    print(f"Done! Saved {completed} sprites to {output_dir} in {monotonic() - started:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
