"""
Script to inspect the dataset.
"""

from diffusion_from_scratch.dataset import get_pokemon_sprites_dataset
from diffusion_from_scratch.utils import draw_images
import torch


def main():
    torch.manual_seed(7)
    dataset = get_pokemon_sprites_dataset(
        num_samples=64, only_gen2=False, grayscale=True
    )
    images = torch.stack([dataset[i][0] for i in range(min(16, len(dataset)))])
    print(f"{len(dataset)} sprites; shape: {tuple(images.shape)}")
    draw_images(images)


if __name__ == "__main__":
    main()
