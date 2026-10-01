"""
Script to inspect the dataset.
"""

from diffusion_from_scratch.dataset import get_gen_2_pokemon_sprites_dataset
from diffusion_from_scratch.utils import draw_images
import torch


def main():
    dataset = get_gen_2_pokemon_sprites_dataset()
    images = torch.stack([image for image, _ in dataset])
    print(f"{len(dataset)} sprites; shape: {tuple(images.shape)}")
    draw_images(images)


if __name__ == "__main__":
    main()
