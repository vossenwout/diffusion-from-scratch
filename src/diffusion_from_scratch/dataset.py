from pathlib import Path
from zipfile import ZipFile

import torch
from torch.utils.data import Subset
from torchvision.datasets import VisionDataset
from PIL import Image
from torchvision import datasets, transforms


def _rgba_loader(path: str) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGBA")


def _add_white_background(image: Image.Image) -> Image.Image:
    background = Image.new("RGBA", image.size, (255, 255, 255, 255))
    return Image.alpha_composite(background, image).convert("RGB")


def get_cifar_dataset() -> VisionDataset:
    return datasets.CIFAR10(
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


def get_test_pokemon_sprites_dataset(
    image_size: int = 48,
    num_samples: int = 16,
    seed: int = 7,
) -> Subset:
    """Return a fixed small grayscale subset for an overfitting sanity test.

    Images have shape (1, image_size, image_size), normalized to [-1, 1].
    Grayscale preserves shading; it does not threshold to binary black/white.
    """
    dataset = get_pokemon_sprites_dataset()
    dataset.transform = transforms.Compose(
        [
            transforms.Lambda(_add_white_background),
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize(
                (image_size, image_size),
                interpolation=transforms.InterpolationMode.NEAREST,
            ),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),
        ]
    )
    indices = torch.randperm(
        len(dataset), generator=torch.Generator().manual_seed(seed)
    )[:num_samples].tolist()
    return Subset(dataset, indices)


def get_gen_2_pokemon_sprites_dataset(
    num_samples: int = 16,
    seed: int = 7,
) -> Subset:
    """Sample regular and shiny Gen 2 sprites as native 56x56 grayscale.

    Images are normalized to [-1, 1], without resizing.
    """

    data_dir = Path("./data")
    sprites_dir = data_dir / "pokemon-sprites-gen-2"
    if not sprites_dir.is_dir():
        with ZipFile(data_dir / "pokemon-sprites-gen-2.zip") as archive:
            archive.extractall(data_dir)

    dataset = datasets.ImageFolder(
        root=str(sprites_dir),
        loader=_rgba_loader,
        transform=transforms.Compose(
            [
                transforms.Lambda(_add_white_background),
                transforms.Grayscale(num_output_channels=1),
                transforms.ToTensor(),
                transforms.Normalize((0.5,), (0.5,)),
            ]
        ),
    )
    indices = torch.randperm(
        len(dataset), generator=torch.Generator().manual_seed(seed)
    )[:num_samples].tolist()
    return Subset(dataset, indices)


def get_pokemon_sprites_dataset() -> datasets.ImageFolder:
    data_dir = Path("./data")
    sprites_dir = data_dir / "pokemon-sprites"

    if not sprites_dir.is_dir():
        with ZipFile(data_dir / "pokemon-sprites.zip") as archive:
            archive.extractall(data_dir)

    return datasets.ImageFolder(
        root=str(sprites_dir),  # gen 5 sprites
        loader=_rgba_loader,  # want to load it with transparency channel
        transform=transforms.Compose(
            [
                transforms.Lambda(_add_white_background),  # train non transparent
                transforms.ToTensor(),  # [0, 255] -> [0, 1]
                transforms.Normalize((0.5,) * 3, (0.5,) * 3),  # [0, 1] -> [-1, 1]
            ]
        ),
    )
