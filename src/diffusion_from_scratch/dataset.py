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


def get_pokemon_sprites_dataset(
    num_samples: int | None = None,
    only_gen2: bool = False,
    grayscale: bool = False,
) -> datasets.ImageFolder | Subset:
    """Load native-resolution sprites, optionally as a grayscale subset.

    only_gen2 selects the 56x56 Gen 2 collection (regular and shiny); otherwise
    selects the original Gen 5 collection. Images are normalized to [-1, 1].
    """
    data_dir = Path("./data")
    collection = "pokemon-sprites-gen-2" if only_gen2 else "pokemon-sprites"
    sprites_dir = data_dir / collection
    if not sprites_dir.is_dir():
        with ZipFile(data_dir / f"{collection}.zip") as archive:
            archive.extractall(data_dir)

    image_transforms = [transforms.Lambda(_add_white_background)]
    if grayscale:
        image_transforms.append(transforms.Grayscale(num_output_channels=1))
    channels = 1 if grayscale else 3
    image_transforms.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.5,) * channels, (0.5,) * channels),
        ]
    )
    dataset = datasets.ImageFolder(
        root=str(sprites_dir),
        loader=_rgba_loader,
        transform=transforms.Compose(image_transforms),
    )
    if num_samples is None:
        return dataset

    indices = torch.randperm(len(dataset))[:num_samples].tolist()
    return Subset(dataset, indices)
