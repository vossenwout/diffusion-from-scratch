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


def split_dataset(
    dataset: datasets.ImageFolder,
    val_fraction: float = 0.1,
    generator: torch.Generator | None = None,
) -> tuple[Subset, Subset]:
    """
    Split while keeping regular and shiny forms together in the same split.
    """
    groups: dict[str, list[int]] = {}
    for index, (path, _) in enumerate(dataset.samples):
        identity = Path(path).stem.split("-")[0]
        groups.setdefault(identity, []).append(index)

    identities = list(groups)
    order = torch.randperm(len(identities), generator=generator).tolist()
    num_val = round(len(identities) * val_fraction)
    val_identities = {identities[i] for i in order[:num_val]}
    train_indices = []
    val_indices = []
    for identity, indices in groups.items():
        target = val_indices if identity in val_identities else train_indices
        target.extend(indices)

    return Subset(dataset, train_indices), Subset(dataset, val_indices)


def get_pokemon_sprites_dataset(
    num_samples: int | None = None,
    extra_sprites: bool = True,  # also include fan sprites / fakemon
    grayscale: bool = False,
    generator: torch.Generator | None = None,
) -> datasets.ImageFolder:
    data_dir = Path("./data")

    collection = (
        "pokemon-sprites-gen-2-full-extra"
        if extra_sprites
        else "pokemon-sprites-gen-2-full"
    )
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
    if num_samples is not None:
        indices = torch.randperm(len(dataset), generator=generator)[
            :num_samples
        ].tolist()
        dataset.samples = [dataset.samples[i] for i in indices]
        dataset.imgs = dataset.samples
        dataset.targets = [label for _, label in dataset.samples]
    return dataset
