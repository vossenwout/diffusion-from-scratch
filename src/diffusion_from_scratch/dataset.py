from pathlib import Path
from zipfile import ZipFile

from torch.utils.data import Dataset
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


def get_pokemon_sprites_dataset() -> Dataset:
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
