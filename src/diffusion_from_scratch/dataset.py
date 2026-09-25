from PIL import Image
from torchvision import datasets, transforms


def _rgba_loader(path: str) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGBA")


def _add_white_background(image: Image.Image) -> Image.Image:
    background = Image.new("RGBA", image.size, (255, 255, 255, 255))
    return Image.alpha_composite(background, image).convert("RGB")


cifar_dataset = datasets.CIFAR10(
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


pokemon_sprite_dataset = datasets.ImageFolder(
    root="./data/pokemon-sprites",  # gen 5 sprites
    loader=_rgba_loader,  # want to load it with transparency channel
    transform=transforms.Compose(
        [
            transforms.Lambda(_add_white_background),  # train non transparent
            transforms.ToTensor(),  # [0, 255] -> [0, 1]
            transforms.Normalize((0.5,) * 3, (0.5,) * 3),  # [0, 1] -> [-1, 1]
        ]
    ),
)
