import torch
from torch import Tensor
from diffusion_from_scratch.utils import center_crop
from diffusion_from_scratch.diffusion_unet import DiffusionUnet
from torch.nn import MaxPool2d, ConvTranspose2d, Linear, Module

x = torch.randn((2, 3, 3, 4))
print(x)

a, b, c = (
    x[:, :, 0],
    x[:, :, 1],
    x[:, :, 2],
)

print(a)
