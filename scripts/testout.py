import torch
from torch import Tensor
from diffusion_from_scratch.utils import center_crop
from diffusion_from_scratch.diffusion_unet import DiffusionUnet
from torch.nn import (
    MaxPool2d,
    ConvTranspose2d,
    Linear,
    Module,
    Sequential,
    init,
    MultiheadAttention,
)

a = torch.arange(0, 20).reshape(2, 5, 2)
print(a)

b = torch.arange(0, 4).reshape(2, 1, 2)
print(b)

print(a + b)
