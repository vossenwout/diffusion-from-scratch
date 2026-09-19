import torch
from torch import Tensor
from diffusion_from_scratch.utils import center_crop
from diffusion_from_scratch.diffusion_unet import DiffusionUnet
from torch.nn import MaxPool2d, ConvTranspose2d, Linear, Module

x = torch.arange(0, 20)

x = x.reshape(5, 4)

print(x)
