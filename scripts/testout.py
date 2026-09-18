import torch
from torch import Tensor
from diffusion_from_scratch.utils import center_crop
from diffusion_from_scratch.diffusion_unet import DiffusionUnet
from torch.nn import MaxPool2d, ConvTranspose2d, Linear, Module

model = DiffusionUnet(in_channels=3, out_channels=3)

x = torch.randn(8, 3, 32, 32)
c_noise = torch.randn(8)

y = model(x=x, c_noise=c_noise)

print(y.shape)
