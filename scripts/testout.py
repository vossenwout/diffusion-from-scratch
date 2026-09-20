import torch
from torch import Tensor
from diffusion_from_scratch.utils import center_crop
from diffusion_from_scratch.diffusion_unet import DiffusionUnet
from torch.nn import MaxPool2d, ConvTranspose2d, Linear, Module


B, C, H, W, P = 1, 1, 8, 8, 2
image = torch.arange(0, C * W * H).reshape(B, C, H, W)


class Tokenizer(Module):
    def __init__(self, num_channels: int, patch_res: int, d_model: int):
        super().__init__()
        self.num_channels = num_channels
        self.patch_res = patch_res
        self.linear = Linear(patch_res**2 * num_channels, d_model)

    def forward(self, x: Tensor) -> Tensor:
        B, C, H, W = x.shape
        if H % self.patch_res != 0 or W % self.patch_res != 0:
            raise ValueError("H, W must be divisible by patch_res")
        if C != self.num_channels:
            raise ValueError("C must be equal to num_channels")
        x = x.reshape(
            B,
            C,
            H // self.patch_res,
            self.patch_res,
            W // self.patch_res,
            self.patch_res,
        )
        x = x.permute(0, 2, 4, 1, 3, 5)
        x = x.reshape(
            B, (H // self.patch_res) * (W // self.patch_res), self.patch_res**2 * C
        )
        return self.linear(x)
