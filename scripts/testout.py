import torch
from torch import Tensor
from diffusion_from_scratch.utils import center_crop
from torch.nn import MaxPool2d, ConvTranspose2d


torch.manual_seed(7)


a = torch.randn((1, 3, 64, 64))
b = torch.randn((1, 3, 56, 56))


res = torch.concat((center_crop(a, b.shape[2:]), b), dim=1)
print(res.shape)
