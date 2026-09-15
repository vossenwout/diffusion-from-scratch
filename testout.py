import torch
from torch import Tensor
from torch.nn import MaxPool2d, ConvTranspose2d


torch.manual_seed(7)


a = torch.randn((1, 3, 64, 64))
b = torch.randn((1, 3, 56, 56))


def center_crop(t: Tensor, target_shape: tuple[int, int]):
    if len(t.shape) != 4:
        raise ValueError("Invalid amount of dims")

    _, _, H, W = t.shape
    TH, TW = target_shape

    top = (H - TH) // 2
    left = (W - TW) // 2

    return t[:, :, top : top + TH, left : left + TW]


res = center_crop(a, b.shape[2:])
print(res.shape)
