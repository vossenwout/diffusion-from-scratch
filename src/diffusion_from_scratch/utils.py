from torch import Tensor


def center_crop(x: Tensor, target_shape: tuple[int, ...]):
    if len(target_shape) != 2:
        raise ValueError("Invalid target_shape")
    if len(x.shape) != 4:
        raise ValueError("Invalid amount of input dims")

    _, _, H, W = x.shape
    TH, TW = target_shape

    top = (H - TH) // 2
    left = (W - TW) // 2

    return x[:, :, top : top + TH, left : left + TW]
