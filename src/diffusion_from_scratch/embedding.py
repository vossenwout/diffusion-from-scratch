import torch
from torch import Tensor
from torch.nn import Module, Sequential, Linear, SiLU


class TwoDimSinPosEncoding(Module):
    def __init__(self, emb_dim: int):
        super().__init__()
        if (
            emb_dim % 4 != 0
        ):  # divisible by 4 as we divide by 2 and we want at least 1 sin and cos applied
            raise ValueError("2d pos encodings require emb_dim to be divisible by 4")
        self.pos_encoding = SinPosEncoding(emb_dim=emb_dim // 2)

    def forward(self, h: Tensor, w: Tensor) -> Tensor:
        # h and w 1d tensor of height and width positions of 2d patch grid
        if h.ndim != 1 or w.ndim != 1:  # currently don't support batch dim
            raise ValueError("Invalid number of w, h dims")
        pos_h = self.pos_encoding(h)[:, None, :].expand(-1, w.size(0), -1)
        pos_w = self.pos_encoding(w)[None, :, :].expand(h.size(0), -1, -1)
        return torch.cat(tensors=(pos_h, pos_w), dim=-1).flatten(0, 1)


class SinPosEncoding(Module):
    def __init__(self, emb_dim: int):
        super().__init__()
        self.register_buffer(
            name="denom",
            tensor=torch.full(size=(emb_dim,), fill_value=10000).pow(
                (torch.arange(start=0, end=emb_dim) // 2) * 2 / emb_dim
            ),
        )
        self.register_buffer(name="idx", tensor=torch.arange(start=0, end=emb_dim))

    def forward(self, x: Tensor) -> Tensor:
        if not (x.ndim == 1 or x.ndim == 2):
            # first dim is batch, potential pos dim for passing multiple pos
            raise ValueError("Invalid number of x dims")

        # make place for the pos encoding
        x = x.unsqueeze(-1)
        sin_emb = x / self.get_buffer("denom")
        return torch.where(
            self.get_buffer("idx") % 2 == 0, sin_emb.sin(), sin_emb.cos()
        )


class NoiseEmbedding(Module):
    def __init__(self, emb_dim: int):
        super().__init__()
        self.sin_pos_encoding = SinPosEncoding(emb_dim=emb_dim)
        self.mlp = Sequential(
            Linear(in_features=emb_dim, out_features=emb_dim * 2),
            SiLU(),
            Linear(in_features=emb_dim * 2, out_features=emb_dim),
        )

    def forward(self, c_noise: Tensor) -> Tensor:
        if c_noise.ndim != 1:
            raise ValueError("c_noise can only have one dimension")
        return self.mlp(self.sin_pos_encoding(c_noise))
