import torch
from torch import Tensor
from torch.nn import Module, Sequential, Linear, SiLU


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
