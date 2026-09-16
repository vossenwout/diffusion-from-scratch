import torch
from torch import Tensor
from diffusion_from_scratch.utils import center_crop
from torch.nn import MaxPool2d, ConvTranspose2d, Linear, Module


# B -> B x d


class NoiseEmbedding(Module):
    def __init__(self, d: int):
        super().__init__()
        if d <= 0:
            raise ValueError("d must be positive")
        self.d = d
        self.register_buffer(
            name="denom",
            tensor=torch.full(size=(self.d,), fill_value=10000).pow(
                (torch.arange(start=0, end=self.d) // 2) * 2 / self.d
            ),
        )
        self.register_buffer(name="idx", tensor=torch.arange(start=0, end=self.d))

    def forward(self, t: Tensor) -> Tensor:
        if t.ndim != 1:
            raise ValueError("t can only have one dimension")
        emb = t[:, None] / self.get_buffer("denom")
        return torch.where(
            self.get_buffer("idx")[None, :] % 2 == 0, emb.sin(), emb.cos()
        )


emb = NoiseEmbedding(d=10)

t = torch.randint(low=0, high=3, size=(4,))

print(t)
print(emb(t))
