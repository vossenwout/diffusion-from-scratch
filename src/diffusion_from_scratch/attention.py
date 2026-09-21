from torch import Tensor
from torch.nn import Module, Linear


class SelfAttention(Module):
    def __init__(self, embed_dim: int, head_dim: int, num_heads: int):
        """
        Multi-head self-attention with independently configurable head dimension.
        PyTorch's MultiheadAttention derives head_dim as embed_dim // num_heads.
        However, diffusion models can have feature maps with few channels,
        resulting in either a low head count or a small head dimension.
        """
        super().__init__()
        self.head_dim = head_dim
        self.num_heads = num_heads
        self.q_w = Linear(
            in_features=embed_dim, out_features=head_dim * num_heads, bias=False
        )
        self.k_w = Linear(
            in_features=embed_dim, out_features=head_dim * num_heads, bias=False
        )
        self.v_w = Linear(
            in_features=embed_dim, out_features=head_dim * num_heads, bias=False
        )
        self.o_w = Linear(
            in_features=head_dim * num_heads, out_features=embed_dim, bias=False
        )

    def forward(self, x: Tensor) -> Tensor:
        # x: (B, N, embed_dim)
        B, N, _ = x.shape
        q, k, v = self.q_w(x), self.k_w(x), self.v_w(x)
        # (B, H*W, D)
        q, k, v = (
            q.reshape(B, N, self.num_heads, self.head_dim),
            k.reshape(B, N, self.num_heads, self.head_dim),
            v.reshape(B, N, self.num_heads, self.head_dim),
        )
        # (B, N, n_heads, d)
        q, k, v = (
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
        )
        # (B, n_heads, H*W, d)
        attention = (q @ k.transpose(2, 3)) / self.head_dim**0.5
        # (B, n_heads, H*W, H*W)
        attention = attention.softmax(dim=-1)
        attention = attention @ v
        # (B, n_heads, H*W, d)
        attention = attention.transpose(1, 2).reshape(
            B, N, self.num_heads * self.head_dim
        )
        # (B, N, embed_dim)
        return self.o_w(attention)
