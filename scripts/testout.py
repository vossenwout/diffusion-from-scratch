import torch
from diffusion_from_scratch.embedding import SinPosEncoding

torch.random.manual_seed(7)

x = torch.arange(20).reshape(5, 4)
x = x.repeat(4, 1, 1)
print(x.shape)
emb = SinPosEncoding(emb_dim=x.size(2))
t = torch.arange(start=0, end=x.size(1))
pos_enc = emb(t)
x = pos_enc + x
