import torch
from diffusion_from_scratch.embedding import SinPosEncoding

torch.random.manual_seed(7)


hidden_dim = 6
x = torch.arange(24).reshape(4, hidden_dim)
x = x.repeat(4, 1, 1)
print(x.shape)

patch_res = 2

W, H = 4, 4

emb = SinPosEncoding(emb_dim=hidden_dim // 2)

h = torch.arange(H // patch_res)
w = torch.arange(W // patch_res)

emb_h = emb(h)
# h x D//2
emb_w = emb(w)
# w x D//2


emb_h = emb_h[:, None, :].expand(-1, W // patch_res, -1)
emb_w = emb_w[None, :, :].expand(H // patch_res, -1, -1)
# B, W
print(emb_h.shape)
print(emb_w.shape)

res = torch.cat(tensors=(emb_h, emb_w), dim=-1).flatten(0, 1)
print(res)
print(res.shape)
