import torch

beta_1 = 1e-4
beta_t = 0.02
T = 1000

x = torch.linspace(start=beta_1, end=beta_t, steps=T)
t_batch = torch.randint(0, T, (4,))
mask = torch.arange(start=0, end=T)
mask = mask <= t_batch[:, None]
masked = torch.where(mask, x, 1)
res = masked.prod(dim=1)


print(res)


betas = torch.linspace(start=beta_1, end=beta_t, steps=T)
alpha_hat = (1 - betas).cumprod(dim=0)
t_batch = torch.randint(0, T, (4,))
res = alpha_hat[t_batch]
print(res)
