import torch
from diffusion_from_scratch.unet import Unet

device = torch.device("cpu")
if torch.mps.is_available():
    torch.device("mps")
    print("Using MPS")

unet = Unet(in_channels=1, out_channels=3).to(device)

B, C, H, W = 8, 1, 572, 572
dummy_input = torch.randn((B, C, H, W), device=device)

res = unet(dummy_input)
print(res.shape)
