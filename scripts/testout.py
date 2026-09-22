from torch.utils.data import DataLoader, random_split
from pathlib import Path
import torch
from torch import Tensor
from torchvision import datasets, transforms
from diffusion_from_scratch.denoiser import Denoiser
from torch.optim import Adam
from diffusion_from_scratch.utils import plot_losses
from datetime import datetime
from diffusion_from_scratch.utils import fetch_device
from torch.utils.data import Dataset
from diffusion_from_scratch.diffusion_transformer import DiffusionTransformer
from diffusion_from_scratch.embedding import SinPosEncoding

torch.random.manual_seed(7)

a = torch.arange(20).reshape(5, 4)
a = a.repeat(4, 1, 1)
print(a.shape)

emb = SinPosEncoding(emb_dim=10)

res = emb(a)
print(res.shape)
