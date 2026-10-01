import torch
from diffusion_from_scratch.config import config_from_dict
from diffusion_from_scratch.model_factory import build_denoiser
from diffusion_from_scratch.utils import fetch_device, draw_trajectory
from diffusion_from_scratch.sampler import (
    EDMSchedule,
    euler_sampler,
    edm_time_step,
    edm_stochastic_sampler,
)

MODEL_PATH = "model/overfit-64-gen2-bw-scale/latest.pt"
device = fetch_device()
model_checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)
model_config = config_from_dict(model_checkpoint["model_config"])
denoiser = build_denoiser(model_config).to(device)
denoiser.load_state_dict(model_checkpoint["model_state_dict"], strict=True)
denoiser.eval()

# EDM params
sigma_max = 80
sigma_min = 0.002
rho = 7
## to finetune experimentally
S_noise = 1.003
S_tmax = 200
S_tmin = 0.05
# S_churn = 40
S_churn = 0

# total sample steps
N = 100

edm_time_steps = [
    edm_time_step(i=i, sigma_max=sigma_max, sigma_min=sigma_min, rho=rho, N=N)
    for i in range(N)
]

edm_time_steps.append(0.0)  # ! don't forget to include 0 timestep

edm_schedule = EDMSchedule()

# sampled_images, trajectory, trajectory_sigmas = euler_sampler(
#    denoiser=denoiser,
#    noise_schedule=edm_schedule,
#    time_steps=edm_time_steps,
#    batch_size=1,
#    image_shape=(3, 32, 32),
#    device=device,
# )

pokemon_image_shape = (1, 56, 56)
cifa_image_shape = (3, 32, 32)

sampled_images, trajectory, trajectory_sigmas = edm_stochastic_sampler(
    denoiser=denoiser,
    time_steps=edm_time_steps,
    N=N,
    S_noise=S_noise,
    S_tmin=S_tmin,
    S_tmax=S_tmax,
    S_churn=S_churn,
    batch_size=1,
    image_shape=pokemon_image_shape,
    device=device,
)

print(sampled_images.shape)
draw_trajectory(states=trajectory, sigmas=trajectory_sigmas)
