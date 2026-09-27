import torch
from torch import Tensor
from diffusion_from_scratch.denoiser import Denoiser
from abc import ABC, abstractmethod


class NoiseSchedule(ABC):
    @abstractmethod
    def __call__(self, t: float, device: torch.device) -> Tensor:
        pass


class EDMSchedule(NoiseSchedule):
    def __init__(self):
        pass

    def __call__(self, t: float, device: torch.device) -> Tensor:
        return torch.tensor([t], device=device)


def edm_time_step(i: int, sigma_max: float, sigma_min: float, rho: float, N: int):
    return (
        sigma_max ** (1 / rho)
        + (i / (N - 1)) * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))
    ) ** rho


def euler_sampler(
    denoiser: Denoiser,
    noise_schedule: NoiseSchedule,
    time_steps: list[float],
    batch_size: int,
    image_shape: tuple[int, int, int],
    device: torch.device,
    initial_noise: Tensor | None = None,
) -> tuple[Tensor, list[Tensor], list[float]]:
    with torch.no_grad():
        expected_shape = (batch_size, *image_shape)
        if initial_noise is None:
            initial_noise = torch.randn(size=expected_shape, device=device)
        elif initial_noise.shape != expected_shape:
            raise ValueError(
                f"initial_noise must have shape {expected_shape}, "
                f"got {tuple(initial_noise.shape)}"
            )
        x_i = noise_schedule(t=time_steps[0], device=device) * initial_noise.to(device)
        trajectory = [x_i.cpu()]
        trajectory_sigmas = [time_steps[0]]

        for i in range(len(time_steps) - 1):
            d_i = (
                x_i
                - denoiser(x=x_i, sigma=noise_schedule(t=time_steps[i], device=device))
            ) / time_steps[i]
            x_i = x_i + (time_steps[i + 1] - time_steps[i]) * d_i
            trajectory.append(x_i.cpu())
            trajectory_sigmas.append(time_steps[i + 1])

        return x_i, trajectory, trajectory_sigmas


def _edm_gamma(
    t_i: float, N: int, S_tmin: float, S_tmax: float, S_churn: float
) -> float:
    if S_tmin <= t_i <= S_tmax:
        return min(S_churn / N, 2**0.5 - 1)
    return 0


def edm_stochastic_sampler(
    denoiser: Denoiser,
    time_steps: list[float],
    N: int,
    S_noise: float,
    S_tmin: float,
    S_tmax: float,
    S_churn: float,
    batch_size: int,
    image_shape: tuple[int, int, int],
    device: torch.device,
    initial_noise: Tensor | None = None,
) -> tuple[Tensor, list[Tensor], list[float]]:
    with torch.no_grad():
        expected_shape = (batch_size, *image_shape)
        if initial_noise is None:
            initial_noise = torch.randn(size=expected_shape, device=device)
        elif initial_noise.shape != expected_shape:
            raise ValueError(
                f"initial_noise must have shape {expected_shape}, "
                f"got {tuple(initial_noise.shape)}"
            )
        x_i = time_steps[0] * initial_noise.to(device)
        trajectory = [x_i.cpu()]
        trajectory_sigmas = [time_steps[0]]

        for i in range(len(time_steps) - 1):
            eps_i = S_noise * torch.randn(
                size=(batch_size, image_shape[0], image_shape[1], image_shape[2]),
                device=device,
            )
            t_hat_i = (
                time_steps[i]
                + _edm_gamma(
                    t_i=time_steps[i],
                    N=N,
                    S_tmin=S_tmin,
                    S_tmax=S_tmax,
                    S_churn=S_churn,
                )
                * time_steps[i]
            )  # select temporarily increase noise lve t_hat_i
            x_hat_i = (
                x_i + ((t_hat_i**2 - time_steps[i] ** 2) ** 0.5) * eps_i
            )  # add new noise

            d_i = (
                x_hat_i
                - denoiser(
                    x=x_hat_i,
                    sigma=torch.full(
                        size=(batch_size,), fill_value=t_hat_i, device=device
                    ),
                )
            ) / t_hat_i
            x_i_1 = x_hat_i + (time_steps[i + 1] - t_hat_i) * d_i

            if time_steps[i + 1] != 0:
                d_i_1 = (
                    x_i_1
                    - denoiser(
                        x=x_i_1,
                        sigma=torch.full(
                            size=(batch_size,),
                            fill_value=time_steps[i + 1],
                            device=device,
                        ),
                    )
                ) / time_steps[i + 1]
                x_i_1 = x_hat_i + (time_steps[i + 1] - t_hat_i) * (
                    d_i / 2 + d_i_1 / 2
                )  # apply 2nd order correction
            trajectory.append(x_i_1.cpu())
            trajectory_sigmas.append(time_steps[i + 1])

            x_i = x_i_1

        return x_i, trajectory, trajectory_sigmas
