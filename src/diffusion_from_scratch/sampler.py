from contextlib import contextmanager

import torch
from torch import Tensor, nn
from typing import Protocol
from diffusion_from_scratch.models.edm_denoiser import edm_denoise

""" Sampling diffusion models often requires solving an ODE"""


class ODEFn(Protocol):
    def __call__(self, x: Tensor, t: Tensor, model: nn.Module) -> Tensor: ...


class FlowMatchingODEFn(ODEFn):
    def __init__(self, time_embedding_scale: float):
        self.time_embedding_scale = time_embedding_scale

    def __call__(self, x: Tensor, t: Tensor, model: nn.Module) -> Tensor:
        if t.ndim == 0:
            t = t.expand(x.size(0))
        return model(x=x, c_noise=t * self.time_embedding_scale)


class EDMODEFn(ODEFn):
    def __init__(self, sigma_data: float):
        self.sigma_data = sigma_data

    def __call__(self, x: Tensor, t: Tensor, model: nn.Module) -> Tensor:
        if t.ndim == 0:
            t = t.expand(x.size(0))
        return (
            x - edm_denoise(x=x, model=model, sigma=t, sigma_data=self.sigma_data)
        ) / t[:, None, None, None]


def euler_step(
    ode_fn: ODEFn, x: Tensor, t: Tensor, t_next: Tensor, model: nn.Module
) -> Tensor:
    d = ode_fn(x=x, t=t, model=model)
    return x + ((t_next - t) * d)


def heun_step(
    ode_fn: ODEFn, x: Tensor, t: Tensor, t_next: Tensor, model: nn.Module
) -> Tensor:
    d = ode_fn(x=x, t=t, model=model)
    x_pred = x + (t_next - t) * d
    d_next = ode_fn(x=x_pred, t=t_next, model=model)
    return x + (t_next - t) * ((d + d_next) / 2)


"""Samplers for the different diffusion approaches"""


@contextmanager
def evaluation_mode(model: nn.Module):
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            yield
    finally:
        model.train(was_training)


class DiffusionSampler(Protocol):
    # default sampling method which we can call in training code
    # without knowing specific model
    def __call__(
        self, x: Tensor, model: nn.Module, generator: torch.Generator | None = None
    ) -> list[Tensor]: ...


class FlowMatchingSampler(DiffusionSampler):
    def __init__(self, num_steps: int, time_embedding_scale: float):
        self.ode_fn = FlowMatchingODEFn(time_embedding_scale)
        self.timesteps = torch.linspace(start=0, end=1, steps=num_steps + 1)

    def __call__(
        self, x: Tensor, model: nn.Module, generator: torch.Generator | None = None
    ) -> list[Tensor]:
        return self.euler(x, model=model, generator=generator)

    def euler(
        self,
        x: Tensor,  # random N(0,I)
        model: nn.Module,
        generator: torch.Generator | None = None,
    ) -> list[Tensor]:
        with evaluation_mode(model):
            trajectory = [x.cpu()]
            # make sure timesteps is on same device
            self.timesteps = self.timesteps.to(x.device)
            for i in range(len(self.timesteps) - 1):
                x = euler_step(
                    ode_fn=self.ode_fn,
                    model=model,
                    x=x,
                    t=self.timesteps[i],
                    t_next=self.timesteps[i + 1],
                )
                trajectory.append(x.cpu())
        return trajectory

    def heun(
        self,
        x: Tensor,  # random N(0,I)
        model: nn.Module,
        generator: torch.Generator | None = None,
    ) -> list[Tensor]:
        with evaluation_mode(model):
            trajectory = [x.cpu()]
            # make sure timesteps is on same device
            self.timesteps = self.timesteps.to(x.device)
            for i in range(len(self.timesteps) - 1):
                x = heun_step(
                    ode_fn=self.ode_fn,
                    model=model,
                    x=x,
                    t=self.timesteps[i],
                    t_next=self.timesteps[i + 1],
                )
                trajectory.append(x.cpu())
        return trajectory


class EDMSampler(DiffusionSampler):
    def __init__(
        self,
        num_steps: int,
        sigma_data=0.5,
        sigma_max=80,
        sigma_min=0.002,
        rho=7,
    ):
        self.ode_fn = EDMODEFn(sigma_data=sigma_data)
        if num_steps <= 1:
            raise ValueError("EDM sampling requires num_steps > 1")
        self.timesteps = torch.tensor(
            [
                self._edm_time_step(
                    i=i,
                    sigma_max=sigma_max,
                    sigma_min=sigma_min,
                    rho=rho,
                    N=num_steps,
                )
                for i in range(num_steps)
            ]
            + [0.0],
        )

    def _edm_time_step(
        self, i: int, sigma_max: float, sigma_min: float, rho: float, N: int
    ):
        return (
            sigma_max ** (1 / rho)
            + (i / (N - 1)) * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))
        ) ** rho

    def __call__(
        self, x: Tensor, model: nn.Module, generator: torch.Generator | None = None
    ) -> list[Tensor]:
        return self.euler(x, model=model, generator=generator)

    def euler(
        self,
        x: Tensor,  # random N(0,I)
        model: nn.Module,
        generator: torch.Generator | None = None,
    ) -> list[Tensor]:
        with evaluation_mode(model):
            # make sure timesteps is on same device
            self.timesteps = self.timesteps.to(x.device)
            # edm scales initial noise
            x = x * self.timesteps[0]
            trajectory = [x.cpu()]
            for i in range(len(self.timesteps) - 1):
                x = euler_step(
                    ode_fn=self.ode_fn,
                    model=model,
                    x=x,
                    t=self.timesteps[i],
                    t_next=self.timesteps[i + 1],
                )
                trajectory.append(x.cpu())
        return trajectory

    def _edm_gamma(
        self, t_i: Tensor, N: int, S_tmin: float, S_tmax: float, S_churn: float
    ) -> Tensor:
        return torch.where(
            (S_tmin <= t_i) & (t_i <= S_tmax), min(S_churn / N, 2**0.5 - 1), 0
        )

    def stochastic_heun(
        self,
        x: Tensor,  # random N(0,I)
        model: nn.Module,
        S_noise: float,
        S_tmin: float,
        S_tmax: float,
        S_churn: float,
        generator: torch.Generator | None = None,
    ) -> list[Tensor]:
        """Algorithm 2 from EDM paper"""
        with evaluation_mode(model):
            # make sure timesteps is on same device
            self.timesteps = self.timesteps.to(x.device)
            # edm scales initial noise
            x = x * self.timesteps[0]
            trajectory = [x.cpu()]
            for i in range(len(self.timesteps) - 1):
                eps_i = S_noise * torch.randn(
                    x.shape, device=x.device, dtype=x.dtype, generator=generator
                )
                # select temporarily increase noise level
                t_i_noisy = (
                    self.timesteps[i]
                    + self._edm_gamma(
                        t_i=self.timesteps[i],
                        N=len(self.timesteps) - 1,
                        S_tmin=S_tmin,
                        S_tmax=S_tmax,
                        S_churn=S_churn,
                    )
                    * self.timesteps[i]
                )
                # add new noise to x
                x_noisy = x + ((t_i_noisy**2 - self.timesteps[i] ** 2) ** 0.5) * eps_i
                # take heun step from increased noise level
                if self.timesteps[i + 1] != 0:
                    x = heun_step(
                        ode_fn=self.ode_fn,
                        model=model,
                        x=x_noisy,
                        t=t_i_noisy,
                        t_next=self.timesteps[i + 1],
                    )
                # EDMODEFn divides by t, for last step t==0 so we use euler
                else:
                    x = euler_step(
                        ode_fn=self.ode_fn,
                        model=model,
                        x=x_noisy,
                        t=t_i_noisy,
                        t_next=self.timesteps[i + 1],
                    )
                trajectory.append(x.cpu())
        return trajectory


class DDPMSampler(DiffusionSampler):
    def __init__(
        self,
        num_steps: int,
        beta_1: float = 1e-4,
        beta_t: float = 0.02,
    ):
        if num_steps <= 1:
            raise ValueError("DDPM sampling requires num_steps > 1")
        self.betas = torch.linspace(start=beta_1, end=beta_t, steps=num_steps)
        self.timesteps = torch.arange(start=num_steps - 1, end=-1, step=-1)

    def _alpha(self, t: Tensor) -> Tensor:
        return (1 - self.betas)[t]

    def _alpha_h(self, t: Tensor) -> Tensor:
        return (1 - self.betas).cumprod(dim=0)[t]

    def _posterior_var(self, t: Tensor) -> Tensor:
        # posterior variance == beta_h
        if t == 0:
            # catch t == 0 case else would be t-1 = -1
            # ! we assume every time step the same
            return torch.zeros_like(self.betas[t])
        return ((1 - self._alpha_h(t - 1)) / (1 - self._alpha_h(t))) * self.betas[t]

    def __call__(
        self,
        x: Tensor,  # random N(0, I)
        model: nn.Module,
        generator: torch.Generator | None = None,
    ) -> list[Tensor]:
        with evaluation_mode(model):
            self.betas = self.betas.to(x.device)
            self.timesteps = self.timesteps.to(x.device)
            trajectory = [x.cpu()]
            for t in self.timesteps:
                if t == 0:
                    z = torch.zeros_like(x)
                else:
                    z = torch.randn(
                        x.shape, device=x.device, dtype=x.dtype, generator=generator
                    )
                x = (self._alpha(t) ** -0.5) * (
                    x
                    - (
                        ((1 - self._alpha(t)) / ((1 - self._alpha_h(t)) ** 0.5))
                        * model(x=x, c_noise=t.expand(x.size(0)))
                    )
                ) + (self._posterior_var(t) ** 0.5 * z)
                trajectory.append(x.cpu())
        return trajectory
