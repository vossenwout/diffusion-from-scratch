import torch
from torch import Tensor, nn
from typing import Protocol
from diffusion_from_scratch.models.edm_denoiser import EDMDenoiser

""" Sampling diffusion models often requires solving an ODE"""


class ODEFn(Protocol):
    def __call__(self, x: Tensor, t: Tensor) -> Tensor: ...


class FlowMatchingODEFn(ODEFn):
    def __init__(self, model: nn.Module):
        self.model = model

    def __call__(self, x: Tensor, t: Tensor) -> Tensor:
        if t.ndim == 0:
            t = t.expand(x.size(0))
        return self.model(x=x, c_noise=t)


class EDMODEFn(ODEFn):
    def __init__(self, model: nn.Module, sigma_data: float = 0.5):
        self.denoiser = EDMDenoiser(model=model, sigma_data=sigma_data)

    def __call__(self, x: Tensor, t: Tensor) -> Tensor:
        if t.ndim == 0:
            t = t.expand(x.size(0))
        return (x - self.denoiser(x=x, sigma=t)) / t[:, None, None, None]


def euler_step(ode_fn: ODEFn, x: Tensor, t: Tensor, t_next: Tensor) -> Tensor:
    d = ode_fn(x=x, t=t)
    return x + ((t_next - t) * d)


def heun_step(ode_fn: ODEFn, x: Tensor, t: Tensor, t_next: Tensor) -> Tensor:
    d = ode_fn(x=x, t=t)
    x_pred = x + (t_next - t) * d
    d_next = ode_fn(x=x_pred, t=t_next)
    return x + (t_next - t) * ((d + d_next) / 2)


"""Samplers for the different diffusion approaches"""


class FlowMatchingSampler:
    def __init__(
        self,
        model: nn.Module,
        num_steps: int,
        device: torch.device | None = None,
    ):
        model = model.eval()
        self.ode_fn = FlowMatchingODEFn(model)
        self.timesteps = torch.linspace(
            start=0, end=1, steps=num_steps + 1, device=device
        )

    def euler(
        self,
        x: Tensor,  # random N(0,I)
    ) -> list[Tensor]:
        trajectory = [x.cpu()]
        with torch.no_grad():
            # make sure timesteps is on same device
            self.timesteps = self.timesteps.to(x.device)
            for i in range(len(self.timesteps) - 1):
                x = euler_step(
                    ode_fn=self.ode_fn,
                    x=x,
                    t=self.timesteps[i],
                    t_next=self.timesteps[i + 1],
                )
                trajectory.append(x.cpu())
        return trajectory

    def heun(
        self,
        x: Tensor,  # random N(0,I)
    ) -> list[Tensor]:
        trajectory = [x.cpu()]
        with torch.no_grad():
            # make sure timesteps is on same device
            self.timesteps = self.timesteps.to(x.device)
            for i in range(len(self.timesteps) - 1):
                x = heun_step(
                    ode_fn=self.ode_fn,
                    x=x,
                    t=self.timesteps[i],
                    t_next=self.timesteps[i + 1],
                )
                trajectory.append(x.cpu())
        return trajectory


class EDMSampler:
    def __init__(
        self,
        model: nn.Module,
        num_steps: int,
        sigma_max=80,
        sigma_min=0.002,
        rho=7,
        sigma_data=0.5,
        device: torch.device | None = None,
    ):
        model.eval()
        self.ode_fn = EDMODEFn(model=model, sigma_data=sigma_data)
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
            device=device,
        )

    def _edm_time_step(
        self, i: int, sigma_max: float, sigma_min: float, rho: float, N: int
    ):
        return (
            sigma_max ** (1 / rho)
            + (i / (N - 1)) * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))
        ) ** rho

    def euler(
        self,
        x: Tensor,  # random N(0,I)
    ) -> list[Tensor]:
        with torch.no_grad():
            # make sure timesteps is on same device
            self.timesteps = self.timesteps.to(x.device)
            # edm scales initial noise
            x = x * self.timesteps[0]
            trajectory = [x.cpu()]
            for i in range(len(self.timesteps) - 1):
                x = euler_step(
                    ode_fn=self.ode_fn,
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
        S_noise: float,
        S_tmin: float,
        S_tmax: float,
        S_churn: float,
    ) -> list[Tensor]:
        """Algorithm 2 from EDM paper"""
        with torch.no_grad():
            # make sure timesteps is on same device
            self.timesteps = self.timesteps.to(x.device)
            # edm scales initial noise
            x = x * self.timesteps[0]
            trajectory = [x.cpu()]
            for i in range(len(self.timesteps) - 1):
                eps_i = S_noise * torch.randn_like(x, device=x.device)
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
                        x=x_noisy,
                        t=t_i_noisy,
                        t_next=self.timesteps[i + 1],
                    )
                # EDMODEFn divides by t, for last step t==0 so we use euler
                else:
                    x = euler_step(
                        ode_fn=self.ode_fn,
                        x=x_noisy,
                        t=t_i_noisy,
                        t_next=self.timesteps[i + 1],
                    )
                trajectory.append(x.cpu())
        return trajectory
