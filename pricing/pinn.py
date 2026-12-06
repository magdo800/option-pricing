"""Physics-informed neural network for the Black–Scholes PDE, with volatility as an input.

One trained network prices European calls across a box of (moneyness, expiry, volatility):
a "solution bundle" over sigma. Puts follow exactly from put–call parity.

Non-dimensional variables: x = S / K, tau = T (time to expiry), v = V / K. The PDE is

    v_tau = (sigma^2 / 2) x^2 v_xx + r x v_x - r v,     v(x, 0) = max(x - 1, 0),

with r fixed at training time.

The payoff kink is the hard part. Autograd sees v_xx = 0 on both sides of a ReLU kink, so
an ansatz "payoff + network" converges to the zero-volatility solution, which has zero
residual almost everywhere; a smooth network with a soft payoff loss cannot resolve the
kink either (spectral bias). Instead the kink is removed analytically (singularity
subtraction):

    v(x, tau, sigma) = B(x, tau, sigma) + tau * N(x, tau, sigma),
    B = w (z Phi(z) + phi(z)),   w = sigma sqrt(tau),   z = (x - 1) / w,

where B is the normal-model (Bachelier) call. B equals the payoff at tau = 0 and solves
B_tau = (sigma^2 / 2) B_xx exactly, so its Black–Scholes residual,
(sigma^2 / 2)(1 - x^2) B_xx - r x B_x + r B, is bounded (the 1/sqrt(tau) singular parts
cancel). The network N therefore learns a smooth remainder, and the payoff holds
exactly (a hard constraint). B is not the Black–Scholes price; the network must learn
the difference from the PDE alone.

Loss = mean squared PDE residual on random collocation points
       + BOUNDARY_WEIGHT * mean squared mismatch with v(x_max, tau) = x_max - e^{-r tau}.
(At x = 0 the PDE degenerates to v_tau = -r v, so the residual itself enforces v = 0.)
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch import nn

OptionType = Literal["call", "put"]
DEFAULT_WEIGHTS = Path(__file__).parent / "weights" / "pinn_call.pt"
MIN_TAU = 1e-6  # keeps w = sigma sqrt(tau) away from 0 inside B
INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


@dataclass(frozen=True)
class PINNConfig:
    """Training domain, architecture and optimiser settings."""

    r: float = 0.05
    x_max: float = 4.0  # far-field boundary in S/K
    tau_max: float = 1.0
    sigma_min: float = 0.1
    sigma_max: float = 0.5
    hidden: int = 64
    depth: int = 4
    n_collocation: int = 4096
    n_boundary: int = 256
    boundary_weight: float = 10.0
    near_strike_fraction: float = 0.5  # share of collocation points concentrated around x = 1
    near_strike_width: float = 0.3
    adam_epochs: int = 6000
    adam_lr: float = 2e-3
    lbfgs_iterations: int = 500  # per round
    lbfgs_rounds: int = 4  # fresh collocation points each round
    seed: int = 0


@dataclass
class TrainingHistory:
    loss: list[float] = field(default_factory=list)
    seconds: float = 0.0


def bachelier_call(x: torch.Tensor, tau: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Normal-model call w (z Phi(z) + phi(z)) with w = sigma sqrt(tau), z = (x - 1) / w."""
    w = sigma * torch.sqrt(tau.clamp_min(MIN_TAU))
    z = (x - 1.0) / w
    cdf = 0.5 * (1.0 + torch.erf(z / math.sqrt(2.0)))
    pdf = INV_SQRT_2PI * torch.exp(-0.5 * z**2)
    return torch.where(tau > 0, w * (z * cdf + pdf), torch.relu(x - 1.0))  # exact payoff at expiry


class BlackScholesPINN(nn.Module):
    """tanh MLP on scaled (x, tau, sigma); output v = Bachelier call + tau * network."""

    def __init__(self, config: PINNConfig = PINNConfig()) -> None:
        super().__init__()
        self.config = config
        layers: list[nn.Module] = [nn.Linear(3, config.hidden), nn.Tanh()]
        for _ in range(config.depth - 1):
            layers += [nn.Linear(config.hidden, config.hidden), nn.Tanh()]
        layers.append(nn.Linear(config.hidden, 1))
        self.net = nn.Sequential(*layers)
        for module in self.net:
            if isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
                nn.init.zeros_(module.bias)

    def _scale(self, x: torch.Tensor, tau: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        """Map each input to [-1, 1] for well-conditioned training."""
        c = self.config
        return torch.stack(
            [
                2.0 * x / c.x_max - 1.0,
                2.0 * tau / c.tau_max - 1.0,
                2.0 * (sigma - c.sigma_min) / (c.sigma_max - c.sigma_min) - 1.0,
            ],
            dim=-1,
        )

    def forward(self, x: torch.Tensor, tau: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        remainder = self.net(self._scale(x, tau, sigma)).squeeze(-1)
        return bachelier_call(x, tau, sigma) + tau * remainder


def pde_residual(model: nn.Module, x: torch.Tensor, tau: torch.Tensor, sigma: torch.Tensor,
                 r: float) -> torch.Tensor:
    """Pointwise residual v_tau - (sigma^2/2) x^2 v_xx - r x v_x + r v, via autograd."""
    x = x.detach().requires_grad_(True)
    tau = tau.detach().requires_grad_(True)
    v = model(x, tau, sigma)
    v_x, v_tau = torch.autograd.grad(v.sum(), (x, tau), create_graph=True)
    v_xx = torch.autograd.grad(v_x.sum(), x, create_graph=True)[0]
    return v_tau - 0.5 * sigma**2 * x**2 * v_xx - r * x * v_x + r * v


def _uniform(n: int, lo: float, hi: float, gen: torch.Generator) -> torch.Tensor:
    return lo + (hi - lo) * torch.rand(n, generator=gen)


def _sample_collocation(c: PINNConfig, gen: torch.Generator) -> tuple[torch.Tensor, ...]:
    n = c.n_collocation
    n_near = int(c.near_strike_fraction * n)
    x_near = 1.0 + c.near_strike_width * torch.randn(n_near, generator=gen)
    x = torch.cat([_uniform(n - n_near, 0.0, c.x_max, gen), x_near]).clamp(0.0, c.x_max)
    tau = _uniform(n, MIN_TAU, c.tau_max, gen)
    sigma = _uniform(n, c.sigma_min, c.sigma_max, gen)
    return x, tau, sigma


def _sample_boundary(c: PINNConfig, gen: torch.Generator) -> tuple[torch.Tensor, ...]:
    n = c.n_boundary
    return (torch.full((n,), c.x_max), _uniform(n, 0.0, c.tau_max, gen),
            _uniform(n, c.sigma_min, c.sigma_max, gen))


def _loss(model: BlackScholesPINN, gen: torch.Generator) -> torch.Tensor:
    c = model.config
    residual = pde_residual(model, *_sample_collocation(c, gen), r=c.r)
    xb, taub, sigmab = _sample_boundary(c, gen)
    far_field = model(xb, taub, sigmab) - (xb - torch.exp(-c.r * taub))
    return (residual**2).mean() + c.boundary_weight * (far_field**2).mean()


def train(config: PINNConfig = PINNConfig(), verbose: bool = True,
          log_every: int = 500) -> tuple[BlackScholesPINN, TrainingHistory]:
    """Adam with a cosine-annealed learning rate on fresh random points each epoch,
    then L-BFGS on one fixed point set to polish the solution."""
    torch.manual_seed(config.seed)
    gen = torch.Generator().manual_seed(config.seed)
    model = BlackScholesPINN(config)
    history = TrainingHistory()
    start = time.perf_counter()

    adam = torch.optim.Adam(model.parameters(), lr=config.adam_lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(adam, T_max=max(config.adam_epochs, 1))
    for epoch in range(1, config.adam_epochs + 1):
        adam.zero_grad()
        loss = _loss(model, gen)
        loss.backward()
        adam.step()
        schedule.step()
        history.loss.append(loss.item())
        if verbose and epoch % log_every == 0:
            print(f"  Adam {epoch:6d}/{config.adam_epochs}  loss {loss.item():.3e}  "
                  f"t={time.perf_counter() - start:.0f}s")

    for round_ in range(1, config.lbfgs_rounds + 1):
        if config.lbfgs_iterations == 0:
            break
        fixed_points = gen.get_state()
        lbfgs = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=config.lbfgs_iterations,
                                  history_size=50, tolerance_grad=1e-12, tolerance_change=1e-14,
                                  line_search_fn="strong_wolfe")

        def closure() -> torch.Tensor:
            gen.set_state(fixed_points)  # same points at every evaluation within a round
            lbfgs.zero_grad()
            loss = _loss(model, gen)
            loss.backward()
            history.loss.append(loss.item())
            return loss

        lbfgs.step(closure)
        _loss(model, gen)  # advance the generator so the next round sees new points
        if verbose:
            print(f"  L-BFGS round {round_}/{config.lbfgs_rounds}  loss {history.loss[-1]:.3e}  "
                  f"t={time.perf_counter() - start:.0f}s")

    history.seconds = time.perf_counter() - start
    model.eval()
    return model, history


def save(model: BlackScholesPINN, path: Path | str, history: TrainingHistory | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "config": asdict(model.config),
        "state_dict": model.state_dict(),
        "training_seconds": None if history is None else history.seconds,
        "final_loss": None if history is None or not history.loss else history.loss[-1],
    }, path)


def load(path: Path | str = DEFAULT_WEIGHTS) -> BlackScholesPINN:
    """Load a trained network (by default the one shipped with the package)."""
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)
    model = BlackScholesPINN(PINNConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


def training_info(path: Path | str = DEFAULT_WEIGHTS) -> dict:
    """Config, training time and final loss stored with a checkpoint."""
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)
    return {k: checkpoint[k] for k in ("config", "training_seconds", "final_loss")}


def price(model: BlackScholesPINN, S: np.ndarray | float, K: np.ndarray | float,
          T: np.ndarray | float, sigma: np.ndarray | float,
          option_type: OptionType = "call") -> np.ndarray | float:
    """Price with a trained network at the rate it was trained for (model.config.r).

    Raises ValueError outside the training box (S/K <= x_max, 0 <= T <= tau_max,
    sigma_min <= sigma <= sigma_max): a PINN does not extrapolate reliably.
    """
    if option_type not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}.")
    c = model.config
    S, K, T, sigma = np.broadcast_arrays(*(np.asarray(a, dtype=np.float64) for a in (S, K, T, sigma)))
    if np.any(K <= 0) or np.any(S <= 0):
        raise ValueError("S and K must be positive.")
    x = S / K
    if (np.any(x > c.x_max) or np.any(T < 0) or np.any(T > c.tau_max)
            or np.any(sigma < c.sigma_min) or np.any(sigma > c.sigma_max)):
        raise ValueError(
            f"Outside the training domain: S/K <= {c.x_max}, 0 <= T <= {c.tau_max}, "
            f"{c.sigma_min} <= sigma <= {c.sigma_max}."
        )
    with torch.no_grad():
        v = model(*(torch.as_tensor(a.ravel(), dtype=torch.float32) for a in (x, T, sigma)))
    call = K * v.numpy().astype(np.float64).reshape(x.shape)
    value = call if option_type == "call" else call - S + K * np.exp(-c.r * T)
    return float(value) if value.ndim == 0 else value
