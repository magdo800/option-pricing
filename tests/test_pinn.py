"""Tests for the Black–Scholes PINN (uses the shipped weights; no long training)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pricing import black_scholes as bs  # noqa: E402
from pricing import pinn  # noqa: E402

R = 0.05


def exact_call_torch(x: torch.Tensor, tau: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    normal = torch.distributions.Normal(0.0, 1.0)
    vol = sigma * torch.sqrt(tau)
    d1 = (torch.log(x) + (R + 0.5 * sigma**2) * tau) / vol
    return x * normal.cdf(d1) - torch.exp(-R * tau) * normal.cdf(d1 - vol)


@pytest.fixture(scope="module")
def model() -> pinn.BlackScholesPINN:
    return pinn.load()


@pytest.fixture(scope="module")
def eval_grid() -> tuple[np.ndarray, ...]:
    x = np.linspace(0.5, 2.0, 31)
    T = np.linspace(0.02, 1.0, 25)
    sigma = np.linspace(0.1, 0.5, 9)
    return tuple(np.meshgrid(x * 100.0, T, sigma, indexing="ij"))


def test_residual_vanishes_on_exact_solution() -> None:
    """The autograd PDE residual is ~0 for the closed-form price (checks the PDE itself)."""
    gen = torch.Generator().manual_seed(0)
    x = 0.2 + 3.0 * torch.rand(2000, generator=gen, dtype=torch.float64)
    tau = 0.05 + 0.95 * torch.rand(2000, generator=gen, dtype=torch.float64)
    sigma = 0.1 + 0.4 * torch.rand(2000, generator=gen, dtype=torch.float64)
    residual = pinn.pde_residual(exact_call_torch, x, tau, sigma, R)
    assert residual.abs().max().item() < 1e-10


def test_bachelier_solves_heat_equation() -> None:
    x = torch.linspace(0.5, 1.5, 101, dtype=torch.float64).requires_grad_(True)
    tau = torch.full_like(x, 0.3).requires_grad_(True)
    sigma = torch.full_like(x, 0.25)
    b = pinn.bachelier_call(x, tau, sigma)
    b_x, b_tau = torch.autograd.grad(b.sum(), (x, tau), create_graph=True)
    b_xx = torch.autograd.grad(b_x.sum(), x)[0]
    assert torch.allclose(b_tau, 0.5 * sigma**2 * b_xx, atol=1e-12)


def test_payoff_is_a_hard_constraint() -> None:
    """At tau = 0 the output equals the payoff exactly, even for an untrained network."""
    untrained = pinn.BlackScholesPINN()
    x = torch.linspace(0.0, 4.0, 401)
    sigma = torch.full_like(x, 0.3)
    with torch.no_grad():
        v = untrained(x, torch.zeros_like(x), sigma)
    assert torch.allclose(v, torch.relu(x - 1.0), atol=1e-6)


def test_shipped_model_matches_closed_form(model: pinn.BlackScholesPINN, eval_grid: tuple) -> None:
    S, T, sigma = eval_grid
    err = np.abs(pinn.price(model, S, 100.0, T, sigma) - bs.price(S, 100.0, T, R, sigma))
    assert err.mean() < 0.03  # on K = 100
    assert err.max() < 0.3


def test_put_follows_from_parity(model: pinn.BlackScholesPINN) -> None:
    S, K, T, sigma = 95.0, 100.0, 0.5, 0.3
    call = pinn.price(model, S, K, T, sigma, "call")
    put = pinn.price(model, S, K, T, sigma, "put")
    assert call - put == pytest.approx(S - K * np.exp(-R * T), abs=1e-9)
    assert put == pytest.approx(bs.price(S, K, T, R, sigma, "put"), abs=0.1)


def test_scales_with_strike(model: pinn.BlackScholesPINN) -> None:
    """Prices are homogeneous of degree one in (S, K)."""
    small = pinn.price(model, 1.1, 1.0, 0.5, 0.2)
    large = pinn.price(model, 110.0, 100.0, 0.5, 0.2)
    assert large == pytest.approx(100.0 * small, rel=1e-6)


@pytest.mark.parametrize(
    "kwargs",
    [dict(S=500.0), dict(T=1.5), dict(sigma=0.05), dict(sigma=0.8), dict(S=-1.0), dict(option_type="digital")],
)
def test_outside_training_domain_raises(model: pinn.BlackScholesPINN, kwargs: dict) -> None:
    args = dict(S=100.0, K=100.0, T=0.5, sigma=0.2) | kwargs
    with pytest.raises(ValueError):
        pinn.price(model, **args)


def test_short_training_reduces_loss_and_round_trips(tmp_path) -> None:
    config = replace(pinn.PINNConfig(), hidden=16, depth=2, n_collocation=256, n_boundary=32,
                     adam_epochs=200, lbfgs_rounds=0)
    model, history = pinn.train(config, verbose=False)
    assert history.loss[-1] < 0.5 * history.loss[0]

    path = tmp_path / "small.pt"
    pinn.save(model, path, history)
    reloaded = pinn.load(path)
    assert pinn.price(reloaded, 105.0, 100.0, 0.5, 0.2) == pinn.price(model, 105.0, 100.0, 0.5, 0.2)
    assert pinn.training_info(path)["config"]["hidden"] == 16
