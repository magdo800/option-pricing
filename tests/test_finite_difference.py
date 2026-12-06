"""Tests for the Crank–Nicolson finite-difference pricer."""

from __future__ import annotations

import numpy as np
import pytest

from pricing import black_scholes as bs
from pricing import finite_difference as fd

OPTION_TYPES = ("call", "put")
ATM = dict(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.25)

CASES = [
    dict(S=42.0, K=40.0, T=0.5, r=0.10, sigma=0.20),
    ATM,
    dict(S=80.0, K=100.0, T=2.0, r=0.03, sigma=0.40),
    dict(S=120.0, K=100.0, T=0.25, r=0.01, sigma=0.15),
    dict(S=50.0, K=55.0, T=3.0, r=-0.01, sigma=0.60),
]
FINE = dict(n_space=1600, n_time=800)


def test_hull_example() -> None:
    p = CASES[0]
    assert fd.price(**p, option_type="call") == pytest.approx(4.7594, abs=1e-3)
    assert fd.price(**p, option_type="put") == pytest.approx(0.8086, abs=1e-3)


@pytest.mark.parametrize("kind", OPTION_TYPES)
@pytest.mark.parametrize("p", CASES)
def test_matches_closed_form_on_fine_grid(p: dict, kind: str) -> None:
    res = fd.solve(**p, option_type=kind, **FINE)
    assert res.price == pytest.approx(bs.price(**p, option_type=kind), abs=5e-4)
    assert res.delta == pytest.approx(bs.delta(**p, option_type=kind), abs=1e-5)
    assert res.gamma == pytest.approx(bs.gamma(**p, option_type=kind), abs=1e-5)
    assert res.theta == pytest.approx(bs.theta(**p, option_type=kind), abs=1e-3)


@pytest.mark.parametrize("p", CASES)
def test_put_call_parity(p: dict) -> None:
    """Parity holds up to discretisation error (checked on the fine grid)."""
    call = fd.price(**p, option_type="call", **FINE)
    put = fd.price(**p, option_type="put", **FINE)
    assert call - put == pytest.approx(p["S"] - p["K"] * np.exp(-p["r"] * p["T"]), abs=2e-4)


@pytest.mark.parametrize("kind", OPTION_TYPES)
def test_second_order_convergence(kind: str) -> None:
    """Halving dx and dt together cuts the error by ~4 (for price and gamma)."""
    exact_price = bs.price(**ATM, option_type=kind)
    exact_gamma = bs.gamma(**ATM, option_type=kind)
    price_err, gamma_err = [], []
    for n in (100, 200, 400, 800):
        res = fd.solve(**ATM, option_type=kind, n_space=n, n_time=n // 2)
        price_err.append(abs(res.price - exact_price))
        gamma_err.append(abs(res.gamma - exact_gamma))
    for errors in (price_err, gamma_err):
        ratios = np.array(errors[:-1]) / np.array(errors[1:])
        orders = np.log2(ratios)
        assert np.all((orders > 1.9) & (orders < 2.1)), orders


def test_rannacher_removes_gamma_oscillations() -> None:
    """With large time steps plain CN gets gamma badly wrong at the strike; Rannacher fixes it."""
    exact = bs.gamma(**ATM)
    coarse_time = dict(n_space=1000, n_time=20)
    plain_cn = fd.solve(**ATM, rannacher_steps=0, **coarse_time).gamma
    smoothed = fd.solve(**ATM, rannacher_steps=2, **coarse_time).gamma
    assert abs(plain_cn - exact) > 1.0  # true gamma is ~0.015
    assert abs(smoothed - exact) < 1e-4


def test_solution_grid_contains_strike_and_is_monotone() -> None:
    res = fd.solve(**ATM)
    assert np.isclose(res.s_grid, ATM["K"]).sum() == 1
    assert np.all(np.diff(res.values) >= -1e-12)  # call value increases with S
    put = fd.solve(**ATM, option_type="put")
    assert np.all(np.diff(put.values) <= 1e-12)


def test_deep_in_and_out_of_the_money() -> None:
    K, T, r, sigma = 100.0, 1.0, 0.05, 0.2
    assert fd.price(300.0, K, T, r, sigma, "call") == pytest.approx(300.0 - K * np.exp(-r * T), abs=1e-3)
    assert fd.price(30.0, K, T, r, sigma, "call") == pytest.approx(0.0, abs=1e-6)
    assert fd.price(30.0, K, T, r, sigma, "put") == pytest.approx(K * np.exp(-r * T) - 30.0, abs=1e-3)


@pytest.mark.parametrize("S", [80.0, 100.0, 120.0])
def test_zero_expiry_is_intrinsic(S: float) -> None:
    assert fd.price(S, 100.0, 0.0, 0.05, 0.2, "call") == pytest.approx(max(S - 100.0, 0.0))
    assert fd.price(S, 100.0, 0.0, 0.05, 0.2, "put") == pytest.approx(max(100.0 - S, 0.0))


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(S=0.0),
        dict(K=-1.0),
        dict(T=-1.0),
        dict(sigma=0.0),
        dict(option_type="digital"),
        dict(n_space=101),
        dict(n_space=2),
        dict(n_time=0),
        dict(rannacher_steps=-1),
    ],
)
def test_invalid_inputs_raise(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        fd.solve(**(ATM | kwargs))
