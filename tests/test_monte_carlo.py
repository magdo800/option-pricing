"""Tests for the Monte Carlo pricer, checked against the closed form."""

from __future__ import annotations

import numpy as np
import pytest

from pricing import black_scholes as bs
from pricing import monte_carlo as mc

SEED = 12345
N_PATHS = 200_000

CASES = [
    dict(S=42.0, K=40.0, T=0.5, r=0.10, sigma=0.20),
    dict(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.25),
    dict(S=80.0, K=100.0, T=2.0, r=0.03, sigma=0.40),
    dict(S=120.0, K=100.0, T=0.25, r=0.01, sigma=0.15),
]


@pytest.mark.parametrize("method", mc.METHODS)
@pytest.mark.parametrize("kind", ("call", "put"))
@pytest.mark.parametrize("p", CASES)
def test_closed_form_inside_confidence_interval(p: dict, kind: str, method: str) -> None:
    result = mc.price(**p, option_type=kind, n_paths=N_PATHS, method=method, seed=SEED)
    exact = bs.price(**p, option_type=kind)
    # 99.9% interval keeps the 24 parametrised cases from failing by chance (fixed seed anyway).
    wide = mc.price(**p, option_type=kind, n_paths=N_PATHS, method=method, seed=SEED, confidence=0.999)
    assert wide.contains(exact), (result, exact)
    assert abs(result.price - exact) < 4 * result.std_error


def test_hull_example_95_percent_interval() -> None:
    p = dict(S=42.0, K=40.0, T=0.5, r=0.10, sigma=0.20)
    for method in mc.METHODS:
        result = mc.price(**p, n_paths=N_PATHS, method=method, seed=SEED)
        assert result.contains(bs.price(**p))


@pytest.mark.parametrize("kind", ("call", "put"))
@pytest.mark.parametrize("p", CASES)
def test_variance_reduction_never_hurts(p: dict, kind: str) -> None:
    """At equal path count neither method is meaningfully worse than plain MC.

    Antithetic gains nothing for deep out-of-the-money options (almost every path
    pays zero, so Z and -Z are barely correlated), hence the small noise allowance.
    """
    se = {m: mc.price(**p, option_type=kind, n_paths=N_PATHS, method=m, seed=SEED).std_error for m in mc.METHODS}
    assert se["antithetic"] < 1.05 * se["plain"]
    assert se["control"] < se["plain"]


@pytest.mark.parametrize("kind", ("call", "put"))
def test_variance_reduction_clearly_helps_at_the_money(kind: str) -> None:
    p = dict(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.25)
    se = {m: mc.price(**p, option_type=kind, n_paths=N_PATHS, method=m, seed=SEED).std_error for m in mc.METHODS}
    assert se["antithetic"] < 0.8 * se["plain"]
    assert se["control"] < 0.7 * se["plain"]


def test_standard_error_scales_as_inverse_sqrt_n() -> None:
    p = CASES[1]
    small = mc.price(**p, n_paths=50_000, seed=1).std_error
    large = mc.price(**p, n_paths=800_000, seed=2).std_error  # 16x paths -> SE / 4
    assert small / large == pytest.approx(4.0, rel=0.05)


def test_seed_is_reproducible() -> None:
    p = CASES[0]
    for method in mc.METHODS:
        a = mc.price(**p, n_paths=1_000, method=method, seed=7)
        b = mc.price(**p, n_paths=1_000, method=method, seed=7)
        assert a == b
    assert mc.price(**p, n_paths=1_000, seed=7).price != mc.price(**p, n_paths=1_000, seed=8).price


def test_generator_can_be_passed() -> None:
    rng = np.random.default_rng(3)
    result = mc.price(**CASES[0], n_paths=1_000, seed=rng)
    assert np.isfinite(result.price)


def test_terminal_price_mean_is_forward() -> None:
    S, T, r, sigma = 100.0, 1.0, 0.05, 0.3
    z = np.random.default_rng(SEED).standard_normal(1_000_000)
    S_T = mc.terminal_prices(S, T, r, sigma, z)
    se = S_T.std() / np.sqrt(S_T.size)
    assert abs(S_T.mean() - S * np.exp(r * T)) < 4 * se


def test_antithetic_rounds_odd_paths_down() -> None:
    assert mc.price(**CASES[0], n_paths=1_001, method="antithetic", seed=1).n_paths == 1_000


@pytest.mark.parametrize("method", mc.METHODS)
def test_zero_expiry_is_exact_intrinsic(method: str) -> None:
    result = mc.price(110.0, 100.0, 0.0, 0.05, 0.2, "call", n_paths=1_000, method=method, seed=1)
    assert result.price == pytest.approx(10.0)
    assert result.std_error == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(S=-1.0),
        dict(K=0.0),
        dict(T=-0.1),
        dict(sigma=-0.2),
        dict(option_type="straddle"),
        dict(method="quasi"),
        dict(n_paths=1),
    ],
)
def test_invalid_inputs_raise(kwargs: dict) -> None:
    args = dict(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.2) | kwargs
    with pytest.raises(ValueError):
        mc.price(**args)
