"""Tests for the C++ Monte Carlo pricer, against the closed form and the NumPy version."""

from __future__ import annotations

import math

import numpy as np
import pytest

from pricing import black_scholes as bs
from pricing import monte_carlo as mc
from pricing import monte_carlo_cpp as mc_cpp

SEED = 12345
N_PATHS = 200_000

CASES = [
    dict(S=42.0, K=40.0, T=0.5, r=0.10, sigma=0.20),
    dict(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.25),
    dict(S=80.0, K=100.0, T=2.0, r=0.03, sigma=0.40),
    dict(S=120.0, K=100.0, T=0.25, r=0.01, sigma=0.15),
]
ATM = CASES[1]


@pytest.mark.parametrize("method", mc.METHODS)
@pytest.mark.parametrize("kind", ("call", "put"))
@pytest.mark.parametrize("p", CASES)
def test_closed_form_inside_confidence_interval(p: dict, kind: str, method: str) -> None:
    result = mc_cpp.price(**p, option_type=kind, n_paths=N_PATHS, method=method, seed=SEED, confidence=0.999)
    exact = bs.price(**p, option_type=kind)
    assert result.contains(exact), (result, exact)
    assert abs(result.price - exact) < 4 * result.std_error


@pytest.mark.parametrize("method", mc.METHODS)
@pytest.mark.parametrize("kind", ("call", "put"))
@pytest.mark.parametrize("p", CASES)
def test_agrees_with_numpy_version(p: dict, kind: str, method: str) -> None:
    """Same estimator, so the standard errors match; prices agree within sampling noise."""
    cpp = mc_cpp.price(**p, option_type=kind, n_paths=N_PATHS, method=method, seed=SEED)
    py = mc.price(**p, option_type=kind, n_paths=N_PATHS, method=method, seed=SEED)
    assert cpp.n_paths == py.n_paths
    assert cpp.std_error == pytest.approx(py.std_error, rel=0.03)
    assert abs(cpp.price - py.price) < 4 * math.hypot(cpp.std_error, py.std_error)


def test_hull_example_95_percent_interval() -> None:
    p = dict(S=42.0, K=40.0, T=0.5, r=0.10, sigma=0.20)
    for method in mc.METHODS:
        assert mc_cpp.price(**p, n_paths=N_PATHS, method=method, seed=SEED).contains(bs.price(**p))


@pytest.mark.parametrize("method", mc.METHODS)
def test_result_independent_of_thread_count(method: str) -> None:
    n = 5 * mc_cpp.CHUNK_SIZE + 123  # several chunks plus a partial one
    results = {mc_cpp.price(**ATM, n_paths=n, method=method, seed=7, n_threads=k) for k in (1, 2, 3, 8)}
    assert len(results) == 1


def test_seeding() -> None:
    a = mc_cpp.price(**ATM, n_paths=N_PATHS, seed=1)
    assert mc_cpp.price(**ATM, n_paths=N_PATHS, seed=1) == a
    assert mc_cpp.price(**ATM, n_paths=N_PATHS, seed=2).price != a.price
    # A numpy Generator is accepted and gives reproducible results.
    g1 = mc_cpp.price(**ATM, n_paths=N_PATHS, seed=np.random.default_rng(3))
    g2 = mc_cpp.price(**ATM, n_paths=N_PATHS, seed=np.random.default_rng(3))
    assert g1 == g2
    assert mc_cpp.price(**ATM, n_paths=N_PATHS).price != mc_cpp.price(**ATM, n_paths=N_PATHS).price


@pytest.mark.parametrize("kind", ("call", "put"))
@pytest.mark.parametrize("p", CASES)
def test_variance_reduction_never_hurts(p: dict, kind: str) -> None:
    se = {m: mc_cpp.price(**p, option_type=kind, n_paths=N_PATHS, method=m, seed=SEED).std_error for m in mc.METHODS}
    assert se["antithetic"] < 1.05 * se["plain"]
    assert se["control"] < se["plain"]


@pytest.mark.parametrize("kind", ("call", "put"))
def test_variance_reduction_clearly_helps_at_the_money(kind: str) -> None:
    se = {m: mc_cpp.price(**ATM, option_type=kind, n_paths=N_PATHS, method=m, seed=SEED).std_error for m in mc.METHODS}
    assert se["antithetic"] < 0.8 * se["plain"]
    assert se["control"] < 0.7 * se["plain"]


def test_standard_error_shrinks_like_inverse_sqrt_n() -> None:
    small = mc_cpp.price(**ATM, n_paths=100_000, seed=SEED)
    large = mc_cpp.price(**ATM, n_paths=1_600_000, seed=SEED)
    assert small.std_error / large.std_error == pytest.approx(4.0, rel=0.05)


def test_antithetic_rounds_odd_paths_down() -> None:
    assert mc_cpp.price(**ATM, n_paths=10_001, method="antithetic", seed=SEED).n_paths == 10_000


@pytest.mark.parametrize("method", mc.METHODS)
@pytest.mark.parametrize("kind", ("call", "put"))
def test_deterministic_limits(kind: str, method: str) -> None:
    """With T = 0 or sigma = 0 every path is the same, so the price is exact with zero error."""
    S, K, r = 110.0, 100.0, 0.05
    expiry = mc_cpp.price(S, K, 0.0, r, 0.3, option_type=kind, n_paths=1000, method=method, seed=SEED)
    assert expiry.price == pytest.approx(max(S - K, 0.0) if kind == "call" else max(K - S, 0.0))
    assert expiry.std_error == pytest.approx(0.0, abs=1e-12)
    no_vol = mc_cpp.price(S, K, 1.0, r, 0.0, option_type=kind, n_paths=1000, method=method, seed=SEED)
    assert no_vol.price == pytest.approx(bs.price(S, K, 1.0, r, 0.0, option_type=kind))
    assert no_vol.std_error == pytest.approx(0.0, abs=1e-12)


def test_many_paths_in_constant_memory() -> None:
    """10^8 paths would need several GB as NumPy arrays; the C++ version streams them."""
    result = mc_cpp.price(**ATM, n_paths=100_000_000, method="control", seed=SEED)
    assert result.n_paths == 100_000_000
    assert abs(result.price - bs.price(**ATM)) < 4 * result.std_error
    reference = mc_cpp.price(**ATM, n_paths=1_000_000, method="control", seed=SEED)
    assert reference.std_error / result.std_error == pytest.approx(10.0, rel=0.02)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(S=-1.0), dict(K=0.0), dict(T=-0.1), dict(sigma=-0.2),
        dict(option_type="straddle"), dict(method="quasi"), dict(n_paths=1), dict(n_threads=-1),
    ],
)
def test_invalid_input_raises(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        mc_cpp.price(**{**ATM, **kwargs})


def test_cpp_layer_validates_too() -> None:
    """The extension checks its own input, so direct callers get ValueError, not garbage."""
    from pricing import _mc_cpp

    with pytest.raises(ValueError):
        _mc_cpp.price(-1.0, 100.0, 1.0, 0.05, 0.2, True, 1000, "plain", 1)
    with pytest.raises(ValueError):
        _mc_cpp.price(100.0, 100.0, 1.0, 0.05, 0.2, True, 1000, "quasi", 1)
