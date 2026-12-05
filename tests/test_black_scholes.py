"""Tests for the closed-form Black–Scholes pricer."""

from __future__ import annotations

import numpy as np
import pytest

from pricing import black_scholes as bs

OPTION_TYPES = ("call", "put")

# A spread of parameter sets: ATM, ITM, OTM, short/long expiry, high/low vol, negative rate.
CASES = [
    dict(S=42.0, K=40.0, T=0.5, r=0.10, sigma=0.20),
    dict(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.25),
    dict(S=80.0, K=100.0, T=2.0, r=0.03, sigma=0.40),
    dict(S=120.0, K=100.0, T=0.1, r=0.01, sigma=0.15),
    dict(S=50.0, K=55.0, T=3.0, r=-0.01, sigma=0.60),
]


# --- Reference values -------------------------------------------------------

def test_hull_textbook_example() -> None:
    """Hull: S=42, K=40, r=10%, sigma=20%, T=0.5 -> call 4.76, put 0.81."""
    params = dict(S=42.0, K=40.0, T=0.5, r=0.10, sigma=0.20)
    assert bs.price(**params, option_type="call") == pytest.approx(4.76, abs=5e-3)
    assert bs.price(**params, option_type="put") == pytest.approx(0.81, abs=5e-3)


# --- No-arbitrage relations -------------------------------------------------

@pytest.mark.parametrize("p", CASES)
def test_put_call_parity(p: dict) -> None:
    call = bs.price(**p, option_type="call")
    put = bs.price(**p, option_type="put")
    assert call - put == pytest.approx(p["S"] - p["K"] * np.exp(-p["r"] * p["T"]), abs=1e-10)


@pytest.mark.parametrize("p", CASES)
def test_price_bounds(p: dict) -> None:
    S, K, T, r = p["S"], p["K"], p["T"], p["r"]
    disc_K = K * np.exp(-r * T)
    call = bs.price(**p, option_type="call")
    put = bs.price(**p, option_type="put")
    assert max(S - disc_K, 0.0) <= call <= S
    assert max(disc_K - S, 0.0) <= put <= disc_K


def test_price_monotonicity() -> None:
    """Call rises with S and sigma, falls with K; put the reverse in S and K."""
    S = np.linspace(50, 150, 21)
    base = dict(K=100.0, T=1.0, r=0.05, sigma=0.2)
    assert np.all(np.diff(bs.price(S=S, **base, option_type="call")) > 0)
    assert np.all(np.diff(bs.price(S=S, **base, option_type="put")) < 0)

    sigma = np.linspace(0.05, 1.0, 20)
    for kind in OPTION_TYPES:
        assert np.all(np.diff(bs.price(100.0, 100.0, 1.0, 0.05, sigma, kind)) > 0)


# --- Greeks vs finite differences ---------------------------------------------

def _central_diff(kind: str, p: dict, name: str, h: float) -> float:
    up, down = dict(p), dict(p)
    up[name] += h
    down[name] -= h
    return (bs.price(**up, option_type=kind) - bs.price(**down, option_type=kind)) / (2 * h)


@pytest.mark.parametrize("kind", OPTION_TYPES)
@pytest.mark.parametrize("p", CASES)
def test_greeks_match_finite_differences(kind: str, p: dict) -> None:
    h_S = 1e-4 * p["S"]
    fd_delta = _central_diff(kind, p, "S", h_S)
    fd_vega = _central_diff(kind, p, "sigma", 1e-5)
    fd_rho = _central_diff(kind, p, "r", 1e-6)
    fd_theta = -_central_diff(kind, p, "T", 1e-6)

    up, down = dict(p, S=p["S"] + h_S), dict(p, S=p["S"] - h_S)
    fd_gamma = (bs.delta(**up, option_type=kind) - bs.delta(**down, option_type=kind)) / (2 * h_S)

    rel = 1e-5
    assert bs.delta(**p, option_type=kind) == pytest.approx(fd_delta, rel=rel, abs=1e-8)
    assert bs.gamma(**p, option_type=kind) == pytest.approx(fd_gamma, rel=rel, abs=1e-8)
    assert bs.vega(**p, option_type=kind) == pytest.approx(fd_vega, rel=rel, abs=1e-8)
    assert bs.rho(**p, option_type=kind) == pytest.approx(fd_rho, rel=rel, abs=1e-8)
    assert bs.theta(**p, option_type=kind) == pytest.approx(fd_theta, rel=rel, abs=1e-6)


@pytest.mark.parametrize("p", CASES)
def test_greek_signs_and_parity(p: dict) -> None:
    call_delta = bs.delta(**p, option_type="call")
    put_delta = bs.delta(**p, option_type="put")
    assert 0.0 <= call_delta <= 1.0
    assert -1.0 <= put_delta <= 0.0
    assert call_delta - put_delta == pytest.approx(1.0)
    assert bs.gamma(**p) > 0
    assert bs.vega(**p) > 0
    assert bs.gamma(**p, option_type="call") == bs.gamma(**p, option_type="put")
    assert bs.vega(**p, option_type="call") == bs.vega(**p, option_type="put")
    assert bs.rho(**p, option_type="call") > 0 > bs.rho(**p, option_type="put")


# --- Edge cases ---------------------------------------------------------------

@pytest.mark.parametrize("S", [80.0, 100.0, 120.0])
def test_expiry_gives_intrinsic_value(S: float) -> None:
    K = 100.0
    assert bs.price(S, K, 0.0, 0.05, 0.2, "call") == pytest.approx(max(S - K, 0.0))
    assert bs.price(S, K, 0.0, 0.05, 0.2, "put") == pytest.approx(max(K - S, 0.0))


@pytest.mark.parametrize("S", [80.0, 100.0, 120.0])
def test_zero_vol_gives_discounted_forward_intrinsic(S: float) -> None:
    K, T, r = 100.0, 1.0, 0.05
    disc_K = K * np.exp(-r * T)
    assert bs.price(S, K, T, r, 0.0, "call") == pytest.approx(max(S - disc_K, 0.0))
    assert bs.price(S, K, T, r, 0.0, "put") == pytest.approx(max(disc_K - S, 0.0))


def test_small_expiry_converges_to_intrinsic() -> None:
    assert bs.price(110.0, 100.0, 1e-10, 0.05, 0.2, "call") == pytest.approx(10.0, abs=1e-6)
    assert bs.price(90.0, 100.0, 1e-10, 0.05, 0.2, "put") == pytest.approx(10.0, abs=1e-6)


def test_deep_in_and_out_of_the_money() -> None:
    K, T, r, sigma = 100.0, 1.0, 0.05, 0.2
    disc_K = K * np.exp(-r * T)
    assert bs.price(1e4, K, T, r, sigma, "call") == pytest.approx(1e4 - disc_K)
    assert bs.price(1e-2, K, T, r, sigma, "call") == pytest.approx(0.0, abs=1e-12)
    assert bs.delta(1e4, K, T, r, sigma, "call") == pytest.approx(1.0)
    assert bs.delta(1e-2, K, T, r, sigma, "put") == pytest.approx(-1.0)


def test_degenerate_greeks_are_finite() -> None:
    greeks = (bs.price, bs.delta, bs.gamma, bs.vega, bs.theta, bs.rho)
    for T, sigma in [(0.0, 0.2), (1.0, 0.0), (0.0, 0.0)]:
        for S in (80.0, 100.0, 120.0):
            for kind in OPTION_TYPES:
                for f in greeks:
                    assert np.isfinite(f(S, 100.0, T, 0.05, sigma, kind))


# --- API behaviour -------------------------------------------------------------

def test_vectorised_matches_scalar() -> None:
    S = np.array([90.0, 100.0, 110.0])
    sigma = np.array([[0.1], [0.3]])  # broadcasts to shape (2, 3)
    out = bs.price(S, 100.0, 1.0, 0.05, sigma, "call")
    assert out.shape == (2, 3)
    for i in range(2):
        for j in range(3):
            assert out[i, j] == pytest.approx(bs.price(S[j], 100.0, 1.0, 0.05, sigma[i, 0], "call"))


def test_scalar_input_returns_float() -> None:
    assert isinstance(bs.price(100.0, 100.0, 1.0, 0.05, 0.2), float)


@pytest.mark.parametrize(
    "bad",
    [
        dict(S=-1.0, K=100.0, T=1.0, r=0.05, sigma=0.2),
        dict(S=100.0, K=0.0, T=1.0, r=0.05, sigma=0.2),
        dict(S=100.0, K=100.0, T=-1.0, r=0.05, sigma=0.2),
        dict(S=100.0, K=100.0, T=1.0, r=0.05, sigma=-0.2),
    ],
)
def test_invalid_inputs_raise(bad: dict) -> None:
    with pytest.raises(ValueError):
        bs.price(**bad)


def test_invalid_option_type_raises() -> None:
    with pytest.raises(ValueError):
        bs.price(100.0, 100.0, 1.0, 0.05, 0.2, option_type="straddle")  # type: ignore[arg-type]
