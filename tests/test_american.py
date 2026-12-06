"""Tests for American option pricing: binomial trees, Longstaff–Schwartz and CN with projection."""

from __future__ import annotations

import numpy as np
import pytest

from pricing import american as am
from pricing import black_scholes as bs
from pricing import finite_difference as fd

SEED = 2026
# Longstaff & Schwartz (2001), Table 1 setting: K = 40, r = 6%.
LS_CASES = [
    dict(S=36.0, K=40.0, T=1.0, r=0.06, sigma=0.20),
    dict(S=36.0, K=40.0, T=2.0, r=0.06, sigma=0.40),
    dict(S=40.0, K=40.0, T=1.0, r=0.06, sigma=0.20),
    dict(S=44.0, K=40.0, T=1.0, r=0.06, sigma=0.40),
]
OTHER_CASES = [
    dict(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.25),
    dict(S=80.0, K=100.0, T=0.5, r=0.03, sigma=0.30),
    dict(S=120.0, K=100.0, T=2.0, r=0.08, sigma=0.15),
]
CASES = LS_CASES + OTHER_CASES
FD_AMERICAN = dict(n_space=800, n_time=800, american=True)


# --- binomial tree -----------------------------------------------------------


@pytest.mark.parametrize("method", am.TREE_METHODS)
@pytest.mark.parametrize("kind", ("call", "put"))
@pytest.mark.parametrize("p", CASES)
def test_european_tree_matches_closed_form(p: dict, kind: str, method: str) -> None:
    value = am.binomial_price(**p, option_type=kind, n_steps=1000, american=False, method=method)
    tol = 1e-4 if method == "bbsr" else 1e-2  # BBSR removes CRR's O(1/n) oscillation
    assert value == pytest.approx(bs.price(**p, option_type=kind), abs=tol)


def test_bbsr_converges_faster_than_crr() -> None:
    """Averaged over step counts, since both errors oscillate with n."""
    p = LS_CASES[0]
    reference = am.binomial_price(**p, n_steps=8000, method="bbsr")
    steps = (50, 100, 200, 400)
    crr = np.mean([abs(am.binomial_price(**p, n_steps=n, method="crr") - reference) for n in steps])
    bbsr = np.mean([abs(am.binomial_price(**p, n_steps=n, method="bbsr") - reference) for n in steps])
    assert bbsr < 0.5 * crr


@pytest.mark.parametrize("p", CASES)
def test_american_put_at_least_european_and_intrinsic(p: dict) -> None:
    american = am.binomial_price(**p, option_type="put")
    assert american >= bs.price(**p, option_type="put") - 1e-6
    assert american >= max(p["K"] - p["S"], 0.0) - 1e-9


@pytest.mark.parametrize("p", LS_CASES)
def test_early_exercise_premium_is_material_for_in_the_money_puts(p: dict) -> None:
    premium = am.binomial_price(**p, option_type="put") - bs.price(**p, option_type="put")
    assert premium > 0.05


@pytest.mark.parametrize("p", CASES)
def test_american_call_without_dividends_equals_european(p: dict) -> None:
    """With r >= 0 and no dividends, early exercise of a call is never optimal."""
    value = am.binomial_price(**p, option_type="call")
    assert value == pytest.approx(bs.price(**p, option_type="call"), abs=1e-4)


def test_american_put_with_zero_rate_equals_european() -> None:
    """With r = 0 there is no interest to earn on K, so the put is never exercised early."""
    p = dict(S=90.0, K=100.0, T=1.0, r=0.0, sigma=0.3)
    assert am.binomial_price(**p) == pytest.approx(bs.price(**p, option_type="put"), abs=1e-4)


def test_put_value_increases_with_maturity() -> None:
    """An American option with longer life can do everything the shorter one can."""
    base = dict(S=36.0, K=40.0, r=0.06, sigma=0.2)
    values = [am.binomial_price(**base, T=T) for T in (0.25, 0.5, 1.0, 2.0)]
    assert np.all(np.diff(values) > 0)


def test_deep_in_the_money_put_is_exercised_immediately() -> None:
    p = dict(S=10.0, K=40.0, T=1.0, r=0.06, sigma=0.2)
    assert am.binomial_price(**p) == pytest.approx(30.0, abs=1e-9)


def test_expired_option_is_intrinsic() -> None:
    assert am.binomial_price(36.0, 40.0, 0.0, 0.06, 0.2) == 4.0
    assert am.lsm_price(36.0, 40.0, 0.0, 0.06, 0.2).price == 4.0


# --- exercise boundary -------------------------------------------------------


def test_put_exercise_boundary_shape() -> None:
    """Below K, rising towards K as expiry approaches (r > 0, no dividends)."""
    K, T = 40.0, 1.0
    boundary = am.exercise_boundary(K, T, 0.06, 0.2, n_steps=1000)
    s_star = boundary.S_critical[~np.isnan(boundary.S_critical)]
    assert np.all(s_star < K)
    assert np.all(np.diff(s_star) >= 0)
    assert s_star[-1] > 0.98 * K


def test_boundary_is_consistent_with_prices() -> None:
    """Just below S*(0) the put is worth its intrinsic value; just above it, more."""
    K, T, r, sigma = 40.0, 1.0, 0.06, 0.2
    boundary = am.exercise_boundary(K, T, r, sigma, n_steps=2000)
    first = np.flatnonzero(~np.isnan(boundary.S_critical))[0]
    s_star = boundary.S_critical[first]
    assert am.binomial_price(0.97 * s_star, K, T, r, sigma) == pytest.approx(K - 0.97 * s_star, abs=1e-6)
    assert am.binomial_price(1.05 * s_star, K, T, r, sigma) > K - 1.05 * s_star + 1e-3


# --- finite differences with projection --------------------------------------


@pytest.mark.parametrize("p", CASES)
def test_crank_nicolson_american_put_matches_tree(p: dict) -> None:
    tree = am.binomial_price(**p, n_steps=4000)
    assert fd.price(**p, option_type="put", **FD_AMERICAN) == pytest.approx(tree, abs=2e-3)


@pytest.mark.parametrize("p", OTHER_CASES)
def test_crank_nicolson_american_call_equals_european(p: dict) -> None:
    assert fd.price(**p, option_type="call", **FD_AMERICAN) == pytest.approx(
        bs.price(**p, option_type="call"), abs=2e-3
    )


def test_crank_nicolson_theta_is_zero_in_exercise_region() -> None:
    sol = fd.solve(20.0, 40.0, 1.0, 0.06, 0.2, "put", **FD_AMERICAN)
    assert sol.price == pytest.approx(20.0, abs=1e-9)
    assert sol.theta == 0.0
    assert sol.delta == pytest.approx(-1.0, abs=1e-6)


def test_european_fd_unchanged_by_default() -> None:
    p = OTHER_CASES[0]
    assert fd.price(**p, option_type="put") == pytest.approx(bs.price(**p, option_type="put"), abs=2e-3)


# --- Longstaff–Schwartz --------------------------------------------------------


@pytest.mark.parametrize("p", LS_CASES)
def test_lsm_close_to_american_and_biased_low(p: dict) -> None:
    """LSM prices a Bermudan option (50 dates/year) with a fitted, suboptimal rule.

    So it sits a little below the American price, but well above the European one.
    """
    res = am.lsm_price(**p, n_paths=100_000, n_dates=int(50 * p["T"]), seed=SEED)
    american = am.binomial_price(**p)
    assert res.price < american + 3 * res.std_error
    assert res.price > american - 0.04
    assert res.price > bs.price(**p, option_type="put") + 0.05


def test_lsm_european_limit_matches_closed_form() -> None:
    """With a single exercise date (and worthless immediate exercise) the option is European."""
    p = LS_CASES[3]
    res = am.lsm_price(**p, n_paths=100_000, n_dates=1, seed=SEED, control_variate=False, confidence=0.999)
    assert res.contains(bs.price(**p, option_type="put"))


@pytest.mark.parametrize("p", LS_CASES)
def test_lsm_control_variate_reduces_error(p: dict) -> None:
    """Modest gain: early exercise decorrelates the American and European cashflows."""
    plain = am.lsm_price(**p, n_paths=50_000, seed=SEED, control_variate=False)
    controlled = am.lsm_price(**p, n_paths=50_000, seed=SEED, control_variate=True)
    assert controlled.std_error < 0.95 * plain.std_error


def test_lsm_american_call_close_to_european() -> None:
    p = OTHER_CASES[0]
    res = am.lsm_price(**p, option_type="call", n_paths=50_000, seed=SEED)
    assert res.price == pytest.approx(bs.price(**p, option_type="call"), abs=4 * res.std_error + 1e-3)


def test_lsm_is_reproducible() -> None:
    p = LS_CASES[0]
    assert am.lsm_price(**p, n_paths=5000, seed=7) == am.lsm_price(**p, n_paths=5000, seed=7)


# --- validation ----------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(S=-1.0),
        dict(sigma=0.0),
        dict(option_type="straddle"),
        dict(method="trinomial"),
        dict(n_steps=1),
        dict(n_steps=101),  # odd with bbsr
    ],
)
def test_binomial_rejects_bad_input(kwargs: dict) -> None:
    p = dict(S=36.0, K=40.0, T=1.0, r=0.06, sigma=0.2) | kwargs
    with pytest.raises(ValueError):
        am.binomial_price(**p)


def test_binomial_rejects_probability_outside_unit_interval() -> None:
    with pytest.raises(ValueError, match="probability"):
        am.binomial_price(36.0, 40.0, 1.0, 0.5, 0.01, n_steps=10, method="crr")


def test_lsm_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        am.lsm_price(36.0, 40.0, 1.0, 0.06, 0.2, n_dates=0)
