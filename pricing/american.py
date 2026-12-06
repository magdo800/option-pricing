"""American option pricing: binomial trees and Longstaff–Schwartz Monte Carlo.

An American option may be exercised at any time up to expiry, so its value is

    V(S, t) = sup over stopping times tau of  E[e^{-r (tau - t)} payoff(S_tau)],

which has no closed form for a put. Both methods here approximate the optimal
stopping problem by allowing exercise on a discrete set of dates and comparing,
at each one, the exercise value with the value of continuing.

Binomial tree (Cox–Ross–Rubinstein). Over a step dt the stock moves up by
u = e^{sigma sqrt(dt)} or down by d = 1/u, with risk-neutral up-probability
p = (e^{r dt} - d) / (u - d). Working backwards from the payoff,

    V_node = max(exercise value, e^{-r dt} (p V_up + (1 - p) V_down)).

CRR prices oscillate with the number of steps because the strike falls at a
different place relative to the nodes each time. The "bbsr" method (Broadie and
Detemple, 1996) removes this: the last step uses the Black–Scholes price over dt
instead of the kinked payoff (binomial Black–Scholes, BBS), and Richardson
extrapolation 2 V(n) - V(n/2) cancels the leading 1/n error term.

Longstaff–Schwartz (2001). Simulate GBM paths on the exercise dates, then step
backwards: on in-the-money paths, regress the discounted realised cashflow
from continuing on polynomial functions of S, and exercise where the immediate
payoff beats the fitted continuation value. By default the regression is fitted
on one set of paths and the resulting exercise rule is applied to an independent
set, so the price is an unbiased estimate of a (slightly suboptimal) policy's
value, i.e. biased low, and its standard error is honest. The European payoff on
the same paths, whose price is known exactly, is used as a control variate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from pricing import black_scholes as bs
from pricing.monte_carlo import MCResult
from scipy.stats import norm

OptionType = Literal["call", "put"]
TreeMethod = Literal["crr", "bbsr"]
TREE_METHODS: tuple[str, ...] = ("crr", "bbsr")

DEFAULT_TREE_STEPS = 1000
DEFAULT_LSM_PATHS = 100_000
DEFAULT_EXERCISE_DATES = 50
DEFAULT_BASIS_DEGREE = 3
DEFAULT_CONFIDENCE = 0.95
EXERCISE_TOL = 1e-12  # exercise only when it strictly beats continuation


@dataclass(frozen=True)
class ExerciseBoundary:
    """Critical stock price on each tree date: exercise below it (put) or above it (call)."""

    t: NDArray[np.float64]  # calendar time from today, in years
    S_critical: NDArray[np.float64]  # NaN on dates where no node is exercised


def _validate(S: float, K: float, T: float, sigma: float, option_type: str) -> None:
    if S <= 0 or K <= 0:
        raise ValueError("S and K must be positive.")
    if T < 0:
        raise ValueError("T must be non-negative.")
    if sigma <= 0:
        raise ValueError("sigma must be positive.")
    if option_type not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}.")


def _payoff(S: NDArray[np.float64] | float, K: float, option_type: OptionType) -> NDArray[np.float64]:
    return np.maximum(S - K, 0.0) if option_type == "call" else np.maximum(K - S, 0.0)


# ---------------------------------------------------------------------------
# Binomial tree
# ---------------------------------------------------------------------------


def _crr_tree(
    S: float, K: float, T: float, r: float, sigma: float, option_type: OptionType,
    n_steps: int, american: bool, smooth_last_step: bool, record_boundary: bool = False,
) -> tuple[float, ExerciseBoundary | None]:
    """Backward induction on a CRR tree; optionally record the exercise boundary."""
    dt = T / n_steps
    u = np.exp(sigma * np.sqrt(dt))
    d = 1.0 / u
    growth = np.exp(r * dt)
    p = (growth - d) / (u - d)
    if not 0.0 < p < 1.0:
        raise ValueError(
            f"Risk-neutral probability p = {p:.4f} is outside (0, 1); increase n_steps "
            "so that sigma * sqrt(dt) > |r| * dt."
        )
    discount = 1.0 / growth

    def spots(i: int) -> NDArray[np.float64]:
        """Stock prices at step i, from the lowest node (i downs) to the highest (i ups)."""
        j = np.arange(i + 1)
        return S * u ** (2 * j - i)

    boundary = np.full(n_steps + 1, np.nan) if record_boundary else None

    if smooth_last_step:
        # BBS: value at step n-1 is the Black–Scholes price over one step dt.
        last = n_steps - 1
        s_last = spots(last)
        V = np.asarray(bs.price(s_last, K, dt, r, sigma, option_type), dtype=float)
        start = last
    else:
        s_last = spots(n_steps)
        V = _payoff(s_last, K, option_type)
        start = n_steps
    if american:
        exercise = _payoff(s_last, K, option_type)
        if record_boundary:
            boundary[start] = _critical(s_last, exercise, V, option_type)
        V = np.maximum(V, exercise)

    for i in range(start - 1, -1, -1):
        V = discount * (p * V[1:] + (1.0 - p) * V[:-1])
        if american:
            s_i = spots(i)
            exercise = _payoff(s_i, K, option_type)
            if record_boundary:
                boundary[i] = _critical(s_i, exercise, V, option_type)
            V = np.maximum(V, exercise)

    result = None
    if record_boundary:
        result = ExerciseBoundary(t=np.linspace(0.0, T, n_steps + 1), S_critical=boundary)
    return float(V[0]), result


def _critical(
    s: NDArray[np.float64], exercise: NDArray[np.float64], continuation: NDArray[np.float64],
    option_type: OptionType,
) -> float:
    """Highest exercised spot for a put (lowest for a call), or NaN if none is exercised."""
    exercised = (exercise > 0) & (exercise > continuation + EXERCISE_TOL)
    if not exercised.any():
        return np.nan
    return float(s[exercised].max() if option_type == "put" else s[exercised].min())


def binomial_price(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    option_type: OptionType = "put",
    n_steps: int = DEFAULT_TREE_STEPS,
    american: bool = True,
    method: TreeMethod = "bbsr",
) -> float:
    """Binomial-tree price of an American (or European) option.

    ``method="crr"`` is the plain Cox–Ross–Rubinstein tree; ``"bbsr"`` adds a
    Black–Scholes last step and Richardson extrapolation (needs even ``n_steps``).
    """
    _validate(S, K, T, sigma, option_type)
    if method not in TREE_METHODS:
        raise ValueError(f"method must be one of {TREE_METHODS}, got {method!r}.")
    if n_steps < 2 or (method == "bbsr" and n_steps % 2):
        raise ValueError("n_steps must be at least 2 (and even for method='bbsr').")
    if T == 0:
        return float(_payoff(S, K, option_type))

    if method == "crr":
        return _crr_tree(S, K, T, r, sigma, option_type, n_steps, american, smooth_last_step=False)[0]
    fine = _crr_tree(S, K, T, r, sigma, option_type, n_steps, american, smooth_last_step=True)[0]
    coarse = _crr_tree(S, K, T, r, sigma, option_type, n_steps // 2, american, smooth_last_step=True)[0]
    return 2.0 * fine - coarse


def exercise_boundary(
    K: float,
    T: float,
    r: float,
    sigma: float,
    option_type: OptionType = "put",
    n_steps: int = DEFAULT_TREE_STEPS,
) -> ExerciseBoundary:
    """Early-exercise boundary S*(t) of an American option, read off a CRR tree.

    The tree is rooted at S = K so that its nodes span the boundary; the boundary
    does not depend on today's spot. Only even steps are returned: odd and even
    steps have interleaved price levels, so mixing them makes the staircase zig-zag.
    """
    _validate(K, K, T, sigma, option_type)
    if T == 0 or n_steps < 2:
        raise ValueError("T must be positive and n_steps at least 2.")
    full = _crr_tree(K, K, T, r, sigma, option_type, n_steps, american=True,
                     smooth_last_step=False, record_boundary=True)[1]
    return ExerciseBoundary(t=full.t[::2], S_critical=full.S_critical[::2])


# ---------------------------------------------------------------------------
# Longstaff–Schwartz Monte Carlo
# ---------------------------------------------------------------------------


def _simulate_paths(
    S: float, T: float, r: float, sigma: float, n_paths: int, n_dates: int, rng: np.random.Generator,
) -> NDArray[np.float64]:
    """GBM prices on the exercise dates dt, 2 dt, ..., T: shape (n_paths, n_dates)."""
    dt = T / n_dates
    increments = (r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * rng.standard_normal((n_paths, n_dates))
    return S * np.exp(np.cumsum(increments, axis=1))


def _basis(s: NDArray[np.float64], K: float, degree: int) -> NDArray[np.float64]:
    """Polynomial basis 1, x, ..., x^degree in moneyness x = S / K (well scaled near 1)."""
    return np.vander(s / K, degree + 1, increasing=True)


def _fit_policy(
    paths: NDArray[np.float64], K: float, r: float, dt: float, option_type: OptionType, degree: int,
) -> list[NDArray[np.float64] | None]:
    """Regression coefficients for the continuation value on each date before expiry."""
    n_dates = paths.shape[1]
    coefficients: list[NDArray[np.float64] | None] = [None] * (n_dates - 1)
    cashflow = _payoff(paths[:, -1], K, option_type)
    discount = np.exp(-r * dt)

    for k in range(n_dates - 2, -1, -1):
        cashflow = cashflow * discount  # value at date k of following the policy from date k + 1
        s_k = paths[:, k]
        exercise = _payoff(s_k, K, option_type)
        itm = exercise > 0
        if itm.sum() <= degree + 1:
            continue  # too few in-the-money paths to regress: never exercise on this date
        X = _basis(s_k[itm], K, degree)
        beta, *_ = np.linalg.lstsq(X, cashflow[itm], rcond=None)
        coefficients[k] = beta
        exercise_now = np.zeros_like(itm)
        exercise_now[itm] = exercise[itm] > X @ beta
        cashflow = np.where(exercise_now, exercise, cashflow)
    return coefficients


def _apply_policy(
    paths: NDArray[np.float64], K: float, r: float, dt: float, option_type: OptionType,
    coefficients: list[NDArray[np.float64] | None], degree: int,
) -> NDArray[np.float64]:
    """Discounted cashflow on each path from exercising by the fitted rule."""
    n_paths, n_dates = paths.shape
    value = np.zeros(n_paths)
    alive = np.ones(n_paths, dtype=bool)

    for k in range(n_dates - 1):
        beta = coefficients[k]
        if beta is None:
            continue
        s_k = paths[:, k]
        exercise = _payoff(s_k, K, option_type)
        candidates = alive & (exercise > 0)
        stop = np.zeros(n_paths, dtype=bool)
        stop[candidates] = exercise[candidates] > _basis(s_k[candidates], K, degree) @ beta
        value[stop] = np.exp(-r * dt * (k + 1)) * exercise[stop]
        alive &= ~stop

    value[alive] = np.exp(-r * dt * n_dates) * _payoff(paths[alive, -1], K, option_type)
    return value


def lsm_price(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    option_type: OptionType = "put",
    n_paths: int = DEFAULT_LSM_PATHS,
    n_dates: int = DEFAULT_EXERCISE_DATES,
    degree: int = DEFAULT_BASIS_DEGREE,
    seed: int | np.random.Generator | None = None,
    independent_paths: bool = True,
    control_variate: bool = True,
    confidence: float = DEFAULT_CONFIDENCE,
) -> MCResult:
    """Longstaff–Schwartz price of an American option exercisable on ``n_dates`` dates.

    With ``independent_paths`` the exercise rule is fitted on ``n_paths`` paths and
    priced on ``n_paths`` fresh ones (twice the simulation, but no foresight bias).
    With ``control_variate`` the European payoff on the same paths, whose
    Black–Scholes price is known, reduces the variance.
    """
    _validate(S, K, T, sigma, option_type)
    if n_paths < 2 or n_dates < 1 or degree < 1:
        raise ValueError("n_paths must be >= 2, n_dates >= 1 and degree >= 1.")
    rng = np.random.default_rng(seed)
    intrinsic = float(_payoff(S, K, option_type))
    if T == 0:
        return MCResult(intrinsic, 0.0, intrinsic, intrinsic, 0)

    dt = T / n_dates
    pricing_paths = _simulate_paths(S, T, r, sigma, n_paths, n_dates, rng)
    training_paths = _simulate_paths(S, T, r, sigma, n_paths, n_dates, rng) if independent_paths else pricing_paths
    coefficients = _fit_policy(training_paths, K, r, dt, option_type, degree)
    samples = _apply_policy(pricing_paths, K, r, dt, option_type, coefficients, degree)

    if control_variate:
        european = np.exp(-r * T) * _payoff(pricing_paths[:, -1], K, option_type)
        var_x = np.var(european, ddof=1)
        b = np.cov(samples, european, ddof=1)[0, 1] / var_x if var_x > 0 else 0.0
        samples = samples - b * (european - bs.price(S, K, T, r, sigma, option_type))

    estimate = float(np.mean(samples))
    std_error = float(np.std(samples, ddof=1) / np.sqrt(n_paths))
    z_crit = norm.ppf(0.5 + 0.5 * confidence)
    if intrinsic > estimate:  # exercising today beats every simulated policy
        return MCResult(intrinsic, 0.0, intrinsic, intrinsic, n_paths)
    return MCResult(estimate, std_error, estimate - z_crit * std_error, estimate + z_crit * std_error, n_paths)
