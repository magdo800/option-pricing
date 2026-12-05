"""Closed-form Black–Scholes prices and Greeks for European options.

All functions take spot ``S``, strike ``K``, time to expiry ``T`` (years),
continuously compounded risk-free rate ``r`` and volatility ``sigma``
(annualised), plus ``option_type`` ("call" or "put"). Inputs may be scalars or
NumPy arrays and are broadcast together; scalar inputs return a Python float.

Conventions:
    * vega and rho are per unit change (e.g. sigma 0.20 -> 1.20), not per 1%.
    * theta is per year and measures the change in value as calendar time
      passes, i.e. theta = -dV/dT.

Degenerate case (T = 0 or sigma = 0): the terminal stock price is known, so
the option is worth its discounted intrinsic value
max(±(S - K e^{-rT}), 0). Prices and delta take their limiting values;
gamma and vega are returned as 0 (at exactly-at-the-money forward they are
really Dirac-like spikes).
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import norm

OptionType = Literal["call", "put"]
FloatOrArray = float | NDArray[np.float64]


def _prepare(
    S: ArrayLike, K: ArrayLike, T: ArrayLike, r: ArrayLike, sigma: ArrayLike
) -> tuple[NDArray[np.float64], ...]:
    """Validate inputs and broadcast them to a common float shape."""
    S, K, T, r, sigma = np.broadcast_arrays(
        *(np.asarray(x, dtype=float) for x in (S, K, T, r, sigma))
    )
    if np.any(S <= 0) or np.any(K <= 0):
        raise ValueError("S and K must be positive.")
    if np.any(T < 0) or np.any(sigma < 0):
        raise ValueError("T and sigma must be non-negative.")
    return S, K, T, r, sigma


def _d1_d2(
    S: NDArray[np.float64],
    K: NDArray[np.float64],
    T: NDArray[np.float64],
    r: NDArray[np.float64],
    sigma: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return d1, d2 and sigma*sqrt(T), with d1 = d2 = ±inf when sigma*sqrt(T) = 0."""
    vol_sqrt_t = sigma * np.sqrt(T)
    degenerate = vol_sqrt_t == 0.0
    log_moneyness = np.log(S / K) + r * T  # log(S / (K e^{-rT}))

    safe_vol = np.where(degenerate, 1.0, vol_sqrt_t)
    d1_regular = (log_moneyness + 0.5 * vol_sqrt_t**2) / safe_vol
    limit = np.where(log_moneyness > 0, np.inf, np.where(log_moneyness < 0, -np.inf, 0.0))

    d1 = np.where(degenerate, limit, d1_regular)
    d2 = np.where(degenerate, limit, d1_regular - vol_sqrt_t)
    return d1, d2, vol_sqrt_t


def _check_type(option_type: str) -> None:
    if option_type not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}.")


def _out(x: NDArray[np.float64]) -> FloatOrArray:
    """Return a Python float for 0-d results, otherwise the array."""
    return float(x) if np.ndim(x) == 0 else x


def price(
    S: ArrayLike,
    K: ArrayLike,
    T: ArrayLike,
    r: ArrayLike,
    sigma: ArrayLike,
    option_type: OptionType = "call",
) -> FloatOrArray:
    """Black–Scholes price of a European call or put."""
    _check_type(option_type)
    S, K, T, r, sigma = _prepare(S, K, T, r, sigma)
    d1, d2, _ = _d1_d2(S, K, T, r, sigma)
    discounted_strike = K * np.exp(-r * T)
    if option_type == "call":
        value = S * norm.cdf(d1) - discounted_strike * norm.cdf(d2)
    else:
        value = discounted_strike * norm.cdf(-d2) - S * norm.cdf(-d1)
    return _out(value)


def delta(
    S: ArrayLike,
    K: ArrayLike,
    T: ArrayLike,
    r: ArrayLike,
    sigma: ArrayLike,
    option_type: OptionType = "call",
) -> FloatOrArray:
    """dV/dS. Call: N(d1) in [0, 1]; put: N(d1) - 1 in [-1, 0]."""
    _check_type(option_type)
    S, K, T, r, sigma = _prepare(S, K, T, r, sigma)
    d1, _, _ = _d1_d2(S, K, T, r, sigma)
    value = norm.cdf(d1) if option_type == "call" else norm.cdf(d1) - 1.0
    return _out(value)


def gamma(
    S: ArrayLike,
    K: ArrayLike,
    T: ArrayLike,
    r: ArrayLike,
    sigma: ArrayLike,
    option_type: OptionType = "call",
) -> FloatOrArray:
    """d²V/dS², identical for calls and puts: phi(d1) / (S sigma sqrt(T))."""
    _check_type(option_type)
    S, K, T, r, sigma = _prepare(S, K, T, r, sigma)
    d1, _, vol_sqrt_t = _d1_d2(S, K, T, r, sigma)
    degenerate = vol_sqrt_t == 0.0
    safe_vol = np.where(degenerate, 1.0, vol_sqrt_t)
    value = np.where(degenerate, 0.0, norm.pdf(d1) / (S * safe_vol))
    return _out(value)


def vega(
    S: ArrayLike,
    K: ArrayLike,
    T: ArrayLike,
    r: ArrayLike,
    sigma: ArrayLike,
    option_type: OptionType = "call",
) -> FloatOrArray:
    """dV/dsigma, identical for calls and puts: S phi(d1) sqrt(T)."""
    _check_type(option_type)
    S, K, T, r, sigma = _prepare(S, K, T, r, sigma)
    d1, _, vol_sqrt_t = _d1_d2(S, K, T, r, sigma)
    value = np.where(vol_sqrt_t == 0.0, 0.0, S * norm.pdf(d1) * np.sqrt(T))
    return _out(value)


def theta(
    S: ArrayLike,
    K: ArrayLike,
    T: ArrayLike,
    r: ArrayLike,
    sigma: ArrayLike,
    option_type: OptionType = "call",
) -> FloatOrArray:
    """-dV/dT, per year (divide by 365 for per calendar day)."""
    _check_type(option_type)
    S, K, T, r, sigma = _prepare(S, K, T, r, sigma)
    d1, d2, vol_sqrt_t = _d1_d2(S, K, T, r, sigma)
    degenerate = vol_sqrt_t == 0.0
    safe_sqrt_t = np.where(degenerate, 1.0, np.sqrt(T))
    time_decay = np.where(degenerate, 0.0, -S * norm.pdf(d1) * sigma / (2.0 * safe_sqrt_t))
    rate_term = r * K * np.exp(-r * T)
    if option_type == "call":
        value = time_decay - rate_term * norm.cdf(d2)
    else:
        value = time_decay + rate_term * norm.cdf(-d2)
    return _out(value)


def rho(
    S: ArrayLike,
    K: ArrayLike,
    T: ArrayLike,
    r: ArrayLike,
    sigma: ArrayLike,
    option_type: OptionType = "call",
) -> FloatOrArray:
    """dV/dr. Call: K T e^{-rT} N(d2); put: -K T e^{-rT} N(-d2)."""
    _check_type(option_type)
    S, K, T, r, sigma = _prepare(S, K, T, r, sigma)
    _, d2, _ = _d1_d2(S, K, T, r, sigma)
    discounted = K * T * np.exp(-r * T)
    value = discounted * norm.cdf(d2) if option_type == "call" else -discounted * norm.cdf(-d2)
    return _out(value)
