"""Monte Carlo pricing of European options under Black–Scholes dynamics.

Under the risk-neutral measure the terminal stock price is sampled exactly,
with no time-stepping:

    S_T = S exp((r - sigma^2 / 2) T + sigma sqrt(T) Z),   Z ~ N(0, 1).

The price is the discounted mean payoff, reported with its standard error and
a confidence interval. Three estimators are available:

    * "plain":       independent draws.
    * "antithetic":  each Z is paired with -Z; the sample is the pair average.
    * "control":     control variate X = e^{-rT} S_T, whose mean S is known
                     exactly; the coefficient b = Cov(Y, X) / Var(X) is
                     estimated from the same samples.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.stats import norm

OptionType = Literal["call", "put"]
Method = Literal["plain", "antithetic", "control"]
METHODS: tuple[str, ...] = ("plain", "antithetic", "control")

DEFAULT_PATHS = 100_000
DEFAULT_CONFIDENCE = 0.95


@dataclass(frozen=True)
class MCResult:
    """Monte Carlo estimate with its sampling uncertainty."""

    price: float
    std_error: float
    ci_low: float
    ci_high: float
    n_paths: int  # number of simulated terminal prices (antithetic pairs count twice)

    def contains(self, value: float) -> bool:
        """True if ``value`` lies inside the confidence interval."""
        return self.ci_low <= value <= self.ci_high


def _validate(S: float, K: float, T: float, sigma: float, option_type: str, method: str, n_paths: int) -> None:
    if S <= 0 or K <= 0:
        raise ValueError("S and K must be positive.")
    if T < 0 or sigma < 0:
        raise ValueError("T and sigma must be non-negative.")
    if option_type not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}.")
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}.")
    if n_paths < 2:
        raise ValueError("n_paths must be at least 2.")


def terminal_prices(S: float, T: float, r: float, sigma: float, z: np.ndarray) -> np.ndarray:
    """Exact GBM terminal prices for standard normal draws ``z``."""
    return S * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * z)


def _payoff(S_T: np.ndarray, K: float, option_type: OptionType) -> np.ndarray:
    return np.maximum(S_T - K, 0.0) if option_type == "call" else np.maximum(K - S_T, 0.0)


def _samples(
    S: float, K: float, T: float, r: float, sigma: float,
    option_type: OptionType, method: Method, n_paths: int, rng: np.random.Generator,
) -> tuple[np.ndarray, int]:
    """Return i.i.d. samples whose mean is the price estimate, and the path count used."""
    discount = np.exp(-r * T)

    if method == "antithetic":
        n_pairs = n_paths // 2
        z = rng.standard_normal(n_pairs)
        y_plus = discount * _payoff(terminal_prices(S, T, r, sigma, z), K, option_type)
        y_minus = discount * _payoff(terminal_prices(S, T, r, sigma, -z), K, option_type)
        return 0.5 * (y_plus + y_minus), 2 * n_pairs

    z = rng.standard_normal(n_paths)
    S_T = terminal_prices(S, T, r, sigma, z)
    y = discount * _payoff(S_T, K, option_type)
    if method == "plain":
        return y, n_paths

    # Control variate: X = e^{-rT} S_T has known mean S under the risk-neutral measure.
    x = discount * S_T
    var_x = np.var(x, ddof=1)
    b = np.cov(y, x, ddof=1)[0, 1] / var_x if var_x > 0 else 0.0
    return y - b * (x - S), n_paths


def price(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    option_type: OptionType = "call",
    n_paths: int = DEFAULT_PATHS,
    method: Method = "plain",
    seed: int | np.random.Generator | None = None,
    confidence: float = DEFAULT_CONFIDENCE,
) -> MCResult:
    """Monte Carlo price of a European option.

    ``seed`` may be an int (reproducible), a ``numpy.random.Generator`` or None.
    For ``method="antithetic"`` an odd ``n_paths`` is rounded down to even.
    """
    _validate(S, K, T, sigma, option_type, method, n_paths)
    rng = np.random.default_rng(seed)
    samples, used = _samples(S, K, T, r, sigma, option_type, method, n_paths, rng)

    estimate = float(np.mean(samples))
    std_error = float(np.std(samples, ddof=1) / np.sqrt(samples.size))
    z_crit = norm.ppf(0.5 + 0.5 * confidence)
    return MCResult(
        price=estimate,
        std_error=std_error,
        ci_low=estimate - z_crit * std_error,
        ci_high=estimate + z_crit * std_error,
        n_paths=used,
    )
