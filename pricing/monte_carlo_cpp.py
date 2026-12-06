"""C++ Monte Carlo pricer for European options, called through pybind11.

Same model and estimators as :mod:`pricing.monte_carlo` (plain, antithetic,
control variate), so at equal path count the standard errors match. The C++
version streams the paths, keeping only running moments, so memory use is
constant in ``n_paths``, and it splits the work across threads.

Prices are not bit-identical to the NumPy version: C++ uses ``std::mt19937_64``
with ``std::normal_distribution``, NumPy uses PCG64 with a ziggurat sampler.
For a given ``seed`` the C++ result is the same for any ``n_threads``, because
each fixed-size chunk of paths has its own generator seeded from (seed, chunk).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from pricing._mc_cpp import CHUNK_SIZE
from pricing._mc_cpp import price as _price
from pricing.monte_carlo import (
    DEFAULT_CONFIDENCE,
    DEFAULT_PATHS,
    MCResult,
    Method,
    OptionType,
    _validate,
)

__all__ = ["CHUNK_SIZE", "price"]

_SEED_BITS = 2**64


def _seed_to_int(seed: int | np.random.Generator | None) -> int:
    """Turn the ``seed`` argument into an unsigned 64-bit integer."""
    if seed is None:
        seed = np.random.default_rng()
    if isinstance(seed, np.random.Generator):
        return int(seed.integers(0, _SEED_BITS, dtype=np.uint64))
    return int(seed) % _SEED_BITS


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
    n_threads: int = 0,
) -> MCResult:
    """Monte Carlo price of a European option, computed in C++.

    Arguments as for :func:`pricing.monte_carlo.price`, plus ``n_threads``
    (0 means all hardware threads).
    """
    _validate(S, K, T, sigma, option_type, method, n_paths)
    if n_threads < 0:
        raise ValueError("n_threads must be non-negative.")
    estimate, std_error, used = _price(
        S, K, T, r, sigma, option_type == "call", n_paths, method, _seed_to_int(seed), n_threads
    )
    z_crit = norm.ppf(0.5 + 0.5 * confidence)
    return MCResult(
        price=estimate,
        std_error=std_error,
        ci_low=estimate - z_crit * std_error,
        ci_high=estimate + z_crit * std_error,
        n_paths=used,
    )
