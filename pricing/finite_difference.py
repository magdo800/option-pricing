"""Crank–Nicolson finite-difference pricing of European and American options.

The Black–Scholes PDE is solved in log-price x = ln S and time-to-expiry
tau = T - t, where it has constant coefficients:

    V_tau = (sigma^2 / 2) V_xx + (r - sigma^2 / 2) V_x - r V,   V(x, 0) = payoff(e^x).

Grid: uniform in x on [ln K - w, ln K + w], with w = N_STD * sigma * sqrt(T)
(widened if needed so that S sits well inside). An even number of intervals puts
the strike exactly on the centre node.

Boundaries (the asymptotes of the true solution far from the strike):
    call:  V(S_min) = 0,                    V(S_max) = S_max - K e^{-r tau}
    put:   V(S_min) = K e^{-r tau} - S_min, V(S_max) = 0

Time-stepping: Crank–Nicolson (theta = 1/2), second order in dx and dtau.
Rannacher smoothing: the first ``rannacher_steps`` CN steps are each replaced
by two fully implicit half-steps. These damp the high-frequency error the
payoff kink at K excites, which CN alone does not damp, and which otherwise
pollutes delta/gamma and spoils the clean second-order convergence.

The solution is interpolated at S with a cubic spline in x; delta and gamma
come from the spline's derivatives, and theta from the PDE itself.

American exercise (``american=True``): after every time step the solution is
projected onto the payoff, V = max(V, payoff), the explicit-projection
approximation of the linear complementarity problem. The put's lower boundary
becomes K - S_min (exercise immediately) and the call's upper boundary
max(S_max - K e^{-r tau}, S_max - K). Projection limits the time accuracy near the
exercise boundary to roughly first order, so refine n_time for American prices.
In the exercise region V equals the payoff and theta is 0.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import solve_banded

OptionType = Literal["call", "put"]

DEFAULT_SPACE_STEPS = 400
DEFAULT_TIME_STEPS = 200
DEFAULT_RANNACHER_STEPS = 2
N_STD = 6.0  # half-width of the log-price domain, in units of sigma * sqrt(T)
SPOT_MARGIN = 2.0  # the domain half-width is at least this multiple of |ln(S/K)|
CRANK_NICOLSON, IMPLICIT = 0.5, 1.0
EXERCISE_REGION_TOL = 1e-10


@dataclass(frozen=True)
class FDResult:
    """Price and Greeks at the requested spot, plus the full solution at t = 0."""

    price: float
    delta: float
    gamma: float
    theta: float  # -dV/dT, per year
    s_grid: np.ndarray
    values: np.ndarray


def _validate(S: float, K: float, T: float, sigma: float, option_type: str,
              n_space: int, n_time: int, rannacher_steps: int) -> None:
    if S <= 0 or K <= 0:
        raise ValueError("S and K must be positive.")
    if T < 0:
        raise ValueError("T must be non-negative.")
    if sigma <= 0:
        raise ValueError("sigma must be positive (the PDE degenerates at sigma = 0).")
    if option_type not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}.")
    if n_space < 4 or n_space % 2:
        raise ValueError("n_space must be an even integer >= 4 (so K is a grid node).")
    if n_time < 1:
        raise ValueError("n_time must be at least 1.")
    if not 0 <= rannacher_steps <= n_time:
        raise ValueError("rannacher_steps must be between 0 and n_time.")


def _payoff(S: np.ndarray | float, K: float, option_type: OptionType) -> np.ndarray:
    return np.maximum(S - K, 0.0) if option_type == "call" else np.maximum(K - S, 0.0)


def _boundaries(s_min: float, s_max: float, K: float, r: float, tau: float,
                option_type: OptionType, american: bool = False) -> tuple[float, float]:
    disc_K = K * np.exp(-r * tau)
    if option_type == "call":
        hi = max(s_max - disc_K, s_max - K) if american else s_max - disc_K
        return 0.0, hi
    lo = max(disc_K - s_min, K - s_min) if american else disc_K - s_min
    return lo, 0.0


@lru_cache(maxsize=8)
def _lhs_banded(m: int, a: float, b: float, c: float, dt: float, theta: float) -> np.ndarray:
    """Banded form of (I - theta dt L) on the m interior nodes, for solve_banded((1, 1), ...)."""
    ab = np.zeros((3, m))
    ab[0, 1:] = -theta * dt * c
    ab[1, :] = 1.0 - theta * dt * b
    ab[2, :-1] = -theta * dt * a
    ab.flags.writeable = False
    return ab


def solve(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    option_type: OptionType = "call",
    n_space: int = DEFAULT_SPACE_STEPS,
    n_time: int = DEFAULT_TIME_STEPS,
    rannacher_steps: int = DEFAULT_RANNACHER_STEPS,
    american: bool = False,
) -> FDResult:
    """Solve the Black–Scholes PDE and return the price and Greeks at spot ``S``.

    ``n_space`` is the number of grid intervals in log-price (even), ``n_time`` the
    number of time steps (each Rannacher step counts as one, split into two halves).
    ``american=True`` allows early exercise (see the module docstring).
    """
    _validate(S, K, T, sigma, option_type, n_space, n_time, rannacher_steps)

    if T == 0:
        intrinsic = float(_payoff(S, K, option_type))
        sign = 1.0 if option_type == "call" else -1.0
        delta = sign * float(sign * (S - K) > 0)
        grid = np.array([S])
        return FDResult(intrinsic, delta, 0.0, 0.0, grid, np.array([intrinsic]))

    x_centre = np.log(K)
    half_width = max(N_STD * sigma * np.sqrt(T), SPOT_MARGIN * abs(np.log(S / K)))
    x = np.linspace(x_centre - half_width, x_centre + half_width, n_space + 1)
    dx = x[1] - x[0]
    s_grid = np.exp(x)
    s_min, s_max = s_grid[0], s_grid[-1]

    # Interior operator L V_i = a V_{i-1} + b V_i + c V_{i+1}.
    diffusion = 0.5 * sigma**2 / dx**2
    convection = (r - 0.5 * sigma**2) / (2.0 * dx)
    a, b, c = diffusion - convection, -2.0 * diffusion - r, diffusion + convection

    dt = T / n_time
    schedule = [(0.5 * dt, IMPLICIT)] * (2 * rannacher_steps) + [(dt, CRANK_NICOLSON)] * (n_time - rannacher_steps)

    payoff = _payoff(s_grid, K, option_type)
    V = payoff
    tau = 0.0
    for step_dt, theta in schedule:
        tau_new = tau + step_dt
        lo_new, hi_new = _boundaries(s_min, s_max, K, r, tau_new, option_type, american)

        explicit = (1.0 - theta) * step_dt
        rhs = V[1:-1] + explicit * (a * V[:-2] + b * V[1:-1] + c * V[2:])
        rhs[0] += theta * step_dt * a * lo_new
        rhs[-1] += theta * step_dt * c * hi_new

        interior = solve_banded((1, 1), _lhs_banded(n_space - 1, a, b, c, step_dt, theta), rhs)
        V = np.concatenate(([lo_new], interior, [hi_new]))
        if american:
            V = np.maximum(V, payoff)
        tau = tau_new

    spline = CubicSpline(x, V)
    x0 = np.log(S)
    value = float(spline(x0))
    v_x, v_xx = float(spline(x0, 1)), float(spline(x0, 2))
    delta = v_x / S
    gamma = (v_xx - v_x) / S**2
    # theta = -dV/dT = -V_tau, read off the PDE.
    theta_greek = -(0.5 * sigma**2 * v_xx + (r - 0.5 * sigma**2) * v_x - r * value)
    if american and value <= float(_payoff(S, K, option_type)) + EXERCISE_REGION_TOL:
        theta_greek = 0.0  # in the exercise region V is the payoff, which does not decay
    return FDResult(value, delta, gamma, theta_greek, s_grid, V)


def price(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    option_type: OptionType = "call",
    n_space: int = DEFAULT_SPACE_STEPS,
    n_time: int = DEFAULT_TIME_STEPS,
    rannacher_steps: int = DEFAULT_RANNACHER_STEPS,
    american: bool = False,
) -> float:
    """Crank–Nicolson price of a European (or American) option (see ``solve`` for Greeks)."""
    return solve(S, K, T, r, sigma, option_type, n_space, n_time, rannacher_steps, american).price
