"""Finite-difference convergence study.

Left:  price error vs grid size, halving dx and dt together -> slope -2.
Right: gamma error at the strike vs number of time steps on a fine space grid,
       plain Crank–Nicolson vs Crank–Nicolson with Rannacher smoothing.

Run from the repo root:  python benchmarks/fd_convergence.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pricing import black_scholes as bs
from pricing import finite_difference as fd

PARAMS = dict(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.25)
SPACE_STEPS = 2 ** np.arange(5, 12)  # 32 ... 2048, with n_time = n_space / 2
FIXED_SPACE = 1000
TIME_STEPS = np.array([10, 20, 40, 80, 160, 320, 640])
OUTPUT = Path(__file__).parent / "figures" / "fd_convergence.png"

RANNACHER, PLAIN = "#257de0", "#f47230"
TEXT_PRIMARY, TEXT_SECONDARY, GRID = "#191919", "#666666", "#e6e6e6"


def style(ax: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, color=TEXT_PRIMARY, fontsize=11, loc="left")
    ax.set_xlabel(xlabel, color=TEXT_PRIMARY)
    ax.set_ylabel(ylabel, color=TEXT_PRIMARY)
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.tick_params(colors=TEXT_SECONDARY, which="both")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def main() -> None:
    exact_price, exact_gamma = bs.price(**PARAMS), bs.gamma(**PARAMS)
    line = dict(linewidth=2, markersize=5, markeredgecolor="white", markeredgewidth=1)

    price_err = np.array([abs(fd.price(**PARAMS, n_space=int(n), n_time=int(n) // 2) - exact_price)
                          for n in SPACE_STEPS])
    order = -np.polyfit(np.log(SPACE_STEPS), np.log(price_err), 1)[0]
    print(f"Price error: fitted order {order:.3f}; error at n_space={SPACE_STEPS[-1]}: {price_err[-1]:.2e}")

    gamma_err = {
        steps: np.array([abs(fd.solve(**PARAMS, n_space=FIXED_SPACE, n_time=int(n), rannacher_steps=steps).gamma
                             - exact_gamma) for n in TIME_STEPS])
        for steps in (0, 2)
    }
    for steps, err in gamma_err.items():
        print(f"Gamma error, rannacher_steps={steps}: " + ", ".join(f"{e:.1e}" for e in err))

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6), dpi=150)

    left.loglog(SPACE_STEPS, price_err, color=RANNACHER, marker="o", label=f"Crank–Nicolson + Rannacher (order {order:.2f})", **line)
    ref = price_err[0] * (SPACE_STEPS[0] / SPACE_STEPS) ** 2
    left.loglog(SPACE_STEPS, ref, color=TEXT_SECONDARY, linestyle="--", linewidth=1, label=r"$\propto \Delta x^{2}$")
    style(left, "Price error, refining dx and dt together", "Space intervals (time steps = half)", "|price error| at S = K")
    left.legend(frameon=False, fontsize=9, labelcolor=TEXT_PRIMARY, loc="lower left")

    right.loglog(TIME_STEPS, gamma_err[0], color=PLAIN, marker="s", label="Plain Crank–Nicolson", **line)
    right.loglog(TIME_STEPS, gamma_err[2], color=RANNACHER, marker="o", label="With Rannacher (2 steps)", **line)
    right.axhline(exact_gamma, color=TEXT_SECONDARY, linestyle=":", linewidth=1)
    right.annotate(f"true gamma = {exact_gamma:.4f}", (TIME_STEPS[0], exact_gamma), xytext=(0, 4),
                   textcoords="offset points", fontsize=8, color=TEXT_SECONDARY)
    style(right, f"Gamma at the strike ({FIXED_SPACE} space intervals)", "Time steps", "|gamma error|")
    right.legend(frameon=False, fontsize=9, labelcolor=TEXT_PRIMARY, loc="lower left")

    fig.tight_layout()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT)
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
