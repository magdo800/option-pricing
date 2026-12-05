"""Monte Carlo convergence study: RMS pricing error vs number of paths.

For each path count N and each estimator, the option is priced ``N_REPEATS``
times with independent seeds; the root-mean-square error against the closed
form is plotted on log-log axes. All estimators should show slope -1/2.

Run from the repo root:  python benchmarks/mc_convergence.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pricing import black_scholes as bs
from pricing import monte_carlo as mc

PARAMS = dict(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.25)
PATH_COUNTS = 2 ** np.arange(8, 19)  # 256 ... 262,144
N_REPEATS = 200
BASE_SEED = 2026
OUTPUT = Path(__file__).parent / "figures" / "mc_convergence.png"

LABELS = {"plain": "Plain", "antithetic": "Antithetic", "control": "Control variate"}
COLORS = {"plain": "#257de0", "antithetic": "#f47230", "control": "#00b894"}
MARKERS = {"plain": "o", "antithetic": "s", "control": "^"}
TEXT_PRIMARY, TEXT_SECONDARY, GRID = "#191919", "#666666", "#e6e6e6"


def rms_errors(method: str) -> np.ndarray:
    exact = bs.price(**PARAMS)
    rng = np.random.default_rng(BASE_SEED)
    errors = []
    for n in PATH_COUNTS:
        estimates = [mc.price(**PARAMS, n_paths=int(n), method=method, seed=rng).price for _ in range(N_REPEATS)]
        errors.append(np.sqrt(np.mean((np.array(estimates) - exact) ** 2)))
    return np.array(errors)


def main() -> None:
    results = {m: rms_errors(m) for m in mc.METHODS}

    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=150)
    for method, err in results.items():
        slope = np.polyfit(np.log(PATH_COUNTS), np.log(err), 1)[0]
        print(f"{LABELS[method]:>15}: fitted slope {slope:+.3f}, RMSE at N={PATH_COUNTS[-1]:,}: {err[-1]:.2e}")
        ax.loglog(PATH_COUNTS, err, color=COLORS[method], marker=MARKERS[method], markersize=5,
                  linewidth=2, markeredgecolor="white", markeredgewidth=1,
                  label=f"{LABELS[method]} (slope {slope:.2f})")
        ax.annotate(LABELS[method], (PATH_COUNTS[-1], err[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=9, color=TEXT_PRIMARY)

    # Reference slope -1/2 through the plain estimator's first point.
    ref = results["plain"][0] * np.sqrt(PATH_COUNTS[0] / PATH_COUNTS)
    ax.loglog(PATH_COUNTS, ref, color=TEXT_SECONDARY, linestyle="--", linewidth=1, label=r"$\propto N^{-1/2}$")

    ax.set_xlabel("Number of paths N", color=TEXT_PRIMARY)
    ax.set_ylabel("RMS error vs closed form", color=TEXT_PRIMARY)
    ax.set_title(f"Monte Carlo convergence: ATM call, {N_REPEATS} repeats per N", color=TEXT_PRIMARY,
                 fontsize=11, loc="left")
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.tick_params(colors=TEXT_SECONDARY, which="both")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.set_xlim(PATH_COUNTS[0] / 1.5, PATH_COUNTS[-1] * 4)
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT_PRIMARY, loc="lower left")
    fig.tight_layout()

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT)
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
