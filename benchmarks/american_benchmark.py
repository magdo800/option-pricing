"""American put benchmark: three-way price comparison, exercise boundary and tree convergence.

Returns a markdown table (inserted into the README by run_benchmarks.py) and saves
``figures/american.png``:
    left:   American vs European put across spot, with the payoff;
    middle: early-exercise boundary S*(t);
    right:  binomial error vs steps, CRR vs BBSR.

Run from the repo root:  python benchmarks/american_benchmark.py
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pricing import american as am
from pricing import black_scholes as bs
from pricing import finite_difference as fd

# Longstaff & Schwartz (2001), Table 1 setting.
K, R = 40.0, 0.06
CASES = [(36.0, 0.2, 1.0), (36.0, 0.2, 2.0), (36.0, 0.4, 1.0), (40.0, 0.2, 1.0), (44.0, 0.2, 1.0), (44.0, 0.4, 2.0)]
REFERENCE_STEPS = 20_000  # BBSR tree used as the reference price
TREE_STEPS = 1000
FD_GRID = dict(n_space=800, n_time=800)
LSM_PATHS, LSM_DATES_PER_YEAR = 100_000, 50
SEED = 2026

PLOT = dict(K=K, T=1.0, r=R, sigma=0.2)
SPOTS = np.linspace(25.0, 55.0, 61)
CONVERGENCE_STEPS = np.array([20, 40, 80, 160, 320, 640, 1280, 2560])
OUTPUT = Path(__file__).parent / "figures" / "american.png"

AMERICAN, EUROPEAN, CRR, BBSR = "#257de0", "#f47230", "#f47230", "#257de0"
TEXT_PRIMARY, TEXT_SECONDARY, GRID = "#191919", "#666666", "#e6e6e6"


def timed(fn: Callable[[], object]) -> tuple[object, float]:
    start = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - start


def table() -> str:
    lines = [
        f"American put, K = {K:g}, r = {R:g} (the Longstaff–Schwartz test grid). Reference: BBSR tree "
        f"with {REFERENCE_STEPS:,} steps. Tree: BBSR, {TREE_STEPS} steps. Crank–Nicolson: "
        f"{FD_GRID['n_space']} × {FD_GRID['n_time']} grid with projection. LSM: {LSM_PATHS:,} paths, "
        f"{LSM_DATES_PER_YEAR} exercise dates a year, cubic basis, independent regression paths.",
        "",
        "| S | σ | T | European | American (ref.) | Early-ex. premium | Tree error | CN error | LSM (± s.e.) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    times = {"tree": [], "cn": [], "lsm": []}
    for S, sigma, T in CASES:
        p = dict(S=S, K=K, T=T, r=R, sigma=sigma)
        european = bs.price(**p, option_type="put")
        reference = am.binomial_price(**p, n_steps=REFERENCE_STEPS)
        tree, t_tree = timed(lambda: am.binomial_price(**p, n_steps=TREE_STEPS))
        cn, t_cn = timed(lambda: fd.price(**p, option_type="put", american=True, **FD_GRID))
        lsm, t_lsm = timed(lambda: am.lsm_price(**p, n_paths=LSM_PATHS,
                                                n_dates=int(LSM_DATES_PER_YEAR * T), seed=SEED))
        times["tree"].append(t_tree)
        times["cn"].append(t_cn)
        times["lsm"].append(t_lsm)
        lines.append(
            f"| {S:g} | {sigma:g} | {T:g} | {european:.4f} | **{reference:.4f}** | {reference - european:.4f} "
            f"| {tree - reference:+.1e} | {cn - reference:+.1e} | {lsm.price:.4f} ± {lsm.std_error:.4f} |"
        )
    lines += [
        "",
        f"Time per price (median): tree {np.median(times['tree']) * 1e3:.0f} ms, "
        f"Crank–Nicolson {np.median(times['cn']) * 1e3:.0f} ms, LSM {np.median(times['lsm']) * 1e3:.0f} ms. "
        "LSM agrees to within about two standard errors. Its expected value sits slightly below the "
        "reference, as it should: it prices a Bermudan option (discrete exercise dates) with a "
        "regression-estimated, hence suboptimal, exercise rule; one seeded run can land either side.",
    ]
    return "\n".join(lines)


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


def figure() -> Path:
    fig, (left, middle, right) = plt.subplots(1, 3, figsize=(15, 4.6), dpi=150)

    american = np.array([am.binomial_price(S=s, **PLOT, n_steps=TREE_STEPS) for s in SPOTS])
    european = bs.price(SPOTS, option_type="put", **PLOT)
    boundary = am.exercise_boundary(PLOT["K"], PLOT["T"], PLOT["r"], PLOT["sigma"], n_steps=4000)
    s_star0 = boundary.S_critical[~np.isnan(boundary.S_critical)][0]

    left.plot(SPOTS, np.maximum(K - SPOTS, 0.0), color=TEXT_SECONDARY, linewidth=1, linestyle=":", label="Payoff")
    left.plot(SPOTS, european, color=EUROPEAN, linewidth=2, label="European put (closed form)")
    left.plot(SPOTS, american, color=AMERICAN, linewidth=2, label="American put (BBSR tree)")
    left.axvline(s_star0, color=GRID, linewidth=1.5, zorder=0)
    left.annotate(f"exercise below\nS* = {s_star0:.1f}", xy=(s_star0, 12), xytext=(s_star0 + 1.5, 12),
                  color=TEXT_SECONDARY, fontsize=9)
    style(left, f"Put value, T = {PLOT['T']:g}, σ = {PLOT['sigma']:g}", "Spot S", "Value")
    left.legend(frameon=False, fontsize=9, labelcolor=TEXT_PRIMARY)

    # The tree boundary is a staircase on the lattice of node prices; joining the first
    # date at each level (and the last date) traces the smooth boundary underneath.
    ok = ~np.isnan(boundary.S_critical)
    t_ok, s_ok = boundary.t[ok], boundary.S_critical[ok]
    corners = np.concatenate(([True], np.diff(s_ok) != 0))
    corners[-1] = True
    middle.plot(t_ok[corners], s_ok[corners], color=AMERICAN, linewidth=2)
    middle.fill_between(t_ok[corners], 0, s_ok[corners], color=AMERICAN, alpha=0.08)
    middle.axhline(K, color=TEXT_SECONDARY, linewidth=1, linestyle=":")
    middle.text(0.02, K + 0.2, "strike", color=TEXT_SECONDARY, fontsize=9)
    middle.text(0.35, 0.5 * (s_ok[0] + 30.0), "exercise", color=AMERICAN, fontsize=10)
    middle.text(0.35, K - 2.0, "hold", color=TEXT_PRIMARY, fontsize=10)
    middle.set_ylim(30.0, K + 1.5)
    style(middle, "Early-exercise boundary S*(t) (from a 4000-step tree)", "Calendar time t (years)", "Critical spot S*")

    p = dict(S=36.0, **PLOT)
    reference = am.binomial_price(**p, n_steps=REFERENCE_STEPS)
    line = dict(linewidth=2, markersize=5, markeredgecolor="white", markeredgewidth=1)
    for method, color, marker in (("crr", CRR, "o"), ("bbsr", BBSR, "s")):
        errors = [abs(am.binomial_price(**p, n_steps=int(n), method=method) - reference) for n in CONVERGENCE_STEPS]
        right.loglog(CONVERGENCE_STEPS, errors, color=color, marker=marker, label=method.upper(), **line)
    guide = 0.5 * CONVERGENCE_STEPS[0] * 1e-3 / CONVERGENCE_STEPS
    right.loglog(CONVERGENCE_STEPS, guide, color=TEXT_SECONDARY, linestyle="--", linewidth=1, label="∝ 1/n")
    style(right, "Tree error vs steps (S = 36)", "Steps n", "|price error|")
    right.legend(frameon=False, fontsize=9, labelcolor=TEXT_PRIMARY)

    fig.tight_layout()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT)
    plt.close(fig)
    return OUTPUT


def main() -> str:
    text = table()
    print(text)
    print(f"\nSaved {figure()}")
    return text


if __name__ == "__main__":
    main()
