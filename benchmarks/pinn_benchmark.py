"""PINN accuracy and speed against the closed form, finite differences and Monte Carlo.

Run from the repo root:  python benchmarks/pinn_benchmark.py
Prints a markdown summary (also used by run_benchmarks.py) and saves figures/pinn_accuracy.png.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pricing import black_scholes as bs
from pricing import finite_difference as fd
from pricing import monte_carlo as mc
from pricing import pinn

K = 100.0
N_BATCH = 10_000
N_SLOW = 20  # options priced one by one for FD / MC timing
SEED = 2026
OUTPUT = Path(__file__).parent / "figures" / "pinn_accuracy.png"

SERIES = ("#257de0", "#f47230", "#00b894")
TEXT_PRIMARY, TEXT_SECONDARY, GRID = "#191919", "#666666", "#e6e6e6"


def eval_grid() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.linspace(0.5, 2.0, 61)
    T = np.linspace(0.02, 1.0, 50)
    sigma = np.linspace(0.1, 0.5, 17)
    X, TT, SS = np.meshgrid(x, T, sigma, indexing="ij")
    return X * K, TT, SS


def wall_time(fn: Callable[[], object], repeats: int = 5) -> float:
    best = np.inf
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - start)
    return best


def fmt(seconds: float) -> str:
    if seconds < 1e-3:
        return f"{seconds * 1e6:.1f} µs"
    return f"{seconds * 1e3:.1f} ms" if seconds < 1 else f"{seconds:.1f} s"


def summary(model: pinn.BlackScholesPINN) -> str:
    c, info = model.config, pinn.training_info()
    S, T, sigma = eval_grid()
    exact = bs.price(S, K, T, c.r, sigma)
    err = np.abs(pinn.price(model, S, K, T, sigma) - exact)
    priced = exact > 1.0
    rel = err[priced] / exact[priced]

    rng = np.random.default_rng(SEED)
    S_b = K * rng.uniform(0.5, 2.0, N_BATCH)
    T_b = rng.uniform(0.02, 1.0, N_BATCH)
    sig_b = rng.uniform(c.sigma_min, c.sigma_max, N_BATCH)
    per_price = {
        "Black–Scholes (vectorised)": wall_time(lambda: bs.price(S_b, K, T_b, c.r, sig_b)) / N_BATCH,
        "PINN (batch)": wall_time(lambda: pinn.price(model, S_b, K, T_b, sig_b)) / N_BATCH,
        "Crank–Nicolson (400 × 200, one solve per option)": wall_time(
            lambda: [fd.price(S_b[i], K, T_b[i], c.r, sig_b[i]) for i in range(N_SLOW)], repeats=2) / N_SLOW,
        "Monte Carlo (control, 100k paths)": wall_time(
            lambda: [mc.price(S_b[i], K, T_b[i], c.r, sig_b[i], method="control", seed=i) for i in range(N_SLOW)],
            repeats=2) / N_SLOW,
    }
    train_s = info["training_seconds"]
    break_even = train_s / (per_price["Crank–Nicolson (400 × 200, one solve per option)"] - per_price["PINN (batch)"])

    lines = [
        f"Domain: S/K ∈ [0.5, 2], T ∈ [0.02, 1], σ ∈ [{c.sigma_min}, {c.sigma_max}], r = {c.r} "
        f"({err.size:,} test points, K = {K:g}). Training: **{train_s / 60:.1f} min** on a laptop CPU.",
        "",
        "| PINN error vs closed form | Value |",
        "|---|---:|",
        f"| Mean absolute error | {err.mean():.3f} |",
        f"| Median absolute error | {np.median(err):.3f} |",
        f"| Max absolute error | {err.max():.3f} |",
        f"| Mean relative error (price > 1) | {100 * rel.mean():.2f}% |",
        f"| 99th-percentile relative error (price > 1) | {100 * np.quantile(rel, 0.99):.2f}% |",
        "",
        "| Method | Time per price |",
        "|---|---:|",
        *[f"| {name} | {fmt(t)} |" for name, t in per_price.items()],
        "",
        f"Once trained, the PINN is ~{per_price['Crank–Nicolson (400 × 200, one solve per option)'] / per_price['PINN (batch)']:,.0f}× "
        f"faster per price than a Crank–Nicolson solve, so its {train_s / 60:.1f} min of training pays off after "
        f"~{break_even:,.0f} prices. Caveats: one Crank–Nicolson solve prices every spot on its grid for a given "
        "(T, σ), so the gap shrinks when many spots share an expiry and volatility; the PINN is less accurate than "
        "Crank–Nicolson (errors ~10⁻³ on the default grid), roughly on a par with 100k-path Monte Carlo; and it "
        "is slower than the closed form, which is what you would use for this model in practice. The PINN's "
        "value is in problems with no closed form, where one network covers a whole parameter range.",
    ]
    return "\n".join(lines)


def style(ax: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, color=TEXT_PRIMARY, fontsize=11, loc="left")
    ax.set_xlabel(xlabel, color=TEXT_PRIMARY)
    ax.set_ylabel(ylabel, color=TEXT_PRIMARY)
    ax.tick_params(colors=TEXT_SECONDARY, which="both")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def figure(model: pinn.BlackScholesPINN) -> Path:
    c = model.config
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6), dpi=150, gridspec_kw=dict(width_ratios=[1, 1.15]))

    x_line = np.linspace(0.5, 2.0, 200)
    x_dots = np.linspace(0.5, 2.0, 16)
    for color, sigma in zip(SERIES, (0.1, 0.3, 0.5)):
        left.plot(x_line * K, bs.price(x_line * K, K, 1.0, c.r, sigma), color=color, linewidth=1.5)
        left.plot(x_dots * K, pinn.price(model, x_dots * K, K, 1.0, sigma), linestyle="none", marker="o",
                  markersize=7, markerfacecolor="none", markeredgecolor=color, markeredgewidth=1.5,
                  label=f"σ = {sigma}")
    left.plot([], [], color=TEXT_SECONDARY, linewidth=1.5, label="closed form (line)")
    left.plot([], [], linestyle="none", marker="o", markerfacecolor="none", markeredgecolor=TEXT_SECONDARY,
              label="PINN (rings)")
    left.grid(True, color=GRID, linewidth=0.8)
    style(left, "One network, three volatilities (T = 1)", "Spot S (K = 100)", "Call price")
    left.legend(frameon=False, fontsize=9, labelcolor=TEXT_PRIMARY, loc="upper left")

    S, T, sigma = eval_grid()
    err = np.abs(pinn.price(model, S, K, T, sigma) - bs.price(S, K, T, c.r, sigma)).max(axis=1)  # worst over T
    mesh = right.pcolormesh(S[:, 0, 0], sigma[0, 0, :], err.T, cmap="Blues", shading="auto")
    bar = fig.colorbar(mesh, ax=right)
    bar.set_label("max over T of |error| (K = 100)", color=TEXT_PRIMARY)
    bar.ax.tick_params(colors=TEXT_SECONDARY)
    bar.outline.set_visible(False)
    style(right, "Worst-case PINN error over T ∈ [0.02, 1]", "Spot S (K = 100)", "Volatility σ")

    fig.tight_layout()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT)
    plt.close(fig)
    return OUTPUT


def main() -> str:
    model = pinn.load()
    text = summary(model)
    print(text)
    print(f"\nSaved {figure(model)}")
    return text


if __name__ == "__main__":
    main()
