"""Run all benchmarks: results tables, strike-comparison, American, C++ and convergence plots.

Writes ``benchmarks/results.md``, rewrites the table between the RESULTS markers in
README.md, and saves figures to ``benchmarks/figures/``.

Run from the repo root:  python benchmarks/run_benchmarks.py [--skip-convergence]
"""

from __future__ import annotations

import argparse
import platform
import sys
import timeit
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pricing import black_scholes as bs
from pricing import finite_difference as fd
from pricing import monte_carlo as mc
from pricing import monte_carlo_cpp as mc_cpp

import american_benchmark
import cpp_benchmark
import fd_convergence
import mc_convergence

try:
    import pinn_benchmark
    from pricing import pinn
except ImportError:  # PyTorch not installed: skip the PINN parts
    pinn = pinn_benchmark = None

ROOT = Path(__file__).resolve().parent.parent
FIGURES = Path(__file__).parent / "figures"
RESULTS_FILE = Path(__file__).parent / "results.md"
README = ROOT / "README.md"
RESULTS_MARKERS = ("<!-- RESULTS:START -->", "<!-- RESULTS:END -->")
PINN_MARKERS = ("<!-- PINN:START -->", "<!-- PINN:END -->")
AMERICAN_MARKERS = ("<!-- AMERICAN:START -->", "<!-- AMERICAN:END -->")
CPP_MARKERS = ("<!-- CPP:START -->", "<!-- CPP:END -->")

CASE = dict(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.25)
SEED = 2026
TIMING_REPEATS = 5

STRIKES = np.linspace(60.0, 140.0, 17)
STRIKE_SPOT = 100.0
MC_STRIKE_PATHS = 200_000

CLOSED_FORM, MC_COLOR, FD_COLOR = "#191919", "#257de0", "#f47230"
TEXT_SECONDARY, GRID = "#666666", "#e6e6e6"


def time_call(fn: Callable[[], object]) -> float:
    """Best-of-N wall time of one call, in seconds."""
    timer = timeit.Timer(fn)
    loops, _ = timer.autorange()
    return min(timer.repeat(repeat=TIMING_REPEATS, number=loops)) / loops


def format_time(seconds: float) -> str:
    if seconds < 1e-3:
        return f"{seconds * 1e6:.0f} µs"
    if seconds < 1.0:
        return f"{seconds * 1e3:.1f} ms"
    return f"{seconds:.2f} s"


def results_table() -> str:
    exact = bs.price(**CASE)
    rows: list[tuple[str, str, float, float | None, float]] = []

    rows.append(("Black–Scholes", "closed form", exact, None, time_call(lambda: bs.price(**CASE))))

    for method in mc.METHODS:
        for n in (100_000, 1_000_000):
            fn = lambda method=method, n=n: mc.price(**CASE, n_paths=n, method=method, seed=SEED)
            res = fn()
            rows.append((f"Monte Carlo ({method})", f"{n:,} paths", res.price, res.std_error, time_call(fn)))

    for n_threads, label in ((1, "1 thread"), (0, "all threads")):
        fn = lambda n_threads=n_threads: mc_cpp.price(
            **CASE, n_paths=1_000_000, method="control", seed=SEED, n_threads=n_threads
        )
        res = fn()
        rows.append(("Monte Carlo C++ (control)", f"1,000,000 paths, {label}", res.price, res.std_error, time_call(fn)))

    for n_space, n_time in ((200, 100), (400, 200), (1600, 800)):
        fn = lambda n_space=n_space, n_time=n_time: fd.price(**CASE, n_space=n_space, n_time=n_time)
        rows.append(("Crank–Nicolson", f"{n_space} × {n_time} grid", fn(), None, time_call(fn)))

    if pinn is not None:
        model = pinn.load()
        minutes = pinn.training_info()["training_seconds"] / 60
        params = dict(S=CASE["S"], K=CASE["K"], T=CASE["T"], sigma=CASE["sigma"])
        fn = lambda: pinn.price(model, **params)
        rows.append(("PINN", f"trained once ({minutes:.1f} min)", fn(), None, time_call(fn)))

    lines = [
        f"European call, S = {CASE['S']:g}, K = {CASE['K']:g}, T = {CASE['T']:g}, "
        f"r = {CASE['r']:g}, σ = {CASE['sigma']:g}. Closed-form price **{exact:.6f}**.",
        "",
        "| Method | Setting | Price | Abs. error | Std. error | Time per price |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for name, setting, value, std_err, seconds in rows:
        error = "—" if name == "Black–Scholes" else f"{abs(value - exact):.1e}"
        se = "—" if std_err is None else f"{std_err:.1e}"
        lines.append(f"| {name} | {setting} | {value:.6f} | {error} | {se} | {format_time(seconds)} |")
    lines += [
        "",
        f"_Timings: best of {TIMING_REPEATS} runs, Python {platform.python_version()} "
        f"on {platform.machine()}. Monte Carlo seed {SEED}; its error is one random draw, the "
        "standard error is the expected size._",
    ]
    return "\n".join(lines)


def style(ax: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, color=CLOSED_FORM, fontsize=11, loc="left")
    ax.set_xlabel(xlabel, color=CLOSED_FORM)
    ax.set_ylabel(ylabel, color=CLOSED_FORM)
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.tick_params(colors=TEXT_SECONDARY, which="both")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def strike_comparison_plot() -> Path:
    params = dict(S=STRIKE_SPOT, T=CASE["T"], r=CASE["r"], sigma=CASE["sigma"])
    exact = bs.price(K=STRIKES, **params)
    mc_results = [mc.price(K=k, **params, n_paths=MC_STRIKE_PATHS, method="control", seed=SEED) for k in STRIKES]
    mc_prices = np.array([res.price for res in mc_results])
    mc_se = np.array([res.std_error for res in mc_results])
    fd_prices = np.array([fd.price(K=k, **params) for k in STRIKES])

    fine = np.linspace(STRIKES[0], STRIKES[-1], 200)
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6), dpi=150)

    # The three methods agree to plotting precision, so MC is a hollow ring around the FD square.
    left.plot(fine, bs.price(K=fine, **params), color=CLOSED_FORM, linewidth=1.5, label="Closed form")
    left.plot(STRIKES, mc_prices, linestyle="none", marker="o", markersize=11, markerfacecolor="none",
              markeredgecolor=MC_COLOR, markeredgewidth=2, label="Monte Carlo (control variate)")
    left.plot(STRIKES, fd_prices, linestyle="none", marker="s", markersize=5, color=FD_COLOR,
              markeredgecolor="white", markeredgewidth=0.8, label="Crank–Nicolson")
    style(left, f"Call price across strikes (S = {STRIKE_SPOT:g})", "Strike K", "Price")
    left.legend(frameon=False, fontsize=9, labelcolor=CLOSED_FORM)

    line = dict(linewidth=2, markersize=5, markeredgecolor="white", markeredgewidth=1)
    right.semilogy(STRIKES, np.abs(mc_prices - exact), color=MC_COLOR, marker="o",
                   label=f"Monte Carlo |error| ({MC_STRIKE_PATHS:,} paths)", **line)
    right.semilogy(STRIKES, mc_se, color=MC_COLOR, linestyle="--", linewidth=1, label="Monte Carlo standard error")
    right.semilogy(STRIKES, np.abs(fd_prices - exact), color=FD_COLOR, marker="s",
                   label="Crank–Nicolson |error| (400 × 200)", **line)
    style(right, "Absolute error vs closed form", "Strike K", "|price error|")
    right.set_ylim(bottom=1e-7)  # leaves room for the legend below the curves
    right.legend(frameon=False, fontsize=9, labelcolor=CLOSED_FORM, loc="lower right")

    fig.tight_layout()
    path = FIGURES / "strike_comparison.png"
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def update_readme(content: str, markers: tuple[str, str]) -> None:
    """Replace the text between a pair of marker comments in README.md."""
    start_marker, end_marker = markers
    text = README.read_text()
    start, end = text.find(start_marker), text.find(end_marker)
    if start == -1 or end == -1:
        print(f"README has no {start_marker} markers; section not updated.", file=sys.stderr)
        return
    README.write_text(text[: start + len(start_marker)] + "\n" + content + "\n" + text[end:])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--skip-convergence", action="store_true", help="skip the slow convergence studies")
    args = parser.parse_args()

    table = results_table()
    print(table)
    RESULTS_FILE.write_text(table + "\n")
    update_readme(table, RESULTS_MARKERS)
    print(f"\nSaved {strike_comparison_plot()}")

    if pinn_benchmark is not None:
        update_readme(pinn_benchmark.main(), PINN_MARKERS)

    update_readme(american_benchmark.main(), AMERICAN_MARKERS)
    update_readme(cpp_benchmark.main(), CPP_MARKERS)

    if not args.skip_convergence:
        mc_convergence.main()
        fd_convergence.main()


if __name__ == "__main__":
    main()
