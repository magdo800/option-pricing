"""C++ vs NumPy Monte Carlo benchmark: runtime, memory and thread scaling.

Returns a markdown table (inserted into the README by run_benchmarks.py) and saves
``figures/cpp_benchmark.png``:
    left:  runtime vs number of paths, NumPy vs C++ on 1 thread and on all threads;
    right: C++ speed-up vs number of threads.

All timings use the control-variate estimator, the one used in practice.

Run from the repo root:  python benchmarks/cpp_benchmark.py
"""

from __future__ import annotations

import os
import platform
import time
import tracemalloc
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pricing import black_scholes as bs
from pricing import monte_carlo as mc
from pricing import monte_carlo_cpp as mc_cpp

CASE = dict(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.25)
METHOD = "control"
SEED = 2026
PATHS = [10**4, 10**5, 10**6, 10**7, 10**8, 10**9]
NUMPY_MAX_PATHS = 10**7  # beyond this NumPy needs several GB of RAM
SCALING_PATHS = 10**7
N_CPUS = os.cpu_count() or 1
THREADS = list(range(1, N_CPUS + 1))
OUTPUT = Path(__file__).parent / "figures" / "cpp_benchmark.png"

NUMPY, CPP_1, CPP_ALL = "#f47230", "#7a5ccc", "#257de0"
TEXT_PRIMARY, TEXT_SECONDARY, GRID = "#191919", "#666666", "#e6e6e6"


def best_time(fn: Callable[[], object], n_paths: int) -> float:
    """Best wall time over a few runs (fewer runs for the big path counts)."""
    repeats = 5 if n_paths <= 10**7 else 2
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - start)
    return best


def numpy_peak_bytes(n_paths: int) -> int:
    """Peak memory NumPy allocates for one price (NumPy reports its arrays to tracemalloc)."""
    tracemalloc.start()
    mc.price(**CASE, n_paths=n_paths, method=METHOD, seed=SEED)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak


def format_time(seconds: float) -> str:
    if seconds < 1e-3:
        return f"{seconds * 1e6:.0f} µs"
    if seconds < 1.0:
        return f"{seconds * 1e3:.1f} ms"
    return f"{seconds:.2f} s"


def power_of_ten(n: int) -> str:
    """10**k written as 10ᵏ."""
    return "10" + str(len(str(n)) - 1).translate(str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹"))


def format_bytes(n: float) -> str:
    for unit, size in (("GB", 1e9), ("MB", 1e6), ("kB", 1e3)):
        if n >= size:
            return f"{n / size:.1f} {unit}" if n < 10 * size else f"{n / size:.0f} {unit}"
    return f"{n:.0f} B"


def timings() -> dict[str, dict[int, float]]:
    out: dict[str, dict[int, float]] = {"numpy": {}, "cpp_1": {}, "cpp_all": {}}
    for n in PATHS:
        if n <= NUMPY_MAX_PATHS:
            out["numpy"][n] = best_time(lambda: mc.price(**CASE, n_paths=n, method=METHOD, seed=SEED), n)
        out["cpp_1"][n] = best_time(
            lambda: mc_cpp.price(**CASE, n_paths=n, method=METHOD, seed=SEED, n_threads=1), n
        )
        out["cpp_all"][n] = best_time(
            lambda: mc_cpp.price(**CASE, n_paths=n, method=METHOD, seed=SEED, n_threads=0), n
        )
    return out


def thread_scaling() -> list[float]:
    """Speed-up over one thread, for 1..N_CPUS threads."""
    times = [
        best_time(lambda k=k: mc_cpp.price(**CASE, n_paths=SCALING_PATHS, method=METHOD, seed=SEED, n_threads=k),
                  SCALING_PATHS)
        for k in THREADS
    ]
    return [times[0] / t for t in times]


def table(t: dict[str, dict[int, float]]) -> str:
    exact = bs.price(**CASE)
    big = mc_cpp.price(**CASE, n_paths=PATHS[-1], method=METHOD, seed=SEED)
    per_path = numpy_peak_bytes(NUMPY_MAX_PATHS) / NUMPY_MAX_PATHS
    n_chunks = -(-PATHS[-1] // mc_cpp.CHUNK_SIZE)
    lines = [
        f"European call, S = {CASE['S']:g}, K = {CASE['K']:g}, T = {CASE['T']:g}, r = {CASE['r']:g}, "
        f"σ = {CASE['sigma']:g}; control-variate estimator in both. Speed-ups are relative to NumPy.",
        "",
        "| Paths | NumPy | C++, 1 thread | C++, all threads | Speed-up, 1 thread | Speed-up, all threads "
        "| NumPy peak memory |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for n in PATHS:
        numpy_t = t["numpy"].get(n)
        c1, call = t["cpp_1"][n], t["cpp_all"][n]
        if numpy_t is None:
            cells = ["—", format_time(c1), format_time(call), "—", "—", f"~{format_bytes(per_path * n)} (not run)"]
        else:
            cells = [format_time(numpy_t), format_time(c1), format_time(call),
                     f"{numpy_t / c1:.1f}×", f"{numpy_t / call:.1f}×", format_bytes(numpy_peak_bytes(n))]
        lines.append(f"| {power_of_ten(n)} | " + " | ".join(cells) + " |")
    lines += [
        "",
        f"With {power_of_ten(PATHS[-1])} paths the C++ price is {big.price:.5f} ± {big.std_error:.1e} "
        f"(closed form {exact:.5f}). It keeps only running moments per chunk of "
        f"{mc_cpp.CHUNK_SIZE:,} paths ({n_chunks:,} × 48 bytes ≈ {format_bytes(48 * n_chunks)}), "
        f"while NumPy holds about {per_path:.0f} bytes per path.",
        "",
        f"_Timings: best of 5 runs (2 above 10⁷ paths), Python {platform.python_version()} on "
        f"{platform.machine()} with {N_CPUS} cores._",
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


def figure(t: dict[str, dict[int, float]], speedups: list[float]) -> Path:
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.6), dpi=150)
    line = dict(linewidth=2, markersize=6, markeredgecolor="white", markeredgewidth=1)

    for key, label, color, marker in (
        ("numpy", "NumPy (vectorised)", NUMPY, "o"),
        ("cpp_1", "C++, 1 thread", CPP_1, "s"),
        ("cpp_all", f"C++, {N_CPUS} threads", CPP_ALL, "D"),
    ):
        ns = sorted(t[key])
        left.loglog(ns, [t[key][n] for n in ns], color=color, marker=marker, label=label, **line)
    left.axvline(NUMPY_MAX_PATHS, color=GRID, linewidth=1.5, zorder=0)
    left.annotate("NumPy stops here:\nnext step needs GBs", xy=(NUMPY_MAX_PATHS, 1e-3),
                  xytext=(NUMPY_MAX_PATHS * 1.3, 1e-3), color=TEXT_SECONDARY, fontsize=9)
    style(left, "Runtime vs paths (control variate)", "Paths", "Seconds")
    left.legend(frameon=False, fontsize=9, labelcolor=TEXT_PRIMARY)

    right.plot(THREADS, THREADS, color=TEXT_SECONDARY, linestyle="--", linewidth=1, label="ideal")
    right.plot(THREADS, speedups, color=CPP_ALL, marker="D", label="C++", **line)
    right.set_xticks(THREADS)
    style(right, f"Thread scaling, {power_of_ten(SCALING_PATHS)} paths", "Threads", "Speed-up over 1 thread")
    right.legend(frameon=False, fontsize=9, labelcolor=TEXT_PRIMARY)

    fig.tight_layout()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT)
    plt.close(fig)
    return OUTPUT


def main() -> str:
    t = timings()
    text = table(t)
    print(text)
    speedups = thread_scaling()
    print("\nThread scaling:", ", ".join(f"{k}: {s:.2f}×" for k, s in zip(THREADS, speedups)))
    print(f"Saved {figure(t, speedups)}")
    return text


if __name__ == "__main__":
    main()
