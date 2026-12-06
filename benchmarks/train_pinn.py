"""Train the Black–Scholes PINN and save the weights shipped with the package.

Run from the repo root:  python benchmarks/train_pinn.py
(~3-4 minutes on a laptop CPU; writes pricing/weights/pinn_call.pt and a loss plot.)
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pricing import pinn

CONFIG = replace(pinn.PINNConfig(), adam_epochs=4000, lbfgs_iterations=500, lbfgs_rounds=8)
LOSS_PLOT = Path(__file__).parent / "figures" / "pinn_loss.png"
TEXT_PRIMARY, TEXT_SECONDARY, GRID, SERIES = "#191919", "#666666", "#e6e6e6", "#257de0"


def main() -> None:
    model, history = pinn.train(CONFIG)
    pinn.save(model, pinn.DEFAULT_WEIGHTS, history)
    print(f"Trained in {history.seconds:.0f} s, final loss {history.loss[-1]:.3e}; saved {pinn.DEFAULT_WEIGHTS}")

    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    steps = np.arange(1, len(history.loss) + 1)
    ax.semilogy(steps, history.loss, color=SERIES, linewidth=1.2)
    ax.axvline(CONFIG.adam_epochs, color=TEXT_SECONDARY, linestyle=":", linewidth=1)
    ax.annotate("Adam  →  L-BFGS", (CONFIG.adam_epochs, max(history.loss)), xytext=(6, -10),
                textcoords="offset points", fontsize=9, color=TEXT_SECONDARY)
    ax.set_title(f"PINN training loss ({history.seconds / 60:.1f} min on CPU)", color=TEXT_PRIMARY,
                 fontsize=11, loc="left")
    ax.set_xlabel("Optimiser step (Adam epochs, then L-BFGS evaluations)", color=TEXT_PRIMARY)
    ax.set_ylabel("Loss", color=TEXT_PRIMARY)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.tick_params(colors=TEXT_SECONDARY, which="both")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    fig.tight_layout()
    LOSS_PLOT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(LOSS_PLOT)
    print(f"Saved {LOSS_PLOT}")


if __name__ == "__main__":
    main()
