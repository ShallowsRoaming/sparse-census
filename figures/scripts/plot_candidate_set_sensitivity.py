#!/usr/bin/env python3
"""Recreate the candidate-set sensitivity figure from paired decrease CSVs.

Positive decrease is defined as baseline error minus Proposed error, so
positive values favor Proposed. Shading is mean +/- one sample SD across the
five candidate sets; it is descriptive between-set variability, not a CI.
"""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from figure_style import use_arial
use_arial()

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "candidate_set_sampling"
OUT = ROOT / "source" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

x_order = [8, 16, 24, 32, 48, 64, 96]
paired = pd.read_csv(DATA / "paired_decrease_by_candidate.csv")

panels = [
    ("M1", "Bad3", "M1 · Bad3", "Error decrease (pp)"),
    ("M2", "Bad3", "M2 · Bad3", "Error decrease (pp)"),
    ("KITTI", "D1-all", "KITTI · D1-all", "Error decrease (pp)"),
    ("M1", "EPE", "M1 · EPE", "Error decrease (px)"),
    ("M2", "EPE", "M2 · EPE", "Error decrease (px)"),
]
series = [
    ("Full136", "Full136 − Proposed", "#245b91", "o", "-"),
    ("Diagonal covariance", "Diagonal covariance − Proposed", "#b35b3d", "s", "--"),
    ("Random", "Random mean − Proposed", "#668b58", "^", ":"),
]

fig, axs = plt.subplots(2, 3, figsize=(8.0, 4.65))
axs = axs.ravel()

for ax, (dataset, metric, title, ylabel) in zip(axs[:5], panels):
    sub = paired[(paired.dataset == dataset) & (paired.metric == metric)]
    for baseline, label, color, marker, linestyle in series:
        z = sub[sub.baseline == baseline]
        stats = z.groupby("K").decrease.agg(["mean", "std"]).reindex(x_order)
        x = np.array(x_order, dtype=float)
        y = stats["mean"].to_numpy(dtype=float)
        sd = stats["std"].to_numpy(dtype=float)
        ax.plot(x, y, color=color, marker=marker, linestyle=linestyle,
                linewidth=1.8, markersize=4.2, label=label, zorder=3)
        ax.fill_between(x, y - sd, y + sd, color=color, alpha=0.15,
                        linewidth=0, zorder=1)
    ax.axhline(0, color="0.35", linewidth=0.8, zorder=0)
    ax.set_title(title, fontsize=10.5, pad=5)
    ax.set_xlabel(r"$K$", fontsize=9.5, labelpad=2)
    ax.set_ylabel(ylabel, fontsize=9.2, labelpad=3)
    ax.set_xticks(x_order)
    ax.tick_params(axis="both", labelsize=8.3, length=3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.margins(x=0.04)

axs[5].axis("off")
handles, labels = axs[0].get_legend_handles_labels()
axs[5].legend(handles, labels, loc="center left", frameon=False,
              fontsize=8.5, handlelength=2.3, labelspacing=1.0,
              title="Mean and ±1 SD across five candidate sets",
              title_fontsize=9.0)

fig.subplots_adjust(left=0.075, right=0.985, top=0.91, bottom=0.13,
                    wspace=0.34, hspace=0.43)
fig.savefig(OUT / "candidate_set_error_decrease.pdf", bbox_inches="tight")
fig.savefig(OUT / "candidate_set_error_decrease.png", dpi=300, bbox_inches="tight")
plt.close(fig)
