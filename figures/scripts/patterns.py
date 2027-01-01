"""Rebuild the published statistical and qualitative panels from archived paper data.

The plotting geometry comes from the selected Round 2, trajectory, and reader-label versions.
"""

import argparse
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from figure_style import use_arial

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
EVIDENCE = HERE / "evidence"
FIGURES = HERE / "figures"
WIDTH = 6.28
K = np.arange(1, 137)
BLUE, GRAY, TEAL, INK = "#164C7B", "#6D6D6D", "#256D66", "#252525"
RED = "#A23A32"
OUTLIER, EXCLUDED, MISSING = "#CE3D37", "#B6C5CC", "#ECECEC"
ABLATION_LABEL = {
    "A": "Local only",
    "B": "Uniform sampling",
    "C": "Proposed",
    "D": "Diagonal covariance",
}


def save(fig, name, vector=False, dpi=600):
    fig.savefig(FIGURES / (name + ".pdf"), dpi=dpi)
    fig.savefig(FIGURES / (name + ".png"), dpi=dpi)
    if vector:
        fig.savefig(FIGURES / (name + ".svg"))
    plt.close(fig)


def census_patterns():
    patterns = pd.read_csv(EVIDENCE / "pattern_edges_K16.csv").groupby(
        "pattern", sort=False
    )
    titles = (
        "Conventional\nCensus",
        "Sparse\nCensus",
        "Center-symmetric\nCensus",
        "Generalized\nCensus",
        "Proposed\n$K=16$",
    )
    assert patterns.size().tolist() == [48, 12, 24, 16, 16]
    fig, axes = plt.subplots(1, 5, figsize=(WIDTH, 1.67))
    fig.subplots_adjust(left=0.022, right=0.978, bottom=0.31, top=0.993, wspace=0.20)
    legend = [
        Line2D([], [], color=BLUE, lw=0.72, marker="o", ms=2.2, label="Pixel pair"),
        Line2D([], [], marker="s", color=BLUE, ms=3, lw=0, label="Center endpoint"),
        Line2D(
            [],
            [],
            marker="s",
            color=GRAY,
            mfc="none",
            ms=3,
            lw=0,
            label="Center reference",
        ),
    ]
    for i, (ax, name, (_, rows)) in enumerate(zip(axes, titles, patterns)):
        edges = rows[["col_a", "row_a", "col_b", "row_b"]].to_numpy().reshape(-1, 2, 2)
        ax.set(xlim=(-3.56, 3.56), ylim=(3.56, -3.56), aspect="equal")
        ax.axis("off")
        for pos in np.arange(-3.5, 4, 1):
            ax.hlines(pos, -3.5, 3.5, lw=0.45, color="#D7DEE3")
            ax.vlines(pos, -3.5, 3.5, lw=0.45, color="#D7DEE3")
        grid = np.arange(-3, 4)
        ax.scatter(np.tile(grid, 7), np.repeat(grid, 7), s=1.1, color="#D6DEE3", lw=0)
        ax.add_collection(LineCollection(edges, colors=BLUE, lw=0.70, alpha=0.64))
        endpoints = np.unique(edges.reshape(-1, 2), axis=0)
        center = np.all(endpoints == 0, axis=1)
        ax.scatter(*endpoints[~center].T, s=5, color=BLUE, lw=0, zorder=3)
        in_use = center.any()
        if i == 2:
            ax.scatter(0, 0, marker="o", s=30, color="white", lw=0, zorder=3.5)
        ax.scatter(
            0,
            0,
            marker="s",
            s=13,
            facecolors=BLUE if in_use else "white",
            edgecolors=BLUE if in_use else GRAY,
            linewidths=0.55,
            zorder=4,
        )
        ax.text(
            0.5,
            -0.054,
            f"({chr(97 + i)}) {name}",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=7.7,
            linespacing=1.14,
        )
    fig.legend(
        handles=legend,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.006),
        ncols=3,
        fontsize=6.8,
        handlelength=1.6,
        columnspacing=1.6,
    )
    save(fig, "Figure_01")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--statistics-only", action="store_true")
    args = parser.parse_args()
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 8.5,
            "axes.labelsize": 8.2,
            "axes.titlesize": 8.6,
            "axes.linewidth": 0.62,
            "axes.labelpad": 3,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.unicode_minus": True,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "xtick.major.width": 0.55,
            "ytick.major.width": 0.55,
            "xtick.major.pad": 2,
            "ytick.major.pad": 2,
            "pdf.fonttype": 42,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "text.color": INK,
            "axes.labelcolor": INK,
            "lines.solid_capstyle": "round",
        }
    )
    use_arial()
    census_patterns()


if __name__ == "__main__":
    main()
