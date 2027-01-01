"""Rebuild the published statistical and qualitative panels from archived paper data.

The plotting geometry comes from the selected Round 2, trajectory, and reader-label versions.
"""

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch
import numpy as np


HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
EVIDENCE = HERE / "evidence"
FIGURES = HERE / "source/figures"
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


CATEGORIES = (
    ("(a) Local offset +1", "local_+1", (0.55, 0.60, 0.65, 0.70), 3),
    (
        "(b) Distant offsets [33, 255]",
        "distant_33_255",
        (0.45, 0.50, 0.55, 0.60, 0.65),
        1,
    ),
)
LABEL_OFFSETS = {
    "local_+1": {1: (6, 5), 8: (6, 9), 16: (6, -11), 136: (6, 11)},
    "distant_33_255": {1: (-24, 7), 16: (5, -10), 64: (6, -2), 136: (6, 5)},
}
BAR_TICKS = [1, 16, 32, 64, 96, 136]
RECOMMENDED = "YlGnBu_light_to_dark_gamma05"


def truncated(name, start, stop):
    colors = mpl.colormaps[name](np.linspace(start, stop, 256))
    return LinearSegmentedColormap.from_list(name + " truncated", colors)


def draw_contours(ax, x, y, levels):
    xpad, ypad = np.ptp(x) * 0.145, np.ptp(y) * 0.16
    lo_x, hi_x = x.min() - xpad, x.max() + xpad
    lo_y, hi_y = max(0, y.min() - ypad), y.max() + ypad
    ax.set(xlim=(lo_x, hi_x), ylim=(lo_y, hi_y))
    assert lo_x > 0
    xx = np.linspace(lo_x, hi_x, 400)
    for r in levels:
        yy = (r / (1 - r)) * xx**2
        visible = np.flatnonzero((yy > lo_y) & (yy < hi_y))
        if len(visible) < 50:
            continue
        ax.plot(xx, yy, color="#BEC5C6", lw=0.53, zorder=1)
        xvis, yvis = xx[visible], yy[visible]
        inside = (
            (xvis > lo_x + 0.07 * (hi_x - lo_x))
            & (xvis < hi_x - 0.10 * (hi_x - lo_x))
            & (yvis > lo_y + 0.065 * (hi_y - lo_y))
            & (yvis < hi_y - 0.07 * (hi_y - lo_y))
        )
        if not inside.any():
            continue
        xvis, yvis = xvis[inside], yvis[inside]
        distance = ((xvis[:, None] - x) / (hi_x - lo_x)) ** 2 + (
            (yvis[:, None] - y) / (hi_y - lo_y)
        ) ** 2
        far = distance.min(axis=1).argmax()
        if distance.min(axis=1)[far] > 0.025:
            ax.text(
                xvis[far],
                yvis[far],
                f"{r:.3g}",
                color="#586867",
                fontsize=6.4,
                ha="center",
                va="center",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.35},
                zorder=2,
            )


def draw_path(ax, points, name, arrow_from, cmap, norm, open_start=False):
    segments = np.stack([points[:-1], points[1:]], axis=1)
    line = LineCollection(
        segments, cmap=cmap, norm=norm, lw=1.08, capstyle="round", zorder=3
    )
    line.set_array((K[:-1] + K[1:]) / 2)
    ax.add_collection(line)
    a, b = segments[arrow_from - 1]
    pos_a, pos_b = a + 0.24 * (b - a), a + 0.42 * (b - a)
    ax.add_patch(
        FancyArrowPatch(
            pos_a,
            pos_b,
            arrowstyle="-|>",
            mutation_scale=7.8,
            shrinkA=0,
            shrinkB=0,
            linewidth=0.74,
            color=cmap(norm(arrow_from + 0.5)),
            zorder=4,
        )
    )
    for k, offset in LABEL_OFFSETS[name].items():
        color = cmap(norm(k))
        xy = points[k - 1]
        if k == 1:
            ax.scatter(
                *xy,
                s=37,
                facecolors="white" if open_start else [color],
                edgecolors=[color] if open_start else "white",
                lw=1.1 if open_start else 0.87,
                zorder=7,
            )
            label = "$K=1$"
        elif k == 136:
            ax.scatter(
                *xy,
                s=17,
                facecolors=[color] if open_start else "white",
                edgecolors="white" if open_start else [color],
                lw=0.52 if open_start else 1.03,
                zorder=5,
            )
            label = "$K=136$"
        else:
            ax.scatter(
                *xy, s=11, facecolors=[color], edgecolors="white", lw=0.43, zorder=5
            )
            label = str(k)
        ax.annotate(
            label,
            xy,
            textcoords="offset points",
            xytext=offset,
            fontsize=7.1,
            color="#253745",
            annotation_clip=False,
            zorder=8,
        )
    np.testing.assert_array_equal(line.get_segments(), segments)
