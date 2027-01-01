"""RCVD manuscript statistics. All dimensions in final print units."""

from pathlib import Path
import matplotlib as mpl
from matplotlib.font_manager import findfont
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

WIDTH = 3.46
SERIES = {
    "CART31": ("One tree", "#3e70bc", "s"),
    "RCVD": ("Boosted", "#007f76", "o"),
    "NeuVis": ("NeuVis", "#d15b30", "^"),
    "HPR": ("HPR", "#77818c", "v"),
    "PowerHPR": ("Power HPR", "#6e66b0", "D"),
}


def setup():
    findfont("Arial", fallback_to_default=False)
    mpl.rcdefaults()
    mpl.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 7.7,
            "text.color": "#414649",
            "xtick.color": "#51565a",
            "ytick.color": "#51565a",
            "axes.labelcolor": "#414649",
            "xtick.labelsize": 7.45,
            "ytick.labelsize": 7.45,
            "axes.titlesize": 8.25,
            "axes.titleweight": "normal",
            "legend.frameon": False,
            "axes.grid": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def axis(ax, title=None):
    ax.minorticks_off()
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(direction="in", length=2, pad=3, width=0.52, color="#a4a6a6")
    for end in [(1.025, 0), (0, 1.035)]:
        ax.annotate(
            "",
            xy=end,
            xytext=(0, 0),
            xycoords="axes fraction",
            arrowprops=dict(
                arrowstyle="-|>",
                mutation_scale=5.5,
                lw=0.61,
                color="#92999c",
                shrinkA=0,
                shrinkB=0,
            ),
            annotation_clip=False,
        )
    if title:
        ax.set_title(title, pad=5)


def line(key):
    _, c, m = SERIES[key]
    return dict(
        color=c,
        lw=1.05,
        ms=3.1,
        mew=0.76,
        marker=m,
        mfc="white" if m in ["s", "D"] else c,
    )


def bars(key):
    return dict(color=SERIES[key][1], linewidth=0)


def legend(fig, keys, labels=None, patches=False):
    names = labels or {}
    handles = []
    for k in keys:
        lab = names.get(k, SERIES[k][0])
        handles.append(
            Patch(label=lab, **bars(k))
            if patches
            else Line2D([], [], label=lab, **line(k))
        )
    return fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1),
        ncol=len(keys),
        handlelength=1.2 if len(keys) > 3 else 1.5,
        handletextpad=0.4,
        columnspacing=1 if len(keys) > 3 else 1.4,
        borderpad=0,
    )


def save(fig, path):
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(Path(path).with_suffix("." + ext), dpi=320, facecolor="white")
