from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

root = Path(__file__).resolve().parent
D = root / "data"
E = root / "evidence"
O = root / "figures"
O.mkdir(exist_ok=True)
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.dpi": 300,
    }
)
from figure_style import use_arial

use_arial()
blue = "#2166ac"
orange = "#bc5a18"
teal = "#15817b"
purple = "#8054a1"
gray = "#727780"
dark = "#343a42"
light = "#d9dde2"
ks = [8, 16, 24, 32, 48, 64, 96]
panels = [
    ("M1", "Bad3"),
    ("M2", "Bad3"),
    ("KITTI", "D1-all"),
    ("M1", "EPE"),
    ("M2", "EPE"),
]


def save(f, n):
    for ext in ["pdf", "png", "svg"]:
        f.savefig(O / f"{n}.{ext}", bbox_inches="tight", pad_inches=0.08)
    plt.close(f)


# Fig 2: training in rows, inference band
f, a = plt.subplots(figsize=(7.6, 3.75))
a.set(xlim=(0, 12.25), ylim=(0, 6.3))
a.axis("off")


def box(x, y, w, h, s, fc="white", ec=gray):
    a.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=.035,rounding_size=.075",
            fc=fc,
            ec=ec,
            lw=0.85,
        )
    )
    a.text(x + w / 2, y + h / 2, s, ha="center", va="center", fontsize=7.7, color=dark)


def arr(x, y, xx, yy):
    a.annotate(
        "",
        (xx, yy),
        (x, y),
        arrowprops={
            "arrowstyle": "-|>",
            "lw": 0.9,
            "color": gray,
            "shrinkA": 0,
            "shrinkB": 0,
            "mutation_scale": 9,
        },
    )


def path(p):
    for u, v in zip(p[:-2], p[1:-1]):
        a.plot([u[0], v[0]], [u[1], v[1]], color=gray, lw=0.9)
    arr(*p[-2], *p[-1])


a.text(0.15, 6.03, "Training", weight="bold", color=dark, fontsize=10)
box(0.15, 4.85, 3.1, 0.78, "Sample local\ncompetitors")
box(
    4.45,
    4.85,
    3.1,
    0.78,
    "Estimate local moments\n$\\hat{\\mu}_{L,j},\\;\\hat{\\Sigma}_{L,j}$",
)
box(8.75, 4.85, 3.1, 0.78, "Select reference $S_{\\mathrm{ref}}$\nusing $R_L$")
arr(3.25, 5.24, 4.45, 5.24)
arr(7.55, 5.24, 8.75, 5.24)
box(8.75, 3.50, 3.1, 0.8, "Mine distant competitors\nwithin each interval")
arr(10.3, 4.85, 10.3, 4.3)
box(
    4.45,
    3.50,
    3.1,
    0.8,
    "Estimate distant moments\n$\\hat{\\mu}_{F,b},\\;\\hat{\\Sigma}_{F,b}$",
)
arr(8.75, 3.9, 7.55, 3.9)
box(8.75, 2.13, 3.1, 0.8, "Reference nonpositive\nmargin rates $L$ and $F$")
arr(10.3, 3.5, 10.3, 2.93)
path([(11.85, 5.24), (12.08, 5.24), (12.08, 2.53), (11.85, 2.53)])
box(4.45, 2.13, 3.1, 0.8, "Mixture weight\n$\\lambda=F/(L+F)$")
arr(8.75, 2.53, 7.55, 2.53)
box(0.15, 2.13, 3.1, 0.8, "Joint criterion $J$\nfrom both moment sets", "#eaf2fa", blue)
arr(4.45, 2.53, 3.25, 2.53)
path([(4.45, 5.05), (3.45, 5.05), (3.45, 3.20), (1.7, 3.20), (1.7, 2.93)])
path([(4.45, 3.9), (3.82, 3.9), (3.82, 3.05), (2.65, 3.05), (2.65, 2.93)])
box(
    0.15,
    0.98,
    3.1,
    0.70,
    "Forward greedy selection\nwith full covariance",
    "#eaf2fa",
    blue,
)
arr(1.7, 2.13, 1.7, 1.68)
box(
    4.45,
    0.98,
    3.1,
    0.70,
    "Ordered comparisons\nand length-$K$ prefixes",
    "#eaf2fa",
    blue,
)
arr(3.25, 1.33, 4.45, 1.33)
a.axhline(0.75, color=light, lw=1)
a.text(0.15, 0.45, "Inference", weight="bold", fontsize=10, color=dark)
box(8.75, 0.05, 3.1, 0.58, "Fixed Census descriptor")
path([(7.55, 1.33), (10.3, 1.33), (10.3, 0.63)])
save(f, "Figure_02")
