"""Rebuild Supplement S1-S6 from the archived data with Python, Arial, pandas, numpy and Matplotlib."""

from pathlib import Path
import json
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np, pandas as pd
import rcvd_style as r
from figure_style import use_arial

r.setup()
use_arial()
root = Path(__file__).resolve().parent
data = root / "data"
out = root / "figures"
out.mkdir(exist_ok=True)


def read(n):
    return pd.read_csv(data / (n + ".csv"))


W = 5.54
ds = ["M1", "M2", "KITTI"]
ks = [8, 16, 24, 32, 48, 64, 96]


def save(f, n):
    stem = out / f"Figure_S{n:02}"
    for ext in ["pdf", "svg", "png"]:
        f.savefig(stem.with_suffix("." + ext), dpi=600, facecolor="white")
    plt.close(f)


def legend(f, a, n):
    f.legend(
        *a.get_legend_handles_labels(),
        loc="upper center",
        ncol=n,
        handlelength=1.55,
        handletextpad=0.42,
        columnspacing=1.1,
    )


def zero(a):
    a.axhline(0, lw=0.72, ls="--", color="#979fa5", zorder=0)


def bottom(f, s="Number of comparisons $K$"):
    f.supxlabel(s, y=0.008, fontsize=7.7)


def sens():
    q = read("sensitivity_aggregate")
    return q[q.metric.isin(["metric_bad3_pct", "D1-all"])].copy()


def overview():
    q = sens()
    ids = [
        "N128",
        "N256",
        "N1024",
        "N2048",
        "L1",
        "L2",
        "W1",
        "W2",
        "F1",
        "F2",
        "F3",
        "F4",
        "R16",
        "R32",
        "R48",
        "R96",
        "R136",
    ]
    labels = [
        "128",
        "256",
        "1024",
        "2048",
        "±(1, 2, 3)",
        "±(1, 3, 6)",
        "(1, 1, 1)",
        "(1, 0.5, 0.25)",
        "[5–16], [17–32], [33–255]",
        "[13–16], [17–32], [33–255]",
        "[9–12], [13–24], [25–255]",
        "[9–24], [25–48], [49–255]",
        "16",
        "32",
        "48",
        "96",
        "136",
    ]
    f, axes = plt.subplots(1, 3, figsize=(W, 3.84), sharey=True)
    f.subplots_adjust(left=0.314, right=0.991, top=0.922, bottom=0.197, wspace=0.096)
    for i, (a, d) in enumerate(zip(axes, ds)):
        v = (
            q[q.dataset == d]
            .pivot(index="configuration", columns="K", values="delta_from_default")
            .loc[ids, ks]
            .to_numpy()
        )
        assert np.max(abs(v)) <= 0.85
        im = a.imshow(
            v, cmap="RdBu_r", vmin=-0.85, vmax=0.85, aspect="auto", interpolation="none"
        )
        a.set(
            xticks=range(7),
            xticklabels=ks,
            yticks=range(17),
            yticklabels=labels,
            title=d,
        )
        a.tick_params(length=0, labelsize=6.8)
        for j in [3.5, 5.5, 7.5, 11.5]:
            a.axhline(j, color="white", lw=2.4)
        for sp in a.spines.values():
            sp.set_visible(False)
    f.text(0.65, 0.118, "Number of comparisons $K$", ha="center")
    cb = f.colorbar(
        im,
        cax=f.add_axes([0.318, 0.065, 0.51, 0.024]),
        orientation="horizontal",
        ticks=[-0.8, -0.4, 0, 0.4, 0.8],
    )
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2, pad=1)
    f.text(0.29, 0.064, "Error change (pp)", ha="right")
    save(f, 1)


def mix():
    q = sens()
    q = q[q.configuration.str.startswith("Lambda")].copy()
    q["x"] = q.configuration.str.split("_").str[-1].astype(float)
    f, axes = plt.subplots(1, 3, figsize=(W, 2.15), sharey=True)
    f.subplots_adjust(left=0.098, right=0.971, top=0.753, bottom=0.225, wspace=0.17)
    for a, d in zip(axes, ds):
        zero(a)
        for k, key, ls in [
            (16, "CART31", "--"),
            (48, "NeuVis", "-."),
            (96, "RCVD", "-"),
        ]:
            z = q[(q.dataset == d) & (q.K == k)].sort_values("x")
            np.testing.assert_allclose(z.x, np.arange(11) / 10)
            a.plot(z.x, z.delta_from_default, **r.line(key), ls=ls, label=f"$K={k}$")
        a.set(xlim=(-0.035, 1.04), xticks=np.arange(6) / 5)
        a.margins(y=0.1)
        r.axis(a, d)
    axes[0].set_ylabel("Error change (pp)")
    legend(f, axes[0], 3)
    bottom(f, r"Fixed distant weight $\lambda$")
    save(f, 2)


def family():
    u = (
        read("family_covariance")
        .pivot(index="family_name", columns="K", values="difference_pp")
        .sort_values(64)
    )
    y = np.arange(len(u))
    assert len(u) == 12
    f, a = plt.subplots(figsize=(W, 3.06))
    f.subplots_adjust(left=0.177, right=0.968, bottom=0.156, top=0.875)
    a.hlines(y, u[64], u[96], color="#b1babf", lw=0.9)
    for k, key in [(64, "RCVD"), (96, "CART31")]:
        a.plot(u[k], y, ls="none", **dict(r.line(key), ms=4.1), label=f"$K={k}$")
    a.set(
        yticks=y, yticklabels=u.index, xlabel="Bad3 reduction (pp)", ylim=(-0.55, 11.6)
    )
    a.set_xlim(left=0)
    r.axis(a)
    legend(f, a, 2)
    save(f, 3)


methods = [
    ("C_ruleM_full", "Proposed", "RCVD", "-"),
    ("B_uniform_far_full", "Uniform sampling", "CART31", "--"),
    ("D_ruleM_diag", "Diagonal covariance", "NeuVis", "-."),
]


def costs(detail):
    meta = json.loads((data / "visual_cases.json").read_text(encoding="utf8"))["pixels"]
    if detail:
        rgb = np.load(data / "Playroom_rgb.npz")["rgb"]
    q = read("pixel_costs")
    np.testing.assert_allclose(q.cost_sum / (81 * 64), q.normalized_cost)
    if detail:
        f, axs = plt.subplots(
            2, 3, figsize=(W, 3.37), gridspec_kw={"height_ratios": [0.86, 1.19]}
        )
        f.subplots_adjust(
            left=0.098, right=0.965, bottom=0.148, top=0.823, wspace=0.37, hspace=0.202
        )
        axes = axs[1]
    else:
        f, axes = plt.subplots(2, 1, figsize=(W, 3.18), sharex=True)
        f.subplots_adjust(left=0.119, right=0.958, bottom=0.154, top=0.864, hspace=0.24)
    gtls = "--" if detail else ":"
    lines = [
        Line2D([], [], **r.line(key), ls=ls, label=name) for _, name, key, ls in methods
    ]
    lines.append(
        Line2D([], [], color="#414649", lw=0.78, ls=gtls, label="Ground truth")
    )
    f.legend(
        handles=lines,
        loc="upper center",
        ncol=4,
        handlelength=1.72,
        handletextpad=0.42,
        columnspacing=1.06,
        fontsize=7.35,
    )
    for i, a in enumerate(axes):
        case = meta[i]
        x, y = case["x"], case["y"]
        frame = q[q.point == case["label"]]
        assert (frame.x == x).all() and (frame.y == y).all()
        if detail:
            im = axs[0, i]
            im.imshow(rgb[y - 70 : y + 71, x - 70 : x + 71], interpolation="none")
            im.axis("off")
            im.plot(70, 70, "+", color="#b5f5ff", ms=9, mew=1.35)
            im.set_title(f"({chr(97 + i)}) $p_{i + 1}$", pad=4)
        else:
            a.axvspan(0, 40, color="#e6eaec", lw=0, zorder=-1)
            a.text(0.98, 0.82, f"$p_{i + 1}$", transform=a.transAxes, ha="right")
        xmax = 40 if detail and i < 2 else int(frame.disparity.max())
        a.set(
            xlim=(0, xmax),
            xticks=[0, 10, 20, 30, 40] if xmax == 40 else [0, 50, 100, 150, 200, 255],
        )
        a.yaxis.set_major_locator(MaxNLocator(4))
        a.axvline(case["gt"], ls=gtls, lw=0.78, color="#414649", zorder=0)
        yy = frame[frame.disparity <= xmax].normalized_cost
        span = yy.max() - yy.min()
        if detail:
            a.set_ylim(yy.min() - 0.37 * span, yy.max() + 0.21 * span)
            a.annotate(
                f"GT {case['gt']:.1f}",
                (case["gt"], yy.max() + 0.11 * span),
                xytext=(3, 0),
                textcoords="offset points",
                va="center",
                fontsize=6.95,
            )
        else:
            a.margins(y=0.12)
        labels = {}
        for method, name, key, ls in methods:
            p = frame[frame.method == method].sort_values("disparity")
            m = p.loc[p.cost_sum.idxmin()]
            pred = int(m.disparity)
            assert (
                pred == case["predictions"][method] == int(m.prediction_px)
                and pred <= xmax
            )
            kw = r.line(key)
            a.plot(
                p.disparity,
                p.normalized_cost,
                **kw,
                ls=ls,
                markevery=[],
                zorder=3 if key == "RCVD" else 2,
            )
            a.plot(pred, m.normalized_cost, ls="none", **dict(kw, ms=3.6), zorder=4)
            labels.setdefault(pred, []).append((m.normalized_cost, kw["color"]))
        if detail:
            offsets = [
                {12: (-12, -10), 13: (9, -10), 26: (8, -10)},
                {8: (-4, -10), 16: (12, -10)},
                {20: (4, -9), 171: (8, -10)},
            ]
            for pred, values in labels.items():
                a.annotate(
                    str(pred),
                    (pred, min(values)[0]),
                    xytext=offsets[i][pred],
                    textcoords="offset points",
                    color=values[0][1] if len(values) == 1 else "#414649",
                    ha="center",
                    va="top",
                    fontsize=7,
                    arrowprops=dict(
                        arrowstyle="-", lw=0.48, color="#63696c", shrinkB=2.2
                    ),
                )
        r.axis(a)
    f.supylabel(
        "Normalized matching cost", fontsize=7.7, x=0.008, y=0.34 if detail else 0.5
    )
    bottom(f, "Disparity (px)")
    save(f, 4 if detail else 5)


def sampling():
    q = read("paired_decrease_by_candidate")
    assert not q.duplicated(
        ["dataset", "metric", "baseline", "candidate_set", "K"]
    ).any()
    f, axs = plt.subplots(2, 3, figsize=(W, 3.13))
    f.subplots_adjust(
        left=0.099, right=0.975, top=0.905, bottom=0.156, wspace=0.53, hspace=0.5
    )
    for i, (a, d) in enumerate(zip(axs.flat, ds + ds[:2])):
        metric = "EPE" if i > 2 else "D1-all" if i == 2 else "Bad3"
        sub = q[(q.dataset == d) & (q.metric == metric)]
        zero(a)
        for name, key, ls, label in [
            ("Full136", "CART31", "-", "Full136"),
            ("Diagonal covariance", "NeuVis", "-.", "Diagonal covariance"),
            ("Random", "PowerHPR", "--", "Random mean"),
        ]:
            z = (
                sub[sub.baseline == name]
                .pivot(index="K", columns="candidate_set", values="decrease")
                .loc[ks]
            )
            assert z.shape == (7, 5) and z.notna().all().all()
            v = z.mean(axis=1).values
            sd = z.std(axis=1, ddof=1).values
            kw = r.line(key)
            a.fill_between(ks, v - sd, v + sd, color=kw["color"], alpha=0.17, lw=0)
            a.plot(ks, v, **kw, ls=ls, label=label + "\n− Proposed")
        a.set(xlim=(5, 100), xticks=[8, 24, 48, 64, 96])
        a.set_ylabel("Δ " + metric + (" (px)" if i > 2 else " (pp)"), labelpad=2)
        a.yaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 2.5, 5, 10]))
        a.margins(y=0.1)
        r.axis(a)
        a.text(
            -0.205, 1.045, "(" + chr(97 + i) + ")", va="bottom", transform=a.transAxes
        )
        if i < 3:
            a.set_title(d, pad=6)
    axs[1, 2].axis("off")
    axs[1, 2].legend(
        *axs[0, 0].get_legend_handles_labels(),
        loc="center",
        handlelength=1.55,
        handletextpad=0.46,
        labelspacing=0.78,
        fontsize=7.25,
    )
    bottom(f)
    save(f, 6)


if __name__ == "__main__":
    overview()
    mix()
    family()
    if (data / "Playroom_rgb.npz").exists():
        costs(True)
    costs(False)
    sampling()
