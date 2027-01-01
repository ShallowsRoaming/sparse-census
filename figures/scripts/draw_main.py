"""Run with Python, numpy, pandas, Matplotlib and Arial. Outputs beside this file."""

from pathlib import Path
import numpy as np, pandas as pd, matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, FormatStrFormatter
import rcvd_style as r
from figure_style import use_arial
import trajectory as tr

r.setup()
use_arial()
root = Path(__file__).resolve().parent
out = root / "figures"
out.mkdir(exist_ok=True)


def read(name, folder="data"):
    return pd.read_csv(root / folder / (name + ".csv"))


def save(f, n):
    stem = out / f"Figure_{n:02}"
    for ext in ["pdf", "svg", "png"]:
        f.savefig(stem.with_suffix("." + ext), dpi=600, facecolor="white")
    plt.close(f)
    print(n, flush=True)


W = 5.54
teal, blue, orange, gray, purple = [
    r.SERIES[k][1] for k in ["RCVD", "CART31", "NeuVis", "HPR", "PowerHPR"]
]
DS = ["M1", "M2", "KITTI"]
K = [8, 16, 24, 32, 48, 64, 96]
props = ["RCVD", "CART31", "NeuVis", "HPR", "PowerHPR"]


def line(a, x, y, idx, label, ls="-", band=None):
    assert list(x) == K and np.isfinite(y).all()
    kw = r.line(props[idx])
    if band is not None:
        lo, hi = band
        assert np.all(np.asarray(hi) >= np.asarray(lo))
        a.fill_between(
            x, np.asarray(lo), np.asarray(hi), color=kw["color"], alpha=0.17, lw=0
        )
    a.plot(x, y, **kw, ls=ls, label=label, zorder=5 if idx == 0 else 3)


def letter(i):
    return "(" + chr(97 + i) + ")"


def finish(a, i, metric, delta=False):
    a.set(xlim=(5, 100), xticks=[8, 24, 48, 64, 96])
    a.yaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 2.5, 5, 10]))
    a.margins(y=0.12)
    a.set_ylabel(
        ("Δ " if delta else "")
        + metric
        + (" (px)" if metric == "EPE" else " (pp)" if delta else " (%)"),
        labelpad=2,
    )
    r.axis(a)
    a.text(-0.205, 1.045, letter(i), va="bottom", transform=a.transAxes)
    if i < 3:
        a.set_title(DS[i], pad=6)


def base(a, val):
    a.axhline(val, color=gray, ls="--", lw=0.95, label="Full136", zorder=1)


def zero(a):
    a.axhline(0, color="#979fa5", lw=0.75, ls="--", zorder=1)


def bottom(f):
    f.supxlabel("Number of comparisons $K$", y=0.008, fontsize=7.7)


def key(a, src, order):
    a.axis("off")
    handles = dict(zip(*src.get_legend_handles_labels()[::-1]))
    a.legend(
        [handles[n] for n in order],
        order,
        loc="center",
        handlelength=1.65,
        handletextpad=0.55,
        borderpad=0,
        labelspacing=0.76,
        fontsize=7.45,
    )


def curves(n):
    isbackend = n in [9, 10]
    nr = 3 if isbackend else 2
    f, axes = plt.subplots(nr, 3, figsize=(W, 4.48 if isbackend else 3.08))
    f.subplots_adjust(
        left=0.10,
        right=0.977,
        top=0.936 if isbackend else 0.905,
        bottom=0.109 if isbackend else 0.155,
        wspace=0.535,
        hspace=0.49,
    )
    ax = axes.ravel()
    if n == 8:
        q = read("baseline_budgets")
    if isbackend:
        q = read("backend_scores")
        back = "SGM" if n == 9 else "TRWS"
        ci = read("backend_intervals").query(
            "summary=='pointwise' and comparison=='Full136_minus_C' and backend in ['SGM','TRWS']"
        )
    if n == 11:
        q = read("ablation_results")
    if n == 12:
        q = read("paired_ablations")
    for i, ds in enumerate(DS + DS[:2]):
        a = ax[i]
        m = "EPE" if i > 2 else "D1-all" if i == 2 else "Bad3"
        z = q[q.dataset == ds]
        if n == 8:
            z = z[
                z.metric
                == {
                    "Bad3": "metric_bad3_pct",
                    "EPE": "metric_epe_px",
                    "D1-all": "D1-all",
                }[m]
            ]
            for idx, name, ls in [
                (0, "Proposed", "-"),
                (2, "Random", "--"),
                (1, "GACT", "-."),
            ]:
                t = z[z.method == name].sort_values("K")
                band = None
                if idx:
                    runs = read("run_scores").query(
                        "method==@name and dataset==@ds and metric==@m"
                    )
                    assert not runs.duplicated(["seed", "K"]).any()
                    agg = runs.groupby("K").error.agg(["mean", "std", "count"]).loc[K]
                    assert (agg["count"] == (5 if name == "GACT" else 20)).all()
                    np.testing.assert_allclose(agg["mean"], t.error, atol=1e-8)
                    if idx == 2:
                        np.testing.assert_allclose(agg["std"], t.seed_sd, atol=1e-8)
                    band = (agg["mean"] - agg["std"], agg["mean"] + agg["std"])
                line(a, t.K, t.error, idx, name, ls, band)
            a.plot(
                48,
                z[z.method == "Center48"].error.item(),
                **r.line("PowerHPR"),
                ls="none",
                label="Center48",
                zorder=6,
            )
            base(a, z[z.method == "Full136"].error.item())
            names = ["Proposed", "Random", "GACT", "Center48", "Full136"]
        if isbackend:
            z = z[
                (z.metric == m)
                & z.backend.isin(["SGM", "TRWS"])
                & z.method.isin(["Proposed", "Full136"])
            ]
            t = z[(z.backend == back) & (z.method == "Proposed")].sort_values("K")
            ref = z[(z.backend == back) & (z.method == "Full136")].error.item()
            line(a, t.K, t.error, 0, "Proposed")
            base(a, ref)
            low, high = z.error.min(), z.error.max()
            pad = (high - low) * 0.13
            a.set_ylim(low - pad, high + pad)
            if i < 3:
                h = ax[6 + i]
                zero(h)
                both = ci[ci.dataset == ds]
                y = both[both.backend == back].sort_values("K_min")
                np.testing.assert_allclose(
                    ref - t.error.values, y.difference_pp, atol=1e-8
                )
                line(
                    h,
                    y.K_min,
                    y.difference_pp,
                    1,
                    "Full136 − Proposed",
                    band=(y.ci95_low_pp, y.ci95_high_pp),
                )
                low = min(0, both.ci95_low_pp.min())
                high = max(0, both.ci95_high_pp.max())
                pad = 0.1 * (high - low)
                h.set_ylim(low - pad, high + pad)
                finish(h, i + 5, m, True)
            names = ["Proposed", "Full136", "Full136 − Proposed", "Paired 95% CI"]
        if n == 11:
            names = [
                "Proposed",
                "Local only",
                "Uniform sampling",
                "Diagonal covariance",
            ]
            for nm, idx, lab, ls in zip(
                ["C_ruleM_full", "A_local_full", "B_uniform_far_full", "D_ruleM_diag"],
                [0, 3, 1, 2],
                names,
                ["-", ":", "--", "-."],
            ):
                t = z[z.method == nm].sort_values("K")
                line(a, t.K, t.epe_px if i > 2 else t.primary_error_pct, idx, lab, ls)
        if n == 12:
            zero(a)
            names = ["Diagonal covariance\n− Proposed", "Uniform sampling\n− Proposed"]
            for nm, idx, lab, ls in zip(["D", "B"], [2, 1], names, ["-.", "--"]):
                t = z[(z.metric == m) & (z.method == nm)].sort_values("K")
                line(a, t.K, t.difference, idx, lab, ls, (t.low, t.high))
        finish(a, i, m, n == 12)
    if isbackend:
        ax[5].plot([], [], **r.line("CART31"), label=names[2])
        ax[5].axis("off")
        ax[5].legend(
            [
                *ax[0].get_legend_handles_labels()[0],
                ax[5].lines[0],
                Patch(fc=blue, alpha=0.17),
            ],
            names,
            loc="center",
            fontsize=7.25,
            handlelength=1.55,
            handletextpad=0.45,
            labelspacing=0.85,
        )
    else:
        key(ax[5], ax[0], names)
    bottom(f)
    save(f, n)


def objective():
    q = read("selection_criteria_metrics")
    f, axs = plt.subplots(1, 3, figsize=(W, 2.22))
    f.subplots_adjust(left=0.094, right=0.98, bottom=0.214, top=0.69, wspace=0.51)
    for i, (ds, a) in enumerate(zip(DS, axs)):
        for nm, idx, lab, ls in zip(
            ["C0", "MHUB", "EPH", "FH", "WTA01"],
            [0, 1, 2, 4, 3],
            [
                "Cantelli (Proposed)",
                "Moment-based hinge bound",
                "Empirical pairwise hinge",
                "Full-disparity hinge",
                "Direct WTA error",
            ],
            ["-", "--", "-.", ":", "--"],
        ):
            t = q[(q.dataset == ds) & (q.method == nm)].sort_values("K")
            line(a, t.K, t.error_pct, idx, lab, ls)
        finish(a, i, "Bad3" if i < 2 else "D1-all")
    f.legend(
        *axs[0].get_legend_handles_labels(),
        loc="upper center",
        ncol=3,
        handlelength=1.45,
        handletextpad=0.35,
        columnspacing=0.85,
        fontsize=7.2,
    )
    bottom(f)
    save(f, 3)


def variance():
    q = read("variance_by_competition", "evidence")
    f, axs = plt.subplots(1, 2, figsize=(W, 2.26), sharey=True)
    f.subplots_adjust(left=0.104, right=0.974, top=0.737, bottom=0.215, wspace=0.16)
    for i, (a, lab) in enumerate(zip(axs, ["Local", "Distant"])):
        t = q[q.group == lab].sort_values("K")
        v, c, total = (
            t.normalized_diagonal_variance,
            t.normalized_cross_covariance,
            t.normalized_variance,
        )
        np.testing.assert_allclose(v + c, total, atol=1e-12)
        a.stackplot(
            t.K,
            v,
            c,
            colors=["#c8dcef", "#57a79e"],
            labels=["Individual variances", "Cross-covariances"],
            linewidth=0,
        )
        a.plot(t.K, total, lw=1.05, color="#194b65", label="Total variance")
        a.set(
            xlim=(1, 136),
            xticks=[1, 32, 64, 96, 136],
            ylim=(0, q.normalized_variance.max() * 1.07),
        )
        r.axis(a, letter(i) + " " + lab + " competition")
    axs[0].set_ylabel("Normalized margin variance", labelpad=2)
    f.legend(
        *axs[0].get_legend_handles_labels(),
        ncol=3,
        loc="upper center",
        handlelength=1.6,
        columnspacing=1.2,
    )
    bottom(f)
    save(f, 5)


def correlations():
    z = np.load(root / "evidence/margin_joint_statistics.npz")
    idx = z["clustered_order"]
    assert sorted(idx) == list(range(136))
    assert np.nanmin(z["correlation"]) >= 0.3
    f = plt.figure(figsize=(W, 2.21))
    ticks = [0.3, 0.5, 0.7, 0.9, 1]
    for i, nm in enumerate(["local_+1", "distant_17_32"]):
        a = f.add_axes([0.053 + 0.274 * i, 0.285, 0.251, 0.251 * W / 2.21])
        x = z["correlation"][list(z["category"]).index(nm)][np.ix_(idx, idx)]
        im = a.imshow(
            x,
            cmap="YlGnBu",
            vmin=0.3,
            vmax=1,
            interpolation="none",
            extent=(0.5, 136.5, 136.5, 0.5),
        )
        a.set(xticks=[1, 40, 80, 120], yticks=[1, 40, 80, 120])
        a.tick_params(length=1.7, pad=2, labelsize=6.8, labelleft=i == 0)
        for sp in a.spines.values():
            sp.set_visible(False)
        a.set_title(["(a) Local +1", "(b) Distant [17, 32]"][i], fontsize=8)
    f.text(
        0.315,
        0.151,
        "Reordered comparison index (both axes)",
        ha="center",
        fontsize=7.2,
    )
    bar = f.colorbar(
        im,
        cax=f.add_axes([0.236, 0.081, 0.33, 0.03]),
        orientation="horizontal",
        ticks=ticks,
    )
    f.text(0.04, 0.074, "Pearson correlation", fontsize=7.0)
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=6.65, pad=1, length=1.7)
    q = read("density_by_bin", "evidence")
    a = f.add_axes([0.685, 0.285, 0.29, 0.251 * W / 2.21])
    for lab, col, ls in [("Local", teal, "-"), ("Distant", orange, "--")]:
        assert np.isclose(np.dot(q[lab], q.bin_right - q.bin_left), 1)
        a.stairs(
            q[lab],
            np.r_[q.bin_left, q.bin_right.iloc[-1]],
            color=col,
            lw=1.05,
            ls=ls,
            label=lab,
        )
    a.set(
        xlim=(0.3, 1),
        xticks=ticks,
        xlabel="Correlation coefficient",
        ylabel="Probability density",
    )
    a.tick_params(labelsize=7)
    r.axis(a, "(c) All strata")
    a.legend(
        loc="upper left",
        fontsize=6.6,
        borderpad=0,
        handlelength=1.3,
        handletextpad=0.35,
    )
    save(f, 4)


def trajectory():
    q = read("path_statistics_proposed", "evidence")
    cmap = tr.truncated("YlGnBu", 0.57, 0.96)
    norm = mpl.colors.PowerNorm(gamma=0.5, vmin=1, vmax=136)
    f, axs = plt.subplots(1, 2, figsize=(W, 2.65))
    f.subplots_adjust(left=0.117, right=0.965, bottom=0.33, top=0.88, wspace=0.46)
    for a, (label, nm, levels, arrow) in zip(axs, tr.CATEGORIES):
        t = q[q.stratum == nm].set_index("K").loc[tr.K]
        pts = t[["normalized_expected_margin", "normalized_variance"]].to_numpy()
        tr.draw_contours(a, *pts.T, levels)
        tr.draw_path(a, pts, nm, arrow, cmap, norm, True)
        a.set(xlabel="Normalized mean margin", ylabel="Normalized margin variance")
        for axis in (a.xaxis, a.yaxis):
            axis.set_major_locator(MaxNLocator(4, steps=[1, 2, 2.5, 5, 10]))
            axis.set_major_formatter(FormatStrFormatter("%.3f"))
        r.axis(a, label)
    bar = f.colorbar(
        mpl.cm.ScalarMappable(norm=norm, cmap=cmap),
        cax=f.add_axes([0.274, 0.15, 0.46, 0.036]),
        orientation="horizontal",
        ticks=tr.BAR_TICKS,
    )
    bar.solids.set_rasterized(False)
    bar.solids.set_edgecolor("face")
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=2, pad=1, labelsize=7)
    bar.set_label("Number of comparisons $K$", labelpad=1)
    save(f, 6)


def length():
    w = pd.read_csv(root / "data/wta_scores.csv")
    j = pd.read_csv(root / "evidence/joint_scores_by_dataset.csv")
    f = plt.figure(figsize=(W, 5.25))
    gs = f.add_gridspec(
        3,
        3,
        left=0.105,
        right=0.973,
        top=0.925,
        bottom=0.095,
        wspace=0.57,
        hspace=0.39,
        height_ratios=[1, 1.45, 1.45],
    )
    b, t, g, d = teal, blue, gray, "#414649"

    def style(a, n, label):
        a.set_ylabel(label, labelpad=3)
        r.axis(a)
        a.yaxis.set_major_locator(MaxNLocator(3, min_n_ticks=3))
        a.text(
            -0.30,
            1.01,
            "(" + chr(97 + n) + ")",
            transform=a.transAxes,
            va="bottom",
            fontsize=7.7,
        )

    def low(a, x, y, color):
        i = np.argmin(y)
        a.plot(x[i], y[i], "o", mfc="white", mec=color, ms=3.8, mew=1, zorder=5)
        a.text(
            0.97,
            0.055,
            f"$K={x[i]}$",
            color=color,
            ha="right",
            transform=a.transAxes,
            fontsize=7.15,
            bbox=dict(fc="white", ec="none", pad=0.2),
        )

    def metric(row, i, ds, m, n):
        z = w[(w.dataset == ds) & (w.metric == m)]
        p = z[z.method == "Proposed"].sort_values("K")
        x = p.K.values
        y = p.error.values
        ref = z[z.method == "Full136"].error.iloc[0]
        assert np.array_equal(x, np.arange(1, 137)) and np.isclose(ref, y[-1])
        sub = gs[row, i].subgridspec(2, 1, height_ratios=[0.36, 1], hspace=0.13)
        h = f.add_subplot(sub[0])
        a = f.add_subplot(sub[1])
        h.plot(x, y, color=b, lw=0.88)
        h.axhline(ref, color=g, ls="--", lw=0.7)
        r.axis(h)
        h.set_xlim(0.25, 136)
        h.set_xticks([])
        h.yaxis.set_major_locator(MaxNLocator(2))
        h.tick_params(labelsize=7)
        h.text(
            -0.30,
            1.0,
            "(" + chr(97 + n) + ")",
            transform=h.transAxes,
            va="bottom",
            fontsize=7.7,
        )
        h.text(
            0.98,
            0.92,
            r"$K=1$–$136$",
            transform=h.transAxes,
            fontsize=6.9,
            ha="right",
            va="top",
            color=d,
        )
        a.axhline(ref, ls="--", lw=0.95, color=g)
        a.plot(x[15:], y[15:], lw=1.05, color=b)
        a.set(xlim=(15, 136), xticks=[16, 48, 80, 112, 136])
        style(a, n, m + (" (px)" if m == "EPE" else " (%)"))
        a.texts[-1].remove()
        low(a, x, y, b)

    for i, ds in enumerate(["M1", "M2", "KITTI"]):
        a = f.add_subplot(gs[0, i])
        a.set_title(ds, fontsize=8.25, weight="normal", pad=10, color=d)
        p = j[j.dataset == ds].sort_values("K")
        x = p.K.values
        y = p.joint_score.values
        assert np.array_equal(x, np.arange(1, 137))
        a.plot(x, y, color=t, lw=1.05)
        style(a, i, "Joint score")
        low(a, x, y, t)
        if i == 2:
            a.set_ylim(0.55, 0.685)
        a.set(xlim=(0, 136), xticks=[1, 32, 64, 96, 136])
        if i < 2:
            a.set_ylim(0.484, 0.573)
        m = "D1-all" if i == 2 else "Bad3"
        metric(1, i, ds, m, i + 3)
        if i < 2:
            metric(2, i, ds, "EPE", 6 + i)
    a = f.add_subplot(gs[2, 2])
    a.axis("off")
    a.legend(
        [
            Line2D([], [], color=t, lw=1.05),
            Line2D([], [], color=b, lw=1.05),
            Line2D([], [], color=g, ls="--", lw=1),
            Line2D([], [], color=d, marker="o", mfc="white", ms=5, ls=""),
        ],
        ["Joint training score", "Proposed", "Full136", "Minimum"],
        loc="center",
        frameon=False,
        fontsize=7.65,
        labelspacing=1.1,
    )
    f.supxlabel("Number of comparisons $K$", y=0.007, fontsize=7.7)
    save(f, 7)


if __name__ == "__main__":
    objective()
    correlations()
    variance()
    trajectory()
    length()
    for n in range(8, 13):
        curves(n)
