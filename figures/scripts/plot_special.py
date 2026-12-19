"""Rebuild the published statistical and qualitative panels from archived paper data.

The plotting geometry comes from the selected Round 2, trajectory, and reader-label versions.
"""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize, PowerNorm, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch, Rectangle
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
import numpy as np
import pandas as pd

from figure_style import use_arial

HERE = Path(__file__).resolve().parent
DATA = HERE / 'data'
EVIDENCE = HERE / 'evidence'
FIGURES = HERE / 'source/figures'
WIDTH = 6.28
K = np.arange(1, 137)
BLUE, GRAY, TEAL, INK = '#164C7B', '#6D6D6D', '#256D66', '#252525'
RED = '#A23A32'
OUTLIER, EXCLUDED, MISSING = '#CE3D37', '#B6C5CC', '#ECECEC'
ABLATION_LABEL = {'A': 'Local only', 'B': 'Uniform sampling', 'C': 'Proposed', 'D': 'Diagonal covariance'}


def save(fig, name, vector=False, dpi=600):
    fig.savefig(FIGURES / (name + '.pdf'), dpi=dpi)
    fig.savefig(FIGURES / (name + '.png'), dpi=dpi)
    if vector:
        fig.savefig(FIGURES / (name + '.svg'))
    plt.close(fig)


def census_patterns():
    patterns = pd.read_csv(EVIDENCE / "pattern_edges_K16.csv").groupby("pattern", sort=False)
    titles = ("Conventional\nCensus", "Sparse\nCensus", "Center-symmetric\nCensus",
              "Generalized\nCensus", "Proposed\n$K=16$")
    assert patterns.size().tolist() == [48, 12, 24, 16, 16]
    fig, axes = plt.subplots(1, 5, figsize=(WIDTH, 1.67))
    fig.subplots_adjust(left=.022, right=.978, bottom=.31, top=.993, wspace=.20)
    legend = [
        Line2D([], [], color=BLUE, lw=.72, marker="o", ms=2.2, label="Pixel pair"),
        Line2D([], [], marker="s", color=BLUE, ms=3, lw=0, label="Center endpoint"),
        Line2D([], [], marker="s", color=GRAY, mfc="none", ms=3, lw=0, label="Center reference"),
    ]
    for i, (ax, name, (_, rows)) in enumerate(zip(axes, titles, patterns)):
        edges = rows[["col_a", "row_a", "col_b", "row_b"]].to_numpy().reshape(-1, 2, 2)
        ax.set(xlim=(-3.56, 3.56), ylim=(3.56, -3.56), aspect="equal")
        ax.axis("off")
        for pos in np.arange(-3.5, 4, 1):
            ax.hlines(pos, -3.5, 3.5, lw=.45, color="#D7DEE3")
            ax.vlines(pos, -3.5, 3.5, lw=.45, color="#D7DEE3")
        grid = np.arange(-3, 4)
        ax.scatter(np.tile(grid, 7), np.repeat(grid, 7), s=1.1, color="#D6DEE3", lw=0)
        ax.add_collection(LineCollection(edges, colors=BLUE, lw=.70, alpha=.64))
        endpoints = np.unique(edges.reshape(-1, 2), axis=0)
        center = np.all(endpoints == 0, axis=1)
        ax.scatter(*endpoints[~center].T, s=5, color=BLUE, lw=0, zorder=3)
        in_use = center.any()
        if i == 2:
            ax.scatter(0, 0, marker="o", s=30, color="white", lw=0, zorder=3.5)
        ax.scatter(0, 0, marker="s", s=13, facecolors=BLUE if in_use else "white",
                   edgecolors=BLUE if in_use else GRAY, linewidths=.55, zorder=4)
        ax.text(.5, -.054, f"({chr(97 + i)}) {name}", transform=ax.transAxes,
                ha="center", va="top", fontsize=7.7, linespacing=1.14)
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(.5, .006), ncols=3,
               fontsize=6.8, handlelength=1.6, columnspacing=1.6)
    save(fig, "census_comparison_patterns")

CATEGORIES = (
    ("(a) Local offset +1", "local_+1", (.55, .60, .65, .70), 3),
    ("(b) Distant offsets [33, 255]", "distant_33_255", (.45, .50, .55, .60, .65), 1),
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
    xpad, ypad = np.ptp(x) * .145, np.ptp(y) * .16
    lo_x, hi_x = x.min()-xpad, x.max()+xpad
    lo_y, hi_y = max(0, y.min()-ypad), y.max()+ypad
    ax.set(xlim=(lo_x, hi_x), ylim=(lo_y, hi_y))
    assert lo_x > 0
    xx = np.linspace(lo_x, hi_x, 400)
    for r in levels:
        yy = (r / (1 - r)) * xx**2
        visible = np.flatnonzero((yy > lo_y) & (yy < hi_y))
        if len(visible) < 50:
            continue
        ax.plot(xx, yy, color="#BEC5C6", lw=.53, zorder=1)
        xvis, yvis = xx[visible], yy[visible]
        inside = ((xvis > lo_x + .07 * (hi_x - lo_x)) &
                  (xvis < hi_x - .10 * (hi_x - lo_x)) &
                  (yvis > lo_y + .065 * (hi_y - lo_y)) &
                  (yvis < hi_y - .07 * (hi_y - lo_y)))
        if not inside.any():
            continue
        xvis, yvis = xvis[inside], yvis[inside]
        distance = ((xvis[:, None]-x)/(hi_x-lo_x))**2 + ((yvis[:, None]-y)/(hi_y-lo_y))**2
        far = distance.min(axis=1).argmax()
        if distance.min(axis=1)[far] > .025:
            ax.text(xvis[far], yvis[far], f"{r:.3g}", color="#586867",
                    fontsize=6.4, ha="center", va="center",
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": .35}, zorder=2)


def draw_path(ax, points, name, arrow_from, cmap, norm, open_start=False):
    segments = np.stack([points[:-1], points[1:]], axis=1)
    line = LineCollection(segments, cmap=cmap, norm=norm, lw=1.08, capstyle="round", zorder=3)
    line.set_array((K[:-1] + K[1:]) / 2)
    ax.add_collection(line)
    a, b = segments[arrow_from-1]
    pos_a, pos_b = a + .24 * (b-a), a + .42 * (b-a)
    ax.add_patch(FancyArrowPatch(pos_a, pos_b, arrowstyle="-|>", mutation_scale=7.8,
                                shrinkA=0, shrinkB=0, linewidth=.74,
                                color=cmap(norm(arrow_from+.5)), zorder=4))
    for k, offset in LABEL_OFFSETS[name].items():
        color = cmap(norm(k))
        xy = points[k-1]
        if k == 1:
            ax.scatter(*xy, s=37, facecolors="white" if open_start else [color],
                       edgecolors=[color] if open_start else "white",
                       lw=1.1 if open_start else .87, zorder=7)
            label = "$K=1$"
        elif k == 136:
            ax.scatter(*xy, s=17, facecolors=[color] if open_start else "white",
                       edgecolors="white" if open_start else [color],
                       lw=.52 if open_start else 1.03, zorder=5)
            label = "$K=136$"
        else:
            ax.scatter(*xy, s=11, facecolors=[color], edgecolors="white", lw=.43, zorder=5)
            label = str(k)
        ax.annotate(label, xy, textcoords="offset points", xytext=offset, fontsize=7.1,
                    color="#253745", annotation_clip=False, zorder=8)
    np.testing.assert_array_equal(line.get_segments(), segments)


def render_variant(table, style, stem, open_start=False):
    key, palette_name, mapping, cmap, norm = style
    fig, axes = plt.subplots(1, 2, figsize=(6.28, 2.67))
    fig.subplots_adjust(left=.112, right=.978, bottom=.288, top=.89, wspace=.34)
    bounds = {}
    for ax, (panel, name, levels, arrow_from) in zip(axes, CATEGORIES):
        rows = table[table.stratum == name].set_index("K").loc[K]
        points = rows[["normalized_expected_margin", "normalized_variance"]].to_numpy()
        draw_contours(ax, *points.T, levels)
        draw_path(ax, points, name, arrow_from, cmap, norm, open_start=open_start)
        ax.set_title(panel, loc="left", pad=5)
        ax.set_xlabel("Normalized mean margin")
        ax.set_ylabel("Normalized margin variance")
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(MaxNLocator(5, steps=[1, 2, 2.5, 5, 10]))
            axis.set_major_formatter(FormatStrFormatter("%.3f"))
        bounds[name] = [list(ax.get_xlim()), list(ax.get_ylim())]

    cax = fig.add_axes([.315, .125, .37, .038])
    scale = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    bar = fig.colorbar(scale, cax=cax, orientation="horizontal", ticks=BAR_TICKS)
    bar.solids.set_rasterized(False)
    bar.solids.set_edgecolor("face")
    bar.ax.tick_params(labelsize=6.8, length=2)
    label = "Number of comparisons, $K$"
    if isinstance(norm, PowerNorm):
        label += " (square-root color scale)"
    bar.set_label(label, fontsize=7.6, labelpad=1)
    fig.canvas.draw()
    actual = bar.ax.transAxes.inverted().transform(bar.ax.transData.transform(
        np.column_stack([BAR_TICKS, np.zeros(len(BAR_TICKS))]),
    ))[:, 0]
    np.testing.assert_allclose(actual, norm(BAR_TICKS), atol=1e-12)

    stem.parent.mkdir(exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf"), metadata={"Title": f"Figure 4 | {palette_name} | {mapping}"})
    fig.savefig(stem.with_suffix(".png"), dpi=600)
    plt.close(fig)
    return stem.with_suffix(".pdf"), bounds, actual.tolist()

LINE = {
    'Proposed': (BLUE, '-', 'o'), 'C': (BLUE, '-', 'o'),
    'A': (GRAY, (0, (1, 1.7)), 'v'), 'B': (TEAL, (0, (6, 2.3)), 's'),
    'D': (RED, (0, (4, 1.7, 1, 1.7)), '^'),
    'Random': ('#9A6725', (0, (1, 1.7)), 's'),
    'GACT': ('#694985', (0, (4.5, 2.2)), '^'),
    'Center48': (INK, 'None', 'D'),
    'Full136': (GRAY, (0, (4, 2.2)), None),
}

def curve(ax, x, y, method, markers=True):
    color, linestyle, marker = LINE[method]
    return ax.plot(x, y, color=color, linestyle=linestyle, marker=marker if markers else None,
                   lw=1.12, ms=3.1 if method != 'Center48' else 4.7, mew=.72,
                   mfc='white', clip_on=True, zorder=4 if method in ('Proposed', 'C', 'Center48') else 3)[0]


def legend_items(methods, labels=None):
    labels = labels or [ABLATION_LABEL.get(m, m) for m in methods]
    return [Line2D([], [], color=LINE[m][0], linestyle=LINE[m][1], marker=LINE[m][2],
                   lw=1.12, markersize=3.6, mfc='white', label=label) for m, label in zip(methods, labels)]


def panel_image(ax, array):
    ax.imshow(array)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[['bottom', 'left']].set_visible(False)


def roi_fig(dataset):
    meta = json.loads((DATA / 'visual_cases.json').read_text(encoding='utf-8'))
    records = [s for s in meta['scenes'] if s['dataset'] == dataset]
    # Reserve height for the original frame and equal-height disparity rows.
    height = 5.48 if dataset == 'M1' else 4.44
    fig, axes = plt.subplots(5, len(records), figsize=(WIDTH,height),
                             gridspec_kw={'height_ratios': [1.18 if dataset == 'M1' else .78,1,1,1,1]})
    fig.subplots_adjust(left=.128, right=.994, bottom=.055, top=.944, wspace=.028, hspace=.045)
    for col, s in enumerate(records):
        sid = s['scene']
        images = np.load(DATA / f'{sid}.npz')
        x, y, w, h = s['roi']
        panel_image(axes[0,col], images['rgb'])
        axes[0,col].add_patch(Rectangle((x-.5,y-.5),w,h,fc='none',ec='#FFF2A6',lw=1.10))
        axes[0,col].set_title(sid, pad=4)
        if sid == 'Playroom':
            for i, (case, offset) in enumerate(zip(meta['pixels'],[(-10,10),(10,9),(-10,-8)]), 1):
                point = case['x'], case['y']
                axes[0,col].plot(*point, marker='+', ms=4, mew=.8, color='#A3F1FF')
                axes[0,col].annotate(f'$p_{i}$', point, xytext=offset, textcoords='offset points',
                                     ha='center', va='center', color='white', fontsize=8,
                                     bbox=dict(fc=INK,ec='none',alpha=.87,pad=.6),
                                     arrowprops=dict(arrowstyle='-',color='#A3F1FF',lw=.6,shrinkA=0,shrinkB=3))

        for r, method in enumerate(['GT', 'B', 'D', 'C'], 1):
            value = images['gt'] if method == 'GT' else images['pred_' + method]
            gray = np.clip(np.nan_to_num(value, nan=0)/s['upper_disparity'], 0, 1)
            rgb = np.repeat(gray[...,None], 3, axis=2)
            rgb[images['available'] & ~images['support']] = to_rgb(EXCLUDED)
            unlabeled = ~images['available']
            if dataset == 'KITTI' and method != 'GT':
                rgb[unlabeled] = .68 * rgb[unlabeled] + .32 * np.array(to_rgb('#A3C6E0'))
            else:
                rgb[unlabeled] = to_rgb(MISSING)
            if method != 'GT':
                rgb[images['bad_' + method]] = to_rgb(OUTLIER)
            ax = axes[r,col]
            panel_image(ax, rgb)
            label = f'0–{s["upper_disparity"]:.1f} px' if method == 'GT' else f'{s["error_pct"][method]:.2f}%'
            ax.text(.98,.055,label,transform=ax.transAxes,ha='right',va='bottom',color='white',fontsize=7.8,
                    bbox=dict(fc=INK,ec='none',alpha=.88,pad=1.1))
            if col == 0:
                names = {'GT':'Ground\ntruth', 'B':'Uniform\nsampling', 'D':'Diagonal\ncovariance', 'C':'Proposed'}
                ax.set_ylabel(names[method], rotation=0, ha='center', va='center', labelpad=25)
        if col == 0:
            axes[0,col].set_ylabel('Left\nimage', rotation=0, ha='center', va='center', labelpad=23)
    patches = [Patch(fc=OUTLIER,label='Bad3 outlier' if dataset=='M1' else 'D1 outlier'),
               Patch(fc=MISSING,ec='#A3A3A3',lw=.45,label='GT unavailable')]
    if dataset == 'M1':
        patches.append(Patch(fc=EXCLUDED,label='Outside evaluation support'))
    else:
        patches.append(Patch(fc='#8C979F',label='Unscored prediction'))
    patches.append(Patch(fc='white',ec='#A18224',lw=.8,label='Crop'))
    fig.legend(handles=patches, loc='lower center', bbox_to_anchor=(.55,.003), ncol=len(patches), fontsize=7.6,
               columnspacing=1.1, handlelength=1.3)
    save(fig, 'qualitative_' + dataset.lower(), vector=False, dpi=350)


def draw_pixel_cost():
    meta = json.loads((DATA / 'visual_cases.json').read_text(encoding='utf-8'))
    rgb = np.load(DATA / 'Playroom.npz')['rgb']
    pixels = pd.read_csv(DATA / 'pixel_costs.csv')
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 3.48), gridspec_kw={'height_ratios':[.86,1.2]})
    fig.subplots_adjust(left=.102, right=.983, bottom=.166, top=.918, wspace=.32, hspace=.22)
    gt_line = Line2D([], [], color=INK, lw=.75, linestyle='--', label='Ground truth')
    fig.legend(handles=legend_items(['B','C','D']) + [gt_line], loc='lower center', bbox_to_anchor=(.54,.013), ncol=4,
               handlelength=2.6, columnspacing=1.55)
    for i, case in enumerate(meta['pixels']):
        x, y = case['x'], case['y']
        panel_image(axes[0,i], rgb[y-70:y+71,x-70:x+71])
        axes[0,i].plot(70,70,'+',color='#B5F5FF',ms=10,mew=1.45)
        axes[0,i].set_title(f'({chr(97+i)}) $p_{i+1}$', pad=4)
        ax = axes[1,i]
        frame = pixels[pixels.point.eq(case['label'])]
        xmax = 40 if i < 2 else int(frame.disparity.max())
        ax.set(xlim=(0,xmax), xticks=[0,10,20,30,40] if i<2 else [0,50,100,150,200,255],
               xlabel='Disparity (px)')
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.axvline(case['gt'], color=INK, lw=.68, linestyle='--', zorder=0)
        ymin = frame.loc[frame.disparity.le(xmax),'normalized_cost'].min()
        ymax = frame.loc[frame.disparity.le(xmax),'normalized_cost'].max()
        span = ymax - ymin
        ax.set_ylim(ymin - .33*span, ymax + .14*span)
        ax.annotate(f'GT {case["gt"]:.1f}', (case['gt'], ymax+.07*span), xytext=(3,0), textcoords='offset points',
                    ha='left', va='center', fontsize=7)
        by_disparity = {}
        for full, method in [('B_uniform_far_full','B'),('C_ruleM_full','C'),('D_ruleM_diag','D')]:
            path = frame[frame.method.eq(full)].sort_values('disparity')
            curve(ax, path.disparity, path.normalized_cost, method, markers=False)
            minimum = path.loc[path.cost_sum.idxmin()]
            pred, cost = int(minimum.disparity), minimum.normalized_cost
            assert pred == case['predictions'][full] and pred <= xmax
            ax.plot(pred, cost, ls='none', marker=LINE[method][2], color=LINE[method][0], mew=.85, ms=3.5,
                    mfc='white', zorder=5)
            by_disparity.setdefault(pred, []).append((method, cost))
        offsets = [{12:(-12,-11),13:(9,-11),26:(9,-10)}, {8:(-3,-10),16:(14,-10)}, {20:(2,-10),171:(10,-10)}]
        for pred, entries in by_disparity.items():
            names, costs = zip(*entries)
            ax.annotate(str(pred),(pred,min(costs)),xytext=offsets[i][pred],textcoords='offset points',
                        color=LINE[names[0]][0] if len(names)==1 else INK,fontsize=6.9,
                        ha='center',va='top',arrowprops=dict(arrowstyle='-',lw=.47,color='#666666',shrinkB=3),zorder=6)
    axes[1,0].set_ylabel('Normalized matching cost')
    save(fig, 'playroom_pixel_costs', vector=True, dpi=350)


def correlation_panels():
    with np.load(EVIDENCE / "margin_joint_statistics.npz") as moments:
        order = moments["clustered_order"]
        corr = moments["correlation"]
        categories = moments["category"].tolist()
    indices = [categories.index(name) for name in ("local_+1", "distant_17_32")]
    lo = .3
    assert min(np.nanmin(corr[i]) for i in indices) >= lo
    cmap = mpl.colormaps["YlGnBu"]
    norm = Normalize(lo, 1)
    fig = plt.figure(figsize=(WIDTH, 2.52))
    left, second, square = .069, .348, .248
    bottom, height = .291, square * WIDTH / 2.52
    axes = [fig.add_axes([start, bottom, square, height]) for start in (left, second)]
    right = fig.add_axes([.711, bottom, .268, height])
    cax = fig.add_axes([.145, .127, .375, .040])
    for ax, i, label in zip(axes, indices, ("(a) Local offset +1", "(b) Distant offsets [17, 32]")):
        values = corr[i][np.ix_(order, order)]
        mesh = ax.pcolormesh(np.arange(137) + .5, np.arange(137) + .5, values,
                             cmap=cmap, norm=norm, edgecolors="face", lw=.2, antialiased=False)
        ax.set(xlim=(.5, 136.5), ylim=(136.5, .5), aspect="equal",
               xticks=[1, 40, 80, 120], yticks=[1, 40, 80, 120])
        ax.set_title(label, loc="left", pad=5)
    axes[1].tick_params(axis="y", labelleft=False, left=False)
    fig.text((left + second + square) / 2, .19, "Reordered comparison index (both axes)",
             ha="center", fontsize=7.7)
    bar = fig.colorbar(mesh, cax=cax, orientation="horizontal", ticks=[.3, .5, .7, .9, 1])
    bar.solids.set_rasterized(False)
    bar.solids.set_edgecolor("face")
    bar.ax.tick_params(labelsize=6.7, length=2)
    bar.set_label("Pearson correlation", fontsize=7.15, labelpad=2)
    density = pd.read_csv(EVIDENCE / "density_by_bin.csv")
    bins = np.r_[density.bin_left, density.bin_right.iloc[-1]]
    for name, color, ls in [("Local", BLUE, "-"), ("Distant", "#8A6542", (0, (5, 2)))]:
        right.stairs(density[name], bins, label=name, color=color, lw=1.03, linestyle=ls)
    right.set(xlim=(lo, 1), xticks=[.3, .5, .7, .9, 1], xlabel="Correlation coefficient",
              ylabel="Probability density")
    right.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    right.set_title("(c) All competition categories", loc="left", pad=5)
    right.legend(loc="upper left", fontsize=6.8, handlelength=2, borderaxespad=.4)
    right.yaxis.set_major_locator(MaxNLocator(4, integer=True))
    save(fig, "margin_correlations")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--statistics-only", action="store_true")
    args = parser.parse_args()
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 8.5, "axes.labelsize": 8.2,
        "axes.titlesize": 8.6, "axes.linewidth": .62, "axes.labelpad": 3,
        "axes.spines.top": False, "axes.spines.right": False, "axes.unicode_minus": True,
        "xtick.labelsize": 7.2, "ytick.labelsize": 7.2, "xtick.major.size": 3,
        "ytick.major.size": 3, "xtick.major.width": .55, "ytick.major.width": .55,
        "xtick.major.pad": 2, "ytick.major.pad": 2, "pdf.fonttype": 42,
        "legend.frameon": False, "figure.facecolor": "white", "savefig.facecolor": "white",
        "text.color": INK, "axes.labelcolor": INK, "lines.solid_capstyle": "round",
    })
    use_arial()
    census_patterns()
    correlation_panels()
    csv = EVIDENCE / 'path_statistics_proposed.csv'
    assert hashlib.sha256(csv.read_bytes()).hexdigest() == 'ffbd541d40abd893920025f61a11b72e6940ef8bfe9c14c3ee434e5bb04cdcfb'
    style = (RECOMMENDED, 'YlGnBu | light to dark', 'Gamma = 0.5', truncated('YlGnBu', .57, .96),
             PowerNorm(gamma=.5, vmin=1, vmax=136))
    render_variant(pd.read_csv(csv), style, FIGURES / 'mean_variance_trajectory', open_start=True)
    if args.statistics_only:
        return
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
        'font.size': 8.5, 'axes.labelsize': 8.2,
        'axes.titlesize': 8.6, 'axes.linewidth': .65, 'axes.labelpad': 3,
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.unicode_minus': True,
        'xtick.labelsize': 7.2, 'ytick.labelsize': 7.2, 'xtick.major.size': 3,
        'ytick.major.size': 3, 'xtick.major.width': .6, 'ytick.major.width': .6,
        'xtick.major.pad': 2, 'ytick.major.pad': 2, 'pdf.fonttype': 42,
        'svg.fonttype': 'none', 'legend.frameon': False, 'image.interpolation': 'nearest',
        'text.color': INK, 'axes.labelcolor': INK,
    })
    use_arial()
    roi_fig('M1')
    roi_fig('KITTI')
    draw_pixel_cost()


if __name__ == '__main__':
    main()
