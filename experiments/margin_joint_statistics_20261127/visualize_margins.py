"""Read the frozen M1-all training moments and produce six figure candidates."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.ticker import MaxNLocator
import numpy as np
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform


ROOT = Path(__file__).resolve().parent
import os
CONFIGS = ROOT.parents[1] / 'configs'
INPUTS = ROOT.parents[1] / 'results/frozen_fits/M2/fold_M1_all'
DATA = Path(os.environ.get('CENSUS_JOINT_OUTPUT', ROOT.parents[1] / 'runs/margin_joint_statistics'))
FIGURES = DATA / 'figures'
OFFSETS = (-4, -2, -1, 1, 2, 4)
INTERVALS = ((9, 16), (17, 32), (33, 255))
N_CANDIDATES = 136
DISPLAY = (OFFSETS.index(1), len(OFFSETS) + INTERVALS.index((17, 32)))
UPPER = np.triu_indices(N_CANDIDATES, 1)
QUANTILES = (1, 5, 10, 25, 50, 75, 90, 95, 99)
BIN_EDGES = np.linspace(-1.0, 1.0, 81)
PNG_DPI = 450
INK = '#252525'
LOCAL = '#275B81'
DISTANT = '#A94E39'
UNDEFINED = '#D6D5D2'

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'DejaVu Sans'],
    'mathtext.fontset': 'dejavusans',
    'font.size': 8.5,
    'axes.titlesize': 8.7,
    'axes.labelsize': 8.3,
    'axes.linewidth': .55,
    'axes.labelpad': 3.0,
    'axes.unicode_minus': True,
    'xtick.labelsize': 7.2,
    'ytick.labelsize': 7.2,
    'xtick.major.size': 2.7,
    'ytick.major.size': 2.7,
    'xtick.major.width': .55,
    'ytick.major.width': .55,
    'xtick.major.pad': 2.1,
    'ytick.major.pad': 2.1,
    'text.color': INK,
    'axes.labelcolor': INK,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'legend.frameon': False,
    'pdf.fonttype': 42,
    'savefig.facecolor': 'white',
})

# Symmetric positions with a light neutral center and subdued blue/brick ends.
DIVERGING = LinearSegmentedColormap.from_list(
    'blue_neutral_brick',
    ['#316389', '#688FAA', '#A9C1CE', '#D9E4E8', '#F8F7F4',
     '#EBDAD0', '#D8A896', '#B86D58', '#883D31'],
    N=512,
)
DIVERGING.set_bad(UNDEFINED)


def read_json(name):
    path = CONFIGS/'formal_protocol_frozen.json' if name == 'config.frozen.json' else INPUTS/name
    return json.loads(path.read_text(encoding='utf-8'))


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(name, rows):
    with (DATA / name).open('w', encoding='utf-8', newline='') as outfile:
        writer = csv.DictWriter(outfile, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def extract():
    freeze = read_json('freeze.json')
    config = read_json('config.frozen.json')
    mining = read_json('mining.json')
    for name in ('training_moments.npz', 'mining.json'):
        assert file_hash(INPUTS / name) == freeze['artifact_hashes'][name], name
    assert freeze['config_sha256'] == config['config_sha256']
    assert freeze['dataset'] == 'M2' and freeze['fold_id'] == 'M1_all'
    assert freeze['training_dataset'] == 'M1'
    assert freeze['frozen_before_test_evaluation']
    train = [s['id'] for s in config['datasets']['M1']['scenes']]
    assert len(train) == 15 and train == freeze['fit_scene_ids']
    assert not set(train).intersection(freeze['held_out_scene_ids'])
    assert [item['scene'] for item in freeze['coverage']] == train
    assert sum(item['local_valid'] for item in freeze['coverage']) == mining['local_n']
    assert all(item['sampled'] == config['anchors'] for item in freeze['coverage'])
    assert freeze['reference_k'] == config['reference_k'] == 64
    assert len(set(freeze['reference_mask'])) == 64
    assert freeze['mining_sha256'] == mining['mining_sha256']

    decisions = mining['decisions']
    counts = Counter(item[2] for item in decisions)
    assert [counts[b] for b in range(3)] == mining['far_n']
    assert len({tuple(item[:3]) for item in decisions}) == len(decisions)
    per_scene_bin = Counter((item[0], item[2]) for item in decisions)
    assert set(item[0] for item in decisions) == set(train)
    assert all(per_scene_bin[item['scene'],b] <= item['local_valid']
               for item in freeze['coverage'] for b in range(3))
    write_csv('scene_support.csv', [
        dict(scene=record['scene'], initial_positions=record['sampled'],
             local_per_offset=record['local_valid'],
             **{f'distant_{lo}_{hi}': per_scene_bin[record['scene'],b]
                for b,(lo,hi) in enumerate(INTERVALS)})
        for record in freeze['coverage']
    ])

    coords = np.loadtxt(CONFIGS/'original_candidate_pairs.csv', delimiter=',', skiprows=1, dtype='<i2')
    assert coords.shape == (N_CANDIDATES, 5)
    assert np.array_equal(coords[:,0], np.arange(N_CANDIDATES))
    assert hashlib.sha256(coords[:,1:].tobytes()).hexdigest() == config['edge_sha256']

    with np.load(INPUTS/'training_moments.npz', allow_pickle=False) as raw:
        # Proposed uses the mined hard competitors in each distant interval.
        # The archived uniform-competitor moments are retained in the input file.
        mu = np.concatenate([raw['local_mu'],raw['hard_mu']],axis=0)
        covariance = np.concatenate([raw['local_cov'],raw['hard_cov']],axis=0)
    assert mu.shape == (9,N_CANDIDATES) and covariance.shape == (9,N_CANDIDATES,N_CANDIDATES)
    assert np.isfinite(mu).all() and np.isfinite(covariance).all()
    assert np.array_equal(covariance, covariance.swapaxes(1,2))
    variances = covariance.diagonal(axis1=1, axis2=2)
    assert np.min(variances) >= 0, 'A negative variance requires inspection of the archived matrix.'
    assert np.min(np.linalg.eigvalsh(covariance)) >= -1e-8
    sigmas = np.sqrt(variances)
    denominator = sigmas[:,:,None] * sigmas[:,None,:]
    correlation = np.full_like(covariance, np.nan)
    np.divide(covariance, denominator, out=correlation, where=denominator>0)
    finite_rho = correlation[np.isfinite(correlation)]
    assert np.max(np.abs(finite_rho)) <= 1 + 1e-12
    # Allow only floating-point overflow at the mathematical boundary.
    np.clip(correlation,-1,1,out=correlation)
    assert np.array_equal(np.isnan(correlation), denominator==0)
    assert np.allclose(correlation.diagonal(axis1=1,axis2=2)[variances>0],1,rtol=0,atol=1e-12)
    strata = [
        dict(category=f'local_{offset:+d}', group='Local', offset=str(offset),
             n_observations=int(mining['local_n']))
        for offset in OFFSETS
    ] + [
        dict(category=f'distant_{lo}_{hi}', group='Distant', offset=f'[{lo}, {hi}]',
             n_observations=int(n))
        for (lo,hi),n in zip(INTERVALS,mining['far_n'])
    ]
    return freeze, config, coords, strata, mu, covariance, correlation


def finite_pairs(matrix):
    pairs = matrix[UPPER]
    return pairs[np.isfinite(pairs)]


def category_summary(strata, covariance, correlation):
    records = []
    for category, cov, corr in zip(strata, covariance, correlation):
        off_cov, off_corr = finite_pairs(cov), finite_pairs(corr)
        ranks = np.percentile(off_corr, QUANTILES)
        row = dict(**category, offdiag_covariance_pairs=len(off_cov),
                   offdiag_covariance_mean=float(off_cov.mean()),
                   offdiag_covariance_sd=float(off_cov.std(ddof=0)),
                   offdiag_covariance_min=float(off_cov.min()),
                   offdiag_covariance_max=float(off_cov.max()),
                   offdiag_valid_correlation_pairs=len(off_corr),
                   offdiag_undefined_correlation_pairs=len(UPPER[0])-len(off_corr),
                   offdiag_correlation_mean=float(off_corr.mean()),
                   offdiag_correlation_median=float(np.median(off_corr)),
                   offdiag_correlation_sd=float(off_corr.std(ddof=0)),
                   offdiag_correlation_min=float(off_corr.min()),
                   offdiag_correlation_max=float(off_corr.max()),
                   positive_fraction=float(np.mean(off_corr>0)),
                   negative_fraction=float(np.mean(off_corr<0)),
                   zero_correlation_fraction=float(np.mean(off_corr==0)),
                   abs_gt_0_1_fraction=float(np.mean(np.abs(off_corr)>.1)),
                   abs_gt_0_3_fraction=float(np.mean(np.abs(off_corr)>.3)),
                   abs_gt_0_5_fraction=float(np.mean(np.abs(off_corr)>.5)),
                   zero_variance_comparisons=int(np.count_nonzero(cov.diagonal()==0)))
        row.update({f'rho_p{p:02d}':float(value) for p,value in zip(QUANTILES,ranks)})
        records.append(row)
    write_csv('stratum_summary.csv',records)
    return records


def distributions(strata, correlation):
    by_category = []
    widths = np.diff(BIN_EDGES)
    for matrix in correlation:
        pairs = finite_pairs(matrix)
        counts, _ = np.histogram(pairs, bins=BIN_EDGES)
        assert counts.sum() == len(pairs) and len(pairs) > 0
        by_category.append(counts / (len(pairs) * widths))
    by_category = np.asarray(by_category)
    local = by_category[:len(OFFSETS)].mean(axis=0)
    distant = by_category[len(OFFSETS):].mean(axis=0)
    assert np.allclose(by_category @ widths, 1, rtol=0, atol=1e-12)
    assert np.allclose([local@widths, distant@widths], 1, rtol=0, atol=1e-12)
    write_csv('density_by_bin.csv', [
        dict(bin_left=left,bin_right=right,
             **{s['category']:values[i] for s,values in zip(strata,by_category)},
             Local=local[i],Distant=distant[i])
        for i,(left,right) in enumerate(zip(BIN_EDGES[:-1],BIN_EDGES[1:]))
    ])
    return local, distant


def clustered_order(matrix):
    usable = np.flatnonzero(np.isfinite(matrix.diagonal()))
    undefined = np.flatnonzero(~np.isfinite(matrix.diagonal()))
    if len(usable) < 2:
        return np.r_[usable, undefined]
    rho = matrix[np.ix_(usable, usable)]
    assert np.isfinite(rho).all()
    distance = 1-rho
    np.fill_diagonal(distance,0)
    condensed = squareform(distance, checks=True)
    order = usable[leaves_list(linkage(condensed,method='average',optimal_ordering=True))]
    return np.r_[order,undefined]


def plot_matrix(ax, matrix, norm, title, subtitle):
    x = np.arange(N_CANDIDATES + 1)-.5
    # Same-color edges cover viewer antialias seams without drawing a grid.
    mesh = ax.pcolormesh(x,x,np.ma.masked_invalid(matrix),cmap=DIVERGING,
                         norm=norm,shading='flat',edgecolors='face',linewidth=.28,antialiased=False)
    ax.set(aspect='equal',xlim=(-.5,N_CANDIDATES-.5),ylim=(N_CANDIDATES-.5,-.5))
    ticks = [0,32,64,96,135]
    ax.set(xticks=ticks,yticks=ticks,xlabel='Comparison index',ylabel='Comparison index')
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(.45)
        spine.set_color('#545454')
    ax.text(.0,1.145,title,ha='left',va='bottom',transform=ax.transAxes,fontsize=8.7)
    ax.text(.0,1.035,subtitle,ha='left',va='bottom',transform=ax.transAxes,fontsize=7.4,color='#545454')
    return mesh


def plot_density(ax, densities):
    ax.stairs(densities[0],BIN_EDGES,color=LOCAL,linewidth=1.14,label='Local',baseline=None)
    ax.stairs(densities[1],BIN_EDGES,color=DISTANT,linewidth=1.14,linestyle='--',label='Distant',baseline=None)
    ax.axvline(0,color='#9B9B9B',lw=.65,ls=(0,(3,3)),zorder=0)
    ax.set(xlim=(-1,1),ylim=(0,None),xticks=[-1,-.5,0,.5,1],
           xlabel='Correlation coefficient',ylabel='Probability density')
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.set_xticklabels(['−1','−0.5','0','0.5','1'])
    ax.text(0,1.065,'(c) Distribution of\npairwise correlations',ha='left',va='bottom',
            transform=ax.transAxes,fontsize=8.7,linespacing=1.10)
    ax.legend(loc='upper left',borderaxespad=.3,fontsize=7.6,handlelength=2.4)


def figure_pair(matrices, order, quantity, name, bound=1, densities=None):
    if densities is None:
        size = (6.18,3.19)
        side, bottom = 2.13, .490
        x_positions = (.52,3.18)
        cbar_x, cbar_w = 5.54, .115
    else:
        size = (7.47,2.57)
        side, bottom = 1.66, .430
        x_positions = (.47,2.63)
        cbar_x, cbar_w = 4.46, .100
    fig = plt.figure(figsize=size)

    def axes(x,y,w,h):
        return fig.add_axes([x/size[0],y/size[1],w/size[0],h/size[1]])

    norm = TwoSlopeNorm(vmin=-bound,vcenter=0,vmax=bound)
    title = ['(a) Local competition','(b) Distant competition']
    subtitle = ['Disparity offset +1 px','Absolute offset [17, 32] px']
    for i,(x,source) in enumerate(zip(x_positions,DISPLAY)):
        ax = axes(x,bottom,side,side)
        mesh = plot_matrix(ax,matrices[source][np.ix_(order,order)],norm,title[i],subtitle[i])
    cbar_ax = axes(cbar_x,bottom,cbar_w,side)
    cb = fig.colorbar(mesh,cax=cbar_ax,ticks=np.linspace(-bound,bound,5))
    cb.outline.set_linewidth(.45)
    cb.solids.set_rasterized(False)
    if densities is None:
        cb.set_label(quantity,labelpad=5)
    else:
        cbar_ax.set_title(r'$\rho$',pad=4,fontsize=8.7)
        plot_density(axes(5.40,bottom,1.91,side),densities)
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f'{name}.pdf', metadata={'Title':name,'Creator':'Matplotlib'})
    fig.savefig(FIGURES / f'{name}.png', dpi=PNG_DPI)
    plt.close(fig)


def write_arrays(strata, coords, mu, covariance, correlation, original, clustered):
    np.savez_compressed(DATA/'margin_joint_statistics.npz',
                        category=np.array([s['category'] for s in strata]),
                        group=np.array([s['group'] for s in strata]),
                        n_observations=np.array([s['n_observations'] for s in strata]),
                        mean=mu, covariance=covariance, correlation=correlation,
                        candidate_endpoints_yx_yx=coords[:,1:],
                        original_order=original, clustered_order=clustered)
    write_csv('means_by_comparison.csv',[
        dict(candidate_index=int(row[0]),row_a=int(row[1]),col_a=int(row[2]),
             row_b=int(row[3]),col_b=int(row[4]),
             **{category['category']:float(values[row[0]]) for category,values in zip(strata,mu)})
        for row in coords
    ])
    write_csv('display_order.csv',[
        dict(display_index=int(i),original_candidate_index=int(i),clustered_candidate_index=int(j))
        for i,j in zip(original,clustered)
    ])


def ordering_diagnostic(matrices, original, clustered):
    rows = []
    for name,index in zip(('Local +1','Distant [17, 32]'),DISPLAY):
        result = {'category':name}
        for order,label in [(original,'original'),(clustered,'clustered')]:
            matrix = matrices[index][np.ix_(order,order)]
            nearby = matrix[UPPER]
            i,j = UPPER
            result[f'{label}_near_diagonal_mean_rho_lag1_to_5'] = float(np.nanmean(nearby[j-i<=5]))
        rows.append(result)
    write_csv('ordering_diagnostic.csv',rows)
    return rows


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    freeze,config,coords,strata,mu,covariance,correlation = extract()
    report = category_summary(strata,covariance,correlation)
    histograms = distributions(strata,correlation)
    original, clustered = np.arange(N_CANDIDATES), clustered_order(correlation[DISPLAY[0]])
    assert np.array_equal(np.sort(clustered),original)
    write_arrays(strata,coords,mu,covariance,correlation,original,clustered)
    diagnostics = ordering_diagnostic(correlation,original,clustered)
    cov_max = float(np.max(np.abs(covariance[list(DISPLAY)])))
    cov_bound = float(25*np.ceil(cov_max/25))
    for ordering,order in [('original',original),('clustered',clustered)]:
        figure_pair(correlation,order,'Pearson correlation',f'A_correlation_{ordering}')
        figure_pair(covariance,order,r'Covariance (count$^2$)',f'A_covariance_{ordering}',bound=cov_bound)
        figure_pair(correlation,order,'Pearson correlation',f'B_correlation_density_{ordering}',densities=histograms)
    provenance = {
        'fit': 'M1_all, fixed descriptors and moments for M2',
        'fit_scene_ids': freeze['fit_scene_ids'],
        'training_manifest_sha256': freeze['training_manifest_sha256'],
        'config_sha256': config['config_sha256'],
        'input_sha256': {path.name:file_hash(path) for path in sorted(INPUTS.iterdir()) if path.is_file()},
        'statistic': 'Per-comparison aggregated Hamming margin C_e(p,d) - C_e(p,d0), main Eq. (6)',
        'covariance_denominator': 'N within each competition stratum',
        'distant_policy': 'Reference-descriptor hard mining from the Proposed archived fit',
        'display_strata': [strata[g]['category'] for g in DISPLAY],
        'covariance_color_bounds': [-cov_bound,cov_bound],
        'display_covariance_max_absolute_observed': cov_max,
        'cluster_order': 'Average-linkage clustering on signed distance 1-rho for Local +1, optimal leaf ordering. Undefined leaves, if any, follow in original index order.',
        'undefined_correlation': 'NaN in the output arrays, masked gray in figures, omitted from Pearson summaries',
        'histogram': '80 equal bins on [-1,1], per-stratum count/(valid pairs*width), then equal-stratum mean density within each competition type',
        'offdiag_summary': 'Finite upper-triangle elements excluding diagonal, descriptive population SD, linear sample quantiles',
        'group_average_rho': {'Local': float(np.mean([r['offdiag_correlation_mean'] for r in report[:6]])),
                              'Distant': float(np.mean([r['offdiag_correlation_mean'] for r in report[6:]]))},
        'ordering_diagnostic': diagnostics,
        'png_dpi': PNG_DPI,
    }
    (DATA/'provenance.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
    print('Verified archived fit and generated six figure candidates.')


if __name__ == '__main__':
    main()
