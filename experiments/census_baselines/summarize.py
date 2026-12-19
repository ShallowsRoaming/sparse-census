"""Assemble scene-level baseline results, paired intervals and paper figures."""
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / 'runs'
CONF = json.loads((HERE / 'config.json').read_text())
BUDGETS = CONF['budgets']
SEEDS = CONF['seeds']
old_path = ROOT/'paper_results_20261103/official_kitti/merged/per_scene_metrics_official_png.csv'
old = pd.read_csv(old_path, low_memory=False)
new = pd.DataFrame([r for ds in ['M1','M2','KITTI'] for p in (OUT/ds).glob('*.json')
                    for r in json.loads(p.read_text())['rows']])
assert len(new) == 228 * 141
assert not new.duplicated(['dataset','scene_id','method_id','seed','K']).any()
assert set(new.loc[new.method_id=='Random','seed']) == set(SEEDS)
assert set(new.loc[new.method_id=='Random','K']) == set(BUDGETS)
assert new.groupby(['dataset','scene_id']).size().eq(141).all()
assert new.loc[new.method_id=='Random'].groupby(['dataset','scene_id','K']).size().eq(20).all()
old = old.loc[old.method_id.isin(['C_ruleM_full','GACT','Full136']) & old.K.isin(BUDGETS+[136])]
old = old.loc[(old.K<136)|(old.method_id=='Full136')].copy()
old.method_id = old.method_id.replace({'C_ruleM_full':'Proposed'})
scenes = ['dataset','scene_id']
metrics = ['metric_bad3_pct','metric_epe_px','error_pixels','valid_pixels']
new[metrics] = new[metrics].replace('', np.nan).apply(pd.to_numeric)
summary, seed_rows, intervals = [], [], []
dest = OUT/'summary'
dest.mkdir(exist_ok=True)
new.to_csv(dest/'new_per_scene.csv', index=False)


def reduce_units(rows, ds, metric):
    if ds == 'KITTI':
        return rows.set_index('scene_id')[['error_pixels','valid_pixels']].sort_index()
    unit = 'family_id' if ds == 'M1' else 'scene_id'
    return rows.groupby(unit)[[metric]].mean().sort_index()


def evaluate(units, ds, indices=None):
    values = units.to_numpy() if indices is None else units.to_numpy()[indices]
    if ds == 'KITTI':
        return 100*values[...,0].sum(axis=-1)/values[...,1].sum(axis=-1)
    return values[...,0].mean(axis=-1)


for ds, count in [('M1',15), ('M2',13), ('KITTI',200)]:
    rows = pd.concat([old.loc[old.dataset==ds],new.loc[new.dataset==ds]], ignore_index=True)
    if ds == 'M1':
        rows['family_id'] = pd.to_numeric(rows.family_id).astype(int)
    assert rows.scene_id.nunique() == count
    for _, group in rows.groupby('scene_id'):
        assert group.valid_pixels.nunique() == group.eval_support_sha256.nunique() == 1
    fields = ['D1-all'] if ds == 'KITTI' else metrics[:2]
    for metric in fields:
        common = {}
        for (method,k), group in rows.groupby(['method_id','K']):
            require = (20 if method=='Random' else 5 if method=='GACT' else 1)
            assert group.groupby('scene_id').size().eq(require).all() and group.scene_id.nunique()==count
            averaged = group.groupby(['scene_id','family_id'], dropna=False,as_index=False)[metrics].mean()
            units = reduce_units(averaged,ds,metric)
            common[method,k] = units
            scores = []
            if method == 'Random':
                for seed, seed_group in group.groupby('seed'):
                    val = float(evaluate(reduce_units(seed_group,ds,metric),ds))
                    scores.append(val)
                    seed_rows.append((ds,k,metric,seed,val))
            summary.append((ds,metric,method,k,float(evaluate(units,ds)),
                            float(np.std(scores,ddof=1)) if scores else None))
        for (method,k), units in common.items():
            if method not in ('Random','Center48'):
                continue
            proposed = common['Proposed',k]
            assert units.index.equals(proposed.index)
            rng = np.random.default_rng(CONF['bootstrap_seed'])
            ix = rng.integers(len(units), size=(CONF['bootstrap_trials'],len(units)))
            draws = evaluate(proposed,ds,ix)-evaluate(units,ds,ix)
            low,high = np.quantile(draws,[.025,.975])
            intervals.append((ds,metric,method,k,evaluate(proposed,ds)-evaluate(units,ds),low,high))
table = pd.DataFrame(summary,columns=['dataset','metric','method','K','error','seed_sd'])
table.to_csv(dest/'budget_summary.csv',index=False)
pd.DataFrame(seed_rows,columns=['dataset','K','metric','seed','error']).to_csv(dest/'random_seed_metrics.csv',index=False)
pd.DataFrame(intervals,columns=['dataset','metric','baseline','K','proposed_minus_baseline','ci95_low','ci95_high']).to_csv(dest/'paired_bootstrap.csv',index=False)
k48 = table.loc[(table.K==48)|(table.method=='Full136')].copy()
ref = k48.loc[k48.method=='Proposed'].set_index(['dataset','metric']).error
k48['proposed_minus_baseline'] = [ref.loc[d,m]-e for d,m,e in zip(k48.dataset,k48.metric,k48.error)]
k48.to_csv(dest/'k48_comparison.csv',index=False)
labels = {'metric_bad3_pct':'Bad3 (%)', 'metric_epe_px':'EPE (px)', 'D1-all':'D1-all (%)'}
for name, panels in [('primary',[('M1','metric_bad3_pct'),('M2','metric_bad3_pct'),('KITTI','D1-all')]),
                     ('epe',[('M1','metric_epe_px'),('M2','metric_epe_px')])]:
    fig,axes = plt.subplots(1,len(panels),figsize=(3.3*len(panels),3.25),layout='constrained')
    for i,(ax,(ds,metric)) in enumerate(zip(axes,panels)):
        sub=table.loc[(table.dataset==ds)&(table.metric==metric)]
        for method,color,marker in [('Proposed','#174D85','s'),('GACT','#A35439','^'),('Random','#597B55','o')]:
            frame=sub.loc[sub.method==method].sort_values('K')
            x,y=frame.K.to_numpy(),frame.error.to_numpy()
            ax.plot(x,y,label=method,color=color,marker=marker,ms=3)
            if method=='Random':
                sd=frame.seed_sd.to_numpy()
                ax.fill_between(x,y-sd,y+sd,color=color,alpha=.2)
        ax.axhline(sub.loc[sub.method=='Full136','error'].item(),color='.4',ls='--',label='Full136')
        ax.scatter([48],sub.loc[sub.method=='Center48','error'],marker='D',color='#843889',label='Center Census-48')
        ax.set(title=ds,xlabel='Number of comparisons',ylabel=labels[metric],xticks=BUDGETS)
        ax.spines[['top','right']].set_visible(False)
        if i==0:
            ax.legend(frameon=False,fontsize=7)
    fig.savefig(dest/f'{name}.pdf')
    fig.savefig(dest/f'{name}.png',dpi=350)
report = [
    '# Census Baselines — Completed results',
    '',
    '228 scenes, 32,148 new scene-by-method records. The per-scene support hashes '
    'and valid-pixel counts agree with archived Proposed, GACT and Full136.',
    '',
    'Random entries use the mean and sample standard deviation of 20 dataset-level seed scores. '
    'K48 differences below are Proposed minus baseline. Percent metrics use percentage points '
    'and EPE uses pixels. Lower errors are better.',
    '',
    '## Seven-budget comparisons',
]
for (ds, metric), group in table.groupby(['dataset','metric'],sort=False):
    report.extend(['', f'### {ds} {labels[metric]}', '',
                   '| Method | ' + ' | '.join(str(k) for k in BUDGETS) + ' |',
                   '|---|' + '---:|' * len(BUDGETS)])
    for method in ('Random','GACT','Proposed','Center48'):
        entries = group.loc[group.method==method].set_index('K')
        cells = []
        for k in BUDGETS:
            if k not in entries.index:
                cells.append('N/A')
            else:
                row = entries.loc[k]
                cell = f'{row.error:.3f}'
                if method == 'Random':
                    cell += f' ± {row.seed_sd:.3f}'
                cells.append(cell)
        report.append(f'| {method} | ' + ' | '.join(cells) + ' |')
    report.extend(['', f'Full136 reference: {group.loc[group.method=="Full136","error"].item():.3f}.'])
report.extend(['', '## K48 and Full136', '',
               '| Dataset | Metric | Method | K | Error | Proposed − baseline |',
               '|---|---|---|---:|---:|---:|'])
for r in k48.itertuples(index=False):
    report.append(f'| {r.dataset} | {labels[r.metric]} | {r.method} | {r.K} | '
                  f'{r.error:.3f} | {r.proposed_minus_baseline:+.3f} |')
report.extend(['', '## Paired 95% intervals',
               '', 'Intervals use 10,000 resamples of the protocol evaluation units. Random '
               'intervals condition on the 20-seed average and do not represent seed variability.',
               '', '| Dataset | Metric | Baseline | K | Difference | 95% interval |',
               '|---|---|---|---:|---:|---:|'])
for ds, metric, method, k, d, lo, hi in intervals:
    report.append(f'| {ds} | {labels[metric]} | {method} | {k} | {d:+.3f} | [{lo:+.3f}, {hi:+.3f}] |')
(dest/'results.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
print(k48.to_string(index=False))

