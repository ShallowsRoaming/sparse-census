"""Paired descriptive intervals and source-backed figures for accepted results."""
from collections import defaultdict
from pathlib import Path
import numpy as np
from .protocol import BUDGETS, write_json
from .results import seed_average,save_csv,aggregate

def paired_statistics(rows, repetitions=10000, seed=20261031):
    rr=seed_average(rows);lookup={(r['dataset'],r['scene_id'],r['method_id'],int(r['K'])):r for r in rr}
    datasets=sorted({r['dataset'] for r in rr});rng=np.random.default_rng(seed);out=[]
    for ds in datasets:
        scenes=sorted({r['scene_id'] for r in rr if r['dataset']==ds})
        for k in BUDGETS:
            for comparator in ('D_ruleM_diag','A_local_full','B_uniform_far_full','GACT','Full136'):
                pairs=[(lookup[(ds,s,'C_ruleM_full',k)],lookup[(ds,s,comparator,136 if comparator=='Full136' else k)]) for s in scenes]
                groups=defaultdict(list)
                for a,b in pairs: groups[a['family_id'] if ds=='M1' else a['scene_id']].append((a,b))
                units=list(groups.values());n=len(units)
                # Each vector is an independent evaluation family (M1) or scene (M2/KITTI).
                # KITTI ratio is recomputed after resampling, not averaged as percentages.
                if ds=='KITTI':
                    ea=np.array([sum(float(a['error_pixels']) for a,b in u) for u in units]);eb=np.array([sum(float(b['error_pixels']) for a,b in u) for u in units])
                    nv=np.array([sum(int(a['valid_pixels']) for a,b in u) for u in units])
                    delta=100*(ea.sum()-eb.sum())/nv.sum();unitdiff=100*(ea-eb)/nv
                    indices=rng.integers(0,n,(repetitions,n))
                    boots=100*(ea[indices].sum(1)-eb[indices].sum(1))/nv[indices].sum(1)
                else:
                    unitdiff=np.array([np.mean([float(a['metric_bad3_pct'])-float(b['metric_bad3_pct']) for a,b in u]) for u in units])
                    delta=float(unitdiff.mean());indices=rng.integers(0,n,(repetitions,n));boots=unitdiff[indices].mean(1)
                lo,hi=np.quantile(boots,[.025,.975]);out.append({'dataset':ds,'K':k,'comparison':f'C_minus_{comparator}',
                    'difference_pp':float(delta),'pointwise_bootstrap95_low_pp':float(lo),'pointwise_bootstrap95_high_pp':float(hi),
                    'wins':int((unitdiff<0).sum()),'ties':int((unitdiff==0).sum()),'losses':int((unitdiff>0).sum()),'units':n})
    return out

def figures(rows,out,source_label=''):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=Path(out);rr=seed_average(rows);datasets=[d for d in ('M1','M2','KITTI') if any(r['dataset']==d for r in rr)]
    fig,axes=plt.subplots(1,len(datasets),figsize=(5*len(datasets),3.8),squeeze=False,layout='constrained')
    sources=[]
    for ax,ds in zip(axes[0],datasets):
        cr=[r for r in rr if r['dataset']==ds and r['method_id']=='C_ruleM_full']
        ys=[aggregate(ds,[r for r in cr if int(r['K'])==k]) for k in range(1,137)]
        ax.plot(range(1,137),ys,color='#245A81',lw=1.6)
        kk=[*BUDGETS,136];ax.scatter(kk,[ys[k-1] for k in kk],color='#245A81',s=20,zorder=3)
        ax.set(xlabel='Comparisons K',ylabel='D1-all (%)' if ds=='KITTI' else 'bad3 (%)',title=ds,xlim=(1,136))
        ax.set_xticks([1,32,64,96,136]);ax.grid(axis='y',color='#DDE1E5',lw=.6)
        ax.spines[['top','right']].set_visible(False)
        sources.extend({'dataset':ds,'K':k,'error_pct':y} for k,y in enumerate(ys,1))
    if source_label:fig.suptitle(source_label,fontsize=11,color='#8B3C21')
    fig.savefig(out/'length_curves.png',dpi=180);fig.savefig(out/'length_curves.pdf');plt.close(fig)
    save_csv(out/'length_curves_source.csv',sources)
    if 'M1' in datasets:
        groups=defaultdict(dict)
        for r in rr:
            if r['dataset']=='M1' and int(r['K']) in (64,96) and r['method_id'] in ('C_ruleM_full','D_ruleM_diag'):
                groups[(r['family_id'],int(r['K']))].setdefault(r['method_id'],[]).append(float(r['metric_bad3_pct']))
        fams=sorted({f for f,k in groups},key=lambda f:int(f));fig,ax=plt.subplots(figsize=(9,4),layout='constrained');src=[]
        for k,shift,color,hatch in ((64,-.18,'#245A81',''),(96,.18,'#C28729','//')):
            values=[np.mean(groups[(f,k)]['C_ruleM_full'])-np.mean(groups[(f,k)]['D_ruleM_diag']) for f in fams]
            ax.bar(np.arange(len(fams))+shift,values,width=.34,color=color,hatch=hatch,label=f'K={k}')
            src.extend({'family_id':f,'K':k,'C_minus_D_pp':float(v)} for f,v in zip(fams,values))
        ax.axhline(0,color='#333333',lw=.8);ax.set_xticks(range(len(fams)),fams)
        ax.set(xlabel='M1 held-out family',ylabel='C minus D bad3 (pp)',title='M1 covariance ablation; negative favors full covariance')
        ax.legend(frameon=False);ax.spines[['top','right']].set_visible(False)
        if source_label:fig.suptitle(source_label,fontsize=11,color='#8B3C21')
        fig.savefig(out/'m1_covariance_family.png',dpi=180);fig.savefig(out/'m1_covariance_family.pdf');plt.close(fig)
        save_csv(out/'m1_covariance_family_source.csv',src)
    write_json(out/'figure_sources.json',{'source':'same artifact-validated per-scene CSV as Tables 1–4',
               'length_curves':'all 136 discrete K; straight segments; no smoothing or interpolation',
               'family_plot':'within-family scene means; C minus D; K64/K96'})
