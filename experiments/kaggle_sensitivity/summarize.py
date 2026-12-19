"""Aggregate only verified full shards and generate supplementary tables and figures."""
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
SPEC=json.loads((HERE/'sensitivity_protocol.json').read_text())
CONFIGS=SPEC['configurations']
BUILD=json.loads((HERE/'build.json').read_text())
STATE=json.loads((HERE/'queue_state.json').read_text())
assert STATE['payload_sha256']==BUILD['payload_sha256']
out=HERE/'summary'
out.mkdir(exist_ok=True)
chunks=[]; train=[]
for j in BUILD['jobs']:
    if j['mode']!='formal': continue
    assert STATE['jobs'][j['slug']]['status']=='VERIFIED'
    p=HERE/'remote'/j['slug']/'sensitivity_results'
    chunks.append(pd.read_csv(p/'per_scene_metrics.csv'))
    rec=json.loads((p/'selection.json').read_text())
    train.extend(dict(dataset=j['dataset'],fold=j['fold'],configuration=c,**data)
                 for c,data in rec['diagnostics'].items())
raw=pd.concat(chunks,ignore_index=True)
assert len(raw)==228*29*7
assert not raw.duplicated(['dataset','scene_id','configuration','K']).any()
assert raw.groupby(['dataset','scene_id']).eval_support_sha256.nunique().eq(1).all()
raw.to_csv(out/'per_scene.csv',index=False)
dftrain=pd.DataFrame(train)
dftrain.to_csv(out/'training.csv',index=False)
records=[]
for ds,count,fields in [('M1',12,['metric_bad3_pct','metric_epe_px']),
                        ('M2',13,['metric_bad3_pct','metric_epe_px']),('KITTI',200,['D1-all'])]:
    all_ds=raw.loc[raw.dataset==ds]
    rng=np.random.default_rng(SPEC['bootstrap_seed'])
    ids=rng.integers(0,count,size=(SPEC['bootstrap_trials'],count))
    for metric in fields:
        for k in SPEC['budgets']:
            sub=all_ds.loc[all_ds.K==k]
            def units(name):
                g=sub.loc[sub.configuration==name]
                if ds=='KITTI': return g.set_index('scene_id')[['error_pixels','valid_pixels']].sort_index()
                unit='family_id' if ds=='M1' else 'scene_id'
                return g.groupby(unit)[[metric]].mean().sort_index()
            def reduce(a):
                return 100*a[...,0].sum(-1)/a[...,1].sum(-1) if ds=='KITTI' else a[...,0].mean(-1)
            default=units('Default')
            assert len(default)==count
            b=default.to_numpy()
            for name in CONFIGS:
                g=units(name);assert g.index.equals(default.index)
                a=g.to_numpy(); value=float(reduce(a));diff=value-float(reduce(b))
                lo=hi=np.nan
                if k in (16,48,96):
                    lo,hi=np.quantile(reduce(a[ids])-reduce(b[ids]),[.025,.975])
                records.append((ds,metric,k,name,value,diff,lo,hi))
tab=pd.DataFrame(records,columns=['dataset','metric','K','configuration','error','delta_from_default','ci95_low','ci95_high'])
tab.to_csv(out/'aggregate.csv',index=False)
groups=[
 ('S1_samples',['N128','N256','Default','N1024','N2048'],[128,256,512,1024,2048],'Initial anchors per pair'),
 ('S2_local_offsets',['L1','Default','L2'],None,'Number of comparisons'),
 ('S3_local_weights',['W1','Default','W2'],None,'Number of comparisons'),
 ('S4a_far_start',['F1','Default','F2'],None,'Number of comparisons'),
 ('S4b_far_bins',['F3','Default','F4'],None,'Number of comparisons'),
 ('S5_reference',['R16','R32','R48','Default','R96','R136'],[16,32,48,64,96,136],'Reference length'),
 ('S6_lambda',[f'Lambda_{i/10:.1f}' for i in range(11)],np.arange(11)/10,'Fixed fusion weight')]
colors=['#174D85','#A34D38','#51764E']
def export(fig,name):
    fig.savefig(out/f'{name}.pdf');fig.savefig(out/f'{name}.png',dpi=350);plt.close(fig)
for name,configs,x,xlabel in groups:
    for panels,suffix in [([('M1','metric_bad3_pct'),('M2','metric_bad3_pct'),('KITTI','D1-all')],''),
                          ([('M1','metric_epe_px'),('M2','metric_epe_px')],'_epe')]:
        fig,axes=plt.subplots(1,len(panels),figsize=(3.3*len(panels),3.0),layout='constrained')
        for i,(ds,metric) in enumerate(panels):
            ax=axes[i];t=tab.loc[(tab.dataset==ds)&(tab.metric==metric)]
            ax.set(title=ds,xlabel=xlabel,ylabel={'metric_bad3_pct':'Bad3 (%)','metric_epe_px':'EPE (px)','D1-all':'D1-all (%)'}[metric])
            ax.spines[['right','top']].set_visible(False)
            if x is None:
                for cfg,col in zip(configs,colors):
                    q=t.loc[t.configuration==cfg]
                    ax.plot(q.K,q.error,'o-',ms=3,label=cfg,color=col)
            else:
                for k,col in zip((16,48,96),colors):
                    q=t.loc[t.K==k].set_index('configuration')
                    ax.plot(x,q.loc[configs,'error'],'o-',ms=3,label=f'K={k}',color=col)
                    if name=='S6_lambda': ax.axhline(q.loc['Default','error'],ls='--',color=col,lw=1)
                if name=='S1_samples':
                    ax.set_xscale('log',base=2);ax.set_xticks(x,labels=x)
            if i==0: ax.legend(frameon=False,fontsize=7)
        export(fig,name+suffix)
for name,configs,x,y,ylabel in [
    ('S1_training_time',groups[0][1],groups[0][2],'attributable_training_seconds','Fit time excluding shared cache (s)'),
    ('S5_rule_m',groups[5][1],groups[5][2],'adaptive_lambda','Adaptive fusion weight')]:
    fig,ax=plt.subplots(figsize=(4.8,3.1),layout='constrained')
    for ds,col in zip(('M1','M2','KITTI'),colors):
        t=dftrain.loc[dftrain.dataset==ds].groupby('configuration')[y].mean()
        ax.plot(x,t.loc[configs],'o-',ms=3,label=ds,color=col)
    if name=='S1_training_time':
        ax.set_xscale('log',base=2);ax.set_xticks(x,labels=x)
    ax.set(xlabel='Initial anchors per pair' if name=='S1_training_time' else 'Reference length',ylabel=ylabel);ax.legend(frameon=False)
    export(fig,name)
print('Verified and summarized',len(raw),'records')
