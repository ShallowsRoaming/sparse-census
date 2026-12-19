"""Reproducible frozen objective-study aggregation; no fitting or selection."""
from pathlib import Path
import json,hashlib,itertools
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'analysis';OUT.mkdir(exist_ok=True)
METHODS=['C0','MHUB','EPH','FH','WTA01'];DS=['M1','M2','KITTI'];KS=[8,16,24,32,48,64,96]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def csv(name,rows):
 d=rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows)
 d.to_csv(OUT/name,index=False,encoding='utf-8-sig');return d
def aggregate(ds,g,metric='error'):
 if ds=='KITTI':return 100*g.error_pixels.sum()/g.valid_pixels.sum()
 field='metric_epe_px' if metric=='epe' else 'metric_bad3_pct'
 if ds=='M1':return g.groupby('family_id')[field].mean().mean()
 return g[field].mean()
def main():
 state=read(ROOT/'dispatch_state.json');assert state['status']=='ALL_VERIFIED_COMPLETE'
 tables=[];cross=[];paths=[];diagnostics=[];steps=[];audit=[]
 for slug,j in state['jobs'].items():
  p=Path(j['certificate']);c=read(p);d=p.parent
  assert c['status']=='OBJECTIVE_SHARD_COMPLETE' and sha(d/'per_scene_metrics.csv')==c['metrics_sha256']
  assert sha(d/'selection_certificate.json')==c['selection_certificate_sha256']
  sc=read(d/'selection_certificate.json');assert sha(d/'paths.json')==sc['paths_file_sha256']
  t=pd.read_csv(d/'per_scene_metrics.csv');assert len(t)==c['rows'] and t.status.eq('ok').all();tables.append(t)
  assert t.study_identity.eq(c['study_identity']).all()
  pp=read(d/'paths.json')
  for method,x in pp.items():
   assert len(x['path'])==96 and len(set(x['path']))==96
   assert x['path_sha256']==sc['path_sha256s'][method]
   for row in x['trace']:
    steps.append(dict(dataset=c['dataset'],fold=str(c['fold']),method=method,**{k:v for k,v in row.items() if k!='cross'}))
    if 'cross' in row:cross.append(dict(dataset=c['dataset'],fold=str(c['fold']),method=method,K=row['K'],**row['cross']))
   for k in KS:
    assert set(t[t.method_id.eq(method)&t.K.eq(k)].scene_id)==set(t.scene_id)
    # Masks are sorted int16 arrays under the original protocol array_hash.
    from paper_unified.protocol import array_hash,digest
    assert digest(x['path'])==x['path_sha256']
    assert t[t.method_id.eq(method)&t.K.eq(k)].mask_sha256.eq(array_hash(np.array(sorted(x['path'][:k]),np.int16))).all()
  for a,b in itertools.combinations(METHODS,2):
   aa=set(pp[a]['path'][:64]);bb=set(pp[b]['path'][:64]);intersection=len(aa&bb)
   paths.append(dict(dataset=c['dataset'],fold=str(c['fold']),method_a=a,method_b=b,K=64,intersection=intersection,jaccard=intersection/len(aa|bb),same_step_rate=float(np.mean(np.array(pp[a]['path'][:64])==pp[b]['path'][:64]))))
  for ep in (d/'evaluation').glob('*.json'):
   e=read(ep);assert e['study_identity']==c['study_identity'] and e['C0_K64_full_image_hash_verified']
   scene=ep.stem;fam=str(t[t.scene_id.eq(scene)].family_id.iloc[0])
   assert len(e['rows'])==35
   for rr in e['rows']:
    original=t[t.scene_id.eq(scene)&t.method_id.eq(rr['method_id'])&t.K.eq(rr['K'])].iloc[0]
    for key in ('error_pixels','valid_pixels','mask_sha256','prediction_sha256'):
     if key.endswith('pixels'):assert int(original[key])==int(rr[key])
     else:assert original[key]==rr[key]
   assert len({r['anchors'] for r in e['matched_heldout_anchor_diagnostic'].values()})==1
   for method,r in e['matched_heldout_anchor_diagnostic'].items():diagnostics.append(dict(dataset=c['dataset'],fold=str(c['fold']),scene_id=scene,family_id=fam,method=method,**r))
  audit.append(dict(slug=slug,dataset=c['dataset'],fold=str(c['fold']),scenes=c['scenes'],rows=c['rows'],new_predictions=c['new_predictions'],reused_C0=c['reused_C0'],metrics_sha256=c['metrics_sha256']))
 df=pd.concat(tables,ignore_index=True);assert len(df)==7980
 assert not df.duplicated(['dataset','scene_id','method_id','K']).any()
 assert df.groupby('dataset').scene_id.nunique().to_dict()=={'KITTI':200,'M1':15,'M2':13}
 assert df.groupby(['dataset','scene_id']).valid_pixels.nunique().eq(1).all()
 assert df.groupby(['dataset','scene_id']).eval_support_sha256.nunique().eq(1).all()
 # Counts versus reported per-scene bad3 are independent arithmetic checks.
 mb=df[df.dataset.ne('KITTI')];assert np.allclose(100*mb.error_pixels/mb.valid_pixels,mb.metric_bad3_pct,rtol=0,atol=1e-10)
 old=pd.read_csv(ROOT.parent/'paper_results_20261103/official_kitti/merged/per_scene_metrics_official_png.csv',low_memory=False)
 old=old[old.method_id.eq('C_ruleM_full')&old.K.isin(KS)]
 now=df[df.method_id.eq('C0')].merge(old,on=['dataset','scene_id','K'],suffixes=('_new','_old'),validate='one_to_one')
 assert len(now)==1596
 for field in ['error_pixels','valid_pixels','prediction_sha256','mask_sha256']:
  assert now[field+'_new'].equals(now[field+'_old'])
 csv('per_scene_metrics.csv',df);csv('shard_audit.csv',audit);cross=csv('training_cross_objectives.csv',cross);csv('mask_overlap_K64.csv',paths);csv('selection_steps.csv',steps)
 summary=[]
 for (ds,k,method),g in df.groupby(['dataset','K','method_id']):
  summary.append(dict(dataset=ds,K=k,method=method,error_pct=aggregate(ds,g),epe_px=aggregate(ds,g,'epe') if ds!='KITTI' else np.nan,scenes=g.scene_id.nunique(),units=g.family_id.nunique() if ds=='M1' else g.scene_id.nunique(),valid_pixels=g.valid_pixels.sum()))
 summary=csv('aggregate_metrics.csv',summary);csv('table_K64.csv',summary[summary.K.eq(64)])
 # Reuse paired bootstrap indices within each dataset, deterministic analysis seed.
 comparisons=[('WTA01','C0','primary'),('MHUB','EPH','explanatory'),('FH','WTA01','explanatory'),('MHUB','C0','secondary'),('EPH','C0','secondary'),('FH','C0','secondary')]
 stats=[];rng=np.random.default_rng(20261104)
 for ds in DS:
  base=df[df.dataset.eq(ds)];units=sorted(base.family_id.unique()) if ds=='M1' else sorted(base.scene_id.unique());idx=rng.integers(0,len(units),(10000,len(units)))
  for k in KS:
   for a,b,role in comparisons:
    pivot=base[base.K.eq(k)].pivot(index=['scene_id','family_id'],columns='method_id',values=['error_pixels','valid_pixels','metric_bad3_pct','metric_epe_px'])
    for metric in (['error'] if ds=='KITTI' else ['error','epe']):
     if ds=='KITTI':
      x=pivot['error_pixels'][a].to_numpy();y=pivot['error_pixels'][b].to_numpy();n=pivot['valid_pixels'][a].to_numpy();delta=100*(x.sum()-y.sum())/n.sum();boots=100*(x[idx]-y[idx]).sum(1)/n[idx].sum(1);u=100*(x-y)/n
     else:
      field='metric_bad3_pct' if metric=='error' else 'metric_epe_px';v=pivot[field][a]-pivot[field][b]
      if ds=='M1':v=v.groupby(level='family_id').mean().reindex(units)
      else:v=v.reset_index('family_id',drop=True).reindex(units)
      u=v.to_numpy();delta=u.mean();boots=u[idx].mean(1)
     lo,hi=np.quantile(boots,[.025,.975]);stats.append(dict(dataset=ds,K=k,comparison=a+'_minus_'+b,role=role,metric=metric,unit='pp' if metric=='error' else 'px',difference=delta,ci95_low=lo,ci95_high=hi,wins=int((u<0).sum()),ties=int((u==0).sum()),losses=int((u>0).sum()),units=len(units),bootstrap_repetitions=10000))
 stats=csv('paired_bootstrap.csv',stats)
 cross['MHUB_over_gamma']=cross.MHUB/.01;cross['EPH_over_gamma']=cross.EPH/.01
 assert (cross.pair_error<=cross.C0+1e-9).all() and (cross.pair_error<=cross.EPH_over_gamma+1e-9).all() and (cross.EPH<=cross.MHUB+1e-9).all()
 csv('training_cross_objectives.csv',cross)
 csv('training_cross_K64_split_means.csv',cross[cross.K.eq(64)].groupby(['dataset','method'],as_index=False)[['C0','MHUB','EPH','pair_error','FH','WTA01','bound_slack']].mean())
 own=[]
 for method in METHODS[1:]:
  v=cross[cross.K.eq(64)].pivot(index=['dataset','fold'],columns='method',values=method)
  for (ds,fold),r in v.iterrows():own.append(dict(dataset=ds,fold=fold,method=method,own_objective=r[method],C0_same_objective=r.C0,difference=r[method]-r.C0))
 csv('own_objective_improvement_K64.csv',own)
 diag=csv('heldout_anchor_per_scene_K64.csv',diagnostics)
 if len(diag):
  assert len(diag)==228*5,'Download all scene audit JSON before reporting matched gaps'
  # Each split compares identical training/heldout anchor weighting; no whole-image substitution.
  gap=[]
  for (ds,fold,method),g in diag.groupby(['dataset','fold','method']):
   cr=cross[cross.dataset.eq(ds)&cross.fold.astype(str).eq(str(fold))&cross.method.eq(method)&cross.K.eq(64)].iloc[0]
   held=g.errors.sum()/g.anchors.sum();gap.append(dict(dataset=ds,fold=fold,method=method,train_anchors=int(cr.N),heldout_anchors=g.anchors.sum(),training_error_pct=100*cr.WTA01,heldout_error_pct=100*held,gap_pp=100*(held-cr.WTA01)))
  gap=csv('matched_anchor_gap_K64.csv',gap)
  csv('matched_anchor_gap_K64_split_means.csv',gap.groupby(['dataset','method'],as_index=False)[['training_error_pct','heldout_error_pct','gap_pp']].mean())
 make_figures(summary,stats)
 report(summary,stats,cross,diag)
 manuscript_snippet(summary,stats)
 manifest={'status':'AGGREGATION_VERIFIED','rows':len(df),'shards':18,'new_predictions':sum(x['new_predictions'] for x in audit),'reused_C0':sum(x['reused_C0'] for x in audit),'source_payload_sha256':state['payload_sha256'],'bootstrap_seed':20261104,'bootstrap_repetitions':10000,'bootstrap_interpretation':'paired pointwise descriptive percentile intervals; fixed fitted paths; no simultaneous correction or refitting','source_manifest':audit,'analysis_script_sha256':sha(__file__),'outputs':{p.name:sha(p) for p in OUT.iterdir() if p.is_file() and p.name!='ANALYSIS_MANIFEST.json'}}
 (OUT/'ANALYSIS_MANIFEST.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8');print(summary[summary.K.eq(64)].to_string(index=False));print(stats[stats.K.eq(64)&stats.metric.eq('error')&stats.role.eq('primary')].to_string(index=False))
def make_figures(summary,stats):
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
 colors={'C0':'#245A81','MHUB':'#B17E19','EPH':'#C65A28','FH':'#667C36','WTA01':'#B25283'};markers=['o','s','^','D','v'];styles=['-','--','-.',':','-']
 fig,axes=plt.subplots(1,3,figsize=(11.5,3.6),layout='constrained')
 for ax,ds in zip(axes,DS):
  for m,mk,ls in zip(METHODS,markers,styles):
   g=summary[summary.dataset.eq(ds)&summary.method.eq(m)].sort_values('K');ax.plot(g.K,g.error_pct,label=m,color=colors[m],marker=mk,ls=ls,lw=1.5,ms=4)
  ax.set(title=ds,xlabel='Comparisons K',ylabel='D1-all (%)' if ds=='KITTI' else 'bad3 (%)',xticks=[8,32,64,96]);ax.grid(axis='y',alpha=.2);ax.axvline(64,color='#888888',lw=.6,zorder=0)
 axes[0].legend(frameon=False,ncol=2,fontsize=9)
 for ext in ['png','pdf']:fig.savefig(OUT/('objective_budget_curves.'+ext),dpi=200)
 plt.close(fig)
 p=stats[stats.K.eq(64)&stats.metric.eq('error')&stats.comparison.isin(['WTA01_minus_C0','MHUB_minus_C0','EPH_minus_C0','FH_minus_C0'])]
 fig,axes=plt.subplots(1,3,figsize=(11.5,3.2),layout='constrained')
 labels=['WTA01','MHUB','EPH','FH']
 for ax,ds in zip(axes,DS):
  for i,m in enumerate(labels):
   r=p[p.dataset.eq(ds)&p.comparison.eq(m+'_minus_C0')].iloc[0];ax.errorbar(r.difference,i,xerr=[[r.difference-r.ci95_low],[r.ci95_high-r.difference]],fmt='o',color=colors[m],capsize=3)
  ax.axvline(0,color='#333333',lw=.9);ax.set(title=ds,xlabel='Error difference from C0 (pp)',yticks=range(4),yticklabels=labels);ax.invert_yaxis();ax.grid(axis='x',alpha=.15)
 for ext in ['png','pdf']:fig.savefig(OUT/('objective_K64_paired_intervals.'+ext),dpi=200)
 plt.close(fig)
def report(summary,stats,cross,diag):
 lines=['# 优化目标对照实验汇总','', '18 个拆分、7,980 条指标记录；K=64 为预设主分析。误差越低越好。','', '| 方法 | M1 bad3 (%) | M1 EPE (px) | M2 bad3 (%) | M2 EPE (px) | KITTI D1-all (%) |','|---|---:|---:|---:|---:|---:|']
 for m in METHODS:
  rr={ds:summary[summary.dataset.eq(ds)&summary.method.eq(m)&summary.K.eq(64)].iloc[0] for ds in DS}
  lines.append(f'| {m} | {rr["M1"].error_pct:.3f} | {rr["M1"].epe_px:.3f} | {rr["M2"].error_pct:.3f} | {rr["M2"].epe_px:.3f} | {rr["KITTI"].error_pct:.3f} |')
 lines+=['','## 配对比较','', '差值 = 前一方法减去后一方法；负值有利于前一方法。区间为 10,000 次配对 percentile bootstrap 的 95% 点态区间。','', '| 比较 | 数据集 | 差值 (pp) | 95% 区间 | 胜/平/负（独立汇总单位） |','|---|---|---:|---|---|']
 for r in stats[stats.K.eq(64)&stats.metric.eq('error')].itertuples():lines.append(f'| {r.comparison} | {r.dataset} | {r.difference:+.3f} | [{r.ci95_low:+.3f}, {r.ci95_high:+.3f}] | {r.wins}/{r.ties}/{r.losses} |')
 lines+=['','## 主要发现','','1. K64 时 WTA01−C0 为 M1 +0.227 pp、M2 +0.077 pp、KITTI +0.0006 pp；三个配对区间均跨过零。C0 在这一预算下具有竞争力，直接优化训练判错率没有给出更低的整图误差。区间跨零本身不构成等效性证明。','2. MHUB−EPH 分别为 −0.480、−0.308、−0.516 pp，三个点态配对区间均位于零以下。EPH 在原负样本集合上的 hinge 较低，正式整图结果却较差；经验目标更低与留出精度更高并不等同。','3. MHUB 相对 C0 在 M1/M2 上点估计略低（−0.105/−0.051 pp，区间跨零），在 KITTI 上高 0.069 pp。C0 的优势应按数据集和预算陈述。','4. WTA01 在 KITTI 的 K16/24/32/48 分别降低 0.269/0.084/0.229/0.076 pp，相应点态区间均低于零；K64 近乎相同，K96 则高 0.026 pp。短描述子是直接目标有价值的使用情形。','5. MHUB、EPH、FH、WTA01 在全部 18 个拆分上均低于 C0 在对应训练目标列上的值。WTA01 相对 C0 的训练错误率降低范围为 0.313–0.778 pp。目标优化有效，但训练改进的迁移取决于目标、数据集和预算。','','## 论文表述建议','','主结论可写为：“在固定候选库和贪心选择器下，优化目标的作用随位预算变化。预设 K64 下，基于 Cantelli 界的目标保持了与直接 WTA 优化相当的误差水平；矩 hinge 上界优于相同负样本上的经验 hinge。直接 WTA 优化在 KITTI 的较小位预算上具有优势。”其中“相当”是数值描述，正文应附配对区间。','','机制解释可讨论矩目标的归纳偏置与经验目标的迁移，但本轮对照同时包含损失形状、界松弛和完整视差竞争等因素，应围绕预设成对比较解释，避免归因成单一正则化机制。','','## 汇总与解释规则','','M1：先对同一家族的场景取均值，再对 12 个家族等权；M2：13 个场景等权；KITTI：200 个场景的官方判错像素数除以有效像素总数。Bootstrap 分别以家族、场景、场景为重采样单位；KITTI 每次重新计算像素池化比例。区间描述固定训练路径上的评估样本波动，交叉验证训练集合彼此重叠。','','C0 是原 Cantelli/Rule M 目标；MHUB 是矩 hinge 上界；EPH 是原负样本集合上的经验 hinge；FH 是完整合法视差、按指标容差分组的 hinge；WTA01 直接优化训练锚点的终端判错率。三种 hinge 的 gamma 均为预设 0.01。','','主要比较为 WTA01−C0；MHUB−EPH 和 FH−WTA01 为解释性比较，其余列作辅助对照。预算曲线是同一路径的七个预设前缀。三个面板使用各自纵轴范围，以显示各数据集内部的变化；跨数据集比较请读取数值。','','训练交叉目标保留在 training_cross_objectives.csv，只在同一目标列内比较。matched_anchor_gap_K64.csv 在每个拆分上采用相同锚点权重计算训练与留出误差差，区别于正式整图指标。','', '## 文件','','- aggregate_metrics.csv / table_K64.csv：正式汇总。','- paired_bootstrap.csv：全部预设预算的配对差与区间。','- objective_budget_curves.pdf：三数据集预算曲线。','- objective_K64_paired_intervals.pdf：K64 相对 C0 的配对区间。','- training_cross_objectives.csv：训练交叉目标评价。','- mask_overlap_K64.csv / selection_steps.csv：mask 重合与选择过程。','- per_scene_metrics.csv / shard_audit.csv / ANALYSIS_MANIFEST.json：逐场景指标与来源审计。']
 (OUT/'实验结果汇总.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
 gap=pd.read_csv(OUT/'matched_anchor_gap_K64_split_means.csv')
 lines=['','## 相同锚点口径下的训练与留出诊断','','下表先在每个拆分内按 eligible anchor 等权，再对该数据集的拆分取等权均值。它与上面的正式整图指标使用不同支持，仅用于比较训练—留出差距。','','| 数据集 | 方法 | 训练锚点错误率 (%) | 留出锚点错误率 (%) | 留出−训练 (pp) |','|---|---|---:|---:|---:|']
 for ds in DS:
  for m in ['C0','WTA01']:
   r=gap[gap.dataset.eq(ds)&gap.method.eq(m)].iloc[0]
   lines.append(f'| {ds} | {m} | {r.training_error_pct:.3f} | {r.heldout_error_pct:.3f} | {r.gap_pp:+.3f} |')
 lines+=['','WTA01 在三个数据集上都取得更低的训练锚点错误率和更大的训练—留出差距，留出锚点错误率也更高。这与直接拟合训练判错事件的迁移较弱相一致；具体机制仍需结合目标形状与预算解释。','','建议将新小节放在 Experiments 的描述子长度分析之后、消融解释之前。manuscript_objective_comparison.tex 是可插入的英文小节草稿，尚未合并到现有整篇论文。']
 with (OUT/'实验结果汇总.md').open('a',encoding='utf-8') as f:f.write('\n'.join(lines)+'\n')
def manuscript_snippet(summary,stats):
 lines=[r'\subsection{Selection-objective comparison}\label{sec:objectives}',
 'We compare the selection objective while retaining the 136 candidates, original training anchors, mining decisions, reference descriptor, and inference backend. All five methods use forward greedy selection and the same deterministic tie rules. C0 denotes the proposed Cantelli objective. MHUB minimizes a moment upper bound on the hinge loss, and EPH minimizes the empirical hinge on the same frozen negative pairs. FH uses all legal disparities and penalizes the difference between the minimum incorrect and correct costs, with correctness defined by the dataset error tolerance. WTA01 directly minimizes the training-anchor error of the winning disparity. All hinge objectives use a normalized margin and the fixed threshold $\\gamma=0.01$. The resulting paths extend to $K=96$; the primary comparison is WTA01 against C0 at $K=64$.',
 r'\begin{table}[t]\centering',r'\caption{Selection-objective comparison at $K=64$. M1 is family-equal, M2 is scene-equal, and KITTI pools valid-pixel counts using the official D1 scoring routine and PNG convention. Lower values are better.}\label{tab:objectives}',r'\begin{tabular}{lrrrrr}\toprule',r'Objective & M1 bad3 & M1 EPE & M2 bad3 & M2 EPE & KITTI D1-all\\',r' & (\%) & (px) & (\%) & (px) & (\%)\\\midrule']
 for m in METHODS:
  rr={ds:summary[summary.dataset.eq(ds)&summary.method.eq(m)&summary.K.eq(64)].iloc[0] for ds in DS}
  lines.append(f'{m} & {rr["M1"].error_pct:.3f} & {rr["M1"].epe_px:.3f} & {rr["M2"].error_pct:.3f} & {rr["M2"].epe_px:.3f} & {rr["KITTI"].error_pct:.3f} '+r'\\')
 lines += [r'\bottomrule\end{tabular}\end{table}',
 'At $K=64$, WTA01 changes the held-out error relative to C0 by $+0.227$ percentage points on M1 (paired 95\\% interval $[-0.302,0.743]$), $+0.077$ on M2 ($[-0.179,0.312]$), and $+0.0006$ on KITTI ($[-0.0217,0.0227]$). These intervals use 10,000 paired bootstrap resamples of families for M1 and scenes for M2 and KITTI, with KITTI pixel pooling recomputed in each resample. They describe evaluation-sample variation for the fixed fitted paths. C0 therefore remains competitive at the primary budget. All four alternative objectives attain lower values than C0 in their respective training-objective columns on all 18 splits; WTA01 reduces training-anchor error by $0.313$--$0.778$ percentage points. The training reduction transfers differently across datasets and budgets.',
 'The moment hinge objective MHUB yields lower held-out errors than EPH by $0.480$, $0.308$, and $0.516$ percentage points on M1, M2, and KITTI, respectively; all three paired pointwise intervals lie below zero. Thus, reducing the empirical hinge on the frozen negative pairs does not by itself improve the final disparity estimates. MHUB has slightly lower point estimates than C0 on M1 and M2, whereas C0 is lower on KITTI.',
 'The budget curves further distinguish the objectives. On KITTI, WTA01 improves over C0 by $0.269$, $0.084$, $0.229$, and $0.076$ percentage points at $K=16,24,32,48$, respectively, with the corresponding pointwise intervals below zero. Their errors are nearly identical at $K=64$, and C0 is lower by $0.026$ percentage points at $K=96$. Direct error optimization is therefore useful for shorter descriptors, while the moment-based objective remains effective at the primary budget.',
 r'\begin{figure}[t]\centering',r'\includegraphics[width=\linewidth]{objective_budget_curves.pdf}',r'\caption{Error versus the seven fixed descriptor budgets for five selection objectives. Lines connect evaluated prefixes of each frozen greedy path. The vertical reference marks the primary budget $K=64$. Panels use individual vertical scales.}\label{fig:objectives}',r'\end{figure}']
 (OUT/'manuscript_objective_comparison.tex').write_text('\n'.join(lines)+'\n',encoding='utf-8')
if __name__=='__main__':main()
