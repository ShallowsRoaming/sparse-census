"""Whole-budget-curve reanalysis, with explicit weighting sensitivity."""
from pathlib import Path
from itertools import combinations
import json,hashlib
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent;SOURCE=ROOT/'analysis';OUT=ROOT/'curve_analysis';OUT.mkdir(exist_ok=True)
METHODS=['C0','MHUB','EPH','FH','WTA01'];DATASETS=['M1','M2','KITTI'];K=np.array([8,16,24,32,48,64,96])
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def weights(x):
 dx=np.diff(x);w=np.zeros(len(x));w[:-1]+=dx/2;w[1:]+=dx/2;return w/(x[-1]-x[0])
WEIGHTS={'linear_K':weights(K),'log_K':weights(np.log(K)),'equal_measured_budgets':np.ones(7)/7}
def save(name,x):pd.DataFrame(x).to_csv(OUT/name,index=False,encoding='utf-8-sig')
def main():
 df=pd.read_csv(SOURCE/'per_scene_metrics.csv');agg=pd.read_csv(SOURCE/'aggregate_metrics.csv');results=[];cis=[];ratios=[];profiles=[];dominance=[]
 for ds in DATASETS:
  a=agg[agg.dataset.eq(ds)].pivot(index='K',columns='method',values='error_pct').loc[K,METHODS]
  rank=a.rank(axis=1,method='average');ratio=a.div(a.min(axis=1),axis=0)
  for k in K:
   for m in METHODS:ratios.append(dict(dataset=ds,K=k,method=m,error_pct=a.loc[k,m],rank=rank.loc[k,m],ratio_to_best=ratio.loc[k,m],relative_regret_pct=100*(ratio.loc[k,m]-1)))
  for scheme,w in WEIGHTS.items():
   values=w@a.to_numpy();r=pd.Series(values,index=METHODS).rank()
   for i,m in enumerate(METHODS):results.append(dict(dataset=ds,scheme=scheme,method=m,integrated_error_pct=values[i],dataset_rank=r[m],excess_over_best_relative_pct=100*(values[i]/values.min()-1),mean_budget_rank=rank[m].mean(),best_budget_count=int(a[m].eq(a.min(axis=1)).sum())))
  for m1,m2 in combinations(METHODS,2):
   delta=a[m1]-a[m2];dominance.append(dict(dataset=ds,method_a=m1,method_b=m2,a_better=int((delta<0).sum()),equal=int((delta==0).sum()),b_better=int((delta>0).sum()),a_dominates=bool((delta<=0).all() and (delta<0).any()),b_dominates=bool((delta>=0).all() and (delta>0).any())))
  # Resample each unit's entire seven-budget curve together, retaining paired methods.
  sub=df[df.dataset.eq(ds)];rng=np.random.default_rng(20261105+DATASETS.index(ds))
  if ds=='M1':
   unit=sub.groupby(['family_id','K','method_id']).metric_bad3_pct.mean().unstack(['K','method_id']);units=unit.index
  elif ds=='M2':
   unit=sub.pivot(index='scene_id',columns=['K','method_id'],values='metric_bad3_pct');units=unit.index
  else:
   unit=sub.pivot(index='scene_id',columns=['K','method_id'],values='error_pixels');units=unit.index
  n=len(units);idx=rng.integers(0,n,(10000,n));counts=np.zeros((10000,n),np.float64)
  for i in range(10000):counts[i]=np.bincount(idx[i],minlength=n)
  boots={}
  for m in METHODS:
   z=unit.loc[:,[(k,m) for k in K]].to_numpy()
   if ds=='KITTI':
    nv=sub[sub.K.eq(8)&sub.method_id.eq('C0')].set_index('scene_id').loc[units,'valid_pixels'].to_numpy();boots[m]=100*(counts@z)/(counts@nv)[:,None]
    point=100*z.sum(0)/nv.sum()
   else:boots[m]=(counts@z)/n;point=z.mean(0)
   assert np.allclose(point,a[m],atol=1e-10,rtol=0)
  for scheme,w in WEIGHTS.items():
   for m1,m2 in combinations(METHODS,2):
    b=(boots[m1]-boots[m2])@w;lo,hi=np.quantile(b,[.025,.975]);delta=float((a[m1]-a[m2]).to_numpy()@w)
    # An independent trapezoid calculation verifies linear/log weights.
    if scheme!='equal_measured_budgets':
     axis=K if scheme=='linear_K' else np.log(K);ref=np.trapz((a[m1]-a[m2]).to_numpy(),axis)/(axis[-1]-axis[0]);assert abs(ref-delta)<1e-10
    cis.append(dict(dataset=ds,scheme=scheme,method_a=m1,method_b=m2,a_minus_b_pp=delta,ci95_low_pp=lo,ci95_high_pp=hi,bootstrap_units=n,repetitions=10000))
 curve=pd.DataFrame(results);points=pd.DataFrame(ratios)
 save('integrated_curve_scores.csv',results);save('paired_curve_bootstrap.csv',cis);save('pointwise_ranks_and_regret.csv',points);save('budget_dominance.csv',dominance)
 globalrows=[]
 for scheme,g in curve.groupby('scheme'):
  for m,gg in g.groupby('method'):globalrows.append(dict(scheme=scheme,method=m,mean_dataset_AUC_rank=gg.dataset_rank.mean(),mean_relative_AUC_excess_pct=gg.excess_over_best_relative_pct.mean()))
 save('cross_dataset_weighting_sensitivity.csv',globalrows)
 overall=[]
 for m,g in points.groupby('method'):
  overall.append(dict(method=m,mean_rank=g['rank'].mean(),wins=int(g['rank'].eq(1).sum()),within_1pct_best_count=int(g.ratio_to_best.le(1.01).sum()),within_1pct_best_fraction=g.ratio_to_best.le(1.01).mean(),worst_relative_regret_pct=g.relative_regret_pct.max()))
 save('cross_dataset_budget_summary.csv',overall)
 # Exact staircase performance profile, equal datasets and equal measured budgets.
 thresholds=np.unique(np.r_[1.,points.ratio_to_best.to_numpy(),1.13])
 for m,g in points.groupby('method'):
  for t in thresholds:profiles.append(dict(method=m,tau=t,fraction_within_tau=g.ratio_to_best.le(t+1e-14).mean()))
 save('performance_profiles.csv',profiles);save('budget_weights.csv',[dict(scheme=s,K=k,weight=w[i]) for s,w in WEIGHTS.items() for i,k in enumerate(K)])
 write_report(curve,pd.DataFrame(overall),pd.DataFrame(globalrows),pd.DataFrame(cis));figure(pd.DataFrame(profiles))
 manifest={'status':'WHOLE_CURVE_REANALYSIS_VERIFIED','scope':'secondary reanalysis of all seven originally evaluated budgets, K8-K96; preserves original K64 primary protocol','methods':METHODS,'budget_weights':{s:w.tolist() for s,w in WEIGHTS.items()},'bootstrap':'10000 paired family/scene resamples, whole budget curves together; KITTI re-pools pixels at every budget; fixed fits and no global independence test','cross_dataset_policy':'equal datasets; no pooled bad3/D1 rates; ranks/profiles descriptive; the 21 dataset-budget settings are dependent','sources':{str(p.relative_to(ROOT)):sha(p) for p in [SOURCE/'per_scene_metrics.csv',SOURCE/'aggregate_metrics.csv']},'script_sha256':sha(__file__),'output_hashes':{p.name:sha(p) for p in OUT.iterdir() if p.is_file() and p.name!='MANIFEST.json'}}
 (OUT/'MANIFEST.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8');print(pd.DataFrame(overall).to_string(index=False));print(curve[curve.scheme.eq('linear_K')].pivot(index='method',columns='dataset',values='integrated_error_pct').to_string())
def write_report(curve,overall,glob,cis):
 lines=['# 完整预算曲线的综合评价','','## 文献依据与评价选择','','- [Nachtegael et al., PLOS ONE 2023, AULC methods](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0292356)：用梯形积分概括完整曲线，再比较各数据集上的曲线分数。本文横轴是比较数 K、纵轴是误差，因此积分越低越好。','- [Liu et al., PMLR 2020, Section 3](https://proceedings.mlr.press/v123/liu20a/liu20a.pdf)：AutoDL 用曲线面积评价 anytime 表现，并通过对数横轴强调早期预算。这里借鉴预算权重的思想，不把位数解释为训练时间。','- [Demšar, JMLR 2006](https://jmlr.org/papers/v7/demsar06a.html)：跨数据集使用排名，并要求推断考虑独立数据集单位。我们的七个预算相互依赖，M1/M2 共享训练来源，故 21 个设置的平均排名仅作描述。','- [Dolan and Moré, Mathematical Programming 2002](https://arxiv.org/abs/cs/0102001)：性能剖面用相对于每个问题最佳方法的比值衡量覆盖率。这里将“问题”适配为数据集×预算，指标是误差而非运行时间。','','## 推荐的组合','','主展示保留三条数据集面板中的全部五条曲线；用 K8–96 的归一化线性误差曲线面积作幅度摘要，并对整条曲线进行配对 bootstrap。辅助报告平均排名和性能剖面。用对数横轴面积、七预算等权均值检查排序是否依赖预算权重。各规则同时呈现，不选择最有利于某个目标的汇总方式。','','线性摘要： A = Σ_i (K[i+1]−K[i])·(e[i]+e[i+1])/2 ÷ (96−8)。它等于对已画出的分段直线积分，不声称计算了未评估整数 K 的真实误差。对数摘要将 K 换成 log K；七点等权均值则只给七个观测预算相同权重。','','## 线性面积结果','','以下为面积除以横轴跨度后的平均误差，单位 %；保持各数据集原有场景/家族/像素汇总。','','| 方法 | M1 | M2 | KITTI |','|---|---:|---:|---:|']
 for m in METHODS:
  g=curve[curve.scheme.eq('linear_K')&curve.method.eq(m)].set_index('dataset')
  lines.append('| '+m+' | '+' | '.join(f'{g.loc[d,"integrated_error_pct"]:.4f}' for d in DATASETS)+' |')
 lines+=['','M1、M2 的整条线性曲线面积以 MHUB 最低；KITTI 以 WTA01 最低。C0 三个数据集均排第二。','','## 综合稳定性','','每个数据集、每个测量预算等权。接近最佳使用相对误差比值阈值 1.01，属于描述性参考阈值；完整性能剖面展示所有阈值。','','| 方法 | 平均排名 ↓ | 最优设置数 /21 | 距最佳相对误差≤1% 的设置数 /21 | 最差相对遗憾 (%) ↓ |','|---|---:|---:|---:|---:|']
 for m in METHODS:
  r=overall[overall.method.eq(m)].iloc[0];lines.append(f'| {m} | {r.mean_rank:.3f} | {int(r.wins)} | {int(r.within_1pct_best_count)} | {r.worst_relative_regret_pct:.3f} |')
 lines+=['','C0 的平均排名最优，并在 17/21 个设置中距最佳误差不超过相对 1%；MHUB 获得最多的点位第一；WTA01 的最差相对遗憾最小。因此“最综合”需要具体指定是典型排名、最佳频次，还是最差情形保障。','','## 权重敏感性','','| 汇总准则 | 最佳方法 |','|---|---|','| 七预算×三数据集等权平均排名 | C0 |','| 每数据集线性面积排名，再平均 | C0 与 MHUB 并列 |','| 每数据集对数面积排名，再平均 | MHUB 与 WTA01 并列 |','| 线性面积相对各数据集最佳的超额，再对数据集等权 | C0 |','| 对数面积相对最佳的超额，再对数据集等权 | WTA01 |','| 七点均值相对最佳的超额，再对数据集等权 | WTA01 |','','综合结论：C0 在跨数据集与预算的平均排名和线性面积相对损失上最均衡；MHUB 在 Middlebury 的整条曲线上更好；WTA01 在 KITTI、偏重小预算及最差相对遗憾标准下更有优势。全曲线证据支持这三个目标之间的互补关系，不能将某一个汇总分数的第一解释成所有需求下的最优。','','C0 在三个数据集、全部七个预算上均严格优于 EPH 和 FH；这两个目标相对 C0 被逐点支配。','','## 整曲线配对不确定性','','对每个原家族/场景的完整七预算向量一起重采样，保留预算间相关性；KITTI 每次重算像素池化。以下为线性面积 C0−其他方法的差值与 95% percentile 区间，单位 pp。','','| 数据集 | 比较 | 差值 | 95% 区间 |','|---|---|---:|---|']
 for r in cis[cis.scheme.eq('linear_K')&cis.method_a.eq('C0')].itertuples():lines.append(f'| {r.dataset} | C0−{r.method_b} | {r.a_minus_b_pp:+.4f} | [{r.ci95_low_pp:+.4f}, {r.ci95_high_pp:+.4f}] |')
 lines+=['','本文件是读取结果后的完整曲线补充分析，原冻结协议中的 K64 主比较仍保留。英文小节目前仍是此前的草稿，应在整篇修订时用这里的全曲线解释替换其叙事重点。']
 (OUT/'整条曲线评价与结论.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
def figure(profile):
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 colors={'C0':'#245A81','MHUB':'#B17E19','EPH':'#C65A28','FH':'#667C36','WTA01':'#B25283'};styles=['-','--','-.',':','-'];marks=['o','s','^','D','v']
 fig,ax=plt.subplots(figsize=(7,3.8),layout='constrained')
 for m,s,mk in zip(METHODS,styles,marks):
  g=profile[profile.method.eq(m)];ax.step(100*(g.tau-1),100*g.fraction_within_tau,where='post',color=colors[m],ls=s,label=m,lw=1.6)
 ax.set(xlabel='Allowed excess over best error (%)',ylabel='Dataset-budget settings covered (%)',xlim=(0,6),ylim=(0,102),yticks=[0,25,50,75,100]);ax.grid(alpha=.2);ax.spines[['top','right']].set_visible(False);ax.legend(frameon=False,ncol=3)
 for ext in ['png','pdf']:fig.savefig(OUT/('error_performance_profiles.'+ext),dpi=200)
 plt.close(fig)
if __name__=='__main__':main()
