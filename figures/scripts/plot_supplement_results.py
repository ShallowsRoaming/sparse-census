from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
root=Path(__file__).resolve().parent
data=root/'data'; out=root/'source/figures'
plt.rcParams.update({'font.size':9,'axes.titlesize':10,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,'pdf.fonttype':42,'svg.fonttype':'none','savefig.dpi':300})
from figure_style import use_arial
use_arial()
blue='#2166ac'; orange='#bc5a18'; teal='#15817b'; purple='#8054a1'; gray='#727780'
D=['M1','M2','KITTI']; ks=[8,16,24,32,48,64,96]
def save(fig,name):
 for ext in ['pdf','png','svg']: fig.savefig(out/f'{name}.{ext}',bbox_inches='tight',pad_inches=.06)
 plt.close(fig)
def grid(ax): ax.grid(axis='y',color='#d9dde2',linewidth=.55);ax.set_axisbelow(True)
def ticks(ax):ax.set_xticks(ks);ax.set_xlabel('Number of comparisons $K$')
s=pd.read_csv(data/'sensitivity_aggregate.csv'); s=s[s.metric!='metric_epe_px']; print(s.metric.unique())
s=s[s.metric.str.contains('bad3|d1',case=False)]
rows=['N128','N256','N1024','N2048','L1','L2','W1','W2','F1','F2','F3','F4','R16','R32','R48','R96','R136']
labels=['128','256','1024','2048','±(1, 2, 3)','±(1, 3, 6)','(1, 1, 1)','(1, 0.5, 0.25)','[5–16], [17–32], [33–255]','[13–16], [17–32], [33–255]','[9–12], [13–24], [25–255]','[9–24], [25–48], [49–255]','16','32','48','96','136']
fig,axs=plt.subplots(1,3,figsize=(7.4,4.5),sharey=True,gridspec_kw={'wspace':.14})
lim=.85; norm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim)
for ax,ds in zip(axs,D):
 z=s[s.dataset==ds].pivot(index='configuration',columns='K',values='delta_from_default').loc[rows,ks].to_numpy()
 im=ax.imshow(z,cmap='RdBu_r',norm=norm,aspect='auto',interpolation='nearest'); ax.set_title(ds);ax.set_xticks(range(7),ks);ax.set_yticks(range(17),labels);ax.tick_params(axis='y',length=0);ax.tick_params(axis='x',length=0)
 for y in [3.5,5.5,7.5,11.5]:ax.axhline(y,color='white',lw=3)
 for sp in ax.spines.values():sp.set_visible(False)
axs[0].set_ylabel('Alternative parameter setting');fig.supxlabel('Number of comparisons $K$',y=.03,fontsize=9);fig.subplots_adjust(left=.32,right=.90,bottom=.12,top=.93);cax=fig.add_axes([.925,.20,.015,.62]);cb=fig.colorbar(im,cax=cax,ticks=[-.8,-.4,0,.4,.8]);cb.set_label('Error change (pp)');save(fig,'sensitivity_overview')
fig,axs=plt.subplots(1,3,figsize=(7.4,2.7),sharey=True)
for ax,ds in zip(axs,D):
 q=s[(s.dataset==ds)&s.configuration.str.startswith('Lambda')].copy();q['lambda']=q.configuration.str.split('_').str[-1].astype(float)
 for k,c,m,ls in [(16,blue,'o','-'),(48,orange,'s','--'),(96,teal,'^','-.')]:
  a=q[q.K==k].sort_values('lambda');ax.plot(a['lambda'],a.delta_from_default,color=c,marker=m,ms=3.4,lw=1.3,ls=ls,label=f'$K={k}$')
 ax.axhline(0,color=gray,lw=.9);grid(ax);ax.set_title(ds);ax.set_xticks([0,.2,.4,.6,.8,1]);ax.set_xlabel('Fixed distant weight $\\lambda$')
axs[0].set_ylabel('Error change (pp)');fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False);fig.subplots_adjust(bottom=.29,wspace=.16);save(fig,'sensitivity_lambda')
q=pd.read_csv(data/'selection_criteria_metrics.csv'); methods=[('C0','Cantelli (Proposed)',blue,'o','-'),('MHUB','Moment-based hinge bound',teal,'s','--'),('EPH','Empirical pairwise hinge',orange,'^','-.'),('FH','Full-disparity hinge',gray,'D',':'),('WTA01','Direct WTA error',purple,'v','--')]
fig,axs=plt.subplots(1,3,figsize=(7.4,3.0))
for ax,ds in zip(axs,D):
 for method,label,c,m,ls in methods:
  a=q[(q.dataset==ds)&(q.method==method)].sort_values('K');ax.plot(a.K,a.error_pct,color=c,marker=m,ms=3.6,lw=1.4,ls=ls,label=label)
 ax.set_title(ds);ticks(ax);grid(ax);ax.set_ylabel('D1-all (%)' if ds=='KITTI' else 'Bad3 (%)');ax.tick_params(axis='x',rotation=35)
fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False);fig.subplots_adjust(bottom=.37,wspace=.44);save(fig,'objective_budget_curves')
q=pd.read_csv(data/'family_covariance.csv');p=q.pivot(index='family_name',columns='K',values='difference_pp').sort_values(64);y=np.arange(len(p))
fig,ax=plt.subplots(figsize=(6.5,3.65));ax.hlines(y,p[64],p[96],color='#c1c6cc',lw=1.2);ax.scatter(p[64],y,color=blue,s=29,label='$K=64$',zorder=3);ax.scatter(p[96],y,facecolors='white',edgecolors=orange,marker='s',s=28,label='$K=96$',zorder=3);ax.set_yticks(y,p.index);ax.axvline(0,color=gray,lw=.8);ax.set_xlabel('Bad3 reduction (percentage points)');ax.grid(axis='x',color='#d9dde2',lw=.6);ax.set_axisbelow(True);ax.legend(loc='lower right',frameon=False);save(fig,'m1_covariance_family')
q=pd.read_csv(data/'pixel_costs.csv');fig,axs=plt.subplots(2,1,figsize=(7.0,3.9),sharex=True)
for ax,point in zip(axs,['A','B']):
 a=q[q.point==point];ax.axvspan(0,40,color='#e4e7eb',alpha=.75);ax.axvline(a.gt_px.iloc[0],color='#3d4248',lw=1,ls=':',label='Ground truth')
 for method,label,c,ls,m in [('B_uniform_far_full','Uniform sampling',teal,'--','s'),('C_ruleM_full','Proposed',blue,'-','o'),('D_ruleM_diag','Diagonal covariance',orange,'-.','^')]:
  b=a[a.method==method].sort_values('disparity');ax.plot(b.disparity,b.normalized_cost,color=c,lw=1.3,ls=ls,label=label);v=b[b.disparity==b.prediction_px.iloc[0]];ax.scatter(v.disparity,v.normalized_cost,color=c,marker=m,s=22,zorder=4,edgecolor='white',lw=.4)
 ax.set_title('$p_1$' if point=='A' else '$p_2$',loc='left');ax.set_ylabel('Normalized cost');grid(ax)
axs[-1].set_xlabel('Disparity (px)');axs[-1].set_xlim(0,255);fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False);fig.subplots_adjust(bottom=.19,hspace=.44);save(fig,'pixel_full_context')
