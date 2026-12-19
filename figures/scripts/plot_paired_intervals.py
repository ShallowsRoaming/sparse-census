from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
root=Path(__file__).resolve().parent
D=root/'data'; O=root/'source'/'figures'
plt.rcParams.update({'font.size':9,'axes.titlesize':10,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,'pdf.fonttype':42,'svg.fonttype':'none','savefig.dpi':300})
from figure_style import use_arial
use_arial()
x=pd.read_csv(D/'backend_intervals.csv').query('comparison=="Full136_minus_C" and summary=="pointwise"').copy()
y=pd.read_csv(D/'backend_scores.csv'); w=pd.read_csv(D/'wta_scores.csv')
ks=[8,16,24,32,48,64,96]; datasets=['M1','M2','KITTI']; blue='#2166ac'; gray='#727780'; light='#d9dde2'; dark='#343a42'
assert len(x)==63
for r in x.itertuples():
 m='D1-all' if r.dataset=='KITTI' else 'Bad3'; s=y[(y.dataset==r.dataset)&(y.backend==r.backend)&(y.metric==m)]
 d=s[s.method=='Full136'].error.iloc[0]-s[(s.method=='Proposed')&(s.K==r.K_min)].error.iloc[0]
 assert abs(d-r.difference_pp)<1e-8
 if r.backend=='WTA':
  s=w[(w.dataset==r.dataset)&(w.metric==m)]
  d=s[s.method=='Full136'].error.iloc[0]-s[(s.method=='Proposed')&(s.K==r.K_min)].error.iloc[0]
  assert abs(d-r.difference_pp)<1e-8
for backend,name,start in [('WTA','length_full136_paired',6),('SGM','sgm_full136_paired',5),('TRWS','trws_full136_paired',5)]:
 f,axs=plt.subplots(1,3,figsize=(7.6,2.25),gridspec_kw={'wspace':.48})
 for i,(a,ds) in enumerate(zip(axs,datasets)):
  s=x[(x.dataset==ds)&(x.backend==backend)].sort_values('K_min'); assert s.K_min.tolist()==ks
  k=s.K_min.to_numpy(); mu=s.difference_pp.to_numpy(); low=s.ci95_low_pp.to_numpy(); high=s.ci95_high_pp.to_numpy()
  a.fill_between(k,low,high,color=blue,alpha=.15,lw=0)
  a.axhline(0,color=dark,lw=.9,ls='--',zorder=2)
  a.plot(k,mu,color=blue,lw=1.35,marker='o',ms=3.5,mfc='white',mew=.85,zorder=3)
  metric='D1-all' if ds=='KITTI' else 'Bad3'
  a.set_title(f'({chr(97+start+i)}) {ds}',loc='left'); a.set_ylabel(r'$\Delta$ '+metric+' (pp)'); a.set_xticks([8,24,48,64,96]);a.grid(axis='y',color=light,lw=.45); a.set_axisbelow(True)
  z=x[(x.dataset==ds)&(x.backend.isin(['SGM','TRWS']) if backend!='WTA' else (x.backend=='WTA'))]
  lo=min(0,z.ci95_low_pp.min()); hi=max(0,z.ci95_high_pp.max()); pad=.09*(hi-lo);a.set_ylim(lo-pad,hi+pad); a.yaxis.set_major_locator(MaxNLocator(4))
 f.subplots_adjust(left=.095,right=.98,top=.87,bottom=.34)
 f.supxlabel('Number of comparisons $K$',fontsize=9,y=.16)
 f.legend(handles=[Line2D([0],[0],color=blue,marker='o',mfc='white',lw=1.35,ms=3.5,label='Full136 minus Proposed'),Patch(facecolor=blue,alpha=.15,label='Pointwise paired 95% CI')],loc='lower center',bbox_to_anchor=(.5,-.01),ncol=2,frameon=False)
 for ext in ['pdf','png','svg']:f.savefig(O/f'{name}.{ext}',bbox_inches='tight',pad_inches=.08)
 plt.close(f)
