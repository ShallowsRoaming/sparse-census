"""Render per-stratum and paired-panel candidates with the manuscript palette."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import Bbox
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from analyze_mechanism import DATA, HIST_EDGES, HIST_LENGTHS, KEY_LENGTHS, METHODS, STRATA


ROOT = Path(__file__).resolve().parent
FIGURES = DATA/'figures'
COLOR = {'C':'#164C7B','D':'#A23A32'}
MARKER = {'C':'o','D':'^'}
STYLE = {'C':'-','D':(0,(4,1.7,1,1.7))}
LABEL = {'C':'C (Proposed)','D':'D (Diagonal covariance)'}
INK, GREY, DIAG, CROSS = '#252525','#737373','#dce3e9','#7f9db1'
PATH_STRATA = ('local_+1','local_+4','distant_9_16','distant_17_32','distant_33_255')
PAIR_STRATA = ('local_+1','distant_17_32')
COMPONENTS = [
    ('normalized_diagonal_variance','Individual variance sum',(0,(4,2))),
    ('normalized_cross_covariance','Cross-covariance sum',(0,(1,1.55))),
    ('normalized_variance','Total variance','-'),
]
INDEX = []

plt.rcParams.update({
    'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],
    'mathtext.fontset':'dejavusans','font.size':8.6,'axes.titlesize':9.1,
    'axes.labelsize':8.8,'axes.labelpad':3,'axes.linewidth':.55,
    'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':True,
    'xtick.labelsize':7.6,'ytick.labelsize':7.6,'xtick.major.size':3,'ytick.major.size':3,
    'xtick.major.pad':2,'ytick.major.pad':2,'xtick.major.width':.55,'ytick.major.width':.55,
    'legend.frameon':False,'pdf.fonttype':42,'text.color':INK,'axes.labelcolor':INK,
})


def slug(stratum):
    return stratum.replace('+','plus').replace('-','minus')


def stratum_title(stratum):
    if stratum in ('Local','Distant'):
        return f'{stratum} competition'
    pieces = stratum.split('_')
    if pieces[0]=='local':
        return f'Local offset {pieces[1].replace("-","−")} px'
    return f'Distant offsets [{pieces[1]}, {pieces[2]}] px'


def export(fig,name,kind,scope):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES/f'{name}.pdf',metadata={'Title':name},facecolor='white')
    fig.savefig(FIGURES/f'{name}.png',dpi=450,facecolor='white')
    plt.close(fig)
    INDEX.append(dict(figure=name,type=kind,stratum_or_group=scope))


def method_handles(markers=False):
    return [Line2D([],[],color=COLOR[m],ls=STYLE[m],lw=1.3,
                   marker=MARKER[m] if markers else None,mfc='white',ms=4,label=LABEL[m]) for m in METHODS]


def legend_bottom(fig,handles,at=.008):
    fig.legend(handles=handles,loc='lower center',ncol=len(handles),fontsize=8.0,
               columnspacing=1.3,handlelength=2.4,bbox_to_anchor=(.53,at))


def two_axes(figsize=(6.35,2.78),top=.878):
    fig,axes=plt.subplots(1,2,figsize=figsize)
    fig.subplots_adjust(left=.10,right=.978,top=top,bottom=.245,wspace=.34)
    return fig,axes


def density_data(hist,stratum,k):
    p = hist[(hist.stratum==stratum)&hist.K.eq(k)].pivot(index='left',columns='method',values='density')
    np.testing.assert_allclose(p.index,HIST_EDGES[:-1],rtol=0,atol=1e-12)
    return p[['C','D']].to_numpy().T


def density_limits(blocks):
    furthest = np.max(np.stack(blocks),axis=(0,1))
    occupied = np.flatnonzero(furthest>0)
    lo = min(0,HIST_EDGES[occupied[0]])-.03
    hi = max(0,HIST_EDGES[occupied[-1]+1])+.03
    return max(-1,lo),min(1,hi),float(furthest.max()*1.08)


def density_panel(ax, curves, title, limits):
    lo,hi,ceiling = limits
    ax.axvspan(lo,0,color='#f3f3f3',lw=0,zorder=0)
    ax.axvline(0,color='#888888',linestyle=(0,(3,3)),linewidth=.7,zorder=1)
    for m,y in zip(METHODS,curves):
        ax.stairs(y,HIST_EDGES,baseline=None,color=COLOR[m],ls=STYLE[m],lw=1.20,zorder=2)
    ax.set(xlim=(lo,hi),ylim=(0,ceiling),
           xlabel='Normalized disparity margin',ylabel='Probability density')
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.set_title(title,loc='left',pad=8)


def empirical_figures(hist):
    for k in HIST_LENGTHS:
        fig,axes=two_axes()
        blocks = [density_data(hist,scope,k) for scope in ('Local','Distant')]
        limits = density_limits(blocks)
        for tag,ax,g,curves in zip(('a','b'),axes,('Local','Distant'),blocks):
            density_panel(ax,curves,f'({tag}) {stratum_title(g)}  |  $K={k}$',limits)
        legend_bottom(fig,method_handles())
        export(fig,f'A_empirical_weighted_K{k:03}','A empirical weighted','Local / Distant')
    for g in STRATA:
        fig,axes=plt.subplots(1,3,figsize=(7.44,2.91))
        fig.subplots_adjust(left=.078,right=.978,bottom=.235,top=.805,wspace=.42)
        blocks = [density_data(hist,g,k) for k in HIST_LENGTHS]
        limits = density_limits(blocks)
        for i,(ax,k,curves) in enumerate(zip(axes,HIST_LENGTHS,blocks)):
            density_panel(ax,curves,fr'({chr(97+i)}) $K={k}$',limits)
            if i:
                ax.set_ylabel('')
        fig.text(.078,.961,stratum_title(g),ha='left',va='top',fontsize=9.1)
        legend_bottom(fig,method_handles())
        export(fig,f'A_empirical_{slug(g)}','A empirical stratum',g)


def select_stats(stats,stratum,method):
    return stats[(stats.stratum==stratum)&stats.method.eq(method)].set_index('K').sort_index()


def bar_pieces(ax,x,d,c,total,width=.64,marker_color=INK):
    ax.bar(x,d,width,color=DIAG,edgecolor='white',linewidth=.25)
    ax.bar(x,c,width,bottom=np.where(c>=0,d,0),color=CROSS,edgecolor='white',linewidth=.25)
    ax.plot(x,total,ls='none',marker='_',ms=10,mew=1.12,color=marker_color)


def bars_ylim(values):
    low = min(0,*(float(frame.normalized_cross_covariance.min()) for frame in values))
    high = max(float((frame.normalized_diagonal_variance+
                      frame.normalized_cross_covariance.clip(lower=0)).max()) for frame in values)
    return (low-.035*(high-low),high+.105*(high-low))


def component_legend(style):
    if style=='bar':
        return [Patch(facecolor=DIAG,label='Individual variance sum'),
                Patch(facecolor=CROSS,label='Cross-covariance sum'),
                Line2D([],[],ls='none',marker='_',ms=10,color=INK,label='Total variance')]
    return [Line2D([],[],color=INK,ls=ls,lw=1.18,label=label) for _,label,ls in COMPONENTS]


def variance_figures(stats):
    for g in PAIR_STRATA:
        by_method = [select_stats(stats,g,m) for m in METHODS]
        selected = [d.loc[list(KEY_LENGTHS)] for d in by_method]
        limits = bars_ylim(selected)
        fig,axes = two_axes((6.38,3.04),top=.815)
        for i,(ax,method,sub) in enumerate(zip(axes,METHODS,selected)):
            x = np.arange(len(KEY_LENGTHS))
            bar_pieces(ax,x,sub.normalized_diagonal_variance.to_numpy(),
                       sub.normalized_cross_covariance.to_numpy(),sub.normalized_variance.to_numpy(),marker_color=COLOR[method])
            ax.set(xticks=x,xticklabels=KEY_LENGTHS,ylim=limits,xlabel='Number of comparisons $K$')
            ax.set_title('('+chr(97+i)+') '+LABEL[method],loc='left',color=COLOR[method])
            ax.axhline(0,color='#999999',lw=.5,zorder=0)
            ax.yaxis.set_major_locator(MaxNLocator(5))
        axes[0].set_ylabel('Normalized margin variance')
        fig.text(.1,.975,stratum_title(g),ha='left',va='top')
        legend_bottom(fig,component_legend('bar'))
        export(fig,f'B1_variance_bars_{slug(g)}','B1 bar decomposition',g)

        fig,axes = two_axes((6.38,3.04),top=.815)
        ylim = bars_ylim(by_method)
        for i,(ax,method,sub) in enumerate(zip(axes,METHODS,by_method)):
            for field,_,ls in COMPONENTS:
                ax.plot(sub.index,sub[field],color=COLOR[method],ls=ls,lw=1.18)
            ax.set(xlabel='Number of comparisons $K$',xlim=(1,136),xticks=[1,32,64,96,136],ylim=ylim)
            ax.axhline(0,color='#999999',lw=.5,zorder=0)
            ax.set_title('('+chr(97+i)+') '+LABEL[method],loc='left',color=COLOR[method])
            ax.yaxis.set_major_locator(MaxNLocator(5))
        axes[0].set_ylabel('Normalized margin variance')
        fig.text(.1,.975,stratum_title(g),ha='left',va='top')
        legend_bottom(fig,component_legend('line'))
        export(fig,f'B2_variance_curves_{slug(g)}','B2 curve decomposition',g)


def trajectory_range(by_method):
    parts = [sub.loc[8:136,['normalized_expected_margin','normalized_variance']].to_numpy() for sub in by_method]
    coords = np.concatenate(parts)
    low,high = coords.min(axis=0),coords.max(axis=0)
    delta = np.maximum(high-low,[.001,.0003])
    margin = [.25,.27]
    return low-delta*margin, high+delta*margin


def score_contours(ax):
    xmin,xmax=ax.get_xlim()
    ymin,ymax=ax.get_ylim()
    if xmin<=0:
        ax.axvspan(xmin,min(0,xmax),color='#f4f4f4',lw=0)
        ax.text(.06,.93,'Score = 1 for nonpositive mean',transform=ax.transAxes,color=GREY,fontsize=7.2)
    if xmax<=0:
        return []
    x = np.linspace(max(xmin,np.finfo(float).eps),xmax,450)
    labels = []
    for r in (.1,.2,.3,.35,.4,.45,.5,.55,.6,.65,.7,.75,.8,.9):
        a=r/(1-r)
        yy=a*x*x
        if yy.min()>ymax or yy.max()<ymin:
            continue
        ax.plot(x,yy,color='#b8b8b8',ls=(0,(1.8,2.1)),lw=.60,zorder=0)
        # Place the score near the right or upper edge, on the analytic line.
        visible=(yy>=ymin+.055*(ymax-ymin))&(yy<=ymax-.055*(ymax-ymin))&(x<=xmax-.064*(xmax-xmin))
        if visible.any():
            index=np.flatnonzero(visible)[-1]
            labels.append(ax.text(x[index],yy[index],f'{r:.2f}'.rstrip('0'),
                                  fontsize=6.9,ha='center',va='center',color='#6a6a6a',
                                  bbox=dict(fc='white',ec='none',pad=.14),zorder=2))
    return labels


def label_lengths(ax, by_method, sizes, obstacles):
    # Place each label in display space with small leaders and avoid marker/text collisions.
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = ax.bbox
    keys = ['normalized_expected_margin','normalized_variance']
    all_markers = np.vstack([ax.transData.transform(s.loc[list(KEY_LENGTHS)+[136],keys].to_numpy(dtype=float))
                             for s in by_method])
    path = np.vstack([ax.transData.transform(s.loc[8:136,keys].to_numpy(dtype=float)) for s in by_method])
    measured = [(m,k,ax.transData.transform(s.loc[k,keys].to_numpy(dtype=float)))
                for m,s in zip(METHODS,by_method) for k in sizes]
    measured.sort(key=lambda triplet: -int(np.sum(np.linalg.norm(all_markers-triplet[2],axis=1)<18)))
    occupied = [t.get_window_extent(renderer).expanded(1.08,1.10) for t in obstacles]
    fontsize = 7.25
    font = FontProperties(family=['Arial','DejaVu Sans'],size=fontsize)
    pixels_per_point = fig.dpi/72
    for method,k,point in measured:
        label = str(k)
        width,height,_ = renderer.get_text_width_height_descent(label,font,ismath=False)
        width,height = width+6,height+5
        valid = []
        for radius in [14,19,25,32,41,53,66,80,95]:
            for angle in np.arange(16)*np.pi/8:
                delta = radius*np.array([np.cos(angle),np.sin(angle)])*pixels_per_point
                px,py = point+delta
                box = Bbox.from_extents(px-width/2,py-height/2,px+width/2,py+height/2)
                if box.x0<bounds.x0+2 or box.y0<bounds.y0+2 or box.x1>bounds.x1-2 or box.y1>bounds.y1-2:
                    continue
                if any(box.overlaps(other) for other in occupied):
                    continue
                if np.any((all_markers[:,0]>=box.x0-4)&(all_markers[:,0]<=box.x1+4)&
                          (all_markers[:,1]>=box.y0-4)&(all_markers[:,1]<=box.y1+4)):
                    continue
                # Prefer the nearest free space and avoid crossing other key markers.
                segment = point + np.linspace(.22,.80,7)[:,None]*delta
                clearance = np.linalg.norm(segment[:,None,:]-all_markers[None,:,:],axis=2)
                crossings = np.count_nonzero(clearance.min(axis=0)<3.5)
                over_path = np.count_nonzero((path[:,0]>box.x0-2)&(path[:,0]<box.x1+2)&
                                             (path[:,1]>box.y0-2)&(path[:,1]<box.y1+2))
                valid.append((radius+9*crossings+min(22,4*over_path),delta,box))
            if valid and min(row[0] for row in valid)<=radius+2:
                break
        assert valid,(method,k)
        _,offset,box = min(valid,key=lambda row:row[0])
        occupied.append(box)
        ax.annotate(label,ax.transData.inverted().transform(point),
                    xytext=offset/pixels_per_point,textcoords='offset points',color=COLOR[method],
                    ha='center',va='center',fontsize=fontsize,bbox=dict(fc='white',ec='none',pad=.1),
                    arrowprops=dict(arrowstyle='-',linewidth=.45,color=COLOR[method],
                                    shrinkA=1.0,shrinkB=3.0),zorder=8)


def trajectory(ax,by_method,title,sizes):
    lo,hi = trajectory_range(by_method)
    ax.set(xlim=(lo[0],hi[0]),ylim=(max(0,lo[1]),hi[1]),xlabel=r'Normalized expected margin $\bar m_g$',
           ylabel=r'Normalized margin variance $\bar v_g$')
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.set_title(title,loc='left',pad=7)
    contours = score_contours(ax)
    for method,sub in zip(METHODS,by_method):
        sl=sub.loc[8:136]
        ax.plot(sl.normalized_expected_margin,sl.normalized_variance,color=COLOR[method],
                ls=STYLE[method],lw=1.10)
        marks=sub.loc[list(KEY_LENGTHS)]
        ax.plot(marks.normalized_expected_margin,marks.normalized_variance,ls='none',marker=MARKER[method],
                color=COLOR[method],mfc='white',mew=.82,ms=4.2,zorder=4)
    finish = by_method[0].loc[136]
    ax.plot(finish.normalized_expected_margin,finish.normalized_variance,'s',color=INK,mfc='white',ms=4.5,zorder=5)
    label_lengths(ax,by_method,sizes,contours)


def trajectory_figures(stats):
    for g in PATH_STRATA:
        data=[select_stats(stats,g,m) for m in METHODS]
        fig,ax=plt.subplots(figsize=(4.83,3.55))
        fig.subplots_adjust(left=.15,right=.970,bottom=.205,top=.900)
        trajectory(ax,data,stratum_title(g),KEY_LENGTHS)
        shared=Line2D([],[],ls='none',marker='s',ms=4,color=INK,mfc='white',label='$K=136$')
        legend_bottom(fig,method_handles(True)+[shared])
        fig.text(.97,.969,'Cantelli score contours',ha='right',va='top',color=GREY,fontsize=7.0)
        export(fig,f'C_trajectory_{slug(g)}','C mean–variance trajectory',g)


def combo_figures(stats,hist):
    for g in PAIR_STRATA:
        data=[select_stats(stats,g,m) for m in METHODS]
        # The same predeclared pair of strata is used in both layouts.
        fig,axes=two_axes((7.12,3.17),top=.821)
        trajectory(axes[0],data,'(a) Mean–variance trajectories',(8,32,64,96))
        curves=density_data(hist,g,64)
        density_panel(axes[1],curves,'(b) Empirical margins at $K=64$',density_limits([curves]))
        shared=Line2D([],[],ls='none',marker='s',ms=4,color=INK,mfc='white',label='$K=136$')
        legend_bottom(fig,method_handles(True)+[shared])
        fig.text(.1,.968,stratum_title(g)+'  ·  Cantelli score contours in (a)',ha='left',va='top',color=GREY)
        export(fig,f'Combo1_trajectory_density_{slug(g)}','Combo 1',g)

        fig,axes=two_axes((7.14,3.35),top=.821)
        trajectory(axes[0],data,'(a) Mean–variance trajectories',(8,32,64,96))
        right=axes[1]
        values=[sub.loc[64] for sub in data]
        x=np.array([0,1])
        bar_pieces(right,x,np.array([v.normalized_diagonal_variance for v in values]),
                   np.array([v.normalized_cross_covariance for v in values]),np.array([v.normalized_variance for v in values]))
        right.set(xlim=(-.63,1.63),xticks=x,xticklabels=['C','D'],
                  ylim=bars_ylim([sub.loc[[64]] for sub in data]),ylabel='Normalized margin variance')
        right.set_title('(b) Variance components at $K=64$',loc='left',pad=7)
        right.axhline(0,color='#999999',lw=.5,zorder=0)
        right.yaxis.set_major_locator(MaxNLocator(5))
        for tick,method in zip(right.get_xticklabels(),METHODS):
            tick.set_color(COLOR[method])
        fig.legend(handles=method_handles(True)+[shared],loc='lower center',
                   bbox_to_anchor=(.54,.053),ncol=3,fontsize=7.8)
        legend_bottom(fig,component_legend('bar'))
        fig.text(.1,.968,stratum_title(g)+'  ·  Cantelli score contours in (a)',ha='left',va='top',color=GREY)
        export(fig,f'Combo2_trajectory_variance_{slug(g)}','Combo 2',g)


def main():
    stats=pd.read_csv(DATA/'path_statistics.csv')
    hist=pd.read_csv(DATA/'margin_densities.csv')
    empirical_figures(hist)
    variance_figures(stats)
    trajectory_figures(stats)
    combo_figures(stats,hist)
    with (DATA/'figure_index.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,list(INDEX[0]));w.writeheader();w.writerows(INDEX)
    print(f'{len(INDEX)} figures rendered to PDF and 450 dpi PNG.')


if __name__ == '__main__':
    main()
