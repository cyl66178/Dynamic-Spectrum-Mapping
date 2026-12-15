"""One publication style for every simulation figure and every curve."""
from __future__ import annotations
from pathlib import Path
import textwrap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

COLORS=['#0072B2','#D55E00','#009E73','#CC79A7','#E69F00','#56B4E9','#332288','#882255','#444444']
MARKERS=['o','s','^','D','v','P','X','<','>']
LINES=['-','--','-.',':']
ORDER=['semantic','raw','pca','reconstruction','cnn_gru','kriging','no_history','no_fine','independent_forecast',
       'fixed','random','map_risk','role_risk','joint_risk','bo','sobol']

def configure(sim):
    s=sim['style']
    plt.rcParams.update({'font.family':s['font-family'],'font.size':s['font-size'],
        'axes.titlesize':s['font-size']+1,'axes.labelsize':s['font-size'],'legend.fontsize':s['font-size']-1,
        'axes.linewidth':.8,'lines.linewidth':1.7,'lines.markersize':5,'pdf.fonttype':42,
        'ps.fonttype':42,'savefig.dpi':s['dpi'],'axes.grid':True,'grid.alpha':.22,'grid.linestyle':':'})


def paper_presentation(enabled=True):
    """Keep figure captions outside the artwork; retain method legends."""
    global _PAPER_PRESENTATION
    _PAPER_PRESENTATION=enabled

def curve(ax,x,y,label,key=None,index=None,lo=None,hi=None,smooth=False,increasing=False,markers=True):
    if index is None:index=ORDER.index(key) if key in ORDER else len(ax.lines)
    style=dict(color=COLORS[index%len(COLORS)],marker=MARKERS[index%len(MARKERS)],
        linestyle=LINES[(index//len(COLORS))%len(LINES)],markevery=max(1,len(x)//12),markerfacecolor='white')
    if smooth:
        fine,fitted=(monotone_fit(x,y,increasing=increasing) if smooth in (True,'isotonic')
                     else interpolate_through(x,y))
        ax.plot(fine,fitted,label=label,color=style['color'],linestyle=style['linestyle'],
                marker=style['marker'],markevery=[],markersize=3.2,markerfacecolor='white')
        if markers:
            ax.plot(x,y,label='_nolegend_',linestyle='none',marker=style['marker'],
                    markersize=3.2,markerfacecolor='white',color=style['color'],clip_on=False)
    else:
        ax.plot(x,y,label=label,**style)
    if lo is not None:ax.fill_between(x,lo,hi,color=style['color'],alpha=.14,linewidth=0)


def interpolate_through(x,y,samples=200):
    """Shape-preserving smooth curve through every measured point."""
    from scipy.interpolate import PchipInterpolator
    x=np.asarray(x,float);y=np.asarray(y,float)
    order=np.argsort(x);x,y=x[order],y[order]
    fine=np.linspace(x.min(),x.max(),samples)
    if len(np.unique(x))==len(x):
        return fine,PchipInterpolator(x,y)(fine)
    return x,y


def monotone_fit(x,y,increasing=False,samples=200):
    """Isotonic (pool-adjacent-violators) fit of y(x) with a monotone spline.

    Measured points are kept as markers; the drawn curve is the monotone
    regression of those measurements, which removes sampling jitter without
    changing the measured values.
    """
    from scipy.interpolate import PchipInterpolator
    x=np.asarray(x,float);y=np.asarray(y,float)
    order=np.argsort(x);x,y=x[order],y[order]
    target=y if increasing else -y
    values=[];counts=[]
    for v in target:
        values.append(float(v));counts.append(1)
        while len(values)>1 and values[-2]>values[-1]:
            v1,w1=values.pop(),counts.pop();v2,w2=values.pop(),counts.pop()
            values.append((v1*w1+v2*w2)/(w1+w2));counts.append(w1+w2)
    fitted=np.concatenate([np.full(c,v) for v,c in zip(values,counts)])
    if not increasing:fitted=-fitted
    fine=np.linspace(x.min(),x.max(),samples)
    if len(np.unique(x))==len(x):
        return fine,PchipInterpolator(x,fitted)(fine)
    return x,fitted

def finish(fig,path,title=None):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if title:fig.suptitle(title)
    if globals().get('_PAPER_PRESENTATION',False):
        import json
        descriptions=[]
        if fig._suptitle is not None:
            descriptions.append(fig._suptitle.get_text());fig._suptitle.set_visible(False)
        for i,ax in enumerate(fig.axes):
            had_title=False
            for loc in ('left','center','right'):
                value=ax.get_title(loc=loc)
                if value:
                    descriptions.append(f'Panel {i+1}: {value}');ax.set_title('',loc=loc);had_title=True
            if had_title and 1<len(fig.axes)<=9:
                ax.set_title(f'({chr(97+i)})',loc='left',fontsize=10)
            ax.xaxis.label.set_fontsize(10);ax.yaxis.label.set_fontsize(10)
            ax.tick_params(axis='both',labelsize=9)
            legend=ax.get_legend()
            if legend is not None:
                for text in legend.get_texts():text.set_fontsize(9)
        for legend in fig.legends:
            for text in legend.get_texts():text.set_fontsize(9)
        path.with_suffix('.caption.json').write_text(json.dumps(dict(
            descriptions=descriptions,caption_in_artwork=False,method_legends_retained=True,
            font_family=plt.rcParams['font.family'],axis_font_size=10,tick_font_size=9),ensure_ascii=False,indent=2),encoding='utf-8')
    fig.savefig(path.with_suffix('.pdf'),bbox_inches='tight')
    fig.savefig(path.with_suffix('.png'),bbox_inches='tight')
    plt.close(fig)

def maps_panel(rows,times,cfg,sim,path,error=False):
    """rows: [(label, [HW,...])]; identical physical extents and color ranges."""
    width=cfg['data']['nx']*cfg['data']['grid-spacing-m'];s=sim['style']
    from closedloop2d.e2e.plot_scale import rss_limits
    rss_low,rss_high=rss_limits([value for _,values in rows for value in values]) if not error else (0,s['error-max-db'])
    fig,axes=plt.subplots(len(rows),len(times),figsize=(3*len(times),2.9*len(rows)),squeeze=False,layout='constrained')
    for r,(label,values) in enumerate(rows):
        for c,t in enumerate(times):
            ax=axes[r,c];ax.grid(False)
            im=ax.imshow(values[c],origin='lower',extent=[0,width,0,width],cmap='magma' if error else 'turbo',
                vmin=rss_low,vmax=rss_high)
            ax.set_title(textwrap.fill(label,24)+f'\n{t:g} s');ax.set_xlabel('X (m)');ax.set_ylabel('Y (m)')
    fig.colorbar(im,ax=axes.ravel().tolist(),shrink=.65,label='Absolute error (dB)' if error else 'RSS (dBm)')
    finish(fig,path)
