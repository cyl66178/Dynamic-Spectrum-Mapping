"""Consistent paper figures from measured CSV/JSON/NPZ artifacts only."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from simulations.style import finish,curve,COLORS,MARKERS,LINES
from simulations.common import clustered_interval,write_csv,read_csv

ORDER=['proposed','semantic_random','static_random','static_proposed','static_spatial','kriging_random','ppo','default',
       'no_gate','no_source','no_map','no_history','no_coverage']
WINDOW_ORDER=['semantic','static_continuous','static_spatial','kriging']
WINDOW_LABELS=['Proposed semantic mapper','ConvNet: continuous flight','ConvNet: random spatial points','Ordinary Kriging']


def _label(method):
    from .experiments import METHODS
    return METHODS.get(method,method)


def _index(method):return ORDER.index(method) if method in ORDER else 8


def _interval(rows,key,sim,sqrt=False):
    return clustered_interval(rows,key,root=sqrt,repeats=sim['evaluation']['bootstrap-repeats'])


def _legend(fig,axes,ncol=2):
    handles=[];names=[]
    for ax in np.asarray(axes).flat:
        for h,label in zip(*ax.get_legend_handles_labels()):
            if label not in names:handles.append(h);names.append(label)
    if handles:fig.legend(handles,names,ncol=ncol,loc='outside upper center',frameon=False,fontsize=8)


def _stamp(axes,titles):
    for i,(ax,title) in enumerate(zip(np.asarray(axes).flat,titles)):
        ax.set_title(f'({chr(97+i)}) {title}',loc='left',fontsize=10)
        ax.spines[['top','right']].set_visible(False)


def baseline_convergence(root,cfg):
    root=Path(root);fig,axes=plt.subplots(1,3,figsize=(14,3.8),layout='constrained')
    found=False
    mixed=bool(cfg.get('_mixed_live_config'))
    static_methods=('static_spatial',) if mixed else ('static_continuous','static_spatial')
    for i,method in enumerate(static_methods):
        path=root/'baselines'/method/'training_history.csv'
        if not path.exists():continue
        rows=read_csv(path);x=[int(r['epoch']) for r in rows]
        for j,key in enumerate(('train_mse','validation_mse')):
            label=('ConvNet' if mixed else WINDOW_LABELS[i+1])
            curve(axes[0],x,[float(r[key]) for r in rows],label+(' train' if j==0 else ' val'),index=i*2+j)
        found=True
    ppo_methods=('ppo',) if mixed else ('ppo','ppo_full')
    for i,mode in enumerate(ppo_methods):
        ppo=root/'baselines'/mode/'training_history.csv'
        if ppo.exists():
            rows=read_csv(ppo)
            for j,key in enumerate(('train_objective','validation_objective')):
                usable=[r for r in rows if r.get(key) not in ('',None)]
                curve(axes[1],[int(r['update']) for r in usable],[float(r[key]) for r in usable],
                    ('PPO train' if j==0 else 'PPO validation'),index=j)
            for j,key in enumerate(('ppo_loss','actor_loss','critic_loss')):
                usable=[r for r in rows if r.get(key) not in ('',None)]
                curve(axes[2],[int(r['update']) for r in usable],[float(r[key]) for r in usable],
                    {'ppo_loss':'PPO total','actor_loss':'Actor','critic_loss':'Critic'}[key],index=j)
            found=True
    axes[0].set(xlabel='Training epoch',ylabel='Normalized map MSE loss')
    axes[1].set(xlabel='PPO update',ylabel='Map-communication objective')
    axes[2].set(xlabel='PPO update',ylabel='PPO training loss')
    _stamp(axes,['Static ConvNet losses','PPO task objective','PPO optimization losses'])
    for ax in axes:ax.legend(fontsize=9)
    if found:finish(fig,root/'01_accuracy/baseline_convergence')
    else:plt.close(fig)


def window_figures(rows,risks,cfg,sim,folder,mode):
    if not rows:return
    folder=Path(folder);summary=[]
    rayleigh=[r for r in rows if r['channel']=='rayleigh']
    fig,ax=plt.subplots(figsize=(7,4.4),layout='constrained')
    for i,method in enumerate(WINDOW_ORDER):
        selected=[r for r in rayleigh if r['method']==method]
        points=sorted({r['snr_db'] for r in selected})
        stats=[_interval([r for r in selected if r['snr_db']==snr],'current_mse_db2',sim,True) for snr in points]
        if mode=='snr':
            curve(ax,points,[v[0] for v in stats],WINDOW_LABELS[i],index=i,lo=[v[1] for v in stats],hi=[v[2] for v in stats])
        elif stats:
            v=stats[0];ax.bar(i,v[0],color=COLORS[i],width=.65)
            ax.errorbar(i,v[0],yerr=[[max(0,v[0]-v[1])],[max(0,v[2]-v[0])]],fmt='none',color='0.2',capsize=3)
        for snr,v in zip(points,stats):summary.append(dict(method=method,channel='rayleigh',snr_db=snr,rmse_db=v[0],lo=v[1],hi=v[2]))
    ax.set_ylabel('Current-map RMSE (dB)')
    if mode=='snr':ax.set_xlabel('Average uplink SNR (dB)');ax.legend(fontsize=8)
    else:ax.set_xticks(range(4),['Semantic','ConvNet flight','ConvNet spatial','Kriging'],rotation=15,ha='right')
    ax.set_title('Rayleigh block fading + AWGN');finish(fig,folder/f'{mode}_rayleigh')
    controls=[r for r in rows if r['channel']=='awgn']
    if controls:
        snr=controls[0]['snr_db'];fig,ax=plt.subplots(figsize=(8,4.4),layout='constrained')
        for j,channel in enumerate(('awgn','rayleigh')):
            for i,method in enumerate(WINDOW_ORDER):
                group=[r for r in rows if r['channel']==channel and r['snr_db']==snr and r['method']==method]
                if not group:continue
                value,lo,hi=_interval(group,'current_mse_db2',sim,True);x=i+(j-.5)*.34
                ax.bar(x,value,.34,color=COLORS[j],label=['AWGN only','Rayleigh + AWGN'][j] if i==0 else None)
                ax.errorbar(x,value,yerr=[[max(0,value-lo)],[max(0,hi-value)]],fmt='none',color='0.2',capsize=3)
        ax.set_xticks(range(4),['Semantic','ConvNet flight','ConvNet spatial','Kriging'])
        ax.set(ylabel='Current-map RMSE (dB)',title=f'Fading control at average SNR = {snr:g} dB');ax.legend()
        finish(fig,folder/'channel_control')
    write_csv(folder/'summary.csv',summary)
    if risks:
        fig,axes=plt.subplots(1,2,figsize=(10.6,4),layout='constrained')
        bins=[]
        for ax,task,unit in zip(axes,['map','source'],['dB$^2$','m$^2$']):
            group=[r for r in risks if r['task']==task]
            if not group:
                ax.text(.5,.5,'No matched source detections',ha='center',va='center',transform=ax.transAxes);continue
            order=np.argsort([r['predicted'] for r in group]);chunks=np.array_split(order,min(10,len(order)))
            p=[float(np.mean([group[i]['predicted'] for i in chunk])) for chunk in chunks]
            e=[float(np.mean([group[i]['squared_error'] for i in chunk])) for chunk in chunks]
            curve(ax,p,e,'Equal-count calibration bins',index=0)
            limit=max(max(p),max(e),1e-6);ax.plot([0,limit],[0,limit],':',color='0.35',label='Ideal calibration')
            ax.set(xlabel=f'Mean predicted risk ({unit})',ylabel=f'Mean measured squared error ({unit})')
            bins.extend(dict(task=task,predicted=x,observed=y,count=len(c)) for x,y,c in zip(p,e,chunks))
        _stamp(axes,['Map-risk calibration','Source-risk calibration']);_legend(fig,axes)
        finish(fig,folder/'risk_calibration');write_csv(folder/'risk_calibration_bins.csv',bins)


def system_figures(records,cfg,sim,folder,mode):
    folder=Path(folder);summary=[]
    for label in dict.fromkeys(r['label'] for r in records):
        group=[r for r in records if r['label']==label];items=[r['summary'] for r in group]
        row=dict(label=label,method=group[0]['method'],episodes=len(group),completion_fraction=float(np.mean([x['completed'] for x in items])))
        for key in ('current_mse_db2','mean_mse_db2','normalized_communication','objective','total_complex_channel_uses'):
            point,lo,hi=_interval(items,key,sim,'mse' in key)
            target=key.replace('mse_db2','rmse_db');row.update({target:point,target+'_lo':lo,target+'_hi':hi})
        summary.append(row)
    write_csv(folder/'summary.csv',summary)
    if mode=='ablation':
        ablation_figure(summary,sim,folder);return
    if mode=='tradeoff':
        fig,ax=plt.subplots(figsize=(8,4.6),layout='constrained')
        for method in ORDER:
            selected=[r for r in summary if r['method']==method]
            if not selected:continue
            selected.sort(key=lambda r:r['total_complex_channel_uses'])
            curve(ax,[r['total_complex_channel_uses'] for r in selected],[r['current_rmse_db'] for r in selected],
                _label(method),index=_index(method),lo=[r['current_rmse_db_lo'] for r in selected],hi=[r['current_rmse_db_hi'] for r in selected])
        ax.set(xlabel='Cumulative uplink complex channel uses (fixed duration)',ylabel='Whole-flight current-map RMSE (dB)')
        ax.legend(fontsize=8,ncol=2);finish(fig,folder/'accuracy_communication_tradeoff');return
    # Time curves contain external methods in the main plot and controls only
    # in the separate ablation plot. No smoothing or selective seed removal.
    fig,axes=plt.subplots(3,1,figsize=(8.7,9.1),sharex=True,layout='constrained')
    curve_rows=[]
    for method in ORDER:
        if mode=='closed_loop' and method=='default':continue
        selected=[r for r in records if r['method']==method]
        if not selected:continue
        times=sorted({x['time_s'] for r in selected for x in r['rows']})
        stats=[];uses=[]
        for t in times:
            group=[x for r in selected for x in r['rows'] if x['time_s']==t]
            stats.append(_interval(group,'current_mse_db2',sim,True))
            totals=[dict(sequence=r['summary']['sequence'],seed=r['summary']['seed'],total=sum(x['complex_channel_uses'] for x in r['rows'] if x['time_s']<=t)) for r in selected]
            uses.append(_interval(totals,'total',sim))
        for ax,values in zip(axes[:2],[stats,uses]):
            curve(ax,times,[s[0] for s in values],_label(method),index=_index(method),lo=[s[1] for s in values],hi=[s[2] for s in values])
        objectives=[]
        for t in times:
            group=[dict(sequence=r['summary']['sequence'],seed=r['summary']['seed'],value=float(np.mean([x['objective'] for x in r['rows'] if x['time_s']<=t]))) for r in selected]
            objectives.append(_interval(group,'value',sim))
        curve(axes[2],times,[v[0] for v in objectives],_label(method),index=_index(method),lo=[v[1] for v in objectives],hi=[v[2] for v in objectives])
        curve_rows.extend(dict(method=method,time_s=t,current_rmse_db=s[0],rmse_lo=s[1],rmse_hi=s[2],cumulative_complex_uses=u[0]) for t,s,u in zip(times,stats,uses))
    axes[0].set_ylabel('Current-map RMSE (dB)');axes[1].set_ylabel('Cumulative complex channel uses')
    axes[2].set(xlabel='Decision time (s)',ylabel='Cumulative mean task cost')
    event_lines(axes,cfg)
    _stamp(axes,['Long-horizon map reconstruction','Measured uplink payload','Accuracy-communication task cost'])
    _legend(fig,axes,2);finish(fig,folder/'continuous_mapping');write_csv(folder/'curve_data.csv',curve_rows)
    if mode=='closed_loop':long_maps(records,cfg,sim,folder)


def long_maps(records,cfg,sim,folder):
    proposed=next((r for r in records if r['method']=='proposed'),None)
    if proposed is None:return
    name=proposed['summary']['sequence'];seed=proposed['summary']['seed']
    order=['proposed','semantic_random','static_random','static_spatial','kriging_random']
    lookup={r['method']:r for r in records if r['summary']['sequence']==name and r['summary']['seed']==seed}
    if any(m not in lookup for m in order):return
    snapshots={}
    for m in order:
        group={}
        for path in sorted(Path(lookup[m]['path']).glob('frame_*.npz')):
            with np.load(path) as a:group[int(a['time_s'])]={k:a[k] for k in a.files}
        snapshots[m]=group
    times=sorted(set.intersection(*(set(s) for s in snapshots.values())))
    if not times:return
    truth=[snapshots['proposed'][t]['true_maps_dbm'][0] for t in times]
    from closedloop2d.e2e.plot_scale import rss_limits
    low,high=rss_limits(truth) # A common range comes only from truth, not predictions.
    panels=[('Ground truth',truth)]+[(_label(m),[snapshots[m][t]['predicted_maps_dbm'][0] for t in times]) for m in order]
    fig=plt.figure(figsize=(1.85*len(times)+2,10.4),layout='constrained')
    grid=fig.add_gridspec(6,len(times)+1,width_ratios=[1.05]+[1]*len(times))
    axes=np.array([[fig.add_subplot(grid[row,col+1]) for col in range(len(times))] for row in range(6)])
    row_names=['Ground truth','Proposed','Semantic mapper\nRandom flight',
               'ConvNet\nFlight samples','ConvNet\nSpatial samples','Kriging\nFlight samples']
    width=cfg['data']['nx']*cfg['data']['grid-spacing-m']
    for row,(label,values) in enumerate(panels):
        label_ax=fig.add_subplot(grid[row,0]);label_ax.set_axis_off()
        label_ax.text(.98,.5,row_names[row],ha='right',va='center',fontsize=10,
                      transform=label_ax.transAxes,linespacing=1.5)
        for col,(t,value) in enumerate(zip(times,values)):
            ax=axes[row,col];ax.grid(False)
            im=ax.imshow(value,origin='lower',extent=[0,width,0,width],cmap='turbo',vmin=low,vmax=high,rasterized=True)
            ax.set_xticks([0,width/2,width]);ax.set_yticks([0,width/2,width]);ax.tick_params(labelsize=6,length=2)
            if row==0:
                snap=snapshots['proposed'][t];active=snap['true_source_active']
                # Time and source count identify the columns; they are data
                # labels, retained when narrative captions leave the artwork.
                ax.text(.5,1.04,f'{t:g} s | {int(active.sum())} source(s)',ha='center',va='bottom',
                    transform=ax.transAxes,fontsize=9)
                xy=snap['true_source_xy_m'][active]
                if len(xy):ax.scatter(xy[:,0],xy[:,1],marker='x',s=14,c='black',linewidths=.8)
            if col==0:ax.set_ylabel('Y (m)',fontsize=7)
            else:ax.set_yticklabels([])
            if row<5:ax.set_xticklabels([])
            else:ax.set_xlabel('X (m)',fontsize=7)
    fig.colorbar(im,ax=axes.ravel().tolist(),fraction=.014,pad=.008,label='RSS (dBm)')
    finish(fig,Path(folder)/'long_sequence_six_rows')
    frame_rows=[]
    for m in order:
        for t in times:
            s=snapshots[m][t];frame_rows.append(dict(method=m,sequence=name,seed=seed,time_s=t,
                rmse_db=float(np.sqrt(np.mean((s['predicted_maps_dbm'][0]-s['true_maps_dbm'][0])**2)))))
    write_csv(Path(folder)/'long_sequence_frames.csv',frame_rows)


def role_value_figure(root,cfg,sim):
    root=Path(root);source=root/'03_planning_closed_loop/closed_loop/episodes/proposed'
    files=sorted(source.glob('*/seed_*/frame_*.npz'));snapshots=[]
    for f in files:
        with np.load(f) as a:
            if 'outgoing_paths_yx' in a:snapshots.append((f,{k:a[k] for k in a.files}))
    if not snapshots:return
    target=sim['paper'].get('value-map-time-s',65.)
    file,snap=min(snapshots,key=lambda x:abs(float(x[1]['time_s'])-target))
    # Snapshots contain the value field used to issue the outgoing command at
    # this decision.  Collapse source slots and select the +5 s forecast plane
    # so both panels show the same physical target used by the planner.
    explorer=np.asarray(snap['explorer_value'])[-1]
    trackers=np.asarray(snap['tracker_values'])
    if trackers.ndim==5:       # [source, batch, horizon, H, W]
        tracking=np.max(trackers[:,0,-1],axis=0)
    elif trackers.ndim==4:     # [source, horizon, H, W]
        tracking=np.max(trackers[:,-1],axis=0)
    elif trackers.ndim==3:     # already [horizon, H, W]
        tracking=np.max(trackers[-1],axis=0)
    else:tracking=np.zeros_like(explorer)
    paths=snap['outgoing_paths_yx'];roles=snap['outgoing_roles'];spacing=cfg['data']['grid-spacing-m']
    height=snap['building_height_m'];h,w=height.shape;extent=[0,w*spacing,0,h*spacing]
    fig,axes=plt.subplots(1,2,figsize=(11,4.9),layout='constrained')
    for i,(ax,field) in enumerate(zip(axes,[explorer,tracking])):
        vmax=max(float(field.max()),1e-8)
        ax.grid(False);im=ax.imshow(np.asarray(field),origin='lower',extent=extent,cmap='magma',vmin=0,vmax=vmax)
        ax.contour((np.arange(w)+.5)*spacing,(np.arange(h)+.5)*spacing,height>0,levels=[.5],colors='0.65',linewidths=.5)
        selected=0
        for u,path in enumerate(paths):
            if (roles[u]>=0)!=(i==1):continue
            xy=(path[:,[1,0]]+.5)*spacing
            ax.plot(xy[:,0],xy[:,1],color=COLORS[u%len(COLORS)],lw=1.5,label=f'UAV {u+1}')
            ax.scatter(xy[0,0],xy[0,1],s=30,color=COLORS[u%len(COLORS)],marker=MARKERS[u%len(MARKERS)],edgecolor='white',linewidth=.5)
            ax.annotate('',xy=xy[-1],xytext=xy[-4],arrowprops=dict(arrowstyle='->',color=COLORS[u%len(COLORS)],lw=1.4));selected+=1
        probs=snap['source_exists'][-1];sources=snap['source_xy_m'][-1]
        present=probs>cfg['online'].get('source-existence-threshold',.5)
        if present.any():ax.scatter(*sources[present].T,marker='x',color='cyan',s=45,label='Estimated source')
        if selected==0:ax.text(.5,.04,'No UAV assigned to this role',color='white',ha='center',transform=ax.transAxes,fontsize=8)
        ax.set(xlabel='X (m)',ylabel='Y (m)',xlim=extent[:2],ylim=extent[2:])
        ax.legend(fontsize=7,ncol=2,loc='upper center',bbox_to_anchor=(.5,-.15))
        fig.colorbar(im,ax=ax,fraction=.037,pad=.025,label='Weighted normalized risk')
    t=float(snap['time_s']);_stamp(axes,[f'Explorer value, command at {t:g} s',f'Tracker value, command at {t:g} s'])
    finish(fig,root/'03_planning_closed_loop/role_value_fields')
    from closedloop2d.e2e.settings import save_json
    save_json(root/'03_planning_closed_loop/value_field_metadata.json',dict(snapshot=str(file.relative_to(root)),
        time_s=t,field='forecast at +5 s; path score interpolates current/+5 s risk',trackers='maximum over source-specific fields',
        normalization='fixed model risk scales and learned alpha; separate explicitly labelled color ranges',roles=roles.tolist()))


def bo_figure(root):
    root=Path(root);search=root/'03_planning_closed_loop/search/bo'
    if not (search/'trials.json').exists() or not (search/'parameters.json').exists():return
    trials=json.loads((search/'trials.json').read_text(encoding='utf-8'))['trials']
    final=json.loads((search/'parameters.json').read_text(encoding='utf-8'))
    if not trials:return
    x=np.array([r['parameters'] for r in trials]);y=np.array([r['cost'] for r in trials])
    n=np.array([r.get('trial',i) for i,r in enumerate(trials)])
    feasible=np.array([r.get('metrics',{}).get('feasible',r['cost']<1000) for r in trials],bool)
    shown=np.where(feasible,y,np.nan)
    incumbent=np.minimum.accumulate(np.where(feasible,y,np.inf));incumbent[~np.isfinite(incumbent)]=np.nan
    fig,axes=plt.subplots(1,3,figsize=(15,4.6),layout='constrained')
    curve(axes[0],n,shown,'Feasible trial cost',index=1);curve(axes[0],n,incumbent,'Best feasible cost',index=0)
    if (~feasible).any():axes[0].plot(n[~feasible],np.full((~feasible).sum(),.97),'x',color='gray',transform=axes[0].get_xaxis_transform(),label='Infeasible (penalty 1000)')
    axes[0].set(xlabel='BO trial',ylabel='Measured training task cost');axes[0].legend(fontsize=8)
    sc=axes[1].scatter(x[feasible,0],x[feasible,1],c=y[feasible],cmap='viridis',s=50,edgecolor='white')
    if (~feasible).any():axes[1].scatter(x[~feasible,0],x[~feasible,1],marker='x',color='gray',label='Infeasible')
    for trial,p in zip(n,x):axes[1].annotate(str(trial),p,xytext=(3,3),textcoords='offset points',fontsize=7)
    axes[1].scatter(final['risk_mix_alpha'],final['gate_threshold'],marker='*',s=170,facecolor='none',edgecolor='red',label='Validation selected')
    axes[1].set(xlabel='Risk mixture alpha',ylabel='Gate threshold theta',xlim=(-.05,1.05),ylim=(-.05,1.05));axes[1].legend(fontsize=8)
    fig.colorbar(sc,ax=axes[1],label='Measured training cost',fraction=.045)
    candidates=final['finalists'];positions=np.arange(len(candidates))
    training=[]
    for r in candidates:
        matches=[t['cost'] for t in trials if np.allclose(t['parameters'],r['parameters'],atol=1e-10,rtol=0)]
        value=r.get('cost',matches[0] if matches else float('nan'))
        training.append(value if value<1000 else float('nan'))
    axes[2].bar(positions-.17,training,.34,color=COLORS[0],label='Training')
    axes[2].bar(positions+.17,[r['validation_cost'] for r in candidates],.34,color=COLORS[1],label='Validation')
    axes[2].set_xticks(positions,[str(r['trial']) for r in candidates]);axes[2].set(xlabel='Shortlisted trial / default',ylabel='Task cost');axes[2].legend(fontsize=8)
    _stamp(axes,['Observed optimization','Tested parameter pairs','Held-out validation selection'])
    finish(fig,root/'03_planning_closed_loop/bo_optimization_summary')


def event_lines(axes,cfg):
    phases=cfg.get('_paper_events',{}).get('phases',[])
    for ax in np.asarray(axes).flat:
        for phase in phases[1:]:ax.axvline(phase['time-s'],ls=':',color='0.5',lw=.8,alpha=.7)


def ablation_figure(summary,sim,folder):
    fig,axes=plt.subplots(1,3,figsize=(14,4.5),layout='constrained')
    metrics=[('current_rmse_db','Current-map RMSE (dB)'),('total_complex_channel_uses','Cumulative uplink complex uses'),('objective','Mean task cost')]
    short={'proposed':'Full method','default':'Default parameters','no_gate':'No gate','no_source':'No source risk',
           'no_map':'No map risk','no_history':'Current interval only','no_coverage':'No coverage discount'}
    labels=[short.get(r['method'],_label(r['method'])) for r in summary];x=np.arange(len(summary))
    for ax,(metric,label) in zip(axes,metrics):
        for i,r in enumerate(summary):
            value=r[metric];lo=r[metric+'_lo'];hi=r[metric+'_hi']
            if metric=='objective' and r['completion_fraction']<1:
                # An incomplete episode is penalized in the recorded objective.
                # Keep it visible without flattening all feasible task costs.
                ax.plot(i,.94,'x',color=COLORS[_index(r['method'])%len(COLORS)],
                        transform=ax.get_xaxis_transform(),markersize=7)
                ax.text(i,.88,f'{value:.2f}\nfailed',ha='center',va='top',fontsize=8,
                        transform=ax.get_xaxis_transform())
                continue
            ax.bar(i,value,color=COLORS[_index(r['method'])%len(COLORS)],width=.68)
            ax.errorbar(i,value,yerr=[[max(0,value-lo)],[max(0,hi-value)]],fmt='none',color='0.2',capsize=3)
        ax.set_xticks(x,labels,rotation=35,ha='right',fontsize=8);ax.set_ylabel(label)
    _stamp(axes,['Accuracy','Actual transmission','Overall objective']);finish(fig,Path(folder)/'ablation_summary')


def planner_figure(records,probes,sim,folder):
    labels={'proposed':'Proposed risk planner','ppo':'PPO','map_greedy':'Map-risk greedy','random':'Random'}
    methods=list(labels);fig,axes=plt.subplots(1,3,figsize=(15,4.6),layout='constrained')
    latencies=[];gain_groups=[];gain_positions=[];summary=[]
    for i,method in enumerate(methods):
        group=[r for r in records if r['method']==method]
        times=sorted({row['time_s'] for r in group for row in r['rows']})
        stats=[_interval([row for r in group for row in r['rows'] if row['time_s']==t],'current_mse_db2',sim,True) for t in times]
        if times:curve(axes[0],times,[v[0] for v in stats],labels[method],index=i,lo=[v[1] for v in stats],hi=[v[2] for v in stats])
        gains=[r['path_gain_db2'] for r in probes if r['method']==method and r.get('path_gain_db2') is not None]
        if gains:gain_groups.append(gains);gain_positions.append(i)
        ms=[row['planning_ms'] for r in group for row in r['rows'][:-1] if row.get('planning_ms') is not None]
        median=float(np.median(ms)) if ms else float('nan');p95=float(np.quantile(ms,.95)) if ms else float('nan')
        latencies.append((median,p95));summary.append(dict(method=method,planning_median_ms=median,planning_p95_ms=p95,
            paired_states=len(gains),mean_path_gain_db2=float(np.mean(gains)) if gains else None,
            completed_episodes=sum(r['summary']['completed'] for r in group),total_episodes=len(group)))
    axes[0].set(xlabel='Decision time (s)',ylabel='Current-map RMSE (dB)');axes[0].legend(fontsize=8)
    if gain_groups:axes[1].boxplot(gain_groups,positions=gain_positions,widths=.55,showfliers=True,flierprops={'markersize':2})
    axes[1].axhline(0,ls=':',color='0.4');axes[1].set_ylabel(r'Paired next-map MSE reduction (dB$^2$)')
    x=np.arange(len(methods));axes[2].bar(x-.17,[v[0] for v in latencies],.34,color=COLORS[0],label='Median')
    axes[2].bar(x+.17,[v[1] for v in latencies],.34,color=COLORS[1],label='95th percentile');axes[2].set_ylabel('Server planning time (ms)');axes[2].legend(fontsize=8)
    for ax in axes[1:]:ax.set_xticks(x,list(labels.values()),rotation=20,ha='right',fontsize=8)
    _stamp(axes,['Equal communication: full upload','Same-state one-step path value','Decision latency'])
    finish(fig,Path(folder)/'planner_performance');write_csv(Path(folder)/'planner_summary.csv',summary)


def generate(cfg,sim,root):
    root=Path(root);baseline_convergence(root,cfg)
    from .loss_figures import training_losses
    training_losses(root,cfg)
    for mode,category in [('closed_loop','03_planning_closed_loop'),('tradeoff','02_semantic_communication'),('ablation','04_ablation')]:
        folder=root/category/mode;path=folder/'records.json'
        if path.exists():system_figures(json.loads(path.read_text(encoding='utf-8')),cfg,sim,folder,mode)
    for mode,category in [('evaluate','01_accuracy'),('snr','02_semantic_communication')]:
        folder=root/category/mode;rows=[];risks=[]
        for path in sorted(folder.glob('*_snr*_seed*.json')):
            result=json.loads(path.read_text(encoding='utf-8'));rows.extend(result['rows']);risks.extend(result.get('riskrows',[]))
        if rows:window_figures(rows,risks,cfg,sim,folder,mode)
    planner_root=root/'03_planning_closed_loop/planners'
    if (planner_root/'records.json').exists():
        planner_figure(json.loads((planner_root/'records.json').read_text(encoding='utf-8')),
            json.loads((planner_root/'paired_path_values.json').read_text(encoding='utf-8')),sim,planner_root)
    role_value_figure(root,cfg,sim);bo_figure(root)
