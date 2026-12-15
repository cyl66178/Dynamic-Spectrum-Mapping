"""Render saved rollouts without model inference or another flight simulation."""
from __future__ import annotations
import csv
import html
import json
from pathlib import Path
import numpy as np


def render_episode(folder,cfg):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    folder=Path(folder)
    saved=folder.parent.parent/'evaluation_settings.json'
    if saved.exists():
        local_paths=cfg['paths'];cfg=json.loads(saved.read_text(encoding='utf-8'))['config'];cfg['paths']=local_paths
    frames=sorted(folder.glob('frame_*.npz'))
    if not frames:raise FileNotFoundError(f'No snapshots in {folder}; set online.render-every > 0')
    from .plot_scale import episode_rss_limits
    rss_low,rss_high=episode_rss_limits(frames)
    target=folder/'visualizations';target.mkdir(exist_ok=True)
    from .settings import observation_root
    name=folder.parent.name;cache=observation_root(cfg)/name
    heights=np.load(cache/'building_height_m.npy',mmap_mode='r') if (cache/'building_height_m.npy').exists() else None
    spacing=cfg['data']['grid-spacing-m'];width=cfg['data']['nx']*spacing;extent=[0,width,0,width]
    colors=plt.get_cmap('tab10').colors
    panels=[]
    def scene(ax):
        if heights is not None and np.any(heights):
            ax.contour((np.arange(heights.shape[1])+.5)*spacing,(np.arange(heights.shape[0])+.5)*spacing,
                       heights>0,levels=[.5],colors='white',linewidths=.5,alpha=.75)
        ax.set(xlabel='x (m)',ylabel='y (m)',xlim=(0,width),ylim=(0,width))
    for file in frames:
        with np.load(file) as data:a={k:data[k] for k in data.files}
        if heights is None and 'building_height_m' in a:heights=a['building_height_m']
        time=int(a.get('time_s',int(file.stem.split('_')[-1])))
        pred=a['predicted_maps_dbm'];truth=a['true_maps_dbm'];err=np.abs(pred-truth)
        offsets=a.get('forecast_seconds',np.arange(len(pred)))
        fig,axes=plt.subplots(2,4,figsize=(16,8),constrained_layout=True)
        error_max=max(5.,float(np.quantile(err,.99)))
        for row,k in enumerate([0,len(pred)-1]):
            seconds=int(offsets[k])
            layers=[truth[k],pred[k],err[k],a['map_risk_db2'][k] if k==0 else a['source_risk_map_m2'][k]]
            titles=[f'Truth t+{seconds}s',f'Estimate t+{seconds}s',f'Absolute error t+{seconds}s',
                    'Map error risk' if k==0 else 'Source position risk field']
            for j,(layer,title) in enumerate(zip(layers,titles)):
                ax=axes[row,j];lo,hi=(rss_low,rss_high) if j<2 else (0,error_max) if j==2 else (0,max(float(layer.max()),1e-6))
                image=ax.imshow(layer,origin='lower',extent=extent,cmap='turbo' if j<2 else 'magma',vmin=lo,vmax=hi)
                scene(ax);ax.set_title(title)
                fig.colorbar(image,ax=ax,shrink=.75,label='dBm' if j<2 else 'dB' if j==2 else 'dB²' if k==0 else 'm²')
                if j<2:
                    for u,path in enumerate(a['paths_yx']):
                        xy=(path[:,::-1]+.5)*spacing
                        ax.plot(xy[:,0],xy[:,1],color=colors[u%10],lw=1,alpha=.8)
                        ax.scatter(*xy[-1],color=colors[u%10],s=16)
                    if j==1:
                        mask=a['source_exists'][k]>.5
                        xy=a['source_xy_m'][k][mask]
                        if len(xy):ax.scatter(xy[:,0],xy[:,1],marker='x',color='lime',s=65,linewidths=2)
                    elif 'true_source_xy_m' in a:
                        xy=a['true_source_xy_m'][k][a['true_source_active'][k].astype(bool)]
                        if len(xy):ax.scatter(xy[:,0],xy[:,1],marker='x',color='lime',s=65,linewidths=2)
        rmse=np.sqrt(np.mean((pred-truth)**2,axis=(1,2)))
        fig.suptitle(f'{name} | t={time}s | current RMSE={rmse[0]:.2f} dB | +5s RMSE={rmse[-1]:.2f} dB | uploads={int(a["upload"].sum())}/{len(a["upload"])}\nColored lines: last 5s flight; green crosses: true / estimated sources')
        output=target/(file.stem+'.png');fig.savefig(output,dpi=110);plt.close(fig);panels.append(output)
        # Six timestamps share one RSS scale, so temporal prediction is directly visible.
        fig,axes=plt.subplots(2,len(pred),figsize=(max(9,3*len(pred)),6),constrained_layout=True)
        for k,seconds in enumerate(offsets):
            for r,array in enumerate([truth,pred]):
                im=axes[r,k].imshow(array[k],origin='lower',extent=extent,cmap='turbo',vmin=rss_low,vmax=rss_high)
                axes[r,k].set_title(('Truth' if r==0 else 'Estimate')+f' +{seconds}s');axes[r,k].set_xticks([]);axes[r,k].set_yticks([])
        fig.colorbar(im,ax=axes.ravel().tolist(),shrink=.8,label='dBm');fig.suptitle(f't={time}s; RMSE at output horizons: '+', '.join(f'{v:.2f}' for v in rmse)+' dB')
        fig.savefig(target/(file.stem+'_forecast.png'),dpi=100);plt.close(fig)
    path_file=folder/'flown_paths.npz'
    if path_file.exists():
        with np.load(path_file) as a:paths=a['paths_yx'];packets=a['real_packets']
        fig,axes=plt.subplots(2,4,figsize=(15,8),constrained_layout=True)
        for u,ax in enumerate(axes.ravel()):
            if u>=paths.shape[1]:ax.set_visible(False);continue
            ax.imshow(truth[0],origin='lower',extent=extent,cmap='Greys',alpha=.3,vmin=rss_low,vmax=rss_high);scene(ax)
            xy=(paths[:,u].reshape(-1,2)[:,::-1]+.5)*spacing
            ax.plot(xy[:,0],xy[:,1],color=colors[u%10],lw=.8)
            dots=ax.scatter(xy[:,0],xy[:,1],c=np.linspace(5,5*len(paths),len(xy)),s=2,cmap='viridis')
            ax.scatter(*xy[0],marker='o',color='green',s=50);ax.scatter(*xy[-1],marker='X',color='red',s=50)
            ax.set_title(f'UAV {u+1}: {int(packets[:,u].sum())}/{len(paths)} uploads')
        fig.colorbar(dots,ax=[a for a in axes.ravel() if a.get_visible()],shrink=.6,label='Time (s)')
        fig.suptitle('Executed UAV trajectories: green=start, red=end')
        fig.savefig(target/'trajectories.png',dpi=130);plt.close(fig)
    history=folder/'history.csv'
    if history.exists():
        with history.open(encoding='utf-8') as stream:rows=list(csv.DictReader(stream))
        times=[float(r['time_s']) for r in rows]
        fig,axes=plt.subplots(2,1,figsize=(11,6),sharex=True,constrained_layout=True)
        for k,marker in zip([k for k in [0,1,5] if f'mse_t{k}_db2' in rows[0]],['o','s','^']):axes[0].plot(times,[float(r[f'mse_t{k}_db2'])**.5 for r in rows],label=f'+{k}s',marker=marker,markersize=3)
        axes[0].set(ylabel='Map RMSE (dB)');axes[0].legend();axes[0].grid(alpha=.25)
        axes[1].step(times,[float(r['upload_fraction']) for r in rows],where='mid');axes[1].set(xlabel='Time (s)',ylabel='Upload fraction',ylim=(-.05,1.05));axes[1].grid(alpha=.25)
        if 'history_seconds' not in rows[0]:axes[0].axvspan(0,cfg['observations']['history']*5-5,color='gray',alpha=.15,label='Warm-up')
        fig.savefig(target/'metrics.png',dpi=130);plt.close(fig)
        if 'history_seconds' in rows[0]:
            fig,ax=plt.subplots(3,1,figsize=(10,9),sharex=True,constrained_layout=True)
            ax[0].plot(times,[float(r['mse_t0_db2'])**.5 for r in rows],'o-',label='Accumulated memory',markersize=3)
            if 'short_mse_t0_db2' in rows[0]:
                ax[0].plot(times,[float(r['short_mse_t0_db2'])**.5 for r in rows],'s--',label='Recent history only (same flight)',markersize=3)
            ax[0].set_ylabel('Current map RMSE (dB)');ax[0].legend()
            ax[1].plot(times,[float(r['memory_coverage_fraction']) for r in rows],'^-',markersize=3)
            ax[1].set(ylabel='Received coverage fraction',ylim=(0,1))
            ax[2].plot(times,[float(r['history_seconds']) for r in rows],'d-',markersize=3)
            ax[2].set(xlabel='Flight time (s)',ylabel='Retained history (s)')
            for a in ax:a.grid(alpha=.25)
            fig.suptitle('Causal memory accumulation from takeoff (startup included)')
            for ext in ['png','pdf']:fig.savefig(target/f'memory_accumulation.{ext}',dpi=140)
            plt.close(fig)
    if cfg['online'].get('save-animation',True):
        images=[]
        for p in panels:
            with Image.open(p) as im:
                im.thumbnail((1000,550));images.append(im.convert('RGB').copy())
        images[0].save(target/'mapping.gif',save_all=True,append_images=images[1:],duration=650,loop=0)
        for im in images:im.close()
    sources=','.join('"'+html.escape(p.name)+'"' for p in panels)
    (target/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Closed-loop mapping</title>'
        '<style>body{font:16px sans-serif;max-width:1500px;margin:20px auto}img{max-width:100%}input{width:70%}</style>'
        f'<h2>{html.escape(name)} — continuous mapping</h2><input id="slider" type="range" min="0" max="{len(panels)-1}" value="0"><span id="label"></span>'
        '<img id="frame"><p><a id="forecast">Prediction horizons</a> · <a href="trajectories.png">UAV trajectories</a> · <a href="metrics.png">RMSE / uploads</a></p>'
        +('<p><a href="memory_accumulation.png">Memory accumulation / same-flight short-history comparison</a></p>' if (target/'memory_accumulation.png').exists() else '')+
        f'<script>const files=[{sources}],s=document.getElementById("slider");function update(){{document.getElementById("frame").src=files[s.value];document.getElementById("label").textContent=files[s.value];document.getElementById("forecast").href=files[s.value].replace(".png","_forecast.png");}}s.oninput=update;update();</script>',encoding='utf-8')
    print(f'[visualize] {target / "index.html"}',flush=True)
    return target


def render_run(cfg):
    root=Path(cfg['paths']['run'])/cfg['online'].get('output-directory','closed_loop')
    folders=sorted({p.parent for p in root.rglob('frame_*.npz')})
    if not folders:raise FileNotFoundError(f'No saved closed-loop snapshots below {root}; run closed_loop with online.render-every > 0')
    for folder in folders:render_episode(folder,cfg)
    render_overview(cfg)


def render_overview(cfg):
    """One entry page for all policies and seeds, with directly comparable metrics."""
    root=Path(cfg['paths']['run'])/cfg['online'].get('output-directory','closed_loop')
    rows=[]
    for file in sorted(root.glob('*/*/seed_*/summary.json')):
        a=json.loads(file.read_text(encoding='utf-8'));folder=file.parent
        rows.append(dict(mode=folder.parent.parent.name,sequence=a['sequence'],seed=a['seed'],
            current_rmse_db=a['current_mse_db2']**.5,mean_rmse_db=a['mean_mse_db2']**.5,
            upload_fraction=a['upload_fraction'],objective=a['objective'],steps=a['steps'],
            page=(folder/'visualizations/index.html').relative_to(root).as_posix()))
    if not rows:return
    with (root/'comparison.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    body=''.join('<tr><td>'+html.escape(r['mode'])+'</td><td>'+html.escape(r['sequence'])+
        f'</td><td>{r["seed"]}</td><td>{r["steps"]}</td><td>{r["current_rmse_db"]:.3f}</td><td>{r["mean_rmse_db"]:.3f}</td>'+
        f'<td>{r["upload_fraction"]:.1%}</td><td>{r["objective"]:.6f}</td><td><a href="{html.escape(r["page"])}">Maps / trajectories</a></td></tr>' for r in rows)
    (root/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Closed-loop results</title>'
        '<style>body{font:15px sans-serif;margin:25px}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:9px}th{background:#eee}</style>'
        '<h2>Closed-loop evaluation</h2><p>Memory models include startup; legacy runs exclude their configured warm-up. Compare identical sequence, seed and duration.</p>'
        '<table><tr><th>Mode</th><th>Sequence</th><th>Seed</th><th>Decisions</th><th>Current RMSE (dB)</th>'
        '<th>Output-horizon RMSE (dB)</th><th>Upload</th><th>Cost</th><th>Visualization</th></tr>'+body+'</table>',encoding='utf-8')
    print(f'[visualize] overview={root / "index.html"}',flush=True)
    render_memory_overview(root)


def render_memory_overview(root):
    """Aggregate MSE at matching elapsed times, then take the square root."""
    import matplotlib.pyplot as plt
    for mode in Path(root).iterdir():
        if not mode.is_dir():continue
        times={}
        for file in mode.glob('*/seed_*/history.csv'):
            with file.open(encoding='utf-8') as stream:rows=list(csv.DictReader(stream))
            if not rows or 'history_seconds' not in rows[0]:continue
            for row in rows:times.setdefault(float(row['time_s']),[]).append(row)
        if not times:continue
        aggregated=[]
        for t,rows in sorted(times.items()):
            item=dict(time_s=t,episodes=len(rows),current_rmse_db=np.sqrt(np.mean([float(r['current_mse_db2']) for r in rows])),
                coverage_fraction=np.mean([float(r['memory_coverage_fraction']) for r in rows]),
                history_seconds=np.mean([float(r['history_seconds']) for r in rows]))
            if all('short_mse_t0_db2' in r for r in rows):
                item['short_history_rmse_db']=np.sqrt(np.mean([float(r['short_mse_t0_db2']) for r in rows]))
            aggregated.append(item)
        with (mode/'memory_accumulation_mean.csv').open('w',newline='',encoding='utf-8') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(aggregated[0]));writer.writeheader();writer.writerows(aggregated)
        fig,axes=plt.subplots(2,1,figsize=(10,7),sharex=True,constrained_layout=True)
        t=[r['time_s'] for r in aggregated]
        axes[0].plot(t,[r['current_rmse_db'] for r in aggregated],'o-',label='Accumulated memory',markersize=3)
        if 'short_history_rmse_db' in aggregated[0]:
            axes[0].plot(t,[r['short_history_rmse_db'] for r in aggregated],'s--',label='Recent history only (same flights)',markersize=3)
        axes[0].set_ylabel('Map RMSE across episodes (dB)');axes[0].legend()
        axes[1].plot(t,[r['coverage_fraction'] for r in aggregated],'^-',markersize=3)
        axes[1].set(xlabel='Flight time (s)',ylabel='Received coverage fraction',ylim=(0,1))
        for a in axes:a.grid(alpha=.25)
        fig.suptitle('Memory accumulation from takeoff; startup included')
        for ext in ['png','pdf']:fig.savefig(mode/f'memory_accumulation_mean.{ext}',dpi=140)
        plt.close(fig)


def render_search(folder,trials,comparison):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder=Path(folder);x=np.arange(1,len(trials)+1);cost=np.array([r['cost'] for r in trials]);params=np.array([r['parameters'] for r in trials])
    fig,axes=plt.subplots(1,3,figsize=(15,4),constrained_layout=True)
    axes[0].plot(x,cost,'o-',label='Trial');axes[0].plot(x,np.minimum.accumulate(cost),label='Best so far');axes[0].set(xlabel='Trial',ylabel='Training rollout cost');axes[0].legend()
    s=axes[1].scatter(params[:,0],params[:,1],c=cost,cmap='viridis',s=80);axes[1].set(xlabel='Role risk weight alpha',ylabel='Gate threshold theta');fig.colorbar(s,ax=axes[1],label='Cost')
    labels=list(comparison);axes[2].bar(np.arange(len(labels)),[comparison[k]['objective'] for k in labels]);axes[2].set_xticks(np.arange(len(labels)),labels,rotation=20);axes[2].set(ylabel='Validation rollout cost')
    fig.savefig(folder/'optimization.png',dpi=140);plt.close(fig)
