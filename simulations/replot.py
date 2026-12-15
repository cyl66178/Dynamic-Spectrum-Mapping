"""Figure regeneration from cached measurements; no model inference required."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from .common import read_csv,LABELS
from .evaluation import plot_windows,plot_risks
from .episodes import plot_episodes,render_flight
from .style import maps_panel
from .layout import result_root


def replot(cfg,sim,root):
    from .convergence import convergence
    if (Path(cfg['paths']['run'])/'joint/training_history.csv').exists():convergence(cfg,sim,result_root(root,'convergence'))
    for name in ['evaluate','snr','ablation_models']:
        folder=result_root(root,name)/name
        if not (folder/'window_metrics.csv').exists():continue
        rows=[]
        for row in read_csv(folder/'window_metrics.csv'):
            parsed={}
            for key,value in row.items():
                try:parsed[key]=float(value) if value else None
                except (ValueError,TypeError):parsed[key]=value
            rows.append(parsed)
        plot_windows(rows,cfg,sim,folder,'snr' if name=='snr' else name)
        pictures={}
        for path in folder.glob('*_rayleigh_snr*_seed*.npz'):
            if f'snr{cfg["training"]["validation-snr-db"]:g}_seed{sim["evaluation"]["seeds"][0]}' not in path.stem:continue
            method=path.stem.split('_rayleigh_')[0]
            with np.load(path) as arrays:
                for key in arrays.files:pictures[f'{method}:{key}']=arrays[key]
        times=sorted({int(k.rsplit('_',1)[1]) for k in pictures if ':truth_' in k})
        if times:
            methods=list(dict.fromkeys(k.split(':')[0] for k in pictures));truth=[pictures[f'{methods[0]}:truth_{t}'] for t in times]
            values=[('Ground truth',truth)]+[(LABELS.get(m,m),[pictures[f'{m}:pred_{t}'] for t in times]) for m in methods]
            maps_panel(values,times,cfg,sim,folder/'map_comparison')
        path=folder/'risk_samples.csv'
        if path.exists():
            risks=read_csv(path)
            for row in risks:
                for key in ['predicted','squared_error']:row[key]=float(row[key])
            plot_risks(risks,pictures,times,cfg,sim,folder)
    for mode in ['closed_loop','long_sequence','ablation','tradeoff','scalability','robustness']:
        folder=result_root(root,mode)/mode;records=[]
        for path in folder.glob('episodes/*/*/seed_*/result.json'):
            saved=json.loads(path.read_text(encoding='utf-8'));label=path.parents[2].name
            metadata=saved.get('plot_metadata',{'method':label.split('_')[0]})
            records.append((label,saved['summary'],saved['rows'],metadata))
        if not records:continue
        if mode=='tradeoff':
            for comparison in ['fixed','role_risk','semantic_gate']:
                selected=[r for r in records if r[3].get('comparison')==comparison]
                if selected:plot_episodes(selected,cfg,sim,folder/comparison,'budget')
        elif mode=='scalability':plot_episodes(records,cfg,sim,folder,'fleet')
        elif mode=='robustness':
            for key in ['loss','measurement_noise','localization_noise','downlink_loss','uplink_burst']:
                selected=[r for r in records if r[3].get('sweep')==key]
                if selected:plot_episodes(selected,cfg,sim,folder/key,None if key=='uplink_burst' else key)
        else:plot_episodes(records,cfg,sim,folder)
        if mode=='scalability':
            source_records=[]
            for path in folder.glob('source_episodes/*/*/seed_*/result.json'):
                saved=json.loads(path.read_text(encoding='utf-8'));label=path.parents[2].name
                count=int(label.rsplit('sources',1)[1])
                source_records.append((label,saved['summary'],saved['rows'],{'method':label.split('_')[0],'source_count':count}))
            if source_records:plot_episodes(source_records,cfg,sim,folder/'source_counts','source_count')
    import matplotlib.pyplot as plt
    from .style import curve,finish
    trials={}
    for algorithm in sim['search']['algorithms']:
        path=result_root(root,'search')/'search'/algorithm/'trials.json'
        if path.exists():trials[algorithm]=json.loads(path.read_text(encoding='utf-8'))['trials']
    if trials:
        fig,ax=plt.subplots(figsize=(6.5,4.3),layout='constrained')
        for i,(algorithm,records) in enumerate(trials.items()):
            curve(ax,np.arange(1,len(records)+1),np.minimum.accumulate([r['cost'] for r in records]),algorithm.upper(),index=i)
        ax.set(xlabel='Closed-loop parameter trials',ylabel='Best observed training cost J',title='Equal-budget parameter search');ax.legend()
        finish(fig,result_root(root,'search')/'search/search_convergence')
