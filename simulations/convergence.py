"""Read completed CSV rows, plot task accuracy separately from risk objectives."""
from __future__ import annotations
import csv
import copy
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from closedloop2d.e2e.settings import save_json
from .common import write_csv
from .style import curve,finish


def convergence(cfg,sim,root):
    cfg=copy.deepcopy(cfg)
    config_file=Path(cfg['paths']['run'])/'joint/config.json'
    if config_file.exists():
        # Base and adaptation runs have different warm-ups and epoch budgets.
        cfg['training']=json.loads(config_file.read_text(encoding='utf-8'))['training']
    path=Path(cfg['paths']['run'])/'joint/training_history.csv'
    if not path.exists():raise FileNotFoundError(f'No completed epoch history: {path}')
    with path.open(encoding='utf-8-sig',newline='') as stream:
        reader=csv.DictReader(stream);rows=[]
        for row in reader:
            try:parsed={k:float(v) for k,v in row.items() if k is not None and v is not None and v!=''}
            except ValueError:continue
            if all(key in parsed for key in ['epoch','train_map_mse_db2','val_map_mse_db2']):rows.append(parsed)
    if not rows:raise ValueError('No complete history rows with map metrics')
    folder=root/'convergence';folder.mkdir(parents=True,exist_ok=True);write_csv(folder/'training_history.csv',rows)
    x=[r['epoch'] for r in rows];fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for i,split in enumerate(['train','val']):
        for j,(key,label) in enumerate([('map_mse_db2','Output horizons'),('map_mse_t0_db2','Current map')]):
            full=f'{split}_{key}'
            if all(full in r for r in rows):curve(axes[0],x,np.sqrt([r[full] for r in rows]),f'{split.capitalize()} {label}',index=i*2+j)
    for i,k in enumerate([1,3,5]):
        key=f'val_map_mse_t{k}_db2'
        if all(key in r for r in rows):curve(axes[1],x,np.sqrt([r[key] for r in rows]),f'Validation +{k} s',index=i)
    for ax in axes:
        ax.axvline(cfg['training']['risk-warmup-epochs']+.5,color='gray',linestyle=':',label='Risk training starts')
        ax.set(xlabel='Epoch',ylabel='Map RMSE (dB)');ax.legend()
    finish(fig,folder/'map_convergence')
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for ax,task in zip(axes,['map','source']):
        for i,split in enumerate(['train','val']):
            key=f'{split}_{task}_risk_loss'
            if all(key in r for r in rows):curve(ax,x,[r[key] for r in rows],split.capitalize(),index=i)
        ax.set(xlabel='Epoch',ylabel='Risk supervision loss',title=f'{task.capitalize()} risk');ax.legend()
    finish(fig,folder/'risk_convergence')
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for i,split in enumerate(['train','val']):
        key=f'{split}_source_mse_m2'
        if all(key in r for r in rows):curve(axes[0],x,np.sqrt([r[key] for r in rows]),split.capitalize(),index=i)
        key=f'{split}_count_mae'
        if all(key in r for r in rows):curve(axes[1],x,[r[key] for r in rows],split.capitalize(),index=i)
    axes[0].set(xlabel='Epoch',ylabel='Source position RMSE (m)')
    axes[1].set(xlabel='Epoch',ylabel='Source count MAE')
    for ax in axes:ax.legend()
    finish(fig,folder/'source_convergence')
    from closedloop2d.e2e.curriculum import full_training_epoch
    eligible=[r for r in rows if r['epoch']>=full_training_epoch(cfg)]
    best=min(eligible or rows,key=lambda r:r['val_map_mse_db2'])
    report={'best_completed_epoch':int(best['epoch']),'best_validation_rmse_db':best['val_map_mse_db2']**.5,
            'epochs_since_best':int(rows[-1]['epoch']-best['epoch']),
            'note':'Two adjacent epochs show direction, not persistent overfitting. Official model.pt also observes risk-stage selection rules.'}
    save_json(folder/'diagnosis.json',report)
    print(f'[convergence] {report}',flush=True)
    adaptation=Path(cfg['paths']['run'])/'adaptation'
    if (adaptation/'joint/training_history.csv').exists():
        local=copy.deepcopy(cfg);local['paths']['run']=str(adaptation)
        convergence(local,sim,root/'adaptation')
    return report
