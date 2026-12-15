"""Loss-only convergence, including source estimation; never relabel RMSE as loss."""
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
from closedloop2d.e2e.settings import ROOT,save_json
from simulations.common import read_csv,write_csv
from simulations.style import curve,finish


def training_losses(root,cfg):
    folder=Path(root)/'01_accuracy/convergence';folder.mkdir(parents=True,exist_ok=True)
    mixed=cfg.get('mixed-experiment',{}).get('root')
    run=Path(mixed) if mixed else Path(cfg['paths']['run'])
    if not run.is_absolute():run=ROOT/run
    from closedloop2d.e2e.mixed_config import semantic_folder
    seed_name=(semantic_folder(cfg['model']['jscc']) if cfg['model'].get('semantic-interface')=='task_features_jscc_v1' else 'codec_seed')
    candidates=[('raw',run/'raw_finetune'),('semantic_seed',run/seed_name),('selected',Path(cfg['paths']['run']))]
    summary=run/'alternating_summary.json'
    if summary.exists():
        for i,r in enumerate(json.loads(summary.read_text(encoding='utf-8')).get('rounds',[])):
            if r.get('model'):
                # A downloaded report can contain a foreign absolute root.
                value=str(r['model']).replace('\\','/')
                suffix=value.split('/rounds/',1)[-1]
                stage=run/'rounds'/Path(suffix).parent.parent if '/rounds/' in value else Path(value).parent.parent
                candidates.append((f'adaptation_{i+1}',stage))
    written=[];seen=set()
    for name,stage in candidates:
        path=stage/'joint/training_history.csv'
        if not path.exists() or path.resolve() in seen:continue
        seen.add(path.resolve());rows=read_csv(path)
        if not rows:continue
        stage_cfg=cfg
        if (stage/'joint/config.json').exists():stage_cfg=json.loads((stage/'joint/config.json').read_text(encoding='utf-8'))
        span=stage_cfg['observations']['db-max']+120.;world=stage_cfg['data']['nx']*stage_cfg['data']['grid-spacing-m']
        specs=[('loss',1.,'Total task loss'),('map_mse_t0_db2',span**2,'Current-map MSE loss'),
               ('map_mse_t5_db2',span**2,'Forecast-map MSE loss'),('source_mse_m2',world**2,'Source-position MSE loss'),
               ('existence_loss',1.,'Source-existence BCE'),('map_risk_loss',1.,'Map-risk loss'),
               ('source_risk_loss',1.,'Source-risk loss')]
        if stage_cfg['model'].get('semantic-interface')=='task_features_jscc_v1':
            specs.append(('feature_alignment_loss',1.,'Teacher-feature alignment loss'))
        else:specs.append(('rss_reconstruction_mse_db2',span**2,'RSS-reconstruction MSE loss'))
        fig,axes=plt.subplots(2,4,figsize=(15.5,6.5),layout='constrained');export=[]
        for ax,(metric,scale,title) in zip(axes.flat,specs):
            found=False
            for i,split in enumerate(('train','val')):
                valid=[r for r in rows if r.get(f'{split}_{metric}') not in (None,'')]
                if not valid:continue
                xs=[float(r['epoch']) for r in valid];ys=[float(r[f'{split}_{metric}'])/scale for r in valid]
                curve(ax,xs,ys,'Training' if i==0 else 'Validation',index=i)
                export.extend(dict(epoch=x,split=split,metric=metric,loss=y) for x,y in zip(xs,ys));found=True
            if not found:ax.text(.5,.5,'Not recorded in this checkpoint history',ha='center',va='center',wrap=True,transform=ax.transAxes,fontsize=8)
            ax.set(xlabel='Epoch',ylabel='Loss',title=title)
            if found:ax.legend(fontsize=8)
        finish(fig,folder/f'{name}_losses');write_csv(folder/f'{name}_losses.csv',export)
        written.append(dict(stage=name,source=str(path),figure=f'{name}_losses.png'))
    save_json(folder/'index.json',dict(stages=written,
        normalization='Map and RSS MSE / RSS-range^2; position MSE / world-width^2. Original objective components, not RMSE.'))
