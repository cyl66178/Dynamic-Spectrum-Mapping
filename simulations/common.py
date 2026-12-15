"""Paths, atomic results, paired schedules and episode-level uncertainty."""
from __future__ import annotations
import copy
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from closedloop2d.e2e.settings import ROOT,read_settings,save_json,digest,protocol,observation_root
from closedloop2d.e2e.data import Windows

LABELS={'semantic':'Task semantics','raw':'Raw RSS','pca':'PCA','reconstruction':'RSS reconstruction codec',
    'cnn_gru':'CNN-GRU','kriging':'Ordinary Kriging','no_history':'Without historical GRU',
    'no_fine':'Without fine skips','independent_forecast':'Independent forecasts',
    'fixed':'Predefined paths','random':'Random paths','map_risk':'Map-risk paths',
    'role_risk':'Role-risk paths','joint_risk':'Centralized risk coverage'}
LABELS.update({'static_continuous':'Shared ConvNet + continuous flight',
               'static_spatial':'Shared ConvNet + random spatial samples',
               'ppo':'PPO joint path/upload policy'})
TRAINABLE=['raw','pca','reconstruction','cnn_gru','no_history','no_fine','independent_forecast']

def local_path(value):
    p=Path(value)
    if not p.is_absolute():p=ROOT/p
    p=p.resolve()
    if not p.is_relative_to(ROOT):raise ValueError(f'Path outside project: {p}')
    return p

def read_config(path=None,simulation_path=None,quick=False,tag=None):
    cfg=read_settings(path)
    if simulation_path:sim=json.loads(Path(simulation_path).read_text(encoding='utf-8-sig'))
    elif 'workflow' in cfg:
        sim=copy.deepcopy(cfg['workflow']['simulations'])
        from closedloop2d.e2e.codec import stage_config
        cfg=stage_config(cfg,'semantic')
    else:raise ValueError('Specify --simulation-settings for legacy test configurations')
    if quick:
        sim['evaluation'].update({'long-sequence-times-s':[5,10,15,20,25,30],'seeds':[101],'windows-per-sequence':4,'max-sequences':1,'snr-db':[0,10]})
        sim['online'].update({'seeds':[101],'max-steps':max(6,cfg['observations']['history']+2),
            'thresholds':[0.,.2],'upload-fractions':[.5,1.], 'fleets':[2,8],
            'loss-rates':[0.,.1],'measurement-noise-db':[0,2],'localization-noise-m':[0,2],
            'outage-interval-s':[20,25],'downlink-loss-rates':[0.,.1]})
        sim['search'].update({'trials':3,'initial-trials':2,'training-sequences':1,
            'validation-sequences':1,'seeds':[701],'steps':max(6,cfg['observations']['history']+2),'finalists':1})
        sim['kriging']['validation-windows']=2
    if sim['search']['objective'] not in ['current','six_time']:raise ValueError('search.objective: current or six_time')
    if sim['search']['communication-normalization'] not in ['upload_fraction','full_raw_channel_uses']:
        raise ValueError('communication-normalization: upload_fraction or full_raw_channel_uses')
    if not sim['evaluation']['seeds'] or not sim['online']['seeds']:raise ValueError('At least one evaluation seed required')
    root=Path(cfg['paths']['run'])/sim['output-name']/(tag or ('quick' if quick else 'main'))
    if not root.resolve().is_relative_to(ROOT):raise ValueError('Simulation output must stay inside the project')
    root.mkdir(parents=True,exist_ok=True)
    return cfg,sim,root

def checkpoint_path(cfg,method):
    if method in ('static_continuous','static_spatial','ppo') and cfg.get('_simulation-result-root'):
        return Path(cfg['_simulation-result-root'])/'baselines'/method/'model.pt'
    if method=='raw' and cfg['model'].get('architecture')=='rss_transformer_convgru_v6' and 'workflow' in cfg:
        return Path(cfg.get('_simulation-raw-checkpoint',Path(cfg['paths']['run'])/'inputs/raw_model.pt'))
    if method=='semantic' and cfg.get('_simulation-main-checkpoint'):
        return Path(cfg['_simulation-main-checkpoint'])
    if method=='semantic':
        from closedloop2d.e2e.settings import task_checkpoint
        return task_checkpoint(cfg)
    if method!='semantic' and cfg.get('_simulation-baseline-root'):
        return Path(cfg['_simulation-baseline-root'])/method/'joint/model.pt'
    return Path(cfg['paths']['run'])/('joint/model.pt' if method=='semantic' else f'paper_baselines/{method}/joint/model.pt')

def sha256(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def load_bundle(cfg,method,device):
    if method in ('static_continuous','static_spatial'):
        from simulations.paper.static import StaticReceiver
        path=checkpoint_path(cfg,method)
        return StaticReceiver(cfg,path,device),copy.deepcopy(cfg),torch.load(path,map_location='cpu',weights_only=False),sha256(path)
    from .models import build_model
    path=checkpoint_path(cfg,method)
    saved=torch.load(path,map_location='cpu',weights_only=False)
    local=copy.deepcopy(cfg)
    for key in ['data','observations','model']:local[key]=copy.deepcopy(saved['config'][key])
    for key in protocol(saved['config'])['training']:local['training'][key]=saved['config']['training'][key]
    local['online']['source-region-radius-m']=saved['config']['online']['source-region-radius-m']
    model=build_model(local).to(device);model.load_state_dict(saved['model']);model.eval()
    model._clean_only=bool(saved['config'].get('_channel_clean_only',False))
    local['_channel_clean_only']=model._clean_only
    return model,local,saved,sha256(path)

def methods_available(cfg,methods,folder):
    available=[];missing=[]
    for method in methods:
        if method=='kriging' or checkpoint_path(cfg,method).exists():available.append(method)
        else:missing.append({'method':method,'checkpoint':str(checkpoint_path(cfg,method)),
            'command':f'python simulations/run.py train_baselines --methods {method}'})
    save_json(Path(folder)/'missing_baselines.json',missing)
    for item in missing:print(f'[missing] {item["method"]}: {item["command"]}',flush=True)
    return available

def sequence_names(data,limit=0):
    names=sorted({r[0] for r in data.refs})
    if hasattr(data,'phases'):return names[:limit] if limit else names
    if limit and data.cfg['observations'].get('stratified-windows',False):
        return [name for count in data.cfg['data']['source-counts']
                for name in [n for n in names if data.records[n]['source_count']==count][:limit]]
    return names[:limit] if limit else names

def sample_indices(data,per_sequence=64,limit=0):
    ids=[]
    for name in sequence_names(data,limit):
        group=np.array([i for i,r in enumerate(data.refs) if r[0]==name])
        ids.extend(group[np.linspace(0,len(group)-1,min(per_sequence,len(group)),dtype=int)].tolist() if per_sequence else group.tolist())
    return ids

def dataset_signature(cfg,split):
    if cfg.get('_paper_events',{}).get('enabled',False):
        from simulations.paper.events import windows
        return windows(cfg,split).signature
    data=Windows(cfg,split)
    records=[{k:v for k,v in r.items() if k not in ['mtime_ns','size','path']}
        for r in data.manifest['records'] if r['split']==split]
    signature={'identity':data.manifest['identity'],'records':records}
    if cfg.get('_mixed_live_config'):
        from closedloop2d.e2e.mixed_config import BUDGETS
        signature['sampling']={k:cfg['observations'][k] for k in BUDGETS}
    return digest(signature)

def cached_result(path,context):
    path=Path(path)
    if not path.exists():return None
    obj=json.loads(path.read_text(encoding='utf-8'))
    if obj.get('context')!=digest(context):
        raise ValueError(f'Saved experiment protocol/checkpoint changed: {path}. Use --tag NEW_NAME; old results were retained.')
    return obj

def store_result(path,context,**items):
    save_json(path,dict(context=digest(context),protocol=context,**items))

def write_csv(path,rows):
    if not rows:return
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for r in rows for k in r));tmp=path.with_suffix('.tmp')
    with tmp.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    tmp.replace(path)

def read_csv(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def synchronize(device):
    if device.type=='cuda':torch.cuda.synchronize(device)

def clustered_interval(rows,key,root=False,repeats=1000):
    """Sequence-first bootstrap, then seeds within sequence; pixels are not trials.

    All rows for an episode are first averaged. A single sequence gives only a
    conditional interval across seeds, never cross-scene generalization evidence.
    """
    groups={}
    for r in rows:
        v=r.get(key)
        if v is None or not np.isfinite(float(v)):continue
        groups.setdefault((r.get('sequence','unknown'),r.get('seed',0)),[]).append(float(v))
    if not groups:return (float('nan'),)*3
    sequences={}
    for (sequence,seed),values in groups.items():sequences.setdefault(sequence,[]).append(float(np.mean(values)))
    arrays=list(map(np.asarray,sequences.values()))
    point=float(np.mean([a.mean() for a in arrays]));rng=np.random.default_rng(1019)
    draws=[]
    for _ in range(repeats):
        selected=rng.integers(len(arrays),size=len(arrays))
        draws.append(np.mean([rng.choice(arrays[j],len(arrays[j]),replace=True).mean() for j in selected]))
    lo,hi=np.quantile(draws,[.025,.975])
    if root:return tuple(float(np.sqrt(max(0,x))) for x in (point,lo,hi))
    return point,float(lo),float(hi)
