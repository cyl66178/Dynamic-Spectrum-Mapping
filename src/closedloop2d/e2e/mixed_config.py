"""One editable mixed-experiment file; generated snapshots are audit records."""
from __future__ import annotations
import copy
import json
import math
from pathlib import Path
from .settings import protocol,digest,validate

VERSION='mixed_closedloop_v2'
# These values change the sampling schedule, not the tensor/scene interface.
# They therefore do not invalidate an already prepared observation snapshot.
BUDGETS=('path-variants','windows-per-epoch','evaluation-windows','source-count-weights')


def read_user(path):
    user=json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if user.get('version')!=VERSION:
        raise ValueError('Use the consolidated configs/mixed_closedloop.json (mixed_closedloop_v2)')
    required={'version','experiment','observations','training','codec','adaptation','planner-search','online','simulations'}
    if set(user)!=required:
        raise ValueError(f'Mixed settings sections: missing={sorted(required-set(user))}, unknown={sorted(set(user)-required)}')
    if 'training' in user['adaptation']:raise ValueError('Put adaptation lr/epochs directly in adaptation; no nested training overrides')
    if 'initial-checkpoint' in user['training']:raise ValueError('Set experiment.raw-checkpoint, not training.initial-checkpoint')
    if user['codec'].get('interface') not in (None,'task_features_jscc_v1'):
        raise ValueError('Unknown codec.interface; use task_features_jscc_v1')
    for k in ('windows-per-epoch','evaluation-windows','path-variants'):
        if type(user['observations'].get(k)) is not int or user['observations'][k]<1:
            raise ValueError(f'observations.{k} must be a positive integer')
    weights=user['observations'].get('source-count-weights')
    if weights is not None:
        if not isinstance(weights,dict):
            raise ValueError('observations.source-count-weights must be an object')
        expected={'1','2','3'}
        if set(weights)!=expected:
            raise ValueError('observations.source-count-weights must contain exactly 1, 2 and 3')
        values=[]
        for key,value in weights.items():
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<0:
                raise ValueError(f'observations.source-count-weights[{key}] must be non-negative')
            values.append(float(value))
        if not values or sum(values)<=0 or abs(sum(values)-1.0)>1e-6:
            raise ValueError('observations.source-count-weights must sum to 1')
        if not user['observations'].get('stratified-windows',False):
            raise ValueError('source-count-weights requires observations.stratified-windows=true')
    if type(user['experiment']['rounds']) is not int or user['experiment']['rounds']<1:
        raise ValueError('experiment.rounds must be a positive integer')
    if not user['experiment']['validation-seeds']:raise ValueError('Set experiment.validation-seeds')
    for section in ('training','adaptation'):
        if user[section]['lr']<=0 or user[section]['epochs']<1:raise ValueError(f'Positive {section} lr/epochs required')
    return user


def resolve(user,origin,root,library,initial):
    """Inherit only the fixed architecture/physics; every editable knob has one owner."""
    cfg=copy.deepcopy(origin)
    cfg['data'].update({'source-counts':[1,2,3],'source-motion':'fixed_cardinal_road_mix_v1'})
    cfg['observations'].update(user['observations'])
    cfg['training'].update(user['training']);cfg['training']['initial-checkpoint']=''
    cfg['online']=dict(policy='role_risk',**{'gate-enabled':False,'use-optimized-parameters':False})
    cfg['online'].update(copy.deepcopy(user['online']));cfg['planner-search']=copy.deepcopy(user['planner-search'])
    cfg['paths']={'data':str(library),'run':str(root/'raw_finetune'),'observations':str(root/'observations')}
    cfg['workflow']={'semantic-run':str(root/'codec_seed'),'codec':copy.deepcopy(user['codec']),
                     'simulations':copy.deepcopy(user['simulations'])}
    if user['codec'].get('interface')=='task_features_jscc_v1':
        cfg['workflow']['semantic-run']=str(root/semantic_folder(user['codec']['jscc']))
    cfg['workflow']['simulations']['search']={'objective':'six_time','communication-normalization':'upload_fraction'}
    adaptation=copy.deepcopy(user['adaptation'])
    adaptation['training']={k:v for k,v in adaptation.items() if k in cfg['training']}
    cfg['adaptation']=copy.deepcopy(adaptation)
    cfg['mixed-experiment']=dict(user['experiment'],adaptation=adaptation)
    cfg['_transfer_initial']=initial;cfg['_mixed_live_config']=True
    cfg.pop('_codec_task',None);cfg.pop('_semantic_initial',None)
    validate(cfg)
    return cfg


def semantic_folder(settings):
    """Keep frozen optimizers and joint/scratch runs in separate directories."""
    if settings.get('joint-training',False):
        return 'codec_jscc_joint_v1'+('_scratch' if settings.get('initialization','raw')=='scratch' else '')
    return 'codec_jscc_v1'


def observation_interface(observations):
    return {k:v for k,v in observations.items() if k not in BUDGETS}


def compatible_task(a,b):
    """Optimizer/loss/sampling edits preserve physical data and tensor interfaces."""
    pa,pb=protocol(a),protocol(b)
    for p in (pa,pb):
        p['observations']=observation_interface(p['observations'])
        p.pop('training',None)
    return pa==pb


def compatible_resume(a,b):
    if not compatible_task(a,b):return False
    for k in ('_codec_task',):
        old,new=copy.deepcopy(a.get(k)),copy.deepcopy(b.get(k))
        if old and new and old.get('version')==new.get('version')==1:
            old.pop('warm_sha256',None);new.pop('warm_sha256',None)
        if old!=new:return False
    for k in ('_transfer_initial','_semantic_initial'):
        if a.get(k,{}).get('sha256')!=b.get(k,{}).get('sha256'):return False
    if a.get('_mixed_dataset_sha') and b.get('_mixed_dataset_sha')!=a['_mixed_dataset_sha']:return False
    return True


def training_plan(cfg):
    return digest(dict(protocol=protocol(cfg),epochs=cfg['training']['epochs'],seed=cfg['training']['seed'],
        patience=cfg['training']['early-stop-patience'],lr_patience=cfg['training']['lr-patience'],
        warmup={k:v for k,v in cfg.get('workflow',{}).get('codec',{}).items() if k.startswith('warmup-')}
            if (cfg.get('_codec_task') or cfg['model'].get('receiver-input')=='semantic')
                and cfg['model'].get('semantic-interface')!='task_features_jscc_v1' else {},
        replay_fraction=cfg.get('_replay_fraction'),
        replay_windows=cfg.get('adaptation',{}).get('windows-per-epoch') if cfg.get('_replay_directory') else None))


def training_needed(cfg):
    import torch
    folder=Path(cfg['paths']['run'])/'joint'
    complete=folder/'training_complete.json';last=folder/'last.pt'
    if not complete.exists() or not last.exists():return True
    saved=json.loads(complete.read_text(encoding='utf-8'))
    previous=saved.get('plan_signature')
    if previous is None:previous=training_plan(torch.load(last,map_location='cpu',weights_only=False)['config'])
    return previous!=training_plan(cfg)


def refresh_best(model,dataset,cfg,device,folder,key,epoch):
    """Compare old best/current on the new fixed validation set, with no weight update."""
    import torch
    from .train import evaluate,score
    from .curriculum import full_training_epoch
    from ..training.runtime import atomic_torch_save
    current={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    metric_epoch=max(epoch,full_training_epoch(cfg))
    candidates=[];best_file=folder/'model.pt'
    if best_file.exists():
        old=torch.load(best_file,map_location='cpu',weights_only=False)
        if old.get('risk_trained') and old.get('curriculum_complete',True):
            model.load_state_dict(old['model']);metrics=evaluate(model,dataset,cfg,device,metric_epoch)
            candidates.append((score(metrics,cfg),dict(old,config=copy.deepcopy(cfg),identity=key,validation=metrics)))
    model.load_state_dict(current)
    metrics=evaluate(model,dataset,cfg,device,metric_epoch)
    from .settings import VERSION as MODEL_VERSION
    candidates.append((score(metrics,cfg),dict(version=MODEL_VERSION,config=copy.deepcopy(cfg),identity=key,
        model=current,epoch=epoch,validation=metrics,selection='full_validation_map_mse',
        risk_trained=epoch>cfg['training']['risk-warmup-epochs'],curriculum_complete=epoch>=full_training_epoch(cfg))))
    value,winner=min(candidates,key=lambda x:x[0]);atomic_torch_save(winner,best_file)
    return value,bool(winner.get('risk_trained') and winner.get('curriculum_complete',True))
