"""One-command, checkpoint-bound, resumable paper simulation workflow."""
from __future__ import annotations
import copy
import gc
import json
import shutil
import time
from pathlib import Path
import torch
from closedloop2d.e2e.settings import save_json,protocol,digest
from closedloop2d.e2e.data import Windows
from .common import checkpoint_path,sha256,dataset_signature
from .layout import category_root

DEFAULT_STAGES=['convergence','search','baselines','evaluate','snr','closed_loop',
                'tradeoff','ablation','scalability','robustness']


def trained_configuration(cfg,saved):
    """Restore the learned model protocol, while retaining local paths/device."""
    local=copy.deepcopy(cfg)
    for key in ['data','observations','model']:local[key]=copy.deepcopy(saved['config'][key])
    if cfg.get('_mixed_live_config'):
        from closedloop2d.e2e.mixed_config import BUDGETS
        local['observations'].update({k:cfg['observations'][k] for k in BUDGETS})
    for key,value in protocol(saved['config'])['training'].items():local['training'][key]=value
    local['online']['source-region-radius-m']=saved['config']['online']['source-region-radius-m']
    return local


def pin_inputs(cfg,sim,root):
    """Freeze the trained main checkpoint once, for all subsequent stages."""
    source=checkpoint_path(cfg,'semantic')
    if not source.exists():raise FileNotFoundError(f'Train the joint model first; missing {source}')
    target=Path(root)/'_inputs/joint_model.pt';target.parent.mkdir(parents=True,exist_ok=True)
    if not target.exists():
        temporary=target.with_suffix('.tmp');shutil.copy2(source,temporary);temporary.replace(target)
    saved=torch.load(target,map_location='cpu',weights_only=False)
    local=trained_configuration(cfg,saved);local['_simulation-main-checkpoint']=str(target)
    if 'workflow' in cfg and cfg['model'].get('architecture')=='rss_transformer_convgru_v6':
        raw_source=Path(cfg['paths']['run'])/'inputs/raw_model.pt';raw_target=Path(root)/'_inputs/raw_model.pt'
        if raw_source.exists() and not raw_target.exists():
            temp=raw_target.with_suffix('.tmp');shutil.copy2(raw_source,temp);temp.replace(raw_target)
        if raw_target.exists():local['_simulation-raw-checkpoint']=str(raw_target)
    if not saved.get('risk_trained',False) or not saved.get('curriculum_complete',True):
        raise ValueError('The saved main model has not trained its risk heads. Continue joint training past risk warm-up first.')
    datasets={split:dataset_signature(local,split) for split in ['train','validation','test']}
    signature={'checkpoint':sha256(target),'datasets':datasets,'simulation_settings':sim,
               'online':local['online'],'baseline_training':protocol(local)['training']}
    if local.get('_simulation-raw-checkpoint'):signature['raw_checkpoint']=sha256(local['_simulation-raw-checkpoint'])
    path=Path(root)/'workflow_state.json'
    if path.exists():
        previous=json.loads(path.read_text(encoding='utf-8'))
        if previous.get('identity')!=digest(signature):
            raise ValueError('Simulation configuration/data changed. Use --tag NEW_NAME to keep results separate.')
    else:
        previous={'identity':digest(signature),'protocol':signature,'stages':{},'status':'pending'}
        save_json(path,previous)
    metadata={'source_checkpoint':str(source),'pinned_checkpoint':str(target),'sha256':signature['checkpoint'],
              'epoch':saved.get('epoch'),'selection':saved.get('selection'),'risk_trained':True}
    save_json(Path(root)/'_inputs/model_info.json',metadata)
    if sha256(source)!=signature['checkpoint']:
        print('[simulate] Main model.pt changed since the first run; resuming the frozen snapshot. Use a new --tag to evaluate the new model.',flush=True)
    del saved
    return local,previous


def baseline_available(cfg,method):
    """Reuse a genuine full-validation/risk checkpoint; reject stale protocols."""
    path=checkpoint_path(cfg,method)
    if not path.exists():return False
    saved=torch.load(path,map_location='cpu',weights_only=False)
    if any(saved['config']['model'].get(key)!=value for key,value in cfg['model'].items()):
        raise ValueError(f'Baseline {method} has a different main-backbone architecture: {path}')
    local=copy.deepcopy(cfg);local['model']=copy.deepcopy(saved['config']['model'])
    if protocol(local)!=protocol(saved['config']):
        raise ValueError(f'Baseline {method} uses another model/data/training protocol: {path}')
    from closedloop2d.e2e.train import identity
    if saved.get('identity')!=identity(local,Windows(local,'train')):
        raise ValueError(f'Baseline {method} was trained on a different observation corpus: {path}')
    return bool(saved.get('risk_trained') and saved.get('selection')=='full_validation_map_mse')


def ensure_baselines(cfg,sim,device,epochs=None,batch_size=None):
    if sim.get('paper',{}).get('static',{}).get('enabled',False):
        from simulations.paper.static import train_static
        root=Path(cfg.get('_simulation-result-root',Path(cfg['paths']['run'])/sim.get('output-name','paper_simulations')/'main'))
        for method in sim['paper']['static'].get('methods',['static_continuous','static_spatial']):
            train_static(cfg,sim,root,device,method)
    if sim.get('paper',{}).get('ppo',{}).get('enabled',False):
        from simulations.paper.ppo import train_ppo
        from .common import load_bundle
        mapper,_,_,checksum=load_bundle(cfg,'semantic',device)
        train_ppo(cfg,sim,root,device,mapper,checksum)
    from .models import train_baselines
    selected=sim['baseline-training']['methods'];missing=[]
    for method in selected:
        if baseline_available(cfg,method):print(f'[simulate] reuse trained baseline: {method}',flush=True)
        else:missing.append(method)
    if not missing:return
    if not sim.get('workflow',{}).get('train-missing-baselines',True):
        print(f'[simulate] baseline training disabled in configuration; unavailable: {missing}',flush=True);return
    for method in missing:
        train_baselines(cfg,sim,[method],device,epochs,batch_size)
        # train() handles Ctrl+C by saving and returning. Detect that return so
        # a user's interruption cannot start the next training/evaluation stage.
        last=checkpoint_path(cfg,method).with_name('last.pt')
        state=torch.load(last,map_location='cpu',weights_only=False)
        tr=state['config']['training'];epoch=state['epoch']
        early=(state.get('stale',0)>=tr['early-stop-patience'] and epoch>tr['risk-warmup-epochs']+tr['minimum-risk-epochs'])
        finished=state.get('offset',0)==0 and (epoch>tr['epochs'] or early)
        del state
        if not finished:raise KeyboardInterrupt('Baseline saved; full simulation workflow stopped. Repeat the same command to resume.')
        if not baseline_available(cfg,method):raise ValueError(f'Baseline {method} has no eligible risk/full-validation checkpoint after training')
        gc.collect()
        if device.type=='cuda':torch.cuda.empty_cache()


def run_stage(action,cfg,sim,root,device,methods=None):
    """Shared dispatch, including direct expert commands."""
    from .convergence import convergence
    from .evaluation import evaluate
    from .experiments import experiments
    from .search import search
    cfg=copy.deepcopy(cfg);cfg['_simulation-result-root']=str(root)
    if action=='long_sequence':
        sim=copy.deepcopy(sim)
        sim['evaluation']['max-sequences']=1
        sim['online']['seeds']=sim['online']['seeds'][:1]
    destination=category_root(root,'evaluate' if action=='risks' else action)
    destination.mkdir(parents=True,exist_ok=True)
    if action=='convergence':return convergence(cfg,sim,destination)
    if action in ['evaluate','snr','risks']:
        requested=methods or (['semantic'] if action=='risks' else sim['evaluation']['map-methods'])
        return evaluate(cfg,sim,destination,device,requested,'snr' if action=='snr' else 'evaluate')
    if action=='search':return search(cfg,sim,destination,device)
    if action=='ablation':
        evaluate(cfg,sim,destination,device,methods or (['semantic','raw'] if 'workflow' in cfg else ['semantic','no_history','no_fine','independent_forecast']),'ablation_models')
        return experiments(cfg,sim,destination,device,'ablation',['semantic'])
    return experiments(cfg,sim,destination,device,action,methods)


def run_all(cfg,sim,root,device,epochs=None,batch_size=None):
    stages=sim.get('workflow',{}).get('stages',DEFAULT_STAGES)
    if len(stages)!=len(set(stages)) or any(s not in DEFAULT_STAGES for s in stages):raise ValueError('workflow.stages contains unknown or repeated stages')
    if 'workflow' not in cfg and any(s in stages for s in ['closed_loop','tradeoff','ablation']) and ('search' not in stages or stages.index('search')>min(stages.index(s) for s in ['closed_loop','tradeoff','ablation'] if s in stages)):
        raise ValueError('Place search before closed_loop/tradeoff/ablation in workflow.stages')
    cfg,state=pin_inputs(cfg,sim,root);state['status']='running';path=Path(root)/'workflow_state.json'
    save_json(path,state)
    try:
        for i,stage in enumerate(stages):
            # Completed training is reused; measurements are resumed by their
            # own model/protocol-bound cache and all plots may be regenerated.
            start=time.perf_counter();state['current_stage']=stage
            state['stages'][stage]={'status':'running'};save_json(path,state)
            print(f'[simulate] {i+1}/{len(stages)}: {stage}',flush=True)
            if stage=='baselines':ensure_baselines(cfg,sim,device,epochs,batch_size)
            elif stage=='convergence' and not (Path(cfg['paths']['run'])/'joint/training_history.csv').exists():
                state['stages'][stage]={'status':'unavailable','reason':'training_history.csv was not copied with the checkpoint'}
                print('[simulate] training history unavailable; remaining evaluations continue',flush=True);save_json(path,state);continue
            else:run_stage(stage,cfg,sim,root,device)
            state['stages'][stage]={'status':'completed','seconds':time.perf_counter()-start};save_json(path,state)
            gc.collect()
            if device.type=='cuda':torch.cuda.empty_cache()
        state.update(status='completed',current_stage=None)
    except KeyboardInterrupt:
        state['status']='interrupted'
        current=state.get('current_stage')
        if current:state['stages'][current]['status']='interrupted'
        raise
    except Exception as exc:
        state.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        current=state.get('current_stage')
        if current:state['stages'][current]['status']='failed'
        raise
    finally:save_json(path,state)
    return cfg
