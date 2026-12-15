"""Two commands: train independent controls; evaluate frozen systems."""
from __future__ import annotations
import copy
import gc
import json
import shutil
from pathlib import Path
import torch
from closedloop2d.e2e.settings import save_json
from closedloop2d.e2e.train import setup,device_for
from simulations.workflow import pin_inputs
from simulations.common import load_bundle
from simulations.style import configure


def selection(cfg,root):
    path=root/'03_planning_closed_loop/search/bo/parameters.json'
    if not path.exists():raise FileNotFoundError('Run train_codec first, then train_baselines to bind its matched planner parameters.')
    saved=json.loads(path.read_text(encoding='utf-8'));cfg=copy.deepcopy(cfg)
    cfg['online'].update({'risk-mix-alpha':saved['risk_mix_alpha'],'gate-threshold':saved['gate_threshold']})
    return cfg


def run(cfg,sim,args,train=False):
    sim=copy.deepcopy(sim);quick=bool(getattr(args,'quick',False))
    cfg=copy.deepcopy(cfg);sim['protocol-version']='paper_events_convnet_v2';sim.setdefault('search',{})
    sim['paper'].setdefault('planner',dict(trials=8,finalists=2,**{'train-sequences':2,'validation-sequences':2,
        'steps':0,'seeds':[701],'paired-states-per-sequence':4}))
    # Training events remain a baseline provenance record; a separately named
    # evaluation protocol can narrow source counts without retraining weights.
    cfg['_paper_events']=copy.deepcopy(sim.get('events' if train else 'evaluation-events',sim.get('events',{'enabled':False})))
    tag=getattr(args,'tag',None) or ('quick' if quick else ('main' if train else sim.get('evaluation-tag','main')))
    if Path(tag).name!=tag or tag in ('.','..'):raise ValueError('tag must be one folder name')
    root=Path(cfg['paths']['run'])/sim.get('output-name','paper_simulations')/tag
    root.mkdir(parents=True,exist_ok=True)
    if quick:
        sim['evaluation'].update({'seeds':[101],'max-sequences':1,'windows-per-sequence':4,'long-sequence-times-s':[5,10,15],
            'snr-db':[0,10],'bootstrap-repeats':100,'single-step-value-every':1})
        sim['online'].update({'seeds':[101],'max-steps':3,'thresholds':[0.,.2],'upload-fractions':[.5,1.]})
        sim['search'].update({'trials':3,'initial-trials':2,'training-sequences':1,'validation-sequences':1,'seeds':[701],'steps':3,'finalists':1})
        sim['kriging']['validation-windows']=2
        sim['paper']['static'].update({'epochs':1,'train-windows':8,'validation-windows':4,'batch-size':2})
        sim['paper']['ppo'].update({'updates':1,'episodes-per-update':1,'steps':3,'validation-episodes':1,'validation-seeds':[901]})
    if getattr(args,'epochs',None):sim['paper']['static']['epochs']=args.epochs
    if getattr(args,'batch_size',None):sim['paper']['static']['batch-size']=args.batch_size
    sim['search'].update({'objective':'six_time','communication-normalization':
        'upload_fraction' if cfg.get('_mixed_final_pair') and not cfg['_paper_events'].get('enabled',False) else 'full_raw_channel_uses'})
    if cfg['_paper_events'].get('enabled',False):
        s=cfg['planner-search']
        sim['search'].update(algorithms=['bo'],trials=s['trials'],**{'initial-trials':s['initial-trials'],
            'training-sequences':s['train-episodes'],'validation-sequences':s['validation-episodes'],
            'seeds':s['seeds'],'steps':s['steps'],'finalists':s['finalists']})
    setup(cfg);device=device_for(cfg);configure(sim)
    from simulations.style import paper_presentation
    paper_presentation(True)
    try:cfg,state=pin_inputs(cfg,sim,root)
    except ValueError as exc:
        if not cfg.get('_mixed_live_config') or getattr(args,'tag',None) or 'Simulation configuration/data changed' not in str(exc):raise
        from closedloop2d.e2e.settings import digest,protocol,task_checkpoint
        from simulations.common import dataset_signature,sha256
        revision=digest(dict(sim=sim,online=cfg['online'],training=protocol(cfg)['training'],
            datasets={s:dataset_signature(cfg,s) for s in ('train','validation','test')},
            checkpoint=sha256(task_checkpoint(cfg))))[:12]
        root=root.parent/f'{tag}_{revision}';root.mkdir(parents=True,exist_ok=True)
        print(f'[paper] settings changed; keeping previous results, using {root}',flush=True)
        cfg,state=pin_inputs(cfg,sim,root)
    cfg['_simulation-result-root']=str(root)
    save_json(root/'protocol.json',dict(config=cfg,simulations=sim,scope='fixed scene; completed source-track test split'))
    if not train and sim.get('baseline-source-tag') and root.name!=sim['baseline-source-tag']:
        source=root.parent/sim['baseline-source-tag']
        metadata=json.loads((source/'_inputs/model_info.json').read_text(encoding='utf-8'))
        from simulations.common import sha256
        if metadata['sha256']!=sha256(root/'_inputs/joint_model.pt'):
            raise ValueError('Imported baselines belong to another semantic mapper')
        provenance=[]
        for sub in ('baselines/static_spatial','baselines/ppo','baselines/kriging','03_planning_closed_loop/search/bo'):
            origin=source/sub;target=root/sub
            if not origin.exists():raise FileNotFoundError(f'Trained baseline/parameters missing: {origin}')
            target.mkdir(parents=True,exist_ok=True)
            for f in origin.iterdir():
                if not f.is_file() or f.name=='last.pt' or f.suffix not in ('.pt','.json','.csv'):continue
                dest=target/f.name
                if dest.exists():
                    if sha256(dest)!=sha256(f):raise ValueError(f'Imported baseline changed: {dest}')
                else:shutil.copy2(f,dest)
                provenance.append(dict(source=str(f),target=str(dest.relative_to(root)),sha256=sha256(f)))
        save_json(root/'baseline_provenance.json',dict(files=provenance,
            training_events=sim.get('events'),evaluation_events=cfg['_paper_events'],
            scope='Frozen previously trained baselines; new evaluation events only. No baseline retraining or event-parameter fitting.'))
    action=getattr(args,'simulation_stage',None) or 'all'
    from .events import export
    export(cfg,root)
    mixed=bool(cfg.get('_mixed_live_config'))
    stages=(['static_spatial','planner_binding','ppo','kriging'] if mixed else
            ['static_continuous','static_spatial','search','planner_full','ppo','ppo_full','kriging']) if train else (
        (['convergence','evaluate','snr','closed_loop','planners','tradeoff','ablation','figures'] if mixed else
         ['convergence','evaluate','snr','closed_loop','planners','tradeoff','ablation','figures']) if action=='all' else [action])
    if action=='plots' and not train:stages=['figures']
    state['status']='running';progress=root/'workflow_state.json';save_json(progress,state)
    try:
        for stage in stages:
            print(f'[paper] {stage} -> {root}',flush=True)
            state['current_stage']=stage;state['stages'][stage]={'status':'running'};save_json(progress,state)
            if stage in ('static_continuous','static_spatial'):
                from .static import train_static
                train_static(cfg,sim,root,device,stage)
            elif stage in ('search','planner_calibration','planner_binding'):
                if stage=='planner_binding' and cfg.get('_mixed_final_pair'):
                    # train_codec already optimized and validation-matched the
                    # proposed hard planner.  Paper simulation only binds that
                    # frozen pair into its result tree; it must not perform a
                    # second search on event sequences.
                    source=Path(cfg['paths']['run'])/cfg['planner-search']['output-directory']
                    target=root/'03_planning_closed_loop/search/bo';target.mkdir(parents=True,exist_ok=True)
                    if not (source/'parameters.json').exists():
                        raise FileNotFoundError(f'Matched planner parameters missing: {source / "parameters.json"}')
                    for filename in ('parameters.json','trials.json','trials.csv','comparison.json','optimization.png'):
                        if (source/filename).exists():
                            shutil.copy2(source/filename,target/filename)
                    print('[paper] reused train_codec planner parameters; no second BO',flush=True)
                elif cfg.get('_paper_events',{}).get('enabled',False):
                    # Calibrate a simulation-local policy on event TRAIN/VAL.
                    # Preserve the original final checkpoint and planner files.
                    from simulations.search import search
                    quiet=copy.deepcopy(sim)
                    quiet['evaluation']['single-step-value-enabled']=False
                    search(cfg,quiet,root/'03_planning_closed_loop',device)
                elif cfg.get('_mixed_final_pair'):
                    # A new BO here would change the final matched policy.
                    # Reuse the validated pair from the independent workflow.
                    from closedloop2d.e2e.mixed import sha
                    source=Path(cfg['paths']['run'])/cfg['planner-search']['output-directory']/'parameters.json'
                    saved=json.loads(source.read_text(encoding='utf-8'))
                    if saved['checkpoint_sha256']!=sha(Path(cfg['paths']['run'])/'joint/model.pt'):
                        raise ValueError('Mixed final pair checkpoint/policy mismatch')
                    for c in saved['finalists']:
                        c['validation_feasible']=c['validation_metrics']['feasible']
                    saved['communication_normalization']='upload_fraction'
                    save_json(root/'03_planning_closed_loop/search/bo/parameters.json',saved)
                    from closedloop2d.e2e.mixed import snapshot
                    for filename in ('trials.json','trials.csv','comparison.json'):
                        if (source.parent/filename).exists():
                            snapshot(source.parent/filename,root/'03_planning_closed_loop/search/bo'/filename)
                    print('[paper] reused mixed final policy; no further BO',flush=True)
                else:
                    from simulations.search import search
                    quiet=copy.deepcopy(sim);quiet['evaluation']['single-step-value-enabled']=False
                    search(cfg,quiet,root/'03_planning_closed_loop',device)
            elif stage=='planner_full':
                from .planner_experiments import optimize_full_upload
                optimize_full_upload(selection(cfg,root),sim,root,device)
            elif stage in ('ppo','ppo_full'):
                from .ppo import train_ppo
                mapper,_,_,checksum=load_bundle(cfg,'semantic',device)
                train_ppo(selection(cfg,root),sim,root,device,mapper,checksum,
                          mode=('joint' if mixed and stage=='ppo' else
                                'full' if stage=='ppo_full' else 'gated'));del mapper
            elif stage=='kriging':
                from .events import windows
                from simulations.interpolation import tune
                tune(windows(cfg,'validation'),cfg,sim,root/'baselines/kriging')
            elif stage=='convergence':
                from .loss_figures import training_losses
                training_losses(root,cfg)
                from .figures import baseline_convergence
                baseline_convergence(root,cfg)
            elif stage=='planners':
                if mixed:
                    from .path_value import evaluate
                    evaluate(selection(cfg,root),sim,root,device)
                else:
                    from .planner_experiments import evaluate_planners
                    evaluate_planners(selection(cfg,root),sim,root,device)
            elif stage in ('evaluate','snr'):
                from .experiments import evaluate_windows
                evaluate_windows(cfg,sim,root,device,stage)
            elif stage in ('closed_loop','long_sequence','tradeoff','ablation'):
                from .experiments import evaluate_systems
                reference=copy.deepcopy(cfg)
                reference['online'].update(cfg.get('_mixed_reference_policy',{}))
                evaluate_systems(reference,selection(cfg,root),sim,root,device,'closed_loop' if stage=='long_sequence' else stage)
            elif stage=='figures':
                from .figures import generate
                generate(cfg,sim,root)
            else:raise ValueError(f'Unsupported paper stage: {stage}')
            state['stages'][stage]={'status':'completed'};save_json(progress,state)
            if not train:
                from .publication import export_figures
                export_figures(root)
            gc.collect()
            if device.type=='cuda':torch.cuda.empty_cache()
        state.update(status='completed',current_stage=None);state.pop('error',None)
    except BaseException as exc:
        state['status']='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed'
        state['error']=f'{type(exc).__name__}: {exc}'
        if state.get('current_stage'):state['stages'][state['current_stage']]['status']=state['status']
        raise
    finally:
        save_json(progress,state)
        if not train:
            from .publication import export_figures
            export_figures(root)
        from simulations.run import index
        index(root)
    print(f'[saved] {root / "index.html"}',flush=True)
    return root
