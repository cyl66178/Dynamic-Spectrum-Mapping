"""Isolated mixed-source transfer and alternating hard-policy/codec adaptation.

No optimizer or output cursor is ever restored from the original experiment.
Only training sequences produce replay; validation chooses models/policies;
test trajectories are accessed exclusively by explicit test commands.
"""
from __future__ import annotations
import copy
import gc
import json
import shutil
from pathlib import Path
import numpy as np
import torch
from .settings import ROOT,save_json,digest,task_checkpoint
from .codec import sha,train_codec,stage_config
from .mixed_config import read_user,resolve,observation_interface


def rooted(value):
    p=Path(value);p=(ROOT/p if not p.is_absolute() else p).resolve()
    if not p.is_relative_to(ROOT):raise ValueError('Mixed experiment paths must stay inside the project')
    return p


def snapshot(source,target):
    source,target=Path(source),Path(target)
    if target.exists():return sha(target)
    target.parent.mkdir(parents=True,exist_ok=True)
    tmp=target.with_suffix('.tmp');shutil.copy2(source,tmp);tmp.replace(target)
    return sha(target)


def restore_v1_configuration():
    """Load the downloaded v1 snapshot without applying the v2 JSON.

    The effective snapshot is the source of truth for a restored run.  This
    prevents a later edit of the public v2 configuration from silently
    changing the old checkpoint protocol or its selected policy.
    """
    root=ROOT/'experiment_output/event_mix123_rss30_closedloop_v1'
    effective=root/'effective_settings.json'
    if not effective.exists():
        raise FileNotFoundError(f'Restored v1 output is incomplete: {effective}')
    payload=json.loads(effective.read_text(encoding='utf-8'))
    cfg=relocate(payload['config'],payload.get('project_root',str(ROOT)))
    cfg['_mixed_live_config']=False
    cfg['_restored_version']='v1'
    cfg['_saved_project_root']=str(ROOT)
    print(f'[restore] version=v1 root={root} (effective_settings.json and saved checkpoints)',flush=True)
    return cfg,root


def configuration(path,version='v2'):
    if version=='v1':
        return restore_v1_configuration()
    user=read_user(path);root=rooted(user['experiment']['root'])
    if not (root/'inputs/raw_v1_snapshot.pt').exists():prepare(path)
    initial=root/'inputs/raw_v1_snapshot.pt'
    origin=torch.load(initial,map_location='cpu',weights_only=False)['config']
    cfg=resolve(user,origin,root,rooted(user['experiment']['library']),
                {'path':str(initial),'sha256':sha(initial)})
    effective=root/'effective_settings.json'
    if effective.exists():
        previous=json.loads(effective.read_text(encoding='utf-8'))
        previous=relocate(previous,previous.get('project_root',str(ROOT)))
        old=previous['config']
        if (old['data']!=cfg['data'] or old['model']!=cfg['model'] or
            observation_interface(old['observations'])!=observation_interface(cfg['observations']) or
            Path(old['paths']['data'])!=Path(cfg['paths']['data'])):
            raise ValueError('Scene/split/input interface changed; set experiment.root to a new folder. Rates/window budgets may change in place.')
        old_source=old.get('mixed-experiment',{}).get('raw-checkpoint')
        if old_source and rooted(old_source)!=rooted(user['experiment']['raw-checkpoint']):
            raise ValueError('Original checkpoint changed; set experiment.root to a new folder')
        if previous.get('requested_identity')!=digest(user):
            save_json(root/'config_history'/f'{digest(old)[:16]}.json',previous)
            print('[config] user settings changed; applying current JSON; old effective settings archived',flush=True)
    manifest=root/'observations/manifest.json'
    if not manifest.exists():
        from .library_data import prepare_library
        prepare_library(cfg)
    meta=json.loads(manifest.read_text(encoding='utf-8'))
    cfg['_mixed_dataset_sha']=digest(dict(tracks=meta['tracks'],records=meta['records']))
    save_json(effective,{'requested_identity':digest(user),'project_root':str(ROOT),'config':cfg})
    print(f'[config] {Path(path).resolve()} | train_windows={cfg["observations"]["windows-per-epoch"]} '
          f'validation_windows={cfg["observations"]["evaluation-windows"]} raw_lr={cfg["training"]["lr"]:g}',flush=True)
    return cfg,root


def relocate(value,previous_root):
    if isinstance(value,dict):return {k:relocate(v,previous_root) for k,v in value.items()}
    if isinstance(value,list):return [relocate(v,previous_root) for v in value]
    if isinstance(value,str) and value.startswith(previous_root):
        return str(ROOT/value[len(previous_root):].lstrip('/\\').replace('\\','/'))
    return value


def prepare(path,version='v2'):
    if version=='v1':
        cfg,root=restore_v1_configuration()
        manifest=root/'observations/manifest.json'
        if not manifest.exists():raise FileNotFoundError(f'Restored v1 observation manifest is missing: {manifest}')
        print(f'[restore] v1 is already prepared; no files were changed ({manifest})',flush=True)
        return root
    user=read_user(path);m=user['experiment'];root=rooted(m['root'])
    source=rooted(m['raw-checkpoint']);old_run=source.parent.parent.resolve()
    if root==old_run or root.is_relative_to(old_run) or old_run.is_relative_to(root):
        raise ValueError('New experiment must not overlap the original raw run')
    root.mkdir(parents=True,exist_ok=True)
    initial=root/'inputs/raw_v1_snapshot.pt'
    if not initial.exists():
        checksum=snapshot(source,root/'inputs/raw_v1_snapshot.pt')
        payload=torch.load(root/'inputs/raw_v1_snapshot.pt',map_location='cpu',weights_only=False)
        origin=payload['config']
        if origin['model'].get('receiver-input')!='raw':raise ValueError('Transfer requires an original raw RSS checkpoint')
        save_json(root/'inputs/provenance.json',{'original_checkpoint':str(source),'sha256':checksum,
            'epoch':payload.get('epoch'),'policy':'original data/checkpoints/config files are read-only'})
    library=rooted(m['library'])
    if library.is_relative_to(root) or root.is_relative_to(library):raise ValueError('Reuse the single-source library read-only; keep output outside it')
    cfg,_=configuration(path)
    from .data import Windows
    for split in ('train','validation','test'):
        data=Windows(cfg,split)
        counts={c:sum(data.records[n]['source_count']==c for n,_,_ in data.refs) for c in (1,2,3)}
        print(f'[mixed prepare] {split}: windows={len(data)} by_count={counts}',flush=True)
    print(f'[mixed] isolated output: {root}',flush=True)


def release():
    gc.collect()
    if torch.cuda.is_available():torch.cuda.empty_cache()


def load(cfg,path,device):
    from .model import MappingModel
    saved=torch.load(path,map_location='cpu',weights_only=False)
    model=MappingModel(cfg).to(device);model.load_state_dict(saved['model'],strict=True);model.eval()
    model._clean_only=bool(saved['config'].get('_channel_clean_only',False))
    return model,saved


def policy_cfg(cfg,parameters):
    cfg=copy.deepcopy(cfg)
    if parameters:
        cfg['online'].update({'risk-mix-alpha':parameters['risk_mix_alpha'],
                              'gate-threshold':parameters['gate_threshold'],'gate-enabled':True})
    return cfg


def search(cfg):
    from .online import optimize
    optimize(cfg)
    path=Path(cfg['paths']['run'])/cfg['planner-search']['output-directory']/'parameters.json'
    result=json.loads(path.read_text(encoding='utf-8'))
    if result['checkpoint_sha256']!=sha(task_checkpoint(cfg)):raise ValueError('Planner/model SHA mismatch')
    return result


def validate_pair(cfg,checkpoint,parameters,folder,require_complete=True):
    from .train import setup,device_for
    from .data import Windows
    from .online import rollout,search_names
    setup(cfg);device=device_for(cfg);local=policy_cfg(cfg,parameters)
    local['online']['render-every']=0
    model,_=load(local,checkpoint,device);data=Windows(local,'validation')
    results=[]
    for name in search_names(data,local['planner-search']['validation-episodes']):
        for seed in cfg['mixed-experiment']['validation-seeds']:
            results.append(rollout(model,data,name,local,device,seed,'role_risk',
                max_steps=cfg['planner-search']['steps'],gate=True))
    del model;release()
    if not results:raise ValueError('No validation flights available')
    feasible=all(r['completed'] for r in results)
    if require_complete and not feasible:raise ValueError('Final pair failed a validation flight')
    record=dict(model_sha256=sha(checkpoint),parameters={k:parameters[k] for k in ('risk_mix_alpha','gate_threshold')},
        objective=float(np.mean([r['objective'] for r in results])),episodes=results,feasible=feasible,
        scope='validation-only matched-pair check, not a convergence or generalization guarantee')
    save_json(Path(folder)/'pair_validation.json',record)
    return record


def alternating(base,root):
    from .train import train,setup,device_for
    from .data import Windows
    from .replay import collect
    from .mixed_config import training_needed,training_plan
    m=base['mixed-experiment'];seed_cfg=stage_config(base,'semantic')
    seed_cfg.pop('_transfer_initial',None)
    seed_model=Path(seed_cfg['paths']['run'])/'joint/model.pt'
    live=bool(base.get('_mixed_live_config'))
    if not (seed_model.parent/'training_complete.json').exists() or (live and training_needed(seed_cfg)):
        train_codec(base)
    if not (seed_model.parent/'training_complete.json').exists():return
    plan=digest(dict(seed_sha256=sha(seed_model),seed_plan=training_plan(seed_cfg),codec=base['workflow']['codec'],
        adaptation=m['adaptation'],rounds=m['rounds'],validation_seeds=m['validation-seeds'],
        search=base['planner-search'],online=base['online']))
    completed=root/'complete.json'
    if completed.exists() and (not live or json.loads(completed.read_text(encoding='utf-8')).get('plan_signature')==plan):
        record=json.loads(completed.read_text(encoding='utf-8'))
        final=(root/record.get('final_config','final/config.json')).parent
        checkpoint=final/'joint/model.pt'
        parameters=final/base['planner-search']['output-directory']/'parameters.json'
        policy=json.loads(parameters.read_text(encoding='utf-8'))
        if sha(checkpoint)!=record['model_sha256'] or policy['checkpoint_sha256']!=record['model_sha256']:
            raise ValueError('Completed mixed model/policy changed; use a new mixed experiment root')
        print(f'[mixed] complete; reusing frozen model/policy: {final}',flush=True)
        return
    previous=seed_model;parameters=None;report=[]
    for index in range(1,m['rounds']+1):
        run=root/'rounds'/f'round_{index:02d}'
        if live:
            family=digest(dict(parent=sha(previous),policy=parameters,online=base['online'],
                replay={k:m['adaptation'][k] for k in ('episodes-per-count','rollout-steps')},
                search=base['planner-search'],adaptation=m['adaptation']))[:12]
            run=run/family
        done=run/'complete.json'
        if done.exists():
            record=json.loads(done.read_text(encoding='utf-8'))
            record=relocate(record,record.get('project_root',str(ROOT)))
            if record['input_sha256']!=sha(previous):raise ValueError('Previous alternating model changed')
            previous=Path(record['model'])
            if sha(previous)!=record['model_sha256']:raise ValueError('Completed alternating checkpoint changed')
            parameters=record['parameters'];report.append(record);continue
        cfg=copy.deepcopy(seed_cfg);cfg['paths']['run']=str(run)
        cfg['adaptation'].update(m['adaptation']);cfg['_alternating_replay']=True
        cfg['online'].update({'policy':'role_risk','gate-enabled':index>1})
        cfg=policy_cfg(cfg,parameters)
        cfg['_channel_clean_only']=False
        # Round one uses full upload and fixed alpha; later rounds use exactly
        # the last validated hard policy, including its upload gate.
        setup(cfg);device=device_for(cfg);model,saved=load(cfg,previous,device)
        if not saved.get('risk_trained') or not saved.get('curriculum_complete',True):
            raise ValueError('Seed semantic model has not completed task/channel/risk training')
        replay=run/'replay';collect(cfg,model,Windows(cfg,'train'),replay,sha(previous),device)
        del model;release()
        cfg['_semantic_initial']={'path':str(previous),'sha256':sha(previous)}
        cfg['_codec_task']={'version':'mixed_replay_v1','parent_sha256':sha(previous)}
        cfg.update(_replay_directory=str(replay),_replay_fraction=m['adaptation']['replay-fraction'],_retain_initial_best=True)
        cfg['training'].update(m['adaptation']['training'])
        cfg['training'].update({'initial-checkpoint':'','clean-warmup-epochs':0,'channel-ramp-epochs':0,
            'single-source-epochs':0,'source-warmup-epochs':0,'source-ramp-epochs':0,'risk-warmup-epochs':0})
        checkpoint=run/'joint/model.pt'
        if not (run/'joint/training_complete.json').exists():train(cfg)
        if not (run/'joint/training_complete.json').exists():return
        release()
        # Freeze the updated semantic model BEFORE searching the hard policy.
        parameters=search(cfg)
        check=validate_pair(cfg,checkpoint,parameters,run)
        record=dict(round=index,input_sha256=sha(previous),model=str(checkpoint),model_sha256=sha(checkpoint),
            parameters=parameters,validation=check,gate_in_replay=bool(cfg['online']['gate-enabled']))
        record['project_root']=str(ROOT)
        save_json(done,record);report.append(record);previous=checkpoint
    # Select the complete pair by the same predeclared validation objective;
    # do not assume the last alternating round is better.
    best=min(report,key=lambda r:r['validation']['objective'])
    previous=Path(best['model']);parameters=best['parameters']
    # A final policy-conditioned collection explicitly audits the final pair.
    # It does not update parameters or consume test labels.
    final=root/'final'
    if live and completed.exists():final=root/'final_revisions'/plan[:12]
    final.mkdir(parents=True,exist_ok=True)
    final_cfg=policy_cfg(seed_cfg,parameters);final_cfg['paths']['run']=str(final)
    final_cfg['_alternating_replay']=True;final_cfg['adaptation'].update(m['adaptation'])
    setup(final_cfg);device=device_for(final_cfg);model,_=load(final_cfg,previous,device)
    collect(final_cfg,model,Windows(final_cfg,'train'),final/'policy_audit_replay',sha(previous),device)
    del model;release()
    matched=validate_pair(final_cfg,previous,parameters,final)
    reference=validate_pair(final_cfg,seed_model,parameters,root/'offline_under_final_policy',False)
    default_parameters=dict(risk_mix_alpha=base['online']['risk-mix-alpha'],gate_threshold=base['online']['gate-threshold'])
    offline_default=validate_pair(final_cfg,seed_model,default_parameters,root/'offline_under_default_policy',False)
    adapted_default=validate_pair(final_cfg,previous,default_parameters,root/'adapted_under_default_policy',False)
    checksum=snapshot(previous,final/'joint/model.pt')
    if checksum!=sha(previous):raise ValueError('Published final checkpoint changed; use a new mixed experiment root')
    raw_input=Path(seed_cfg['paths']['run'])/'inputs/raw_model.pt'
    if raw_input.exists():snapshot(raw_input,final/'inputs/raw_model.pt')
    selected_search=Path(best['model']).parent.parent/final_cfg['planner-search']['output-directory']
    for filename in ('trials.json','trials.csv','comparison.json','optimization.png'):
        source=selected_search/filename
        if source.exists():snapshot(source,final/final_cfg['planner-search']['output-directory']/filename)
    # Legacy test/visualization code verifies the checkpoint hash of the policy.
    save_json(final/f'{final_cfg["planner-search"]["output-directory"]}/parameters.json',parameters)
    final_cfg['_mixed_final_pair']=True
    final_cfg['_mixed_reference_policy']={'risk-mix-alpha':default_parameters['risk_mix_alpha'],
        'gate-threshold':default_parameters['gate_threshold']}
    final_cfg['_saved_project_root']=str(ROOT)
    save_json(final/'config.json',final_cfg)
    save_json(root/'alternating_summary.json',dict(rounds=report,selected_round=best['round'],final_sha256=checksum,
        matched_validation=matched,offline_codec_with_final_policy=reference,
        offline_codec_with_default_policy=offline_default,adapted_codec_with_default_policy=adapted_default,
        validation_gain=reference['objective']-matched['objective'],
        note='No guaranteed improvement. Negative gain is retained. Test is never used for fitting.'))
    save_json(root/'complete.json',dict(model_sha256=checksum,final_config=(final/'config.json').relative_to(root).as_posix(),plan_signature=plan))
    print(f'[mixed] final matched pair: {final}; validation gain={reference["objective"]-matched["objective"]:.6f}',flush=True)


def dispatch(args):
    version=getattr(args,'version','v2')
    if args.action=='prepare':return prepare(args.settings,version)
    cfg,root=configuration(args.settings,version)
    if args.device:cfg['training']['device']=args.device
    if args.batch_size:
        cfg['training'].update({'batch-size':args.batch_size,'auto-batch-size':False})
        cfg['workflow']['codec']['task-training'].update({'batch-size':args.batch_size,'auto-batch-size':False})
        cfg['mixed-experiment']['adaptation']['training'].update({'batch-size':args.batch_size,'auto-batch-size':False})
    if args.action=='train_raw':
        from .train import train
        cfg['_channel_clean_only']=True
        return train(cfg)
    if args.action=='test_raw':
        from .train import test
        return test(cfg)
    if args.action=='train_codec':return alternating(cfg,root)
    if not (root/'complete.json').exists():raise FileNotFoundError('Complete mixed train_codec (alternating rounds) before final evaluation')
    selected=json.loads((root/'complete.json').read_text(encoding='utf-8'))
    final=json.loads((root/selected.get('final_config','final/config.json')).read_text(encoding='utf-8'))
    final=relocate(final,final.get('_saved_project_root',str(ROOT)))
    if final['model']!=stage_config(cfg,'semantic')['model']:
        raise ValueError('Selected final model uses an older semantic interface. Run python experiment_mixed.py train_codec first; the raw RSS checkpoint is reused.')
    if cfg.get('_mixed_live_config'):
        # Test keeps the selected weights/policy; execution/plot settings are
        # still taken from the sole user configuration on every invocation.
        final['training'].update({k:v for k,v in cfg['training'].items() if k in
            ('device','threads','workers','evaluation-batch-size','log-every')})
        final['observations'].update({k:cfg['observations'][k] for k in ('path-variants','windows-per-epoch','evaluation-windows')})
        final['workflow']['simulations']=copy.deepcopy(cfg['workflow']['simulations'])
        for k in ('render-every','save-animation','max-steps','seeds','evaluation-episodes-per-count','compare-short-history','comparison-history'):
            if k in cfg['online']:final['online'][k]=cfg['online'][k]
    if args.device:final['training']['device']=args.device
    if args.action=='test':
        from .train import test
        return test(final)
    if args.action=='closed_loop':
        from .online import closed_loop
        final['online']['use-optimized-parameters']=True
        return closed_loop(final)
    if args.action in ('train_baselines','simulate'):
        final['planner-search']=copy.deepcopy(cfg['planner-search'])
        for k in ('communication-weight','max-silent-decisions','coverage-discount',
                  'assignment-max-nodes','risk-mix-alpha','gate-threshold','map-risk-scale-db',
                  'source-risk-scale-m','source-existence-threshold'):
            if k in cfg['online']:final['online'][k]=cfg['online'][k]
        from simulations.paper.workflow import run
        return run(final,final['workflow']['simulations'],args,train=args.action=='train_baselines')
    raise ValueError(args.action)
