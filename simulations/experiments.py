"""Config-driven closed-loop, trade-off, control ablation and robustness suites."""
from __future__ import annotations
import copy
import json
from pathlib import Path
import numpy as np
from closedloop2d.e2e.data import Windows
from closedloop2d.e2e.settings import save_json
from .common import load_bundle,methods_available,sequence_names
from .episodes import run_cached,plot_episodes
from closedloop2d.e2e.planning import PLANNER_VERSION


def selected_parameters(cfg,sim,root,checksum):
    from .layout import result_root
    overall=Path(cfg.get('_simulation-result-root',root))
    candidates=[result_root(overall,'search')/'search/bo/parameters.json',root/'search/bo/parameters.json',Path(cfg['paths']['run'])/cfg['planner-search'].get('output-directory','planner_joint4')/'parameters.json']
    for path in candidates:
        if not path.exists():continue
        record=json.loads(path.read_text(encoding='utf-8'))
        if record.get('planner_version')!=PLANNER_VERSION:
            print(f'[skip] incompatible planner version: {path}',flush=True);continue
        if record['checkpoint_sha256']!=checksum:
            print(f'[skip] optimized parameters belong to a different checkpoint: {path}',flush=True);continue
        if 'communication_normalization' in record:
            if (record['communication_normalization']!=sim['search']['communication-normalization'] or record['objective']!=sim['search']['objective']):
                print(f'[skip] optimized objective differs: {path}',flush=True);continue
        elif sim['search']['communication-normalization']!='upload_fraction' or sim['search']['objective']!='six_time':
            print('[skip] production BO uses upload_fraction/six_time; run simulations search for this objective',flush=True);continue
        return record
    return None


def experiments(cfg,sim,root,device,mode='closed_loop',methods=None):
    if 'workflow' in cfg:
        from .common import LABELS
        LABELS['raw']='Raw RSS reference (ideal link)'
    folder=root/mode;folder.mkdir(parents=True,exist_ok=True)
    methods=methods or (sim['online']['tradeoff-methods'] if mode=='tradeoff' else
                        sim['online'].get('closed-loop-methods',['semantic','kriging']) if mode in ['closed_loop','long_sequence'] else ['semantic'])
    methods=methods_available(cfg,methods,folder);records=[]
    for method in methods:
        if method=='kriging':
            from .interpolation import KrigingReceiver,tune
            from .models import calibration_records
            from closedloop2d.e2e.settings import digest
            _,local,payload,main_checksum=load_bundle(cfg,'semantic',device)
            params=tune(Windows(local,'validation'),local,sim,root)
            records_rss=calibration_records(local,sim['baseline-training']['calibration-windows'])
            scale=float((2*(records_rss-.5).square().mean()).clamp_min(1e-8).sqrt())
            model=KrigingReceiver(local,params,scale,device,sim['kriging']['query-chunk'])
            checksum=digest(dict(method=method,main=main_checksum,parameters=params,scale=scale))
        else:model,local,payload,checksum=load_bundle(cfg,method,device)
        data=Windows(local,sim['evaluation']['split'])
        names=sequence_names(data,sim['evaluation']['max-sequences']);options=[]
        base=dict(policy='role_risk',gate=False)
        optimized=selected_parameters(local,sim,root,checksum) if method=='semantic' else None
        if method=='semantic' and mode in ['closed_loop','long_sequence','ablation','tradeoff'] and not optimized:
            raise ValueError('Optimize the four-direction planner first: python experiment.py simulate --simulation-stage search')
        if optimized:local['online']['risk-mix-alpha']=optimized['risk_mix_alpha']
        if mode in ['closed_loop','long_sequence','ablation']:
            policies=sim['online']['policies'] if mode=='closed_loop' else ['fixed','map_risk','role_risk']
            if mode=='long_sequence':policies=sim['online'].get('visualization-policies',['fixed','map_risk'])
            if method!='semantic':policies=['fixed']
            for policy in policies:options.append((f'{method}_{policy}_full',dict(base,policy=policy),{}))
            if method=='semantic':options.append((f'{method}_default_gate',dict(base,gate=True),{'alpha':cfg['online']['risk-mix-alpha']}))
            if optimized:options.append((f'{method}_optimized_gate',dict(base,gate=True),{'alpha':optimized['risk_mix_alpha'],'theta':optimized['gate_threshold']}))
            elif method=='semantic':save_json(folder/'missing_optimized_policy.json',{'command':'python experiment.py simulate --simulation-stage search','reason':'No checkpoint/objective-matched selected BO parameters'})
            if mode=='closed_loop' and method=='semantic':
                for algorithm in ['random','sobol']:
                    from .layout import result_root
                    overall=Path(local.get('_simulation-result-root',root))
                    path=result_root(overall,'search')/'search'/algorithm/'parameters.json'
                    if not path.exists():continue
                    selection=json.loads(path.read_text(encoding='utf-8'))
                    if (selection.get('planner_version')==PLANNER_VERSION and selection['checkpoint_sha256']==checksum and selection.get('objective')==sim['search']['objective']
                        and selection.get('communication_normalization')==sim['search']['communication-normalization']):
                        options.append((f'{method}_{algorithm}_selected_gate',dict(base,gate=True),
                                        {'alpha':selection['risk_mix_alpha'],'theta':selection['gate_threshold']}))
            if mode=='ablation' and method=='semantic':
                options.append((f'{method}_without_source_risk',dict(base,gate=True),
                                {'alpha':1.,'theta':optimized['gate_threshold']}))
                options.append((f'{method}_without_map_risk',dict(base,gate=True),
                                {'alpha':0.,'theta':optimized['gate_threshold']}))
                options.append((f'{method}_without_coverage',dict(base,gate=True),
                                {'theta':optimized['gate_threshold'],'coverage_discount':0.}))
                options.append((f'{method}_without_parameter_tuning',dict(base,gate=True),
                                {'alpha':cfg['online']['risk-mix-alpha'],'theta':cfg['online']['gate-threshold']}))
        elif mode=='tradeoff':
            for policy in ['fixed','role_risk']:
                for fraction in sim['online']['upload-fractions']:
                    options.append((f'{method}_{policy}_budget{fraction:g}',dict(base,policy=policy,upload_fraction=fraction),{'budget':fraction,'comparison':policy}))
            if method=='semantic':
                for theta in sim['online']['thresholds']:
                    options.append((f'{method}_semantic_gate{theta:g}',dict(base,gate=True),{'theta':theta,'comparison':'semantic_gate','budget':theta}))
        elif mode=='scalability':
            for fleet in sim['online']['fleets']:options.append((f'{method}_fleet{fleet}',dict(base,fleet=fleet),{'fleet':fleet}))
        elif mode=='robustness':
            for key,values in [('loss',sim['online']['loss-rates']),('measurement_noise',sim['online']['measurement-noise-db']),('localization_noise',sim['online']['localization-noise-m']),('downlink_loss',sim['online']['downlink-loss-rates'])]:
                for value in values:options.append((f'{method}_{key}{value:g}',dict(base,**{key:value}),{'sweep':key,key:value}))
            options.append((f'{method}_uplink_burst',dict(base,outage=sim['online']['outage-interval-s']),{'sweep':'uplink_burst'}))
        else:raise ValueError(mode)
        for label,controls,metadata in options:
            policy=controls['policy']
            if policy in ['role_risk','map_risk','joint_risk'] and not payload.get('risk_trained',False):
                raise ValueError('Risk-based planner requires a checkpoint trained past risk warm-up')
            run_cfg=copy.deepcopy(local)
            if 'theta' in metadata:run_cfg['online']['gate-threshold']=metadata['theta']
            if 'alpha' in metadata:run_cfg['online']['risk-mix-alpha']=metadata['alpha']
            if 'coverage_discount' in metadata:run_cfg['online']['coverage-discount']=metadata['coverage_discount']
            for name in names:
                for seed in sim['online']['seeds']:
                    path=folder/'episodes'/label/name/f'seed_{seed}'
                    summary,rows=run_cached(model,data,name,run_cfg,sim,device,seed,path,checksum,**controls)
                    record=json.loads((path/'result.json').read_text(encoding='utf-8'))
                    record['plot_metadata']=dict(metadata,method=method)
                    save_json(path/'result.json',record)
                    records.append((label,summary,rows,dict(metadata,method=method)))
        if mode=='scalability':
            from closedloop2d.e2e.settings import read_settings
            source_records=[];covered=set()
            data_sets=[('trained_distribution',data)]
            for i,extra in enumerate(sim.get('extra-datasets',[])):
                extra_cfg=read_settings(extra if isinstance(extra,str) else extra['settings'])
                for key in ['nx','ny','grid-spacing-m','receiver-height-m','truth-interval-s']:
                    if extra_cfg['data'][key]!=local['data'][key]:raise ValueError(f'Extra dataset geometry differs: {key}')
                for key in ['history','segment-samples','decision-interval-s','db-max']:
                    if extra_cfg['observations'][key]!=local['observations'][key]:raise ValueError(f'Extra dataset observation protocol differs: {key}')
                data_sets.append((f'extra_{i}',Windows(extra_cfg,sim['evaluation']['split'])))
            for dataset_label,extra_data in data_sets:
                for name in sequence_names(extra_data,sim['evaluation']['max-sequences']):
                    counts=np.asarray(extra_data.truth(name)['source_active']).sum(-1)
                    if np.ptp(counts):
                        print(f'[source-count] {name} has varying counts; not used for a constant-count sweep',flush=True);continue
                    count=int(counts[0]);covered.add(count)
                    for seed in sim['online']['seeds']:
                        label=f'{method}_{dataset_label}_sources{count}';path=folder/'source_episodes'/label/name/f'seed_{seed}'
                        summary,rows=run_cached(model,extra_data,name,local,sim,device,seed,path,checksum,policy='role_risk',gate=False)
                        source_records.append((label,summary,rows,{'method':method,'source_count':count}))
            if source_records:plot_episodes(source_records,cfg,sim,folder/'source_counts','source_count')
            save_json(folder/'source_count_coverage.json',{'available_counts':sorted(covered),
                'not_available':sorted(set([1,2,3])-covered),'extra_dataset_settings':sim.get('extra-datasets',[]),
                'note':'Unseen fleets/source counts are OOD tests, not evidence that mixed-count training was performed.'})
        del model
    if not records:raise ValueError('No trained model available for requested experiments')
    if mode=='tradeoff':
        for comparison in ['fixed','role_risk','semantic_gate']:
            selected=[r for r in records if r[3]['comparison']==comparison]
            if selected:
                out=folder/comparison;out.mkdir(exist_ok=True);plot_episodes(selected,cfg,sim,out,'budget')
    elif mode=='scalability':plot_episodes(records,cfg,sim,folder,'fleet')
    elif mode=='robustness':
        for key in ['loss','measurement_noise','localization_noise','downlink_loss','uplink_burst']:
            selected=[r for r in records if r[3]['sweep']==key]
            if selected:
                out=folder/key;out.mkdir(exist_ok=True);plot_episodes(selected,cfg,sim,out,None if key=='uplink_burst' else key)
    else:plot_episodes(records,cfg,sim,folder)
    return records
