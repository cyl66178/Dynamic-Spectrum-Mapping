"""Frozen-model closed-loop simulation; optional hard gate and BO calibration."""
from __future__ import annotations
import csv
import json
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from .data import Windows,initial_positions,plan_paths,observe
from .timing import horizons,accumulated
from .settings import VERSION,digest,save_json,task_checkpoint
from .train import setup,device_for,load_model,inference_settings


from .planning import role_values,plan_joint,PLANNER_VERSION


def search_names(data,limit):
    """Mixed experiment uses a per-count episode budget, legacy keeps its limit."""
    names=sorted({r[0] for r in data.refs})
    if not data.cfg['observations'].get('stratified-windows',False):return names[:limit]
    return [name for count in data.cfg['data']['source-counts']
            for name in [n for n in names if data.records[n]['source_count']==count][:limit]]

def predicted_rss(out,paths,cfg):
    """Reference is generated NOW for the next commanded path, then cached/downlinked."""
    maps=out['maps'][0].detach().cpu().numpy()*(cfg['observations']['db-max']+120.)-120.
    s=cfg['observations']['segment-samples'];u=len(paths);pred=np.empty((u,s),np.float32)
    times=np.arange(1,s+1)*5/s
    for j,t in enumerate(times):
        offsets=np.asarray(horizons(cfg))
        hi=min(int(np.searchsorted(offsets,t)),len(offsets)-1);lo=max(0,hi-1)
        alpha=(t-offsets[lo])/max(float(offsets[hi]-offsets[lo]),1e-9)
        if np.issubdtype(paths.dtype,np.integer):
            y,x=paths[:,j+1].T
            power=(1-alpha)*10**(maps[lo,y,x]/10.)+alpha*10**(maps[hi,y,x]/10.)
        else:
            from ..protocol import power_bilinear
            power=(1-alpha)*power_bilinear(maps[lo],paths[:,j+1])+alpha*power_bilinear(maps[hi],paths[:,j+1])
        pred[:,j]=(10*np.log10(np.maximum(power,1e-12))+120.)/(cfg['observations']['db-max']+120.)
    return pred


def predicted_packet(model,out,paths,cfg,device):
    pred=predicted_rss(out,paths,cfg)
    code=model.encode(torch.from_numpy(pred).to(device))
    return model.radio(code,cfg['training']['validation-snr-db'],noise=False)[0].detach()


def source_metrics(out,truth,active,world):
    pred=out['source_xy'][0,0].detach().cpu().numpy()*world
    pactive=out['existence_logits'][0,0].sigmoid().detach().cpu().numpy()>.5
    count_error=abs(int(pactive.sum())-int(active.sum()))
    gt=truth[active,:2]
    if not len(gt) or not pactive.any():return None,count_error
    cost=np.sum((pred[pactive,None]-gt[None])**2,-1);a,b=linear_sum_assignment(cost)
    return float(cost[a,b].mean()),count_error


def rollout(model,data,name,cfg,device,seed,policy,max_steps=0,gate=None,folder=None,path_rule=None):
    truth=data.truth(name);maps=truth['maps_dbm'];valid=np.array(truth['valid_mask'])
    if valid.ndim==3:valid=valid[0]
    rng=np.random.default_rng(seed);torch.manual_seed(seed)
    if device.type=='cuda':torch.cuda.manual_seed_all(seed)
    o=cfg['observations'];h,w=maps.shape[1:];world=w*cfg['data']['grid-spacing-m'];span=o['db-max']+120.
    positions=initial_positions(rng,valid,o['uavs'],headings=4);paths=plan_paths(positions,valid,rng,
        separation_cells=o['min-separation-m']/cfg['data']['grid-spacing-m'],headings=4)
    heights=torch.from_numpy(np.array(truth['building_height_m'][None,None],np.float32)/cfg['data']['receiver-height-m']).to(device)
    codes=[];poses=[];real=[];expected=None;rows=[];path_history=[];failures=0
    gate=cfg['online']['gate-enabled'] if gate is None else gate
    max_steps=max_steps or cfg['online']['max-steps']
    roles=np.full(o['uavs'],-1)
    with torch.inference_mode():
        for index,end in enumerate(range(5,len(maps)-5,5)):
            if max_steps and index>=max_steps:break
            rss,_=observe(maps,end,paths,cfg)
            inputs=torch.from_numpy(rss).to(device)
            canonical=model.radio(model.encode(inputs),cfg['training']['validation-snr-db'],noise=False)[0]
            if expected is None or not gate:upload=np.ones(o['uavs'],bool)
            else:
                difference=((canonical-expected).square().mean(-1).sqrt()/2).clamp(0,1)
                # Role-adaptive gating mirrors the simulation path: trackers
                # keep source evidence, explorers exploit map smoothness.
                shared=float(cfg['online']['gate-threshold'])
                theta_tracker=cfg['online'].get('gate-threshold-tracker')
                theta_explorer=cfg['online'].get('gate-threshold-explorer')
                if theta_tracker is None and theta_explorer is None:
                    upload=(difference>shared).cpu().numpy()
                else:
                    theta=np.where(roles>=0,shared if theta_tracker is None else float(theta_tracker),
                                   shared if theta_explorer is None else float(theta_explorer))
                    upload=(difference.cpu().numpy()>theta)
                # A deterministic age cap prevents indefinite reliance on predictions.
                for u in range(o['uavs']):
                    silence=0
                    for flags in reversed(real):
                        if flags[u]:break
                        silence+=1
                    if silence>=cfg['online']['max-silent-decisions']:upload[u]=True
            received,_=model.receive(inputs,cfg['training']['validation-snr-db'])
            mask=torch.from_numpy(upload).to(device)
            if expected is not None:
                received=torch.where(mask[:,None],received,expected)
            # Silent data uses the previously downlinked packet, not a new current-frame guess.
            codes.append(received);real.append(upload.copy())
            pos=torch.from_numpy(paths[:,1:].astype(np.float32)/np.array([h-1,w-1],np.float32)).to(device)
            poses.append(pos);path_history.append(paths.copy());positions=paths[:,-1]
            memory_mode=accumulated(cfg)
            t=min(len(codes),o.get('memory-history',o['history']))
            out=model.predict_received(torch.stack(codes[-t:])[None],torch.stack(poses[-t:])[None],
                heights,torch.from_numpy(np.array(real[-t:])[None]).to(device))
            pred=out['maps'][0].cpu().numpy()*span-120.
            offsets=np.asarray(horizons(cfg))
            mse=[float(((pred[k]-maps[end+seconds])**2)[valid].mean()) for k,seconds in enumerate(offsets)]
            src,count_error=source_metrics(out,np.array(truth['source_positions_xyz'][end]),
                np.array(truth['source_active'][end]),world)
            payload=float(upload.mean())
            row=dict(time_s=end,current_mse_db2=mse[0],mean_mse_db2=float(np.mean(mse)),
                upload_fraction=payload,complex_channel_uses=int(upload.sum())*cfg['model']['semantic-dim']//2,
                source_mse_m2=src,count_error=count_error,warmup=False if memory_mode else index<o['history']-1,
                objective=float(np.mean(mse))/span**2+cfg['online']['communication-weight']*payload,
                trackers=int((roles>=0).sum()))
            row.update({f'mse_t{seconds}_db2':v for seconds,v in zip(offsets,mse)});rows.append(row)
            if memory_mode:
                row.update(history_seconds=t*5,memory_coverage_fraction=float(out['memory_coverage'][0][torch.from_numpy(valid).to(device)].float().mean()))
                if cfg['online'].get('compare-short-history',False):
                    short=min(t,cfg['online'].get('comparison-history',o['history']))
                    reference=model.predict_received(torch.stack(codes[-short:])[None],torch.stack(poses[-short:])[None],
                        heights,torch.from_numpy(np.array(real[-short:])[None]).to(device))
                    baseline=reference['maps'][0].cpu().numpy()*span-120.
                    for k,seconds in enumerate(offsets):row[f'short_mse_t{seconds}_db2']=float(((baseline[k]-maps[end+seconds])**2)[valid].mean())
            if folder is not None and cfg['online']['render-every'] and (index%cfg['online']['render-every']==0
                    or (max_steps and index+1==max_steps) or end+5>=len(maps)-5):
                snapshot=Path(folder)/f'frame_{end:04d}.npz';snapshot.parent.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(snapshot,forecast_seconds=offsets,predicted_maps_dbm=pred,true_maps_dbm=maps[end+offsets],
                    map_risk_db2=out['map_risk_db2'][0].cpu().numpy(),source_xy_m=out['source_xy'][0].cpu().numpy()*world,
                    source_risk_m2=out['source_risk_m2'][0].cpu().numpy(),
                    source_risk_map_m2=out['source_risk_map_m2'][0].cpu().numpy(),
                    source_exists=out['existence_logits'][0].sigmoid().cpu().numpy(),paths_yx=paths,
                    upload=upload,roles=roles,time_s=end,grid_spacing_m=cfg['data']['grid-spacing-m'],
                    building_height_m=truth['building_height_m'],
                    true_source_xy_m=truth['source_positions_xyz'][end+offsets,:,:2],
                    true_source_active=truth['source_active'][end+offsets],
                    **({'input_matrices':out['input_matrices'][0].cpu().numpy()} if 'input_matrices' in out else {}))
            if (max_steps and index+1>=max_steps) or end+5>=len(maps)-5:break
            try:
                if path_rule is not None:paths,roles=path_rule(out,positions,valid,cfg)
                elif policy=='role_risk':paths,roles=plan_joint(out,positions,valid,cfg)
                else:
                    values,roles=role_values(out,positions,cfg,policy)
                    paths=plan_paths(positions,valid,rng,values=None if policy=='fixed' else values,
                        previous=paths if policy=='fixed' else None,
                        separation_cells=o['min-separation-m']/cfg['data']['grid-spacing-m'],headings=4)
            except ValueError:
                failures+=1;break
            expected=predicted_packet(model,out,paths,cfg,device)
            if index%10==0:print(f'[closed-loop] {name} step={index+1} t={end}s RMSE={mse[0]**.5:.3f} upload={upload.sum()}/{len(upload)}',flush=True)
    evaluated=[r for r in rows if not r['warmup']]
    summary={k:float(np.mean([r[k] for r in evaluated])) if evaluated else 0.
             for k in ['current_mse_db2','mean_mse_db2','upload_fraction','objective','count_error']}
    summary.update(sequence=name,steps=len(rows),evaluated_steps=len(evaluated),path_failures=failures,
        completed=failures==0 and bool(evaluated),policy=policy,seed=seed)
    if cfg['observations'].get('stratified-windows',False):summary['source_count']=data.records[name]['source_count']
    if rows and 'short_mse_t0_db2' in rows[0]:
        summary['short_history_current_mse_db2']=float(np.mean([r['short_mse_t0_db2'] for r in rows]))
        summary['memory_current_mse_gain_db2']=summary['short_history_current_mse_db2']-summary['current_mse_db2']
        summary['comparison']='Same received packets, executed paths and model; only history retention differs. Includes startup.'
    if not summary['completed']:summary['objective']=1000.
    if folder is not None:
        folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
        with (folder/'history.csv').open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        np.savez_compressed(folder/'flown_paths.npz',paths_yx=np.array(path_history),real_packets=np.array(real))
        save_json(folder/'summary.json',summary)
        if cfg['online']['render-every']:
            from .visualization import render_episode
            render_episode(folder,cfg)
    return summary


def closed_loop(cfg):
    cfg=inference_settings(cfg)
    if cfg['online'].get('use-optimized-parameters',False):
        from hashlib import sha256
        record=json.loads((Path(cfg['paths']['run'])/cfg['planner-search'].get('output-directory','planner_joint4')/'parameters.json').read_text())
        expected=sha256(task_checkpoint(cfg).read_bytes()).hexdigest()
        if record.get('planner_version')!=PLANNER_VERSION:raise ValueError('Re-optimize for the four-direction joint-role planner')
        if record['checkpoint_sha256']!=expected:raise ValueError('Planner parameters belong to another joint model')
        cfg['online'].update({'risk-mix-alpha':record['risk_mix_alpha'],'gate-threshold':record['gate_threshold'],
                              'gate-enabled':True,'policy':'role_risk'})
    setup(cfg);device=device_for(cfg);model,payload=load_model(cfg,device);data=Windows(cfg,'test')
    if cfg['online']['policy']!='fixed' and not payload['risk_trained']:raise ValueError('Risk heads still in warm-up; continue joint training')
    names=sorted({r[0] for r in data.refs})
    if cfg['observations'].get('stratified-windows',False):
        names=search_names(data,cfg['online'].get('evaluation-episodes-per-count',3))
    mode=(f'gate_a{cfg["online"]["risk-mix-alpha"]:.4f}_theta{cfg["online"]["gate-threshold"]:.4f}'
          if cfg['online']['gate-enabled'] else 'full_upload')
    if cfg['online']['max-steps']:mode+=f'_steps{cfg["online"]["max-steps"]}'
    root=Path(cfg['paths']['run'])/cfg['online'].get('output-directory','closed_loop')/f'{PLANNER_VERSION}_{cfg["online"]["policy"]}_{mode}'
    save_json(root/'evaluation_settings.json',dict(config=cfg,checkpoint_epoch=payload['epoch']))
    summaries=[]
    for name in names:
        for seed in cfg['online']['seeds']:
            summaries.append(rollout(model,data,name,cfg,device,seed,cfg['online']['policy'],folder=root/name/f'seed_{seed}'))
    save_json(root/'summary.json',dict(config=cfg['online'],episodes=summaries))
    from .visualization import render_overview
    render_overview(cfg)
    print(json.dumps(summaries,indent=2),flush=True)


def optimize(cfg):
    """Optional two-parameter GP expected-improvement; identical hard train/test policy."""
    import copy
    from scipy.special import ndtr
    from scipy.stats import qmc
    cfg=inference_settings(cfg)
    setup(cfg);device=device_for(cfg);model,payload=load_model(cfg,device)
    if not payload['risk_trained'] or not payload.get('curriculum_complete',True):
        raise ValueError('Finish the joint task/channel/risk curriculum before optimizing the policy')
    train=Windows(cfg,'train');validation=Windows(cfg,'validation');settings=cfg['planner-search']
    checkpoint=task_checkpoint(cfg)
    from hashlib import sha256
    checksum=sha256(checkpoint.read_bytes()).hexdigest()
    bounds=np.array([1.,2**-.5])
    context=digest(dict(planner_version=PLANNER_VERSION,gate_bounds=bounds.tolist(),model=checksum,protocol=payload['identity'],online=cfg['online'],search=settings))
    root=Path(cfg['paths']['run'])/settings.get('output-directory','planner_joint4');file=root/'trials.json'
    previous=json.loads(file.read_text()) if file.exists() else dict(context=context,trials=[])
    if previous['context']!=context:raise ValueError('Planner search settings/checkpoint changed; use a new planner output directory')
    trials=previous['trials'];train_names=search_names(train,settings['train-episodes'])
    def assess(params,dataset,names,policy='role_risk',gate=True):
        local=copy.deepcopy(cfg);local['online'].update({'risk-mix-alpha':float(params[0]),'gate-threshold':float(params[1]),'gate-enabled':gate})
        result=[rollout(model,dataset,name,local,device,seed,policy,max_steps=settings['steps'],gate=gate)
                for name in names for seed in settings['seeds']]
        summary={k:float(np.mean([r[k] for r in result])) for k in ['objective','mean_mse_db2','current_mse_db2','upload_fraction']}
        summary['episodes']=result
        summary['feasible']=all(r['completed'] for r in result)
        if not summary['feasible']:summary['objective']=1e3
        return summary
    if not train_names:raise ValueError('No training episodes available for planner search')
    print(f'[BO] checkpoint epoch={payload["epoch"]}; {len(train_names)} train sequences x {len(settings["seeds"])} seeds x {settings["steps"]} decisions/trial; output={root}',flush=True)
    for trial in range(len(trials),settings['trials']):
        if trial<settings['initial-trials']:
            baseline=[cfg['online']['risk-mix-alpha'],cfg['online']['gate-threshold']]
            anchors=[baseline,[0.,baseline[1]],[1.,baseline[1]],[baseline[0],0.],[baseline[0],bounds[1]]]
            params=np.array(anchors[trial]) if trial<len(anchors) else qmc.Sobol(2,scramble=True,seed=cfg['training']['seed']).random_base2(8)[trial]*bounds
        else:
            x=np.array([r['parameters'] for r in trials])/bounds;y=np.array([r['cost'] for r in trials]);scale=max(y.std(),1e-6);yn=(y-y.mean())/scale
            def kernel(a,b):
                r=np.sqrt(np.square((a[:,None]-b[None])/.25).sum(-1))
                z=np.sqrt(5)*r;return (1+z+z*z/3)*np.exp(-z)
            # Fixed Matérn length scale is intentional for this small, optional 2-D search.
            K=kernel(x,x)+np.eye(len(x))*1e-4;L=np.linalg.cholesky(K)
            pool=qmc.Sobol(2,scramble=True,seed=trial+42).random_base2(10)
            cross=kernel(pool,x);mu=cross@np.linalg.solve(L.T,np.linalg.solve(L,yn))
            sd=np.sqrt(np.maximum(1-np.square(np.linalg.solve(L,cross.T)).sum(0),1e-9))
            improvement=yn.min()-mu-.01;z=improvement/sd
            ei=improvement*ndtr(z)+sd*np.exp(-z*z/2)/np.sqrt(2*np.pi)
            ei[np.min(np.linalg.norm(pool[:,None]-x[None],axis=-1),axis=1)<1e-5]=-np.inf
            params=pool[np.argmax(ei)]*bounds
        import time
        start=time.perf_counter();metrics=assess(params,train,train_names);value=metrics['objective']
        trials.append(dict(trial=trial,parameters=params.tolist(),cost=value,metrics=metrics,seconds=time.perf_counter()-start))
        save_json(file,dict(context=context,trials=trials));print(f'[BO] {trial+1}/{settings["trials"]} alpha/theta={params} cost={value:.6f}',flush=True)
    finalists=[r for r in sorted(trials,key=lambda r:r['cost']) if r['metrics']['feasible']][:settings['finalists']]
    finalists=[dict(trial='default',parameters=[cfg['online']['risk-mix-alpha'],cfg['online']['gate-threshold']])]+finalists
    names=search_names(validation,settings['validation-episodes'])
    checked=[]
    for r in finalists:
        metrics=assess(r['parameters'],validation,names)
        checked.append(dict(r,validation_cost=metrics['objective'],validation_metrics=metrics))
    feasible=[r for r in checked if r['validation_metrics']['feasible']]
    best=min(feasible,key=lambda r:r['validation_cost']) if feasible else None
    if not any(r['validation_metrics']['feasible'] for r in checked):
        raise ValueError('All validation candidates failed path planning; no usable planner parameters saved')
    save_json(root/'parameters.json',dict(version=VERSION,planner_version=PLANNER_VERSION,checkpoint_sha256=checksum,
        risk_mix_alpha=best['parameters'][0],gate_threshold=best['parameters'][1],validation_cost=best['validation_cost'],finalists=checked))
    default=[cfg['online']['risk-mix-alpha'],cfg['online']['gate-threshold']]
    comparison={
        'fixed_full':assess(default,validation,names,policy='fixed',gate=False),
        'risk_full':assess(default,validation,names,gate=False),
        'default_gate':assess(default,validation,names),
        'optimized_gate':best['validation_metrics']}
    report=dict(checkpoint_sha256=checksum,steps=settings['steps'],seeds=settings['seeds'],validation_sequences=names,
        comparison=comparison,training_cost_range=[min(r['cost'] for r in trials),max(r['cost'] for r in trials)])
    save_json(root/'comparison.json',report)
    with (root/'trials.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=['trial','alpha','theta','cost','current_rmse_db','mean_rmse_db','upload_fraction','seconds']);writer.writeheader()
        for r in trials:
            m=r.get('metrics',{});writer.writerow(dict(trial=r['trial']+1,alpha=r['parameters'][0],theta=r['parameters'][1],cost=r['cost'],
                current_rmse_db=m.get('current_mse_db2',0)**.5,mean_rmse_db=m.get('mean_mse_db2',0)**.5,upload_fraction=m.get('upload_fraction'),seconds=r.get('seconds')))
    from .visualization import render_search
    render_search(root,trials,comparison)
    print('[BO] Validation comparison (same sequences, seeds and decision budget):',flush=True)
    for label,m in comparison.items():print(f'  {label}: current RMSE={m["current_mse_db2"]**.5:.3f} dB; output-horizon RMSE={m["mean_mse_db2"]**.5:.3f} dB; upload={m["upload_fraction"]:.3f}; cost={m["objective"]:.6f}',flush=True)
    print(f'[BO] saved {root / "parameters.json"}',flush=True)
