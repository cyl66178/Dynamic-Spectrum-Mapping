"""Actual frozen-model causal flights; no ground truth reaches the planner/gate."""
from __future__ import annotations
import copy
import time
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
from closedloop2d.e2e.data import Windows,initial_positions,plan_paths,observe
from closedloop2d.e2e.online import role_values,predicted_packet,source_metrics
from closedloop2d.e2e.settings import save_json
from closedloop2d.protocol import synchronous_separation
from .common import (LABELS,load_bundle,sequence_names,dataset_signature,cached_result,store_result,
                     write_csv,clustered_interval,synchronize)
from .planners import select_paths
from closedloop2d.e2e.planning import plan_joint,PLANNER_VERSION
from closedloop2d.e2e.timing import horizons
from .style import curve,finish,maps_panel


def display_policy(label):
    for method in ['kriging','raw','pca','reconstruction','cnn_gru']:
        if label.startswith(method+'_'):
            return LABELS[method]+(' (fixed paths)' if label.endswith('fixed_full') else ''),9+['kriging','raw','pca','reconstruction','cnn_gru'].index(method)
    for token,text,index in [('optimized_gate','BO-selected gate',5),('random_selected_gate','Random-search gate',6),
                              ('sobol_selected_gate','Sobol-search gate',7),('default_gate','Default semantic gate',8),
                              ('joint_risk_full','Centralized risk coverage',4),('role_risk_full','Role-risk paths, full upload',3),
                              ('map_risk_full','Map-risk paths, full upload',2),('random_full','Random paths, full upload',1),
                              ('fixed_full','Predefined paths, full upload',0)]:
        if label.endswith(token):return text,index
    return label.replace('_',' '),None


def objective(mse,communication,cfg):
    return mse/(cfg['observations']['db-max']+120.)**2+cfg['online']['communication-weight']*communication


def episode(model,data,name,cfg,sim,device,seed,policy='role_risk',gate=False,folder=None,
            max_steps=0,upload_fraction=1.,loss=0.,measurement_noise=None,localization_noise=0.,
            outage=None,fleet=None,downlink_loss=0.,planner=None,replay_paths=None,random_spatial=False,decision_probe=None,
            initial_flight=None,inference_probe=None):
    local=copy.deepcopy(cfg)
    if measurement_noise is None:
        measurement_noise=float(local['observations'].get('measurement-noise-db',0.2))
    if fleet:local['observations']['uavs']=fleet
    o=local['observations'];truth=data.truth(name);maps=truth['maps_dbm'];h,w=maps.shape[-2:]
    valid=np.array(truth['valid_mask']);valid=valid[0] if valid.ndim==3 else valid
    spacing=local['data']['grid-spacing-m'];world=w*spacing;span=o['db-max']+120.
    heights=torch.from_numpy(np.array(truth['building_height_m'][None,None],np.float32)/local['data']['receiver-height-m']).to(device)
    if initial_flight is None:
        positions=initial_positions(np.random.default_rng(seed),valid,o['uavs'],headings=4)
        paths=plan_paths(positions,valid,np.random.default_rng(seed+1),separation_cells=o['min-separation-m']/spacing,headings=4)
    else:
        continuous=bool(local['online'].get('constant-speed-rays',False) or local['online'].get('planner-headings',4)==8)
        paths=np.array(initial_flight,dtype=np.float64 if continuous else np.int32,copy=True)
        if paths.shape!=(o['uavs'],31,2):raise ValueError('Initial flight must contain eight continuous 30-move paths')
        positions=paths[:,0]
        from closedloop2d.e2e.data import candidates,constant_speed_candidates
        get_candidates=constant_speed_candidates if continuous else candidates
        headings=local['online'].get('planner-headings',4)
        if any(not any(np.allclose(p,q,rtol=0,atol=1e-8) for q in get_candidates(p[0],valid,headings=headings)) for p in paths):
            raise ValueError('Initial flight contains an infeasible ray')
        if any(synchronous_separation(p,q)<o['min-separation-m']/spacing for i,p in enumerate(paths) for q in paths[i+1:]):
            raise ValueError('Initial flight violates fleet separation')
    codes=[];poses=[];flags=[];expected=None;rows=[];flight=[];snapshots=[];roles=np.full(o['uavs'],-1);failures=0
    # The counterfactual value is evaluated at the same target time and with
    # the same other packets.  It therefore measures the marginal value of
    # the selected UAV packet, rather than conflating it with source motion.
    value_every=max(1,int(sim.get('evaluation',{}).get('single-step-value-every',4)))
    value_enabled=bool(sim.get('evaluation',{}).get('single-step-value-enabled',False))
    force_upload=np.ones(o['uavs'],bool);held=np.zeros(o['uavs'],bool);policy_upload=None
    latencies=[];incumbents=[];start=time.perf_counter()
    limit=max_steps or sim['online']['max-steps'];capacity=(o['segment-samples']/2)*o['uavs']
    desired=np.asarray(sim['evaluation'].get('long-sequence-times-s',sim['evaluation']['snapshot-times-s']))
    all_ends=list(range(5,len(maps)-5,5));all_ends=all_ends[:limit] if limit else all_ends
    snapshot_ends={min(all_ends,key=lambda t:abs(t-x)) for x in desired} if all_ends else set()
    with torch.inference_mode():
        for index,end in enumerate(all_ends):
            if replay_paths is not None:paths=np.asarray(replay_paths[index],dtype=np.int32)
            rng=np.random.default_rng(seed*100003+index);torch.manual_seed(seed*100003+index)
            if device.type=='cuda':torch.cuda.manual_seed_all(seed*100003+index)
            rss,_=observe(maps,end,paths,local)
            sample_positions=paths[:,1:].astype(np.float32)
            if random_spatial:
                cells=np.argwhere(valid);chosen=rng.choice(len(cells),o['uavs']*o['segment-samples'],replace=False)
                sample_positions=cells[chosen].reshape(o['uavs'],o['segment-samples'],2).astype(np.float32)
                iy,ix=sample_positions.astype(int).transpose(2,0,1)
                rss=np.clip((maps[end,iy,ix]+120.)/span,0,1).astype(np.float32)
                levels=2**o['raw-rss-bits']-1;rss=np.round(rss*levels)/levels
            if measurement_noise:rss=np.clip(rss+rng.normal(0,measurement_noise/span,rss.shape),0,1).astype(np.float32)
            inputs=torch.from_numpy(rss).to(device)
            synchronize(device);tick=time.perf_counter()
            encoded=model.encode(inputs);canonical=model.radio(encoded,local['training']['validation-snr-db'],False)[0]
            synchronize(device);encode_s=time.perf_counter()-tick
            if expected is None:attempt=np.ones(o['uavs'],bool)
            elif policy_upload is not None:
                # A joint PPO action issued at the previous decision commands
                # both this flight and its upload. No semantic threshold is
                # applied to this independent upload policy.
                attempt=policy_upload.copy()
            elif gate:
                # Role-adaptive gating: trackers protect source-localization
                # evidence while explorers exploit map smoothness. Both fall
                # back to the single shared threshold when unset.
                difference=((canonical-expected).square().mean(-1).sqrt()/2).clamp(0,1).cpu().numpy()
                shared=float(local['online']['gate-threshold'])
                theta_tracker=local['online'].get('gate-threshold-tracker')
                theta_explorer=local['online'].get('gate-threshold-explorer')
                if theta_tracker is None and theta_explorer is None:theta=np.full(o['uavs'],shared)
                else:theta=np.where(roles>=0,shared if theta_tracker is None else float(theta_tracker),
                                    shared if theta_explorer is None else float(theta_explorer))
                attempt=difference>theta
                for u in range(o['uavs']):
                    silent=0
                    for flag in reversed(flags):
                        if flag[u]:break
                        silent+=1
                    if silent>=local['online']['max-silent-decisions']:attempt[u]=True
            else:attempt=rng.random(o['uavs'])<upload_fraction
            attempt|=force_upload
            successful=attempt&(rng.random(o['uavs'])>=loss)
            if outage and outage[0]<=end<outage[1]:successful[:]=False
            # Channel realization is drawn for every UAV for paired comparisons;
            # only attempted packets are charged, only successful ones reset age.
            received,_=model.radio(encoded,local['training']['validation-snr-db'],noise=not getattr(model,'_clean_only',False))
            reference=expected if expected is not None else torch.zeros_like(received)
            received=torch.where(torch.from_numpy(successful).to(device)[:,None],received,reference)
            codes.append(received);flags.append(successful)
            pos=sample_positions
            if localization_noise:pos=np.clip(pos+rng.normal(0,localization_noise/spacing,pos.shape),0,np.array([h-1,w-1])).astype(np.float32)
            poses.append(torch.from_numpy(pos/np.array([h-1,w-1],np.float32)).to(device));flight.append(paths.copy())
            count=min(len(codes),o.get('memory-history',o['history']))
            synchronize(device);tick=time.perf_counter()
            out=model.predict_received(torch.stack(codes[-count:])[None],torch.stack(poses[-count:])[None],heights,
                                       torch.from_numpy(np.array(flags[-count:])[None]).to(device))
            synchronize(device);infer_s=time.perf_counter()-tick
            pred=out['maps'][0].cpu().numpy()*span-120
            offsets=np.asarray(horizons(local))
            mask=np.array(truth['valid_mask'][end+offsets]) if truth['valid_mask'].ndim==3 else np.broadcast_to(valid,(len(offsets),h,w))
            mse=[float(np.mean((pred[k][mask[k]]-maps[end+seconds][mask[k]])**2)) for k,seconds in enumerate(offsets)]
            value_sum=0.0;value_count=0;value_u=[None]*o['uavs']
            value_gain_u=[None]*o['uavs'];value_cost_u=[None]*o['uavs']
            value_measured=value_enabled and index % value_every == 0 and expected is not None
            if value_measured:
                value_u=[0. if not flag else None for flag in successful]
                # Use the actual current target and retain every random/channel
                # realization.  A silent packet has zero marginal value by
                # definition, since it was not part of this received state.
                for u in np.flatnonzero(successful):
                    cf=torch.stack(codes[-count:]).clone()
                    cf[-1,u]=expected[u]
                    cf_flags=np.array(flags[-count:],dtype=bool).copy();cf_flags[-1,u]=False
                    cf_out=model.predict_received(cf[None],torch.stack(poses[-count:])[None],heights,
                        torch.from_numpy(cf_flags[None]).to(device))
                    cf_maps=cf_out['maps'][0].detach().cpu().numpy()*span-120.
                    without=np.mean([np.mean((cf_maps[k][mask[k]]-maps[end+seconds][mask[k]])**2) for k,seconds in enumerate(offsets)])
                    # Same map+communication objective as the paper suite. The
                    # marginal contributions need not sum to fleet improvement.
                    gain=(without-float(np.mean(mse)))/span**2
                    charge=(1/o['uavs'] if sim['search']['communication-normalization']=='upload_fraction'
                            else (encoded.shape[-1]/2)/capacity)
                    cost=local['online']['communication-weight']*charge
                    value_gain_u[u]=float(gain);value_cost_u[u]=float(cost)
                    value_u[u]=float(gain-cost)
                    value_sum+=value_u[u];value_count+=1
            src,count_error=source_metrics(out,np.array(truth['source_positions_xyz'][end]),np.array(truth['source_active'][end]),world)
            uses=int(attempt.sum())*encoded.shape[-1]/2
            normalized_uses=uses/capacity
            comm=normalized_uses if sim['search']['communication-normalization']=='full_raw_channel_uses' else float(attempt.mean())
            chosen_mse=mse[0] if sim['search']['objective']=='current' else float(np.mean(mse))
            separation=min((synchronous_separation(p,q)*spacing for i,p in enumerate(paths) for q in paths[i+1:]),default=world)
            row=dict(sequence=name,seed=seed,time_s=end,current_mse_db2=mse[0],mean_mse_db2=float(np.mean(mse)),
                causal_interval_mse_db2=float(np.mean(mse[:5])),source_mse_m2=src,count_mae=count_error,
                upload_fraction=float(attempt.mean()),received_fraction=float(successful.mean()),complex_channel_uses=uses,
                normalized_communication=normalized_uses,communication_penalty=comm,objective=objective(chosen_mse,comm,local),warmup=False if 'memory-history' in o else index<o['history']-1,
                trackers=int((roles>=0).sum()),emergency_holds=int(held.sum()),minimum_separation_m=float(separation),encode_ms=1000*encode_s,inference_ms=1000*infer_s,
                marginal_packet_value=float(value_sum/o['uavs']) if value_measured else None,
                value_measured=bool(value_measured),single_step_value_samples=int(value_count),
                single_step_value_u=value_u,single_step_gain_u=value_gain_u,
                single_step_cost_u=value_cost_u,packet_roles=roles.tolist(),
                gate_theta_explorers=float(local['online'].get('gate-threshold-explorer',
                    local['online']['gate-threshold'])) if gate else None,
                gate_theta_trackers=float(local['online'].get('gate-threshold-tracker',
                    local['online']['gate-threshold'])) if gate else None)
            row.update({f'mse_t{seconds}_db2':value for seconds,value in zip(offsets,mse)})
            if inference_probe is not None:inference_probe(end,out)
            if folder is not None and end in snapshot_ends:
                path=Path(folder)/f'frame_{end:04d}.npz';path.parent.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(path,predicted_maps_dbm=pred,true_maps_dbm=maps[end+offsets],map_risk_db2=out['map_risk_db2'][0].cpu().numpy(),
                    source_risk_map_m2=out['source_risk_map_m2'][0].cpu().numpy(),source_xy_m=out['source_xy'][0].cpu().numpy()*world,
                    source_exists=out['existence_logits'][0].sigmoid().cpu().numpy(),paths_yx=paths,upload=attempt,received=successful,
                    roles=roles,time_s=end,building_height_m=truth['building_height_m'],true_source_xy_m=truth['source_positions_xyz'][end,:,:2],
                    true_source_active=truth['source_active'][end])
                snapshots.append(end)
            positions=paths[:,-1]
            values,roles=role_values(out,positions,local,'role_risk' if policy=='role_risk' else 'map_risk')
            synchronize(device);tick=time.perf_counter()
            try:
                if index==len(all_ends)-1:
                    # There is no subsequent observation to score. Do not fail
                    # an otherwise completed episode on an unused last command.
                    rows.append(dict(row,planning_ms=0.));break
                elif replay_paths is not None:
                    next_paths=np.asarray(replay_paths[index+1],dtype=np.int32);roles=np.full(o['uavs'],-1)
                    info={'optimal':None,'status':0}
                elif planner is not None:
                    command=planner(out,positions,valid,local)
                    next_paths,roles=command[:2]
                    policy_upload=np.asarray(command[2],dtype=bool) if len(command)==3 else None
                    if policy_upload is not None and policy_upload.shape!=(o['uavs'],):
                        raise ValueError('Planner upload action must contain one boolean per UAV')
                    info={'optimal':None,'status':0}
                elif policy=='role_risk':
                    next_paths,roles=plan_joint(out,positions,valid,local);info={'optimal':None,'status':0}
                else:
                    next_paths,info=select_paths(positions,valid,np.random.default_rng(seed*100003+index+900000),values,paths,policy,
                                            o['min-separation-m']/spacing,sim['online']['milp-time-limit-s'])
            except ValueError as exc:
                failures+=1;row['planning_failure']=str(exc);rows.append(row);break
            synchronize(device)
            row['planning_ms']=1000*(time.perf_counter()-tick);incumbents.append(info)
            if decision_probe is not None:
                decision_probe(end,out,positions,codes,poses,flags)
            # A snapshot represents the decision at `end`: store the command
            # issued after this inference, together with its roles.  This keeps
            # the role-value figure causally aligned with the displayed risk.
            if folder is not None and end in snapshot_ends:
                snap_path=Path(folder)/f'frame_{end:04d}.npz'
                if snap_path.exists():
                    with np.load(snap_path) as old: snap={k:old[k] for k in old.files}
                    from closedloop2d.e2e.planning import risk_fields
                    field_map,field_source=risk_fields(out,local)
                    snap['outgoing_paths_yx']=next_paths;snap['outgoing_roles']=roles
                    snap['explorer_value']=local['online']['risk-mix-alpha']*field_map
                    snap['tracker_values']=(1-local['online']['risk-mix-alpha'])*field_source
                    np.savez_compressed(snap_path,**snap)
            held=rng.random(o['uavs'])<downlink_loss
            if held.any():
                from .planners import reserve_holds
                try:next_paths=reserve_holds(positions,valid,held,values,np.random.default_rng(seed+index+7000),o['min-separation-m']/spacing)
                except ValueError as exc:
                    failures+=1;row['planning_failure']=str(exc);rows.append(row);break
            # ACK tells the server which UAV uses its fail-safe hold command.
            # Missing downlink reference forces a real upload next time. Holding
            # is exclusive to this fault experiment, never a normal candidate.
            force_upload=held.copy()
            expected=predicted_packet(model,out,next_paths,local,device);paths=next_paths;rows.append(row)
            if index%10==0:print(f'[simulation] {name} {policy} seed={seed} t={end}s currentRMSE={mse[0]**.5:.3f}',flush=True)
    measured=[r for r in rows if not r['warmup']]
    keys=['current_mse_db2','mean_mse_db2','causal_interval_mse_db2','upload_fraction','normalized_communication','objective','count_mae']
    summary={key:float(np.mean([r[key] for r in measured])) if measured else None for key in keys}
    source=[r['source_mse_m2'] for r in measured if r['source_mse_m2'] is not None]
    summary.update(sequence=name,seed=seed,policy=policy,steps=len(rows),evaluated_steps=len(measured),
        completed=bool(measured and failures==0 and len(rows)==len(all_ends)),path_failures=failures,
        total_complex_channel_uses=float(sum(r['complex_channel_uses'] for r in rows)),source_mse_m2=float(np.mean(source)) if source else None,
        seconds=time.perf_counter()-start,centralized_proven_optimal=sum(i['optimal'] is True for i in incumbents),
        centralized_solves=len(incumbents) if policy=='joint_risk' else 0)
    for key in ['encode_ms','inference_ms','planning_ms']:
        values=[r[key] for r in measured if key in r]
        summary[key+'_median']=float(np.median(values)) if values else None
        summary[key+'_p95']=float(np.quantile(values,.95)) if values else None
    # Failed flights are retained and penalized, never ranked by an early prefix.
    if not summary['completed']:summary['objective']=1000.
    if folder is not None:
        folder=Path(folder);write_csv(folder/'history.csv',rows)
        np.savez_compressed(folder/'flown_paths.npz',paths_yx=np.array(flight),real_packets=np.array(flags))
        save_json(folder/'episode_summary.json',summary)
    return summary,rows


def run_cached(model,data,name,cfg,sim,device,seed,folder,checksum,**kwargs):
    context={'episode_version':'paper_value_v2','planner_version':PLANNER_VERSION,'checkpoint':checksum,'split_records':data.manifest,'sequence':name,'seed':seed,
             'online':cfg['online'],'search_objective':sim['search'],'controls':kwargs,'max_steps':sim['online']['max-steps'],
             'snapshots':sim['evaluation'].get('long-sequence-times-s',sim['evaluation']['snapshot-times-s']),
             'value_protocol':{k:v for k,v in sim['evaluation'].items() if 'single-step' in k},
             'milp_limit':sim['online']['milp-time-limit-s']}
    path=folder/'result.json';previous=cached_result(path,context)
    if previous:return previous['summary'],previous['rows']
    summary,rows=episode(model,data,name,cfg,sim,device,seed,folder=folder,**kwargs)
    store_result(path,context,summary=summary,rows=rows)
    return summary,rows


def plot_episodes(records,cfg,sim,folder,x_axis=None):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    summaries=[dict(summary,experiment=label,**controls) for label,summary,rows,controls in records]
    write_csv(folder/'episode_metrics.csv',summaries)
    write_csv(folder/'time_metrics.csv',[dict(row,experiment=label,**controls) for label,summary,rows,controls in records for row in rows])
    labels=list(dict.fromkeys(label for label,_,_,_ in records));table=[]
    for label in labels:
        group=[s for s in summaries if s['experiment']==label]
        row={'experiment':label,'episodes':len(group),'completion_fraction':float(np.mean([s['completed'] for s in group]))}
        for key in ['current_mse_db2','mean_mse_db2','causal_interval_mse_db2','source_mse_m2','normalized_communication','objective','total_complex_channel_uses','planning_ms_median','planning_ms_p95','single_step_value_db2']:
            point,lo,hi=clustered_interval(group,key,'mse' in key,repeats=sim['evaluation']['bootstrap-repeats'])
            metric=key.replace('mse_db2','rmse_db').replace('mse_m2','rmse_m')
            row[metric]=point;row[key+'_lo']=lo;row[key+'_hi']=hi
        table.append(row)
    write_csv(folder/'summary.csv',table)
    if x_axis:
        fig,ax=plt.subplots(figsize=(6.5,4.3),layout='constrained')
        groups={}
        for label,summary,rows,controls in records:groups.setdefault(controls['method'],{}).setdefault(controls[x_axis],[]).append(summary)
        for i,(method,points) in enumerate(groups.items()):
            xs=sorted(points);stats=[clustered_interval(points[x],'mean_mse_db2',True,sim['evaluation']['bootstrap-repeats']) for x in xs]
            if x_axis=='budget':xs=[clustered_interval(points[x],'normalized_communication')[0] for x in xs]
            curve(ax,xs,[s[0] for s in stats],LABELS.get(method,method),method,lo=[s[1] for s in stats],hi=[s[2] for s in stats])
        ax.set(xlabel={'budget':'Uplink use / full raw-RSS uplink use','fleet':'Number of UAVs','loss':'Uplink packet-loss probability',
                       'measurement_noise':'RSS measurement noise std. (dB)','localization_noise':'Position error std. (m)',
                       'downlink_loss':'Downlink command-loss probability','source_count':'Number of active sources'}.get(x_axis,x_axis),ylabel='Output-horizon map RMSE (dB)')
        ax.legend();finish(fig,folder/f'{x_axis}_accuracy');return
    fig,axes=plt.subplots(1,3,figsize=(15,4.5),layout='constrained')
    captions=[display_policy(row['experiment'])[0] for row in table]
    for ax,key,title in zip(axes,['current_rmse_db','normalized_communication','objective'],
                            ['Current map RMSE (dB)','Uplink use / full raw-RSS uplink','Accuracy-communication cost J']):
        ax.bar(np.arange(len(table)),[r[key] for r in table])
        ax.set_xticks(np.arange(len(table)),captions,rotation=50,ha='right',fontsize=8)
        ax.set_ylabel(title)
    finish(fig,folder/'performance_comparison')
    fig,axes=plt.subplots(3,1,figsize=(8,9.2),sharex=True,layout='constrained')
    for i,label in enumerate(labels):
        shown,style_index=display_policy(label);style_index=i if style_index is None else style_index
        chosen=[rows for lab,_,rows,_ in records if lab==label];times=sorted({r['time_s'] for rows in chosen for r in rows})
        stats=[];uses=[];values=[]
        for t in times:
            group=[r for rows in chosen for r in rows if r['time_s']==t]
            stats.append(clustered_interval(group,'current_mse_db2',True,sim['evaluation']['bootstrap-repeats']))
            totals=[sum(r['complex_channel_uses'] for r in rows if r['time_s']<=t) for rows in chosen]
            uses.append(float(np.mean(totals)))
            val=[r.get('marginal_packet_value',0.) for r in group if r.get('value_measured',False)]
            values.append(float(np.mean(val)) if val else 0.)
        curve(axes[0],times,[s[0] for s in stats],shown,index=style_index,lo=[s[1] for s in stats],hi=[s[2] for s in stats]);curve(axes[1],times,uses,shown,index=style_index)
        curve(axes[2],times,values,shown,index=style_index)
    if 'memory-history' not in cfg['observations']:
        for ax in axes:ax.axvspan(0,cfg['observations']['history']*5,alpha=.08,color='gray')
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,fontsize=8,ncol=2,loc='outside upper center')
    axes[0].set(ylabel='Current map RMSE (dB)');axes[1].set(ylabel='Cumulative complex channel uses')
    axes[2].set(xlabel='Decision time (s)',ylabel='Marginal packet value (dB$^2$)')
    finish(fig,folder/'continuous_mapping')
    # A compact distribution view complements the longitudinal mean.  Negative
    # values are retained: an uploaded packet can hurt because of channel noise.
    vals=[];roles=[]
    for label,_,rows,meta in records:
        for row in rows:
            if row.get('value_measured',False):
                try:
                    us=row.get('single_step_value_u',[]);rr=row.get('packet_roles',[])
                    vals.extend([float(v) for v in us if np.isfinite(float(v))]);roles.extend([meta.get('method',label)]*len([v for v in us if np.isfinite(float(v))]))
                except Exception: pass
    if vals:
        fig,ax=plt.subplots(figsize=(6.5,4.2),layout='constrained')
        groups=[];labels=[]
        for name in dict.fromkeys(roles):
            groups.append([v for v,r in zip(vals,roles) if r==name]);labels.append(name)
        ax.boxplot(groups,showfliers=False);ax.set_xticks(range(1,len(labels)+1),labels)
        ax.axhline(0,color='0.3',lw=.8)
        ax.set(xlabel='Policy',ylabel='Conditional packet value (dB$^2$)',title='Single-step semantic value distribution')
        finish(fig,folder/'single_step_value_distribution')
    if records:render_flight(next(folder.glob('episodes/*/*/seed_*'),None),cfg,sim,folder)
    if records:render_comparison(records,cfg,sim,folder)


def render_comparison(records,cfg,sim,folder):
    """Same sequence, seed and timestamps; each row uses its own flown history."""
    folder=Path(folder)
    proposed=[r for r in records if r[0]=='semantic_optimized_gate']
    if not proposed:return
    first=proposed[0][1];name=first['sequence'];seed=first['seed']
    order=['semantic_optimized_gate','semantic_role_risk_full','semantic_map_risk_full',
           'semantic_fixed_full','semantic_random_full','semantic_joint_risk_full']
    order += [r[0] for r in records if r[0] not in order]
    order=list(dict.fromkeys(order))
    snapshots=[];labels=[]
    for label in order:
        if not any(lab==label and s['sequence']==name and s['seed']==seed for lab,s,_,_ in records):continue
        episode=folder/'episodes'/label/name/f'seed_{seed}'
        files=sorted(episode.glob('frame_*.npz'))
        if not files:continue
        frames={}
        for file in files:
            with np.load(file) as a:frames[int(a['time_s'])]={k:a[k] for k in a.files}
        snapshots.append(frames);labels.append(label)
    if not snapshots:return
    times=sorted(set.intersection(*(set(s) for s in snapshots)))
    if not times:return
    truth=[snapshots[0][t]['true_maps_dbm'][0] for t in times]
    rows=[('Ground truth',truth)]
    for label,frames in zip(labels,snapshots):
        shown,_=display_policy(label)
        if label=='semantic_optimized_gate':shown='Proposed: optimized roles and gate'
        rows.append((shown,[frames[t]['predicted_maps_dbm'][0] for t in times]))
    maps_panel(rows,times,cfg,sim,folder/'long_sequence_comparison')
    maps_panel([(label,[np.abs(v-g) for v,g in zip(values,truth)]) for label,values in rows[1:]],
               times,cfg,sim,folder/'long_sequence_errors',True)
    write_csv(folder/'long_sequence_frames.csv',[{'sequence':name,'seed':seed,'time_s':t,
        'method':label,'current_rmse_db':float(np.sqrt(np.mean((frames[t]['predicted_maps_dbm'][0]-frames[t]['true_maps_dbm'][0])**2)))}
        for label,frames in zip(labels,snapshots) for t in times])
    # Retain the trajectory of every compared method, rather than showing
    # only the first baseline that happened to run.
    for label in labels:
        render_flight(folder/'episodes'/label/name/f'seed_{seed}',cfg,sim,folder/'trajectories'/label)


def render_flight(episode_folder,cfg,sim,folder):
    if episode_folder is None:return
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    files=sorted(episode_folder.glob('frame_*.npz'))
    if not files:return
    snapshots=[]
    for file in files:
        with np.load(file) as a:snapshots.append({k:a[k] for k in a.files})
    times=[int(s['time_s']) for s in snapshots]
    maps_panel([('Ground truth',[s['true_maps_dbm'][0] for s in snapshots]),('Closed-loop estimate',[s['predicted_maps_dbm'][0] for s in snapshots])],times,cfg,sim,folder/'continuous_maps')
    paths=np.load(episode_folder/'flown_paths.npz')['paths_yx'];spacing=cfg['data']['grid-spacing-m'];width=cfg['data']['nx']*spacing
    fig,ax=plt.subplots(figsize=(6.8,6),layout='constrained');ax.grid(False)
    from closedloop2d.e2e.plot_scale import rss_limits
    rss_low,rss_high=rss_limits([s[key] for s in snapshots for key in ['true_maps_dbm','predicted_maps_dbm']])
    ax.imshow(snapshots[-1]['true_maps_dbm'][0],origin='lower',extent=[0,width,0,width],cmap='Greys',alpha=.3,
              vmin=rss_low,vmax=rss_high)
    height=snapshots[0]['building_height_m']
    if height.max()>0:ax.contour((np.arange(height.shape[1])+.5)*spacing,(np.arange(height.shape[0])+.5)*spacing,height>0,levels=[.5],colors='black',linewidths=.6)
    for u in range(paths.shape[1]):
        route=paths[:,u,1:].reshape(-1,2);curve(ax,(route[:,1]+.5)*spacing,(route[:,0]+.5)*spacing,f'UAV {u+1}',index=u)
        ax.scatter((paths[0,u,0,1]+.5)*spacing,(paths[0,u,0,0]+.5)*spacing,color='black',marker='*',s=50)
    ax.set(xlabel='X (m)',ylabel='Y (m)',xlim=(0,width),ylim=(0,width),title='Executed UAV paths');ax.legend(ncol=2)
    finish(fig,folder/'uav_trajectories')
