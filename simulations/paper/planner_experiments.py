"""Full-upload planner controls and paired one-step path counterfactuals."""
from __future__ import annotations
import copy
import json
from pathlib import Path
import numpy as np
import torch
from scipy.special import ndtr
from .events import windows
from .ppo import load_planner
from simulations.common import (load_bundle,sequence_names,dataset_signature,cached_result,store_result,write_csv)
from simulations.episodes import episode
from simulations.planners import select_paths
from closedloop2d.e2e.data import observe
from closedloop2d.e2e.planning import plan_joint,role_values
from closedloop2d.e2e.settings import save_json


def next_alpha(trials,baseline):
    anchors=list(dict.fromkeys([baseline,0.,1.]))
    if len(trials)<len(anchors):return anchors[len(trials)]
    x=np.array([t['alpha'] for t in trials])[:,None];y=np.array([t['cost'] for t in trials])
    y=(y-y.mean())/max(y.std(),1e-6)
    def kernel(a,b):
        z=np.sqrt(5)*np.abs(a-b.T)/.25
        return (1+z+z*z/3)*np.exp(-z)
    q=np.linspace(0,1,513)[:,None];factor=np.linalg.cholesky(kernel(x,x)+np.eye(len(x))*1e-4)
    cross=kernel(q,x);mean=cross@np.linalg.solve(factor.T,np.linalg.solve(factor,y))
    std=np.sqrt(np.maximum(1-(np.linalg.solve(factor,cross.T)**2).sum(0),1e-9))
    gain=y.min()-mean-.01;z=gain/std;ei=gain*ndtr(z)+std*np.exp(-z*z/2)/np.sqrt(2*np.pi)
    ei[np.min(np.abs(q-x.T),axis=1)<1e-5]=-np.inf
    return float(q[np.argmax(ei),0])


def optimize_full_upload(cfg,sim,root,device):
    """Separate one-dimensional alpha BO, never using test rewards."""
    settings=sim['paper']['planner'];folder=Path(root)/'baselines/planner_full';folder.mkdir(parents=True,exist_ok=True)
    mapper,_,_,checksum=load_bundle(cfg,'semantic',device)
    data={s:windows(cfg,s) for s in ('train','validation')}
    context=dict(version='alpha_full_upload_v1',checkpoint=checksum,settings=settings,online=cfg['online'],
                 data={s:dataset_signature(cfg,s) for s in data})
    final=cached_result(folder/'parameters.json',context)
    if final:return final['selection']
    previous=cached_result(folder/'trials.json',context);trials=previous['trials'] if previous else []
    quiet=copy.deepcopy(sim);quiet['evaluation']['single-step-value-enabled']=False
    def assess(alpha,split):
        local=copy.deepcopy(cfg);local['online']['risk-mix-alpha']=alpha;records=[]
        for name in sequence_names(data[split],settings[f'{split}-sequences']):
            for seed in settings['seeds']:
                summary,_=episode(mapper,data[split],name,local,quiet,device,seed,gate=False,
                                  max_steps=settings['steps'])
                records.append(summary)
        return dict(cost=float(np.mean([r['objective'] for r in records])),
                    feasible=all(r['completed'] for r in records),episodes=records)
    while len(trials)<settings['trials']:
        alpha=next_alpha(trials,cfg['online']['risk-mix-alpha']);result=assess(alpha,'train')
        trials.append(dict(alpha=alpha,**result));store_result(folder/'trials.json',context,trials=trials)
        print(f'[planner full BO] {len(trials)}/{settings["trials"]} alpha={alpha:.4f} J={result["cost"]:.6f}',flush=True)
    candidates=sorted([r for r in trials if r['feasible']],key=lambda r:r['cost'])[:settings['finalists']]
    if not candidates:raise ValueError('No feasible full-upload alpha candidate; see baselines/planner_full/trials.json')
    checked=[dict(alpha=r['alpha'],**assess(r['alpha'],'validation')) for r in candidates]
    feasible=[r for r in checked if r['feasible']]
    if not feasible:raise ValueError('No feasible full-upload planner on validation')
    selected=min(feasible,key=lambda r:r['cost'])
    store_result(folder/'parameters.json',context,selection=selected,validation=checked)
    write_csv(folder/'trials.csv',[dict(trial=i+1,alpha=r['alpha'],cost=r['cost'],feasible=r['feasible']) for i,r in enumerate(trials)])
    return selected


def evaluate_planners(cfg,sim,root,device):
    root=Path(root);folder=root/'03_planning_closed_loop/planners';folder.mkdir(parents=True,exist_ok=True)
    file=root/'baselines/planner_full/parameters.json'
    if not file.exists():raise FileNotFoundError('Run train_baselines first; full-upload alpha/PPO controls are missing')
    selected=json.loads(file.read_text(encoding='utf-8'))['selection']
    local=copy.deepcopy(cfg);local['online']['risk-mix-alpha']=selected['alpha']
    model,_,_,checksum=load_bundle(cfg,'semantic',device);data=windows(local,'test')
    ppo=load_planner(root/'baselines/ppo_full/model.pt',device,checksum)
    quiet=copy.deepcopy(sim);quiet['evaluation']['single-step-value-enabled']=False
    methods=('proposed','ppo','map_greedy','random');records=[];all_probes=[]
    for name in sequence_names(data,sim['evaluation']['max-sequences']):
        truth=data.truth(name);valid=np.array(truth['valid_mask']);maps=truth['maps_dbm']
        ends=list(range(5,len(maps)-5,5));limit=sim['online']['max-steps'];ends=ends[:limit] if limit else ends
        probe_ends=set(np.asarray(ends[:-1])[np.linspace(0,max(len(ends)-2,0),min(len(ends)-1,sim['paper']['planner']['paired-states-per-sequence']),dtype=int)])
        for seed in sim['online']['seeds']:
            probes=[]
            def probe(end,out,positions,codes,poses,flags):
                if end not in probe_ends:return
                scores={};world=local['data']['grid-spacing-m'];o=local['observations'];span=o['db-max']+120.
                for method in methods:
                    try:
                        if method=='proposed':paths,_=plan_joint(out,positions,valid,local)
                        elif method=='ppo':paths,_=ppo(out,positions,valid,local)
                        else:
                            values,_=role_values(out,positions,local,'map_risk')
                            paths,_=select_paths(positions,valid,np.random.default_rng(seed*100003+end),values,None,
                                'map_risk' if method=='map_greedy' else 'random',o['min-separation-m']/world,
                                sim['online']['milp-time-limit-s'])
                        rss,_=observe(maps,end+5,paths,local)
                        # Identical channel realization for each counterfactual.
                        torch.manual_seed(seed*100003+end+9001)
                        if device.type=='cuda':torch.cuda.manual_seed_all(seed*100003+end+9001)
                        received,_=model.receive(torch.from_numpy(rss).to(device),local['training']['validation-snr-db'],True)
                        n=o.get('memory-history',o['history'])
                        position=torch.as_tensor(paths[:,1:]/(np.array(valid.shape)-1),dtype=torch.float32,device=device)
                        heights=torch.as_tensor(truth['building_height_m'][None,None]/local['data']['receiver-height-m'],dtype=torch.float32,device=device)
                        output=model.predict_received(torch.stack((codes+[received])[-n:])[None],torch.stack((poses+[position])[-n:])[None],
                            heights,torch.as_tensor(np.array((flags+[np.ones(o['uavs'],bool)])[-n:])[None],device=device))
                        predicted=output['maps'][0,0].cpu().numpy()*span-120
                        scores[method]=float(np.mean((predicted[valid]-maps[end+5][valid])**2))
                    except ValueError as exc:
                        probes.append(dict(method=method,sequence=name,seed=seed,time_s=end,feasible=False,error=str(exc)))
                for method,mse in scores.items():
                    probes.append(dict(method=method,sequence=name,seed=seed,time_s=end,feasible=True,
                        next_mse_db2=mse,path_gain_db2=scores['random']-mse if 'random' in scores else None))
            for method in methods:
                path=folder/'episodes'/method/name/f'seed_{seed}'/'result.json'
                context=dict(version='paired_full_upload_v1',method=method,model=checksum,alpha=selected['alpha'],
                    ppo=str(root/'baselines/ppo_full/model.pt'),data=dataset_signature(local,'test'),sim=quiet,name=name,seed=seed)
                cached=cached_result(path,context)
                if cached:summary,rows=cached['summary'],cached['rows'];all_probes.extend(cached.get('probes',[]))
                else:
                    summary,rows=episode(model,data,name,local,quiet,device,seed,
                        policy={'map_greedy':'map_risk','random':'random'}.get(method,'role_risk'),gate=False,
                        planner=ppo if method=='ppo' else None,folder=path.parent,
                        decision_probe=probe if method=='proposed' else None)
                    recorded=probes if method=='proposed' else []
                    store_result(path,context,summary=summary,rows=rows,probes=recorded);all_probes.extend(recorded)
                records.append(dict(method=method,summary=summary,rows=rows))
    save_json(folder/'records.json',records);save_json(folder/'paired_path_values.json',all_probes)
    write_csv(folder/'paired_path_values.csv',all_probes)
    from .figures import planner_figure
    planner_figure(records,all_probes,sim,folder)
