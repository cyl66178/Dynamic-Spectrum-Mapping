"""Same-state one-decision path value; no model/policy fitting on test data."""
from __future__ import annotations
import copy
import time
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
from closedloop2d.e2e.data import observe
from closedloop2d.e2e.planning import plan_joint,role_values
from closedloop2d.e2e.settings import save_json
from simulations.episodes import episode
from simulations.planners import select_paths
from simulations.common import load_bundle,sequence_names,dataset_signature,cached_result,store_result,write_csv
from simulations.style import COLORS,finish
from .events import windows
from .ppo import load_planner


def evaluate(cfg,sim,root,device):
    root=Path(root);folder=root/'03_planning_closed_loop/path_value';folder.mkdir(parents=True,exist_ok=True)
    model,_,_,checksum=load_bundle(cfg,'semantic',device);data=windows(cfg,'test')
    ppo=load_planner(root/'baselines/ppo/model.pt',device,checksum)
    quiet=copy.deepcopy(sim);quiet['evaluation']['single-step-value-enabled']=False
    rows=[];methods=['proposed','ppo','map_greedy','random']
    with torch.inference_mode():
        for name in sequence_names(data,sim['evaluation']['max-sequences']):
            truth=data.truth(name);maps=truth['maps_dbm'];valid=np.array(truth['valid_mask'])
            ends=list(range(5,len(maps)-5,5));limit=sim['online']['max-steps'];ends=ends[:limit] if limit else ends
            probe_ends=set(np.asarray(ends[:-1])[np.linspace(0,len(ends)-2,min(len(ends)-1,sim['paper']['planner']['paired-states-per-sequence']),dtype=int)])
            for seed in sim['online']['seeds']:
                path=folder/'episodes'/name/f'seed_{seed}.json'
                context=dict(version='same_state_full_upload_path_value_v1',model=checksum,data=dataset_signature(cfg,'test'),
                    sim=quiet,online=cfg['online'],name=name,seed=seed)
                old=cached_result(path,context)
                if old:rows.extend(old['probes']);continue
                probes=[]
                def probe(end,out,positions,codes,poses,flags):
                    if end not in probe_ends:return
                    measured={}
                    for method in methods:
                        tick=time.perf_counter()
                        try:
                            if method=='proposed':paths,_=plan_joint(out,positions,valid,cfg)
                            elif method=='ppo':paths=ppo(out,positions,valid,cfg)[0]
                            else:
                                values,_=role_values(out,positions,cfg,'map_risk')
                                paths,_=select_paths(positions,valid,np.random.default_rng(seed*100003+end),values,None,
                                    'map_risk' if method=='map_greedy' else 'random',
                                    cfg['observations']['min-separation-m']/cfg['data']['grid-spacing-m'],sim['online']['milp-time-limit-s'])
                            latency=1000*(time.perf_counter()-tick)
                            rss,_=observe(maps,end+5,paths,cfg)
                            with torch.random.fork_rng(devices=[device.index or 0] if device.type=='cuda' else []):
                                torch.manual_seed(seed*100003+end+9001)
                                received,_=model.receive(torch.from_numpy(rss).to(device),cfg['training']['validation-snr-db'],True)
                            n=cfg['observations'].get('memory-history',cfg['observations']['history'])
                            position=torch.as_tensor(paths[:,1:]/(np.array(valid.shape)-1),dtype=torch.float32,device=device)
                            heights=torch.as_tensor(truth['building_height_m'][None,None]/cfg['data']['receiver-height-m'],dtype=torch.float32,device=device)
                            output=model.predict_received(torch.stack((codes+[received])[-n:])[None],
                                torch.stack((poses+[position])[-n:])[None],heights,
                                torch.as_tensor(np.array((flags+[np.ones(len(paths),bool)])[-n:])[None],device=device))
                            span=cfg['observations']['db-max']+120.
                            pred=output['maps'][0].cpu().numpy()*span-120
                            mse=[float(np.mean((pred[k][valid]-maps[end+5+offset][valid])**2)) for k,offset in enumerate([0,5])]
                            measured[method]=dict(current_mse_db2=mse[0],mean_mse_db2=float(np.mean(mse)),planning_ms=latency)
                        except ValueError as exc:
                            probes.append(dict(sequence=name,seed=seed,time_s=end,method=method,feasible=False,error=str(exc)))
                    for method,result in measured.items():
                        ref=measured.get('random');span=cfg['observations']['db-max']+120.
                        probes.append(dict(sequence=name,seed=seed,time_s=end,method=method,feasible=True,**result,
                            path_gain_db2=(ref['current_mse_db2']-result['current_mse_db2']) if ref else None,
                            task_value=(ref['mean_mse_db2']-result['mean_mse_db2'])/span**2 if ref else None))
                summary,_=episode(model,data,name,cfg,quiet,device,seed,gate=True,decision_probe=probe)
                store_result(path,context,summary=summary,probes=probes);rows.extend(probes)
                print(f'[path value] {name} seed={seed}: {len(probes)} paired records',flush=True)
    save_json(folder/'paired_path_values.json',rows);write_csv(folder/'paired_path_values.csv',rows)
    plot(rows,folder)


def plot(rows,folder):
    methods=['proposed','ppo','map_greedy','random'];labels=['Proposed','PPO directions','Map-risk greedy','Random']
    fig,axes=plt.subplots(1,3,figsize=(13.5,4.5),layout='constrained');summary=[]
    for ax,key,ylabel in zip(axes,['path_gain_db2','task_value','planning_ms'],
        [r'Next-map MSE reduction (dB$^2$)','One-step task value vs. random','Decision latency (ms)']):
        values=[[r[key] for r in rows if r['method']==m and r.get(key) is not None] for m in methods]
        boxes=ax.boxplot(values,patch_artist=True,showfliers=True,flierprops={'markersize':2})
        for patch,c in zip(boxes['boxes'],COLORS):patch.set_facecolor(c);patch.set_alpha(.5)
        if key!='planning_ms':ax.axhline(0,ls=':',color='.4')
        ax.set_xticks(np.arange(1,5),labels,rotation=20,ha='right');ax.set_ylabel(ylabel)
    for m in methods:
        group=[r for r in rows if r['method']==m and r.get('feasible')]
        summary.append(dict(method=m,paired_states=len(group),
            mean_path_gain_db2=float(np.mean([r['path_gain_db2'] for r in group if r['path_gain_db2'] is not None])),
            mean_task_value=float(np.mean([r['task_value'] for r in group if r['task_value'] is not None]))))
    fig.suptitle('Same proposed-policy states; all candidates use full upload and identical channel draws; PPO upload action disabled')
    finish(fig,Path(folder)/'single_step_path_value');write_csv(Path(folder)/'summary.csv',summary)
    save_json(Path(folder)/'measurement_definition.json',dict(
        reference='random four-direction safe path at the same proposed-policy state',
        value='J_random - J_candidate; identical full semantic uplink charge cancels; map term averages current and +5 s outputs',
        ppo='Directional component of the trained joint PPO; upload component disabled only for this diagnostic',
        scope='Conditional one-step probe, not a full-upload-trained PPO benchmark or long-horizon optimality proof'))
