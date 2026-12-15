"""Equal-budget hard-policy search: GP expected improvement, random, Sobol."""
from __future__ import annotations
import copy
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import ndtr
from scipy.stats import qmc
from .paper.events import windows as Windows
from closedloop2d.e2e.settings import save_json
from .common import load_bundle,sequence_names,cached_result,store_result,write_csv,dataset_signature
from .episodes import run_cached
from closedloop2d.e2e.planning import PLANNER_VERSION
from .style import curve,finish

SEARCH_VERSION='gp_ei_gate_domain_v3'

def next_parameters(algorithm,trials,initial,seed,baseline=(.7,.1)):
    index=len(trials)
    # Include extremes: a weak absolute source risk may need alpha near zero
    # before any tracking action can beat an exploration action.
    bounds=np.array([1.,2**-.5])
    anchors=[baseline,(0.,baseline[1]),(1.,baseline[1]),(baseline[0],0.),(baseline[0],bounds[1])]
    if index<min(initial,len(anchors)):return np.asarray(anchors[index],float)
    if algorithm=='random':return np.random.default_rng(seed+index).random(2)*bounds
    if index<initial or algorithm=='sobol':
        sampler=qmc.Sobol(2,scramble=True,seed=seed)
        return sampler.random_base2(int(np.ceil(np.log2(index+1))) if index else 0)[index]*bounds
    x=np.array([t['parameters'] for t in trials])/bounds;y=np.array([t['cost'] for t in trials])
    yn=(y-y.mean())/max(y.std(),1e-6)
    def kernel(a,b):
        r=np.linalg.norm((a[:,None]-b[None])/.25,axis=-1);z=np.sqrt(5)*r
        return (1+z+z*z/3)*np.exp(-z)
    factor=np.linalg.cholesky(kernel(x,x)+np.eye(index)*1e-4)
    pool=qmc.Sobol(2,scramble=True,seed=seed+index).random_base2(10)
    cross=kernel(pool,x);mean=cross@np.linalg.solve(factor.T,np.linalg.solve(factor,yn))
    std=np.sqrt(np.maximum(1-np.square(np.linalg.solve(factor,cross.T)).sum(0),1e-9))
    improvement=yn.min()-mean-.01;z=improvement/std
    acquisition=improvement*ndtr(z)+std*np.exp(-z*z/2)/np.sqrt(2*np.pi)
    acquisition[np.min(np.linalg.norm(pool[:,None]-x[None],axis=-1),axis=1)<1e-5]=-np.inf
    return pool[np.argmax(acquisition)]*bounds


def search(cfg,sim,root,device):
    folder=root/'search';folder.mkdir(parents=True,exist_ok=True)
    model,cfg,payload,checksum=load_bundle(cfg,'semantic',device)
    if not payload.get('risk_trained',False) or not payload.get('curriculum_complete',True):
        raise ValueError('Task/channel/risk curriculum is incomplete; continue joint training first.')
    settings=sim['search'];datasets={s:Windows(cfg,s) for s in ['train','validation']}
    names={s:sequence_names(datasets[s],settings['training-sequences' if s=='train' else 'validation-sequences']) for s in datasets}
    context={'search_version':SEARCH_VERSION,'planner_version':PLANNER_VERSION,'checkpoint':checksum,'data':{s:dataset_signature(cfg,s) for s in datasets},'settings':settings,'online':cfg['online']}
    output={};summaries=[]
    def assess(parameters,split,algorithm,label):
        local=copy.deepcopy(cfg);local['online'].update({'risk-mix-alpha':float(parameters[0]),'gate-threshold':float(parameters[1])})
        episodes=[]
        for name in names[split]:
            for seed in settings['seeds']:
                path=folder/algorithm/'episodes'/split/label/name/f'seed_{seed}'
                summary,_=run_cached(model,datasets[split],name,local,sim,device,seed,path,checksum,
                                     policy='role_risk',gate=True,max_steps=settings['steps'])
                episodes.append(summary)
        feasible=all(r['completed'] for r in episodes)
        return {'objective':float(np.mean([r['objective'] for r in episodes])) if feasible else 1000.,
                'feasible':feasible,'episodes':episodes}
    for algorithm in settings['algorithms']:
        if algorithm not in ['bo','random','sobol']:raise ValueError(f'Unknown search algorithm {algorithm}')
        path=folder/algorithm/'trials.json';previous=cached_result(path,context);trials=previous['trials'] if previous else []
        for index in range(len(trials),settings['trials']):
            parameters=next_parameters(algorithm,trials,settings['initial-trials'],cfg['training']['seed'],
                                       (cfg['online']['risk-mix-alpha'],cfg['online']['gate-threshold']))
            start=time.perf_counter();metrics=assess(parameters,'train',algorithm,f'trial_{index:03d}')
            trials.append({'trial':index+1,'parameters':parameters.tolist(),'cost':metrics['objective'],
                           'feasible':metrics['feasible'],'seconds':time.perf_counter()-start})
            store_result(path,context,trials=trials)
            print(f'[search:{algorithm}] {index+1}/{settings["trials"]} alpha={parameters[0]:.4f} theta={parameters[1]:.4f} J={metrics["objective"]:.6f}',flush=True)
        finalists=[r for r in sorted(trials,key=lambda t:t['cost']) if r['feasible']][:settings['finalists']]
        # Include the predeclared default, so search cannot force a poor candidate
        # solely because it had to select one of the sampled training parameters.
        candidates=[{'parameters':[cfg['online']['risk-mix-alpha'],cfg['online']['gate-threshold']],'trial':'default'}]+finalists
        checked=[]
        for i,candidate in enumerate(candidates):
            metrics=assess(candidate['parameters'],'validation',algorithm,f'finalist_{i}')
            checked.append(dict(candidate,validation_cost=metrics['objective'],validation_feasible=metrics['feasible']))
        feasible=[r for r in checked if r['validation_feasible']]
        if feasible:
            best=min(feasible,key=lambda t:t['validation_cost'])
            record={'search_version':SEARCH_VERSION,'planner_version':PLANNER_VERSION,'checkpoint_sha256':checksum,'risk_mix_alpha':best['parameters'][0],'gate_threshold':best['parameters'][1],
                    'validation_cost':best['validation_cost'],'objective':settings['objective'],
                    'communication_normalization':settings['communication-normalization'],'finalists':checked,
                    'training_sequences':names['train'],'validation_sequences':names['validation'],'algorithm':algorithm}
            save_json(folder/algorithm/'parameters.json',record);summaries.append(record)
        else:save_json(folder/algorithm/'failed_selection.json',{'reason':'No feasible validation candidate','candidates':checked})
        output[algorithm]=trials
        write_csv(folder/algorithm/'trials.csv',[dict(t,alpha=t['parameters'][0],theta=t['parameters'][1]) for t in trials])
    fig,ax=plt.subplots(figsize=(6.5,4.3),layout='constrained')
    for i,(algorithm,trials) in enumerate(output.items()):
        curve(ax,np.arange(1,len(trials)+1),np.minimum.accumulate([r['cost'] for r in trials]),
              {'bo':'GP expected improvement','random':'Random search','sobol':'Sobol search'}[algorithm],index=i)
    ax.set(xlabel='Closed-loop parameter trials',ylabel='Best observed training cost J',title='Equal-budget parameter search');ax.legend()
    finish(fig,folder/'search_convergence')
    fig,axes=plt.subplots(1,len(output),figsize=(4*len(output),3.7),squeeze=False,layout='constrained')
    for ax,(algorithm,trials) in zip(axes[0],output.items()):
        p=np.array([r['parameters'] for r in trials]);im=ax.scatter(p[:,0],p[:,1],c=[r['cost'] for r in trials],marker='o',cmap='viridis')
        ax.set(xlabel='Risk mixture alpha',ylabel='Semantic gate threshold theta',title=algorithm.upper(),xlim=(0,1),ylim=(0,1));fig.colorbar(im,ax=ax,label='Training cost J')
    finish(fig,folder/'sampled_parameters')
    save_json(folder/'selection_summary.json',summaries)
    return summaries
