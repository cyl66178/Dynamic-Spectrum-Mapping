"""Raw-RSS diagnostic flights with fixed roles; no BO or truth-guided actions."""
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from .data import candidates,Windows
from ..protocol import synchronous_separation
from .settings import save_json
from .train import inference_settings,setup,device_for,load_model
from .online import rollout


def rule_paths(out,positions,valid,cfg):
    """Nearest tracker per estimated source; explorers seek distinct risk peaks.

    Targets come from the +5s prediction. Rank four feasible 30-cell rays by
    endpoint distance to the target. Bounded backtracking resolves conflicts;
    infeasibility is reported rather than teleporting or consulting truth.
    """
    fleet=len(positions);roles=np.full(fleet,-1,np.int32)
    xy=out['source_xy'][0,-1].detach().cpu().numpy()
    probability=out['existence_logits'][0,-1].sigmoid().detach().cpu().numpy()
    active=np.flatnonzero(probability>cfg['online']['source-existence-threshold'])
    active=active[np.argsort(-probability[active])][:max(0,fleet-1)]
    centers=xy[:,::-1]*np.array(valid.shape)-.5
    targets=np.zeros_like(positions,dtype=float)
    trackers=[]
    if len(active):
        cost=np.linalg.norm(positions[:,None]-centers[active][None],axis=-1)
        us,ks=linear_sum_assignment(cost)
        for u,k in zip(us,ks):
            roles[u]=active[k];targets[u]=centers[active[k]];trackers.append(int(u))
    risk=out['map_risk_db2'][0,-1].detach().cpu().numpy().copy()
    risk[~valid]=-np.inf
    yy,xx=np.indices(valid.shape)
    radius=cfg['online']['source-region-radius-m']/cfg['data']['grid-spacing-m']
    explorers=[];remaining=set(np.flatnonzero(roles<0).tolist())
    while remaining:
        if not np.isfinite(risk).any():risk=np.where(valid,out['map_risk_db2'][0,-1].detach().cpu().numpy(),-np.inf)
        target=np.array(np.unravel_index(np.argmax(risk),risk.shape))
        u=min(remaining,key=lambda i:(np.linalg.norm(positions[i]-target),i))
        remaining.remove(u);targets[u]=target;explorers.append(u)
        risk[(yy-target[0])**2+(xx-target[1])**2<=radius**2]=-np.inf
    groups=[sorted(candidates(p,valid,headings=4),key=lambda path:float(np.linalg.norm(path[-1]-targets[u])))
            for u,p in enumerate(positions)]
    if any(not paths for paths in groups):raise ValueError('Rule flight: no feasible 30-cell straight ray')
    order=trackers+explorers;chosen={};nodes=0
    separation=cfg['observations']['min-separation-m']/cfg['data']['grid-spacing-m']
    def assign(depth):
        nonlocal nodes
        nodes+=1
        if nodes>cfg['online'].get('assignment-max-nodes',2048):return False
        if depth==fleet:return True
        u=order[depth]
        for path in groups[u]:
            if all(synchronous_separation(path,q)>=separation for q in chosen.values()):
                chosen[u]=path
                if assign(depth+1):return True
                del chosen[u]
        return False
    if not assign(0):raise ValueError('Rule flight: no collision-free assignment within budget')
    return np.array([chosen[u] for u in range(fleet)]),roles


def render_inputs(folder,cfg):
    """Show actual rolling inputs beside truth/output with fixed color limits."""
    import matplotlib.pyplot as plt
    from PIL import Image
    target=folder/'visualizations';pictures=[]
    from .plot_scale import episode_rss_limits
    rss_low,rss_high=episode_rss_limits(sorted(folder.glob('frame_*.npz')))
    width=cfg['data']['nx']*cfg['data']['grid-spacing-m'];extent=[0,width,0,width]
    for file in sorted(folder.glob('frame_*.npz')):
        with np.load(file) as a:
            matrices=a['input_matrices'];truth=a['true_maps_dbm'];pred=a['predicted_maps_dbm']
            rss=np.ma.masked_where(matrices[0]<0,matrices[0]*(cfg['observations']['db-max']+120)-120)
            fig,axes=plt.subplots(2,3,figsize=(12,8),layout='constrained')
            layers=[rss,matrices[1]*cfg['observations']['memory-history']*5,truth[0],pred[0],truth[-1],pred[-1]]
            titles=['Accumulated observed RSS','Actual sample age (s)','Current truth','Current completion','Truth +5s','Prediction +5s']
            for i,(ax,layer,title) in enumerate(zip(axes.flat,layers,titles)):
                im=ax.imshow(layer,origin='lower',extent=extent,cmap='magma' if i==1 else 'turbo',
                    vmin=0 if i==1 else rss_low,vmax=cfg['observations']['memory-history']*5 if i==1 else rss_high)
                ax.set_title(title);ax.set(xlabel='x (m)',ylabel='y (m)');fig.colorbar(im,ax=ax,shrink=.7)
                if i==0:
                    for u,path in enumerate(a['paths_yx']):
                        end=(path[-1,::-1]+.5)*cfg['data']['grid-spacing-m']
                        ax.scatter(*end,c='black',marker='^' if a['roles'][u]>=0 else 'o',s=20)
            fig.suptitle(f't={int(a["time_s"])} s | triangles: trackers; circles: explorers | unknown RSS: white')
            dest=target/(file.stem+'_inputs.png');fig.savefig(dest,dpi=110);plt.close(fig);pictures.append(dest)
    if pictures:
        images=[]
        for path in pictures:
            with Image.open(path) as im:images.append(im.convert('RGB').copy())
        images[0].save(target/'sampling_to_mapping.gif',save_all=True,append_images=images[1:],duration=650,loop=0)
        for im in images:im.close()
        page=target/'index.html'
        with page.open('a',encoding='utf-8') as stream:
            stream.write('<p><a href="sampling_to_mapping.gif">Sampling / age / mapping animation</a></p>')


def run(cfg):
    cfg=inference_settings(cfg)
    if cfg['model'].get('receiver-input')!='raw':raise ValueError('test_raw_flight requires the raw RSS checkpoint')
    cfg['online'].update({'gate-enabled':False,'use-optimized-parameters':False,'compare-short-history':True,
        'comparison-history':1,'render-every':1,'save-animation':True,'output-directory':'test_raw_flight'})
    setup(cfg);device=device_for(cfg);model,saved=load_model(cfg,device)
    if not saved.get('risk_trained',False):raise ValueError('Map-risk head has not been trained')
    data=Windows(cfg,'test');names=sorted(data.records)
    # Check completeness before starting a potentially long diagnostic.
    for name in names:
        try:data.truth(name)
        except (FileNotFoundError,ValueError,OSError) as exc:
            raise ValueError('Continuous flight needs full held-out truth maps, not only test/example files. Run this command on the training server or download the complete test track.') from exc
    from .codec import sha
    from .settings import task_checkpoint,digest
    key=digest(dict(checkpoint=sha(task_checkpoint(cfg)),online=cfg['online'],version=1))[:12]
    root=Path(cfg['paths']['run'])/'test_raw_flight';mode=root/f'fixed_role_rules_{key}'
    save_json(mode/'evaluation_settings.json',dict(config=cfg,checkpoint_epoch=saved['epoch'],
        policy='Nearest estimated-source tracker; remaining UAVs seek predicted map-risk peaks; no BO; ideal raw RSS link'))
    summaries=[]
    for name in names:
        for seed in cfg['online']['seeds']:
            folder=mode/name/f'seed_{seed}'
            if (folder/'summary.json').exists():
                render_inputs(folder,cfg)
                print(f'[raw flight] reusing same-model same-settings output: {folder}',flush=True)
                continue
            summary=rollout(model,data,name,cfg,device,seed,'fixed_rules',gate=False,folder=folder,path_rule=rule_paths)
            summaries.append(summary);render_inputs(folder,cfg)
            if not summary['completed']:print('[raw flight] Stopped on an infeasible path assignment; see summary.json',flush=True)
    if summaries:save_json(mode/'summary.json',dict(episodes=summaries))
    from .visualization import render_overview
    render_overview(cfg)
    print(f'[raw flight] Open {root / "index.html"}',flush=True)
