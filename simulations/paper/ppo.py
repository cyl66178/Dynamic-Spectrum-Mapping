"""Frozen-mapper clipped PPO baseline with safe sequential cardinal actions.

The categorical decisions are genuinely sampled on-policy during training.
Deployment uses the same feasible action masks with deterministic argmax.
No ground truth is present in an actor/critic input; only the simulator reward
and validation checkpoint selection use it.
"""
from __future__ import annotations
import copy
from pathlib import Path
import numpy as np
import torch
from torch import nn
from closedloop2d.e2e.data import candidates
from .events import windows
from closedloop2d.e2e.planning import risk_fields
from closedloop2d.protocol import synchronous_separation
from closedloop2d.e2e.settings import digest,save_json
from closedloop2d.training.runtime import atomic_torch_save,rng_state,restore_rng,StopRequest
from simulations.common import sequence_names,write_csv,dataset_signature
from simulations.episodes import episode


class SafeChoices:
    """A mask includes an action only if the prefix has a complete safe suffix.

    This avoids sampling an apparently feasible action that strands a later
    UAV. Four directions and eight UAVs bound the tree by 4**8 leaves.
    """
    directions=[(0,1),(1,0),(0,-1),(-1,0)]
    def __init__(self,positions,valid,separation):
        self.paths=[];self.memo={}
        for point in positions:
            group={self.directions.index(tuple(p[1]-p[0])):p for p in candidates(point,valid,headings=4)}
            self.paths.append(group)
        self.safe={}
        for u,group in enumerate(self.paths):
            for v in range(u):
                for i,p in group.items():
                    for j,q in self.paths[v].items():self.safe[u,i,v,j]=synchronous_separation(p,q)>=separation
        if not self.possible(()):raise ValueError('No complete safe four-direction joint action for PPO')
    def possible(self,prefix):
        if len(prefix)==len(self.paths):return True
        if prefix in self.memo:return self.memo[prefix]
        u=len(prefix)
        for a in self.paths[u]:
            if all(self.safe[u,a,v,b] for v,b in enumerate(prefix)) and self.possible(prefix+(a,)):
                self.memo[prefix]=True;return True
        self.memo[prefix]=False;return False
    def mask(self,prefix):
        u=len(prefix);result=np.zeros(4,bool)
        for a in self.paths[u]:
            result[a]=all(self.safe[u,a,v,b] for v,b in enumerate(prefix)) and self.possible(tuple(prefix)+(a,))
        return result


class ActorCritic(nn.Module):
    def __init__(self,features,width,joint_upload=False):
        super().__init__();self.joint_upload=joint_upload
        self.actor=nn.Sequential(nn.Linear(features,width),nn.Tanh(),nn.Linear(width,width),nn.Tanh(),nn.Linear(width,8 if joint_upload else 4))
        self.critic=nn.Sequential(nn.Linear(features,width),nn.Tanh(),nn.Linear(width,width),nn.Tanh(),nn.Linear(width,1))
    def distribution(self,x,mask):
        # Each safe path has two actions: silent and upload. Safety constrains
        # direction only; neither upload choice changes physical feasibility.
        if self.joint_upload:mask=mask.repeat_interleave(2,dim=-1)
        return torch.distributions.Categorical(logits=self.actor(x).masked_fill(~mask,-1e9))


class Planner:
    def __init__(self,net,device,deterministic=False):
        self.net=net;self.device=device;self.deterministic=deterministic;self.trace=[]
    def __call__(self,out,positions,valid,cfg):
        import torch.nn.functional as F
        maprisk,source=risk_fields(out,cfg)
        src=source.max(axis=0) if len(source) else np.zeros_like(maprisk)
        fields=np.stack([maprisk[-1],src[-1]])
        pool=F.adaptive_avg_pool2d(torch.as_tensor(fields)[None],(8,8)).flatten().numpy()
        scale=np.array(valid.shape,np.float32)-1;fleet=len(positions)
        choices=SafeChoices(positions,valid,cfg['observations']['min-separation-m']/cfg['data']['grid-spacing-m'])
        prefix=();selected=np.zeros_like(positions,dtype=np.float32);obs=[];masks=[];acts=[];logs=[];uploads=[]
        with torch.no_grad():
            for u in range(fleet):
                x=np.concatenate([pool,(positions/scale).flatten(),selected.flatten(),np.eye(fleet,dtype=np.float32)[u]])
                x=torch.as_tensor(x,dtype=torch.float32,device=self.device);mask=torch.as_tensor(choices.mask(prefix),device=self.device)
                dist=self.net.distribution(x,mask);action=dist.logits.argmax() if self.deterministic else dist.sample()
                a=int(action)//2 if self.net.joint_upload else int(action)
                if self.net.joint_upload:uploads.append(bool(int(action)%2))
                obs.append(x);masks.append(mask);acts.append(action);logs.append(dist.log_prob(action))
                prefix=prefix+(a,);selected[u]=choices.paths[u][a][-1]/scale
            observations=torch.stack(obs);value=self.net.critic(observations[0]).squeeze(-1)
        self.trace.append(dict(obs=observations.cpu(),mask=torch.stack(masks).cpu(),actions=torch.stack(acts).cpu(),
            logp=torch.stack(logs).sum().cpu(),value=value.cpu()))
        result=(np.stack([choices.paths[u][a] for u,a in enumerate(prefix)]),np.full(fleet,-1,np.int32))
        return (*result,np.asarray(uploads,dtype=bool)) if self.net.joint_upload else result


def advantages(rewards,values,gamma,lam):
    result=np.zeros(len(rewards),np.float32);gae=0.
    for i in reversed(range(len(rewards))):
        next_value=values[i+1] if i+1<len(values) else 0.
        delta=rewards[i]+gamma*next_value-values[i];gae=delta+gamma*lam*gae;result[i]=gae
    return result


def train_ppo(cfg,sim,root,device,mapper,checksum,mode='gated'):
    settings=sim['paper']['ppo'];folder=Path(root)/'baselines'/('ppo' if mode in ('gated','joint') else 'ppo_full')
    folder.mkdir(parents=True,exist_ok=True)
    train=windows(cfg,'train');validation=windows(cfg,'validation');names=sequence_names(train)
    if cfg['observations'].get('stratified-windows',False) and not hasattr(train,'phases'):
        from itertools import zip_longest
        groups=[[n for n in names if train.records[n]['source_count']==c] for c in cfg['data']['source-counts']]
        names=[n for row in zip_longest(*groups) for n in row if n is not None]
    features=128+5*cfg['observations']['uavs'];torch.manual_seed(cfg['training']['seed'])
    net=ActorCritic(features,settings['width'],joint_upload=mode=='joint').to(device);opt=torch.optim.Adam(net.parameters(),lr=settings['lr'])
    identity=digest(dict(mode=mode,settings=settings,mapper=checksum,train=dataset_signature(cfg,'train'),validation=dataset_signature(cfg,'validation'),online=cfg['online']))
    update=0;history=[];best=float('inf');last=folder/'last.pt';stale=0
    if last.exists():
        saved=torch.load(last,map_location='cpu',weights_only=False)
        if saved['identity']!=identity:raise ValueError(f'PPO training protocol changed: {folder}; use another --tag')
        net.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer']);update=saved['update'];history=saved['history'];best=saved['best'];restore_rng(saved['rng'])
        stale=saved.get('stale',0)
    if (folder/'complete.json').exists():
        print(f'[baseline:PPO] already complete; reusing {folder / "model.pt"}',flush=True)
        return
    parameter_count=sum(p.numel() for p in net.parameters())
    print(f'[baseline:PPO:{mode}] start device={device} model=ActorCritic(MLP width={settings["width"]}, '
          f'parameters={parameter_count:,}) train_sequences={len(names)} '
          f'episodes_per_update={settings["episodes-per-update"]} steps_per_episode={settings["steps"]} '
          f'updates={settings["updates"]} frozen_mapper={checksum[:12]}...',flush=True)
    if update:
        print(f'[baseline:PPO] resume update={update}/{settings["updates"]} '
              f'best_validation_objective={best:.6g}',flush=True)
    local=copy.deepcopy(cfg);local_sim=copy.deepcopy(sim);local_sim['evaluation']['single-step-value-enabled']=False
    local_sim['search']['communication-normalization']='full_raw_channel_uses';local_sim['search']['objective']='six_time'
    if cfg.get('_mixed_final_pair') and not cfg.get('_paper_events',{}).get('enabled',False):
        local_sim['search']['communication-normalization']='upload_fraction'
    stop=StopRequest();stop.install()
    def save():atomic_torch_save(dict(model=net.state_dict(),optimizer=opt.state_dict(),update=update,history=history,best=best,
        identity=identity,rng=rng_state(),features=features,settings=settings,mode=mode,stale=stale),last)
    save()
    try:
        while update<settings['updates'] and stale<settings.get('patience',100000):
            buffer=[];costs=[];net.eval()
            for e in range(settings['episodes-per-update']):
                i=update*settings['episodes-per-update']+e;name=names[i%len(names)];seed=cfg['training']['seed']+i*1009
                planner=Planner(net,device)
                summary,rows=episode(mapper,train,name,local,local_sim,device,seed,policy='random',gate=mode=='gated',
                    max_steps=settings['steps'],planner=planner)
                # A decision produced after frame n affects row n+1. The final
                # unused command is excluded; never assign it a fake reward.
                n=min(len(planner.trace),len(rows)-1)
                if n<1:raise ValueError('PPO needs at least two completed decision frames')
                rewards=-np.array([r['objective'] for r in rows[1:n+1]],np.float32)
                values=np.array([float(r['value']) for r in planner.trace[:n]],np.float32)
                adv=advantages(rewards,values,settings['gamma'],settings['gae-lambda'])
                for j in range(n):buffer.append(dict(planner.trace[j],adv=float(adv[j]),returns=float(adv[j]+values[j])))
                costs.append(summary['objective'])
                if stop.requested:raise KeyboardInterrupt('PPO stopped before update; repeat command to recollect this update')
            obs=torch.stack([r['obs'] for r in buffer]).to(device);mask=torch.stack([r['mask'] for r in buffer]).to(device)
            actions=torch.stack([r['actions'] for r in buffer]).to(device);old=torch.stack([r['logp'] for r in buffer]).to(device)
            adv=torch.tensor([r['adv'] for r in buffer],device=device);returns=torch.tensor([r['returns'] for r in buffer],device=device)
            adv=(adv-adv.mean())/adv.std(unbiased=False).clamp_min(1e-6);losslog=[];net.train()
            for _ in range(settings['epochs-per-update']):
                for ids in torch.randperm(len(buffer),device=device).split(settings['batch-size']):
                    dist=net.distribution(obs[ids],mask[ids]);log=dist.log_prob(actions[ids]).sum(-1)
                    ratio=(log-old[ids]).clamp(-20,20).exp();clip=settings['clip']
                    policy=-torch.minimum(ratio*adv[ids],ratio.clamp(1-clip,1+clip)*adv[ids]).mean()
                    value=net.critic(obs[ids,0]).squeeze(-1);value_loss=(value-returns[ids]).square().mean()
                    entropy=dist.entropy().mean();loss=policy+.5*value_loss-settings['entropy-weight']*entropy
                    opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),.5);opt.step();losslog.append(float(loss.detach()))
            validation_cost=None
            if update==0 or (update+1)%settings['validation-every']==0 or update+1==settings['updates']:
                net.eval();validation_costs=[]
                for name in sequence_names(validation,settings['validation-episodes']):
                    for seed in settings['validation-seeds']:
                        planner=Planner(net,device,True)
                        summary,_=episode(mapper,validation,name,local,local_sim,device,seed,policy='random',gate=mode=='gated',
                            max_steps=settings['steps'],planner=planner)
                        validation_costs.append(summary['objective'])
                validation_cost=float(np.mean(validation_costs))
                if validation_cost<best:
                    best=validation_cost;stale=0;atomic_torch_save(dict(model=net.state_dict(),features=features,settings=settings,identity=identity,mapper=checksum,mode=mode,
                        update=update+1,validation_objective=best),folder/'model.pt')
                else:stale+=1
            history.append(dict(update=update+1,train_objective=float(np.mean(costs)),validation_objective=validation_cost,ppo_loss=float(np.mean(losslog)),
                                actor_loss=float(policy.detach()),critic_loss=float(value_loss.detach())))
            update+=1;write_csv(folder/'training_history.csv',history);save()
            print(f'[baseline:PPO] update={update}/{settings["updates"]} Jtrain={history[-1]["train_objective"]:.6f} Jval={validation_cost}',flush=True)
            if stop.requested:raise KeyboardInterrupt('PPO saved; repeat train_baselines to resume')
        save_json(folder/'complete.json',dict(identity=identity,updates=update,best_validation_objective=best))
    finally:stop.close()


def load_planner(path,device,checksum):
    saved=torch.load(path,map_location='cpu',weights_only=False)
    if saved['mapper']!=checksum:raise ValueError('PPO checkpoint was trained with a different frozen mapper')
    net=ActorCritic(saved['features'],saved['settings']['width'],joint_upload=saved.get('mode')=='joint').to(device)
    net.load_state_dict(saved['model']);net.eval()
    return Planner(net,device,True)
