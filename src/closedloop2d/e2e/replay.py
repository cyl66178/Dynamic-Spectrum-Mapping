"""Causal policy rollouts -> mixed supervised adaptation; base checkpoint retained."""
from __future__ import annotations
import copy
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from .settings import save_json,digest
from .timing import horizons,accumulated


class ReplayFiles(Dataset):
    """Fixed causal windows; no resampling and no train/validation mixing."""
    def __init__(self,root,limit=0):
        self.root=Path(root)
        self.manifest=json.loads((self.root/'manifest.json').read_text(encoding='utf-8'))
        files=self.manifest['files']
        if limit and limit<len(files):
            # Spread over episodes and time, instead of selecting a prefix.
            files=[files[i] for i in np.linspace(0,len(files)-1,int(limit),dtype=int)]
        self.files=list(files)
        if not self.files:raise ValueError('No complete causal replay windows')
    def __len__(self):return len(self.files)
    def __getitem__(self,index):
        with np.load(self.root/self.files[index].replace('\\','/')) as a:
            return {k:torch.from_numpy(np.array(a[k],np.float32)) for k in a.files}


class ReplayMixture(Dataset):
    def __init__(self,base,root,fraction):
        self.base=base;self.cfg=base.cfg;self.root=Path(root);self.epoch=0;self.fraction=fraction
        meta=json.loads((self.root/'manifest.json').read_text(encoding='utf-8'))
        self.files=meta['files']
        self.exact_codes=bool(meta.get('exact_reference_codes',False))
        self.by_count={}
        if self.exact_codes:
            for e in meta['episodes']:self.by_count.setdefault(e['source_count'],[]).extend(e['files'])
            if any(not v for v in self.by_count.values()):raise ValueError('Empty replay source-count group')
        if not self.files:raise ValueError('No complete causal replay windows')
        self.manifest=dict(base.manifest,replay=meta,replay_fraction=fraction,replay_length=len(self))
        self.weighted_plan=None
        if self.exact_codes and self.cfg.get('observations',{}).get('source-count-weights'):
            self.set_epoch(0)
    def __len__(self):return self.cfg.get('adaptation',{}).get('windows-per-epoch',len(self.base))
    def set_epoch(self,epoch):
        self.epoch=epoch;self.base.set_epoch(epoch)
        weights=self.cfg.get('observations',{}).get('source-count-weights')
        if not self.exact_codes or weights is None:return
        from .library_data import source_count_quotas
        counts=sorted(int(c) for c in weights)
        quotas=source_count_quotas(counts,len(self),weights)
        base_by_count={c:[] for c in counts}
        for i,(name,_,_) in enumerate(self.base.refs):
            base_by_count[self.base.records[name]['source_count']].append(i)
        rng=np.random.default_rng(self.cfg['training']['seed']+epoch*100003+7103)
        plan=[]
        for count,quota in quotas.items():
            replay_count=int(np.floor(quota*self.fraction+.5))
            for replay,size in ((True,replay_count),(False,quota-replay_count)):
                if not size:continue
                pool=self.by_count.get(count,[]) if replay else base_by_count[count]
                if not pool:raise ValueError(f'Missing {"replay" if replay else "base"} samples for source-count {count}')
                # Exhaust a randomly permuted pool before repeating samples.
                chosen=np.concatenate([rng.permutation(len(pool)) for _ in range((size+len(pool)-1)//len(pool))])[:size]
                plan.extend((replay,pool[int(i)]) for i in chosen)
        self.weighted_plan=[plan[int(i)] for i in rng.permutation(len(plan))]
    def __getitem__(self,index):
        rng=np.random.default_rng(self.cfg['training']['seed']+self.epoch*100003+index*4099)
        if self.weighted_plan is not None:
            replay,chosen=self.weighted_plan[index]
        else:
            replay=rng.random()<self.fraction;chosen=None
        if replay:
            if chosen is None:
                pool=self.by_count[sorted(self.by_count)[index%len(self.by_count)]] if self.by_count else self.files
                chosen=pool[int(rng.integers(len(pool)))]
            relative=chosen
            if self.exact_codes:relative=relative.replace('\\','/')
            file=self.root/relative
            with np.load(file) as a:return {k:torch.from_numpy(np.array(a[k],np.float32)) for k in a.files}
        b=self.base[chosen if chosen is not None else index%len(self.base)];b['reference_rss']=torch.zeros_like(b['rss']);b['real_packets']=torch.ones(b['rss'].shape[:-1])
        if self.exact_codes:b['reference_codes']=torch.zeros((*b['rss'].shape[:-1],self.cfg['model']['semantic-dim']))
        return b


def collect(cfg,model,data,root,checksum,device):
    from .data import initial_positions,plan_paths,observe
    from .online import predicted_rss
    from .planning import plan_joint
    root=Path(root);root.mkdir(parents=True,exist_ok=True);r=cfg['adaptation'];o=cfg['observations']
    replay_protocol=({k:r[k] for k in ('episodes-per-count','rollout-steps')}
                     if cfg.get('_alternating_replay',False) else r)
    context_inputs=dict(checkpoint=checksum,manifest=data.manifest,adaptation=replay_protocol,online=cfg['online'])
    # Opt in for new workflows; do not invalidate existing V2 replay caches.
    if cfg.get('_v3_replay'):
        context_inputs.update(split=data.split,snr_db=cfg['training']['validation-snr-db'],
                              seed=cfg['training']['seed'],version='v3_fixed_teacher_v1')
    context=digest(context_inputs)
    metadata=root/'manifest.json'
    if metadata.exists():
        old=json.loads(metadata.read_text(encoding='utf-8'))
        if old['context']!=context:raise ValueError('Replay teacher/data changed; use a new adaptation/run directory')
    records=list(data.records.values())
    # Round-robin counts, so a small episode budget still includes 1/2/3 sources.
    records=sorted(records,key=lambda x:(int(x['name'].split('_')[-1])%r.get('episodes-per-count',2),x['source_count']))
    chosen=[]
    for count in cfg['data']['source-counts']:
        chosen.extend([x for x in records if x['source_count']==count][:r['episodes-per-count']])
    reports=[];files=[]
    for record in chosen:
        name=record['name'];episode=root/name;done=episode/'complete.json'
        if done.exists():
            saved=json.loads(done.read_text())
            if saved.get('context')!=context:raise ValueError('Completed replay episode belongs to a different teacher/protocol')
            if not cfg.get('_v3_replay') or all((root/f).is_file() for f in saved['files']):
                files.extend(saved['files']);reports.append(saved);continue
            print(f'[replay] rebuilding {name}: committed window missing',flush=True)
            done.unlink()
        episode.mkdir(exist_ok=True);truth=data.truth(name);maps=truth['maps_dbm'];valid=truth['valid_mask']
        seed=cfg['training']['seed']+int(name.split('_')[-1])*103
        rng=np.random.default_rng(seed);torch.manual_seed(seed)
        positions=initial_positions(rng,valid,o['uavs'],headings=4)
        paths=plan_paths(positions,valid,rng,headings=4,separation_cells=o['min-separation-m']/cfg['data']['grid-spacing-m'])
        heights=torch.from_numpy(np.array(truth['building_height_m'][None,None]/cfg['data']['receiver-height-m'])).to(device)
        codes=[];poses=[];raw=[];references=[];reference_codes=[];flags=[];expected=None;expected_code=None;silent=np.zeros(o['uavs'],int);episode_files=[];failure=None
        exact=bool(cfg.get('_alternating_replay',False))
        ends=list(range(5,len(maps)-5,5))[:r['rollout-steps'] or None]
        with torch.inference_mode():
            for j,end in enumerate(ends):
                rss,_=observe(maps,end,paths,cfg);tensor=torch.from_numpy(rss).to(device)
                canonical=model.receive(tensor,cfg['training']['validation-snr-db'],noise=False)[0]
                ref=np.zeros_like(rss) if expected is None else expected
                reference=model.receive(torch.from_numpy(ref).to(device),cfg['training']['validation-snr-db'],noise=False)[0]
                if exact and expected_code is not None:reference=expected_code
                if expected is None or (exact and not cfg['online']['gate-enabled']):real=np.ones(o['uavs'],bool)
                else:
                    difference=((canonical-reference).square().mean(-1).sqrt()/2).clamp(0,1)
                    real=(difference>cfg['online']['gate-threshold']).cpu().numpy()|(silent>=cfg['online']['max-silent-decisions'])
                silent=np.where(real,0,silent+1)
                noisy=model.receive(tensor,cfg['training']['validation-snr-db'])[0]
                codes.append(torch.where(torch.from_numpy(real).to(device)[:,None],noisy,reference))
                raw.append(rss);references.append(ref);flags.append(real)
                reference_codes.append(reference.detach().cpu().numpy())
                poses.append(paths[:,1:].astype(np.float32)/np.array([cfg['data']['ny']-1,cfg['data']['nx']-1]))
                history=o.get('memory-history',o['history']);positions_tensor=torch.tensor(np.array(poses[-history:])[None],dtype=torch.float32,device=device)
                out=model.predict_received(torch.stack(codes[-history:])[None],positions_tensor,heights,
                    torch.tensor(np.array(flags[-history:])[None],device=device))
                memory_mode=accumulated(cfg)
                if len(raw)>=history or memory_mode:
                    offsets=np.asarray(horizons(cfg));nh=len(offsets)
                    n=record['source_count'];source=np.zeros((nh,3,2),np.float32);active=np.zeros((nh,3),np.float32)
                    source[:,:n]=truth['source_positions_xyz'][end+offsets,:,:2]/(cfg['data']['nx']*cfg['data']['grid-spacing-m']);active[:,:n]=1
                    path=episode/f'window_{end:04d}.npz';temp=path.with_suffix('.tmp.npz')
                    sample=dict(rss=np.array(raw[-history:],np.float32),reference_rss=np.array(references[-history:],np.float32),
                        real_packets=np.array(flags[-history:],np.float32),positions=np.array(poses[-history:],np.float32),
                        heights=heights[0].cpu().numpy(),target=(maps[end+offsets]+120)/(o['db-max']+120),source=source,active=active,
                        valid=np.broadcast_to(valid,(nh,*valid.shape)).astype(np.float32))
                    if memory_mode:
                        length=len(sample['rss']);mask=np.zeros(history,np.float32);mask[-length:]=1
                        for key in ['rss','reference_rss','real_packets','positions']:
                            a=sample[key];sample[key]=np.pad(a,[(history-length,0)]+[(0,0)]*(a.ndim-1))
                        sample['history_mask']=mask
                    if exact:
                        a=np.array(reference_codes[-history:],np.float32)
                        sample['reference_codes']=np.pad(a,[(history-len(a),0)]+[(0,0)]*(a.ndim-1))
                    np.savez_compressed(temp,**sample)
                    temp.replace(path)
                    episode_files.append(path.relative_to(root).as_posix() if exact else str(path.relative_to(root)))
                if j+1==len(ends):break
                try:paths,_=plan_joint(out,paths[:,-1],valid,cfg)
                except ValueError as exc:failure=str(exc);break
                expected=predicted_rss(out,paths,cfg)
                if exact:expected_code=model.receive(torch.from_numpy(expected).to(device),cfg['training']['validation-snr-db'],noise=False)[0].detach()
        if exact and failure:raise ValueError(f'Incomplete closed-loop replay {name}: {failure}; no training on failed prefix')
        report=dict(context=context,sequence=name,source_count=record['source_count'],files=episode_files,steps=len(raw),planning_failure=failure)
        if cfg.get('_v3_replay'):
            report['collection_device']=device.type
        save_json(done,report);files.extend(episode_files);reports.append(report)
        save_json(metadata,dict(context=context,teacher_sha256=checksum,files=files,episodes=reports,exact_reference_codes=exact))
        print(f'[replay] {name} steps={len(raw)} windows={len(episode_files)} failure={failure}',flush=True)
    if not files:raise ValueError('Planner produced no full replay windows; inspect replay episode reports')
    save_json(metadata,dict(context=context,teacher_sha256=checksum,files=files,episodes=reports,exact_reference_codes=bool(cfg.get('_alternating_replay',False))))


def adapt(cfg):
    from .train import setup,device_for,train
    from .model import MappingModel
    from .data import Windows
    if cfg['data'].get('mode')!='single_source_library':raise ValueError('Adaptation uses the new source-library workflow')
    setup(cfg);root=Path(cfg['paths']['run']);base=root/'joint/model.pt'
    saved=torch.load(base,map_location='cpu',weights_only=False)
    if not saved.get('curriculum_complete',False) or not saved.get('risk_trained',False):
        raise ValueError('Finish the joint source/channel curriculum before collecting risk-guided replay')
    from .settings import protocol
    if protocol(saved['config'])!=protocol(cfg):raise ValueError('Base checkpoint and adaptation settings differ')
    with base.open('rb') as f:checksum=hashlib.file_digest(f,'sha256').hexdigest()
    device=device_for(cfg);model=MappingModel(cfg).to(device);model.load_state_dict(saved['model']);model.eval()
    model._clean_only=bool(saved['config'].get('_channel_clean_only',False))
    replay=root/'adaptation/replay';collect(cfg,model,Windows(cfg,'train'),replay,checksum,device)
    del model
    if device.type=='cuda':torch.cuda.empty_cache()
    local=copy.deepcopy(cfg);local['paths']['run']=str(root/'adaptation')
    local['_channel_clean_only']=bool(saved['config'].get('_channel_clean_only',False))
    local['training'].update({'initial-checkpoint':str(base),'epochs':cfg['adaptation']['epochs'],'lr':cfg['adaptation']['lr'],
        'clean-warmup-epochs':0,'channel-ramp-epochs':0,'single-source-epochs':0,'source-warmup-epochs':0,'source-ramp-epochs':0,'risk-warmup-epochs':0})
    local.update(_replay_directory=str(replay),_replay_fraction=cfg['adaptation']['replay-fraction'],_retain_initial_best=True)
    train(local)
    if (root/'adaptation/joint/training_complete.json').exists():
        save_json(root/'selected_model.json',dict(checkpoint='adaptation/joint/model.pt',base_sha256=checksum,
            note='Best fixed validation model including the initial base model; closed-loop test is still required.'))
        print('[adapt] selected adaptation checkpoint; subsequent test/planner/simulate use it',flush=True)
