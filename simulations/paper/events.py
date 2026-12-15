"""Deterministic source events composed in linear power from the existing RT library.

Only paper baselines/evaluations use this adapter. Original model training,
combination manifests and source-library files are never modified.
"""
from __future__ import annotations
import copy
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from closedloop2d.e2e.data import Windows,observe
from closedloop2d.e2e.library_data import coverage_episode
from closedloop2d.e2e.settings import digest,save_json
from closedloop2d.e2e.timing import horizons

VERSION='fixed_source_events_v1'


def validate(settings):
    phases=settings['phases'];duration=settings['duration-s']
    times=[p['time-s'] for p in phases]
    if duration<30 or type(duration) is not int or not times or times[0]!=0:
        raise ValueError('Event duration must be integer >=30 s; first phase starts at 0 s')
    if times!=sorted(set(times)) or times[-1]>=duration or any(type(t) is not int for t in times):
        raise ValueError('Event times must be unique increasing integer seconds below duration')
    for p in phases:
        ids=p['sources']
        if not 1<=len(ids)<=3 or len(set(ids))!=len(ids) or any(type(i) is not int or i<0 for i in ids):
            raise ValueError('Each phase needs 1..3 distinct nonnegative source identities')
    if any(int(v)<1 for v in settings['sequences-per-split'].values()):raise ValueError('Positive event sequence counts required')


def windows(cfg,split):
    return EventWindows(cfg,split) if cfg.get('_paper_events',{}).get('enabled',False) else Windows(cfg,split)


class EventWindows(Dataset):
    def __init__(self,cfg,split):
        self.cfg=cfg;self.split=split;self.settings=cfg['_paper_events'];validate(self.settings)
        self.base=Windows(cfg,split)
        if not hasattr(self.base,'single'):
            raise ValueError('Event experiments require the single-source RT library')
        self.heights=self.base.heights;self.valid=self.base.valid;self.epoch=0
        self.duration=self.settings['duration-s'];self.frames=self.duration+1
        self.phases=copy.deepcopy(self.settings['phases'])
        source_ids=sorted({i for p in self.phases for i in p['sources']})
        pool=sorted({i for r in self.base.records.values() for i in r['track_ids']})
        if len(pool)<len(source_ids):raise ValueError(f'{split}: event protocol needs {len(source_ids)} distinct tracks; have {len(pool)}')
        tracks={r['name']:r for r in self.base.manifest['tracks']}
        records=[];count=self.settings['sequences-per-split'][split]
        cores=sorted((r for r in self.base.records.values() if r['source_count']==3),key=lambda r:r['name'])
        if len(cores)<count:raise ValueError(f'{split}: need {count} distinct three-source combinations; have {len(cores)}')
        # Rotate a fixed pool. No event time, location or trajectory is sampled
        # at runtime. All bindings are exported before baseline training.
        for index in range(count):
            core=cores[index]['track_ids'];chosen=list(core)
            for identity in source_ids[3:]:
                old=source_ids[2];last=max(p['time-s'] for p in self.phases if old in p['sources'])
                following=[p['time-s'] for p in self.phases if p['time-s']>last]
                death=min(following) if following else self.duration
                birth=min(p['time-s'] for p in self.phases if old in p['sources'])
                old_xy=self.base.source(chosen[2])[max(0,death-birth-1),:2]
                candidates=[t for t in pool if t not in chosen]
                new=max(candidates,key=lambda t:float(np.linalg.norm(self.base.source(t)[0,:2]-old_xy)))
                if np.linalg.norm(self.base.source(new)[0,:2]-old_xy)<self.settings.get('new-source-min-distance-m',0):
                    raise ValueError('No sufficiently separated deterministic new source in this split')
                chosen.append(new)
            bindings={i:chosen[j] for j,i in enumerate(source_ids)}
            starts={i:min(p['time-s'] for p in self.phases if i in p['sources']) for i in source_ids}
            for identity,track in bindings.items():
                required=self.duration-starts[identity]+1
                if tracks[track]['frames']<required:
                    raise ValueError(f'{track} has {tracks[track]["frames"]} frames; event needs {required}')
            records.append(dict(name=f'event_{index:04d}',split=split,frames=self.frames,
                source_count=max(len(p['sources']) for p in self.phases),
                track_ids=list(bindings.values()),bindings=bindings,starts=starts,
                sha256=digest(dict(protocol=self.settings,bindings=bindings,
                    tracks=[tracks[t] for t in bindings.values()]))))
        self.records={r['name']:r for r in records}
        self.manifest=dict(identity=dict(version=VERSION,settings=self.settings,base=self.base.manifest['identity']),
                           records=records,tracks=self.base.manifest['tracks'])
        variants=cfg['observations'].get('path-variants',1)
        self.refs=[(r['name'],v,j) for j in range((self.frames-6)//5)
                   for r in records for v in range(variants if split=='train' else 1)]
        budget=cfg['observations'].get('windows-per-epoch' if split=='train' else 'evaluation-windows',0)
        if budget and len(self.refs)>budget:
            rng=np.random.default_rng(cfg['training']['seed']+{'train':0,'validation':1009,'test':2017}[split])
            self.refs=[self.refs[i] for i in sorted(rng.choice(len(self.refs),budget,replace=False))]
        self.signature=digest(dict(manifest=self.manifest,sampling=cfg['observations']))

    def __len__(self):return len(self.refs)
    def set_epoch(self,epoch):self.epoch=epoch
    def variant(self,name,index):return dict(end_frames=np.arange(5,self.frames-5,5))

    @lru_cache(maxsize=2)
    def truth(self,name):
        record=self.records[name];h,w=self.valid.shape
        power=np.zeros((self.frames,h,w),np.float64)
        positions=np.zeros((self.frames,3,3),np.float32);active=np.zeros((self.frames,3),bool)
        for k,phase in enumerate(self.phases):
            start=phase['time-s'];stop=self.phases[k+1]['time-s'] if k+1<len(self.phases) else self.frames
            for slot,identity in enumerate(phase['sources']):
                track=record['bindings'][identity];birth=record['starts'][identity]
                indices=np.arange(start-birth,stop-birth)
                # Inactive sources contribute exactly zero linear power.
                part=np.asarray(self.base.single(track)[indices],np.float64)
                power[start:stop]+=np.power(10.,part/10.)
                positions[start:stop,slot]=self.base.source(track)[indices]
                active[start:stop,slot]=True
        maps=np.maximum(10*np.log10(np.maximum(power,1e-30)),-120.).astype(np.float32)
        return dict(maps_dbm=maps,source_positions_xyz=positions,source_active=active,
                    valid_mask=self.valid,building_height_m=self.heights)

    @lru_cache(maxsize=128)
    def flight(self,name,variant):
        seed=self.cfg['observations']['seed']+variant*1000003+int(name.split('_')[-1])*7919
        return coverage_episode(self.cfg,self.valid,(self.frames-6)//5,np.random.default_rng(seed))

    def __getitem__(self,index):
        name,variant,j=self.refs[index];truth=self.truth(name);o=self.cfg['observations']
        capacity=o.get('memory-history',o['history']);history=min(j+1,capacity);end=(j+1)*5
        rss=np.zeros((capacity,o['uavs'],o['segment-samples']),np.float32)
        positions=np.zeros((*rss.shape,2),np.float32);mask=np.zeros(capacity,np.float32)
        for k,path in enumerate(self.flight(name,variant)[j+1-history:j+1]):
            slot=capacity-history+k;mask[slot]=1
            rss[slot]=observe(truth['maps_dbm'],(j+2-history+k)*5,path,self.cfg)[0]
            positions[slot]=path[:,1:]/(np.array(self.valid.shape,np.float32)-1)
        target=end+np.asarray(horizons(self.cfg));world=self.valid.shape[1]*self.cfg['data']['grid-spacing-m']
        result=dict(rss=rss,positions=positions,history_mask=mask,
            heights=self.heights[None]/self.cfg['data']['receiver-height-m'],
            target=(truth['maps_dbm'][target]+120)/(o['db-max']+120),
            source=truth['source_positions_xyz'][target,:,:2]/world,active=truth['source_active'][target],
            valid=np.broadcast_to(self.valid,(len(target),*self.valid.shape)).copy())
        return {k:torch.from_numpy(np.asarray(v,np.float32)) for k,v in result.items()}


def export(cfg,root):
    """Readable event/track specification; do not duplicate dense RT arrays."""
    if not cfg.get('_paper_events',{}).get('enabled',False):return
    for split in ('train','validation','test'):
        data=windows(cfg,split);records=[]
        for r in data.records.values():
            phases=[]
            for p in data.phases:
                phases.append(dict(time_s=p['time-s'],sources=[dict(identity=i,track=r['bindings'][i],
                    track_time_s=p['time-s']-r['starts'][i],
                    xy_m=data.base.source(r['bindings'][i])[p['time-s']-r['starts'][i],:2].tolist())
                    for i in p['sources']]))
            records.append(dict(r,phases=phases))
        save_json(Path(root)/'event_sequences'/f'{split}.json',dict(version=VERSION,
            signature=data.signature,duration_s=data.duration,records=records,
            scope='Fixed events; combination split inherited. Underlying single-source tracks may be shared across splits.'))
        print(f'[events] {split}: {len(records)} continuous sequences, {len(data)} windows; phases={data.phases}',flush=True)
