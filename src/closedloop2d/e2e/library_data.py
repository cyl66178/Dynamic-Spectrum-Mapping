"""Virtual multi-source clips and deterministic on-demand coverage observations."""
from __future__ import annotations
import itertools
import hashlib
import os
import math
import json
import itertools as iterlib
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from .settings import digest,save_json,observation_root
from ..data.source_library import fingerprint
from .timing import horizons,accumulated


def prepare_library(cfg):
    root=Path(cfg['paths']['data']);meta=json.loads((root/'library.json').read_text(encoding='utf-8'))
    if meta['fingerprint']!=fingerprint(cfg):raise ValueError('Library/config mismatch')
    tracks=[];atlas_info=None;atlas_positions=None
    for path in sorted(root.glob('track_*/complete.json')):
        rec=json.loads(path.read_text(encoding='utf-8'))
        if rec['fingerprint']!=meta['fingerprint']:raise ValueError('Incompatible completed track')
        positions=np.load(path.parent/'positions.npy',mmap_mode='r')
        if rec.get('storage')=='road_position_atlas_v1':
            from ..data.road_atlas import validate_atlas,map_indices,sha256
            if atlas_info is None:atlas_info,atlas_positions=validate_atlas(root,cfg)
            if rec['atlas_sha256']!=atlas_info['sha256']:raise ValueError('Track/atlas checksum mismatch')
            array=path.parent/'map_ids.npy';ids=np.load(array,mmap_mode='r')
            if ids.shape!=(rec['frames'],) or not np.issubdtype(ids.dtype,np.integer):raise ValueError('Invalid track map indices')
            if sha256(array)!=rec['sha256']:raise ValueError(f'Single-source track checksum mismatch: {array}')
            if not np.array_equal(ids,map_indices(positions,atlas_positions)):raise ValueError('Track position/index mismatch')
            shape=(len(ids),cfg['data']['ny'],cfg['data']['nx'])
        else:
            array=path.parent/'single_dbm.npy';values=np.load(array,mmap_mode='r');shape=values.shape
            with array.open('rb') as stream:checksum=hashlib.file_digest(stream,'sha256').hexdigest()
            if checksum!=rec['sha256']:raise ValueError(f'Single-source track checksum mismatch: {array}')
        if shape!=(rec['frames'],cfg['data']['ny'],cfg['data']['nx']) or positions.shape!=(rec['frames'],3):
            raise ValueError(f'Incomplete or incompatible single-source track: {path.parent}')
        if not np.isfinite(positions).all():raise ValueError(f'Invalid source coordinates: {path.parent}')
        rec['positions_sha256']=hashlib.sha256(positions.tobytes()).hexdigest()
        tracks.append(dict(name=path.parent.name,**rec))
    # Build the requested complete combination pool once.  The split is made
    # over combinations, rather than over overlapping time windows.  This
    # deliberately measures fixed-scene combination generalization: the same
    # single-source library can appear in different combinations across splits.
    source_counts=cfg['data']['source-counts']
    if len(tracks)<3:
        raise ValueError('At least 3 completed tracks are needed for separate train/validation/test splits')
    track_names=[r['name'] for r in sorted(tracks,key=lambda r:r['name'])]
    rng=np.random.default_rng(cfg['data']['seed']);shuffled=np.asarray(track_names,dtype=object)[rng.permutation(len(track_names))]
    pools={1:[tuple([x]) for x in shuffled]}
    if 2 in source_counts:
        if len(shuffled)!=30:raise ValueError('Pair construction requires exactly 30 single-source tracks')
        pools[2]=list(iterlib.product(shuffled[:15],shuffled[15:]))
    if 3 in source_counts:
        if len(shuffled)!=30:raise ValueError('Triple construction requires exactly 30 single-source tracks')
        pools[3]=list(iterlib.product(shuffled[:10],shuffled[10:20],shuffled[20:]))
    records=[];split_counts={}
    for count in source_counts:
        combinations=list(pools[count]);order=rng.permutation(len(combinations))
        ratio=np.asarray(cfg['observations'].get('split-ratio',[8,1,1]),float)
        n=len(combinations);n_val=max(1,int(np.floor(n*ratio[1]/ratio.sum())))
        n_train=min(int(np.floor(n*ratio[0]/ratio.sum())),n-n_val-1)
        # Keep each split nonempty and assign the remainder to test.
        labels=np.array(['train']*n,dtype=object);labels[n_train:n_train+n_val]='validation';labels[n_train+n_val:]='test'
        for rank,idx in enumerate(order):
            ids=list(combinations[int(idx)]);chosen=[next(r for r in tracks if r['name']==x) for x in ids]
            frames=min(r['frames'] for r in chosen);split=str(labels[rank]);split_counts[split]=split_counts.get(split,0)+1
            records.append(dict(name=f'sequence_{len(records):04d}',split=split,frames=frames,
                source_count=count,track_ids=ids,sha256=digest([(r['sha256'],r['positions_sha256'],r.get('atlas_sha256','')) for r in chosen])))
    manifest=dict(identity=dict(version='on_demand_library_v1',library=meta['fingerprint'],
        observations=cfg['observations']),tracks=tracks,records=records)
    out=observation_root(cfg);out.mkdir(parents=True,exist_ok=True)
    save_json(out/'manifest.json',manifest)
    print(f'[prepare] snapshot={len(tracks)} tracks; combinations={len(records)} split={split_counts}; no RSS trajectory cache',flush=True)
    print(f'[prepare] source-counts={source_counts}; path-variants={cfg["observations"].get("path-variants",1)} per time window (each contains all UAVs)',flush=True)


def compose_maps(parts):
    power=np.zeros_like(parts[0],dtype=np.float64)
    for p in parts:power+=np.power(10.,np.asarray(p,dtype=np.float64)/10.)
    return np.maximum(10*np.log10(np.maximum(power,1e-30)),-120).astype(np.float32)


def source_count_quotas(counts,budget,weights):
    """Largest-remainder allocation with deterministic ties and exact total."""
    if {str(c) for c in counts}!=set(weights):
        raise ValueError('source-count-weights must match the available source counts')
    values=np.asarray([weights[str(c)] for c in counts],dtype=float)
    if not np.isfinite(values).all() or (values<0).any() or values.sum()<=0:
        raise ValueError('source-count-weights must be finite, non-negative and nonzero')
    raw=values/values.sum()*budget;quotas=np.floor(raw).astype(int)
    order=np.argsort(-(raw-quotas),kind='stable')
    quotas[order[:budget-int(quotas.sum())]]+=1
    return dict(zip(counts,quotas.tolist()))


def coverage_episode(cfg,valid,steps,rng):
    from .data import initial_positions,plan_paths
    o=cfg['observations'];h,w=valid.shape
    positions=initial_positions(rng,valid,o['uavs'],headings=4)
    visits=np.zeros_like(valid,dtype=np.float32);result=[]
    for _ in range(steps):
        # Explicit unvisited-space preference; only geometry and past paths are used.
        values=np.broadcast_to(1/(1+visits),(o['uavs'],h,w)).copy()
        paths=plan_paths(positions,valid,rng,values=values,
            separation_cells=o['min-separation-m']/cfg['data']['grid-spacing-m'],headings=4)
        np.add.at(visits,(paths[:,1:,0].ravel(),paths[:,1:,1].ravel()),1)
        result.append(paths);positions=paths[:,-1]
    return np.stack(result)


class LibraryWindows(Dataset):
    def __init__(self,cfg,split):
        self.cfg=cfg;self.split=split;self.epoch=0;self.root=Path(cfg['paths']['data'])
        path=observation_root(cfg)/'manifest.json'
        if not path.exists():raise FileNotFoundError('Run prepare to snapshot completed single-source tracks')
        self.manifest=json.loads(path.read_text(encoding='utf-8'))
        expected,recorded=cfg['observations'],self.manifest['identity']['observations']
        if cfg.get('_mixed_live_config'):
            from .mixed_config import observation_interface
            expected,recorded=observation_interface(expected),observation_interface(recorded)
        if self.manifest['identity']['library']!=fingerprint(cfg) or recorded!=expected:
            raise ValueError('Library observation protocol changed; prepare a new observation snapshot')
        if {r['source_count'] for r in self.manifest['records']}!=set(cfg['data']['source-counts']):
            raise ValueError('Source counts changed; use a new run/observation directory and run prepare')
        self.records={r['name']:r for r in self.manifest['records'] if r['split']==split}
        self.pool=[r for r in self.manifest['tracks'] if r['split']==split]
        self.heights=np.load(self.root/'building_height_m.npy');self.valid=self.heights<cfg['data']['receiver-height-m']
        self.refs=[];history=cfg['observations']['history']
        self.memory=accumulated(cfg)
        variants=self.path_variants()
        self.stratified=bool(cfg['observations'].get('stratified-windows',False))
        if self.stratified:
            self.by_count={c:[r for r in self.records.values() if r['source_count']==c] for c in cfg['data']['source-counts']}
            if any(not v for v in self.by_count.values()):raise ValueError('Every source count needs records in each split')
            budget=cfg['observations'].get('windows-per-epoch' if split=='train' else 'evaluation-windows',0)
            if budget<1:raise ValueError('Stratified windows require an explicit positive window budget')
            self.window_budget=budget;self._sample_refs(0)
            return
        groups=[[(r['name'],v,j) for v in range(variants)
                  for j in range(0 if self.memory else history-1,(r['frames']-6)//5)] for r in self.records.values()]
        # Interleave source counts/clips before limiting the fixed evaluation set.
        for row in itertools.zip_longest(*groups):self.refs.extend(x for x in row if x is not None)
        if not self.refs:raise ValueError('No complete history+forecast windows in library')
        if split=='train':
            # Keep one model for all source counts, while preventing the 1000
            # triples from drowning the 30 singles and 225 pairs. Every unique
            # window is retained at least once; smaller groups are repeated to
            # the size of the largest group and then interleaved.
            by_count={c:[] for c in cfg['data']['source-counts']}
            for ref in self.refs:by_count[len(self.records[ref[0]]['track_ids'])].append(ref)
            target=max(len(v) for v in by_count.values())
            balanced=[]
            for row in itertools.zip_longest(*[
                (v*((target+len(v)-1)//len(v)))[:target] for v in by_count.values()]):
                balanced.extend(x for x in row if x is not None)
            self.refs=balanced
        count=cfg['observations'].get('windows-per-epoch',0) if split=='train' else cfg['observations'].get('evaluation-windows',0)
        if count>0:self.refs=(self.refs*((count+len(self.refs)-1)//len(self.refs)))[:count]

    def __len__(self):return len(self.refs)
    def path_variants(self):
        # An expanded training pool must not resample held-out evaluation paths.
        o=self.cfg['observations']
        return max(1,int(o.get('evaluation-path-variants',o.get('path-variants',1))
                         if self.split!='train' else o.get('path-variants',1)))

    def _sample_refs(self,epoch):
        # Sample on demand, without materializing all Cartesian windows.  V2
        # may specify an explicit train mixture (for example 20/40/40); a
        # missing mixture deliberately retains the legacy equal-quota rule.
        rng=np.random.default_rng(self.cfg['observations']['seed']+epoch*100003+{'train':0,'validation':1009,'test':2017}[self.split])
        counts=list(self.by_count);self.refs=[]
        weights=self.cfg['observations'].get('source-count-weights') if self.split=='train' else None
        if weights is None:
            # Preserve the exact legacy RNG calls/order for V1 and fixed
            # evaluation, not just the legacy count proportions.
            for i in range(self.window_budget):
                group=self.by_count[counts[i%len(counts)]]
                r=group[int(rng.integers(len(group)))];last=(r['frames']-6)//5
                first=0 if self.memory else self.cfg['observations']['history']-1
                self.refs.append((r['name'],int(rng.integers(self.path_variants())),int(rng.integers(first,last))))
            return
        quotas=source_count_quotas(counts,self.window_budget,weights)
        first=0 if self.memory else self.cfg['observations']['history']-1
        for count,quota in quotas.items():
            group=self.by_count[count]
            for _ in range(int(quota)):
                r=group[int(rng.integers(len(group)))];last=(r['frames']-6)//5
                if last<=first:raise ValueError(f'No valid endpoint for source-count {count}')
                self.refs.append((r['name'],int(rng.integers(self.path_variants())),int(rng.integers(first,last))))
        # Mix source counts in the loader while preserving exact quotas.
        if len(self.refs)>1:self.refs=[self.refs[i] for i in rng.permutation(len(self.refs))]

    def set_epoch(self,epoch):
        self.epoch=epoch
        if self.stratified and self.split=='train':self._sample_refs(epoch)

    def variant(self,name,index):
        """Expose evaluation endpoint times without materializing observations."""
        if index<0 or index>=self.path_variants():
            raise ValueError('Invalid on-demand path variant')
        return {'end_frames':np.arange(5,self.records[name]['frames']-5,5)}

    @lru_cache(maxsize=12)
    def single(self,name):
        record=next(r for r in self.manifest['tracks'] if r['name']==name)
        if record.get('storage')=='road_position_atlas_v1':
            from ..data.road_atlas import IndexedMaps
            return IndexedMaps(self.root,self.root/name)
        return np.load(self.root/name/'single_dbm.npy',mmap_mode='r')

    @lru_cache(maxsize=12)
    def source(self,name):return np.load(self.root/name/'positions.npy',mmap_mode='r')

    @lru_cache(maxsize=2)
    def truth(self,name):
        r=self.records[name];ids=r['track_ids'];n=r['frames']
        maps=compose_maps([self.single(i)[:n] for i in ids])
        sigma=float(os.environ.get('CL_SHADOWING_DB','2') or 0)
        if sigma>0:
            from .data import shadow_field
            maps=shadow_field(maps,sigma,name)
        return dict(maps_dbm=maps,
            source_positions_xyz=np.stack([self.source(i)[:n] for i in ids],1),
            source_active=np.ones((n,len(ids)),bool),building_height_m=self.heights,valid_mask=self.valid)

    @lru_cache(maxsize=1024)
    def flight(self,name,variant):
        """One deterministic continuous flight per clip/variant, including startup.

        Cache geometry only; learned features are recomputed with current weights.
        """
        seed=self.cfg['observations']['seed']+int(variant)*1000003+int(name.split('_')[-1])*7919
        return coverage_episode(self.cfg,self.valid,(self.records[name]['frames']-6)//5,np.random.default_rng(seed))

    def memory_item(self,name,variant,j):
        from .data import observe
        cfg=self.cfg;o=cfg['observations'];capacity=o['memory-history']
        count_history=min(j+1,capacity)
        # A fixed subset of later endpoints also sees shorter histories. This
        # trains the memory gate for partial history without changing samples
        # every epoch or altering the actual continuous flight.
        if self.split=='train' and o.get('short-history-fraction',0)>0:
            rng=np.random.default_rng(o['seed']+int(variant)*1000003+j*4099+int(name.split('_')[-1])*7919)
            if rng.random()<o['short-history-fraction']:
                count_history=int(rng.integers(1,min(count_history,o['history'])+1))
        end=(j+1)*5;start=end-count_history*5
        ids=self.records[name]['track_ids'];count=len(ids)
        maps=compose_maps([self.single(i)[start:end+6] for i in ids])
        paths=self.flight(name,variant)[j+1-count_history:j+1]
        rss=np.zeros((capacity,o['uavs'],o['segment-samples']),np.float32)
        positions=np.zeros((*rss.shape,2),np.float32)
        mask=np.zeros(capacity,np.float32);mask[-count_history:]=1
        for k,path in enumerate(paths):
            slot=capacity-count_history+k
            rss[slot]=observe(maps,(k+1)*5,path,cfg)[0]
            positions[slot]=path[:,1:]/np.array([cfg['data']['ny']-1,cfg['data']['nx']-1],np.float32)
        offsets=np.asarray(horizons(cfg));nh=len(offsets)
        source=np.zeros((nh,3,2),np.float32);active=np.zeros((nh,3),np.float32)
        world=cfg['data']['nx']*cfg['data']['grid-spacing-m']
        source[:,:count]=np.stack([self.source(i)[end+offsets,:2] for i in ids],1)/world
        active[:,:count]=1
        result=dict(rss=rss,positions=positions,history_mask=mask,
            heights=self.heights[None]/cfg['data']['receiver-height-m'],
            target=(maps[count_history*5+offsets]+120)/(o['db-max']+120),source=source,active=active,
            valid=np.broadcast_to(self.valid,(nh,*self.valid.shape)).astype(np.float32).copy())
        return {k:torch.from_numpy(np.asarray(v,np.float32)) for k,v in result.items()}

    def __getitem__(self,index):
        from .data import observe
        cfg=self.cfg;o=cfg['observations'];history=o['history'];name,variant,j=self.refs[index]
        if self.memory:return self.memory_item(name,variant,j)
        # The combination, time endpoint and coverage path are fixed for the
        # window. Epochs only change the order through CursorSampler.
        rng=np.random.default_rng(o['seed']+int(variant)*1000003+int(j)*4099+
                                  int(name.split('_')[-1])*7919)
        if self.split=='train':
            ids=self.records[name]['track_ids'];count=len(ids);end=(j+1)*5
        else:
            ids=self.records[name]['track_ids'];end=(j+1)*5;count=len(ids)
        start=end-history*5
        maps=compose_maps([self.single(i)[start:end+6] for i in ids])
        paths=coverage_episode(cfg,self.valid,history,rng)
        rss=[];positions=[]
        for k,path in enumerate(paths):
            values,_=observe(maps,(k+1)*5,path,cfg);rss.append(values)
            positions.append(path[:,1:]/np.array([cfg['data']['ny']-1,cfg['data']['nx']-1],np.float32))
        source=np.zeros((6,3,2),np.float32);active=np.zeros((6,3),np.float32)
        world=cfg['data']['nx']*cfg['data']['grid-spacing-m']
        source[:,:count]=np.stack([self.source(i)[end:end+6,:2] for i in ids],1)/world;active[:,:count]=1
        result=dict(rss=np.asarray(rss,np.float32),positions=np.asarray(positions,np.float32),
            heights=self.heights[None]/cfg['data']['receiver-height-m'],
            target=(maps[history*5:]+120)/(o['db-max']+120),source=source,active=active,
            valid=np.broadcast_to(self.valid,(6,*self.valid.shape)).astype(np.float32).copy())
        return {k:torch.from_numpy(np.asarray(v,np.float32)) for k,v in result.items()}
