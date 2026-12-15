"""RT corpus, continuous center-to-center flight and sequence-separated windows."""
from __future__ import annotations
import json
import hashlib
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from ..protocol import sample_truth_segment,segment_clear,synchronous_separation
from .settings import VERSION,digest,save_json,observation_root


def shadow_field(maps,sigma_db,key,spatial_sigma=3.0,rho=.9):
    """Add temporally correlated log-normal shadowing to a stack of maps.

    The field is spatially smooth (Gaussian, ``spatial_sigma`` cells) and follows
    an AR(1) process in time with coefficient ``rho``, so consecutive frames share
    most of the shadow pattern.  The realisation is fixed by ``key``, which keeps
    a run reproducible.
    """
    from scipy.ndimage import gaussian_filter
    import zlib
    maps=np.asarray(maps,dtype=np.float32)
    frames,ny,nx=maps.shape
    rng=np.random.default_rng(zlib.crc32(str(key).encode())^0x5F3759DF)
    noise=rng.standard_normal((frames,ny,nx)).astype(np.float32)
    smooth=np.stack([gaussian_filter(plane,spatial_sigma,mode='reflect') for plane in noise])
    field=np.empty_like(smooth)
    state=np.zeros((ny,nx),np.float32)
    scale=1.0
    for t in range(frames):
        state=rho*state+np.sqrt(1-rho*rho)*smooth[t]
        field[t]=state
    scale=float(field.std())
    if scale<1e-6:return maps
    return maps+sigma_db*field/scale


def discover(cfg):
    paths=sorted(Path(cfg['paths']['data']).glob('sequence_*/training_sequence.npz'))
    records=[]
    for p in paths:
        with np.load(p) as a:
            if 'building_height_m' not in a or 'dataset_split' not in a:raise ValueError(f'{p}: legacy data is incompatible; use the new data directory')
            d=cfg['data']
            if (float(a['decision_interval_s'])!=1 or float(a['grid_spacing_m'])!=d['grid-spacing-m']
                or float(a['receiver_height_m'])!=d['receiver-height-m']):raise ValueError(f'{p}: data geometry/timing mismatch')
            maps=a['maps_dbm']
            if maps.shape[1:]!=(d['ny'],d['nx']) or not np.isfinite(maps).all() or maps.min()<-120:
                raise ValueError(f'{p}: maps violate dimensions/finite/-120 dBm contract')
            with p.open('rb') as stream:checksum=hashlib.file_digest(stream,'sha256').hexdigest()
            records.append(dict(name=p.parent.name,path=str(p),sha256=checksum,size=p.stat().st_size,
                mtime_ns=p.stat().st_mtime_ns,split=str(a['dataset_split'].item()),frames=len(maps)))
    return records


def candidates(start,valid,samples=30,headings=8):
    """Center-aligned rays; cached training observations retain eight headings."""
    directions=np.array([[0,1],[1,0],[0,-1],[-1,0]])
    if headings==8:directions=np.array([[0,1],[1,1],[1,0],[1,-1],[0,-1],[-1,-1],[-1,0],[-1,1]])
    elif headings!=4:raise ValueError('headings must be 4 or 8')
    paths=[]
    for direction in directions:
        path=np.asarray(start)[None]+np.arange(samples+1)[:,None]*direction
        if path.min()<0 or np.any(path>np.array(valid.shape)-1):continue
        if not valid[path[:,0],path[:,1]].all():continue
        if direction[0] and direction[1]:
            if not (valid[path[:-1,0],path[1:,1]].all() and valid[path[1:,0],path[:-1,1]].all()):continue
        paths.append(path.astype(np.int32))
    return paths


def constant_speed_candidates(start,valid,samples=30,headings=8):
    """Equal physical length in every direction, including diagonal rays.

    Float coordinates are in grid-index units. Legacy lattice candidates are
    intentionally unchanged because recorded training paths use that contract.
    """
    if headings not in (4,8):raise ValueError('headings must be 4 or 8')
    angles=np.arange(headings,dtype=np.float64)*2*np.pi/headings
    directions=np.stack([np.sin(angles),np.cos(angles)],-1)
    directions[np.abs(directions)<1e-12]=0
    start=np.asarray(start,dtype=np.float64);paths=[]
    for direction in directions:
        path=start[None]+np.arange(samples+1)[:,None]*direction
        if segment_clear(path,valid):paths.append(path)
    return paths


def initial_positions(rng,valid,num_uavs,headings=8):
    free=np.argwhere(valid);positions=[]
    order=rng.permutation(len(free))
    # Place in separated strata; retain room for at least one 30-move ray.
    for index in order:
        p=free[index]
        if any(np.linalg.norm(p-q)<16 for q in positions):continue
        if not candidates(p,valid,headings=headings):continue
        positions.append(p)
        if len(positions)==num_uavs:return np.asarray(positions,np.int32)
    raise ValueError('Cannot initialize separated fleet with feasible moving rays')


def plan_paths(positions,valid,rng,values=None,previous=None,separation_cells=4.,headings=8):
    """Prioritized safe reservation, including reversal. Retry the whole fleet on conflict.

    No hovering or shortened paths: infeasibility is explicit, never silently ignored.
    """
    u=len(positions)
    all_paths=[candidates(p,valid,headings=headings) for p in positions]
    if any(not p for p in all_paths):raise ValueError('No safe 30-grid straight ray for a UAV')
    for attempt in range(80):
        order=rng.permutation(u);chosen=[None]*u
        for idx in order:
            available=list(all_paths[idx])
            rng.shuffle(available)
            if values is not None:
                def value(path):
                    if values.ndim==4:
                        times=np.ceil(np.arange(1,samples_count+1)*(values.shape[1]-1)/samples_count).astype(int)
                        return float(values[idx,times,path[1:,0],path[1:,1]].mean())
                    return float(values[idx,path[1:,0],path[1:,1]].mean())
                samples_count=len(available[0])-1
                available.sort(key=value,reverse=True)
            elif previous is not None:
                heading=previous[idx,-1]-previous[idx,-2]
                # Mostly continue, while allowing turns at each decision.
                available.sort(key=lambda p:float(np.dot(p[1]-p[0],heading))+.8*rng.normal(),reverse=True)
            for path in available:
                if all(q is None or synchronous_separation(path,q)>=separation_cells for q in chosen):
                    chosen[idx]=path;break
            if chosen[idx] is None:break
        else:return np.asarray(chosen,np.int32)
    raise ValueError('Fleet has no conflict-free moving assignment in current candidate set')


def observe(maps,end,paths,cfg):
    o=cfg['observations'];u=len(paths);s=o['segment-samples']
    valid=np.ones(maps.shape[1:],bool)
    raw=np.stack([sample_truth_segment(maps,end,5,path[1:],valid) for path in paths])
    raw=np.maximum(raw,-120.)
    normalized=np.clip((raw+120.)/(o['db-max']+120.),0,1)
    levels=(1<<o['raw-rss-bits'])-1
    normalized=(np.round(normalized*levels)/levels).astype(np.float32)
    return normalized,raw


def prepare(cfg):
    if cfg['data'].get('mode')=='single_source_library':
        from .library_data import prepare_library
        return prepare_library(cfg)
    root=observation_root(cfg)
    records=discover(cfg);root.mkdir(parents=True,exist_ok=True)
    print(f'[prepare] completed truth sequences={len(records)}; cache={root}; existing variants are retained',flush=True)
    identity=dict(version=VERSION,geometry=cfg['data'],observations=cfg['observations'])
    # Appending complete sequences does not invalidate previous variant files.
    identity['geometry']={k:v for k,v in identity['geometry'].items() if k not in ['sequences','device','auto-batch','receiver-batch-size','gpu-memory-fraction']}
    manifest_path=root/'manifest.json'
    if manifest_path.exists():
        old=json.loads(manifest_path.read_text(encoding='utf-8'))
        if old['identity']!=identity:raise ValueError('Observation protocol changed; use a new run directory')
    o=cfg['observations'];h,w=cfg['data']['ny'],cfg['data']['nx']
    for rec in records:
        dest=root/rec['name'];dest.mkdir(exist_ok=True)
        marker=dest/'truth.json'
        data_id={k:rec[k] for k in ['size','mtime_ns','frames','sha256']}
        keys=['maps_dbm','building_height_m','source_positions_xyz','source_active','valid_mask']
        if marker.exists():
            old_id=json.loads(marker.read_text())
            if old_id.get('sha256')!=data_id['sha256']:
                # Downloads change mtimes, and repacking can change NPZ bytes.
                # Adopt an old cache only after exact logical-content comparison.
                with np.load(rec['path']) as source:
                    for field in keys:
                        cached=dest/(field+'.npy')
                        if not cached.exists() or not np.array_equal(np.load(cached,mmap_mode='r'),source[field]):
                            raise ValueError(f'Source data changed: {rec["name"]}/{field}; use a new observation folder')
                save_json(marker,data_id)
        if not marker.exists():
            with np.load(rec['path']) as a:
                for key in keys:
                    tmp=dest/(key+'.tmp.npy');np.save(tmp,a[key]);tmp.replace(dest/(key+'.npy'))
            save_json(marker,data_id)
        maps=np.load(dest/'maps_dbm.npy',mmap_mode='r')
        valid=np.load(dest/'valid_mask.npy');valid=valid[0] if valid.ndim==3 else valid
        ends=np.arange(5,len(maps),5,dtype=np.int32)
        for v in range(o['trajectory-variants']):
            out=dest/f'variant_{v:04d}.npz'
            if out.exists():continue
            for restart in range(20):
                rng=np.random.default_rng(o['seed']+int(rec['name'].split('_')[-1])*100003+v*4099+restart*7919)
                pos=initial_positions(rng,valid,o['uavs']);previous=None;rss=[];positions=[]
                try:
                    for end in ends:
                        paths=plan_paths(pos,valid,rng,previous=previous,
                                         separation_cells=o['min-separation-m']/cfg['data']['grid-spacing-m'])
                        values,_=observe(maps,int(end),paths,cfg)
                        rss.append(values);positions.append(paths[:,1:]);pos=paths[:,-1];previous=paths
                except ValueError:
                    continue
                break
            else:raise ValueError(f'Cannot construct continuous fleet: {rec["name"]}, variant {v}')
            tmp=out.with_suffix('.tmp.npz')
            np.savez_compressed(tmp,rss=np.asarray(rss,np.float32),positions=np.asarray(positions,np.int16),end_frames=ends)
            tmp.replace(out)
            if v%8==0 or v==o['trajectory-variants']-1:
                print(f'[prepare] {rec["name"]} split={rec["split"]} variants={v+1}/{o["trajectory-variants"]}',flush=True)
    portable=[{k:v for k,v in rec.items() if k!='path'} for rec in records]
    save_json(manifest_path,dict(identity=identity,records=portable))
    for split in ['train','validation','test']:
        print(f'[prepare] {split} windows={len(Windows(cfg,split))}',flush=True)
    return root


class LegacyWindows(Dataset):
    def __init__(self,cfg,split):
        self.cfg=cfg;self.root=observation_root(cfg)
        manifest_path=self.root/'manifest.json'
        if not manifest_path.exists():raise FileNotFoundError('Run python experiment.py prepare first')
        self.manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
        if self.manifest['identity']['observations']!=cfg['observations']:raise ValueError('Observation cache settings mismatch; run prepare with a new run directory')
        geometry={k:v for k,v in cfg['data'].items() if k not in ['sequences','device','auto-batch','receiver-batch-size','gpu-memory-fraction']}
        if self.manifest['identity']['geometry']!=geometry:raise ValueError('Observation truth geometry/protocol changed; use matching data and a new run directory')
        self.refs=[];t=cfg['observations']['history']
        for rec in self.manifest['records']:
            if rec['split']!=split:continue
            ends=np.arange(5,rec['frames'],5)
            for v in range(cfg['observations']['trajectory-variants']):
                file=self.root/rec['name']/f'variant_{v:04d}.npz'
                if not file.exists():raise FileNotFoundError(f'Incomplete prepare: {file}')
                self.refs.extend((rec['name'],v,j) for j in range(t-1,len(ends)) if ends[j]+5<rec['frames'])
        if not self.refs:raise ValueError(f'No {split} windows. Generate/prepare completed sequences for this split; no random split fallback.')

    def __len__(self):return len(self.refs)

    @lru_cache(maxsize=6)
    def truth(self,name):
        folder=self.root/name
        return {key:np.load(folder/(key+'.npy'),mmap_mode='r') for key in ['maps_dbm','building_height_m','source_positions_xyz','source_active','valid_mask']}

    @lru_cache(maxsize=6)
    def variant(self,name,v):
        with np.load(self.root/name/f'variant_{v:04d}.npz') as a:return {key:a[key] for key in a.files}

    def __getitem__(self,index):
        name,v,j=self.refs[index];a=self.variant(name,v);truth=self.truth(name)
        t=self.cfg['observations']['history'];end=int(a['end_frames'][j]);h,w=truth['maps_dbm'].shape[-2:]
        span=self.cfg['observations']['db-max']+120.
        maps=np.clip((np.array(truth['maps_dbm'][end:end+6])+120.)/span,0,1).astype(np.float32)
        source=np.zeros((6,3,2),np.float32);active=np.zeros((6,3),np.float32)
        n=truth['source_active'].shape[1]
        source[:,:n]=truth['source_positions_xyz'][end:end+6,:,:2]/np.array([w,h])/self.cfg['data']['grid-spacing-m']
        active[:,:n]=truth['source_active'][end:end+6]
        pos=a['positions'][j-t+1:j+1].astype(np.float32)/np.array([h-1,w-1],np.float32)
        valid=np.array(truth['valid_mask'],np.float32)
        if valid.ndim==3:valid=valid[end:end+6]
        else:valid=np.broadcast_to(valid,(6,h,w)).copy()
        result=dict(rss=a['rss'][j-t+1:j+1].copy(),positions=pos,
            heights=np.array(truth['building_height_m'][None],np.float32)/self.cfg['data']['receiver-height-m'],
            target=maps,source=source,active=active,valid=valid)
        return {k:torch.from_numpy(v) for k,v in result.items()}


def Windows(cfg,split):
    if cfg['data'].get('mode')=='single_source_library':
        from .library_data import LibraryWindows
        return LibraryWindows(cfg,split)
    return LegacyWindows(cfg,split)
