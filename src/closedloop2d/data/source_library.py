"""Append-only single-source RT tracks in one fixed irregular building scene."""
from __future__ import annotations
from dataclasses import asdict,replace
import heapq
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
from .rt_dynamic import (RTExperimentConfig,sample_preview_buildings,write_scene_xml,
    validate_ply_meshes,_trace_reused_map,_segment_clear)
from ..protocol import jsonable
from .motion_corpus import SPLIT_CYCLE

LIBRARY_VERSION='single_source_routes_v1'


def save_json(path,value):
    """Progress markers must never be left half-written after interruption."""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(jsonable(value),indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    temporary.replace(path)


def fingerprint(cfg):
    d={k:v for k,v in cfg['data'].items() if k not in ['sequences','source-counts','device','auto-batch',
        'receiver-batch-size','gpu-memory-fraction','visualize-sequences','visualize-frame-stride','truth-storage','preview-count']}
    # Mixed scenes reuse exactly the same single-source RT assets. Composition
    # changes the learning corpus, never the physical single-source library.
    if d.get('source-motion')=='fixed_cardinal_road_mix_v1':d['source-motion']='fixed_cardinal_road_v1'
    return hashlib.sha256(json.dumps(dict(version=LIBRARY_VERSION,data=d),sort_keys=True).encode()).hexdigest()


def ground_grid(buildings,n,spacing):
    axis=(np.arange(n)+.5)*spacing;yy,xx=np.meshgrid(axis,axis,indexing='ij');free=np.ones((n,n),bool)
    heights=np.zeros((n,n),np.float32)
    for b in buildings:
        foot=(xx>=b.xmin)&(xx<=b.xmax)&(yy>=b.ymin)&(yy<=b.ymax)
        heights[foot]=np.maximum(heights[foot],b.height)
        free&=~((xx>=b.xmin-spacing/2)&(xx<=b.xmax+spacing/2)&(yy>=b.ymin-spacing/2)&(yy<=b.ymax+spacing/2))
    return free,heights


def shortest_route(free,start,goal):
    start=tuple(start);goal=tuple(goal);queue=[(0,0,start)];distance={start:0};parents={}
    while queue:
        _,cost,p=heapq.heappop(queue)
        if cost!=distance[p]:continue
        if p==goal:
            route=[p]
            while route[-1]!=start:route.append(parents[route[-1]])
            return np.array(route[::-1])
        for dy,dx in ((0,1),(1,0),(0,-1),(-1,0)):
            q=(p[0]+dy,p[1]+dx)
            if not (0<=q[0]<free.shape[0] and 0<=q[1]<free.shape[1] and free[q]):continue
            if cost+1<distance.get(q,float('inf')):
                distance[q]=cost+1;parents[q]=p
                heapq.heappush(queue,(cost+1+abs(q[0]-goal[0])+abs(q[1]-goal[1]),cost+1,q))
    raise ValueError('Ground route endpoints are disconnected')


def route_states(cfg,buildings,index):
    """Deterministic precomputed waypoint route, constant speed; no random future events."""
    d=cfg['data'];rng=np.random.default_rng(d['seed']+100003*(index+1));spacing=d['grid-spacing-m']
    if d.get('source-motion')=='fixed_cardinal_road_v1':
        from .fixed_road import load_road,walk
        _,_,adjacent=load_road(cfg)
        return walk(cfg,index,adjacent)
    free,_=ground_grid(buildings,d['nx'],spacing);cells=np.argwhere(free)
    # Stratified starts cover the map instead of spending a long clip near one corner.
    tile=index%16;target=np.array([tile//4+.5,tile%4+.5])*d['nx']/4
    near=cells[np.argsort(np.square(cells-target).sum(1))[:max(1,len(cells)//40)]]
    point=near[rng.integers(len(near))];route=[point]
    speed=float(d['source-speeds-mps'][index%len(d['source-speeds-mps'])]);needed=speed*(d['frames']-1)
    length=0.;attempts=0
    while length<needed+spacing:
        attempts+=1
        if attempts>1000:raise ValueError('Cannot build continuous ground route')
        goal=cells[rng.integers(len(cells))]
        if np.linalg.norm(goal-route[-1])<d['nx']/4:continue
        try:leg=shortest_route(free,route[-1],goal)
        except ValueError:continue
        if len(leg)<2:continue
        route.extend(leg[1:]);length+=(len(leg)-1)*spacing
    route=np.asarray(route);distance=np.arange(len(route))*spacing;times=np.arange(d['frames'],dtype=float)
    positions=np.zeros((d['frames'],3),np.float32)
    for axis in range(2):positions[:,axis]=np.interp(times*speed,distance,(route[:,1-axis]+.5)*spacing)
    # Every route segment is axis-aligned and conservatively clear of buildings.
    for a,b in zip(route[:-1],route[1:]):
        if not _segment_clear(np.r_[(a[::-1]+.5)*spacing,0.],np.r_[(b[::-1]+.5)*spacing,0.],buildings):
            raise ValueError('Unsafe source route segment')
    return positions,route,speed


def generate_library(cfg,trajectory_only=False):
    if cfg['data'].get('truth-storage')=='road_position_atlas_v1':
        from .road_atlas import generate_atlas
        return generate_atlas(cfg,trajectory_only)
    from .rt_device import configure_rt_device
    from .rt_dynamic import tune_receiver_batch
    d=cfg['data'];root=Path(cfg['paths']['data']);root.mkdir(parents=True,exist_ok=True)
    key=fingerprint(cfg);meta=root/'library.json'
    previous_info=json.loads(meta.read_text(encoding='utf-8')) if meta.exists() else {}
    if previous_info and previous_info['fingerprint']!=key:
        raise ValueError('Single-source library geometry/route protocol changed; use a new data directory')
    if d.get('source-motion')=='fixed_cardinal_road_v1':
        from .fixed_road import load_road
        graph,buildings,_=load_road(cfg)
        save_json(root/'road_network.json',graph)
    else:buildings=sample_preview_buildings(d['seed'],d['nx']*d['grid-spacing-m'],d['buildings'])
    _,heights=ground_grid(buildings,d['nx'],d['grid-spacing-m'])
    np.save(root/'building_height_m.npy',heights)
    info=dict(previous_info,version=LIBRARY_VERSION,fingerprint=key,buildings=[asdict(b) for b in buildings],
              receiver_height_m=d['receiver-height-m'],frame_interval_s=1.,
              aggregation='unclipped single-source dBm -> linear mW sum -> -120 dBm floor',target_tracks=d['sequences'])
    save_json(meta,info);pending=[]
    for i in range(d['sequences']):
        folder=root/f'track_{i:04d}';folder.mkdir(exist_ok=True)
        positions,route,speeds=route_states(cfg,buildings,i)
        position_file=folder/'positions.npy'
        if position_file.exists():
            if not np.array_equal(np.load(position_file),positions):raise ValueError(f'Saved source motion differs: {folder}')
        else:np.save(position_file,positions)
        save_json(folder/'route.json',dict(index=i,split=SPLIT_CYCLE[i%10],
            speed_mps=(speeds.tolist() if np.asarray(speeds).ndim else float(speeds)),route_yx=route))
        progress=folder/'progress.json'
        state=json.loads(progress.read_text(encoding='utf-8')) if progress.exists() else {'completed_frames':0}
        if state.get('fingerprint',key)!=key:raise ValueError(f'Incompatible track checkpoint {folder}')
        if not 0<=state['completed_frames']<=d['frames']:raise ValueError(f'Invalid generation progress: {folder}')
        if state['completed_frames']:
            file=folder/'single_dbm.npy'
            if not file.exists():raise ValueError(f'Progress exists but RT data is missing: {file}')
            existing=np.load(file,mmap_mode='r')
            if existing.shape!=(d['frames'],d['ny'],d['nx']):raise ValueError(f'Track shape mismatch: {file}')
            del existing
        if state['completed_frames']==d['frames']:
            with file.open('rb') as stream:checksum=hashlib.file_digest(stream,'sha256').hexdigest()
            complete=folder/'complete.json'
            if complete.exists():
                if json.loads(complete.read_text(encoding='utf-8'))['sha256']!=checksum:
                    raise ValueError(f'Completed RT data checksum mismatch: {file}')
            else:
                save_json(complete,dict(fingerprint=key,frames=d['frames'],sha256=checksum,split=SPLIT_CYCLE[i%10]))
            continue
        pending.append((folder,positions,state['completed_frames']))
    print(f'[library] completed={d["sequences"]-len(pending)}/{d["sequences"]}; frames/track={d["frames"]}; one fixed scene',flush=True)
    if trajectory_only or not pending:return root
    backend=configure_rt_device(d['device']);info['device']=backend;save_json(meta,info)
    from sionna.rt import load_scene,PlanarArray,PathSolver
    scene_dir=root/'scene';xml=write_scene_xml(scene_dir,buildings,d['nx']*d['grid-spacing-m']);validate_ply_meshes(scene_dir)
    previous=Path.cwd()
    try:os.chdir(scene_dir);scene=load_scene(xml.name)
    finally:os.chdir(previous)
    scene.frequency=d['frequency-hz'];scene.tx_array=PlanarArray(num_rows=1,num_cols=1,pattern='iso',polarization='V')
    scene.rx_array=PlanarArray(num_rows=1,num_cols=1,pattern='iso',polarization='V');solver=PathSolver(deterministic=True)
    axis=(np.arange(d['nx'],dtype=np.float32)+.5)*d['grid-spacing-m'];xx,yy=np.meshgrid(axis,axis)
    receivers=np.column_stack([xx.ravel(),yy.ravel(),np.full(xx.size,d['receiver-height-m'],np.float32)])
    rt=RTExperimentConfig(nx=d['nx'],ny=d['ny'],grid_spacing_m=d['grid-spacing-m'],receiver_height_m=d['receiver-height-m'],
        frequency_hz=d['frequency-hz'],tx_height_m=0.,
        num_samples=d['num-samples'],max_depth=d['max-depth'],receiver_batch_size=d['receiver-batch-size'],
        auto_batch=d['auto-batch'],gpu_memory_fraction=d['gpu-memory-fraction'])
    rt,batch=tune_receiver_batch(scene,solver,pending[0][1][pending[0][2]:pending[0][2]+1],[d['tx-power-dbm']],receivers,rt)
    info['batch_tuning']=batch;save_json(meta,info)
    for folder,positions,start in pending:
        file=folder/'single_dbm.npy'
        maps=np.lib.format.open_memmap(file,mode='r+' if file.exists() else 'w+',dtype=np.float32,shape=(d['frames'],d['ny'],d['nx']))
        if maps.shape!=(d['frames'],d['ny'],d['nx']):raise ValueError('Track shape mismatch')
        if start and not np.isfinite(maps[:start]).all():raise ValueError('Nonfinite completed track frames')
        for t in range(start,d['frames']):
            began=time.perf_counter();stats={}
            values=_trace_reused_map(scene,solver,positions[t:t+1],[d['tx-power-dbm']],receivers,rt,runtime_stats=stats)
            if not np.isfinite(values).all():raise ValueError('Nonfinite RT output')
            maps[t]=values.reshape(d['ny'],d['nx']);maps.flush()
            rt=replace(rt,receiver_batch_size=stats.get('effective_batch_size',rt.receiver_batch_size))
            save_json(folder/'progress.json',dict(fingerprint=key,completed_frames=t+1,total_frames=d['frames']))
            print(f'[library] {folder.name} frame={t+1}/{d["frames"]} RT={time.perf_counter()-began:.2f}s',flush=True)
        del maps
        with file.open('rb') as f:checksum=hashlib.file_digest(f,'sha256').hexdigest()
        save_json(folder/'complete.json',dict(fingerprint=key,frames=d['frames'],sha256=checksum,split=json.loads((folder/'route.json').read_text())['split']))
    return root
