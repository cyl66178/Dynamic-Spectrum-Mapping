"""Immutable shared cardinal road geometry and independent continuous walks."""
import hashlib
import json
from pathlib import Path
import numpy as np
from .rt_dynamic import BuildingBox,_segment_clear

ROOT=Path(__file__).resolve().parents[3]


def load_road(cfg):
    d=cfg['data'];path=Path(d['road-network-file'])
    if not path.is_absolute():path=ROOT/path
    if not path.resolve().is_relative_to(ROOT):raise ValueError('Road asset must stay inside project')
    content=path.read_bytes()
    if hashlib.sha256(content).hexdigest()!=d['road-network-sha256']:
        raise ValueError('Road asset changed: use a new data/run directory and update the configured checksum')
    graph=json.loads(content);spacing=d['grid-spacing-m']
    if (graph['nx'],graph['ny'],graph['grid_spacing_m'])!=(d['nx'],d['ny'],spacing):
        raise ValueError('Road grid does not match data geometry')
    buildings=[BuildingBox(**b) for b in graph['buildings']]
    if len(buildings)!=d['buildings']:raise ValueError('Road scene building count mismatch')
    adjacent={}
    for pair in graph['edges_yx']:
        p,q=map(tuple,pair)
        if sum(abs(a-b) for a,b in zip(p,q))!=1:raise ValueError('Road requires cardinal unit edges')
        for node in (p,q):
            if not (0<=node[0]<d['ny'] and 0<=node[1]<d['nx']):raise ValueError('Road leaves scene')
        a=np.r_[(np.array(p)[::-1]+.5)*spacing,0.]
        b=np.r_[(np.array(q)[::-1]+.5)*spacing,0.]
        if not _segment_clear(a,b,buildings):raise ValueError('Road intersects a building')
        adjacent.setdefault(p,set()).add(q);adjacent.setdefault(q,set()).add(p)
    if not adjacent:raise ValueError('Empty road')
    reached=set();todo=[next(iter(adjacent))]
    while todo:
        p=todo.pop()
        if p in reached:continue
        reached.add(p);todo.extend(adjacent[p]-reached)
    if len(reached)!=len(adjacent):raise ValueError('Disconnected road')
    return graph,buildings,{p:sorted(ns) for p,ns in adjacent.items()}


def walk(cfg,index,adjacent):
    d=cfg['data'];spacing=d['grid-spacing-m'];rng=np.random.default_rng(d['seed']+100003*(index+1))
    # Low-discrepancy starts distribute short sequences over the whole graph,
    # while appending more tracks never changes previously generated tracks.
    nodes=sorted(adjacent)
    fraction=((index+.5)*.6180339887498949)%1
    current=nodes[min(int(fraction*len(nodes)),len(nodes)-1)]
    target=adjacent[current][rng.integers(len(adjacent[current]))]
    route=[current,target];remaining=spacing
    positions=np.zeros((d['frames'],3),np.float32)
    positions[0,:2]=(np.array(current)[::-1]+.5)*spacing
    speeds=[];choices=list(map(float,d['source-speeds-mps']));speed=None
    for frame in range(1,d['frames']):
        if (frame-1)%d['speed-switch-frames']==0:
            options=[s for s in choices if s!=speed] or choices
            speed=float(rng.choice(options))
        speeds.append(speed);travel=speed*d['truth-interval-s']
        while travel>=remaining-1e-9:
            travel=max(0.,travel-remaining);previous,current=current,target
            options=[q for q in adjacent[current] if q!=previous] or [previous]
            target=options[rng.integers(len(options))]
            route.append(target);remaining=spacing
        remaining-=travel
        cell=np.array(current)+(np.array(target)-current)*(1-remaining/spacing)
        positions[frame,:2]=(cell[::-1]+.5)*spacing
    return positions,np.asarray(route),np.asarray(speeds)
