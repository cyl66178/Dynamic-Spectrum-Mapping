"""Append-stable, spatially balanced trajectories for fixed-count RT clips."""
from __future__ import annotations

from dataclasses import replace
import numpy as np

SPLITS=('train','validation','test')
# Every thirty clips add 8/1/1 sequences per source count. Interleave held-out
# examples early so training on a partially generated corpus is possible.
SPLIT_CYCLE=('train','validation','train','test','train','train','train','train','train','train')


def sequence_spec(index,seed,source_counts=(1,2,3)):
    return {'sequence_index':int(index),'source_count':int(source_counts[index%len(source_counts)]),
        'split':SPLIT_CYCLE[(index//len(source_counts))%10],'trajectory_seed':int(seed+100_003*(index+1)),
        'cache':f'sequence_{index:04d}/training_sequence.npz'}


def occupancy(positions,cfg):
    x=np.clip((positions[...,0]/cfg.grid_spacing_m).astype(int),0,cfg.nx-1)
    y=np.clip((positions[...,1]/cfg.grid_spacing_m).astype(int),0,cfg.ny-1)
    return np.bincount((y*cfg.nx+x).ravel(),minlength=cfg.nx*cfg.ny).reshape(cfg.ny,cfg.nx)


def build_motion_corpus(cfg,buildings):
    """Same prefix for any target count; train/validation/test balance separately.

    Candidate selection uses only geometric visits, never RT maps or errors.
    Each source-count/split maintains its own coverage history.
    """
    from .rt_dynamic import sample_source_states,_segment_clear
    x=(np.arange(cfg.nx)+.5)*cfg.grid_spacing_m
    y=(np.arange(cfg.ny)+.5)*cfg.grid_spacing_m
    xx,yy=np.meshgrid(x,y)
    free=np.ones((cfg.ny,cfg.nx),bool)
    for box in buildings:
        free&=~((xx>=box.xmin-.05)&(xx<=box.xmax+.05)&(yy>=box.ymin-.05)&(yy<=box.ymax+.05))
    cells=np.argwhere(free)
    if not len(cells):raise ValueError('no free ground cells for source initialization')
    bins=cfg.coverage_bins
    coarse_y=np.minimum(cells[:,0]*bins//cfg.ny,bins-1)
    coarse_x=np.minimum(cells[:,1]*bins//cfg.nx,bins-1)
    labels=coarse_y*bins+coarse_x
    areas=np.bincount(labels,minlength=bins*bins)
    counts={(n,s):np.zeros_like(free,dtype=np.int64) for n in (1,2,3) for s in SPLITS}
    specs=[];all_states=[];sequence_configs=[]
    for index in range(cfg.num_sequences):
        spec=sequence_spec(index,cfg.seed,cfg.source_counts);n=spec['source_count']
        powers=tuple((cfg.tx_power_dbm or (14.,)*cfg.num_sources)[:n])
        local=replace(cfg,sequence_mode='legacy',num_sources=n,tx_power_dbm=powers,source_event_enabled=False,
            source_speed_switch_enabled=True,source_off_frame=None,source_birth_frame=None,source_event_slot=None)
        rng=np.random.default_rng(spec['trajectory_seed'])
        visits=counts[n,spec['split']]
        coarse=np.zeros(bins*bins,dtype=float)
        np.add.at(coarse,labels,visits[cells[:,0],cells[:,1]])
        density=np.divide(coarse,areas,out=np.full_like(coarse,np.inf),where=areas>0)
        candidates=[];scores=[]
        for _ in range(cfg.coverage_candidates):
            starts=[];local_density=density.copy()
            for k in range(n):
                valid_bins=np.flatnonzero(areas>0)
                low=valid_bins[local_density[valid_bins]<=np.quantile(local_density[valid_bins],.25)]
                chosen=int(rng.choice(low));eligible=cells[labels==chosen]
                # Mix broad, nearby and unconstrained multi-source layouts.
                layout=(index//len(cfg.source_counts))%3
                if k and layout==1:
                    distance=np.linalg.norm((cells[:,[1,0]]+.5)*cfg.grid_spacing_m-starts[0][:2],axis=1)
                    nearby=cells[(distance>=4.*cfg.grid_spacing_m)&(distance<=24.*cfg.grid_spacing_m)]
                    if len(nearby):eligible=nearby
                elif k and layout==0:
                    distance=np.min(np.linalg.norm((eligible[:,None,[1,0]]+.5)*cfg.grid_spacing_m-
                        np.array(starts)[None,:,:2],axis=-1),axis=1)
                    spread=eligible[distance>=cfg.world_size_m*.2]
                    if len(spread):eligible=spread
                cell=eligible[int(rng.integers(len(eligible)))]
                point=np.array([(cell[1]+.5)*cfg.grid_spacing_m,(cell[0]+.5)*cfg.grid_spacing_m,cfg.tx_height_m])
                if not _segment_clear(point,point,buildings):raise ValueError('invalid source initialization')
                starts.append(point);local_density[chosen]+=1.
            state=sample_source_states(local,buildings,rng,initial_positions=np.array(starts))
            used=occupancy(state.positions,local)
            # Reward rare cells and avoid repeatedly traversing a few cells.
            score=float((np.minimum(used,1)/(1.+visits)).sum()+.02*(used/(1.+visits)).sum())
            candidates.append(state);scores.append(score)
        chosen=candidates[int(np.argmax(scores))]
        visits+=occupancy(chosen.positions,local)
        specs.append(spec);all_states.append(chosen);sequence_configs.append(local)
        if index%10==0 or index==cfg.num_sequences-1:
            print(f'[trajectories] planned {index+1}/{cfg.num_sequences}; fixed sources={n}; split={spec["split"]}',flush=True)
    return specs,sequence_configs,all_states,free


def write_corpus_report(root,cfg,specs,states,free,completed):
    """Publish planned membership and actual completed ground-source coverage."""
    from .rt_dynamic import _atomic_json
    complete=set(completed)
    visits=np.zeros((cfg.ny,cfg.nx),np.int64)
    planned=np.zeros_like(visits)
    splits={s:[] for s in SPLITS}
    counts={s:{str(n):0 for n in (1,2,3)} for s in SPLITS}
    for i,spec in enumerate(specs):
        used=occupancy(states[i].positions,cfg)
        planned+=used
        if i not in complete:continue
        visits+=used
        splits[spec['split']].append(spec['sequence_index'])
        counts[spec['split']][str(spec['source_count'])]+=1
    _atomic_json(root/'corpus_manifest.json',dict(format='balanced_motion_v1',split_ratio=[.8,.1,.1],
        sequences=[dict(s,complete=i in complete) for i,s in enumerate(specs)],completed_splits=splits,
        source_counts=list(cfg.source_counts),
        note=f'Membership is append-stable. Each {10*len(cfg.source_counts)}-sequence block adds 8/1/1 per selected source count.'))
    _atomic_json(root/'coverage_summary.json',dict(completed_sequences=len(complete),
        target_sequences=cfg.num_sequences,completed_counts=counts,free_ground_cells=int(free.sum()),
        visited_free_ground_cells=int(((visits>0)&free).sum()),
        visited_free_ground_fraction=float(((visits>0)&free).sum()/free.sum()),
        planned_visited_free_ground_fraction=float(((planned>0)&free).sum()/free.sum()),
        note='Source-position cell visits on the ground; not RSS/observation coverage.'))
    temp=root/'source_coverage.tmp.npz'
    np.savez_compressed(temp,completed_source_visits=visits,planned_source_visits=planned,free_ground_mask=free)
    temp.replace(root/'source_coverage.npz')
