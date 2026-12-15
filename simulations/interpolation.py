"""Ordinary Kriging, fit on current samples; future baseline is persistence."""
from __future__ import annotations
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.spatial.distance import cdist


class KrigingReceiver:
    """Causal fixed-path baseline: current received RSS, then persistence.

    The interface matches a frozen mapping model so comparison flights share
    identical sampling, channel and safety code. No truth enters inference.
    """
    def __init__(self,cfg,parameters,scale,device,chunk=1024):
        import torch
        from .models import Channel
        self.cfg=cfg;self.parameters=parameters;self.device=device;self.chunk=chunk
        self.scale=scale;self.radio=Channel(scale)

    def encode(self,rss):return rss-.5

    def predict_received(self,codes,positions,heights,flags):
        import torch
        from closedloop2d.e2e.timing import horizons
        nh=len(horizons(self.cfg))
        d=self.cfg['data'];span=self.cfg['observations']['db-max']+120.
        values=(codes[0,-1].detach().cpu().numpy()*self.scale+.5)*span-120.
        yx=np.rint(positions[0,-1].detach().cpu().numpy()*[d['ny']-1,d['nx']-1]).astype(int)
        current=kriging(values,yx,(d['ny'],d['nx']),d['grid-spacing-m'],
                        self.parameters['length'],self.parameters['nugget'],self.chunk)
        current=np.clip(current,-120,self.cfg['observations']['db-max'])
        maps=torch.tensor(np.repeat(((current+120)/span)[None],nh,axis=0)[None],device=self.device)
        return dict(maps=maps,map_risk_db2=torch.zeros_like(maps),
            source_xy=torch.zeros((1,nh,3,2),device=self.device),
            existence_logits=torch.full((1,nh,3),-20.,device=self.device),
            source_risk_m2=torch.zeros((1,nh,3),device=self.device),
            source_risk_map_m2=torch.zeros_like(maps))


def kriging(rss,yx,shape,spacing,length,nugget,chunk=1024):
    points,index=np.unique(yx.reshape(-1,2),axis=0,return_inverse=True)
    counts=np.bincount(index);values=np.bincount(index,weights=rss.reshape(-1))/counts
    distance=cdist(points*spacing,points*spacing)
    covariance=np.exp(-distance/length)+np.eye(len(points))*nugget
    factor=cho_factor(covariance,check_finite=False)
    ones=cho_solve(factor,np.ones(len(points)),check_finite=False)
    mu=float(ones@values/ones.sum())
    weights=cho_solve(factor,values-mu,check_finite=False)
    queries=np.stack(np.mgrid[:shape[0],:shape[1]],-1).reshape(-1,2)*spacing
    result=np.empty(len(queries),np.float32)
    for begin in range(0,len(queries),chunk):
        result[begin:begin+chunk]=mu+np.exp(-cdist(queries[begin:begin+chunk],points*spacing)/length)@weights
    return result.reshape(shape)


def tune(data,cfg,sim,folder):
    """Only validation truth selects covariance parameters. Test truth is never fit."""
    from .common import cached_result,store_result,sample_indices,dataset_signature
    context={'validation':dataset_signature(cfg,'validation'),'kriging':sim['kriging']}
    path=folder/'kriging_parameters.json';saved=cached_result(path,context)
    if saved:return saved['parameters']
    ids=sample_indices(data,sim['kriging']['validation-windows'],1)
    trials=[];d=cfg['data'];o=cfg['observations'];span=o['db-max']+120
    for length in sim['kriging']['length-scales-m']:
        for nugget in sim['kriging']['nuggets']:
            losses=[]
            for index in ids:
                batch=data[index];rss=batch['rss'][-1].numpy()*span-120
                yx=np.rint(batch['positions'][-1].numpy()*[d['ny']-1,d['nx']-1]).astype(int)
                pred=kriging(rss,yx,(d['ny'],d['nx']),d['grid-spacing-m'],length,nugget,sim['kriging']['query-chunk'])
                gt=batch['target'][0].numpy()*span-120;valid=batch['valid'][0].numpy()>0
                losses.append(float(np.mean((pred[valid]-gt[valid])**2)))
            trials.append({'length':length,'nugget':nugget,'validation_mse_db2':float(np.mean(losses))})
    best=min(trials,key=lambda r:r['validation_mse_db2'])
    store_result(path,context,parameters=best,trials=trials)
    return best
