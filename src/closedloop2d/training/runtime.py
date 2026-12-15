"""Atomic training snapshots, deterministic batch cursors and CUDA batch probes."""
from __future__ import annotations

import copy
import gc
import random
import signal
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Sampler


def rng_state():
    return {'python':random.getstate(),'numpy':np.random.get_state(),
            'torch':torch.get_rng_state(),
            'cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state):
    random.setstate(state['python']);np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if state['cuda'] is not None and torch.cuda.is_available():
        if len(state['cuda'])!=torch.cuda.device_count():
            raise ValueError('CUDA device count changed; exact RNG continuation requires the same visible devices')
        torch.cuda.set_rng_state_all(state['cuda'])


def atomic_torch_save(value,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    torch.save(value,temporary)
    temporary.replace(path)


def initial_snapshot_can_restart(payload,identity):
    """Code-only updates may restart a snapshot that never completed a batch.

    Never relax data/protocol matching or discard a trained optimizer/history.
    """
    if payload.get('training_snapshot_version')!=1:return False
    old=payload.get('identity',{})
    if old.get('code')==identity.get('code'):return False
    if {k:v for k,v in old.items() if k!='code'}!={k:v for k,v in identity.items() if k!='code'}:return False
    cursor=payload.get('cursor',{})
    if (cursor.get('epoch'),cursor.get('phase'),cursor.get('count'))!=(1,'train',0):return False
    if payload.get('history') or payload.get('stale',0) or payload.get('early_stopped'):return False
    for name in ('optimizer','risk_optimizer'):
        if (payload.get(name) or {}).get('state'):return False
    return True


class CursorSampler(Sampler):
    """Permutation is independent of dropout, workers, and loader prefetch.

    Cursor counts consumed samples, never samples dispatched to workers.
    Constructing a resumed loader does not reread discarded observations.
    """
    def __init__(self,size,seed,shuffle=True,offset=0,stop=None):
        self.size=size;self.seed=seed;self.shuffle=shuffle;self.offset=offset
        self.stop=size if stop is None else min(size,stop)
        if not 0<=offset<=self.stop:raise ValueError('invalid sample cursor')

    def __len__(self):return self.stop-self.offset

    def __iter__(self):
        if not self.shuffle:return iter(range(self.offset,self.stop))
        order=torch.randperm(self.size,generator=torch.Generator().manual_seed(self.seed))
        return iter(order[self.offset:self.stop].tolist())


class StopRequest:
    """SIGINT/SIGTERM request a stop after the current complete batch."""
    def __init__(self):self.requested=False;self.previous={}

    def install(self):
        for name in ('SIGINT','SIGTERM'):
            sig=getattr(signal,name,None)
            if sig is not None:
                self.previous[sig]=signal.getsignal(sig)
                signal.signal(sig,self._request)

    def _request(self,signum,frame):
        self.requested=True

    def close(self):
        for sig,handler in self.previous.items():signal.signal(sig,handler)


def search_batch_size(probe,maximum):
    """Largest integer accepted by a monotonic memory test, bounded by maximum."""
    if maximum<1:raise ValueError('maximum batch must be positive')
    good=0;bad=maximum+1;candidate=1;trials=[]
    while True:
        accepted,detail=probe(candidate)
        trials.append({'batch_size':candidate,'accepted':bool(accepted),**detail})
        if accepted:good=candidate
        else:bad=candidate
        if good==maximum or bad-good<=1:break
        candidate=min(maximum,candidate*2) if bad==maximum+1 else (good+bad)//2
    if good==0:raise RuntimeError('GPU cannot fit even batch_size=1 with the configured memory reserve')
    return good,trials


def cuda_batch_size(model,optimizers,make_batch,step,device,maximum=256,memory_fraction=.85):
    """Measure real train steps, including lazy Adam states; leave training untouched.

    Two steps catch the persistent optimizer-state plus activation overlap.
    Peak allocator memory must fit the initial free-memory budget with reserve.
    CPU snapshots avoid retaining another copy of the model on the GPU.
    """
    if not 0<memory_fraction<1:raise ValueError('memory_fraction must be in (0,1)')
    initial_model={key:value.detach().cpu().clone() for key,value in model.state_dict().items()}
    initial_optimizers=[copy.deepcopy(opt.state_dict()) for opt in optimizers]
    initial_rng=rng_state();modes={module:module.training for module in model.modules()}
    torch.cuda.empty_cache();free,total=torch.cuda.mem_get_info(device)
    baseline=torch.cuda.memory_allocated(device);budget=baseline+free*memory_fraction
    def reset():
        for opt,state in zip(optimizers,initial_optimizers):
            opt.zero_grad(set_to_none=True);opt.load_state_dict(copy.deepcopy(state))
        model.load_state_dict(initial_model)
        restore_rng(initial_rng)
        for module,training in modes.items():module.training=training
        gc.collect();torch.cuda.empty_cache()
    def probe(size):
        reset();batch=None;oom=False
        torch.cuda.reset_peak_memory_stats(device)
        try:
            batch=make_batch(size)
            for _ in range(2):step(batch)
            torch.cuda.synchronize(device)
        except torch.OutOfMemoryError:
            oom=True
        finally:
            batch=None
            for opt in optimizers:opt.zero_grad(set_to_none=True)
            gc.collect()
        peak=torch.cuda.max_memory_allocated(device)
        reserved=torch.cuda.max_memory_reserved(device)
        accepted=not oom and max(peak,reserved)<=budget
        detail={'peak_allocated_mib':peak/2**20,'peak_reserved_mib':reserved/2**20,'oom':oom}
        print(f'[auto-batch] batch={size} allocated={peak/2**20:.0f}MiB reserved={reserved/2**20:.0f}MiB budget={budget/2**20:.0f}MiB accepted={accepted}',flush=True)
        return accepted,detail
    try:
        selected,trials=search_batch_size(probe,maximum)
    finally:reset()
    return selected,{'device':str(device),'gpu':torch.cuda.get_device_name(device),
        'free_mib':free/2**20,'total_mib':total/2**20,'memory_fraction':memory_fraction,
        'maximum_tested_batch':maximum,'selected_batch_size':selected,'trials':trials}
