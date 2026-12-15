"""Deterministic task/channel curriculum and independent gradient budgets."""
from __future__ import annotations
import numpy as np
import torch


def channel_schedule(cfg,epoch):
    t=cfg['training'];clean=t.get('clean-warmup-epochs',0);ramp=t.get('channel-ramp-epochs',0)
    if cfg.get('_channel_clean_only',False):return False,t['snr-max'],t['snr-max']
    if cfg.get('_channel_training',False):return True,t['snr-min'],t['snr-max']
    if epoch<=clean:return False,t['snr-max'],t['snr-max']
    fraction=min(1.,(epoch-clean)/max(ramp,1))
    return True,t['snr-max']-(t['snr-max']-t['snr-min'])*fraction,t['snr-max']


def source_scale(cfg,epoch):
    t=cfg['training'];start=t.get('source-warmup-epochs',0);ramp=t.get('source-ramp-epochs',0)
    return float(np.clip((epoch-start)/max(1,ramp),0,1))


def full_training_epoch(cfg):
    t=cfg['training']
    return max(t.get('clean-warmup-epochs',0)+t.get('channel-ramp-epochs',0),
        t.get('single-source-epochs',0)+1,t.get('source-warmup-epochs',0)+t.get('source-ramp-epochs',0),
        t['risk-warmup-epochs']+1)


def clip_gradients(model,limit=1.):
    risk=[];task=[]
    for name,p in model.named_parameters():
        (risk if name.startswith(('map_risk.','source_risk.')) else task).append(p)
    return torch.nn.utils.clip_grad_norm_(task,limit),torch.nn.utils.clip_grad_norm_(risk,limit)


def forward_batch(model,batch,snr,noise=True):
    if getattr(model,'_clean_only',False):noise=False
    extra={'history_mask':batch['history_mask']} if 'history_mask' in batch else {}
    if 'reference_rss' not in batch:return model(batch['rss'],batch['positions'],batch['heights'],snr,noise=noise,**extra)
    code,_=model.receive(batch['rss'],snr,noise=noise)
    # Expected RSS comes from a previous causal rollout, never current truth.
    # Re-encode it in the current semantic coordinate system, without treating
    # the reference as an extra observed packet or updating it from the target.
    with torch.no_grad():
        reference=(batch['reference_codes'] if 'reference_codes' in batch
                   else model.receive(batch['reference_rss'],snr,noise=False)[0])
    real=batch['real_packets'].bool();code=torch.where(real[...,None],code,reference)
    if (getattr(model,'cfg',{}).get('model',{}).get('semantic-interface')=='task_features_jscc_v1'
            and model.training and model.uses_alignment()):
        extra['teacher_rss']=torch.where(real[...,None],batch['rss'],batch['reference_rss'])
    return model.predict_received(code,batch['positions'],batch['heights'],real,**extra)
