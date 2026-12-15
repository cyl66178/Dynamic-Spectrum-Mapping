"""Shared radio/losses and model factory.

Raw v6 rasterizes RSS before Transformer/ConvGRU. Task JSCC v1 decodes spatial
features into the same pretrained backbone; the RSS codec remains compatible.
Both risk branches detach task features.
"""
from __future__ import annotations
import itertools
import math
import torch
from torch import nn
import torch.nn.functional as F


class Radio(nn.Module):
    """One flat complex Rayleigh coefficient per packet, known receiver CSI.

    LMMSE reception avoids singular zero-forcing in deep fades. 20 real
    coordinates use 10 complex channel uses. No digital bit claim is made.
    """
    def forward(self,code,snr_db,noise=True):
        pair=code.reshape(*code.shape[:-1],-1,2)
        x=torch.complex(pair[...,0],pair[...,1])
        x=x/torch.sqrt(x.abs().square().mean(-1,keepdim=True).clamp_min(1e-8))
        if not noise:return torch.view_as_real(x).flatten(-2),torch.ones_like(code[...,:1])
        sigma2=10.**(-float(snr_db)/10.)
        h=torch.complex(torch.randn_like(x.real[...,:1]),torch.randn_like(x.real[...,:1]))/math.sqrt(2.)
        w=torch.complex(torch.randn_like(x.real),torch.randn_like(x.real))*math.sqrt(sigma2/2.)
        y=h*x+w
        received=h.conj()*y/(h.abs().square()+sigma2)
        quality=h.abs().square()/(h.abs().square()+sigma2)
        return torch.view_as_real(received).flatten(-2),quality


def causal_age(positions,real_packets,h,w,horizon=None):
    """Last actual sampling time, capped at T decisions; predictions never reset age."""
    b,t,u,s,_=positions.shape
    yy=(positions[...,0]*(h-1)).round().long().clamp(0,h-1)
    xx=(positions[...,1]*(w-1)).round().long().clamp(0,w-1)
    index=(yy*w+xx).reshape(b,t,u*s)
    scale=float(horizon or t)
    last=positions.new_full((b,h*w),-scale);result=[]
    for j in range(t):
        stamps=(j+(torch.arange(s,device=positions.device,dtype=positions.dtype)+1)/s)[None,None].expand(b,u,s)
        stamps=stamps.masked_fill(~real_packets[:,j,:,None],-scale)
        update=positions.new_full((b,h*w),-scale)
        update.scatter_reduce_(1,index[:,j],stamps.reshape(b,u*s),reduce='amax',include_self=True)
        last=torch.maximum(last,update)
        result.append(((j+1-last)/scale).clamp(0,1).reshape(b,h,w))
    return torch.stack(result,1)


def MappingModel(cfg):
    """Ordered semantic decoding with spatial/history and forecast recurrence."""
    if (cfg['model'].get('architecture')=='rss_transformer_convgru_v6' and
        cfg['model'].get('receiver-input')=='semantic' and
        cfg['model'].get('semantic-interface')=='task_features_jscc_v1'):
        from .task_jscc import TaskJSCCMappingModel
        return TaskJSCCMappingModel(cfg)
    if cfg['model'].get('architecture')=='rss_transformer_convgru_v6':
        from .rss_memory import RSSMatrixTransformerGRU
        return RSSMatrixTransformerGRU(cfg)
    if cfg['model'].get('architecture')=='ordered_spatial_temporal_gru_v5_memory':
        from .memory import AgeMemoryGRU
        return AgeMemoryGRU(cfg)
    if cfg['model'].get('architecture') not in ['ordered_spatial_temporal_gru_v3','ordered_spatial_temporal_gru_v4']:
        raise ValueError('Unsupported mapping architecture')
    from .attention_gru import PositionAttentionGRU
    return PositionAttentionGRU(cfg)


PERMUTATIONS=list(itertools.permutations(range(3)))


def task_loss(out,batch,cfg,epoch=1):
    """One assignment for an entire six-frame source trajectory; no identity flips."""
    pred=out['maps'];target=batch['target'];valid=batch['valid'];span=cfg['observations']['db-max']+120.
    errors=(pred-target).square()
    per_horizon=(errors*valid).sum((0,2,3))/valid.sum((0,2,3)).clamp_min(1)
    # Give present reconstruction and the complete future trajectory equal weight.
    map_loss=per_horizon[0]+per_horizon[1:].mean()
    b=len(pred);nh=pred.shape[1];active=batch['active'];truth=batch['source']
    candidates=[]
    for p in PERMUTATIONS:
        xy=out['source_xy'][:,:,p,:];logits=out['existence_logits'][:,:,p]
        distance=((xy-truth).square().sum(-1)*active).sum((1,2))/active.sum((1,2)).clamp_min(1)
        count=F.binary_cross_entropy_with_logits(logits,active,reduction='none').mean((1,2))
        candidates.append(distance+cfg['training']['existence-weight']*count)
    assignment=torch.stack(candidates,1).detach().argmin(1)
    permutations=torch.tensor(PERMUTATIONS,device=pred.device)[assignment]
    xy=out['source_xy'].gather(2,permutations[:,None,:,None].expand(b,nh,3,2))
    logits=out['existence_logits'].gather(2,permutations[:,None].expand(b,nh,3))
    log_risk=out['source_log_risk'].gather(2,permutations[:,None].expand(b,nh,3))
    dist2=(xy-truth).square().sum(-1)
    source_loss=(dist2*active).sum()/active.sum().clamp_min(1)
    existence_loss=F.binary_cross_entropy_with_logits(logits,active)
    world=cfg['data']['nx']*cfg['data']['grid-spacing-m']
    map_target=torch.log1p(errors.detach()*span**2)
    map_risk_loss=(F.smooth_l1_loss(out['map_log_risk'],map_target,reduction='none')*valid).sum()/valid.sum().clamp_min(1)
    src_target=torch.log1p(dist2.detach()*world**2/25.)
    src_risk_loss=(F.smooth_l1_loss(log_risk,src_target,reduction='none')*active).sum()/active.sum().clamp_min(1)
    tr=cfg['training'];warm=epoch>tr['risk-warmup-epochs']
    from .curriculum import source_scale
    scale=source_scale(cfg,epoch)
    main=map_loss+scale*(tr['source-weight']*source_loss+tr['existence-weight']*existence_loss)
    total=main+(tr['risk-weight']*(map_risk_loss+src_risk_loss) if warm else 0.)
    reconstruction=None
    if 'decoded_rss' in out:
        mask=batch.get('history_mask',torch.ones(batch['rss'].shape[:2],device=pred.device))[:,:,None,None].expand_as(batch['rss'])
        if 'real_packets' in batch:mask=mask*batch['real_packets'][...,None]
        reconstruction=((out['decoded_rss']-batch['rss']).square()*mask).sum()/mask.sum().clamp_min(1)
        total=total+tr.get('rss-reconstruction-weight',0.1)*reconstruction
    metrics={'loss':total.detach(),'map_task_loss':map_loss.detach(),
        'map_mse_db2':(errors.detach()*valid).sum()/valid.sum().clamp_min(1)*span**2,
        'source_mse_m2':source_loss.detach()*world**2,
        'count_mae':((out['existence_logits'].sigmoid()>.5).sum(-1)-active.sum(-1)).abs().float().mean().detach(),
        'existence_loss':existence_loss.detach(),'map_risk_loss':map_risk_loss.detach(),'source_risk_loss':src_risk_loss.detach()}
    if reconstruction is not None:metrics['rss_reconstruction_mse_db2']=reconstruction.detach()*span**2
    if 'feature_alignment_loss' in out:
        alignment=out['feature_alignment_loss']
        total=total+cfg['model']['jscc']['feature-alignment-weight']*alignment
        metrics['feature_alignment_loss']=alignment.detach()
        metrics['loss']=total.detach()
    from .timing import horizons
    for k,seconds in enumerate(horizons(cfg)):metrics[f'map_mse_t{seconds}_db2']=(errors[:,k].detach()*valid[:,k]).sum()/valid[:,k].sum().clamp_min(1)*span**2
    return total,metrics
