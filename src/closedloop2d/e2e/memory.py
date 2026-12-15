"""Bounded age-aware semantic observation memory, plus a short Transformer/GRU.

Only received observations enter the memory. Predicted silent packets remain
available to recent inference but never refresh measured age or memory support.
The same function handles padded training histories and growing online histories.
"""
import torch
from torch import nn
import torch.nn.functional as F
from .attention_gru import PositionAttentionGRU, ResidualConv
from .model import causal_age


class AgeMemoryGRU(PositionAttentionGRU):
    def __init__(self,cfg):
        super().__init__(cfg)
        c=self.channels;fine=max(8,self.hidden//4)
        self.memory_horizon=cfg['observations']['memory-history']
        self.recent_history=cfg['observations']['history']
        self.memory_score=nn.Sequential(nn.Linear(2*c+1,c),nn.GELU(),nn.Linear(c,2))
        self.memory_spatial=ResidualConv(c+3,fine)
        self.memory_gate=nn.Conv2d(2*fine+1,fine,1)
        nn.init.zeros_(self.memory_gate.weight);nn.init.constant_(self.memory_gate.bias,-2.)

    def observed_memory(self,code,positions,heights,real):
        b,t,u,s,_=positions.shape;c=self.channels
        tokens=self.observation_tokens(code,positions,real)
        phase=(torch.arange(s,device=code.device,dtype=code.dtype)+1)/s
        age=(t-torch.arange(t,device=code.device,dtype=code.dtype)[:,None]-phase[None])/self.memory_horizon
        age=age[None,:,None,:,None].expand(b,t,u,s,1)
        recent=tokens[:,-1:].mean((2,3),keepdim=True).expand_as(tokens)
        parameters=self.memory_score(torch.cat([tokens,recent,age],-1))
        # Content-dependent forgetting; no forced trust in old measurements.
        weight=torch.sigmoid(parameters[...,:1])*torch.exp(-F.softplus(parameters[...,1:])*age)
        weight=weight*real[:,:,:,None,None].to(weight)
        y=(positions[...,0]*(self.h-1)).round().long().clamp(0,self.h-1)
        x=(positions[...,1]*(self.w-1)).round().long().clamp(0,self.w-1)
        index=(y*self.w+x).reshape(b,-1,1)
        def scatter(values):
            values=values.reshape(b,-1,values.shape[-1])
            out=values.new_zeros(b,self.h*self.w,values.shape[-1])
            return out.scatter_add(1,index.expand_as(values),values)
        denominator=scatter(weight)
        feature=scatter(tokens*weight)/denominator.clamp_min(1e-6)
        support=scatter(real[:,:,:,None,None].expand(b,t,u,s,1).to(tokens))
        # Preserve learned trust even for cells visited only once; otherwise
        # numerator/denominator normalization cancels their age weight exactly.
        feature=feature*(denominator/support.clamp_min(1))
        mean_age=scatter(age*weight)/denominator.clamp_min(1e-6)
        mean_age=torch.where(support>0,mean_age,torch.ones_like(mean_age))
        def spatial(a):return a.transpose(1,2).reshape(b,-1,self.h,self.w)
        context=torch.cat([spatial(feature),spatial(torch.log1p(support)),spatial(mean_age),heights],1)
        memory=self.run_block(self.memory_spatial,context)
        # No observation means no memory contribution, including convolution bias.
        available=F.max_pool2d(spatial((support>0).to(tokens)),5,1,2)
        memory=memory*available
        last_age=causal_age(positions,real,self.h,self.w,self.memory_horizon)[:,-1]
        return memory,last_age,spatial(support>0)[:,0]

    def predict_received(self,code,positions,heights,real_packets=None,history_mask=None):
        b,t,u,s,_=positions.shape
        if history_mask is None:history_mask=torch.ones(b,t,device=code.device,dtype=torch.bool)
        else:history_mask=history_mask.bool()
        if real_packets is None:
            # Padding denotes no packet. Within an acquired interval every
            # UAV is observed in the supervised dataset; online rollouts pass
            # the explicit successful-packet flags below.
            real_packets=history_mask[:,:,None].expand(b,t,u)
        else:real_packets=real_packets.bool() & history_mask[:,:,None]
        lengths=history_mask.sum(1)
        if (lengths<1).any():raise ValueError('At least one acquired decision interval is required')
        suffix=torch.arange(t,device=code.device)[None]>=t-lengths[:,None]
        if not torch.equal(history_mask,suffix):raise ValueError('History padding must precede a contiguous acquired suffix')
        outputs=[];indices=[]
        # Group by acquired length: padded frames never enter GRU or convolution.
        for length in lengths.unique().tolist():
            idx=(lengths==length).nonzero(as_tuple=True)[0]
            n=min(int(length),self.memory_horizon);recent=min(n,self.recent_history)
            z=code[idx,-n:];p=positions[idx,-n:];r=real_packets[idx,-n:];h=heights[idx]
            memory,age,coverage=self.observed_memory(z,p,h,r)
            if hasattr(self.forecast_cell,'reset_episode_state'):self.forecast_cell.reset_episode_state()
            out=super().predict_received(z[:,-recent:],p[:,-recent:],h,r[:,-recent:],memory,age)
            # Fixed output shapes make cold-start batches easy to collate/evaluate.
            out['age']=age[:,None]
            out['memory_coverage']=coverage
            out['history_seconds']=code.new_full((len(idx),),n*5.)
            outputs.append(out);indices.append(idx)
        restore=torch.cat(indices).argsort()
        return {key:torch.cat([o[key] for o in outputs],0)[restore] for key in outputs[0]}

    def forward(self,rss,positions,heights,snr_db,noise=True,history_mask=None):
        code,_=self.receive(rss,snr_db,noise)
        output=self.predict_received(code,positions,heights,history_mask=history_mask)
        output['received_codes']=code
        return output
