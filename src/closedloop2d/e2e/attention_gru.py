"""Ordered semantic features, full-grid observations and recurrent forecasting.

History GRU steps are 5 s; forecast ConvGRU steps are 1 s. No future truth or
channel quality is an input to the task network.
"""
from __future__ import annotations
import math
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from .model import Radio,causal_age


class FourierFeatures(nn.Module):
    def __init__(self,dimensions,bands=4):
        super().__init__();self.output_dim=dimensions*(1+2*bands)
        self.register_buffer('frequencies',2.**torch.arange(bands))

    def forward(self,x):
        phase=2*math.pi*x[...,None]*self.frequencies.to(x)
        return torch.cat([x,phase.sin().flatten(-2),phase.cos().flatten(-2)],-1)


class ResidualConv(nn.Module):
    def __init__(self,inputs,outputs,stride=1):
        super().__init__();groups=math.gcd(8,outputs)
        self.body=nn.Sequential(nn.Conv2d(inputs,outputs,3,stride=stride,padding=1),
            nn.GroupNorm(groups,outputs),nn.GELU(),nn.Conv2d(outputs,outputs,3,padding=1),nn.GroupNorm(groups,outputs))
        self.skip=nn.Identity() if inputs==outputs and stride==1 else nn.Conv2d(inputs,outputs,1,stride=stride)

    def forward(self,x):return F.gelu(self.body(x)+self.skip(x))


class ForecastCell(nn.Module):
    """One shared spatial recurrent transition per second, with static context."""
    def __init__(self,hidden):
        super().__init__()
        self.gates=nn.Conv2d(hidden+2,hidden*2,3,padding=1)
        self.candidate=nn.Conv2d(hidden+2,hidden,3,padding=1)

    def forward(self,state,context):
        reset,update=self.gates(torch.cat([state,context],1)).sigmoid().chunk(2,1)
        candidate=self.candidate(torch.cat([reset*state,context],1)).tanh()
        return (1-update)*state+update*candidate


class LocalSemanticEncoder(nn.Module):
    """Shared local RSS filters preserve absolute levels and ordered samples."""
    def __init__(self,samples,hidden,dim):
        super().__init__();width=max(16,hidden//4)
        self.input=nn.Conv1d(1,width,5,padding=2)
        self.residual=nn.Sequential(nn.GELU(),nn.Conv1d(width,width,3,padding=1),nn.GELU(),nn.Conv1d(width,width,3,padding=1))
        self.output=nn.Sequential(nn.Flatten(),nn.Linear(width*samples,hidden),nn.GELU(),nn.Linear(hidden,dim))

    def forward(self,rss):
        shape=rss.shape[:-1];x=self.input(rss.reshape(-1,1,rss.shape[-1]))
        return self.output(x+self.residual(x)).reshape(*shape,-1)


class PositionAttentionGRU(nn.Module):
    def __init__(self,cfg):
        super().__init__();self.cfg=cfg
        m,o,d=cfg['model'],cfg['observations'],cfg['data']
        hidden=m['hidden'];heads=m['attention-heads'];channels=m['sample-feature-dim'];samples=o['segment-samples']
        self.hidden=hidden;self.h=d['ny'];self.w=d['nx'];self.side=m['query-side'];self.dim=m['semantic-dim']
        self.channels=channels;self.samples=samples
        self.activation_checkpointing=cfg['training'].get('activation-checkpointing',True)
        self.gru_chunk=cfg['training'].get('gru-chunk-size',512)
        # A distinct output block for each sample preserves order before geometry.
        self.v4=m.get('architecture') in ['ordered_spatial_temporal_gru_v4','ordered_spatial_temporal_gru_v5_memory']
        self.encoder=(LocalSemanticEncoder(samples,hidden,self.dim) if self.v4 else
            nn.Sequential(nn.Linear(samples,hidden),nn.GELU(),nn.Linear(hidden,self.dim)))
        self.radio=Radio()
        self.receiver=nn.Sequential(nn.Linear(self.dim,hidden),nn.GELU(),nn.Linear(hidden,samples*channels))
        self.time_position=FourierFeatures(3)
        self.geometry=nn.Sequential(nn.Linear(self.time_position.output_dim+1,channels),nn.GELU(),nn.Linear(channels,channels))
        self.sample_decoder=nn.Sequential(nn.LayerNorm(channels),nn.Linear(channels,channels*2),nn.GELU(),nn.Linear(channels*2,channels))
        fine=max(8,hidden//4);middle=max(16,hidden//2)
        self.fine_branch=ResidualConv(channels+4,fine)
        self.down_half=ResidualConv(fine,middle,2);self.down_quarter=ResidualConv(middle,hidden,2)
        y,x=torch.meshgrid(torch.linspace(0,1,self.side),torch.linspace(0,1,self.side),indexing='ij')
        self.register_buffer('coordinates',torch.stack([y,x],-1).reshape(-1,2))
        self.spatial_position=FourierFeatures(2);self.position=nn.Linear(self.spatial_position.output_dim,hidden)
        layer=nn.TransformerEncoderLayer(hidden,heads,hidden*4,m['dropout'],batch_first=True,norm_first=True,activation='gelu')
        self.transformer=nn.TransformerEncoder(layer,m['transformer-layers'],norm=nn.LayerNorm(hidden),enable_nested_tensor=False)
        self.gru=nn.GRU(hidden,hidden,num_layers=m['gru-layers'],batch_first=True,
            dropout=m['dropout'] if m['gru-layers']>1 else 0.)
        self.temporal_norm=nn.LayerNorm(hidden)
        self.merge_memory=ResidualConv(hidden*2,hidden)
        self.forecast_cell=ForecastCell(hidden)
        self.up_half=ResidualConv(hidden+middle,middle);self.up_full=ResidualConv(middle+fine,fine)
        self.map_head=nn.Conv2d(fine,1,1)
        if self.v4:
            self.fine_gate=nn.Conv2d(hidden+fine,1,1);self.half_gate=nn.Conv2d(hidden+middle,1,1)
            nn.init.zeros_(self.fine_gate.weight);nn.init.constant_(self.fine_gate.bias,2.)
            nn.init.zeros_(self.half_gate.weight);nn.init.constant_(self.half_gate.bias,2.)
        self.map_risk=nn.Sequential(nn.Conv2d(fine+1,fine,3,padding=1),nn.GELU(),nn.Conv2d(fine,1,1))
        self.queries=nn.Parameter(torch.randn(3,hidden)*.02)
        source_layer=nn.TransformerDecoderLayer(hidden,heads,hidden*2,m['dropout'],batch_first=True,activation='gelu')
        self.source_decoder=nn.TransformerDecoder(source_layer,1)
        self.position_head=nn.Linear(hidden,2);self.existence_head=nn.Linear(hidden,1)
        self.source_risk=nn.Sequential(nn.Linear(hidden+2,hidden//2),nn.GELU(),nn.Linear(hidden//2,1))

    def encode(self,rss):return self.encoder(rss)

    def receive(self,rss,snr_db,noise=True):
        return self.radio(self.encode(rss),snr_db,noise and not getattr(self,'_clean_only',False))

    def run_block(self,module,*args):
        # Codec adaptation keeps the frozen task modules in eval mode, but
        # still needs input gradients and activation-memory savings.
        if self.activation_checkpointing and (self.training or getattr(self,'_codec_task',False)) and torch.is_grad_enabled():
            return checkpoint(module,*args,use_reentrant=False)
        return module(*args)

    def temporal_last(self,sequence):
        def last(part):return self.gru(part)[0][:,-1]
        return torch.cat([self.run_block(last,part) for part in sequence.split(self.gru_chunk)],0)

    def observation_tokens(self,code,positions,real_packets):
        b,t,u,s,_=positions.shape
        phase=(torch.arange(s,device=code.device,dtype=code.dtype)+1)/s
        if self.cfg['model']['architecture']=='ordered_spatial_temporal_gru_v5_memory':
            stamps=(t-torch.arange(t,device=code.device,dtype=code.dtype)[:,None]-phase[None])/self.cfg['observations']['memory-history']
        else:
            stamps=(torch.arange(t,device=code.device,dtype=code.dtype)[:,None]+phase[None])/self.cfg['observations']['history']
        stamps=stamps[None,:,None,:,None].expand(b,t,u,s,1)
        geometry=torch.cat([self.time_position(torch.cat([positions,stamps],-1)),
            real_packets[:,:,:,None,None].expand(b,t,u,s,1).to(code)],-1)
        local=self.receiver(code).reshape(b,t,u,s,self.channels)+self.geometry(geometry)
        return local+self.sample_decoder(local)

    def full_resolution_features(self,tokens,positions,real_packets,heights,ages):
        """Separate scatter for each interval; no history averaging into current RSS."""
        b,t,u,s,_=positions.shape;c=self.channels
        xy=positions.reshape(b*t,u*s,2)
        index=(xy[...,0]*(self.h-1)).round().long().clamp(0,self.h-1)*self.w+(xy[...,1]*(self.w-1)).round().long().clamp(0,self.w-1)
        features=tokens.reshape(b*t,u*s,c)
        accumulated=tokens.new_zeros(b*t,self.h*self.w,c)
        accumulated.scatter_add_(1,index[...,None].expand_as(features),features)
        density=tokens.new_zeros(b*t,self.h*self.w,1)
        density.scatter_add_(1,index[...,None],torch.ones_like(index[...,None],dtype=tokens.dtype))
        actual=real_packets[:,:,:,None].expand(b,t,u,s).reshape(b*t,-1,1).to(tokens)
        actual_density=tokens.new_zeros(b*t,self.h*self.w,1);actual_density.scatter_add_(1,index[...,None],actual)
        def spatial(a):return a.transpose(1,2).reshape(b*t,-1,self.h,self.w)
        static=heights[:,None].expand(-1,t,-1,-1,-1).reshape(b*t,1,self.h,self.w)
        context=torch.cat([spatial(accumulated/density.clamp_min(1)),spatial(torch.log1p(density)),
            spatial(actual_density/density.clamp_min(1)),static,ages.reshape(b*t,1,self.h,self.w)],1)
        return self.run_block(self.fine_branch,context)

    def decode_map(self,state,half,fine):
        if self.v4:
            fine_state=F.interpolate(state,size=fine.shape[-2:],mode='bilinear',align_corners=False)
            half_state=F.interpolate(state,size=half.shape[-2:],mode='bilinear',align_corners=False)
            fine=fine*self.fine_gate(torch.cat([fine_state,fine],1)).sigmoid()
            half=half*self.half_gate(torch.cat([half_state,half],1)).sigmoid()
        half_out=self.up_half(torch.cat([F.interpolate(state,size=half.shape[-2:],mode='bilinear',align_corners=False),half],1))
        feature=self.up_full(torch.cat([F.interpolate(half_out,size=fine.shape[-2:],mode='bilinear',align_corners=False),fine],1))
        return self.map_head(feature).sigmoid(),feature

    def predict_received(self,code,positions,heights,real_packets=None,memory_fine=None,memory_age=None):
        b,t,u,s,_=positions.shape;n=self.side**2
        if real_packets is None:real_packets=torch.ones(b,t,u,device=code.device,dtype=torch.bool)
        ages=causal_age(positions,real_packets,self.h,self.w,
            self.cfg['observations'].get('memory-history'))
        if memory_age is not None:ages=torch.cat([ages[:,:-1],memory_age[:,None]],1)
        tokens=self.observation_tokens(code,positions,real_packets)
        fine_all=self.full_resolution_features(tokens,positions,real_packets,heights,ages)
        if memory_fine is not None:
            fine_seq=fine_all.reshape(b,t,*fine_all.shape[1:])
            current=fine_seq[:,-1]
            gate=self.memory_gate(torch.cat([current,memory_fine,memory_age[:,None]],1)).sigmoid()
            current=current+gate*memory_fine
            fine_all=torch.cat([fine_seq[:,:-1],current[:,None]],1).reshape_as(fine_all)
        half_all=self.run_block(self.down_half,fine_all);quarter_all=self.run_block(self.down_quarter,half_all)
        pooled=F.adaptive_avg_pool2d(quarter_all,(self.side,self.side)).flatten(2).transpose(1,2)
        anchors=pooled+self.position(self.spatial_position(self.coordinates.to(code)))[None]
        for layer in self.transformer.layers:anchors=self.run_block(layer,anchors)
        anchors=self.transformer.norm(anchors).reshape(b,t,n,self.hidden)
        sequence=anchors.permute(0,2,1,3).reshape(b*n,t,self.hidden)
        memory=self.temporal_norm(self.temporal_last(sequence).reshape(b,n,self.hidden)+anchors[:,-1])
        def latest(a):return a.reshape(b,t,*a.shape[1:])[:,-1]
        fine,half,quarter=map(latest,[fine_all,half_all,quarter_all])
        temporal=memory.transpose(1,2).reshape(b,self.hidden,self.side,self.side)
        temporal=F.interpolate(temporal,size=quarter.shape[-2:],mode='bilinear',align_corners=False)
        state=self.run_block(self.merge_memory,torch.cat([temporal,quarter],1))
        static=F.interpolate(heights,size=state.shape[-2:],mode='area')
        maps=[];risks=[];locations=[];existence=[];source_risks=[]
        queries=self.queries[None].expand(b,-1,-1)
        for k in range(6):
            if k:
                context=torch.cat([static,torch.full_like(static,k/5.)],1)
                state=self.run_block(self.forecast_cell,state,context)
            current,feature=self.run_block(self.decode_map,state,half,fine)
            maps.append(current[:,0])
            risks.append(F.softplus(self.run_block(self.map_risk,torch.cat([feature.detach(),current.detach()],1)))[:,0])
            source_memory=F.adaptive_avg_pool2d(state,(self.side,self.side)).flatten(2).transpose(1,2)
            queries=self.run_block(self.source_decoder,queries,source_memory)
            xy=self.position_head(queries).sigmoid();locations.append(xy)
            existence.append(self.existence_head(queries).squeeze(-1))
            source_risks.append(F.softplus(self.source_risk(torch.cat([queries.detach(),xy.detach()],-1))).squeeze(-1))
        maps=torch.stack(maps,1);map_log_risk=torch.stack(risks,1)
        xy=torch.stack(locations,1);existence=torch.stack(existence,1);source_log_risk=torch.stack(source_risks,1)
        source_risk_m2=25*torch.expm1(source_log_risk.clamp_max(20))
        yy,xx=torch.meshgrid((torch.arange(self.h,device=code.device,dtype=code.dtype)+.5)/self.h,
            (torch.arange(self.w,device=code.device,dtype=code.dtype)+.5)/self.w,indexing='ij')
        center=xy.detach();distance=(xx[None,None,None]-center[...,0,None,None]).square()+(yy[None,None,None]-center[...,1,None,None]).square()
        world=self.w*self.cfg['data']['grid-spacing-m'];radius=self.cfg['online']['source-region-radius-m']/world
        source_field=(torch.exp(-distance/(2*radius**2))*source_risk_m2[...,None,None]*existence.detach().sigmoid()[...,None,None]).sum(2)
        return dict(maps=maps,map_log_risk=map_log_risk,map_risk_db2=torch.expm1(map_log_risk.clamp_max(20)),
            source_xy=xy,existence_logits=existence,source_log_risk=source_log_risk,source_risk_m2=source_risk_m2,
            source_risk_map_m2=source_field,age=ages)

    def forward(self,rss,positions,heights,snr_db,noise=True):
        code,_=self.receive(rss,snr_db,noise)
        output=self.predict_received(code,positions,heights);output['received_codes']=code
        return output
