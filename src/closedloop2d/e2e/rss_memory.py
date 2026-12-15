"""Three physical input matrices -> spatial Transformer -> spatial ConvGRU.

The bounded history is replayed from an empty state on each call, so training
and online inference have exactly the same 30 s memory contract. No hidden
state crosses independent clips. Only current and +5 s are decoded/supervised.
"""
import torch
from torch import nn
import torch.nn.functional as F
from .attention_gru import PositionAttentionGRU,LocalSemanticEncoder,ResidualConv


class RawReference(nn.Module):
    def forward(self,code,snr_db,noise=True):
        return code,torch.ones_like(code[...,:1])


class SpatialGRU(nn.Module):
    def __init__(self,channels):
        super().__init__()
        self.gates=nn.Conv2d(2*channels,2*channels,3,padding=1)
        self.candidate=nn.Conv2d(2*channels,channels,3,padding=1)
    def forward(self,x,state):
        reset,update=self.gates(torch.cat([x,state],1)).sigmoid().chunk(2,1)
        proposal=self.candidate(torch.cat([x,reset*state],1)).tanh()
        return (1-update)*state+update*proposal


class RSSMatrixTransformerGRU(PositionAttentionGRU):
    def train(self,mode=True):
        super().train(mode)
        if mode and getattr(self,'_codec_task',False):
            # Frozen task backbone still differentiates w.r.t. its input. Eval
            # disables dropout, not autograd; risk heads adapt to codec errors.
            super().train(False)
            for module in [self.encoder,self.rss_decoder,self.map_risk,self.source_risk]:module.train(True)
            # Keep the top-level training flag so validation restores this
            # mixed mode and activation checkpointing stays enabled.
            self.training=True
        return self

    def __init__(self,cfg):
        super().__init__(cfg)
        self.v4=True
        # Parent heads/position encodings are reused; remove unused history and
        # feature-code modules rather than leave dead parameters in the optimizer.
        for name in ['receiver','geometry','time_position','sample_decoder','gru','temporal_norm','merge_memory']:
            delattr(self,name)
        h=self.hidden;fine=max(8,h//4);middle=max(16,h//2)
        self.fine_branch=ResidualConv(3,fine)
        self.fine_gate=nn.Conv2d(h+fine,1,1);self.half_gate=nn.Conv2d(h+middle,1,1)
        nn.init.zeros_(self.fine_gate.weight);nn.init.constant_(self.fine_gate.bias,2.)
        nn.init.zeros_(self.half_gate.weight);nn.init.constant_(self.half_gate.bias,2.)
        self.encoder=LocalSemanticEncoder(self.samples,h,self.dim)
        self.rss_decoder=nn.Sequential(nn.Linear(self.dim,h),nn.GELU(),nn.Linear(h,self.samples),nn.Sigmoid())
        self.raw_reference=cfg['model']['receiver-input']=='raw'
        if self.raw_reference:
            self.encoder=nn.Identity();self.rss_decoder=nn.Identity();self.radio=RawReference();self.dim=self.samples
        self.spatial_merge=ResidualConv(2*h,h)
        self.history_cells=nn.ModuleList([SpatialGRU(h) for _ in range(cfg['model']['gru-layers'])])
        self.capacity=cfg['observations']['memory-history']

    def rasterize(self,rss,positions,heights,real):
        """Latest actual sample per cell; simultaneous ties averaged.

        -1 denotes unknown RSS (valid values are [0,1]); age is seconds/30.
        Silent reference values may fill this interval but never update the
        actual-sample store or its age. Position is server side information.
        """
        b,t,u,s= rss.shape;size=self.h*self.w
        y=(positions[...,0]*(self.h-1)).round().long().clamp(0,self.h-1)
        x=(positions[...,1]*(self.w-1)).round().long().clamp(0,self.w-1)
        index=(y*self.w+x).reshape(b,t,u*s)
        values=rss.new_full((b,size),-1.);last=rss.new_full((b,size),-1e6);result=[]
        phase=(torch.arange(s,device=rss.device,dtype=rss.dtype)+1)/s
        for k in range(t):
            stamp=(k+phase)[None,None].expand(b,u,s).reshape(b,-1)
            observed=real[:,k,:,None].expand(b,u,s).reshape(b,-1)
            def latest(flag):
                times=stamp.masked_fill(~flag,-1e6)
                newest=rss.new_full((b,size),-1e6).scatter_reduce(1,index[:,k],times,reduce='amax',include_self=True)
                chosen=flag & (times==newest.gather(1,index[:,k]))
                weights=chosen.to(rss)
                count=rss.new_zeros(b,size).scatter_add(1,index[:,k],weights)
                sampled=rss.new_zeros(b,size).scatter_add(1,index[:,k],rss[:,k].reshape(b,-1)*weights)/count.clamp_min(1)
                return sampled,newest,count>0
            sampled,stamp_grid,available=latest(observed)
            values=torch.where(available,sampled,values);last=torch.where(available,stamp_grid,last)
            age=((k+1-last)/self.capacity).clamp(0,1)
            temporary,_,predicted=latest(~observed)
            display=torch.where(predicted & ~available,temporary,values)
            result.append(torch.cat([display.reshape(b,1,self.h,self.w),age.reshape(b,1,self.h,self.w),heights],1))
        return torch.stack(result,1),(last>-1e5).reshape(b,self.h,self.w)

    def infer_matrices(self,matrices,fine_provider=None):
        b,t,_,_,_=matrices.shape;states=None
        for k in range(t):
            fine=(self.run_block(self.fine_branch,matrices[:,k]) if fine_provider is None else fine_provider(k))
            half=self.run_block(self.down_half,fine);quarter=self.run_block(self.down_quarter,half)
            token=F.adaptive_avg_pool2d(quarter,(self.side,self.side)).flatten(2).transpose(1,2)
            token=token+self.position(self.spatial_position(self.coordinates.to(token)))[None]
            for layer in self.transformer.layers:token=self.run_block(layer,token)
            token=self.transformer.norm(token).transpose(1,2).reshape(b,self.hidden,self.side,self.side)
            token=F.interpolate(token,size=quarter.shape[-2:],mode='bilinear',align_corners=False)
            x=self.run_block(self.spatial_merge,torch.cat([quarter,token],1))
            if states is None:states=[torch.zeros_like(x) for _ in self.history_cells]
            updated=[]
            for cell,state in zip(self.history_cells,states):
                x=self.run_block(cell,x,state);updated.append(x)
            states=updated
        state=states[-1]
        static=F.interpolate(matrices[:,-1,2:3],size=state.shape[-2:],mode='area')
        outputs=[];risks=[];locations=[];existence=[];source_risks=[]
        queries=self.queries[None].expand(b,-1,-1)
        for k in range(2):
            if k:state=self.run_block(self.forecast_cell,state,torch.cat([static,torch.ones_like(static)],1))
            current,feature=self.run_block(self.decode_map,state,half,fine)
            outputs.append(current[:,0])
            risks.append(F.softplus(self.run_block(self.map_risk,torch.cat([feature.detach(),current.detach()],1)))[:,0])
            source_memory=F.adaptive_avg_pool2d(state,(self.side,self.side)).flatten(2).transpose(1,2)
            queries=self.run_block(self.source_decoder,queries,source_memory)
            xy=self.position_head(queries).sigmoid();locations.append(xy)
            existence.append(self.existence_head(queries).squeeze(-1))
            source_risks.append(F.softplus(self.source_risk(torch.cat([queries.detach(),xy.detach()],-1))).squeeze(-1))
        maps=torch.stack(outputs,1);map_log=torch.stack(risks,1);xy=torch.stack(locations,1)
        exist=torch.stack(existence,1);source_log=torch.stack(source_risks,1);source_risk=25*torch.expm1(source_log.clamp_max(20))
        yy,xx=torch.meshgrid((torch.arange(self.h,device=maps.device,dtype=maps.dtype)+.5)/self.h,
            (torch.arange(self.w,device=maps.device,dtype=maps.dtype)+.5)/self.w,indexing='ij')
        dist=(xx[None,None,None]-xy.detach()[...,0,None,None]).square()+(yy[None,None,None]-xy.detach()[...,1,None,None]).square()
        radius=self.cfg['online']['source-region-radius-m']/(self.w*self.cfg['data']['grid-spacing-m'])
        field=(torch.exp(-dist/(2*radius**2))*source_risk[...,None,None]*exist.detach().sigmoid()[...,None,None]).sum(2)
        return dict(maps=maps,map_log_risk=map_log,map_risk_db2=torch.expm1(map_log.clamp_max(20)),
            source_xy=xy,existence_logits=exist,source_log_risk=source_log,source_risk_m2=source_risk,source_risk_map_m2=field)

    def predict_received(self,code,positions,heights,real_packets=None,history_mask=None):
        b,t,u=code.shape[:3]
        mask=torch.ones(b,t,device=code.device,dtype=torch.bool) if history_mask is None else history_mask.bool()
        lengths=mask.sum(1)
        if (lengths<1).any() or not torch.equal(mask,torch.arange(t,device=code.device)[None]>=t-lengths[:,None]):
            raise ValueError('Expected nonempty contiguous acquired history after left padding')
        real=mask[:,:,None].expand(b,t,u) if real_packets is None else real_packets.bool() & mask[:,:,None]
        decoded=self.rss_decoder(code)
        outs=[];indices=[]
        for length in lengths.unique().tolist():
            idx=(lengths==length).nonzero(as_tuple=True)[0];n=min(int(length),self.capacity)
            matrices,coverage=self.rasterize(decoded[idx,-n:],positions[idx,-n:],heights[idx],real[idx,-n:])
            out=self.infer_matrices(matrices)
            out.update(age=matrices[:,-1,1:2],input_matrices=matrices[:,-1],memory_coverage=coverage,
                history_seconds=code.new_full((len(idx),),n*5.))
            outs.append(out);indices.append(idx)
        order=torch.cat(indices).argsort()
        result={key:torch.cat([o[key] for o in outs],0)[order] for key in outs[0]}
        result['decoded_rss']=decoded
        return result

    def forward(self,rss,positions,heights,snr_db,noise=True,history_mask=None):
        code,_=self.receive(rss,snr_db,noise)
        return self.predict_received(code,positions,heights,history_mask=history_mask)
