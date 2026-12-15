"""Continuous task JSCC with geometry-aware decoding into a spatial task backbone.

Joint training updates the semantic front end and task backbone. Legacy frozen
adaptation remains checkpoint compatible. Raw tensors retain their names and
shapes so an existing v6 raw checkpoint loads exactly. No RSS
reconstruction or untransmitted RSS enters semantic inference.
"""
import torch
from torch import nn
from .rss_memory import RSSMatrixTransformerGRU
from .attention_gru import ResidualConv,FourierFeatures

INTERFACE='task_features_jscc_v1'
FRONTEND=('encoder.','semantic_decoder.','semantic_refine.')


class PacketEncoder(nn.Module):
    def __init__(self,samples,width,dim,heads,layers):
        super().__init__()
        self.local=nn.Sequential(nn.Conv1d(1,width,5,padding=2),nn.GELU(),
                                 nn.Conv1d(width,width,3,padding=1))
        self.position=nn.Parameter(torch.randn(1,samples,width)*.02)
        layer=nn.TransformerEncoderLayer(width,heads,2*width,dropout=0.,activation='gelu',
                                         batch_first=True,norm_first=True)
        self.temporal=nn.TransformerEncoder(layer,layers,norm=nn.LayerNorm(width),enable_nested_tensor=False)
        self.head=nn.Sequential(nn.Flatten(),nn.Linear(samples*width,width),nn.GELU(),nn.Linear(width,dim))

    def forward(self,rss):
        shape=rss.shape[:-1]
        tokens=self.local(rss.reshape(-1,1,rss.shape[-1])).transpose(1,2)+self.position
        return self.head(self.temporal(tokens)).reshape(*shape,-1)


class PacketFeatureDecoder(nn.Module):
    def __init__(self,samples,dim,width,fine,heads,layers):
        super().__init__()
        self.samples=samples
        self.channel=nn.Linear(2,width)
        self.channel_position=nn.Parameter(torch.randn(1,dim//2,width)*.02)
        self.geometry=FourierFeatures(3)
        self.query=nn.Linear(self.geometry.output_dim,width)
        layer=nn.TransformerDecoderLayer(width,heads,2*width,dropout=0.,activation='gelu',
                                         batch_first=True,norm_first=True)
        self.decoder=nn.TransformerDecoder(layer,layers,norm=nn.LayerNorm(width))
        self.head=nn.Linear(width,fine)

    def forward(self,code,positions):
        # Channel index retains I/Q pairing; sample queries retain acquisition order.
        b,u,d=code.shape
        memory=self.channel(code.reshape(b*u,d//2,2))+self.channel_position
        phase=(torch.arange(self.samples,device=code.device,dtype=code.dtype)+1)/self.samples
        query=torch.cat([positions,phase[None,None,:,None].expand(b,u,-1,1)],-1)
        query=self.query(self.geometry(query)).reshape(b*u,self.samples,-1)
        return self.head(self.decoder(query,memory)).reshape(b,u,self.samples,-1)


class TaskJSCCMappingModel(RSSMatrixTransformerGRU):
    def __init__(self,cfg):
        super().__init__(cfg)
        if self.raw_reference:raise ValueError('Task JSCC requires semantic receiver')
        del self.rss_decoder
        s=cfg['model']['jscc'];width=s['width'];fine=max(8,self.hidden//4)
        self.encoder=PacketEncoder(self.samples,width,self.dim,s['heads'],s['encoder-layers'])
        self.semantic_decoder=PacketFeatureDecoder(self.samples,self.dim,width,fine,s['heads'],s['decoder-layers'])
        self.semantic_refine=nn.Sequential(ResidualConv(fine+3,fine),ResidualConv(fine,fine))
        self.feature_channels=fine
        # Distillation target only; semantic inference bypasses fine_branch.
        self.fine_branch.requires_grad_(False)

    def train(self,mode=True):
        # Bypass legacy RSS-codec mixed mode (there is no rss_decoder here).
        nn.Module.train(self,mode)
        if mode and getattr(self,'_codec_task',False) and not self.cfg['model']['jscc'].get('joint-training',False):
            nn.Module.train(self,False)
            for module in (self.encoder,self.semantic_decoder,self.semantic_refine,self.map_risk,self.source_risk):
                module.train(True)
            self.training=True
        # This unused inference branch is an optional fixed alignment teacher.
        self.fine_branch.eval()
        return self

    def uses_alignment(self):
        return self.cfg['model']['jscc']['feature-alignment-weight']>0

    def predict_received(self,code,positions,heights,real_packets=None,history_mask=None,
                         teacher_rss=None):
        b,t,u=code.shape[:3]
        mask=torch.ones(b,t,device=code.device,dtype=torch.bool) if history_mask is None else history_mask.bool()
        lengths=mask.sum(1)
        if (lengths<1).any() or not torch.equal(mask,torch.arange(t,device=code.device)[None]>=t-lengths[:,None]):
            raise ValueError('Expected contiguous nonempty history with left padding')
        real=mask[:,:,None].expand(b,t,u) if real_packets is None else real_packets.bool()&mask[:,:,None]
        outs=[];indices=[];align=code.new_zeros(())
        for length in lengths.unique().tolist():
            ids=(lengths==length).nonzero(as_tuple=True)[0];n=min(int(length),self.capacity)
            z=code[ids,-n:];p=positions[ids,-n:];r=real[ids,-n:];height=heights[ids]
            # Zero amplitudes here are never RSS inputs: only ages/height are used.
            context,coverage=self.rasterize(z.new_zeros(*z.shape[:3],self.samples),p,height,r)
            teacher=None
            if teacher_rss is not None:
                with torch.no_grad():teacher=self.rasterize(teacher_rss[ids,-n:],p,height,r)[0]
            size=self.h*self.w;c=self.feature_channels
            values=z.new_zeros(len(ids),size,c);last=z.new_full((len(ids),size),-1e6)
            losses=[]
            def fine_at(k):
                nonlocal values,last
                features=self.run_block(self.semantic_decoder,z[:,k],p[:,k])
                index=(p[:,k,...,0]*(self.h-1)).round().long().clamp(0,self.h-1)*self.w
                index=index+(p[:,k,...,1]*(self.w-1)).round().long().clamp(0,self.w-1)
                index=index.reshape(len(ids),-1)
                stamp=(k+(torch.arange(self.samples,device=z.device,dtype=z.dtype)+1)/self.samples)
                stamp=stamp[None,None].expand(len(ids),u,-1).reshape(len(ids),-1)
                observed=r[:,k,:,None].expand(-1,-1,self.samples).reshape(len(ids),-1)
                def scatter(flag):
                    times=stamp.masked_fill(~flag,-1e6)
                    newest=z.new_full((len(ids),size),-1e6).scatter_reduce(1,index,times,reduce='amax',include_self=True)
                    weights=(flag&(times==newest.gather(1,index))).to(z)
                    count=z.new_zeros(len(ids),size).scatter_add(1,index,weights)
                    value=z.new_zeros(len(ids),size,c).scatter_add(1,index[...,None].expand(-1,-1,c),
                        features.reshape(len(ids),-1,c)*weights[...,None])/count.clamp_min(1)[...,None]
                    return value,newest,count>0
                actual,times,available=scatter(observed)
                values=torch.where(available[...,None],actual,values);last=torch.where(available,times,last)
                substitute,_,predicted=scatter(~observed)
                display=torch.where((predicted&~available)[...,None],substitute,values)
                known=((last>-1e5)|predicted).to(z).reshape(len(ids),1,self.h,self.w)
                grid=display.transpose(1,2).reshape(len(ids),c,self.h,self.w)
                fine=self.run_block(self.semantic_refine,torch.cat([grid,context[:,k,1:],known],1))
                if teacher is not None:
                    with torch.no_grad():target=self.fine_branch(teacher[:,k])
                    scale=target.square().mean((1,2,3)).clamp_min(.01)
                    losses.append(((fine-target).square().mean((1,2,3))/scale).mean())
                return fine
            out=self.infer_matrices(context,fine_at)
            # Do not label placeholder amplitudes as reconstructed RSS.
            out.update(age=context[:,-1,1:2],input_context=context[:,-1,1:],memory_coverage=coverage,
                       history_seconds=code.new_full((len(ids),),n*5.))
            outs.append(out);indices.append(ids)
            if losses:align=align+torch.stack(losses).mean()*len(ids)/b
        order=torch.cat(indices).argsort()
        result={key:torch.cat([o[key] for o in outs],0)[order] for key in outs[0]}
        if teacher_rss is not None:result['feature_alignment_loss']=align
        return result

    def forward(self,rss,positions,heights,snr_db,noise=True,history_mask=None):
        code,_=self.receive(rss,snr_db,noise)
        return self.predict_received(code,positions,heights,history_mask=history_mask,
            teacher_rss=rss if self.training and self.uses_alignment() else None)

    def semantic_parameters(self):
        return [p for name,p in self.named_parameters() if name.startswith(FRONTEND)]
