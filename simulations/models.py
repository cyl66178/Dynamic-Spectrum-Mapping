"""Controlled communication baselines; production architecture is never patched on disk."""
from __future__ import annotations
import copy
import math
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from torch import nn
from closedloop2d.e2e.attention_gru import PositionAttentionGRU
from closedloop2d.e2e.memory import AgeMemoryGRU
from closedloop2d.e2e.data import Windows
from closedloop2d.e2e.settings import save_json, observation_root


class Channel(nn.Module):
    """Complex block fading, CSI/LMMSE; identical noise convention to production.

    Semantic codes have packet normalization. Raw/PCA use one training-fitted
    constant, preserving absolute RSS, under a corpus-average power constraint.
    Neither method sends a per-packet amplitude side channel.
    """
    def __init__(self, scale=None, channel='rayleigh'):
        super().__init__(); self.scale=scale; self.channel=channel

    def forward(self,code,snr_db,noise=True):
        pair=code.reshape(*code.shape[:-1],-1,2)
        x=torch.complex(pair[...,0],pair[...,1])
        scale=(x.abs().square().mean(-1,keepdim=True).clamp_min(1e-8).sqrt()
               if self.scale is None else float(self.scale))
        x=x/scale
        if not noise:return torch.view_as_real(x).flatten(-2),torch.ones_like(code[...,:1])
        variance=10.**(-float(snr_db)/10.)
        h=torch.complex(torch.randn_like(x.real[...,:1]),torch.randn_like(x.real[...,:1]))/math.sqrt(2)
        if self.channel=='awgn':h=torch.ones_like(h)
        w=torch.complex(torch.randn_like(x.real),torch.randn_like(x.real))*math.sqrt(variance/2)
        received=h.conj()*(h*x+w)/(h.abs().square()+variance)
        return torch.view_as_real(received).flatten(-2),h.abs().square()/(h.abs().square()+variance)


class LinearEncoder(nn.Module):
    def __init__(self,mean,basis):
        super().__init__();self.register_buffer('mean',torch.tensor(mean,dtype=torch.float32))
        self.register_buffer('basis',torch.tensor(basis,dtype=torch.float32))
    def forward(self,x):return (x-self.mean)@self.basis.T


class Baseline(PositionAttentionGRU):
    def __init__(self,cfg):
        super().__init__(cfg)
        m=cfg['model'];method=m.get('simulation-variant','semantic');self.variant=method
        hidden=m['hidden'];s=self.samples;c=self.channels
        if method in ['raw','cnn_gru']:
            self.dim=s;self.encoder=LinearEncoder([.5]*s,np.eye(s).tolist())
            self.receiver=nn.Sequential(nn.Linear(s,hidden),nn.GELU(),nn.Linear(hidden,s*c))
            self.radio=Channel(m['communication-scale'])
        elif method=='pca':
            self.encoder=LinearEncoder(m['pca-mean'],m['pca-basis'])
            self.radio=Channel(m['communication-scale'])
        else:self.radio=Channel()
        if method=='reconstruction':
            decoder=nn.Sequential(nn.Linear(self.dim,hidden),nn.GELU(),nn.Linear(hidden,s),nn.Sigmoid())
            self.receiver=nn.Sequential(decoder,nn.Linear(s,hidden),nn.GELU(),nn.Linear(hidden,s*c))
            for module in [self.encoder,decoder]:
                for parameter in module.parameters():parameter.requires_grad_(False)
        if method=='cnn_gru':
            self.transformer.layers=nn.ModuleList();self.transformer.norm=nn.Identity()
        if method=='no_history':
            for parameter in self.gru.parameters():parameter.requires_grad_(False)
        if method=='independent_forecast':
            # Separate residual transitions from the current state, no recurrent
            # horizon-to-horizon transition. Initialization/training are separate.
            self.independent=nn.ModuleList([copy.deepcopy(self.forecast_cell) for _ in range(5)])
            del self.forecast_cell

    def temporal_last(self,sequence):
        return sequence[:,-1] if self.variant=='no_history' else super().temporal_last(sequence)

    def decode_map(self,state,half,fine):
        if self.variant=='no_fine':half=torch.zeros_like(half);fine=torch.zeros_like(fine)
        return super().decode_map(state,half,fine)

    def predict_received(self,*args,**kwargs):
        if self.variant!='independent_forecast':return super().predict_received(*args,**kwargs)
        # Scoped transition adapter: base loop uses current state + k/5 context.
        # Checkpointing is disabled for this ablation so backward never depends
        # on mutable forward state. No parameter or file in production changes.
        class Independent(nn.Module):
            def __init__(self,layers):super().__init__();self.layers=layers;self.initial=None
            def reset_episode_state(self):self.initial=None
            def forward(self,state,context):
                if self.initial is None:self.initial=state
                k=int(round(float(context[0,-1,0,0].detach())*5))-1
                return self.layers[k](self.initial,context)
        adapter=Independent(self.independent);old=self.activation_checkpointing
        self.activation_checkpointing=False;self.forecast_cell=adapter
        try:return super().predict_received(*args,**kwargs)
        finally:del self.forecast_cell;self.activation_checkpointing=old


class MemoryBaseline(Baseline,AgeMemoryGRU):
    """Communication controls share the production causal memory interface."""
    pass


def build_model(cfg):
    if cfg['model']['architecture']=='rss_transformer_convgru_v6':
        if cfg['model'].get('simulation-variant'):
            raise ValueError('Legacy feature-code ablations do not match the RSS-matrix architecture; use its raw/semantic controlled configurations')
        if (cfg['model'].get('receiver-input')=='semantic' and
                cfg['model'].get('semantic-interface')=='task_features_jscc_v1'):
            # The semantic checkpoint has a different front-end state layout
            # from the raw RSS teacher.  Use the same factory as training and
            # online planning so the packet interface is preserved in every
            # simulation stage.
            from closedloop2d.e2e.model import MappingModel
            return MappingModel(cfg)
        from closedloop2d.e2e.rss_memory import RSSMatrixTransformerGRU
        return RSSMatrixTransformerGRU(cfg)
    memory=cfg['model']['architecture']=='ordered_spatial_temporal_gru_v5_memory'
    if cfg['model'].get('simulation-variant'):
        return (MemoryBaseline if memory else Baseline)(cfg)
    return (AgeMemoryGRU if memory else PositionAttentionGRU)(cfg)


def calibration_records(cfg,count):
    data=Windows(cfg,'train')
    ids=np.linspace(0,len(data)-1,min(count,len(data)),dtype=int)
    samples=[]
    for i in ids:
        batch=data[int(i)];rss=batch['rss']
        if 'history_mask' in batch:rss=rss[batch['history_mask'].bool()]
        samples.append(rss.reshape(-1,cfg['observations']['segment-samples']))
    return torch.cat(samples)


def train_baselines(cfg,sim,methods,device,epochs=None,batch_size=None):
    """One action; independent runs, same observations/split/task losses/seed."""
    from closedloop2d.e2e import train as training
    from .common import TRAINABLE,checkpoint_path
    for method in methods:
        if method not in TRAINABLE:raise ValueError(f'Not a trainable baseline: {method}')
        local=copy.deepcopy(cfg);root=checkpoint_path(cfg,method).parents[1]
        local['paths']['run']=str(root);local['paths']['observations']=str(observation_root(cfg))
        local['training'].update({'initial-checkpoint':'','epochs':epochs or sim['baseline-training']['epochs'],
                                  'device':str(device)})
        if batch_size:local['training'].update({'batch-size':batch_size,'auto-batch-size':False})
        local['model']['simulation-variant']=method
        meta=root/'baseline_settings.json';codec_state=None
        if meta.exists():
            previous=__import__('json').loads(meta.read_text(encoding='utf-8'))
            local['model']=previous['model']
        elif method in ['raw','pca','cnn_gru']:
            records=calibration_records(cfg,sim['baseline-training']['calibration-windows'])
            if method=='pca':
                mean=records.mean(0);_,_,v=torch.linalg.svd(records-mean,full_matrices=False)
                basis=v[:cfg['model']['semantic-dim']];code=(records-mean)@basis.T
                local['model'].update({'pca-mean':mean.tolist(),'pca-basis':basis.tolist()})
            else:code=records-.5
            local['model']['communication-scale']=float((2*code.square().mean()).clamp_min(1e-8).sqrt())
        if method=='reconstruction':
            codec_file=root/'rss_codec.pt';root.mkdir(parents=True,exist_ok=True)
            if not codec_file.exists():
                torch.manual_seed(cfg['training']['seed']);model=build_model(local).to(device)
                modules=[model.encoder,model.receiver[0]]
                for module in modules:
                    for p in module.parameters():p.requires_grad_(True)
                optimizer=torch.optim.Adam([p for module in modules for p in module.parameters()],lr=cfg['training']['lr'])
                records=calibration_records(cfg,sim['baseline-training']['calibration-windows'])
                generator=torch.Generator().manual_seed(cfg['training']['seed']);logs=[]
                try:
                    for epoch in range(sim['baseline-training']['reconstruction-epochs']):
                        losses=[];order=torch.randperm(len(records),generator=generator)
                        for indices in order.split(sim['baseline-training']['reconstruction-batch-size']):
                            rss=records[indices].to(device);code,_=model.receive(rss,cfg['training']['validation-snr-db'])
                            loss=(model.receiver[0](code)-rss).square().mean()
                            optimizer.zero_grad();loss.backward();optimizer.step();losses.append(float(loss.detach()))
                        logs.append({'epoch':epoch+1,'training_rss_mse':float(np.mean(losses))})
                        print(f'[RSS codec] epoch={epoch+1} MSE={logs[-1]["training_rss_mse"]:.6f}',flush=True)
                except KeyboardInterrupt:
                    # An interrupted pretraining is explicitly unfinished, never
                    # silently promoted to a completed reconstruction codec.
                    torch.save({'encoder':model.encoder.state_dict(),'decoder':model.receiver[0].state_dict()},root/'rss_codec_interrupted.pt')
                    raise
                torch.save({'encoder':model.encoder.state_dict(),'decoder':model.receiver[0].state_dict()},codec_file)
                from .common import write_csv
                write_csv(root/'rss_codec_history.csv',logs)
            codec_state=torch.load(codec_file,map_location='cpu',weights_only=False)
        save_json(meta,local)
        def factory(settings):
            model=build_model(settings)
            if codec_state:
                model.encoder.load_state_dict(codec_state['encoder']);model.receiver[0].load_state_dict(codec_state['decoder'])
            return model
        print(f'[baseline] {method}; output={root}',flush=True)
        with patch.object(training,'MappingModel',factory):training.train(local)
