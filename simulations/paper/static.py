"""Independent static ConvNet controls; no temporal state or U-Net skips."""
from __future__ import annotations
import copy
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader,Dataset
from .events import windows
from closedloop2d.training.runtime import atomic_torch_save,rng_state,restore_rng,CursorSampler,StopRequest
from closedloop2d.e2e.settings import digest,save_json
from simulations.common import dataset_signature,write_csv
from simulations.interpolation import kriging
from simulations.models import Channel


def raster(rss,yx,height,shape,active=None):
    """Average duplicate cells; no timestamps, history, or recurrent state."""
    b,u,s=rss.shape;h,w=shape
    index=(yx[...,0]*(h-1)).round().long().clamp(0,h-1)*w+(yx[...,1]*(w-1)).round().long().clamp(0,w-1)
    weight=torch.ones_like(rss) if active is None else active[...,None].expand_as(rss).to(rss)
    count=rss.new_zeros(b,h*w).scatter_add(1,index.reshape(b,-1),weight.reshape(b,-1))
    total=rss.new_zeros(b,h*w).scatter_add(1,index.reshape(b,-1),(rss*weight).reshape(b,-1))
    value=torch.where(count>0,total/count.clamp_min(1),-torch.ones_like(total))
    return torch.cat([value.reshape(b,1,h,w),(count>0).to(rss).reshape(b,1,h,w),height],1)


class Block(nn.Sequential):
    def __init__(self,a,b,stride=1):
        super().__init__(nn.Conv2d(a,b,3,stride=stride,padding=1),nn.GroupNorm(4,b),nn.GELU(),
                         nn.Conv2d(b,b,3,padding=1),nn.GroupNorm(4,b),nn.GELU())


class StaticConvNet(nn.Module):
    def __init__(self,width=32):
        super().__init__();self.a=Block(3,width);self.b=Block(width,2*width,2);self.c=Block(2*width,4*width,2)
        layers=[]
        for dilation in (2,4):
            layers.extend([nn.Conv2d(4*width,4*width,3,padding=dilation,dilation=dilation),
                           nn.GroupNorm(4,4*width),nn.GELU()])
        self.context=nn.Sequential(*layers)
        self.d=Block(4*width,2*width);self.e=Block(2*width,width);self.head=nn.Conv2d(width,1,1)
    def forward(self,x):
        import torch.nn.functional as F
        shape=x.shape[-2:];a=self.a(x);b=self.b(a);c=self.context(self.c(b))
        d=self.d(F.interpolate(c,size=b.shape[-2:],mode='bilinear',align_corners=False))
        return self.head(self.e(F.interpolate(d,size=shape,mode='bilinear',align_corners=False))).sigmoid()[:,0]


class Samples(Dataset):
    def __init__(self,cfg,split,spatial=False,limit=0):
        self.data=windows(cfg,split);self.cfg=cfg;self.spatial=spatial;self.epoch=0
        self.ids=np.linspace(0,len(self.data)-1,min(limit,len(self.data)),dtype=int) if limit else np.arange(len(self.data))
    def __len__(self):return len(self.ids)
    def __getitem__(self,index):
        i=int(self.ids[index]);item=self.data[i];rss=item['rss'][-1];pos=item['positions'][-1]
        if self.spatial:
            h,w=item['target'].shape[-2:];valid=item['valid'][0].numpy()>0
            cells=np.argwhere(valid);rng=np.random.default_rng(self.cfg['training']['seed']+i*1009+self.epoch*1000003)
            chosen=cells[rng.choice(len(cells),rss.numel(),replace=False)].reshape(*rss.shape,2)
            rss=item['target'][0,chosen[...,0],chosen[...,1]]
            levels=2**self.cfg['observations']['raw-rss-bits']-1;rss=(rss*levels).round()/levels
            pos=torch.from_numpy(chosen.astype(np.float32)/np.array([h-1,w-1],np.float32))
        return dict(rss=rss,positions=pos,heights=item['heights'],target=item['target'][0],valid=item['valid'][0])


def train_static(cfg,sim,root,device,method):
    """Full fixed window set per epoch by default; resumable batch cursor."""
    settings=copy.deepcopy(sim['paper']['static']);folder=Path(root)/'baselines'/method;folder.mkdir(parents=True,exist_ok=True)
    spatial=method=='static_spatial';train=Samples(cfg,'train',spatial,settings['train-windows'])
    val=Samples(cfg,'validation',spatial,settings['validation-windows'])
    identity=digest(dict(architecture='static_convnet_dilated_v1',method=method,settings=settings,
                         train=dataset_signature(cfg,'train'),validation=dataset_signature(cfg,'validation')))
    if settings['channel-scale']=='auto':
        powers=[float((train[i]['rss']-.5).square().mean())*2 for i in range(min(len(train),64))]
        settings['channel-scale']=max(float(np.sqrt(np.mean(powers))),1e-4)
    torch.manual_seed(cfg['training']['seed']);np.random.seed(cfg['training']['seed'])
    model=StaticConvNet(settings['width']).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=settings['lr']);channel=Channel(settings['channel-scale'])
    epoch=0;offset=0;best=float('inf');history=[];last=folder/'last.pt';stale=0;sums=0.;count=0
    if last.exists():
        state=torch.load(last,map_location='cpu',weights_only=False)
        if state['identity']!=identity:raise ValueError(f'Static baseline protocol changed: {folder}; use a new --tag')
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer']);restore_rng(state['rng'])
        epoch=state['epoch'];offset=state['offset'];best=state['best'];history=state['history'];stale=state['stale']
        sums=state.get('sums',0.);count=state.get('count',0)
    if (folder/'complete.json').exists():
        print(f'[baseline:{method}] already complete; reusing {folder / "model.pt"}',flush=True)
        return
    steps=max(1,int(np.ceil(len(train)/settings['batch-size'])))
    log_every=max(1,min(100,int(cfg['training'].get('log-every',20))))
    parameter_count=sum(p.numel() for p in model.parameters())
    print(f'[baseline:{method}] start device={device} model=StaticConvNet(width={settings["width"]}, '
          f'parameters={parameter_count:,}) train_windows={len(train)} validation_windows={len(val)} '
          f'batch_size={settings["batch-size"]} batches_per_epoch={steps} epochs={settings["epochs"]} '
          f'channel_training={settings["channel-training"]}',flush=True)
    if epoch or offset:
        print(f'[baseline:{method}] resume epoch={epoch + 1} offset={offset}/{len(train)} '
              f'best_validation_mse={best:.6g}',flush=True)
    stop=StopRequest();stop.install()
    def save():
        atomic_torch_save(dict(identity=identity,model=model.state_dict(),optimizer=optimizer.state_dict(),epoch=epoch,
            offset=offset,best=best,history=history,stale=stale,rng=rng_state(),settings=settings,sums=sums,count=count),last)
    saved_at=time.monotonic()
    try:
        while epoch<settings['epochs'] and stale<settings['patience']:
            train.epoch=epoch;model.train()
            if offset==0:sums=0.;count=0
            loader=DataLoader(train,batch_size=settings['batch-size'],sampler=CursorSampler(len(train),cfg['training']['seed']+epoch,True,offset),num_workers=0)
            for batch_index,batch in enumerate(loader,1):
                batch={k:v.to(device) for k,v in batch.items()}
                # Raw measurements retain their absolute amplitude: one fixed
                # train-fitted average scale, never packet-wise normalization.
                snr=float(np.random.uniform(cfg['training'].get('snr-min',0),cfg['training'].get('snr-max',10)))
                rss=channel(batch['rss']-.5,snr,noise=settings['channel-training'])[0]*settings['channel-scale']+.5
                x=raster(rss,batch['positions'],batch['heights'],batch['target'].shape[-2:])
                pred=model(x);weight=batch['valid'];loss=((pred-batch['target']).square()*weight).sum()/weight.sum().clamp_min(1)
                optimizer.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
                batch_loss=float(loss.detach());offset+=len(pred);sums+=batch_loss*len(pred);count+=len(pred)
                if batch_index==1 or batch_index%log_every==0 or batch_index==steps:
                    print(f'[baseline:{method}] epoch={epoch + 1}/{settings["epochs"]} '
                          f'batch={batch_index}/{steps} samples={offset}/{len(train)} '
                          f'loss={batch_loss:.6f}',flush=True)
                if time.monotonic()-saved_at>60:save();saved_at=time.monotonic()
                if stop.requested:save();raise KeyboardInterrupt('Baseline safely checkpointed; repeat train_baselines to resume')
            model.eval();error=0.;pixels=0
            # Same seeded validation channels each epoch; test is never loaded.
            with torch.random.fork_rng(devices=[device.index or 0] if device.type=='cuda' else []),torch.no_grad():
                torch.manual_seed(91231)
                for batch in DataLoader(val,batch_size=settings['batch-size'],num_workers=0):
                    batch={k:v.to(device) for k,v in batch.items()}
                    rss=channel(batch['rss']-.5,cfg['training']['validation-snr-db'],noise=settings['channel-training'])[0]*settings['channel-scale']+.5
                    pred=model(raster(rss,batch['positions'],batch['heights'],batch['target'].shape[-2:]))
                    error+=float(((pred-batch['target']).square()*batch['valid']).sum());pixels+=float(batch['valid'].sum())
            value=error/max(pixels,1);history.append(dict(epoch=epoch+1,train_mse=sums/max(count,1),validation_mse=value))
            if value<best:
                best=value;stale=0;atomic_torch_save(dict(model=model.state_dict(),identity=identity,settings=settings,epoch=epoch+1,validation_mse=value),folder/'model.pt')
            else:stale+=1
            epoch+=1;offset=0;sums=0.;count=0;write_csv(folder/'training_history.csv',history);save()
            print(f'[baseline:{method}] epoch={epoch}/{settings["epochs"]} validation RMSE={value**.5*(cfg["observations"]["db-max"]+120):.3f}dB',flush=True)
        save_json(folder/'complete.json',dict(identity=identity,epochs=epoch,best_validation_mse=best))
    except KeyboardInterrupt:
        save();raise
    finally:stop.close()


class StaticReceiver:
    """Shared flight interface. Current ConvNet, +5 s persistence (no forecast)."""
    def __init__(self,cfg,path,device,kriging_parameters=None):
        self.cfg=cfg;self.device=device;self.kriging=kriging_parameters
        saved=torch.load(path,map_location='cpu',weights_only=False)
        self.scale=saved['settings']['channel-scale'];self.radio=Channel(self.scale);self._clean_only=False
        self.net=StaticConvNet(saved['settings']['width']).to(device);self.net.load_state_dict(saved['model']);self.net.eval()
    def encode(self,rss):return rss-.5
    def predict_received(self,codes,positions,heights,flags):
        rss=codes[:,-1]*self.scale+.5;h,w=heights.shape[-2:];active=flags[:,-1]
        if self.kriging:
            values=rss[0][active[0]].cpu().numpy();yx=positions[0,-1][active[0]].cpu().numpy()
            if values.size:
                current=kriging(values,yx*np.array([h-1,w-1]),(h,w),self.cfg['data']['grid-spacing-m'],self.kriging['length'],self.kriging['nugget'])
                current=torch.from_numpy(current).to(codes)[None].clamp(0,1)
            else:current=torch.full((1,h,w),.5,device=self.device)
        else:current=self.net(raster(rss,positions[:,-1],heights,(h,w),active))
        maps=current[:,None].expand(-1,2,-1,-1)
        return dict(maps=maps,map_risk_db2=torch.zeros_like(maps),source_risk_map_m2=torch.zeros_like(maps),
            source_xy=codes.new_zeros(1,2,3,2),existence_logits=codes.new_full((1,2,3),-20),source_risk_m2=codes.new_zeros(1,2,3))
    def forward(self,rss,positions,heights,snr_db,noise=True,history_mask=None):
        code,_=self.radio(self.encode(rss),snr_db,noise)
        flags=torch.ones(code.shape[:-1],device=code.device,dtype=torch.bool)
        return self.predict_received(code,positions,heights,flags)
