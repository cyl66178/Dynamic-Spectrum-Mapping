"""Task JSCC joint training, optional raw initialization, and legacy adaptation."""
import copy
import hashlib
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader,Subset
from .settings import ROOT,save_json,digest,protocol
from .data import Windows
from .model import MappingModel
from .train import setup,device_for,move,train,identity
from ..training.runtime import atomic_torch_save,StopRequest,CursorSampler,rng_state,restore_rng


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def project_path(value):
    p=Path(value);p=(p if p.is_absolute() else ROOT/p).resolve()
    if not p.is_relative_to(ROOT.resolve()):raise ValueError('Workflow paths must remain within project')
    return p


def stage_config(base,stage):
    """Base raw protocol is unchanged. Only downstream run controls differ."""
    cfg=copy.deepcopy(base);w=base['workflow']
    if stage=='raw':return cfg
    cfg['paths']['run']=str(project_path(w['semantic-run']))
    cfg['model']['receiver-input']='semantic'
    cfg['training'].update(w['codec']['task-training'])
    if w['codec'].get('interface')=='task_features_jscc_v1':
        cfg['model']['semantic-interface']='task_features_jscc_v1'
        cfg['model']['jscc']=copy.deepcopy(w['codec']['jscc'])
        cfg['training']['rss-reconstruction-weight']=0.
    cfg['training']['initial-checkpoint']=''
    cfg['_channel_clean_only']=False
    if cfg['model'].get('semantic-interface')!='task_features_jscc_v1':
        cfg['_codec_warmup_epochs']=w['codec']['warmup-epochs']
    if 'mixed-experiment' in base:cfg.pop('_transfer_initial',None)
    # Existing observation manifest can be reused only with identical protocol.
    from .settings import validate
    validate(cfg)
    return cfg


def freeze_task(model):
    """Configure trainable parameters; legacy codecs retain their frozen task."""
    model._codec_task=True
    if model.cfg['model'].get('semantic-interface')=='task_features_jscc_v1':
        from .task_jscc import FRONTEND
        joint=model.cfg['model']['jscc'].get('joint-training',False)
        for name,p in model.named_parameters():
            p.requires_grad_(not name.startswith('fine_branch.') if joint
                             else name.startswith(FRONTEND+('map_risk.','source_risk.')))
        return
    for name,p in model.named_parameters():
        p.requires_grad_(name.startswith(('encoder.','rss_decoder.','map_risk.','source_risk.')))


def initialize_task(model,cfg):
    if cfg['model'].get('semantic-interface')=='task_features_jscc_v1':
        if cfg['model']['jscc'].get('initialization','raw')=='scratch':
            print('[JSCC] random task/codec initialization; end-to-end joint training',flush=True)
            return
        raw=Path(cfg['paths']['run'])/'inputs/raw_model.pt'
        if sha(raw)!=cfg['_codec_task']['raw_sha256']:raise ValueError('Raw initialization snapshot changed')
        saved=torch.load(raw,map_location='cpu',weights_only=False)
        if saved['config']['model']['receiver-input']!='raw':raise ValueError('JSCC teacher must be a raw RSS model')
        from .task_jscc import FRONTEND
        result=model.load_state_dict(saved['model'],strict=False)
        if result.unexpected_keys or any(not k.startswith(FRONTEND) for k in result.missing_keys):
            raise ValueError(f'JSCC backbone transfer mismatch: {result}')
        mode=('end-to-end task/codec joint training' if cfg['model']['jscc'].get('joint-training',False)
              else 'frozen task adaptation')
        print(f'[JSCC] raw backbone loaded exactly; {mode}; no RSS reconstruction',flush=True)
        return
    folder=Path(cfg['paths']['run']);raw=folder/'inputs/raw_model.pt';warm=folder/'codec_warmup/model.pt'
    if sha(raw)!=cfg['_codec_task']['raw_sha256'] or sha(warm)!=cfg['_codec_task']['warm_sha256']:
        raise ValueError('Frozen raw/codec warm-up checkpoint changed')
    weights=torch.load(raw,map_location='cpu',weights_only=False)['model']
    result=model.load_state_dict(weights,strict=False)
    if result.unexpected_keys or any(not k.startswith(('encoder.','rss_decoder.')) for k in result.missing_keys):
        raise ValueError(f'Raw task architecture mismatch: {result}')
    state=torch.load(warm,map_location='cpu',weights_only=False)
    model.encoder.load_state_dict(state['encoder']);model.rss_decoder.load_state_dict(state['decoder'])
    print('[codec] raw task weights loaded exactly; only codec and detached risk heads train',flush=True)


def warmup(cfg):
    """Train only packet reconstruction. Cursor/RNG saved for interruption recovery."""
    setup(cfg);device=device_for(cfg);w=cfg['workflow']['codec'];root=Path(cfg['paths']['run'])/'codec_warmup'
    root.mkdir(parents=True,exist_ok=True)
    model=MappingModel(cfg).to(device)
    parameters=list(model.encoder.parameters())+list(model.rss_decoder.parameters())
    opt=torch.optim.AdamW(parameters,lr=w['warmup-lr'])
    data=Windows(cfg,'train');valid=Windows(cfg,'validation')
    def subset(ds,n):return Subset(ds,np.linspace(0,len(ds)-1,min(n,len(ds)),dtype=int).tolist())
    data=subset(data,w['warmup-windows']);valid=subset(valid,w['warmup-validation-windows'])
    key=digest(dict(protocol=protocol(cfg),raw=sha(Path(cfg['paths']['run'])/'inputs/raw_model.pt'),
        manifest=data.dataset.manifest,warmup={k:v for k,v in w.items() if k.startswith('warmup-')}))
    last=root/'last.pt';epoch=1;offset=0;best=float('inf');history=[];sums=0.;count=0
    if last.exists():
        state=torch.load(last,map_location='cpu',weights_only=False)
        changed=state['identity']!=key
        if changed and not cfg.get('_mixed_live_config'):raise ValueError('Codec warm-up settings/data changed; use a new semantic run')
        if changed and state.get('config'):
            from .mixed_config import compatible_task
            if not compatible_task(state['config'],cfg):raise ValueError('Codec warm-up task changed; use a new experiment.root')
        model.encoder.load_state_dict(state['encoder']);model.rss_decoder.load_state_dict(state['decoder'])
        opt.load_state_dict(state['optimizer']);restore_rng(state['rng'])
        epoch=state['epoch'];offset=state['offset'];best=state['best'];history=state['history']
        sums=state['sums'];count=state['count']
        if changed:
            offset=0;sums=0.;count=0
            if epoch<=w['warmup-epochs']:best=float('inf')
            for group in opt.param_groups:group['lr']=w['warmup-lr']
            print('[codec warm-up] current JSON applied; retaining codec weights/optimizer, restarting partial data pass',flush=True)
    stop=StopRequest();stop.install()
    def payload():return dict(identity=key,config=cfg,encoder=model.encoder.state_dict(),decoder=model.rss_decoder.state_dict(),
        optimizer=opt.state_dict(),epoch=epoch,offset=offset,best=best,history=history,sums=sums,count=count,rng=rng_state())
    def loss_for(batch,snr,noise):
        # Discard left-padding before encoding; no map/Transformer computation.
        rss=batch['rss'][batch['history_mask'].bool()].reshape(-1,model.samples)
        code,_=model.receive(rss,snr,noise)
        return (model.rss_decoder(code)-rss).square().mean()
    try:
        if epoch<=w['warmup-epochs']:(root/'complete.json').unlink(missing_ok=True)
        if last.exists() and changed and epoch>w['warmup-epochs']:
            # Keep an already completed warm-up's best weights. Recompute its
            # identity for the current sampling budget, without extra epochs.
            atomic_torch_save(payload(),last)
        while epoch<=w['warmup-epochs']:
            loader=DataLoader(data,batch_size=w['warmup-batch-size'],sampler=CursorSampler(len(data),cfg['training']['seed']+epoch,offset=offset),
                num_workers=cfg['training']['workers'],generator=torch.Generator().manual_seed(700+epoch))
            model.train();noisy=epoch>w['warmup-clean-epochs']
            for batch in loader:
                batch=move(batch,device);n=len(batch['rss']);opt.zero_grad(set_to_none=True)
                snr=float(np.random.uniform(cfg['training']['snr-min'],cfg['training']['snr-max']))
                loss=loss_for(batch,snr,noisy)
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite codec warm-up loss')
                loss.backward();torch.nn.utils.clip_grad_norm_(parameters,1.);opt.step()
                offset+=n;sums+=float(loss.detach())*n;count+=n
                atomic_torch_save(payload(),last)
                if stop.requested:return False
            model.eval();values=[]
            devices=[device.index or 0] if device.type=='cuda' else []
            with torch.random.fork_rng(devices=devices),torch.no_grad():
                torch.manual_seed(811)
                for batch in DataLoader(valid,batch_size=w['warmup-batch-size'],num_workers=0):
                    batch=move(batch,device)
                    values.append((float(loss_for(batch,cfg['training']['validation-snr-db'],True)),len(batch['rss'])))
            val=sum(v*n for v,n in values)/sum(n for _,n in values)
            history.append(dict(epoch=epoch,train_rss_mse=sums/max(count,1),val_rss_mse=val))
            if val<best:best=val;atomic_torch_save(payload(),root/'model.pt')
            save_json(root/'history.json',history)
            print(f'[codec warm-up] epoch={epoch} val RSS RMSE={val**.5*(cfg["observations"]["db-max"]+120):.3f}dB',flush=True)
            epoch+=1;offset=0;sums=0.;count=0;atomic_torch_save(payload(),last)
        save_json(root/'complete.json',dict(identity=key,epochs=len(history),best_validation_rss_mse=best))
        return True
    finally:stop.close()


def train_codec(base):
    cfg=stage_config(base,'semantic');root=Path(cfg['paths']['run']);pin=root/'inputs/raw_model.pt'
    raw=Path(base['paths']['run'])/'joint/model.pt'
    if (cfg['model'].get('semantic-interface')=='task_features_jscc_v1' and
            cfg['model']['jscc'].get('initialization','raw')=='scratch'):
        cfg['_codec_task']=dict(version='task_features_jscc_v1',initialization='scratch')
        save_json(root/'inputs/provenance.json',dict(initialization='scratch',raw_weights_loaded=False))
        return train(cfg)
    def check_raw(saved):
        if base.get('_mixed_live_config'):
            from .mixed_config import compatible_task
            if not compatible_task(base,saved['config']):raise ValueError('Raw task changed; use a new experiment.root')
            old_sha=saved['config'].get('_mixed_dataset_sha')
            if old_sha and old_sha!=base.get('_mixed_dataset_sha'):raise ValueError('Pinned raw dataset changed')
        else:
            if protocol(base)!=protocol(saved['config']):raise ValueError('Raw checkpoint settings differ from the workflow base configuration')
            if saved.get('identity')!=identity(base,Windows(base,'train')):raise ValueError('Raw checkpoint observation dataset differs')
    if not pin.exists():
        if not raw.exists():raise FileNotFoundError(f'Finish or validate the raw model first: {raw}')
        saved=torch.load(raw,map_location='cpu',weights_only=False)
        if saved['config']['model'].get('receiver-input')!='raw':raise ValueError('Expected an uncompressed RSS base model')
        check_raw(saved)
        # Atomic byte-for-byte copy, never modify the base checkpoint/run.
        import shutil
        pin.parent.mkdir(parents=True,exist_ok=True);temp=pin.with_suffix('.tmp');shutil.copy2(raw,temp);temp.replace(pin)
    pinned=torch.load(pin,map_location='cpu',weights_only=False)
    check_raw(pinned)
    if raw.exists() and sha(raw)!=sha(pin):print('[codec] original raw checkpoint changed; continuing with immutable raw snapshot',flush=True)
    save_json(root/'inputs/provenance.json',dict(raw_sha256=sha(pin),raw_epoch=pinned['epoch'],source=str(raw)))
    if cfg['model'].get('semantic-interface')=='task_features_jscc_v1':
        cfg['_codec_task']=dict(version='task_features_jscc_v1',raw_sha256=sha(pin))
        objective=('task losses + optional feature alignment' if cfg['model']['jscc']['feature-alignment-weight']>0
                   else 'end-to-end task losses; no teacher alignment')
        print(f'[JSCC] {objective}; clean warm-up then Rayleigh+AWGN curriculum; RSS warm-up skipped',flush=True)
        return train(cfg)
    if not warmup(cfg):
        print('[codec] warm-up interrupted and saved; repeat train_codec to resume',flush=True);return
    cfg['_codec_task']=dict(version=1,raw_sha256=sha(pin),warm_sha256=sha(root/'codec_warmup/model.pt'))
    train(cfg)
