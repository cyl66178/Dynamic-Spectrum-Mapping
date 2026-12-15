"""Single-stage joint training, atomic resume and reproducible held-out evaluation."""
from __future__ import annotations
import csv
import gc
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader,default_collate,Subset
from ..training.runtime import (atomic_torch_save,rng_state,restore_rng,CursorSampler,StopRequest,cuda_batch_size)
from .settings import VERSION,protocol,digest,save_json,task_checkpoint
from .data import Windows
from .timing import horizons,accumulated
from .model import MappingModel,task_loss
from .curriculum import channel_schedule,clip_gradients,forward_batch,full_training_epoch


def device_for(cfg):
    request=cfg['training']['device']
    if request=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA requested but this PyTorch cannot use CUDA')
    return torch.device('cuda' if request=='auto' and torch.cuda.is_available() else 'cpu' if request=='auto' else request)


def setup(cfg):
    t=cfg['training'];torch.set_num_threads(t['threads'])
    random.seed(t['seed']);np.random.seed(t['seed']);torch.manual_seed(t['seed'])
    if torch.cuda.is_available():torch.cuda.manual_seed_all(t['seed'])


def move(batch,device):return {k:v.to(device,non_blocking=True) for k,v in batch.items()}


def identity(cfg,dataset):
    # File mtimes and machine-specific paths do not change the training samples.
    manifest=dict(dataset.manifest,records=[{k:v for k,v in r.items() if k not in ['mtime_ns','size','path']}
        for r in dataset.manifest['records']])
    value=dict(protocol=protocol(cfg),data=manifest)
    if cfg.get('_codec_task'):value['codec_task']=cfg['_codec_task']
    for key in ('_transfer_initial','_semantic_initial'):
        if cfg.get(key):value[key]=cfg[key]['sha256']
    if cfg.get('_v3_replay_validation'):
        from .replay import ReplayFiles
        value['replay_validation']=ReplayFiles(cfg['_v3_replay_validation']).manifest
        value['adapt_freeze_encoder']=bool(cfg.get('_adapt_freeze_encoder'))
        value['adapt_stage']=cfg.get('_adapt_stage','')
        value['adapt_map_guard']=cfg.get('_adapt_max_map_mse_db2')
    return digest(value)


def initialize_weights(model,cfg):
    """Explicit new-run initialization; never inherit a stale sample cursor."""
    if cfg.get('_transfer_initial') or cfg.get('_semantic_initial'):
        from .codec import sha
        info=cfg.get('_transfer_initial') or cfg['_semantic_initial']
        if sha(info['path'])!=info['sha256']:raise ValueError('Immutable initialization checkpoint changed')
        saved=torch.load(info['path'],map_location='cpu',weights_only=False)
        old=saved['config']
        if old['model']!=cfg['model']:raise ValueError('Transfer requires identical architecture and model interfaces')
        for key in ('nx','ny','grid-spacing-m','receiver-height-m'):
            if old['data'][key]!=cfg['data'][key]:raise ValueError('Transfer grid/height mismatch: '+key)
        for key in ('history','memory-history','segment-samples','uavs','decision-interval-s'):
            if old['observations'].get(key)!=cfg['observations'].get(key):raise ValueError('Transfer observation interface mismatch: '+key)
        model.load_state_dict(saved['model'],strict=True)
        print(f'[transfer] exact weights from {info["path"]}; optimizer/cursor reset',flush=True)
        return
    if cfg.get('_codec_task'):
        from .codec import initialize_task
        initialize_task(model,cfg)
        return
    path=cfg['training'].get('initial-checkpoint','')
    if not path:return
    saved=torch.load(path,map_location='cpu',weights_only=False)
    expected=protocol(cfg);previous=protocol(saved['config'])
    for key in ['version','receiver_interface','data','observations','model','risk_field_radius_m']:
        if expected[key]!=previous[key]:
            raise ValueError(f'Initial checkpoint {key} differs; only matching model/data/observation protocols can initialize weights')
    model.load_state_dict(saved['model'])
    print(f'[initialize] weights from {path}; fresh optimizer, sample order and best-model comparison',flush=True)


def release_cuda(device):
    gc.collect()
    if device.type=='cuda':torch.cuda.empty_cache()


def evaluate(model,dataset,cfg,device,epoch,batches=0,seed=None,save_examples=None):
    # Evaluation need not use the larger training batch selected by the GPU probe.
    local=dict(cfg,training=dict(cfg['training']))
    local['training']['batch-size']=min(cfg['training']['batch-size'],cfg['training'].get('evaluation-batch-size',4))
    old=model.training
    while True:
        failed=False
        try:
            return _evaluate(model,dataset,local,device,epoch,batches,seed,save_examples)
        except torch.OutOfMemoryError:
            if local['training']['batch-size']==1:raise
            failed=True
        finally:model.train(old)
        if failed:
            local['training']['batch-size']=max(1,local['training']['batch-size']//2)
            release_cuda(device)
            print(f'[evaluation OOM] retrying with batch={local["training"]["batch-size"]}',flush=True)


def _evaluate(model,dataset,cfg,device,epoch,batches=0,seed=None,save_examples=None):
    old=model.training;model.eval();sums={};count=0;examples=0
    if batches:
        # Deterministic spread across all sequences/variants, rather than the
        # first single-source sequence alone. No random selection on each probe.
        total=min(len(dataset),batches*cfg['training'].get('checkpoint-validation-samples-per-batch',cfg['training']['batch-size']))
        ids=np.linspace(0,len(dataset)-1,total,dtype=int).tolist()
        dataset=Subset(dataset,ids)
    loader=DataLoader(dataset,batch_size=cfg['training']['batch-size'],shuffle=False,
                      num_workers=cfg['training']['workers'],generator=torch.Generator().manual_seed(6101))
    seed=cfg['training']['seed']+8101 if seed is None else seed
    devices=[device.index or 0] if device.type=='cuda' else []
    with torch.random.fork_rng(devices=devices),torch.inference_mode():
        torch.manual_seed(seed)
        if device.type=='cuda':torch.cuda.manual_seed_all(seed)
        for j,batch in enumerate(loader):
            batch=move(batch,device);n=len(batch['rss'])
            out=forward_batch(model,batch,cfg['training']['validation-snr-db'])
            _,metrics=task_loss(out,batch,cfg,epoch)
            for k,v in metrics.items():sums[k]=sums.get(k,0.)+float(v)*n
            truth=batch['target'];span=cfg['observations']['db-max']+120.
            for k,seconds in list(enumerate(horizons(cfg)))[1:]:
                mse=((out['maps'][:,0]-truth[:,k]).square()*batch['valid'][:,k]).sum()/batch['valid'][:,k].sum().clamp_min(1)
                key=f'persistence_mse_t{seconds}_db2';sums[key]=sums.get(key,0.)+float(mse)*span**2*n
            # Reliability bins: aggregate predicted/actual map errors without per-pixel files.
            err=(out['maps']-truth).square()*span**2
            p=out['map_risk_db2'];valid=batch['valid']>.5
            for lo,hi in [(0,4),(4,16),(16,64),(64,256),(256,float('inf'))]:
                mask=valid&(p>=lo)&(p<hi)
                prefix=f'riskbin_{lo}_{hi}'
                sums[prefix+'_count']=sums.get(prefix+'_count',0)+int(mask.sum())
                sums[prefix+'_predsum']=sums.get(prefix+'_predsum',0)+float(p[mask].sum())
                sums[prefix+'_errsum']=sums.get(prefix+'_errsum',0)+float(err[mask].sum())
            count+=n
            if save_examples is not None and examples<3:
                plot_example(out,batch,cfg,Path(save_examples)/f'example_{examples:02d}.png')
                examples+=1
    model.train(old)
    if not count:raise ValueError('Empty evaluation')
    result={k:v/count for k,v in sums.items() if not k.startswith('riskbin_')}
    result['samples']=count;result['risk_calibration']=[]
    for lo,hi in [(0,4),(4,16),(16,64),(64,256),(256,float('inf'))]:
        p=f'riskbin_{lo}_{hi}';n=sums.get(p+'_count',0)
        if n:result['risk_calibration'].append(dict(lower=lo,upper=None if hi==float('inf') else hi,count=n,
            predicted_db2=sums[p+'_predsum']/n,actual_db2=sums[p+'_errsum']/n))
    return result


def backward_batch(model,batch,cfg,device,epoch,snr):
    # Separate scope ensures failed-forward/backward activation references unwind
    # before the caller empties the allocator and rebuilds the sample loader.
    batch=move(batch,device)
    if cfg.get('_adapt_stage')=='risk':
        # Evaluation probes restore model.train(True); reassert fixed task
        # mode on every update so its dropout cannot move calibration targets.
        model.eval();model.map_risk.train();model.source_risk.train()
    noisy,_,_=channel_schedule(cfg,epoch)
    out=forward_batch(model,batch,snr,noise=noisy)
    loss,metrics=task_loss(out,batch,cfg,epoch)
    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite training loss')
    loss.backward();clip_gradients(model)
    return {k:float(v) for k,v in metrics.items()}


def plot_example(out,batch,cfg,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    span=cfg['observations']['db-max']+120.;world=cfg['data']['nx']*cfg['data']['grid-spacing-m']
    offsets=horizons(cfg)
    from .plot_scale import rss_limits
    rss_low,rss_high=rss_limits([batch['target'][0].detach().cpu().numpy()*span-120,
        out['maps'][0].detach().cpu().numpy()*span-120,batch['rss'][0].detach().cpu().numpy()*span-120])
    fig,axes=plt.subplots(4,len(offsets),figsize=(max(10,3.2*len(offsets)),13),constrained_layout=True)
    for k,seconds in enumerate(offsets):
        truth=batch['target'][0,k].detach().cpu().numpy()*span-120
        pred=out['maps'][0,k].detach().cpu().numpy()*span-120
        risk=out['map_risk_db2'][0,k].detach().cpu().numpy()
        for row,values in enumerate([truth,pred,np.sqrt(risk)]):
            im=axes[row,k].imshow(values,origin='lower',extent=[0,world,0,world],cmap='turbo' if row<2 else 'magma',
                vmin=rss_low if row<2 else 0,vmax=rss_high if row<2 else max(1,float(np.sqrt(risk).max())))
            axes[row,k].set_title(f'{["Truth","Prediction","Predicted RMSE risk"][row]} t+{seconds}s')
            fig.colorbar(im,ax=axes[row,k],shrink=.6)
        active=batch['active'][0,k]>.5
        p=batch['source'][0,k,active].detach().cpu().numpy()*world
        axes[0,k].scatter(p[:,0],p[:,1],c='black',marker='x')
        active=out['existence_logits'][0,k].sigmoid()>.5
        p=out['source_xy'][0,k,active].detach().cpu().numpy()*world
        r=out['source_risk_m2'][0,k,active].detach().cpu().numpy()
        axes[1,k].scatter(p[:,0],p[:,1],c='black',marker='x')
        for xy,v in zip(p,r):
            axes[1,k].add_patch(plt.Circle(xy,np.sqrt(v),fill=False,color='white',lw=1))
        source_field=out['source_risk_map_m2'][0,k].detach().cpu().numpy()
        im=axes[3,k].imshow(source_field,origin='lower',extent=[0,world,0,world],cmap='magma',vmin=0)
        axes[3,k].set_title(f'Source risk t+{seconds}s (m²)',fontsize=10)
        axes[3,k].scatter(p[:,0],p[:,1],c='cyan',marker='x')
        fig.colorbar(im,ax=axes[3,k],shrink=.6)
    fig.suptitle('Source crosses: true / predicted; white circles: predicted localization RMSE (m)',fontsize=12)
    path.parent.mkdir(parents=True,exist_ok=True);fig.savefig(path,dpi=130);plt.close(fig)
    np.savez_compressed(path.with_suffix('.npz'),
        forecast_seconds=np.asarray(offsets),
        true_maps_dbm=batch['target'][0].detach().cpu().numpy()*span-120,
        predicted_maps_dbm=out['maps'][0].detach().cpu().numpy()*span-120,
        map_risk_db2=out['map_risk_db2'][0].detach().cpu().numpy(),
        source_xy_m=out['source_xy'][0].detach().cpu().numpy()*world,
        source_risk_m2=out['source_risk_m2'][0].detach().cpu().numpy(),
        source_risk_map_m2=out['source_risk_map_m2'][0].detach().cpu().numpy(),
        source_exists=out['existence_logits'][0].sigmoid().detach().cpu().numpy(),
        rss=batch['rss'][0].detach().cpu().numpy(),positions=batch['positions'][0].detach().cpu().numpy(),
        heights=batch['heights'][0].detach().cpu().numpy(),age=out['age'][0].detach().cpu().numpy())
    if 'input_matrices' in out:
        values=out['input_matrices'][0].detach().cpu().numpy()
        np.save(path.with_name(path.stem+'_input_matrices.npy'),values)
        fig,axes=plt.subplots(1,3,figsize=(13,4),layout='constrained')
        rss=np.ma.masked_where(values[0]<0,values[0]*span-120)
        for ax,a,title,cmap in zip(axes,[rss,values[1]*cfg['observations']['memory-history']*5,
                values[2]*cfg['data']['receiver-height-m']],
                ['Accumulated RSS (dBm)','Actual observation age (s)','Building height (m)'],['turbo','magma','Greys']):
            im=ax.imshow(a,origin='lower',extent=[0,world,0,world],cmap=cmap,
                **({'vmin':rss_low,'vmax':rss_high} if title.startswith('Accumulated RSS') else {}))
            ax.set_title(title);fig.colorbar(im,ax=ax,shrink=.75)
        fig.savefig(path.with_name(path.stem+'_inputs.png'),dpi=130);plt.close(fig)


def score(metrics,cfg):
    # Checkpoint selection is the reported six-time map error, not an unrelated
    # mixture of map, count and source terms whose scales differ.
    if cfg.get('_v3_replay_validation'):
        return metrics['loss']
    return metrics['map_mse_db2']


def write_history(folder,history):
    if not history:return
    # Resumed checkpoints can contain rows written before new metrics existed.
    # Preserve every recorded column; DictWriter leaves missing old values blank.
    fields=list(dict.fromkeys(key for row in history for key in row))
    tmp=folder/'training_history.tmp.csv'
    with tmp.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(history)
    tmp.replace(folder/'training_history.csv')


def adaptation_parameters(model,cfg):
    """Explicit stage masks; ordinary V2/continuation training is unchanged."""
    if cfg.get('_adapt_freeze_encoder'):
        # Stored reference codes must remain in the same semantic coordinates.
        model.encoder.requires_grad_(False)
    if cfg.get('_adapt_stage')=='task':
        model.map_risk.requires_grad_(False);model.source_risk.requires_grad_(False)
    elif cfg.get('_adapt_stage')=='risk':
        for name,p in model.named_parameters():
            p.requires_grad_(name.startswith(('map_risk.','source_risk.')))


def validation_improved(metrics,best,cfg):
    return (score(metrics,cfg)<best and
            metrics['map_mse_db2']<=cfg.get('_adapt_max_map_mse_db2',float('inf')))


def train(cfg):
    if cfg.get('_mixed_live_config'):
        from .mixed_config import training_needed
        if not training_needed(cfg):
            print(f'[joint] complete; current settings already trained: {cfg["paths"]["run"]}',flush=True)
            return
    setup(cfg);tr=cfg['training'];device=device_for(cfg)
    training=Windows(cfg,'train');validation=Windows(cfg,'validation')
    if cfg.get('_replay_directory'):
        from .replay import ReplayMixture
        training=ReplayMixture(training,cfg['_replay_directory'],cfg.get('_replay_fraction',.5))
    if cfg.get('_v3_replay_validation'):
        from .replay import ReplayFiles
        validation=ReplayFiles(cfg['_v3_replay_validation'])
    key=identity(cfg,training)
    folder=Path(cfg['paths']['run'])/'joint';folder.mkdir(parents=True,exist_ok=True)
    model=MappingModel(cfg).to(device);model._clean_only=bool(cfg.get('_channel_clean_only',False))
    if cfg.get('_codec_task'):
        from .codec import freeze_task
        freeze_task(model)
    adaptation_parameters(model,cfg)
    opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=tr['lr'],weight_decay=tr['weight-decay'],foreach=False)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,patience=tr['lr-patience'],factor=.5)
    epoch=1;offset=0;sums={};count=0;history=[];best=float('inf');best_probe=float('inf');stale=0;probe_risk=False;best_risk=False
    last=folder/'last.pt';batch_size=tr['batch-size'];stop=StopRequest();stop.install();reconfigured=False;reprobe=False
    if last.exists() and tr['resume']:
        saved=torch.load(last,map_location='cpu',weights_only=False)
        if saved['identity']!=key:
            from .mixed_config import compatible_resume
            if not cfg.get('_mixed_live_config') or not compatible_resume(saved['config'],cfg):
                raise ValueError('Joint checkpoint protocol/data differs; use a new run folder. Old map/codec weights cannot resume this new architecture.')
            reconfigured=True
        model.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer']);scheduler.load_state_dict(saved['scheduler'])
        epoch=saved['epoch'];offset=saved['offset'];sums=saved['sums'];count=saved['count'];history=saved['history']
        best=saved['best'];best_probe=saved['best_probe'];stale=saved['stale']
        # Runtime batch changes are safe at a consumed-sample cursor, even mid-epoch.
        batch_size=min(saved['batch_size'],tr['auto-batch-max']) if tr['auto-batch-size'] else tr['batch-size']
        probe_risk=saved.get('probe_risk',False)
        best_risk=saved.get('best_risk',False)
        restore_rng(saved['rng']);print(f'[resume] epoch={epoch} consumed_samples={offset} batch={batch_size}',flush=True)
        if cfg.get('_mixed_live_config'):
            old=saved['config']['training']
            reconfigured=reconfigured or old['seed']!=tr['seed']
            reprobe=tr['auto-batch-size'] and any(old.get(k)!=tr.get(k) for k in
                ('auto-batch-size','auto-batch-max','auto-batch-memory-fraction'))
            # A JSON edit overrides the restored optimizer once. Unchanged
            # configured rates preserve any plateau decay already achieved.
            for option in ('lr','weight-decay'):
                if old[option]!=tr[option]:
                    for group in opt.param_groups:group[option.replace('-','_')]=tr[option]
                    print(f'[resume] {option}: {old[option]:g} -> {tr[option]:g}',flush=True)
            scheduler.patience=tr['lr-patience']
            if reconfigured:
                # A partial old sample cursor is not valid in a newly sampled
                # epoch. Keep weights/moments, restart that epoch's data pass.
                if offset:print('[resume] sampling settings changed; restarting current epoch with saved weights/optimizer',flush=True)
                offset=0;sums={};count=0;stale=0;best_probe=float('inf')
    elif last.exists():raise FileExistsError('Resume disabled but run/joint/last.pt exists; choose a new run directory')
    else:initialize_weights(model,cfg)
    if (not last.exists() or reprobe) and tr['auto-batch-size'] and device.type=='cuda':
        probe_sample=None
        if accumulated(cfg):
            for idx in np.linspace(len(training)-1,0,min(128,len(training)),dtype=int):
                candidate=training[int(idx)]
                if probe_sample is None or candidate['history_mask'].sum()>probe_sample['history_mask'].sum():probe_sample=candidate
                if int(probe_sample['history_mask'].sum())==cfg['observations']['memory-history']:break
        def make_batch(n):
            # Include mature histories, not only the first cold-start samples.
            if probe_sample is not None:return move(default_collate([probe_sample]*n),device)
            ids=np.linspace(0,len(training)-1,n,dtype=int)
            return move(default_collate([training[int(i)] for i in ids]),device)
        def step(batch):
            model.train();opt.zero_grad(set_to_none=True)
            out=forward_batch(model,batch,tr['snr-min'])
            loss,_=task_loss(out,batch,cfg,tr['risk-warmup-epochs']+1);loss.backward();opt.step()
        batch_size,report=cuda_batch_size(model,[opt],make_batch,step,device,
            maximum=tr['auto-batch-max'],memory_fraction=tr['auto-batch-memory-fraction'])
        save_json(folder/'batch_probe.json',report)
    tr['batch-size']=batch_size
    save_json(folder/'config.json',cfg)
    channel_label='clean RSS (no channel noise)' if cfg.get('_channel_clean_only',False) else 'Rayleigh+AWGN'
    print(f'[joint] train={len(training)} validation={len(validation)} device={device} channel={channel_label}; no packet loss; forecast_seconds={horizons(cfg)}',flush=True)
    joint_codec=(cfg['model'].get('semantic-interface')=='task_features_jscc_v1' and
                 cfg['model'].get('jscc',{}).get('joint-training',False))
    print(f'[joint] architecture={cfg["model"]["architecture"]} parameters={sum(p.numel() for p in model.parameters()):,}; trainable={sum(p.numel() for p in model.parameters() if p.requires_grad):,}; frozen_task={bool(cfg.get("_codec_task")) and not joint_codec}; joint_codec={joint_codec}',flush=True)
    if cfg['model']['architecture']=='rss_transformer_convgru_v6':
        if cfg['model'].get('semantic-interface')=='task_features_jscc_v1' and cfg['model']['receiver-input']=='semantic':
            print(f'[inputs] {model.samples} RSS -> {model.dim} real coordinates / {model.dim//2} complex symbols -> '
                  f'geometry-aware {model.feature_channels}-channel features; no RSS reconstruction; '
                  f'Transformer + spatial ConvGRU; max history={model.capacity*5}s',flush=True)
        else:
            print(f'[inputs] RSS/age/buildings [B,T,3,H,W]; Transformer + spatial ConvGRU; max history={cfg["observations"]["memory-history"]*5}s; receiver={cfg["model"]["receiver-input"]}',flush=True)
    elif accumulated(cfg):
        print(f'[memory] recent={cfg["observations"]["history"]*5}s; retained={cfg["observations"]["memory-history"]*5}s; cold-start samples from 5s; padded history masked',flush=True)
    print(f'[joint] full-grid ordered features; {model.side}x{model.side} history tokens; ConvGRU forecasts; GRU chunk={model.gru_chunk}; activation checkpointing={model.activation_checkpointing}; SNR={tr["snr-min"]}..{tr["snr-max"]}dB',flush=True)
    def payload():
        return dict(version=VERSION,identity=key,config=cfg,model=model.state_dict(),optimizer=opt.state_dict(),
            scheduler=scheduler.state_dict(),epoch=epoch,offset=offset,sums=sums,count=count,
            history=history,best=best,best_probe=best_probe,stale=stale,batch_size=batch_size,rng=rng_state(),probe_risk=probe_risk,best_risk=best_risk)
    def save_best(metrics,kind,filename='model.pt'):
        if cfg.get('_v3_replay_validation') and kind=='full_validation_map_mse':kind='fixed_replay_validation_loss_with_map_guard'
        atomic_torch_save(dict(version=VERSION,config=cfg,identity=key,model=model.state_dict(),
            epoch=epoch,validation=metrics,selection=kind,risk_trained=epoch>tr['risk-warmup-epochs'],
            curriculum_complete=epoch>=full_training_epoch(cfg)),folder/filename)
    def consider(probe):
        nonlocal best_probe,probe_risk
        risk_now=epoch>=full_training_epoch(cfg)
        if risk_now and not probe_risk:best_probe=float('inf')
        value=score(probe,cfg)
        if value<best_probe:
            best_probe=value;probe_risk=risk_now;save_best(probe,'fixed_validation_subset','model_probe.pt')
            # An interrupted first epoch still has a usable, honestly labelled
            # model. Once a full validation exists, subset probes cannot replace it.
            if best==float('inf'):save_best(probe,'provisional_fixed_validation_subset')
    saved_at=time.monotonic();last_probe_offset=offset
    # Keep best-checkpoint selection on a fixed number of validation samples even
    # when evaluation or training batches shrink. Persist across new snapshots.
    tr['checkpoint-validation-samples-per-batch']=tr.get('checkpoint-validation-samples-per-batch',
        saved.get('config',{}).get('training',{}).get('checkpoint-validation-samples-per-batch',saved['batch_size']) if last.exists() else batch_size)
    try:
        if reconfigured:
            from .mixed_config import refresh_best
            best,best_risk=refresh_best(model,validation,cfg,device,folder,key,epoch)
            scheduler.best=best;scheduler.num_bad_epochs=0
            atomic_torch_save(payload(),last)
            save_json(folder/'configuration_update.json',dict(identity=key,epoch=epoch,train_windows=len(training),
                validation_windows=len(validation),lr=opt.param_groups[0]['lr'],note='weights/optimizer retained; best model revalidated'))
        if epoch<=tr['epochs']:(folder/'training_complete.json').unlink(missing_ok=True)
        if cfg.get('_retain_initial_best') and not last.exists():
            initial=evaluate(model,validation,cfg,device,full_training_epoch(cfg))
            best=score(initial,cfg);best_risk=True
            save_best(initial,'full_validation_map_mse')
            save_json(folder/'initial_validation.json',initial)
        while epoch<=tr['epochs']:
            if hasattr(training,'set_epoch'):training.set_epoch(epoch)
            model.train()
            if cfg.get('_adapt_stage')=='risk':
                # Fixed task outputs and risk targets during calibration.
                model.eval();model.map_risk.train();model.source_risk.train()
            noisy,low,high=channel_schedule(cfg,epoch)
            sampler=CursorSampler(len(training),tr['seed']+epoch,offset=offset)
            loader=DataLoader(training,batch_size=batch_size,sampler=sampler,num_workers=tr['workers'],
                pin_memory=device.type=='cuda',generator=torch.Generator().manual_seed(tr['seed']+epoch+9090))
            print(f'epoch={epoch:03d}/{tr["epochs"]} resumed_samples={offset}/{len(training)} channel={"Rayleigh+AWGN" if noisy else "noiseless warm-up"} SNR={low:g}..{high:g}',flush=True)
            retry_batch=False
            for j,batch in enumerate(loader):
                n=len(batch['rss']);opt.zero_grad(set_to_none=True);before=rng_state()
                snr=float(np.random.uniform(low,high))
                try:
                    metrics=backward_batch(model,batch,cfg,device,epoch,snr)
                except torch.OutOfMemoryError:
                    if batch_size==1:raise
                    retry_batch=True
                if retry_batch:
                    opt.zero_grad(set_to_none=True);restore_rng(before)
                    batch_size=max(1,batch_size//2);tr['batch-size']=batch_size
                    release_cuda(device);save_json(folder/'config.json',cfg)
                    atomic_torch_save(payload(),last)
                    print(f'[training OOM] batch reduced to {batch_size}; retrying from consumed sample {offset}',flush=True)
                    break
                opt.step()
                offset+=n;count+=n
                for k,v in metrics.items():sums[k]=sums.get(k,0.)+float(v)*n
                if j==0 or (j+1)%tr['log-every']==0:
                    print(f'  batch={(offset+batch_size-1)//batch_size} samples={offset}/{len(training)} loss={metrics["loss"]:.5f} currentRMSE={metrics["map_mse_t0_db2"]**.5:.3f}dB',flush=True)
                del batch
                checkpoint=((offset-last_probe_offset)>=tr['save-every-batches']*batch_size or time.monotonic()-saved_at>=tr['save-every-seconds'])
                if checkpoint or stop.requested:
                    if not stop.requested:
                        probe=evaluate(model,validation,cfg,device,epoch,tr['checkpoint-validation-batches'])
                        consider(probe)
                    atomic_torch_save(payload(),last);saved_at=time.monotonic();last_probe_offset=offset
                if stop.requested:
                    # A short fixed validation makes a first interrupted run usable downstream.
                    probe=evaluate(model,validation,cfg,device,epoch,tr['checkpoint-validation-batches']);consider(probe)
                    atomic_torch_save(payload(),last)
                    print('[saved] interrupted safely; last.pt resumes this batch cursor; model.pt is a validated checkpoint',flush=True)
                    return
                if tr['limit-batches'] and j+1>=tr['limit-batches']:break
            if retry_batch:continue
            val=evaluate(model,validation,cfg,device,epoch)
            row={'epoch':epoch}
            if cfg.get('_mixed_live_config'):
                row.update(learning_rate=opt.param_groups[0]['lr'],train_windows=len(training),validation_windows=len(validation))
            row.update({'train_'+k:v/max(1,count) for k,v in sums.items()})
            row.update({'val_'+k:v for k,v in val.items() if isinstance(v,(float,int))})
            history.append(row);write_history(folder,history)
            eligible=epoch>=full_training_epoch(cfg)
            current=score(val,cfg)
            # Once risks start learning, replace any warm-up-only best snapshot.
            if eligible and not best_risk:best=float('inf');stale=0
            if validation_improved(val,best,cfg):
                best=current;stale=0;best_risk=eligible;save_best(val,'full_validation_map_mse')
            else:stale+=1
            probe=evaluate(model,validation,cfg,device,epoch,tr['checkpoint-validation-batches'])
            consider(probe)
            if eligible:scheduler.step(current)
            print(f'epoch={epoch:03d} currentRMSE={val["map_mse_t0_db2"]**.5:.3f}dB futureRMSE='+
                  '/'.join(f'{val[f"map_mse_t{k}_db2"]**.5:.3f}' for k in horizons(cfg)[1:])+
                  f' sourceRMSE={val["source_mse_m2"]**.5:.2f}m countMAE={val["count_mae"]:.3f} risk={"ON" if eligible else "warmup"}',flush=True)
            if cfg.get('_mixed_live_config'):print(f'[optimizer] lr={opt.param_groups[0]["lr"]:g}',flush=True)
            epoch+=1;offset=0;sums={};count=0;last_probe_offset=0
            atomic_torch_save(payload(),last)
            if eligible and stale>=tr['early-stop-patience'] and epoch>tr['risk-warmup-epochs']+tr['minimum-risk-epochs']:
                print('[early-stop] validation task score did not improve',flush=True);break
        completion=dict(identity=key,epochs=len(history))
        completion['best_validation_loss' if cfg.get('_v3_replay_validation') else 'best_validation_mse_db2']=best
        if cfg.get('_mixed_live_config'):
            from .mixed_config import training_plan
            completion['plan_signature']=training_plan(cfg)
        save_json(folder/'training_complete.json',completion)
    finally:stop.close()


def inference_settings(cfg):
    """Restore the trained protocol for evaluation, keeping local paths and run controls."""
    import copy
    cfg=copy.deepcopy(cfg)
    path=task_checkpoint(cfg)
    if not path.exists():raise FileNotFoundError(f'No trained joint checkpoint: {path}')
    payload=torch.load(path,map_location='cpu',weights_only=False)
    if payload.get('version')!=VERSION:raise ValueError('Incompatible joint checkpoint version')
    saved=payload['config'];changes=[]
    cfg['_channel_clean_only']=bool(saved.get('_channel_clean_only',False))
    cfg['_channel_training']=bool(saved.get('_channel_training',False))
    budgets={k:cfg['observations'].get(k) for k in ('path-variants','windows-per-epoch','evaluation-windows')}
    for section in ['data','observations','model']:
        if cfg[section]!=saved[section]:changes.append(section)
        cfg[section]=copy.deepcopy(saved[section])
    if cfg.get('_mixed_live_config'):cfg['observations'].update({k:v for k,v in budgets.items() if v is not None})
    # Preserve execution settings such as CPU/GPU, threads and test batch size.
    for key in protocol(saved)['training']:cfg['training'][key]=saved['training'][key]
    if cfg['online']['source-region-radius-m']!=saved['online']['source-region-radius-m']:
        raise ValueError('Source risk radius differs from training; restore online.source-region-radius-m')
    if changes:print('[evaluation] using checkpoint settings for '+', '.join(changes)+'; local paths and online/search controls retained',flush=True)
    return cfg


def load_model(cfg,device):
    p=task_checkpoint(cfg)
    if not p.exists():raise FileNotFoundError(f'No trained joint checkpoint: {p}')
    payload=torch.load(p,map_location='cpu',weights_only=False)
    if payload.get('version')!=VERSION:raise ValueError('Legacy checkpoint cannot be used by the new joint workflow')
    if protocol(payload['config'])!=protocol(cfg):
        from .mixed_config import compatible_task
        if not cfg.get('_mixed_live_config') or not compatible_task(payload['config'],cfg):
            raise ValueError('Model/data/communication settings differ from the joint checkpoint')
    model=MappingModel(cfg).to(device);model._clean_only=bool(payload['config'].get('_channel_clean_only',False));model.load_state_dict(payload['model']);model.eval()
    return model,payload


def test(cfg):
    cfg=inference_settings(cfg)
    setup(cfg);device=device_for(cfg);model,payload=load_model(cfg,device)
    data=Windows(cfg,'test');folder=Path(cfg['paths']['run'])/'test'
    result=evaluate(model,data,cfg,device,payload['epoch'],save_examples=folder)
    save_json(folder/'metrics.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='risk_calibration'},indent=2),flush=True)
    return result
