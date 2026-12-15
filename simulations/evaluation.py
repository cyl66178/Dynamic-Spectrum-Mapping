"""Paired held-out windows, calibrated baselines, risk diagnostics and maps."""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import torch
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr
from closedloop2d.e2e.data import Windows
from closedloop2d.e2e.settings import save_json
from closedloop2d.e2e.timing import horizons
from .common import (LABELS,load_bundle,methods_available,sample_indices,sequence_names,
    dataset_signature,write_csv,clustered_interval,cached_result,store_result)
from .style import curve,finish,maps_panel
from .models import Channel,calibration_records
from .interpolation import kriging,tune


def source_statistics(out,batch,cfg):
    world=cfg['data']['nx']*cfg['data']['grid-spacing-m']
    xy=out['source_xy'][0].detach().cpu().numpy()*world
    truth=batch['source'].numpy()*world;active=batch['active'].numpy()>.5
    present=out['existence_logits'][0].sigmoid().detach().cpu().numpy()>.5
    risk=out['source_risk_m2'][0].detach().cpu().numpy()
    squared=[];risks=[];misses=0;false=0;gt_count=0
    for k in range(len(truth)):
        p=np.flatnonzero(present[k]);g=np.flatnonzero(active[k]);gt_count+=len(g)
        misses+=max(0,len(g)-len(p));false+=max(0,len(p)-len(g))
        if len(p) and len(g):
            costs=((xy[k,p][:,None,:]-truth[k,g][None,:,:])**2).sum(-1)
            a,b=linear_sum_assignment(costs)
            squared.extend(costs[a,b].tolist());risks.extend(risk[k,p[a]].tolist())
    return {'source_mse_m2':float(np.mean(squared)) if squared else None,
            'source_missed':misses,'source_false':false,'source_truth_count':gt_count,
            'count_mae':float(np.abs(present.sum(-1)-active.sum(-1)).mean())},risks,squared


def selected_indices(data,cfg,sim):
    ids=sample_indices(data,sim['evaluation']['windows-per-sequence'],sim['evaluation']['max-sequences'])
    name=sequence_names(data,1)[0]
    group=[(i,int(data.variant(n,v)['end_frames'][j])) for i,(n,v,j) in enumerate(data.refs) if n==name and v==0]
    snapshots={}
    for desired in sim['evaluation']['snapshot-times-s']:
        index,end=min(group,key=lambda r:abs(r[1]-desired));snapshots[index]=end
    return sorted(set(ids)|set(snapshots)),snapshots,set(ids)


def evaluate(cfg,sim,root,device,methods,mode='evaluate'):
    folder=root/mode;folder.mkdir(parents=True,exist_ok=True)
    methods=methods_available(cfg,methods,folder)
    if not methods:raise ValueError('No requested checkpoint exists. Train it before evaluation.')
    # The main checkpoint defines the actual trained protocol, not current JSON guesses.
    _,cfg,_,_=load_bundle(cfg,'semantic',device)
    if 'workflow' in cfg:LABELS['raw']='Raw RSS reference (ideal link)'
    offsets=horizons(cfg)
    data=Windows(cfg,sim['evaluation']['split']);indices,snapshots,metric_ids=selected_indices(data,cfg,sim)
    points=([(ch,snr) for ch in sim['evaluation']['channels'] for snr in sim['evaluation']['snr-db']]
            if mode=='snr' else [('rayleigh',cfg['training']['validation-snr-db'])])
    signature=dataset_signature(cfg,sim['evaluation']['split']);all_rows=[];pictures={};risk_rows=[]
    span=cfg['observations']['db-max']+120.;d=cfg['data'];world=d['nx']*d['grid-spacing-m']
    for method in methods:
        if method=='kriging':
            params=tune(Windows(cfg,'validation'),cfg,sim,root)
            records=calibration_records(cfg,sim['baseline-training']['calibration-windows'])
            radio=Channel(float((2*(records-.5).square().mean()).clamp_min(1e-8).sqrt()));model=None;sha='ordinary-kriging'
        else:model,local,saved,sha=load_bundle(cfg,method,device)
        for channel,snr in points:
            ideal_raw=model is not None and getattr(model,'raw_reference',False)
            if model is not None:
                # Production radio replaced by the exactly equivalent extension
                # only within this evaluation model; AWGN is a labelled test.
                if not ideal_raw:
                    scale=getattr(model.radio,'scale',None);model.radio=Channel(scale,channel)
                    if mode=='snr':model._clean_only=False
            else:radio.channel=channel
            for seed in sim['evaluation']['seeds']:
                path=folder/f'{method}_{channel}_snr{snr:g}_seed{seed}.json'
                context={'checkpoint':sha,'data':signature,'indices':indices,'seed':seed,'snr':snr,
                         'channel':channel,'mode':mode,'ideal_raw':ideal_raw,'kriging':params if model is None else None}
                previous=cached_result(path,context)
                array_file=path.with_suffix('.npz')
                if previous and array_file.exists():
                    all_rows.extend(previous['rows']);risk_rows.extend(previous.get('risk_rows',[]))
                    with np.load(array_file) as arrays:
                        for key in arrays.files:pictures[f'{method}:{key}']=arrays[key]
                    continue
                rows=[];local_risks=[];arrays={}
                for number,index in enumerate(indices):
                    batch=data[index];name,variant,j=data.refs[index];end=int(data.variant(name,variant)['end_frames'][j])
                    torch.manual_seed(seed+index);rng=np.random.default_rng(seed+index)
                    if device.type=='cuda':torch.cuda.manual_seed_all(seed+index)
                    gt=batch['target'].numpy()*span-120;valid=batch['valid'].numpy()>0
                    if model is None:
                        rss=batch['rss'][-1]
                        received,_=radio((rss-.5).to(device),snr)
                        sensed=(received.cpu().numpy()*radio.scale+.5)*span-120
                        yx=np.rint(batch['positions'][-1].numpy()*[d['ny']-1,d['nx']-1]).astype(int)
                        current=kriging(sensed,yx,gt.shape[-2:],d['grid-spacing-m'],params['length'],params['nugget'],sim['kriging']['query-chunk'])
                        pred=np.repeat(np.clip(current,-120,cfg['observations']['db-max'])[None],len(offsets),axis=0);out=None
                    else:
                        with torch.inference_mode():
                            extra={'history_mask':batch['history_mask'][None].to(device)} if 'history_mask' in batch else {}
                            out=model(batch['rss'][None].to(device),batch['positions'][None].to(device),batch['heights'][None].to(device),snr,**extra)
                        pred=out['maps'][0].cpu().numpy()*span-120
                    if index in metric_ids:
                        mse=[float(np.mean((pred[k][valid[k]]-gt[k][valid[k]])**2)) for k in range(len(offsets))]
                        row={'method':method,'channel':channel,'snr_db':snr,'ideal_raw':ideal_raw,'seed':seed,'sequence':name,
                             'variant':variant,'time_s':end,'mean_mse_db2':float(np.mean(mse)),
                             'complex_uses_per_packet':(cfg['observations']['segment-samples'] if method in ['raw','cnn_gru','kriging'] else cfg['model']['semantic-dim'])/2}
                        row.update({f'mse_t{seconds}_db2':mse[k] for k,seconds in enumerate(offsets)})
                        row.update({f'persistence_t{seconds}_db2':float(np.mean((pred[0][valid[k]]-gt[k][valid[k]])**2)) for k,seconds in list(enumerate(offsets))[1:]})
                        if out is not None:
                            source,srisk,serror=source_statistics(out,batch,cfg);row.update(source)
                            if method=='semantic' and mode!='snr':
                                risk=out['map_risk_db2'][0].cpu().numpy();error=(pred-gt)**2
                                pool=np.flatnonzero(valid.ravel());sample=rng.choice(pool,min(512,len(pool)),replace=False)
                                for r,e in zip(risk.ravel()[sample],error.ravel()[sample]):
                                    local_risks.append({'task':'map','predicted':float(r),'squared_error':float(e),'sequence':name,'seed':seed})
                                for r,e in zip(srisk,serror):local_risks.append({'task':'source','predicted':r,'squared_error':e,'sequence':name,'seed':seed})
                        rows.append(row)
                    if index in snapshots and seed==sim['evaluation']['seeds'][0] and channel=='rayleigh' and snr==cfg['training']['validation-snr-db']:
                        arrays[f'pred_{end}']=pred[0];arrays[f'truth_{end}']=gt[0]
                        if out is not None:
                            arrays[f'map_risk_{end}']=out['map_risk_db2'][0,0].cpu().numpy()
                            arrays[f'source_risk_{end}']=out['source_risk_map_m2'][0,0].cpu().numpy()
                    if number%20==0:print(f'[windows] {method} {channel} {snr:g}dB seed={seed} {number+1}/{len(indices)}',flush=True)
                np.savez_compressed(array_file,**arrays);store_result(path,context,rows=rows,risk_rows=local_risks)
                all_rows.extend(rows);risk_rows.extend(local_risks)
                for key,value in arrays.items():pictures[f'{method}:{key}']=value
        if model is not None:del model
        if device.type=='cuda':torch.cuda.empty_cache()
    write_csv(folder/'window_metrics.csv',all_rows);write_csv(folder/'risk_samples.csv',risk_rows)
    plot_windows(all_rows,cfg,sim,folder,mode)
    if mode!='snr':
        times=sorted(set(snapshots.values()));truth=[pictures.get(f'{methods[0]}:truth_{t}') for t in times]
        shown=[('Ground truth',truth)]
        for method in methods:
            vals=[pictures.get(f'{method}:pred_{t}') for t in times]
            if all(v is not None for v in vals):shown.append((LABELS.get(method,method),vals))
        if truth and all(v is not None for v in truth):
            maps_panel(shown,times,cfg,sim,folder/'map_comparison')
            maps_panel([(label,[np.abs(v-g) for v,g in zip(vals,truth)]) for label,vals in shown[1:]],times,cfg,sim,folder/'absolute_errors',True)
        if risk_rows:plot_risks(risk_rows,pictures,times,cfg,sim,folder)
    return all_rows


def plot_windows(rows,cfg,sim,folder,mode):
    offsets=horizons(cfg)
    summaries=[];repeats=sim['evaluation']['bootstrap-repeats']
    for method in dict.fromkeys(r['method'] for r in rows):
        for channel in dict.fromkeys(r['channel'] for r in rows):
            for snr in sorted({r['snr_db'] for r in rows}):
                group=[r for r in rows if (r['method'],r['channel'],r['snr_db'])==(method,channel,snr)]
                if not group:continue
                summary={'method':method,'channel':channel,'snr_db':snr,'sequences':len({r['sequence'] for r in group}),'windows':len(group)}
                for key in ['mean_mse_db2']+[f'mse_t{k}_db2' for k in offsets]:
                    value,lo,hi=clustered_interval(group,key,root=True,repeats=repeats)
                    summary[key.replace('mse_db2','rmse_db')]=value;summary[key+'_lo']=lo;summary[key+'_hi']=hi
                summaries.append(summary)
    write_csv(folder/'summary.csv',summaries)
    if mode=='snr':
        for channel in dict.fromkeys(r['channel'] for r in summaries):
            fig,ax=plt.subplots(figsize=(6.5,4.3),layout='constrained')
            for method in dict.fromkeys(r['method'] for r in summaries):
                group=sorted([r for r in summaries if r['method']==method and r['channel']==channel],key=lambda r:r['snr_db'])
                if group:curve(ax,[r['snr_db'] for r in group],[r['mean_rmse_db'] for r in group],LABELS.get(method,method),method,
                               lo=[r['mean_mse_db2_lo'] for r in group],hi=[r['mean_mse_db2_hi'] for r in group])
            ax.axvspan(cfg['training']['snr-min'],cfg['training']['snr-max'],alpha=.06,color='gray',label='Training SNR range')
            ax.set(xlabel='SNR (dB)',ylabel='Output-horizon map RMSE (dB)',title=f'{channel.upper()} robustness');ax.legend()
            finish(fig,folder/f'snr_{channel}')
    else:
        fig,ax=plt.subplots(figsize=(6.5,4.3),layout='constrained')
        for summary in summaries:
            method=summary['method'];group=[r for r in rows if r['method']==method]
            stats=[clustered_interval(group,f'mse_t{k}_db2',True,repeats) for k in offsets]
            curve(ax,offsets,[r[0] for r in stats],LABELS.get(method,method),method,lo=[r[1] for r in stats],hi=[r[2] for r in stats])
        group=[r for r in rows if r['method']=='semantic']
        if group:
            stats=[clustered_interval(group,f'persistence_t{k}_db2',True,repeats) for k in offsets[1:]]
            curve(ax,offsets[1:],[r[0] for r in stats],'Current estimate held constant',index=8)
        ax.set(xlabel='Prediction horizon (s)',ylabel='Map RMSE (dB)',xticks=offsets);ax.legend()
        finish(fig,folder/'forecast_horizons')


def plot_risks(rows,pictures,times,cfg,sim,folder):
    diagnostics={}
    for task in ['map','source']:
        group=[r for r in rows if r['task']==task]
        if len(group)<2:continue
        predicted=np.array([r['predicted'] for r in group]);actual=np.array([r['squared_error'] for r in group])
        order=np.argsort(predicted);bins=np.array_split(order,min(10,len(group)))
        calibration=[{'bin':i+1,'predicted':float(predicted[b].mean()),'actual':float(actual[b].mean()),'samples':len(b)} for i,b in enumerate(bins) if len(b)]
        write_csv(folder/f'{task}_risk_calibration.csv',calibration)
        fig,ax=plt.subplots(figsize=(5,4.1),layout='constrained')
        curve(ax,[r['predicted'] for r in calibration],[r['actual'] for r in calibration],'Observed error',index=0)
        limit=max(predicted.max(),max(r['actual'] for r in calibration),1)
        ax.plot([0,limit],[0,limit],color='black',linestyle='--',label='Ideal calibration')
        units='dB²' if task=='map' else 'm²'
        ax.set(xlabel=f'Predicted risk ({units})',ylabel=f'Observed squared error ({units})',title=f'{task.capitalize()} risk calibration');ax.legend()
        finish(fig,folder/f'{task}_risk_calibration')
        fractions=np.linspace(.1,1,10);total=max(actual.sum(),1e-12)
        high=np.argsort(-predicted);oracle=np.argsort(-actual)
        covered=lambda ids:[float(actual[ids[:max(1,int(len(ids)*f))]].sum()/total) for f in fractions]
        fig,ax=plt.subplots(figsize=(5,4.1),layout='constrained')
        curve(ax,fractions,covered(high),'Learned risk',index=0);curve(ax,fractions,covered(oracle),'Oracle error order',index=1)
        curve(ax,fractions,fractions,'Random selection expectation',index=2)
        ax.set(xlabel='Selected fraction',ylabel='Fraction of squared error covered',title=f'{task.capitalize()} risk ranking');ax.legend()
        finish(fig,folder/f'{task}_risk_coverage')
        rho=float(spearmanr(predicted,actual).statistic) if np.ptp(predicted)>0 and np.ptp(actual)>0 else None
        diagnostics[task]={'spearman':rho,'samples':len(group),'interpretation':'ranking/calibration diagnostic; matched-source only, see miss counts in metrics'}
    save_json(folder/'risk_diagnostics.json',diagnostics)
    if times:
        fig,axes=plt.subplots(2,len(times),figsize=(3*len(times),5.5),squeeze=False,layout='constrained')
        for i,(prefix,label) in enumerate([('map_risk','Map risk (dB²)'),('source_risk','Source risk (m²)')]):
            values=[pictures.get(f'semantic:{prefix}_{t}') for t in times]
            if not all(v is not None for v in values):continue
            vmax=max(float(np.quantile(np.concatenate([v.ravel() for v in values]),.99)),1e-6)
            for j,(t,value) in enumerate(zip(times,values)):
                ax=axes[i,j];ax.grid(False);im=ax.imshow(value,origin='lower',extent=[0,cfg['data']['nx']*cfg['data']['grid-spacing-m']]*2,vmin=0,vmax=vmax,cmap='magma')
                ax.set(title=f'{label} | {t:g} s',xlabel='X (m)',ylabel='Y (m)')
            fig.colorbar(im,ax=axes[i].tolist(),shrink=.7,label=label)
        finish(fig,folder/'task_risk_maps')
