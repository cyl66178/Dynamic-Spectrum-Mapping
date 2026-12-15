"""Independent paper experiments: policy optimization, evaluation and plots."""
from __future__ import annotations
import argparse
import html
import json
import os
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT)]
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True')
if os.name=='nt':
    # NumPy/SciPy MKL and PyTorch may ship distinct Intel OpenMP runtimes.
    # Select sequential MKL rather than allowing duplicate OpenMP libraries.
    os.environ.setdefault('OMP_NUM_THREADS','1')
    os.environ.setdefault('MKL_NUM_THREADS','1')
    os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')


def index(root):
    files=sorted(root.rglob('*.png'))
    parts=['<!doctype html><html><meta charset="utf-8"><title>Paper simulations</title>',
           '<style>body{font:16px sans-serif;max-width:1200px;margin:auto}img{max-width:100%}section{margin:2em 0}</style>',
           '<h1>Simulation figures</h1><p>PDF / PNG figures and CSV data share the same result folders.</p>']
    progress=root/'workflow_state.json'
    if progress.exists():
        saved=json.loads(progress.read_text(encoding='utf-8'))
        parts.append('<h2>Workflow progress</h2><p>'+html.escape(saved['status'])+'</p><ul>')
        for stage,item in saved['stages'].items():parts.append('<li>'+html.escape(stage+': '+item['status'])+'</li>')
        parts.append('</ul>')
    names={'01_accuracy':'精度评估 / Accuracy','02_semantic_communication':'语义通信 / Semantic communication',
           '03_planning_closed_loop':'规划与闭环 / Planning and closed loop','04_ablation':'消融 / Ablation',
           '05_scalability':'规模 / Scalability','06_robustness':'鲁棒性 / Robustness'}
    previous=None
    for path in files:
        category=path.relative_to(root).parts[0]
        if category!=previous:
            parts.append('<h2>'+html.escape(names.get(category,category))+'</h2>');previous=category
        relative=path.relative_to(root).as_posix();title=html.escape(relative)
        parts.append(f'<section><h2>{title}</h2><a href="{html.escape(path.with_suffix(".pdf").relative_to(root).as_posix())}">PDF</a><br><img loading="lazy" src="{title}"></section>')
    parts.append('</html>');(root/'index.html').write_text('\n'.join(parts),encoding='utf-8')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',nargs='?',default='all',choices=['status','convergence','train_baselines','evaluate','snr','risks','long_sequence','closed_loop','tradeoff','search','ablation','scalability','robustness','all','plots'])
    parser.add_argument('--settings');parser.add_argument('--simulation-settings');parser.add_argument('--quick',action='store_true')
    parser.add_argument('--tag');parser.add_argument('--methods',nargs='+');parser.add_argument('--epochs',type=int)
    parser.add_argument('--batch-size',type=int);parser.add_argument('--device',choices=['auto','cpu','cuda'])
    args=parser.parse_args(argv)
    from simulations.common import read_config,checkpoint_path,TRAINABLE
    from simulations.style import configure
    from closedloop2d.e2e.train import setup,device_for
    from closedloop2d.e2e.settings import save_json
    cfg,sim,root=read_config(args.settings,args.simulation_settings,args.quick,args.tag)
    if args.device:cfg['training']['device']=args.device
    setup(cfg);device=device_for(cfg);configure(sim)
    if args.quick:
        # A quick baseline must still reach the risk/full-validation phase.
        # It lives separately so pilots never masquerade as formal baselines.
        sim['baseline-training'].update({'epochs':max(1,cfg['training']['risk-warmup-epochs']+1),'calibration-windows':4,'reconstruction-epochs':1})
        cfg['_simulation-baseline-root']=str(root/'_quick_baselines')
    if args.epochs:sim['baseline-training']['epochs']=args.epochs
    if args.batch_size:
        cfg['training'].update({'batch-size':args.batch_size,'auto-batch-size':False})
    # Independent stages share one checkpoint snapshot, just like the full
    # workflow. A later model.pt cannot silently mix into an existing study.
    if args.action not in ['all','status','plots']:
        from simulations.workflow import pin_inputs
        cfg,state=pin_inputs(cfg,sim,root)
    save_json(root/'simulation_settings.json',{'project_settings':cfg,'simulations':sim,'quick':args.quick})
    print(f'[simulations] action={args.action} device={device} output={root}',flush=True)
    if args.action=='status':
        report={m:{'exists':checkpoint_path(cfg,m).exists(),'path':str(checkpoint_path(cfg,m))} for m in ['semantic']+TRAINABLE}
        print(json.dumps(report,indent=2,ensure_ascii=False));save_json(root/'checkpoint_status.json',report);return
    if args.action=='train_baselines':
        methods=args.methods or sim.get('baseline-training',{}).get('methods',[])
        paper=sim.get('paper',{})
        if paper.get('static',{}).get('enabled',True):
            from simulations.paper.static import train_static
            for method in paper['static'].get('methods',['static_continuous','static_spatial']):
                train_static(cfg,sim,root,device,method)
        if paper.get('ppo',{}).get('enabled',True):
            from simulations.paper.ppo import train_ppo
            from simulations.common import load_bundle,sha256
            mapper,mapper_cfg,payload,checksum=load_bundle(cfg,'semantic',device)
            train_ppo(cfg,sim,root,device,mapper,checksum)
        # Legacy controls remain optional and are written to their own folders.
        if methods:
            from simulations.models import train_baselines
            train_baselines(cfg,sim,methods,device,args.epochs,args.batch_size)
        save_json(root/'baseline_manifest.json',{'methods':paper.get('static',{}).get('methods',[])+methods,
            'locations':['baselines/static_continuous','baselines/static_spatial']})
        print(f'[saved] baseline checkpoints under {root / "baselines"}',flush=True);return
    if args.action=='plots':
        info=root/'_inputs/model_info.json'
        if info.exists():
            import torch
            from simulations.workflow import trained_configuration
            saved=torch.load(root/'_inputs/joint_model.pt',map_location='cpu',weights_only=False)
            cfg=trained_configuration(cfg,saved)
        # Rebuild figures from saved metrics/snapshots without running inference.
        from simulations.replot import replot
        replot(cfg,sim,root)
        from simulations.report import report
        report(cfg,sim,root);index(root);return
    from simulations.workflow import run_all,run_stage
    import time
    start=time.perf_counter()
    if args.action!='all':
        state.update(status='running',current_stage=args.action)
        state['stages'][args.action]={'status':'running'}
        save_json(root/'workflow_state.json',state)
    try:
        if args.action=='all':cfg=run_all(cfg,sim,root,device,args.epochs,args.batch_size)
        else:run_stage(args.action,cfg,sim,root,device,args.methods)
    except BaseException as exc:
        if args.action!='all':
            status='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed'
            state.update(status=status,error=f'{type(exc).__name__}: {exc}')
            state['stages'][args.action]={'status':status,'seconds':time.perf_counter()-start}
        raise
    else:
        if args.action!='all':
            state.pop('error',None)
            state.update(status='completed',current_stage=None)
            state['stages'][args.action]={'status':'completed','seconds':time.perf_counter()-start}
    finally:
        if args.action!='all':save_json(root/'workflow_state.json',state)
        from simulations.report import report
        report(cfg,sim,root);index(root)
    print(f'[saved] {root / "index.html"}',flush=True)


if __name__=='__main__':main()
