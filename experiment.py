"""Portable single-configuration entry point for the e2e semantic workflow."""
from __future__ import annotations
import argparse
import os
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))


def main():
    if os.name=='nt':
        # Must precede the first NumPy/SciPy/PyTorch import; setting thread
        # counts after loading two Intel runtimes does not resolve duplication.
        os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
    # Configure the allocator before any stage imports torch. Honor explicit
    # allocator settings and limit expandable segments to the Linux CUDA target.
    if sys.platform.startswith('linux') and 'PYTORCH_ALLOC_CONF' not in os.environ:
        os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',nargs='?',choices=['data','prepare','train','train_raw','train_codec','test_raw','test_raw_flight','train_channel','adapt','test','simulate','train_baselines','train_baseline','closed_loop','visualize','train_planner','check_device'])
    parser.add_argument('--list',action='store_true')
    parser.add_argument('--settings',type=Path,default=ROOT/'experiment_settings.json')
    parser.add_argument('--batch-size',type=int)
    parser.add_argument('--epochs',type=int)
    parser.add_argument('--device',choices=['auto','cpu','cuda'])
    parser.add_argument('--simulation-settings',type=Path,help='Paper simulation settings JSON')
    parser.add_argument('--simulation-stage',choices=['convergence','train_baselines','evaluate','snr','tradeoff','search','long_sequence','closed_loop','ablation','scalability','robustness','plots','all'],
                        help='Run one simulation experiment; default is all')
    parser.add_argument('--tag',help='Separate simulation result group')
    parser.add_argument('--trajectory-variants',type=int)
    parser.add_argument('--frames',type=int)
    parser.add_argument('--sequences',type=int)
    parser.add_argument('--limit-batches',type=int)
    parser.add_argument('--trajectory-only',action='store_true')
    parser.add_argument('--max-steps',type=int,help='Limit closed-loop decisions (0 = whole sequence)')
    parser.add_argument('--trials',type=int,help='Number of Bayesian optimization trials')
    parser.add_argument('--optimized',action='store_true',help='Use saved planner parameters for closed_loop')
    parser.add_argument('--quick',action='store_true',help='Separate 12-decision / 8-trial planner pilot')
    args=parser.parse_args()
    if args.action=='train_baseline':
        args.action='train_baselines'
    if args.list or args.action is None:
        print('prepare -> train_raw -> test_raw -> train_codec -> test -> train_planner -> closed_loop -> simulate\nSettings: experiment_settings.json; existing raw --settings command remains compatible.')
        return
    from closedloop2d.e2e.settings import read_settings
    base=read_settings(args.settings)
    if args.action=='test_raw_flight':
        from closedloop2d.e2e.raw_flight import run
        if args.device:base['training']['device']=args.device
        if args.max_steps is not None:base['online']['max-steps']=args.max_steps
        if args.quick:base['online'].update({'max-steps':6,'seeds':[42]})
        return run(base)
    if 'workflow' in base:
        from closedloop2d.e2e.workflow import dispatch
        return dispatch(args,base)
    if args.action=='simulate':
        from simulations.run import main as simulation_main
        options=[args.simulation_stage or 'all','--settings',str(args.settings)]
        for flag,value in [('--simulation-settings',args.simulation_settings),('--tag',args.tag),
                           ('--device',args.device),('--batch-size',args.batch_size),('--epochs',args.epochs)]:
            if value is not None:options.extend([flag,str(value)])
        if args.quick:options.append('--quick')
        simulation_main(options)
        return
    from closedloop2d.e2e.settings import read_settings,validate
    cfg=read_settings(args.settings)
    for attr,key in [('batch_size','batch-size'),('epochs','epochs'),('device','device'),('limit_batches','limit-batches')]:
        if getattr(args,attr) is not None:cfg['training'][key]=getattr(args,attr)
    if args.batch_size is not None:cfg['training']['auto-batch-size']=False
    if args.device is not None:cfg['data']['device']=args.device
    for attr,key in [('frames','frames'),('sequences','sequences')]:
        if getattr(args,attr) is not None:cfg['data'][key]=getattr(args,attr)
    if args.trajectory_variants is not None:
        if cfg['data'].get('mode')=='single_source_library':
            parser.error('Source-library observations are sampled on demand; set observations.windows-per-epoch instead of trajectory-variants')
        cfg['observations']['trajectory-variants']=args.trajectory_variants
    if args.quick:
        cfg['online'].update({'max-steps':12,'render-every':2,'seeds':[42],'output-directory':'closed_loop_quick'})
        cfg['planner-search'].update({'trials':8,'initial-trials':4,'train-episodes':1,
            'validation-episodes':1,'steps':12,'finalists':2,'seeds':[42],'output-directory':'planner_quick'})
    if args.max_steps is not None:
        cfg['online']['max-steps']=args.max_steps
        cfg['planner-search']['steps']=args.max_steps
    if args.trials is not None:cfg['planner-search']['trials']=args.trials
    if args.optimized:cfg['online']['use-optimized-parameters']=True
    validate(cfg)
    action=args.action
    print(f'[workflow] action={action} run={cfg["paths"]["run"]}',flush=True)
    if action=='check_device':
        from closedloop2d.data.rt_device import configure_rt_device
        configure_rt_device(cfg['data']['device']);return
    if action=='data':
        from closedloop2d.e2e.generate import generate
        generate(cfg,args.trajectory_only)
    elif action=='prepare':
        from closedloop2d.e2e.data import prepare
        prepare(cfg)
    elif action=='adapt':
        from closedloop2d.e2e.replay import adapt
        if args.epochs is not None:cfg['adaptation']['epochs']=args.epochs
        adapt(cfg)
    elif action in ['train','train_channel','test']:
        from closedloop2d.e2e.train import train,test
        if action=='train_channel':
            if cfg['model'].get('receiver-input')=='raw':
                parser.error('The raw RSS reference has no semantic channel; use python experiment.py train_codec')
            import torch
            base=Path(cfg['paths']['run'])/'joint/model.pt'
            if not base.exists():raise FileNotFoundError(f'Clean model is required first: {base}')
            saved=torch.load(base,map_location='cpu',weights_only=False)
            for section in ['data','observations','model','training']:
                cfg[section]=__import__('copy').deepcopy(saved['config'][section])
            cfg['paths']['run']=str(Path(cfg['paths']['run'])/'channel')
            cfg['training']['initial-checkpoint']=str(base)
            cfg['_channel_training']=True
        elif action=='train':cfg['_channel_clean_only']=True
        (train if action!='test' else test)(cfg)
    elif action=='visualize':
        from closedloop2d.e2e.visualization import render_run
        render_run(cfg)
    else:
        from closedloop2d.e2e.online import closed_loop,optimize
        (closed_loop if action=='closed_loop' else optimize)(cfg)


if __name__=='__main__':main()
