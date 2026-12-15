"""Single supported raw -> codec -> BO -> held-out deployment workflow."""
from pathlib import Path
from .codec import stage_config,train_codec
from .settings import save_json


def dispatch(args,base):
    action=args.action
    if action in ('train_channel','adapt'):
        raise ValueError('Unified workflow: use train_codec; channel training and risk adaptation are included')
    for attr,key in [('batch_size','batch-size'),('epochs','epochs'),('device','device'),('limit_batches','limit-batches')]:
        value=getattr(args,attr)
        if value is not None:base['training'][key]=value
    if args.batch_size is not None:base['training']['auto-batch-size']=False
    if args.device:base['data']['device']=args.device
    if args.frames is not None:base['data']['frames']=args.frames
    if args.sequences is not None:base['data']['sequences']=args.sequences
    if args.trajectory_variants is not None:base['observations']['path-variants']=args.trajectory_variants
    if action=='train_codec':
        for attr,key in [('batch_size','batch-size'),('epochs','epochs'),('device','device'),('limit_batches','limit-batches')]:
            value=getattr(args,attr)
            if value is not None:base['workflow']['codec']['task-training'][key]=value
        if args.batch_size is not None:base['workflow']['codec']['task-training']['auto-batch-size']=False
        return train_codec(base)
    cfg=stage_config(base,'raw' if action in ('data','prepare','train','train_raw','test_raw','check_device') else 'semantic')
    if args.max_steps is not None:cfg['online']['max-steps']=args.max_steps;cfg['planner-search']['steps']=args.max_steps
    if args.trials is not None:cfg['planner-search']['trials']=args.trials
    if args.quick:
        cfg['online'].update({'max-steps':12,'render-every':2,'seeds':[42],'output-directory':'closed_loop_quick'})
        cfg['planner-search'].update({'output-directory':'planner_quick','trials':8,'initial-trials':4,
            'train-episodes':1,'validation-episodes':1,'steps':12,'finalists':2,'seeds':[42]})
    print(f'[workflow] action={action} run={cfg["paths"]["run"]}',flush=True)
    if action=='check_device':
        from ..data.rt_device import configure_rt_device
        return configure_rt_device(cfg['data']['device'])
    if action=='data':
        from .generate import generate
        return generate(cfg,args.trajectory_only)
    if action=='prepare':
        from .data import prepare
        return prepare(cfg)
    if action in ('train','train_raw'):
        from .train import train
        cfg['_channel_clean_only']=True
        return train(cfg)
    if action in ('test','test_raw'):
        from .train import test
        return test(cfg)
    if action=='train_planner':
        from .online import optimize
        return optimize(cfg)
    if action=='closed_loop':
        from .online import closed_loop
        cfg['online']['use-optimized-parameters']=True
        return closed_loop(cfg)
    if action=='visualize':
        from .visualization import render_run
        return render_run(cfg)
    if action=='train_baselines':
        from simulations.paper.workflow import run
        return run(cfg,base['workflow']['simulations'],args,train=True)
    if action=='simulate':
        if base['workflow']['simulations'].get('paper',{}).get('enabled',False):
            from simulations.paper.workflow import run
            return run(cfg,base['workflow']['simulations'],args,train=args.simulation_stage=='train_baselines')
        if args.simulation_stage=='search':
            from .online import optimize
            return optimize(cfg)
        from simulations.run import main
        root=Path(cfg['paths']['run'])/'workflow'
        # Runtime resolved configs, not extra user-maintained alternatives.
        save_json(root/'semantic_settings.json',cfg)
        save_json(root/'simulation_settings.json',base['workflow']['simulations'])
        argv=[args.simulation_stage or 'all','--settings',str(root/'semantic_settings.json'),
            '--simulation-settings',str(args.simulation_settings or root/'simulation_settings.json')]
        if args.tag:argv+=['--tag',args.tag]
        if args.device:argv+=['--device',args.device]
        if args.quick:argv+=['--quick']
        return main(argv)
    raise ValueError(f'Unsupported workflow action: {action}')
