"""Four-column parameter table and a machine-readable figure/result catalogue."""
from __future__ import annotations
from pathlib import Path
from .common import write_csv
from closedloop2d.e2e.settings import save_json


def report(cfg,sim,root):
    d,o,m,t=map(cfg.get,['data','observations','model','training'])
    scenario=[('Grid cells',f'{d["nx"]} × {d["ny"]}'),('Grid spacing (m)',d['grid-spacing-m']),
        ('Receiver height (m)',d['receiver-height-m']),('Truth interval (s)',d['truth-interval-s']),
        ('Decision interval (s)',o['decision-interval-s']),('RSS samples per UAV',o['segment-samples']),
        ('Number of UAVs',o['uavs']),('Source speed choices (m/s)',str(d['source-speeds-mps'])),
        ('Carrier frequency (Hz)',d['frequency-hz']),('Source power (dBm)',d['tx-power-dbm']),
        ('RSS floor (dBm)',d['rss-floor-dbm']),('RT rays',d['num-samples'])]
    training=[('Historical intervals',o['history']),('Semantic real dimensions',m['semantic-dim']),
        ('Hidden channels',m['hidden']),('Attention heads',m['attention-heads']),
        ('Spatial Transformer layers',m['transformer-layers']),('Historical GRU layers',m['gru-layers']),
        ('Learning rate',t['lr']),('Maximum epochs',t['epochs']),
        ('Training SNR minimum (dB)',t['snr-min']),('Training SNR maximum (dB)',t['snr-max']),
        ('Evaluation SNR (dB)',t['validation-snr-db']),('Risk warm-up epochs',t['risk-warmup-epochs'])]
    table=[{'Scenario parameter':a,'Value':b,'Training parameter':c,'Training value':e}
           for (a,b),(c,e) in zip(scenario,training)]
    write_csv(root/'parameters.csv',table)
    # These are selected config values, not measurements of the actual CUDA
    # auto-batch size. Checkpoint and batch_probe.json remain authoritative.
    catalogue=[{'figure':str(path.relative_to(root)),'pdf':str(path.with_suffix('.pdf').relative_to(root)),
                'statistics_directory':str(path.parent.relative_to(root))} for path in sorted(root.rglob('*.png'))]
    save_json(root/'figure_catalogue.json',{'figures':catalogue,'configuration_table':'parameters.csv',
        'communication_units':'complex channel uses; uplink payload only',
        'intervals':'95% sequence/seed bootstrap; single-sequence intervals are conditional',
        'missing_experiments':[str(p.relative_to(root)) for p in root.rglob('missing_*.json')]})
    from .layout import CATEGORIES
    save_json(root/'result_folders.json',{'categories':CATEGORIES,'workflow_progress':'workflow_state.json',
        'planner_parameters':'03_planning_closed_loop/search/bo/parameters.json',
        'overview':'index.html'})
