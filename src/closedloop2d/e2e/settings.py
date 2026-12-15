"""One portable configuration for every stage. No implicit legacy defaults."""
from __future__ import annotations
import copy
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
VERSION='semantic_mapping_e2e_v1'


def read_settings(path=None):
    path=Path(path or ROOT/'experiment_settings.json')
    cfg=json.loads(path.read_text(encoding='utf-8'))
    if cfg.get('version')!=VERSION:raise ValueError('Use the new e2e experiment_settings.json; legacy protocols are incompatible')
    for key,value in cfg['paths'].items():
        p=Path(value)
        if not p.is_absolute():p=ROOT/p
        p=p.resolve()
        if not p.is_relative_to(ROOT.resolve()):raise ValueError(f'Path outside the current project: {p}')
        cfg['paths'][key]=str(p)
    initial=cfg['training'].get('initial-checkpoint','')
    if initial:
        p=Path(initial)
        if not p.is_absolute():p=ROOT/p
        p=p.resolve()
        if not p.is_relative_to(ROOT.resolve()):raise ValueError(f'Initial checkpoint outside the current project: {p}')
        cfg['training']['initial-checkpoint']=str(p)
    validate(cfg)
    return cfg


def validate(cfg):
    d,o,m,t=cfg['data'],cfg['observations'],cfg['model'],cfg['training']
    counts=d.get('source-counts',[1,2,3])
    if d.get('truth-storage')=='road_position_atlas_v1':
        if d.get('source-motion') not in ('fixed_cardinal_road_v1','fixed_cardinal_road_mix_v1'):
            raise ValueError('Road atlas requires fixed-road motion')
        if any(not float(s).is_integer() for s in d['source-speeds-mps']):raise ValueError('Exact 1 m atlas requires integer m/s source speeds')
        if not float(d['grid-spacing-m']).is_integer():raise ValueError('Exact 1 m atlas requires integer-metre road edges')
        if type(d.get('preview-count',6)) is not int or d.get('preview-count',6)<0:raise ValueError('preview-count must be a nonnegative integer')
    if d.get('source-motion')=='fixed_cardinal_road_v1':
        if counts!=[1]:raise ValueError('Fixed-road experiment uses exactly one source')
        if type(d.get('speed-switch-frames')) is not int or d['speed-switch-frames']<1:
            raise ValueError('Positive integer speed-switch-frames required')
        if d.get('truth-interval-s')!=1:raise ValueError('Fixed road stores one truth map per second')
    if d.get('source-motion')=='fixed_cardinal_road_mix_v1':
        if d.get('mode')!='single_source_library':raise ValueError('Mixed road combinations require the source library')
        if any(n not in (1,2,3) for n in counts):raise ValueError('Mixed road combinations support source counts 1, 2, and 3')
        if d.get('truth-interval-s')!=1:raise ValueError('Mixed road stores one truth map per second')
    if (not isinstance(counts,list) or not counts or len(set(counts))!=len(counts)
        or any(type(n) is not int or n not in (1,2,3) for n in counts)):
        raise ValueError('data.source-counts must be a list of distinct counts from 1,2,3')
    if d['nx']!=d['ny'] or d['nx']<32:raise ValueError('square grid of at least 32 cells required')
    if d['rss-floor-dbm']!=-120.:raise ValueError('This workflow requires the requested -120 dBm floor')
    if not (d['rss-floor-dbm']<o['db-max']):raise ValueError('Invalid RSS normalization range')
    if o['decision-interval-s']!=5 or d['truth-interval-s']!=1:raise ValueError('Protocol: 1 s truth; 5 s decisions')
    if o['segment-samples']!=30:raise ValueError('Protocol: 30 new grid-center samples per UAV per decision')
    if d['frames']<o['history']*5+6:raise ValueError('Sequence too short for history and all five forecasts')
    if m['semantic-dim']%2:raise ValueError('Even semantic dimension required for complex channel symbols')
    if m['hidden']%m['attention-heads']:raise ValueError('hidden must be divisible by heads')
    if t['snr-min']>t['snr-max']:raise ValueError('Invalid SNR range')
    if cfg['online']['policy'] not in ['fixed','map_risk','role_risk']:raise ValueError('Unknown online policy')
    if o['history']<1 or o.get('trajectory-variants',1)<1 or o.get('path-variants',1)<1 or o['uavs']<1:raise ValueError('Positive history, trajectory/path count and fleet size required')
    if t['batch-size']<1 or t['epochs']<1:raise ValueError('Positive batch-size and epochs required')
    if m['hidden']<16 or m['hidden']%2:raise ValueError('Use an even hidden size of at least 16')
    architecture=m.get('architecture')
    if architecture not in ['ordered_spatial_temporal_gru_v3','ordered_spatial_temporal_gru_v4','ordered_spatial_temporal_gru_v5_memory','rss_transformer_convgru_v6']:raise ValueError('Unsupported architecture')
    if architecture in ['ordered_spatial_temporal_gru_v3','ordered_spatial_temporal_gru_v4','ordered_spatial_temporal_gru_v5_memory','rss_transformer_convgru_v6']:
        if not 4<=m['query-side']<=d['nx']//4:raise ValueError('query-side must be between 4 and nx/4')
        if d['nx']%4:raise ValueError('Spatial recurrent model requires a grid divisible by four')
    if architecture in ['ordered_spatial_temporal_gru_v5_memory','rss_transformer_convgru_v6']:
        if d.get('mode')!='single_source_library':raise ValueError('Memory training requires the single-source library observation interface')
        if type(o.get('memory-history')) is not int or o['memory-history']<o['history']:
            raise ValueError('memory-history must be an integer at least as large as recent history')
        if not 0<=o.get('short-history-fraction',0)<1:raise ValueError('short-history-fraction must be in [0,1)')
    if architecture=='rss_transformer_convgru_v6':
        if m.get('forecast-seconds')!=[0,5]:raise ValueError('RSS matrix model outputs current and +5 s only')
        if m.get('receiver-input') not in ['raw','semantic']:raise ValueError('receiver-input must be raw or semantic')
        if t.get('rss-reconstruction-weight',0)<0:raise ValueError('RSS reconstruction weight cannot be negative')
        if m.get('semantic-interface')=='task_features_jscc_v1':
            s=m['jscc']
            if type(s.get('joint-training',False)) is not bool:raise ValueError('jscc.joint-training must be boolean')
            if s.get('initialization','raw') not in ('raw','scratch'):raise ValueError('jscc.initialization must be raw or scratch')
            if s.get('initialization','raw')=='scratch' and (not s.get('joint-training',False) or s['feature-alignment-weight']!=0):
                raise ValueError('Scratch JSCC requires joint-training=true and feature-alignment-weight=0')
            if s['width']<8 or s['heads']<1 or s['width']%s['heads']:
                raise ValueError('JSCC width must be positive and divisible by heads')
            if min(s['encoder-layers'],s['decoder-layers'])<1 or s['feature-alignment-weight']<0:
                raise ValueError('Invalid JSCC layer count/alignment weight')
    ratios=o.get('split-ratio',[8,1,1])
    if len(ratios)!=3 or any(type(r) is not int or r<=0 for r in ratios):raise ValueError('split-ratio requires three positive integers')
    for key in ['evaluation-batch-size','gru-chunk-size']:
        if type(t.get(key,1)) is not int or t.get(key,1)<1:raise ValueError(f'{key} must be a positive integer')
    if t['auto-batch-max']<1 or not 0<t['auto-batch-memory-fraction']<1:raise ValueError('Invalid auto-batch memory reserve or maximum')
    if cfg['online']['source-region-radius-m']<=0:raise ValueError('Source risk region radius must be positive')
    online=cfg['online']
    if online.get('planner-headings',4) not in (4,8):raise ValueError('planner-headings must be 4 or 8')
    if not 0<=online['risk-mix-alpha']<=1 or not 0<=online['gate-threshold']<=2**-.5:
        raise ValueError('Planner alpha must be in [0,1]; gate threshold in [0,1/sqrt(2)]')
    if not 0<=online.get('coverage-discount',1.)<=1:raise ValueError('coverage-discount must be in [0,1]')
    if online.get('assignment-max-nodes',2048)<o['uavs']+1:raise ValueError('assignment-max-nodes is too small')
    if min(online.get('map-risk-scale-db',10.),online.get('source-risk-scale-m',50.))<=0:
        raise ValueError('Risk normalization scales must be positive')
    steps=cfg['online']['max-steps']
    if steps and steps<o['history']:raise ValueError('online.max-steps must include history warm-up plus one evaluated decision')
    search=cfg['planner-search']
    if search['steps']<o['history']:raise ValueError('planner-search.steps must include history warm-up plus one evaluated decision')
    if any(search[k]<1 for k in ['trials','initial-trials','train-episodes','validation-episodes','finalists']):
        raise ValueError('Planner trial/episode/finalist counts must be positive')
    if d.get('mode')=='single_source_library':
        if d['nx']*d['grid-spacing-m']<200:raise ValueError('Irregular RT buildings require a world at least 200 m wide')
        if o.get('windows-per-epoch',0)<0 or o.get('evaluation-windows',0)<0:raise ValueError('Window counts cannot be negative')
        if d['sequences']<4:raise ValueError('Library needs distinct train/validation/test tracks')
        if not d['source-speeds-mps'] or min(d['source-speeds-mps'])<=0:raise ValueError('Source route speeds must be positive')
        if o.get('evaluation-combinations-per-count',0)<1:raise ValueError('At least one evaluation combination per source count required')
        a=cfg.get('adaptation',{})
        if a:
            if not 0<a['replay-fraction']<1:raise ValueError('Adaptation mixes causal replay and coverage samples; fraction must be in (0,1)')
            if min(a['epochs'],a['lr'],a['episodes-per-count'],a['windows-per-epoch'])<=0:raise ValueError('Adaptation budgets must be positive')
            if a['episodes-per-count']>o['evaluation-combinations-per-count']:raise ValueError('Increase evaluation-combinations-per-count to supply the requested replay episodes')
            if a['rollout-steps'] and a['rollout-steps']<o['history']:raise ValueError('Replay needs at least one complete history window')
    for key in ['clean-warmup-epochs','channel-ramp-epochs','single-source-epochs','source-warmup-epochs','source-ramp-epochs']:
        if t.get(key,0)<0:raise ValueError(f'{key} cannot be negative')


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def protocol(cfg):
    """Portable model/training identity; operational batch/log/save settings may change."""
    return dict(version=VERSION,receiver_interface='equalized_semantics_without_quality_v2',data={k:v for k,v in cfg['data'].items() if k not in
                ['sequences','device','auto-batch','receiver-batch-size','gpu-memory-fraction','visualize-sequences','visualize-frame-stride','truth-storage','preview-count']},
                observations=copy.deepcopy(cfg['observations']),model=copy.deepcopy(cfg['model']),
                training={k:cfg['training'][k] for k in ['lr','weight-decay','snr-min','snr-max',
                    'validation-snr-db','source-weight','existence-weight','risk-weight','risk-warmup-epochs',
                    'checkpoint-validation-batches']+([k for k in ['clean-warmup-epochs','channel-ramp-epochs','single-source-epochs',
                    'source-warmup-epochs','source-ramp-epochs','rss-reconstruction-weight'] if k in cfg['training']])},
                risk_field_radius_m=cfg['online']['source-region-radius-m'])


def save_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    tmp.replace(path)


def observation_root(cfg):
    """Reuse a shared cache; prepare may append completed new truth sequences."""
    return Path(cfg['paths'].get('observations',Path(cfg['paths']['run'])/'observations'))


def task_checkpoint(cfg):
    root=Path(cfg['paths']['run']);selection=root/'selected_model.json'
    if not selection.exists():return root/'joint/model.pt'
    record=json.loads(selection.read_text(encoding='utf-8'));path=(root/record['checkpoint']).resolve()
    if not path.is_relative_to(root.resolve()):raise ValueError('Selected checkpoint must stay inside run directory')
    base=root/'joint/model.pt'
    with base.open('rb') as f:checksum=hashlib.file_digest(f,'sha256').hexdigest()
    if checksum!=record['base_sha256']:raise ValueError('Base model changed after adaptation; use a new run or re-collect adaptation before evaluation')
    if not path.exists():raise FileNotFoundError(path)
    return path
