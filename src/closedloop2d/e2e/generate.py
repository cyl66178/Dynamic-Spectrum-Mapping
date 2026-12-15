"""RT-only adapter: never import the PyTorch training stack in the RT process."""
from __future__ import annotations
from ..data.rt_dynamic import RTExperimentConfig,run_rt_sequence


def generate(cfg,trajectory_only=False):
    d=cfg['data']
    if d.get('mode')=='single_source_library':
        from ..data.source_library import generate_library
        return generate_library(cfg,trajectory_only)
    rt=RTExperimentConfig(nx=d['nx'],ny=d['ny'],grid_spacing_m=d['grid-spacing-m'],
        receiver_height_m=d['receiver-height-m'],tx_height_m=0.,frames=d['frames'],
        decision_interval_s=1.,num_sequences=d['sequences'],num_sources=3,
        sequence_mode='balanced_motion',building_layout='urban_preview',source_counts=tuple(d.get('source-counts',[1,2,3])),
        source_speed_choices_mps=tuple(d['source-speeds-mps']),source_event_enabled=False,
        source_speed_switch_enabled=True,source_speed_switch_frames=tuple(d['speed-switch-frames']),
        tx_power_dbm=(d['tx-power-dbm'],)*3,frequency_hz=d['frequency-hz'],
        num_samples=d['num-samples'],max_depth=d['max-depth'],rss_floor_dbm=-120.,
        rt_device=d['device'],auto_batch=d['auto-batch'],receiver_batch_size=d['receiver-batch-size'],
        gpu_memory_fraction=d['gpu-memory-fraction'],seed=d['seed'],
        visualize_sequences=d['visualize-sequences'],visualize_frame_stride=d['visualize-frame-stride'])
    return run_rt_sequence(cfg['paths']['data'],rt,d['buildings'],trajectory_only=trajectory_only)
