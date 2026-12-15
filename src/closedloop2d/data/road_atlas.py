"""One RT map per fixed-road position; continuous clips contain indices only.

The current 5 m road edges, integer m/s speeds and 1 s truth clock place every
source state on the 1 m road lattice. Lookup is exact: maps are not interpolated.
"""
from __future__ import annotations

from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np

from .fixed_road import load_road
from .motion_corpus import SPLIT_CYCLE
from .source_library import fingerprint, ground_grid, route_states, save_json

STORAGE = 'road_position_atlas_v1'


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def position_key(p):
    # Millimetre integer keys avoid float32 representation differences. Verify
    # coordinates again on lookup so this never silently snaps a source.
    return tuple(np.rint(np.asarray(p) * 1000).astype(np.int64))


def road_positions(cfg, graph):
    spacing = float(cfg['data']['grid-spacing-m'])
    segments = round(spacing)
    if segments < 1 or not np.isclose(spacing, segments):
        raise ValueError('Exact 1 m road atlas requires integer-metre road edges')
    points = {}
    for pair in graph['edges_yx']:
        a, b = (np.r_[(np.asarray(p)[::-1] + .5) * spacing, 0.] for p in pair)
        for k in range(segments + 1):
            p = a + (b - a) * (k / segments)
            points[position_key(p)] = p
    return np.asarray([points[k] for k in sorted(points)], np.float32)


def map_indices(positions, atlas_positions):
    lookup = {position_key(p): i for i, p in enumerate(atlas_positions)}
    try:
        ids = np.asarray([lookup[position_key(p)] for p in positions], np.int32)
    except KeyError as exc:
        raise ValueError('Source state is outside the exact 1 m road atlas; use integer m/s speeds') from exc
    if not np.allclose(atlas_positions[ids], positions, rtol=0, atol=1e-4):
        raise ValueError('Source coordinates do not coincide with atlas coordinates')
    return ids


class IndexedMaps:
    """Array-like time axis that reads only requested maps from the shared mmap."""
    def __init__(self, root, folder):
        self.maps = np.load(Path(root) / 'position_map_library/maps_dbm.npy', mmap_mode='r')
        self.ids = np.load(Path(folder) / 'map_ids.npy', mmap_mode='r')
        self.shape = (len(self.ids), *self.maps.shape[1:])

    def __getitem__(self, item):
        return self.maps[self.ids[item]]


def validate_atlas(root, cfg, expected_sha=None):
    folder = Path(root) / 'position_map_library'
    rec = json.loads((folder / 'complete.json').read_text(encoding='utf-8'))
    if rec['fingerprint'] != fingerprint(cfg):
        raise ValueError('Road atlas/config mismatch')
    values = np.load(folder / 'maps_dbm.npy', mmap_mode='r')
    positions = np.load(folder / 'positions.npy', mmap_mode='r')
    if values.shape != (rec['positions'], cfg['data']['ny'], cfg['data']['nx']) or positions.shape != (rec['positions'], 3):
        raise ValueError('Incomplete road atlas')
    if sha256(folder / 'maps_dbm.npy') != rec['sha256'] or (expected_sha and expected_sha != rec['sha256']):
        raise ValueError('Road atlas checksum mismatch')
    if sha256(folder / 'positions.npy') != rec['positions_sha256']:
        raise ValueError('Road atlas positions checksum mismatch')
    return rec, positions


def preview_map(cfg, maps, positions, buildings, index):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    root = Path(cfg['paths']['data']) / 'previews'
    root.mkdir(exist_ok=True)
    values = np.maximum(np.asarray(maps[index]), -120.)
    side = cfg['data']['nx'] * cfg['data']['grid-spacing-m']
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(values, origin='lower', extent=(0, side, 0, side), cmap='turbo',
                   vmin=-120., vmax=max(-119., float(values.max())))
    for b in buildings:
        ax.add_patch(Rectangle((b.xmin, b.ymin), b.xmax-b.xmin, b.ymax-b.ymin,
                               fill=False, edgecolor='white', linewidth=.65))
    x, y = positions[index, :2]
    ax.plot(x, y, 'kx', ms=9, mew=2, label='Source (ground)')
    ax.set(xlabel='x (m)', ylabel='y (m)',
           title=f'RSS at {cfg["data"]["receiver-height-m"]:g} m; source ({x:g}, {y:g}) m')
    ax.legend(loc='upper right', fontsize=8)
    fig.colorbar(im, ax=ax, label='RSS (dBm)')
    fig.tight_layout()
    fig.savefig(root / f'map_{index:04d}.png', dpi=180)
    plt.close(fig)


def open_rt(cfg, root, buildings, source):
    from .rt_device import configure_rt_device
    from .rt_dynamic import RTExperimentConfig, write_scene_xml, validate_ply_meshes, tune_receiver_batch
    d = cfg['data']
    backend = configure_rt_device(d['device'])
    from sionna.rt import load_scene, PlanarArray, PathSolver
    scene_dir = (root / 'scene').resolve()
    xml = write_scene_xml(scene_dir, buildings, d['nx'] * d['grid-spacing-m'])
    validate_ply_meshes(scene_dir)
    previous = Path.cwd()
    try:
        os.chdir(scene_dir)
        scene = load_scene(xml.name)
    finally:
        os.chdir(previous)
    scene.frequency = d['frequency-hz']
    scene.tx_array = PlanarArray(num_rows=1, num_cols=1, pattern='iso', polarization='V')
    scene.rx_array = PlanarArray(num_rows=1, num_cols=1, pattern='iso', polarization='V')
    solver = PathSolver(deterministic=True)
    x = (np.arange(d['nx'], dtype=np.float32)+.5)*d['grid-spacing-m']
    y = (np.arange(d['ny'], dtype=np.float32)+.5)*d['grid-spacing-m']
    xx, yy = np.meshgrid(x, y)
    receivers = np.column_stack([xx.ravel(), yy.ravel(), np.full(xx.size, d['receiver-height-m'], np.float32)])
    rt = RTExperimentConfig(nx=d['nx'], ny=d['ny'], grid_spacing_m=d['grid-spacing-m'],
        receiver_height_m=d['receiver-height-m'], frequency_hz=d['frequency-hz'], tx_height_m=0.,
        num_samples=d['num-samples'], max_depth=d['max-depth'], receiver_batch_size=d['receiver-batch-size'],
        auto_batch=d['auto-batch'], gpu_memory_fraction=d['gpu-memory-fraction'])
    rt, batch = tune_receiver_batch(scene, solver, source[None], [d['tx-power-dbm']], receivers, rt)
    return scene, solver, receivers, rt, dict(device=backend, batch_tuning=batch)


def generate_atlas(cfg, trajectory_only=False):
    from . import source_library as library
    d = cfg['data']
    root = Path(cfg['paths']['data']); root.mkdir(parents=True, exist_ok=True)
    key = fingerprint(cfg)
    meta = root / 'library.json'
    info = json.loads(meta.read_text(encoding='utf-8')) if meta.exists() else {}
    if info and info['fingerprint'] != key:
        raise ValueError('Library geometry/motion changed; use a new data directory')
    graph, buildings, _ = load_road(cfg)
    positions = road_positions(cfg, graph)
    _, heights = ground_grid(buildings, d['nx'], d['grid-spacing-m'])
    np.save(root / 'building_height_m.npy', heights)
    save_json(root / 'road_network.json', graph)
    info.update(version=STORAGE, fingerprint=key, buildings=[asdict(b) for b in buildings],
                target_tracks=d['sequences'], atlas_positions=len(positions), receiver_height_m=d['receiver-height-m'],
                frame_interval_s=d['truth-interval-s'], map_spacing_m=1.,
                aggregation='exact position lookup; unclipped single-source dBm; floor after power composition')
    save_json(meta, info)
    folder = root / 'position_map_library'; folder.mkdir(exist_ok=True)
    posfile = folder / 'positions.npy'
    if posfile.exists():
        if not np.array_equal(np.load(posfile), positions):
            raise ValueError('Road atlas position ordering changed')
    else:
        np.save(posfile, positions)
    tracks = []
    for i in range(d['sequences']):
        target = root / f'track_{i:04d}'; target.mkdir(exist_ok=True)
        states, route, speeds = route_states(cfg, buildings, i)
        ids = map_indices(states, positions)
        for filename, value in [('positions.npy', states), ('map_ids.npy', ids)]:
            path = target / filename
            if path.exists():
                if not np.array_equal(np.load(path), value):
                    raise ValueError(f'Saved track differs: {path}')
            else:
                np.save(path, value)
        save_json(target / 'route.json', dict(index=i, split=SPLIT_CYCLE[i%10],
            speed_mps=speeds.tolist(), route_yx=route))
        tracks.append(target)
    print(f'[atlas] {len(positions)} unique road positions at 1 m; {len(tracks)} continuous tracks use indices only', flush=True)
    if trajectory_only:
        print('[atlas] trajectories only; run data without --trajectory-only to generate RT maps', flush=True)
        return root
    mapfile = folder / 'maps_dbm.npy'
    donefile = folder / 'complete.json'
    preview_ids = set(np.linspace(0, len(positions)-1, min(d.get('preview-count', 6), len(positions)), dtype=int))
    if donefile.exists():
        atlas, _ = validate_atlas(root, cfg)
        print('[atlas] completed maps verified; no ray tracing needed', flush=True)
    else:
        progress = folder / 'progress.json'
        state = json.loads(progress.read_text(encoding='utf-8')) if progress.exists() else dict(completed=0, fingerprint=key)
        start = state['completed']
        if state['fingerprint'] != key or not 0 <= start <= len(positions):
            raise ValueError('Incompatible atlas generation progress')
        if start and not mapfile.exists():
            raise ValueError('Atlas progress exists but maps are missing')
        shape = (len(positions), d['ny'], d['nx'])
        maps = np.lib.format.open_memmap(mapfile, mode='r+' if mapfile.exists() else 'w+', dtype=np.float32, shape=shape)
        if maps.shape != shape or (start and not np.isfinite(maps[:start]).all()):
            raise ValueError('Invalid partial atlas maps')
        if start < len(positions):
            scene, solver, receivers, rt, runtime = open_rt(cfg, root, buildings, positions[start])
            info.update(runtime); save_json(meta, info)
            for j in range(start, len(positions)):
                began = time.perf_counter(); stats = {}
                values = library._trace_reused_map(scene, solver, positions[j:j+1], [d['tx-power-dbm']], receivers, rt, runtime_stats=stats)
                if not np.isfinite(values).all():
                    raise ValueError('Nonfinite RT output')
                maps[j] = values.reshape(d['ny'], d['nx']); maps.flush()
                rt = replace(rt, receiver_batch_size=stats.get('effective_batch_size', rt.receiver_batch_size))
                save_json(progress, dict(fingerprint=key, completed=j+1, total=len(positions)))
                print(f'[atlas] map={j+1}/{len(positions)} RT={time.perf_counter()-began:.2f}s', flush=True)
                if j in preview_ids:
                    preview_map(cfg, maps, positions, buildings, j)
        del maps
        atlas = dict(fingerprint=key, positions=len(positions), sha256=sha256(mapfile),
                     positions_sha256=sha256(posfile), spacing_m=1.)
        save_json(donefile, atlas)
    # Repair a missing preview after an interrupted plot without retracing.
    maps = np.load(mapfile, mmap_mode='r')
    for j in sorted(preview_ids):
        if not (root / 'previews' / f'map_{j:04d}.png').exists():
            preview_map(cfg, maps, positions, buildings, j)
    for target in tracks:
        # Existing frame archives remain readable; newly assembled clips save
        # only indices and point at the verified common atlas.
        old = target / 'complete.json'
        save_json(old, dict(fingerprint=key, frames=d['frames'], storage=STORAGE,
            sha256=sha256(target / 'map_ids.npy'), atlas_sha256=atlas['sha256'],
            split=json.loads((target / 'route.json').read_text(encoding='utf-8'))['split']))
        # Remove a legacy per-track RT archive after the shared atlas is
        # verified; keeping both copies would waste disk and create ambiguity.
        (target / 'single_dbm.npy').unlink(missing_ok=True)
    print(f'[atlas] ready: {len(positions)} shared maps, {len(tracks)} tracks; previews={root / "previews"}', flush=True)
    return root
