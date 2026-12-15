"""Sionna RT dynamic spectrum-map experiment.

This module is self-contained and follows the propagation stages used by the
project's Step-1--Step-4 RT pipeline: one random building scene is written to
a Mitsuba XML scene, many independent moving-transmitter sequences are traced
with LOS, reflection and diffraction enabled, and their received powers are
summed in the linear domain. A few configurable frames are rendered as PNGs;
compact per-sequence NPZ caches provide the non-redundant training data.

It is not imported by the normal smoke tests because an RT rollout can be
expensive.  Run it explicitly with ``scripts/generate_rt_dynamic_sequence.py``.
"""
from __future__ import annotations

import json
import hashlib
import gc
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class BuildingBox:
    xmin: float
    xmax: float
    ymin: float
    ymax: float
    height: float

    def contains(self, x: float, y: float, z: float = 0.0) -> bool:
        return self.xmin <= x <= self.xmax and self.ymin <= y <= self.ymax and z <= self.height


@dataclass(frozen=True)
class RTExperimentConfig:
    # If width_m is omitted, the physical square is derived as
    # ``nx * grid_spacing_m``: default 128 m square, sampled at cell centers.
    width_m: float | None = None
    height_m: float = 40.0
    nx: int = 128
    ny: int = 128
    nz: int = 16
    frames: int = 1200
    decision_interval_s: float = 0.5
    num_sequences: int = 30
    num_sources: int = 3
    sequence_mode: str = 'legacy'
    coverage_bins: int = 8
    coverage_candidates: int = 4
    frequency_hz: float = 6.7e9
    grid_spacing_m: float = 1.0
    receiver_batch_size: int = 512
    rt_device: str = 'auto'
    auto_batch: bool = True
    gpu_memory_fraction: float = .8
    max_receiver_batch_size: int = 16384
    rt_mode: str = "reuse"
    cleanup_interval_frames: int = 16
    export_training_cache: bool = True
    visualize_sequences: int = 1
    visualize_frame_stride: int = 50
    resume: bool = True
    # One fixed flight/receiver height for the 2-D experiment.  It is allowed
    # to vary between experiments, but only this layer is rendered.
    receiver_height_m: float = 15.0
    tx_height_m: float = 0.0
    tx_power_dbm: tuple[float, ...] | None = None
    source_speed_choices_mps: tuple[float, ...] = (4.0, 10.0, 20.0)
    source_turn_probability: float = 0.0
    source_event_enabled: bool = True
    source_speed_switch_enabled: bool = False
    source_active_frames: tuple[int, int] = (70, 140)
    source_absent_frames: tuple[int, int] = (20, 50)
    source_speed_switch_frames: tuple[int, int] = (24, 60)
    source_off_frame: int | None = None
    source_birth_frame: int | None = None
    source_event_slot: int | None = None
    # Retained only for reading historical experiment metadata. Ground-source
    # trajectories use the discrete choices and explicit lifecycle above.
    source_speed_min_mps: float = 2.0
    source_speed_max_mps: float = 5.0
    source_respawn_distance_m: float = 30.0
    source_offline_frames: int = 8
    max_depth: int = 3
    num_samples: float = 1e5
    los: bool = True
    reflection: bool = True
    diffraction: bool = True
    vmin_dbm: float = -120.0
    vmax_dbm: float = -40.0
    seed: int = 20261014
    rss_floor_dbm: float = -120.0
    building_layout: str = 'legacy'
    source_counts: tuple[int, ...] = (1, 2, 3)

    @property
    def world_size_m(self) -> float:
        return float(self.width_m if self.width_m is not None else self.nx * self.grid_spacing_m)

    def validate(self) -> None:
        if (not self.source_counts or len(set(self.source_counts))!=len(self.source_counts)
            or any(type(n) is not int or n not in (1,2,3) for n in self.source_counts)):
            raise ValueError('source_counts must contain distinct counts from 1,2,3')
        if not np.isfinite(self.rss_floor_dbm) or self.building_layout not in {'legacy','urban_preview'}:
            raise ValueError('invalid RSS floor or building layout')
        if min(self.frames,self.num_sequences,self.nx,self.ny)<1:
            raise ValueError('frames, sequence count and grid dimensions must be positive')
        if self.sequence_mode not in {'legacy','balanced_motion'}:
            raise ValueError('unknown sequence_mode')
        if min(self.coverage_bins,self.coverage_candidates)<1:
            raise ValueError('coverage bins and candidates must be positive')
        if self.sequence_mode=='balanced_motion' and self.num_sources!=3:
            raise ValueError('balanced_motion cycles through 1/2/3 sources; set sources=3')
        if self.width_m is not None and self.width_m <= 0 or self.height_m <= 0:
            raise ValueError("world dimensions must be positive")
        if self.grid_spacing_m <= 0 or self.receiver_batch_size < 1:
            raise ValueError("grid_spacing_m and receiver_batch_size must be positive")
        if self.rt_device not in {'auto','cpu','cuda'} or not .1<=self.gpu_memory_fraction<=.95 or self.max_receiver_batch_size<1:
            raise ValueError('invalid RT device, memory fraction or maximum batch')
        if self.rt_mode not in {"legacy", "reuse"} or self.cleanup_interval_frames < 0:
            raise ValueError("rt_mode must be legacy/reuse; cleanup interval must be nonnegative")
        if self.decision_interval_s <= 0:
            raise ValueError("decision_interval_s must be positive")
        if self.nx != self.ny:
            raise ValueError("this fixed square scene requires nx == ny")
        if not 1 <= self.num_sources <= 3:
            raise ValueError("the ground-source experiment supports 1 to 3 active source slots")
        if self.tx_height_m < 0 or self.receiver_height_m <= 0:
            raise ValueError("transmitter height must be nonnegative and receiver height positive")
        if not self.source_speed_choices_mps or any(not np.isfinite(v) or v <= 0 for v in self.source_speed_choices_mps):
            raise ValueError("source speed choices must be finite positive values")
        if not 0 <= self.source_turn_probability <= 1:
            raise ValueError("source_turn_probability must be in [0, 1]")
        for bounds in (self.source_active_frames,self.source_absent_frames,self.source_speed_switch_frames):
            if len(bounds)!=2 or not 1<=bounds[0]<=bounds[1]:
                raise ValueError('event duration bounds must be positive ordered frame counts')
        source_event_frames(self)
        if not (0 < self.source_speed_min_mps <= self.source_speed_max_mps):
            raise ValueError("source speed interval must satisfy 0 < min <= max")
        if self.source_respawn_distance_m <= 0 or self.source_offline_frames < 1:
            raise ValueError("source respawn distance and offline frames must be positive")
        implied_width = self.nx * self.grid_spacing_m
        if self.width_m is not None and not np.isclose(self.width_m, implied_width, rtol=0.0, atol=1e-5):
            raise ValueError(
                "width_m must equal nx * grid_spacing_m to keep every cell at the requested physical size; "
                f"got width_m={self.width_m}, nx*spacing={implied_width}"
            )
        if min(self.nx, self.ny, self.nz, self.frames, self.num_sequences,
               self.num_sources, self.visualize_frame_stride) < 1:
            raise ValueError("grid, frame, sequence, source and visualization-stride counts must be positive")
        if self.visualize_sequences < 0:
            raise ValueError("visualize_sequences must be non-negative")
        if self.tx_power_dbm is not None and len(self.tx_power_dbm) != self.num_sources:
            raise ValueError("tx_power_dbm must have one value per source")
        if self.tx_power_dbm is not None and (not np.all(np.isfinite(self.tx_power_dbm)) or
                                            not np.allclose(self.tx_power_dbm, self.tx_power_dbm[0])):
            raise ValueError("all transmitters must have the same finite power in this experiment")


def sample_buildings(rng: np.random.Generator, width_m: float, height_m: float,
                     count: int | None = None) -> list[BuildingBox]:
    """Sample a configurable number of non-degenerate axis-aligned buildings.

    The default remains a random 3--5 buildings for the paper's baseline, but
    callers may request any positive count when scaling the scene.
    """
    count = int(count if count is not None else rng.integers(3, 6))
    if count < 1:
        raise ValueError("building count must be positive")
    buildings: list[BuildingBox] = []
    for _ in range(count):
        for _attempt in range(200):
            # Scale footprints with the physical area so that a 320 m scene
            # does not contain buildings that are only a few grid cells wide.
            side_lo = max(3.0, min(10.0, 0.06 * width_m))
            side_hi = max(side_lo + 1.0, min(60.0, 0.16 * width_m, 0.35 * width_m))
            sx = float(rng.uniform(side_lo, side_hi))
            sy = float(rng.uniform(side_lo, side_hi))
            x0 = float(rng.uniform(2.0, width_m - sx - 2.0))
            y0 = float(rng.uniform(2.0, width_m - sy - 2.0))
            h = float(rng.uniform(max(8.0, height_m * .25), height_m * .9))
            candidate = BuildingBox(x0, x0 + sx, y0, y0 + sy, h)
            # Keep building footprints from being almost coincident; touching
            # layouts remain possible and are useful for difficult RT scenes.
            separated = all(
                candidate.xmax < b.xmin - 1.5 or candidate.xmin > b.xmax + 1.5 or
                candidate.ymax < b.ymin - 1.5 or candidate.ymin > b.ymax + 1.5
                for b in buildings
            )
            if separated:
                buildings.append(candidate)
                break
        else:
            raise RuntimeError("could not sample a separated building layout")
    return buildings


def sample_preview_buildings(seed, width_m, count=12):
    """Same 35--80 m footprints and 20--40 m heights as the reviewed preview."""
    rng=np.random.default_rng(seed);buildings=[]
    for _ in range(count):
        for attempt in range(10000):
            sx,sy=rng.uniform(35,80,2)
            x,y=rng.uniform(15,width_m-95,2)
            b=BuildingBox(float(x),float(x+sx),float(y),float(y+sy),float(rng.uniform(20,40)))
            if all(b.xmax<q.xmin-10 or b.xmin>q.xmax+10 or b.ymax<q.ymin-10 or b.ymin>q.ymax+10 for q in buildings):
                buildings.append(b);break
        else:raise RuntimeError('cannot place preview building layout')
    return buildings


def _free_xy(x: float, y: float, buildings: Iterable[BuildingBox]) -> bool:
    return not any(b.xmin <= x <= b.xmax and b.ymin <= y <= b.ymax for b in buildings)


def _segment_clear(a: np.ndarray, b: np.ndarray, buildings: Iterable[BuildingBox],
                   clearance: float = 0.05) -> bool:
    """Exact segment/AABB intersection in XY, including a small wall clearance."""
    delta = np.asarray(b[:2], dtype=float) - a[:2]
    for box in buildings:
        lo = np.array([box.xmin, box.ymin]) - clearance
        hi = np.array([box.xmax, box.ymax]) + clearance
        enter, leave = 0.0, 1.0
        for axis in range(2):
            if abs(delta[axis]) < 1e-12:
                if a[axis] < lo[axis] or a[axis] > hi[axis]:
                    break
            else:
                u, v = sorted(((lo[axis]-a[axis])/delta[axis], (hi[axis]-a[axis])/delta[axis]))
                enter, leave = max(enter, u), min(leave, v)
                if enter > leave:
                    break
        else:
            return False
    return True


def source_event_frames(cfg: RTExperimentConfig) -> tuple[int, int] | None:
    """Frame indices are zero based; [off, birth) is absent."""
    if not cfg.source_event_enabled:
        return None
    if cfg.frames < 3:
        if cfg.source_off_frame is not None or cfg.source_birth_frame is not None:
            raise ValueError("explicit disappearance/birth requires at least 3 frames")
        return None
    if cfg.source_off_frame is None and cfg.source_birth_frame is None:
        return None  # Default lifecycle is randomized and recurring, not fixed-time.
    if cfg.source_off_frame is None or cfg.source_birth_frame is None:
        raise ValueError('explicit lifecycle requires both off and birth frames')
    off = cfg.source_off_frame
    birth = cfg.source_birth_frame if cfg.source_birth_frame is not None else max(off+1, int(cfg.frames * .55))
    if not 1 <= off < birth < cfg.frames:
        raise ValueError("event frames must satisfy 1 <= off < birth < frames")
    if cfg.source_event_slot is not None and not 0 <= cfg.source_event_slot < cfg.num_sources:
        raise ValueError("source_event_slot outside source slot range")
    return int(off), int(birth)


@dataclass
class SourceTrajectories:
    positions: np.ndarray
    active: np.ndarray
    track_ids: np.ndarray
    speed_mps: np.ndarray
    velocity_mps: np.ndarray
    velocity_valid: np.ndarray
    events: list[dict]


def sample_source_states(cfg: RTExperimentConfig, buildings: list[BuildingBox],
                         rng: np.random.Generator,initial_positions=None) -> SourceTrajectories:
    """Piecewise constant-speed, obstacle-free steps with recurring random events.

    A direction is held until a random turn or an obstacle. Reverse motion is
    always a feasible fallback after an accepted step of the same length.
    Sources may pass each other: proximity never triggers disappearance.
    """
    cfg.validate()
    world, margin = cfg.world_size_m, 0.1
    angles = np.linspace(0., 2*np.pi, 360, endpoint=False)
    directions = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    paths = np.zeros((cfg.frames, cfg.num_sources, 3), np.float32)
    active = np.ones((cfg.frames, cfg.num_sources), bool)
    ids = np.full(active.shape, -1, np.int32)
    speeds = np.zeros(active.shape, np.float32)
    headings = np.zeros((cfg.num_sources, 2), float)
    event = source_event_frames(cfg)
    slot = int(cfg.source_event_slot if cfg.source_event_slot is not None else rng.integers(cfg.num_sources))
    events = []
    recurring=cfg.source_event_enabled and event is None
    def duration(bounds):return int(rng.integers(bounds[0],bounds[1]+1))
    lifecycle_due=np.array([duration(cfg.source_active_frames) for _ in range(cfg.num_sources)])
    switch_due=np.array([duration(cfg.source_speed_switch_frames) for _ in range(cfg.num_sources)])
    current_ids=np.arange(cfg.num_sources)
    next_identity=cfg.num_sources
    if event:
        off, birth = event
        active[off:birth, slot] = False
        events = [dict(frame=off, time_s=off*cfg.decision_interval_s, kind="disappear", slot=slot, track_id=slot),
                  dict(frame=birth, time_s=birth*cfg.decision_interval_s, kind="birth", slot=slot, track_id=cfg.num_sources)]

    def advance(point, direction, speed):
        candidate = point.astype(float).copy()
        candidate[:2] += direction * speed * cfg.decision_interval_s
        if (np.all(candidate[:2] >= margin) and np.all(candidate[:2] <= world-margin)
                and _segment_clear(point, candidate, buildings)):
            return candidate.astype(np.float32)
        return None

    def draw_birth(slot_index):
        speed = float(rng.choice(cfg.source_speed_choices_mps))
        for attempt in range(10000):
            point=(np.asarray(initial_positions[slot_index],np.float32).copy() if t==0 and initial_positions is not None
                else np.array([*rng.uniform(margin, world-margin, 2), cfg.tx_height_m], np.float32))
            if not _segment_clear(point, point, buildings):
                continue
            direction = directions[int(rng.integers(len(directions)))]
            if advance(point, direction, speed) is not None:
                return point, direction, speed
        raise RuntimeError("cannot place a source with a full constant-speed free step; enlarge the scene or reduce dt")

    for t in range(cfg.frames):
        if recurring and t>0:
            active[t]=active[t-1]
            # Births first; always retain at least one source in the scene.
            for k in range(cfg.num_sources):
                if not active[t,k] and t>=lifecycle_due[k]:
                    active[t,k]=True
                    current_ids[k]=next_identity;next_identity+=1
                    lifecycle_due[k]=t+duration(cfg.source_active_frames)
                    switch_due[k]=t+duration(cfg.source_speed_switch_frames)
                    events.append(dict(frame=t,time_s=t*cfg.decision_interval_s,kind='birth',slot=k,track_id=int(current_ids[k])))
            for k in range(cfg.num_sources):
                if active[t,k] and active[t-1,k] and t>=lifecycle_due[k]:
                    if active[t].sum()>1:
                        active[t,k]=False
                        lifecycle_due[k]=t+duration(cfg.source_absent_frames)
                        events.append(dict(frame=t,time_s=t*cfg.decision_interval_s,kind='disappear',slot=k,track_id=int(current_ids[k])))
                    else:lifecycle_due[k]=t+1
        for k in range(cfg.num_sources):
            if not active[t, k]:
                paths[t, k] = paths[t-1, k]  # ignored placeholder, masked by active
                continue
            if t == 0 or not active[t-1, k]:
                paths[t, k], headings[k], speeds[t, k] = draw_birth(k)
                ids[t, k] = int(current_ids[k]) if recurring else (k if t == 0 else cfg.num_sources)
                continue
            speeds[t, k], ids[t, k] = speeds[t-1, k], ids[t-1, k]
            if (recurring or cfg.source_speed_switch_enabled) and t>=switch_due[k]:
                choices=[v for v in cfg.source_speed_choices_mps if v!=speeds[t,k]]
                if choices:
                    speeds[t,k]=rng.choice(choices)
                    events.append(dict(frame=t,time_s=t*cfg.decision_interval_s,kind='speed_switch',slot=k,
                        track_id=int(ids[t,k]),old_speed_mps=float(speeds[t-1,k]),new_speed_mps=float(speeds[t,k])))
                switch_due[k]=t+duration(cfg.source_speed_switch_frames)
            previous = paths[t-1, k]
            order = [headings[k]]
            if rng.random() < cfg.source_turn_probability:
                order.insert(0, directions[int(rng.integers(len(directions)))])
            order.extend(directions[rng.permutation(len(directions))])
            order.append(-headings[k])
            for direction in order:
                candidate = advance(previous, direction, speeds[t, k])
                if candidate is not None:
                    paths[t, k], headings[k] = candidate, direction
                    break
            else:
                raise RuntimeError(f"no constant-speed step at frame {t}, slot {k}; source is never silently removed")
    velocity = np.zeros((cfg.frames, cfg.num_sources, 2), np.float32)
    valid = np.zeros(active.shape, bool)
    valid[1:] = active[1:] & active[:-1] & (ids[1:] == ids[:-1])
    velocity[1:] = np.where(valid[1:, :, None], np.diff(paths[:, :, :2], axis=0)/cfg.decision_interval_s, 0.)
    return SourceTrajectories(paths, active, ids, speeds, velocity, valid, events)


def sample_source_trajectories(cfg: RTExperimentConfig, buildings: list[BuildingBox],
                               rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Compatibility interface; new consumers can request full source states."""
    states = sample_source_states(cfg, buildings, rng)
    return states.positions, states.active


def _write_box_ply(path: Path, box: BuildingBox, zmin: float = 0.0) -> None:
    x0, x1, y0, y1, z1 = box.xmin, box.xmax, box.ymin, box.ymax, box.height
    vertices = [(x0, y0, zmin), (x1, y0, zmin), (x1, y1, zmin), (x0, y1, zmin),
                (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    # Use triangles rather than quads.  Sionna's Mitsuba PLY plugin is strict
    # about the face stream and accepts the same 12-triangle convention as the
    # Step-2/Step-4 scene assets.
    faces = [(0, 1, 2), (0, 2, 3), (4, 6, 5), (4, 7, 6),
             (0, 4, 5), (0, 5, 1), (1, 5, 6), (1, 6, 2),
             (2, 6, 7), (2, 7, 3), (3, 7, 4), (3, 4, 0)]
    with path.open("w", encoding="ascii") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(vertices)}\nproperty float x\nproperty float y\nproperty float z\n")
        f.write(f"element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n")
        for v in vertices: f.write("%.6f %.6f %.6f\n" % v)
        for face in faces: f.write("3 " + " ".join(map(str, face)) + "\n")
        f.flush()


def write_scene_xml(scene_dir: Path, buildings: list[BuildingBox], width_m: float) -> Path:
    scene_dir.mkdir(parents=True, exist_ok=True)
    mesh_dir = scene_dir / "meshes"; mesh_dir.mkdir(exist_ok=True)
    # A 1 cm numerical clearance keeps physical z=0 transmitters outside the floor.
    _write_box_ply(mesh_dir / "floor.ply", BuildingBox(0.0, width_m, 0.0, width_m, -0.01), zmin=-0.06)
    for i, b in enumerate(buildings, 1): _write_box_ply(mesh_dir / f"building_{i}.ply", b)
    lines = [
        '<scene version="2.1.0">',
        ' <integrator type="path"><integer name="max_depth" value="8"/></integrator>',
        ' <bsdf type="twosided" id="itu_concrete"><bsdf type="diffuse"><rgb name="reflectance" value="0.55 0.55 0.55"/></bsdf></bsdf>',
        ' <shape type="ply" id="floor"><string name="filename" value="meshes/floor.ply"/><ref id="itu_concrete" name="bsdf"/></shape>',
    ]
    for i in range(1, len(buildings) + 1):
        lines.append(f' <shape type="ply" id="building-{i}"><string name="filename" value="meshes/building_{i}.ply"/><ref id="itu_concrete" name="bsdf"/></shape>')
    lines.append("</scene>")
    xml = scene_dir / "random_buildings.xml"; xml.write_text("\n".join(lines), encoding="utf-8")
    return xml


def validate_ply_meshes(scene_dir: Path) -> None:
    """Strictly validate our generated ASCII PLY stream before Sionna loads it."""
    for path in sorted((scene_dir / "meshes").glob("*.ply")):
        lines = path.read_text(encoding="ascii").splitlines()
        if "end_header" not in lines:
            raise ValueError(f"PLY missing end_header: {path}")
        end = lines.index("end_header")
        nv = nf = None
        for line in lines[:end]:
            parts = line.split()
            if parts[:2] == ["element", "vertex"]: nv = int(parts[2])
            if parts[:2] == ["element", "face"]: nf = int(parts[2])
        payload = lines[end + 1:]
        if nv is None or nf is None or len(payload) != nv + nf:
            raise ValueError(f"PLY payload mismatch in {path}: vertices={nv}, faces={nf}, lines={len(payload)}")
        for row in payload[:nv]:
            if len(row.split()) != 3: raise ValueError(f"invalid vertex row in {path}: {row}")
        for row in payload[nv:]:
            p = row.split()
            if len(p) != 4 or p[0] != "3" or any(int(i) < 0 or int(i) >= nv for i in p[1:]):
                raise ValueError(f"invalid triangle row in {path}: {row}")


def _trace_scalar_map(scene, solver, tx_position, tx_power_dbm,
                      receiver_xyz: np.ndarray, cfg: RTExperimentConfig):
    """Trace one transmitter against a receiver grid and return dB values."""
    from sionna.rt import Receiver, Transmitter
    # Sionna keeps all receiver/path tensors alive until the call returns.
    # Batch the grid so 50-frame runs do not require one enormous allocation.
    chunks = []
    total_batches = int(np.ceil(len(receiver_xyz) / int(cfg.receiver_batch_size)))
    for batch_index, start in enumerate(range(0, len(receiver_xyz), int(cfg.receiver_batch_size)), 1):
        batch = receiver_xyz[start:start + int(cfg.receiver_batch_size)]
        print(f"[data]   RT receiver batch {batch_index}/{total_batches}", flush=True)
        for name in list(scene.receivers.keys()):
            scene.remove(name)
        for i, p in enumerate(batch):
            scene.add(Receiver(name=f"rx_{i}", position=p.tolist(), orientation=[0.0, 0.0, 0.0]))
        for name in list(scene.transmitters.keys()):
            scene.remove(name)
        scene.add(Transmitter(name="tx", position=tx_position.tolist(), orientation=[0.0, 0.0, 0.0], power_dbm=float(tx_power_dbm)))
        paths = solver(scene, max_depth=int(cfg.max_depth),
                       samples_per_src=int(cfg.num_samples), los=bool(cfg.los),
                       specular_reflection=bool(cfg.reflection),
                       diffraction=bool(cfg.diffraction), synthetic_array=True)
        a, _tau = paths.cir()
        a_complex = a[0].numpy() + 1j * a[1].numpy()
        path_power = np.sum(np.abs(a_complex) ** 2, axis=4)
        values = 10.0 * np.log10(np.maximum(path_power[:, 0, 0, 0, 0], 1e-30))
        values = np.asarray(values, dtype=np.float32).reshape(-1)
        if values.size != len(batch):
            raise RuntimeError(f"unexpected RT map size {values.shape}; receivers={len(batch)}")
        chunks.append(values + np.float32(tx_power_dbm))
        del paths, a, a_complex, path_power
        try:
            import drjit
            drjit.flush_malloc_cache()
        except Exception:
            pass
        gc.collect()
    return np.concatenate(chunks, axis=0)


def _trace_reused_map(scene, solver, tx_positions, tx_powers_dbm,
                      receiver_xyz: np.ndarray, cfg: RTExperimentConfig, progress=False,allow_oom_retry=True,runtime_stats=None,profile=False):
    """Preserve single-Tx path solving while reusing devices and allocator.

    Unlike a multi-Tx solver call, this keeps the candidate-generation tensor
    dimensions and default seed identical to the legacy path. No propagation
    interpolation, sampling-budget reduction, or physics switch is applied.
    Returns combined dBm in flattened receiver order, matching legacy floors.
    """
    from sionna.rt import Receiver, Transmitter
    profiling=profile
    if profiling:
        import drjit as dr
        def mark():
            dr.sync_thread()
            return time.perf_counter()
        totals={key:0. for key in ('receiver_setup_s','solver_s','cir_to_numpy_s','numpy_reduce_s')}
    positions=np.asarray(tx_positions,dtype=np.float32)
    powers=np.asarray(tx_powers_dbm,dtype=np.float32)
    if len(positions)!=len(powers): raise ValueError("positions/powers mismatch")
    if not len(positions): return np.full(len(receiver_xyz),-300.,np.float64)
    for name in list(scene.receivers): scene.remove(name)
    for name in list(scene.transmitters): scene.remove(name)
    tx=Transmitter(name="tx",position=positions[0].tolist(),orientation=[0.,0.,0.],power_dbm=float(powers[0]))
    scene.add(tx)
    chunks=[];batch_size=cfg.receiver_batch_size;start=0;batch_index=0
    while start<len(receiver_xyz):
        if profiling:phase_start=mark()
        batch_index+=1;total_batches=batch_index-1+int(np.ceil((len(receiver_xyz)-start)/batch_size))
        if progress: print(f"[data]   reused RT receiver batch {batch_index}/{total_batches}, sources={len(positions)}",flush=True)
        for name in list(scene.receivers): scene.remove(name)
        batch=receiver_xyz[start:start+batch_size]
        for i,point in enumerate(batch):
            scene.add(Receiver(name=f"rx_{i}",position=point.tolist(),orientation=[0.,0.,0.]))
        if profiling:totals['receiver_setup_s']+=mark()-phase_start
        linear=np.zeros(len(batch),np.float64)
        try:
            for point,power in zip(positions,powers):
                tx.position=point.tolist();tx.power_dbm=float(power)
                if profiling:phase_start=mark()
                paths=solver(scene,max_depth=int(cfg.max_depth),samples_per_src=int(cfg.num_samples),
                    los=bool(cfg.los),specular_reflection=bool(cfg.reflection),
                    diffraction=bool(cfg.diffraction),synthetic_array=True,seed=42)
                if profiling:totals['solver_s']+=mark()-phase_start;phase_start=mark()
                coefficients,_=paths.cir(out_type="numpy")
                if profiling:totals['cir_to_numpy_s']+=mark()-phase_start;phase_start=mark()
                if coefficients.ndim!=6 or coefficients.shape[2]!=1:
                    raise RuntimeError(f"unexpected single-Tx CIR shape {coefficients.shape}")
                gain=np.sum(np.abs(coefficients)**2,axis=4)[:,0,0,0,0]
                if gain.shape!=(len(batch),): raise RuntimeError("RT receiver count mismatch")
                db=(10*np.log10(np.maximum(gain,1e-30))).astype(np.float32)+np.float32(power)
                linear+=10.**(db.astype(np.float64)/10.)
                del paths,coefficients,gain
                if profiling:totals['numpy_reduce_s']+=mark()-phase_start
        except Exception as exc:
            from .rt_device import is_memory_error,release_rt_memory
            if not allow_oom_retry or not is_memory_error(exc) or batch_size<=1:raise
            batch_size=max(1,batch_size//2)
            for name in list(scene.receivers):scene.remove(name)
            release_rt_memory()
            print(f'[device] OOM: retry same receiver offset={start} with batch={batch_size}',flush=True)
            continue
        chunks.append(10*np.log10(np.maximum(linear,1e-30)))
        start+=len(batch)
    if runtime_stats is not None:
        runtime_stats['effective_batch_size']=batch_size
        if profiling:runtime_stats.update(totals)
    return np.concatenate(chunks)


def tune_receiver_batch(scene,solver,positions,powers,receivers,cfg):
    """Benchmark actual scene throughput; never lower path samples or physics."""
    from .rt_device import gpu_inventory,release_rt_memory,is_memory_error
    import mitsuba as mi
    if not cfg.auto_batch or cfg.rt_mode!='reuse' or not mi.variant().startswith('cuda'):
        return cfg,{'enabled':False,'batch_size':cfg.receiver_batch_size,'reason':'CPU or manual batch'}
    limit=min(len(receivers),cfg.max_receiver_batch_size)
    sizes=[];size=min(128,limit)
    while True:
        sizes.append(size)
        if size==limit:break
        size=min(size*2,limit)
    rows=[];best=0.;chosen=sizes[0]
    # Distributed grid points exercise mixed LOS and blocked regions.
    order=np.random.default_rng(42).permutation(len(receivers))
    for size in sizes:
        release_rt_memory()
        try:
            trial=replace(cfg,receiver_batch_size=size)
            _trace_reused_map(scene,solver,positions,powers,receivers[order[:size]],trial,allow_oom_retry=False)
            started=time.perf_counter()
            _trace_reused_map(scene,solver,positions,powers,receivers[order[:size]],trial,allow_oom_retry=False)
            elapsed=time.perf_counter()-started;rate=size/elapsed
            inventory=gpu_inventory()
            # If device identity is ambiguous, use the most conservative visible GPU reading.
            used=max((1-g['free_mib']/g['total_mib'] for g in inventory),default=0.)
            rows.append({'batch':size,'seconds':elapsed,'receivers_per_s':rate,'device_used_fraction_after_call':used})
            print(f'[device] benchmark batch={size} throughput={rate:.1f} receivers/s memory_after={used:.1%}',flush=True)
            if used<=cfg.gpu_memory_fraction and rate>best:chosen=size;best=rate
            if used>cfg.gpu_memory_fraction:break
        except Exception as exc:
            if not is_memory_error(exc):raise
            rows.append({'batch':size,'out_of_memory':True});release_rt_memory();break
    release_rt_memory()
    print(f'[device] selected receiver batch={chosen}; measured throughput, target memory<={cfg.gpu_memory_fraction:.0%}',flush=True)
    return replace(cfg,receiver_batch_size=chosen),{'enabled':True,'batch_size':chosen,'trials':rows,
        'memory_note':'nvidia-smi after-call memory, not peak; OOM retry remains active'}


def _atomic_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _state_payload(states: SourceTrajectories, cfg: RTExperimentConfig, powers: np.ndarray) -> dict:
    return dict(
        source_positions_xyz=states.positions, source_active=states.active,
        source_track_ids=states.track_ids, source_speed_mps=states.speed_mps,
        source_velocity_mps=states.velocity_mps, source_velocity_valid=states.velocity_valid,
        transmitter_powers_dbm=np.broadcast_to(powers, states.active.shape).copy(),
        timestamps_s=np.arange(cfg.frames, dtype=np.float64)*cfg.decision_interval_s,
        tx_height_m=np.float32(cfg.tx_height_m), receiver_height_m=np.float32(cfg.receiver_height_m),
        grid_spacing_m=np.float32(cfg.grid_spacing_m), decision_interval_s=np.float32(cfg.decision_interval_s),
        source_events_json=np.asarray(json.dumps(states.events)))


def _plot_frame(path, values, buildings, states, t, cfg):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    fig, ax = plt.subplots(figsize=(7.2, 6.2), constrained_layout=True)
    world = cfg.world_size_m
    if values is not None:
        im = ax.imshow(values, origin="lower", extent=[0,world,0,world], cmap="turbo",
                       vmin=cfg.vmin_dbm, vmax=cfg.vmax_dbm, aspect="equal")
        fig.colorbar(im, ax=ax, label="Received power (dBm)")
    for box in buildings:
        ax.add_patch(Rectangle((box.xmin,box.ymin),box.xmax-box.xmin,box.ymax-box.ymin,
                              facecolor="lightgray",edgecolor="black",linewidth=.7,alpha=.9))
    if values is None:
        for identity in np.unique(states.track_ids[states.active]):
            mask = states.track_ids == identity
            points = states.positions[mask]
            speed = states.speed_mps[mask][0]
            ax.plot(points[:,0],points[:,1],linewidth=.7,label=f"ID {identity}, {speed:g} m/s")
            ax.scatter(points[0,0],points[0,1],s=15)
        ax.set_title(f"Source trajectories (TX z={cfg.tx_height_m:g} m); dots mark births")
    else:
        mask = states.active[t]
        ax.scatter(states.positions[t,mask,0],states.positions[t,mask,1],c="black",s=25,marker="x",label="ground source")
        ax.set_title(f"Frame {t:04d} | RX z={cfg.receiver_height_m:g} m | active={mask.sum()}\n"
                     f"{cfg.nx} x {cfg.ny}, {cfg.grid_spacing_m:g} m/cell | RT snapshot interval {cfg.decision_interval_s:g} s")
    ax.set(xlim=(0,world),ylim=(0,world),xlabel="X (m)",ylabel="Y (m)",aspect="equal")
    ax.legend(loc="upper right",fontsize=7)
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=160);plt.close(fig)


def run_rt_sequence(output_root: str | Path, cfg: RTExperimentConfig,
                    building_count: int | None = None, trajectory_only: bool = False) -> Path:
    """Direct RT at every cell, with durable per-frame checkpoint/resume."""
    cfg.validate()
    output_root = Path(output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    buildings = (sample_preview_buildings(cfg.seed,cfg.world_size_m,building_count or 12)
                 if cfg.building_layout=='urban_preview' else
                 sample_buildings(np.random.default_rng(cfg.seed), cfg.world_size_m, cfg.height_m, building_count))
    balanced=cfg.sequence_mode=='balanced_motion'
    version='balanced_motion_floor_v2' if balanced else 'ground_recurring_floor_v3'
    if balanced:
        from .motion_corpus import build_motion_corpus,write_corpus_report
        specs,sequence_configs,all_states,ground_free=build_motion_corpus(cfg,buildings)
    else:
        specs=[dict(sequence_index=i,source_count=cfg.num_sources,
                    trajectory_seed=int(cfg.seed+100_003*(i+1))) for i in range(cfg.num_sequences)]
        sequence_configs=[cfg]*cfg.num_sequences
        all_states=[sample_source_states(cfg,buildings,np.random.default_rng(s['trajectory_seed'])) for s in specs]
    trajectory_seeds=[s['trajectory_seed'] for s in specs]
    fingerprint_config = asdict(cfg)
    # Preserve existing default-corpus resume fingerprints.
    if cfg.source_counts==(1,2,3):fingerprint_config.pop('source_counts',None)
    operational=('resume','visualize_sequences','visualize_frame_stride','rt_device','auto_batch',
                 'gpu_memory_fraction','max_receiver_batch_size','receiver_batch_size','cleanup_interval_frames')
    if balanced:operational+=('num_sequences',)
    for key in operational:
        fingerprint_config.pop(key,None)
    fingerprint = hashlib.sha256(json.dumps(dict(config=fingerprint_config,buildings=[asdict(b) for b in buildings],
                                                generator_version=version),sort_keys=True).encode()).hexdigest()
    metadata_path = output_root / "metadata.json"
    if metadata_path.exists():
        previous = json.loads(metadata_path.read_text(encoding="utf-8"))
        if not cfg.resume:
            raise FileExistsError(f"output already contains an experiment: {output_root}; use --resume or another directory")
        if previous.get("fingerprint") != fingerprint:
            old_config={k:v for k,v in previous.get('config',{}).items() if k not in operational}
            if cfg.source_counts==(1,2,3):old_config.pop('source_counts',None)
            same_config=json.dumps(old_config,sort_keys=True)==json.dumps(fingerprint_config,sort_keys=True)
            same_buildings=previous.get('buildings')==[asdict(b) for b in buildings]
            if not (same_config and same_buildings and previous.get('generator_version')==version):
                raise ValueError("resume configuration does not match existing experiment; use a new output directory")
            # Preserve old progress fingerprints when only backend/batching changed.
            fingerprint=previous['fingerprint']
        if balanced and previous.get('config',{}).get('num_sequences',0)>cfg.num_sequences:
            raise ValueError('cannot shrink an existing motion corpus; keep or increase sequences')
    complete=[]
    for index in range(cfg.num_sequences):
        cache=output_root/f'sequence_{index:04d}'/'training_sequence.npz'
        if not cache.exists():continue
        try:
            with np.load(cache) as saved:
                maps=saved['maps_dbm']
                if maps.shape!=(cfg.frames,cfg.ny,cfg.nx) or not np.isfinite(maps).all():
                    raise ValueError('invalid map shape or nonfinite maps')
                if maps.min()<cfg.rss_floor_dbm:
                    raise ValueError('completed maps violate the configured RSS floor')
                if saved['source_positions_xyz'].shape!=(cfg.frames,specs[index]['source_count'],3):
                    raise ValueError('invalid source shape')
                if balanced and str(saved.get('dataset_split',''))!=specs[index]['split']:
                    raise ValueError('invalid fixed sequence split')
        except Exception as exc:
            raise ValueError(f'Existing completed cache is invalid: {cache}: {exc}') from exc
        complete.append(index)
    print(f'[resume] completed sequences={len(complete)}/{cfg.num_sequences}; remaining={cfg.num_sequences-len(complete)}',flush=True)
    if balanced:write_corpus_report(output_root,cfg,specs,all_states,ground_free,complete)
    if len(complete)==cfg.num_sequences and not trajectory_only:
        print('[data] all sequences already complete; no RT initialization or recomputation',flush=True)
        return output_root
    if not trajectory_only:
        from .rt_device import configure_rt_device
        device_report=configure_rt_device(cfg.rt_device)
    scene_dir = output_root / "scene"
    xml_path = write_scene_xml(scene_dir,buildings,cfg.world_size_m)
    validate_ply_meshes(scene_dir)
    metadata = dict(config=asdict(cfg),fingerprint=fingerprint,generator_version=version,unit="dBm",
                    time_step_seconds=cfg.decision_interval_s,source_speed_choices_mps=cfg.source_speed_choices_mps,
                    ground_mesh_top_m=-.01,ground_mesh_bottom_m=-.06,
                    ground_clearance_note="physical transmitter labels are z=0; floor top is -0.01 m for numerical clearance",
                    trajectory_geometry=('fixed 1/2/3-source count per sequence; speed switches; spatially balanced starts; obstacle/boundary avoidance'
                        if balanced else 'piecewise constant speed; recurring random lifecycle and speed events; obstacle/boundary avoidance'),
                    dataset_structure="one fixed building scene; independent trajectories; raw full maps without UAV observations",
                    rss_floor_dbm=cfg.rss_floor_dbm,
                    recommended_observation_protocol=dict(decision_interval_s=5.0,uav_speed_mps=30.,
                        segment_samples=30,raw_rss_bits=12,
                        note='30 new cardinal grid centers; timestamped power-domain interpolation'),
                    trajectory_seeds=trajectory_seeds,buildings=[asdict(b) for b in buildings],scene_xml=str(xml_path),
                    source_events=[state.events for state in all_states],trajectory_only=trajectory_only,
                    aggregation="sum source/path powers in linear mW (incoherent RSS)",
                    invalid_cells="RT is evaluated at all cells; valid_mask excludes receivers inside buildings")
    if balanced:metadata['sequence_specs']=specs
    _atomic_json(metadata_path,metadata)
    powers = np.asarray(cfg.tx_power_dbm or (14.,)*cfg.num_sources,np.float32)
    x = (np.arange(cfg.nx,dtype=np.float32)+.5)*cfg.grid_spacing_m
    y = (np.arange(cfg.ny,dtype=np.float32)+.5)*cfg.grid_spacing_m
    xx,yy = np.meshgrid(x,y,indexing="xy")
    building_mask = np.array([[any(b.contains(float(gx),float(gy),cfg.receiver_height_m) for b in buildings)
                               for gx in x] for gy in y],bool)
    building_heights=np.zeros((cfg.ny,cfg.nx),np.float32)
    for box in buildings:
        footprint=(xx>=box.xmin)&(xx<=box.xmax)&(yy>=box.ymin)&(yy<=box.ymax)
        building_heights[footprint]=np.maximum(building_heights[footprint],box.height)
    receiver_xyz = np.stack([xx.ravel(),yy.ravel(),np.full(xx.size,cfg.receiver_height_m,np.float32)],axis=1)
    for index,states in enumerate(all_states):
        local=sequence_configs[index]
        local_powers=powers[:local.num_sources]
        seq_dir = output_root/f"sequence_{index:04d}"
        seq_dir.mkdir(exist_ok=True)
        np.savez_compressed(seq_dir/"source_trajectories.npz",**_state_payload(states,local,local_powers))
        if balanced:_atomic_json(seq_dir/'sequence_spec.json',specs[index])
        counts={kind:sum(e['kind']==kind for e in states.events) for kind in ('speed_switch','disappear','birth')}
        _atomic_json(seq_dir/"source_events.json",dict(events=states.events,counts=counts,frame_index_base=0))
        print(f"[events] sequence={index:04d} counts={counts}",flush=True)
        if index < cfg.visualize_sequences:
            _plot_frame(seq_dir/"source_trajectories.png",None,buildings,states,0,cfg)
    if trajectory_only:
        print("[data] trajectory preview complete; no ray tracing performed",flush=True)
        return output_root

    from sionna.rt import PlanarArray,PathSolver,load_scene
    import mitsuba as mi
    import os
    previous_cwd = os.getcwd()
    try:
        os.chdir(scene_dir)
        scene = load_scene(xml_path.name)
    finally:
        os.chdir(previous_cwd)
    scene.frequency = cfg.frequency_hz
    scene.tx_array = PlanarArray(num_rows=1,num_cols=1,pattern="iso",polarization="V")
    scene.rx_array = PlanarArray(num_rows=1,num_cols=1,pattern="iso",polarization="V")
    solver = PathSolver(deterministic=True)
    try:
        metadata["rt_backend"] = mi.variant()
        metadata['device']=device_report
        pending=next(i for i in range(cfg.num_sequences) if i not in complete)
        cfg_runtime,batch_report=tune_receiver_batch(scene,solver,all_states[pending].positions[0,all_states[pending].active[0]],
            powers[:sequence_configs[pending].num_sources][all_states[pending].active[0]],receiver_xyz,cfg)
        metadata['batch_tuning']=batch_report
        _atomic_json(metadata_path,metadata)
        for index,states in enumerate(all_states):
            local=sequence_configs[index]
            local_powers=powers[:local.num_sources]
            seq_dir = output_root/f"sequence_{index:04d}"
            cache_path = seq_dir/"training_sequence.npz"
            if index in complete:
                print(f"[data] complete sequence skipped: {cache_path}",flush=True)
                continue
            partial_path = seq_dir/"maps_dbm.partial.npy"
            progress_path = seq_dir/"progress.json"
            completed = 0
            if cfg.resume and progress_path.exists():
                progress = json.loads(progress_path.read_text(encoding="utf-8"))
                if progress["fingerprint"] != fingerprint:
                    raise ValueError("checkpoint fingerprint mismatch")
                completed = int(progress["completed_frames"])
                if not 0 <= completed <= cfg.frames:
                    raise ValueError("invalid checkpoint frame count")
                if not partial_path.exists():
                    raise ValueError(f'Missing partial maps for progress checkpoint: {partial_path}')
                maps = np.lib.format.open_memmap(partial_path,mode="r+")
                if maps.shape != (cfg.frames,cfg.ny,cfg.nx) or maps.dtype != np.float32:
                    raise ValueError("checkpoint shape/dtype mismatch")
            else:
                maps = np.lib.format.open_memmap(partial_path,mode="w+",dtype=np.float32,shape=(cfg.frames,cfg.ny,cfg.nx))
            _atomic_json(progress_path,dict(fingerprint=fingerprint,completed_frames=completed,total_frames=cfg.frames,status="running"))
            print(f"[data] sequence {index:04d}, resuming from frame {completed}/{cfg.frames}",flush=True)
            for t in range(completed,cfg.frames):
                started = time.perf_counter()
                mask = states.active[t]
                print(f"[data] frame {t+1}/{cfg.frames}, active={mask.sum()}, time={t*cfg.decision_interval_s:g}s",flush=True)
                if cfg.rt_mode == "reuse":
                    runtime_stats={}
                    combined = _trace_reused_map(scene,solver,states.positions[t,mask],local_powers[mask],receiver_xyz,cfg_runtime,progress=True,runtime_stats=runtime_stats)
                    cfg_runtime=replace(cfg_runtime,receiver_batch_size=runtime_stats.get('effective_batch_size',cfg_runtime.receiver_batch_size))
                    metadata['effective_receiver_batch_size']=cfg_runtime.receiver_batch_size
                    _atomic_json(metadata_path,metadata)
                    if cfg.cleanup_interval_frames and (t+1)%cfg.cleanup_interval_frames == 0:
                        import drjit
                        drjit.flush_malloc_cache();gc.collect()
                else:
                    linear = np.zeros(xx.size,np.float64)
                    for k in np.flatnonzero(mask):
                        db = _trace_scalar_map(scene,solver,states.positions[t,k],float(local_powers[k]),receiver_xyz,cfg)
                        linear += 10.**(db.astype(float)/10.)
                    combined = 10*np.log10(np.maximum(linear,1e-30))
                combined = np.maximum(combined.reshape(cfg.ny,cfg.nx),cfg.rss_floor_dbm)
                if not np.all(np.isfinite(combined)):
                    raise RuntimeError(f"nonfinite RT output at frame {t}")
                maps[t] = combined.astype(np.float32)
                maps.flush()
                _atomic_json(progress_path,dict(fingerprint=fingerprint,completed_frames=t+1,total_frames=cfg.frames,status="running",
                                               last_frame_seconds=time.perf_counter()-started))
                if index < cfg.visualize_sequences and (t%cfg.visualize_frame_stride == 0 or t == cfg.frames-1):
                    _plot_frame(seq_dir/f"frame_{t:04d}"/f"height_fixed_z_{cfg.receiver_height_m:.2f}m.png",combined,buildings,states,t,cfg)
                print(f"[data] frame {t+1}/{cfg.frames} complete, elapsed={time.perf_counter()-started:.2f}s",flush=True)
            if cfg.export_training_cache:
                payload = _state_payload(states,local,local_powers)
                if balanced:payload.update(dataset_split=np.asarray(specs[index]['split']),source_count=np.int32(local.num_sources))
                lifecycle = dict(events=states.events,active_frames_per_source=states.active.sum(axis=0).tolist(),
                                 inactive_frames_per_source=(~states.active).sum(axis=0).tolist())
                temp_path = seq_dir/"training_sequence.tmp.npz"
                np.savez_compressed(temp_path,maps_dbm=maps,valid_mask=~building_mask,building_mask=building_mask,
                                    building_height_m=building_heights,rss_floor_dbm=np.float32(cfg.rss_floor_dbm),
                                    sequence_index=np.int32(index),trajectory_seed=np.int64(trajectory_seeds[index]),
                                    lifecycle_json=np.asarray(json.dumps(lifecycle)),**payload)
                temp_path.replace(cache_path)
                print(f"[data] raw sequence saved: {cache_path}",flush=True)
                complete.append(index)
                if balanced:write_corpus_report(output_root,cfg,specs,all_states,ground_free,complete)
            del maps
            _atomic_json(progress_path,dict(fingerprint=fingerprint,completed_frames=cfg.frames,total_frames=cfg.frames,status="complete"))
    finally:
        # Release JIT objects and allocator caches before Windows interpreter
        # teardown, including when T is not a multiple of the cleanup interval.
        del scene, solver
        gc.collect()
        try:
            import drjit
        except ImportError:
            pass
        else:
            drjit.sync_thread()
            drjit.flush_malloc_cache()
    return output_root
