"""Shared units, portable checkpoints, and causal measurement conventions."""
from __future__ import annotations

import json
import pickle
import pathlib
import types
from pathlib import Path
import numpy as np

STATE_FIELDS = ("x", "y", "speed", "direction_x", "direction_y", "exists", "speed_valid", "direction_valid")


def jsonable(value):
    if isinstance(value, dict): return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [jsonable(v) for v in value]
    if isinstance(value, Path): return str(value)
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    return value


def save_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(value), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def load_checkpoint(path):
    import torch
    # Old experiments serialized platform-specific pathlib objects.
    class PortableUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module == "pathlib" and name in {"PosixPath", "WindowsPath"}: return Path
            return super().find_class(module, name)
    compat = types.SimpleNamespace(__name__="portable_paths", Unpickler=PortableUnpickler,
                                   load=pickle.load, loads=pickle.loads)
    return torch.load(path, map_location="cpu", weights_only=False, pickle_module=compat)


def bilinear(array, positions):
    """Vectorized interpolation; positions end with (y,x)."""
    array = np.asarray(array); p = np.asarray(positions)
    y = np.clip(p[..., 0], 0, array.shape[-2] - 1)
    x = np.clip(p[..., 1], 0, array.shape[-1] - 1)
    y0 = np.floor(y).astype(int); x0 = np.floor(x).astype(int)
    y1 = np.minimum(y0 + 1, array.shape[-2] - 1); x1 = np.minimum(x0 + 1, array.shape[-1] - 1)
    wy = y - y0; wx = x - x0
    return ((1-wy)*((1-wx)*array[..., y0, x0]+wx*array[..., y0, x1]) +
            wy*((1-wx)*array[..., y1, x0]+wx*array[..., y1, x1]))


def power_bilinear(map_dbm, positions, valid=None):
    """Interpolate linear power, renormalizing weights over valid grid cells."""
    power=np.power(10.,np.clip(map_dbm,-300,100)/10.)
    if valid is None: return bilinear(power,positions)
    weight=bilinear(np.asarray(valid,float),positions)
    if np.any(weight<1e-8): raise ValueError("measurement has no valid interpolation neighbors")
    return bilinear(power*np.asarray(valid),positions)/weight


def sample_segment(previous_dbm, current_dbm, positions, valid=None,event=False):
    """Power-domain temporal interpolation at ordered end-of-bin sample times.

    Segment t covers ((t-1)*dt,t*dt]; index 0 is bootstrapped with map 0.
    Spatial and temporal interpolation both use mW. At a known simulator
    birth/death boundary, hold the previous map until the last sample to avoid
    anticipatory source energy. Event flags are never supplied to the model.
    """
    n = len(positions); alpha = np.arange(1, n+1, dtype=np.float32) / n
    if event: alpha[:-1]=0.
    a = power_bilinear(previous_dbm,positions,valid)
    b = power_bilinear(current_dbm,positions,valid)
    return (10*np.log10(np.maximum((1-alpha)*a+alpha*b, 1e-30))).astype(np.float32)


def sample_truth_segment(maps, end_frame, frame_stride, positions, valid=None, events=None):
    """Sample one decision interval using EVERY intervening RT snapshot.

    frame_stride is decision_dt / truth_dt. At bootstrap all samples use map 0.
    Birth/death steps are held until their exact snapshot boundary.
    """
    if end_frame == 0:
        return sample_segment(maps[0],maps[0],positions,valid)
    n=len(positions)
    times=end_frame-frame_stride+np.arange(1,n+1,dtype=np.float64)*frame_stride/n
    right=np.ceil(times-1e-10).astype(int)
    left=np.maximum(right-1,0)
    alpha=times-left
    result=np.empty(n,np.float32)
    for k in np.unique(right):
        ids=np.flatnonzero(right==k);a=alpha[ids].copy()
        if events is not None and events[k]: a[a<1-1e-8]=0.
        p=positions[ids]
        first=power_bilinear(maps[max(0,k-1)],p,valid)
        second=power_bilinear(maps[k],p,valid)
        result[ids]=10*np.log10(np.maximum((1-a)*first+a*second,1e-30))
    return result


def segment_clear(path, valid, clearance_cells=0.0):
    from scipy.ndimage import distance_transform_edt
    p = np.asarray(path, np.float32)
    if p.ndim != 2 or len(p) < 1: return False
    # Include the swept segment, rather than just its endpoints.
    dense = [p[0]]
    for a, b in zip(p[:-1], p[1:]):
        n = max(2, int(np.ceil(np.linalg.norm(b-a)*8))+1)
        dense.extend(np.linspace(a, b, n)[1:])
    p = np.asarray(dense)
    if np.any(p < 0) or np.any(p > np.array(valid.shape)-1): return False
    iy, ix = np.rint(p).astype(int).T
    if not valid[iy, ix].all(): return False
    if clearance_cells > 0:
        dist = distance_transform_edt(np.pad(valid, 1))[1:-1, 1:-1]
        if np.any(dist[iy, ix] < clearance_cells): return False
    return True


def synchronous_separation(path_a, path_b):
    """Exact minimum distance on piecewise-linear synchronized segments."""
    delta = np.asarray(path_a) - np.asarray(path_b)
    if len(delta) == 1: return float(np.linalg.norm(delta[0]))
    a, d = delta[:-1], np.diff(delta, axis=0)
    alpha = np.clip(-np.sum(a*d, -1)/np.maximum(np.sum(d*d, -1), 1e-12), 0, 1)
    return float(np.linalg.norm(a+alpha[:, None]*d, axis=-1).min())
