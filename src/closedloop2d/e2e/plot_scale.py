"""Display-only RSS limits. Never use these for model normalization."""
import numpy as np


def rss_limits(arrays):
    """Shared limits for a figure/episode, matching the source-reuse preview.

    Include truth and predictions so overestimated power is not clipped.
    Round upward to a 5 dB tick; retain the physical -120 dBm floor.
    """
    maximum=-120.
    for array in arrays:
        values=np.ma.asarray(array).compressed()
        values=values[np.isfinite(values)]
        if values.size:maximum=max(maximum,float(values.max()))
    return -120.,max(-115.,float(np.ceil(maximum/5)*5))


def episode_rss_limits(files):
    maximum=-120.
    for file in files:
        with np.load(file) as a:
            arrays=[a['true_maps_dbm'],a['predicted_maps_dbm']]
            maximum=max(maximum,rss_limits(arrays)[1])
    return -120.,maximum if maximum>-120 else -115.
