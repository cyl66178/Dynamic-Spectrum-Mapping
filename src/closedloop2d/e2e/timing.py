"""Explicit output timestamps; never confuse horizon index with seconds."""
def horizons(cfg):
    return list(cfg['model'].get('forecast-seconds',[0,1,2,3,4,5]))


def accumulated(cfg):
    return cfg['model'].get('architecture') in ('ordered_spatial_temporal_gru_v5_memory','rss_transformer_convgru_v6')
