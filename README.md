# Semantic-guided multi-UAV spectrum mapping — code

Code for the paper *Semantic-Guided Multi-UAV Dynamic Spectrum Mapping via Role-Aware
Coordination*. It contains the whole pipeline: ray-traced data generation, the semantic
codec and spatio-temporal inference model, model training, planning-policy calibration by
Bayesian optimisation, and closed-loop evaluation.

## Layout

```
experiment.py               single-configuration driver (data, train, test, planner BO, closed loop)
experiment_mixed.py         multi-source driver (prepare, train_raw, train_codec, test, closed_loop)
experiment_settings.json    settings for experiment.py
configs/mixed_closedloop.json   settings for experiment_mixed.py
configs/source_road_36buildings.json  road network used by the ray tracer (checksum-bound)
src/closedloop2d/
  protocol.py               shared geometry, separation and interpolation rules
  data/                     ray tracing, sources, road atlas, motion corpus
  e2e/data.py               observation windows, flight candidates, planner action set
  e2e/model.py, attention_gru.py, codec.py, memory.py, task_jscc.py
                            semantic codec, Transformer--ConvGRU inference, risk heads
  e2e/train.py              supervised training and held-out tests
  e2e/planning.py           role-aware path planner (four rays + hover, 20 m separation)
  e2e/online.py             upload gate, closed-loop rollout, Bayesian optimisation
  e2e/replay.py             alternating model/policy adaptation
simulations/                episode runner, evaluation, experiment suites, plotting
```

## Install

```bash
pip install -r requirements.txt      # install a CUDA build of torch for your driver first
```

Ray tracing uses the Sionna RT API (`sionna-rt`, `mitsuba`, `drjit`); a CUDA device is
recommended but `"device": "cpu"` in the settings works for a reduced grid.

## Run — single-configuration pipeline

Run the actions in this order; each one consumes the previous stage's output.

```bash
python experiment.py data           # ray-trace the scene, build the source library
python experiment.py prepare        # observation windows and splits
python experiment.py train_raw      # raw-RSS checkpoint (baseline and initialisation)
python experiment.py train_codec    # joint semantic training + alternating adaptation
python experiment.py test           # held-out map/source/risk metrics
python experiment.py train_planner  # Bayesian optimisation of (alpha, theta_e, theta_t)
python experiment.py closed_loop    # closed-loop mapping with the retained pair
```

`--device cpu|cuda|auto`, `--batch-size`, `--epochs`, `--trials` and `--quick` are available
on every action. `--quick` runs a 12-decision / 8-trial pilot.

## Run — multi-emitter pipeline

```bash
python experiment_mixed.py prepare --version v2
python experiment_mixed.py train_raw --version v2
python experiment_mixed.py train_codec --version v2
python experiment_mixed.py test --version v2
python experiment_mixed.py closed_loop --version v2
```

This path mixes one-, two- and three-emitter events (weights 0.2/0.4/0.4) and writes to
`experiment_output/event_mix123_rss30_closedloop_v2`.

## Settings that define the reported experiments

| Quantity | Value | Where |
|---|---|---|
| Shadowing, `sigma_s` | 2 dB | `CL_SHADOWING_DB` (default `2` in `library_data.py`; set `0` to disable) |
| Shadowing correlation distance | 15 m = 3 cells at 5 m | `shadow_field(spatial_sigma=3.0)` in `e2e/data.py` |
| Shadowing AR(1) coefficient | `rho_s = 0.9` | `shadow_field(rho=.9)` |
| RSS measurement noise, `sigma_eps` | 0.2 dB | `observations.measurement-noise-db`; applied in `simulations/episodes.py` |
| Planner action set | 4 cardinal rays + hover | `e2e/planning.py`, `online.planner-hover` |
| Inter-UAV separation | 20 m | `observations.min-separation-m` |
| Risk scales | `10 dB`, `50 m`, radius `50 m` | `online.map-risk-scale-db`, `source-risk-scale-m`, `source-region-radius-m` |
| Cost weight | `lambda = 0.01` | `online.communication-weight` |

Hover is a stationary 31-sample path appended to each UAV's candidate set, so every decision
has a feasible fallback: an infeasible ray no longer aborts the flight, and a UAV without a
command stays over the endpoint the server already knows.

## Outputs

Each action writes under `experiment_output/`: `data/` holds the ray-traced library,
`observations/` the prepared windows, `*/joint/model.pt` the checkpoints,
`planner_search/` the Bayesian trials and the retained thresholds, and `closed_loop/` the
flown paths, upload log and per-decision metrics (`*.json`, `*.csv`, figures).

## Notes

- Runs are seeded and resumable; `last.pt` keeps the training cursor and `model.pt` the best
  validated model.
- Figure scripts of the paper are not part of this folder; every number they plot is written
  by the actions above as CSV/JSON next to the checkpoints.
- `experiment.py simulate`, `train_baselines` and `experiment_mixed.py simulate` call the
  experiment suites in `simulations/paper/`, which need the baseline checkpoints trained by
  `train_baselines` first.
