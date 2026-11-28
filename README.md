# ECHO — Ensemble, Coupled, History-based, Online

[![ci](https://github.com/gabewillen/echo/actions/workflows/ci.yml/badge.svg)](https://github.com/gabewillen/echo/actions/workflows/ci.yml)
[![license](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![python](https://img.shields.io/badge/python-3.13%2B-blue.svg)](pyproject.toml)
[![types](https://img.shields.io/badge/types-strict%20basedpyright-blue.svg)](#design-notes)

A coupled online forecasting and cross-channel sensor fusion library for uniform-step telemetry (default seasonal/horizon scale is 1-minute; online learners and state fusion adapt automatically across 1-min, 10-min, 15-min, and 1-hour cadences).

Four ingredients under one API:

- **Ensemble**: several simple forecasts ("arms") per reading — persistence,
  yesterday, 7-day median, analog-day, and four online learners — blended by a
  risk-weighted softmin that favours the arms that have been right lately.
- **Coupled**: a correction layer that looks at all channels together: pooled
  cross-channel context conditions online ridge heads, and cadence-/skill-adaptive
  cross-channel state fusion (`echo.fusion`) keeps silent real channels grounded
  in live real and binary channels with asymmetric physical floor/ceiling bounds —
  all behind an age-aware robust admission gate with explicit startup quarantine.
- **History-based**: driven by bounded recent history (7 days of 1-minute seasonal
  baselines by default); state is a bounded ring plus fixed-width learner tensors
  (finite memory, moderate and configurable capacity).
- **Online**: learns step by step as data arrives — no pretraining, no replay
  epochs, no train/serve split.

## Installation

```bash
pip install echo            # core: numpy only
pip install "echo[numba]"   # + the fused numba fast path (recommended on appliances)
```

Development (uv):

```bash
uv sync --group dev --extra numba   # everything incl. the fast path
uv run pytest                       # 45 tests, hermetic + deterministic
uv run basedpyright src tests       # strict (0 errors)
```

## Quickstart

```python
from echo import CoupledForecaster

model = CoupledForecaster()
model.register("zone_a", "real")
model.register("damper_a", "binary")

for step, report in pluck_steps():  # consecutive integer steps (e.g. minutes, 10m, 15m, 1h)
    model.observe(step, report)

model.predict(0)    # live reading or fused estimate when a channel is silent
model.predict(120)  # {name: value | None} 120 steps ahead
path = model.predict_from({"damper_a": 1})["zone_a"]  # pure what-if path
eta = model.time_to({"damper_a": 1}, "zone_a", 40.0)  # steps or inf
```

## Benchmarks

Out-of-the-box evaluation (zero pretraining, zero domain hints, zero per-dataset tuning) across **live multi-horizon forecasting (`h = 10..480` + history-length sweeps)**, **80 rolling-origin real-world sensor blackouts** across 7 public datasets against 5 baselines (Frozen, Seasonal Naive, Online RLS, Offline Batch Ridge, Online AR-RLS), **reproducible closed-loop 4-zone HVAC control**, **adversarial spike & multi-sensor failure stress tests**, and **Numba vs. NumPy scaling (`d = 8..64`)**.

See [BENCHMARKS.md](BENCHMARKS.md) for all full tables, honest failure-mode analysis (including `admit()` step-regime lockouts and `O(d³)` scaling), and exact reproduction commands.

### Live Multi-Horizon Forecasting & Online Learning Curve

![Live Multi-Horizon Forecasting and History-Length Sweeps](docs/charts/forecasting_horizons.svg)

### Rolling-Origin Public Sensor Blackouts (80 Windows, 7 Datasets)

![Rolling-Origin Public Sensor Blackout Benchmarks](docs/charts/public_datasets_gains.svg)

![Real Public Sensor Blackout Trajectories](docs/charts/public_blackout_traces.svg)

<details>
<summary>Closed-loop 4-zone control, 9 synthetic domains vs. Online RLS, stress tests &amp; latency/RAM scaling</summary>

![Closed-Loop Control, Stress Resilience, Multi-Domain and Scaling Dashboard](docs/charts/control_stress_perf.svg)

</details>

```bash
uv run python -m benchmarks.perf_scaling                     # latency, RAM & checkpoint scaling
uv run python -m benchmarks.synthetic_domains                # 9 synthetic domains vs. RLS/Ridge
uv run python -m benchmarks.stress_tests                     # spikes, degradation, warmup & closed-loop HVAC
uv run python -m benchmarks.forecasting_horizons --download  # live h=10..480 + history sweep (7 datasets)
uv run python -m benchmarks.public_datasets --download       # 80 rolling-origin blackouts (5 baselines)
```

## Modules

| module | role |
| --- | --- |
| `echo.ensemble` | per-channel ensemble (`EnsembleForecaster`, `ARMS`, `HORIZONS`) |
| `echo.coupled` | coupled correction, admission gate, `CoupledForecaster`, checkpoints |
| `echo.fusion` | cadence-/skill-adaptive cross-channel state fusion (`FusionState`) |
| `echo.whatif` | held-input step-response head (what-if), `LAGS`, `first_passage` |

## Contracts in one line each

- Consecutive integer step timestamps only (default horizons and 1,440-step
  diurnal baselines target 1-minute resolution; online state fusion adapts
  automatically to coarser cadences); unknown channel names raise `KeyError`;
  malformed values raise `ValueError`.
- Registering a channel never changes existing channels' predictions.
- Cold real channels answer `None` (20 reports stay in explicit quarantine);
  `time_to` answers `inf` rather than inventing a crossing.
- `predict_from`/`time_to` are pure queries: nothing is learned, copied or
  mutated.
- Checkpoints are versioned compressed npz archives (`save`/`load`); the
  readers also accept the legacy lab formats `causal_online_suite` v1 and
  `coupled4g` v6–v8.

## Backends

ECHO has two compute backends, selected per instance with `backend=`:

- **Backends**: `"auto"` (default) uses the **numba** fused kernels when numba is installed, else the numpy port. Install the fast path with `pip install "echo[numba]"` (dev: `uv sync --extra numba`).
- The backends share state and semantics: same validation, same checkpoints, same public API. The ensemble layer's float32 surfaces are bit-equal across backends; float64 coupled surfaces agree within FP tolerance (`1e-6` relative in the parity tests). Each backend is individually deterministic.
- `src/echo/_fast.py` (the numba shim) is excluded from strict basedpyright (numba ships no stubs); its behavior is pinned by `tests/test_backends.py`.

## Design notes

- Core runtime dependency: numpy only, with an optional `[numba]` fused-kernel fast path recommended on Atom-class hardware.
- Deterministic and hermetic: no clocks, no random sources, no I/O at import
  or runtime; results depend only on the reports you feed in.
- `py.typed` is shipped: the public API is fully annotated.

## License

MIT — see [LICENSE](LICENSE).
