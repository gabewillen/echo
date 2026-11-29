# ECHO — Ensemble, Coupled, History-based, Online

[![ci](https://github.com/gabewillen/echo/actions/workflows/ci.yml/badge.svg)](https://github.com/gabewillen/echo/actions/workflows/ci.yml)
[![license](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![python](https://img.shields.io/badge/python-3.13%2B-blue.svg)](pyproject.toml)
[![types](https://img.shields.io/badge/types-strict%20basedpyright-blue.svg)](#design-notes)

A coupled online forecasting and cross-channel sensor fusion library for uniform-step telemetry (online diurnal period discovery, learners, and state fusion adapt automatically across 1-min, 10-min, 15-min, 1-hour, and arbitrary cadences).

Four ingredients under one API:

- **Ensemble**: several simple forecasts ("arms") per reading — persistence,
  previous cycle, 7-cycle median, analog-cycle, and four online learners —
  with online dominant-period inference (`detect_period`) and a risk-weighted
  softmin that favours the arms that have been right lately.
- **Coupled**: a correction layer that looks at all channels together: pooled
  cross-channel context conditions online ridge heads, and cadence-/skill-adaptive
  cross-channel state fusion (`echo.fusion`) keeps silent real channels grounded
  in live real and binary channels with asymmetric physical floor/ceiling bounds —
  all behind a self-healing, age-aware robust admission gate with explicit startup quarantine.
- **History-based**: driven by bounded recent history (a fixed ring buffer plus
  fixed-width learner tensors whose stride, seasonal lookbacks, and decay time
  constants adapt dynamically to the inferred cycle).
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
uv run pytest                       # 58 tests, hermetic + deterministic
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
model.error(20)     # {name: ForecastError(residual, uncertainty, z_score) | None}
path = model.predict_from({"damper_a": 1})["zone_a"]  # pure what-if path
eta = model.time_to({"damper_a": 1}, "zone_a", 40.0)  # steps or inf
```

## Benchmarks

Out-of-the-box evaluation (zero pretraining, zero domain hints, zero per-dataset tuning) across **live multi-horizon forecasting (`h = 10..480`) vs. LightGBM, DLinear, scikit-learn RidgeCV, Nixtla StatsForecast, and River**, **online history-length sweeps (`500 → 11,500` steps)**, **80 rolling-origin real-world sensor blackouts**, **reproducible closed-loop 4-zone HVAC control**, **adversarial spike & multi-sensor failure stress tests**, and **Numba vs. NumPy scaling (`d = 8..64`)**.

See [BENCHMARKS.md](BENCHMARKS.md) for all full tables, honest failure-mode analysis (unobserved external drivers, static algebraic correlations, and `O(d³)` scaling), and exact reproduction commands.

### Live Forecasting: ECHO vs. Existing Libraries & Algorithms (`h = 10..480`)

![ECHO vs Forecasting Libraries and Algorithms Bakeoff](docs/charts/library_bakeoff.svg)

![Live Multi-Horizon Prediction Trajectories h=40](docs/charts/prediction_traces.svg)

### Per-Dataset Horizon Sweep & Online Learning Curve

![Per-Dataset Horizon Sweep and Online History-Length Learning Curve](docs/charts/forecasting_horizons.svg)

### Sensor Fusion Blackouts, Closed-Loop Control & Scaling

![Rolling-Origin Public Sensor Blackout Benchmarks](docs/charts/public_datasets_gains.svg)

<details>
<summary>Real blackout trajectories, closed-loop 4-zone HVAC, 9 synthetic domains vs. Online RLS, stress tests &amp; latency/RAM scaling</summary>

![Real Public Sensor Blackout Trajectories](docs/charts/public_blackout_traces.svg)

![Closed-Loop Control, Stress Resilience, Multi-Domain and Scaling Dashboard](docs/charts/control_stress_perf.svg)

</details>

```bash
# Live forecasting vs. LightGBM, sklearn RidgeCV, DLinear, Nixtla StatsForecast & River
uv run --with scikit-learn --with lightgbm --with river --with statsforecast \
  python -m benchmarks.library_bakeoff --download

uv run python -m benchmarks.forecasting_horizons --download  # live h=10..480 + history sweep (7 datasets)
uv run python -m benchmarks.public_datasets --download       # 80 rolling-origin blackouts (5 baselines)
uv run python -m benchmarks.stress_tests                     # spikes, degradation, warmup & closed-loop HVAC
uv run python -m benchmarks.perf_scaling                     # latency, RAM & checkpoint scaling (d=8..64)
```

## Modules

| module | role |
| --- | --- |
| `echo.ensemble` | per-channel ensemble (`EnsembleForecaster`, `ARMS`, `HORIZONS`) |
| `echo.coupled` | coupled correction, admission gate, `CoupledForecaster`, checkpoints |
| `echo.fusion` | cadence-/skill-adaptive cross-channel state fusion (`FusionState`) |
| `echo.whatif` | held-input step-response head (what-if), `LAGS`, `first_passage` |

## Contracts in one line each

- Consecutive integer step timestamps only (online dominant-period discovery,
  multi-scale EWMA momentum, and state fusion adapt automatically across
  cadences); unknown channel names raise `KeyError`; malformed values raise
  `ValueError`.
- Registering a channel never changes existing channels' predictions.
- Cold real channels answer `None` during adaptive startup quarantine (7–21
  reports depending on boot stability); `time_to` answers `inf` rather than
  inventing a crossing.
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
