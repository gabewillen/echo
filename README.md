# ECHO — Ensemble, Coupled, History-based, Online

[![ci](https://github.com/gabewillen/echo/actions/workflows/ci.yml/badge.svg)](https://github.com/gabewillen/echo/actions/workflows/ci.yml)
[![license](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![python](https://img.shields.io/badge/python-3.13%2B-blue.svg)](pyproject.toml)
[![types](https://img.shields.io/badge/types-strict%20basedpyright-blue.svg)](#design-notes)

A coupled online forecasting library for minute-resolution telemetry.

Four ingredients under one API:

- **Ensemble**: several simple forecasts ("arms") per reading — persistence,
  yesterday, 7-day median, analog-day, and four online learners — blended by a
  risk-weighted softmin that favours the arms that have been right lately.
- **Coupled**: a correction layer that looks at all channels together: pooled
  cross-channel context conditions online ridge heads, behind a robust
  admission gate with explicit startup quarantine.
- **History-based**: driven by what the house did over the last 7 days; state
  is a bounded ring plus fixed-width learner tensors (finite memory, moderate
  and configurable capacity).
- **Online**: learns minute by minute as data arrives — no pretraining, no
  replay epochs, no train/serve split.

## Installation

```bash
pip install echo            # core: numpy only
pip install "echo[numba]"   # + the fused numba fast path (recommended on appliances)
```

Development (uv):

```bash
uv sync --group dev --extra numba   # everything incl. the fast path
uv run pytest                       # 28 tests, hermetic + deterministic
uv run basedpyright src tests       # strict (0 errors)
```

## Quickstart

```python
from echo import CoupledForecaster

model = CoupledForecaster()
model.register("zone_a", "real")
model.register("damper_a", "binary")

for minute, report in pluck_minutes():  # integer minutes, consecutive
    model.observe(minute, report)

model.predict(120)  # {name: value | None}
path = model.predict_from({"damper_a": 1})["zone_a"]  # pure what-if path
eta = model.time_to({"damper_a": 1}, "zone_a", 40.0)  # minutes or inf
```

## Modules

| module | role |
| --- | --- |
| `echo.ensemble` | per-channel ensemble (`EnsembleForecaster`, `ARMS`, `HORIZONS`) |
| `echo.coupled` | coupled correction, admission gate, `CoupledForecaster`, checkpoints |
| `echo.response` | held-input step-response head (what-if), `LAGS`, `first_passage` |

## Contracts in one line each

- Integer-minute events only, strictly consecutive; unknown channel names
  raise `KeyError`; malformed values raise `ValueError`.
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

- `"auto"` (default) uses the **numba** fused kernels when numba is installed, else the numpy port. Install the fast path with `pip install "echo[numba]"` (dev: `uv sync --extra numba`).
- The backends share state and semantics: same validation, same checkpoints, same public API. The ensemble layer's float32 surfaces are bit-equal across backends; float64 coupled surfaces agree within FP tolerance (1e6-relative in the parity tests); the response head is bit-equal. Each backend is individually deterministic.
- Measured on the proof machine: coupled minute-step 50.6 ms (numpy) vs 0.9 ms (numba); `predict_from` 5.4 ms vs 0.1 ms. On Atom-class hardware the python-glue overhead dominates, so the numba path is the recommended deployment default.
- `src/echo/_fast.py` (the numba shim) is excluded from strict basedpyright (numba ships no stubs); its behavior is pinned by `tests/test_backends.py` and the differential script, which compares echo-numpy / echo-numba / and the numba reference cross-process.

## Design notes

- Runtime dependency: numpy only. The learning loops are vectorised numpy;
  for home-scale capacities (default 32 slots) a minute step runs in
  milliseconds on a laptop. Drop-in acceleration is out of scope by design.
- Deterministic and hermetic: no clocks, no random sources, no I/O at import
  or runtime; results depend only on the reports you feed in.
- `py.typed` is shipped: the public API is fully annotated.

## License

MIT — see [LICENSE](LICENSE).
