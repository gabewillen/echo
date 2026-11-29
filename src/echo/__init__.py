"""ECHO: Ensemble, Coupled, History-based, Online.

A coupled online forecasting library. ECHO trades four ingredients against the
usual offline train/serve loop:

- **Ensemble** - several simple forecasts ("arms") per reading, blended by a
  risk-weighted softmin that favours whichever arms have been accurate lately
  (:class:`EnsembleForecaster`).
- **Coupled** - the correction layer that looks at all channels together: an
  online ridge head conditioned on pooled cross-channel context, behind a
  robust admission gate (:class:`CoupledForecaster`).
- **History-based** - everything is driven by what each channel did over the
  last 7 days of minute samples plus the largest forecast horizon; state is a
  bounded ring, never a growing archive.
- **Online** - the model learns minute by minute as data arrives. There is no
  pretraining, no replay epochs and no train/serve split: every report both
  trains the model and feeds the next forecast, so the same API is used live,
  in replay, or in tests.

Quickstart::

    from echo import CoupledForecaster

    model = CoupledForecaster()
    model.register("zone_a", "real")
    model.register("damper_a", "binary")
    for minute, report in stream.pluck_minutes():
        model.observe(minute, report)      # learns, minute by minute
    soon = model.predict(120)              # {name: value | None}
    path = model.predict_from({"damper_a": 1})["zone_a"]   # pure what-if
    eta = model.time_to({"damper_a": 1}, "zone_a", 40.0)   # minutes or inf

Failures are explicit: integer minutes must arrive consecutively, unknown
names raise ``KeyError``, malformed values raise ``ValueError``, and cold
real channels are unsupported (``None``/``inf`` answers) rather than imputed.
Checkpoints are versioned compressed npz archives; both classes can also read
the legacy lab formats (``causal_online_suite`` v1, ``coupled4g`` v6-v8).

Numerical notes: short horizons follow the ensemble blend; bounded encodings
and optimizer caps are disclosed numerical guards. This library is pure
in-process computation: it performs no I/O of its own and leaves telemetry to
embedding services.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _package_version

from echo.coupled import NPOOL, CoupledForecaster, CoupledState, ForecastError
from echo.ensemble import ARMS, HORIZONS, EnsembleForecaster, EnsembleState
from echo.fusion import FusionState
from echo.whatif import LAGS, SLOPES, first_passage

EchoForecaster = CoupledForecaster
"""Alias of :class:`CoupledForecaster`, the full ECHO stack (same API)."""

__all__ = [
    "EchoForecaster",
    "CoupledForecaster",
    "CoupledState",
    "ForecastError",
    "EnsembleForecaster",
    "EnsembleState",
    "FusionState",
    "NPOOL",
    "ARMS",
    "HORIZONS",
    "LAGS",
    "SLOPES",
    "first_passage",
]

try:
    __version__ = _package_version("echo")
except PackageNotFoundError:  # imported from a source tree without installation
    __version__ = "0.0.0"
