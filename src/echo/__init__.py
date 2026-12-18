"""ECHO: Ensemble, Coupled, History-based, Online.

A coupled online forecasting library. ECHO trades four ingredients against the
usual offline train/serve loop:

- **Ensemble** - several simple forecasts ("arms") per reading, blended by a
  risk-weighted softmin that favours whichever arms have been accurate lately
  (:class:`EnsembleForecaster`).
- **Coupled** - the correction layer that looks at all channels together: an
  online ridge head conditioned on pooled cross-channel context, behind a
  robust admission gate (:class:`CoupledForecaster`).
- **History-based** - a bounded ring stores recent values and issued forecasts.
- **Online** - each observation advances the model by one sample interval.

Quickstart::

    from echo import CoupledForecaster

    model = CoupledForecaster()
    model.register(name="x_a")
    model.register(name="u_a", kind="binary")
    for step in range(30):
        model.observe(timestamp=step, observations={"x_a": 20.0, "u_a": step % 2})
    soon = model.predict(delta_t=120)
    path = model.predict_from(hold={"u_a": 1})["x_a"]
    eta = model.time_to(hold={"u_a": 1}, name="x_a", level=22.0, direction="above")

Numerical kernels run in process. Checkpoint calls perform explicit file I/O.
Use ``record_metrics`` with an application-owned OpenTelemetry meter to count
public operations. See the Python API contract in README.md for units,
synchronization, supported checkpoint formats and failure semantics.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _package_version

from echo._telemetry import record_metrics
from echo.control import (
    ActuatorHistory,
    ControlProducts,
    ControlSpec,
    CostBreakdown,
    Phase,
    Plan,
    StateObjective,
    plan_control,
)
from echo.coupled import NPOOL, CoupledForecaster, CoupledState, ForecastError
from echo.ensemble import (
    ARMS,
    HORIZONS,
    ROLE_CONTROL,
    ROLE_EXOGENOUS,
    ROLE_SINK,
    ROLE_STATE,
    ROLES,
    EnsembleForecaster,
    EnsembleState,
)
from echo.fusion import (
    LAGS,
    SHADOW_AGES,
    DisturbanceEstimate,
    FusionState,
    LinearDynamics,
    Rollout,
    first_passage,
    rollout_batch,
)

EchoForecaster = CoupledForecaster
"""Alias of :class:`CoupledForecaster`, the full ECHO stack (same API)."""

__all__ = [
    "ActuatorHistory",
    "ControlProducts",
    "ControlSpec",
    "CostBreakdown",
    "EchoForecaster",
    "CoupledForecaster",
    "CoupledState",
    "DisturbanceEstimate",
    "ForecastError",
    "EnsembleForecaster",
    "EnsembleState",
    "FusionState",
    "LinearDynamics",
    "Phase",
    "Plan",
    "Rollout",
    "StateObjective",
    "NPOOL",
    "ARMS",
    "HORIZONS",
    "LAGS",
    "SHADOW_AGES",
    "ROLES",
    "ROLE_STATE",
    "ROLE_CONTROL",
    "ROLE_EXOGENOUS",
    "ROLE_SINK",
    "first_passage",
    "plan_control",
    "record_metrics",
    "rollout_batch",
]

try:
    __version__ = _package_version("echo")
except PackageNotFoundError:  # imported from a source tree without installation
    __version__ = "0.0.0"
