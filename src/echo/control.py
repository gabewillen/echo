"""Domain-agnostic constrained receding-horizon predictive control for ECHO.

Plans optimal single-step or multi-phase piecewise-constant actuator schedules
directly against ECHO's learned coupled nonlinear dynamics (:class:`echo.fusion.Rollout`),
local analytical linearization (:class:`echo.fusion.LinearDynamics`), online
aleatoric/epistemic uncertainty, and inferred latent disturbances.

Everything is strictly schema-agnostic (no domain-specific names or constants),
pure read-only (never mutates the forecaster), and strictly deterministic.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, cast

import numpy as np
import numpy.typing as npt

from echo import fusion as fs
from echo.ensemble import ROLE_SINK

if TYPE_CHECKING:
    from echo.coupled import CoupledForecaster

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]

_TIE_EPS = 1e-12
_BOUND_TOUCH_EPS = 1e-6


def _as_float_sequence(raw: object, what: str) -> tuple[float, ...] | None:
    """Return ``raw`` as a tuple of floats when it is a 1-D sequence or array, else ``None``.

    Accepts any non-string :class:`~collections.abc.Sequence` and 1-D :class:`numpy.ndarray`;
    0-d arrays are scalars (``None``); arrays with ``ndim > 1`` raise ``ValueError``.
    """
    if isinstance(raw, np.ndarray):
        arr: FloatArray = np.asarray(cast("npt.ArrayLike", raw), dtype=np.float64)
        if arr.ndim == 0:
            return None
        if arr.ndim != 1:
            raise ValueError(f"{what} array must be 1-D")
        return tuple(float(v) for v in arr)
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        items = cast("Sequence[float]", raw)
        return tuple(float(v) for v in items)
    return None


@dataclass(frozen=True, slots=True)
class StateObjective:
    """Tracking, deadband, hard-bound, and risk specification for one state channel.

    - If ``low`` and/or ``high`` is given, the deadband ``[low, high]`` takes
      precedence (zero tracking cost inside the band; excursions below ``low``
      or above ``high`` are penalized).
    - Otherwise, if ``target`` is given (scalar, step sequence, or 1-indexed
      callable ``target(t)``), the solver tracks ``target``.
    - Otherwise, if ``reference_channel`` is given (for example a ``role="sink"``
      schedule channel), the solver tracks its forecasted trajectory across
      ``1..H``.
    - If none of ``low``/``high``/``target``/``reference_channel`` are given,
      only ``hard_min``/``hard_max`` and ``risk_weight`` apply.
    """

    target: float | Sequence[float] | npt.NDArray[np.floating] | Callable[[int], float] | None = (
        None
    )
    low: float | None = None
    high: float | None = None
    reference_channel: str | None = None
    weight: float = 1.0
    under_weight: float | None = None
    over_weight: float | None = None
    power: float = 2.0
    hard_min: float | None = None
    hard_max: float | None = None
    risk_weight: float = 0.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.weight) or self.weight < 0.0:
            raise ValueError("weight must be finite and non-negative")
        if self.under_weight is not None and (
            not math.isfinite(self.under_weight) or self.under_weight < 0.0
        ):
            raise ValueError("under_weight must be finite and non-negative")
        if self.over_weight is not None and (
            not math.isfinite(self.over_weight) or self.over_weight < 0.0
        ):
            raise ValueError("over_weight must be finite and non-negative")
        if not math.isfinite(self.power) or self.power <= 0.0:
            raise ValueError("power must be finite and positive")
        if not math.isfinite(self.risk_weight) or self.risk_weight < 0.0:
            raise ValueError("risk_weight must be finite and non-negative")
        if self.low is not None and not math.isfinite(self.low):
            raise ValueError("low must be finite")
        if self.high is not None and not math.isfinite(self.high):
            raise ValueError("high must be finite")
        if self.low is not None and self.high is not None and self.low > self.high:
            raise ValueError("low must be <= high")
        if self.hard_min is not None and not math.isfinite(self.hard_min):
            raise ValueError("hard_min must be finite")
        if self.hard_max is not None and not math.isfinite(self.hard_max):
            raise ValueError("hard_max must be finite")
        if (
            self.hard_min is not None
            and self.hard_max is not None
            and self.hard_min > self.hard_max
        ):
            raise ValueError("hard_min must be <= hard_max")
        if self.target is not None and not callable(self.target):
            seq = _as_float_sequence(self.target, "target")
            if seq is not None:
                if len(seq) == 0:
                    raise ValueError("target sequence must be non-empty")
                for item in seq:
                    if not math.isfinite(item):
                        raise ValueError("target sequence values must be finite")
                # Normalize arrays / sequences to an immutable, hashable float tuple
                object.__setattr__(self, "target", seq)
            else:
                if not math.isfinite(float(cast("float", self.target))):
                    raise ValueError("target must be finite")


@dataclass(frozen=True, slots=True)
class ControlSpec:
    """Action domain, effort/switching costs, and temporal constraints for one actuator.

    When a domain is declared (``values`` or ``bounds``), ``idle_value`` must lie in it,
    and so must ``coast_value`` whenever ``coast_steps > 0``: :func:`plan_control` never
    schedules a value outside the declared domain.
    """

    values: Sequence[float] | None = None
    bounds: tuple[float, float] | None = None
    effort_cost: float = 0.0
    effort_power: float = 1.0
    switch_cost: float = 0.0
    min_active_dwell: int = 0
    min_inactive_cooldown: int = 0
    max_active_duration: int | None = None
    coast_steps: int = 0
    coast_value: float = 0.0
    active_threshold: float = 0.5
    idle_value: float = 0.0

    def __post_init__(self) -> None:
        if self.values is not None and self.bounds is not None:
            raise ValueError("specify at most one of values or bounds")
        if self.values is not None:
            if len(self.values) == 0:
                raise ValueError("values must be non-empty")
            for v in self.values:
                if not math.isfinite(float(v)):
                    raise ValueError("values must be finite")
        if self.bounds is not None:
            lo, hi = float(self.bounds[0]), float(self.bounds[1])
            if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
                raise ValueError("bounds must be a finite (low, high) pair with low <= high")
        if not math.isfinite(self.effort_cost) or self.effort_cost < 0.0:
            raise ValueError("effort_cost must be finite and non-negative")
        if not math.isfinite(self.effort_power) or self.effort_power <= 0.0:
            raise ValueError("effort_power must be finite and positive")
        if not math.isfinite(self.switch_cost) or self.switch_cost < 0.0:
            raise ValueError("switch_cost must be finite and non-negative")
        if (
            isinstance(self.min_active_dwell, bool)
            or int(self.min_active_dwell) != self.min_active_dwell
            or self.min_active_dwell < 0
        ):
            raise ValueError("min_active_dwell must be a non-negative integer")
        if (
            isinstance(self.min_inactive_cooldown, bool)
            or int(self.min_inactive_cooldown) != self.min_inactive_cooldown
            or self.min_inactive_cooldown < 0
        ):
            raise ValueError("min_inactive_cooldown must be a non-negative integer")
        if self.max_active_duration is not None and (
            isinstance(self.max_active_duration, bool)
            or int(self.max_active_duration) != self.max_active_duration
            or self.max_active_duration < 1
        ):
            raise ValueError("max_active_duration must be a positive integer")
        if (
            self.max_active_duration is not None
            and self.min_active_dwell > self.max_active_duration
        ):
            raise ValueError("min_active_dwell cannot exceed max_active_duration")
        if (
            isinstance(self.coast_steps, bool)
            or int(self.coast_steps) != self.coast_steps
            or self.coast_steps < 0
        ):
            raise ValueError("coast_steps must be a non-negative integer")
        if not math.isfinite(self.coast_value):
            raise ValueError("coast_value must be finite")
        if not math.isfinite(self.active_threshold) or self.active_threshold < 0.0:
            raise ValueError("active_threshold must be finite and non-negative")
        if not math.isfinite(self.idle_value):
            raise ValueError("idle_value must be finite")
        if not _spec_in_domain(self, self.idle_value):
            raise ValueError("idle_value must lie inside the declared values/bounds domain")
        if self.coast_steps > 0 and not _spec_in_domain(self, self.coast_value):
            raise ValueError(
                "coast_value must lie inside the declared values/bounds domain when coast_steps > 0"
            )


def _spec_in_domain(spec: ControlSpec, value: float) -> bool:
    """Whether ``value`` lies in ``spec``'s declared ``values``/``bounds`` domain.

    Always ``True`` when no domain is declared (the solver then infers one).
    """
    fv = float(value)
    if spec.values is not None:
        return any(fv == float(v) for v in spec.values)
    if spec.bounds is not None:
        return float(spec.bounds[0]) <= fv <= float(spec.bounds[1])
    return True


def _project_to_domain(spec: ControlSpec, value: float) -> float:
    """Project ``value`` onto ``spec``'s declared ``values``/``bounds`` domain."""
    fv = float(value)
    if spec.values is not None:
        return min((float(v) for v in spec.values), key=lambda v: (abs(v - fv), v))
    if spec.bounds is not None:
        lo, hi = float(spec.bounds[0]), float(spec.bounds[1])
        return max(lo, min(hi, fv))
    return fv


def _empty_float_map() -> dict[str, float]:
    return {}


def _empty_int_map() -> dict[str, int]:
    return {}


@dataclass(frozen=True, slots=True)
class ActuatorHistory:
    """Current actuator runtime state needed to enforce dwell, cooldown, mode, and coast limits."""

    current: Mapping[str, float] = field(default_factory=_empty_float_map)
    dwell_steps: Mapping[str, int] = field(default_factory=_empty_int_map)
    mode_dwell_steps: int = 0
    coast_remaining: Mapping[str, int] = field(default_factory=_empty_int_map)

    def __post_init__(self) -> None:
        if (
            isinstance(self.mode_dwell_steps, bool)
            or int(self.mode_dwell_steps) != self.mode_dwell_steps
            or self.mode_dwell_steps < 0
        ):
            raise ValueError("mode_dwell_steps must be a non-negative integer")
        for k, v in self.dwell_steps.items():
            if isinstance(v, bool) or int(v) != v or v < 0:
                raise ValueError(f"dwell_steps[{k!r}] must be a non-negative integer")
        for k, v in self.coast_remaining.items():
            if isinstance(v, bool) or int(v) != v or v < 0:
                raise ValueError(f"coast_remaining[{k!r}] must be a non-negative integer")


@dataclass(frozen=True, slots=True)
class Phase:
    """One piecewise-constant control phase of length ``duration`` ticks."""

    duration: int
    controls: dict[str, float]


@dataclass(frozen=True, slots=True)
class CostBreakdown:
    """Decomposed horizon cost terms for a planned control schedule."""

    total: float
    tracking: float
    effort: float
    switching: float
    risk: float
    exploration: float
    constraint_violation: float


@dataclass(frozen=True, slots=True)
class Plan:
    """Result of receding-horizon constrained trajectory optimization."""

    action: dict[str, float]
    schedule: tuple[Phase, ...]
    rollout: fs.Rollout
    cost: CostBreakdown
    feasible: bool
    binding_constraints: tuple[str, ...]
    horizon: int
    candidates_evaluated: int


@dataclass(frozen=True, slots=True)
class _ResolvedControl:
    name: str
    slot: int
    is_binary: bool
    spec: ControlSpec
    is_continuous: bool
    values: tuple[float, ...]
    bounds: tuple[float, float] | None
    span: float
    u0: float
    u0_active: bool
    dwell: int
    c_rem: int
    rem_dwell: int
    rem_cool: int
    rem_max: int | None


@dataclass(frozen=True, slots=True)
class _ScheduleCandidate:
    phases: tuple[Phase, ...]
    traj: FloatArray  # (H, d) full hold matrix (exogenous + controls + derived)
    hold_mask: BoolArray  # (d,) channels this candidate holds (exogenous + controls + derived)
    effort: float
    switching: float
    n_transitions: int
    coast_mask: BoolArray | None = None


@dataclass(frozen=True, slots=True)
class _EvalResult:
    candidate: _ScheduleCandidate
    cost: CostBreakdown
    feasible: bool
    violated_bounds: tuple[str, ...]
    touched_bounds: tuple[str, ...]


def _is_active(val: float, spec: ControlSpec) -> bool:
    dist = abs(val - spec.idle_value)
    if spec.active_threshold <= 0.0:
        return dist > 0.0
    return dist >= spec.active_threshold


def _resolve_controls(
    model: CoupledForecaster,
    controls: Mapping[str, ControlSpec],
    u_current: Mapping[str, float] | None,
    actuator_state: ActuatorHistory | None,
) -> list[_ResolvedControl]:
    reg = model.registry
    binary = model.base.binary
    st = model.base.state
    fus = model.fusion
    hist = actuator_state if actuator_state is not None else ActuatorHistory()

    if u_current is not None:
        for name in u_current:
            if name not in reg:
                raise KeyError(name)

    resolved: list[_ResolvedControl] = []
    for name, spec in controls.items():
        if name not in reg:
            raise KeyError(name)
        slot = reg[name]
        is_bin = bool(binary[slot])

        if u_current is not None and name in u_current:
            u0 = float(u_current[name])
        elif name in hist.current:
            u0 = float(hist.current[name])
        elif np.isfinite(fus.xhat[slot]):
            u0 = float(fus.xhat[slot])
        elif np.isfinite(st.last[slot]):
            u0 = float(st.last[slot])
        else:
            u0 = float(spec.idle_value)

        if not math.isfinite(u0):
            raise ValueError(f"current value for control {name!r} must be finite")
        if is_bin and u0 not in (0.0, 1.0):
            raise ValueError(f"binary control {name!r} current value must be 0 or 1")

        is_cont = False
        values: tuple[float, ...]
        bounds: tuple[float, float] | None = None

        if spec.bounds is not None:
            if is_bin:
                raise ValueError(f"binary control {name!r} cannot use continuous bounds")
            lo, hi = float(spec.bounds[0]), float(spec.bounds[1])
            bounds = (lo, hi)
            is_cont = lo < hi
            values = (lo,) if lo == hi else (lo, 0.5 * (lo + hi), hi)
            span = hi - lo if hi > lo else 1.0
        elif spec.values is not None:
            dedup: list[float] = []
            for raw_v in spec.values:
                fv = float(raw_v)
                if is_bin and fv not in (0.0, 1.0):
                    raise ValueError(f"binary control {name!r} values must be 0 or 1")
                if fv not in dedup:
                    dedup.append(fv)
            values = tuple(dedup)
            span = (max(values) - min(values)) if len(values) > 1 else 1.0
        else:
            if is_bin:
                values = (0.0, 1.0)
                span = 1.0
            else:
                lo_obs = float(st.low[slot])
                hi_obs = float(st.high[slot])
                if math.isfinite(lo_obs) and math.isfinite(hi_obs) and hi_obs > lo_obs:
                    bounds = (lo_obs, hi_obs)
                    is_cont = True
                    values = (lo_obs, 0.5 * (lo_obs + hi_obs), hi_obs)
                    span = hi_obs - lo_obs
                else:
                    v_hi = max(spec.idle_value + 1.0, u0)
                    values = (spec.idle_value, v_hi) if v_hi > spec.idle_value else (0.0, 1.0)
                    span = max(values) - min(values)

        if is_bin and spec.coast_value not in (0.0, 1.0):
            raise ValueError(f"binary control {name!r} coast_value must be 0 or 1")
        if is_bin and spec.idle_value not in (0.0, 1.0):
            raise ValueError(f"binary control {name!r} idle_value must be 0 or 1")

        dwell = int(hist.dwell_steps.get(name, 0))
        c_rem = int(hist.coast_remaining.get(name, 0))
        if c_rem > 0 and not _spec_in_domain(spec, spec.coast_value):
            raise ValueError(
                f"control {name!r} is coasting but coast_value lies outside its declared domain"
            )
        u0_act = _is_active(u0, spec) and c_rem == 0

        if c_rem > 0:
            rem_dwell = 0
            rem_cool = max(0, spec.min_inactive_cooldown - dwell)
            rem_max = spec.max_active_duration
        elif u0_act:
            rem_dwell = max(0, spec.min_active_dwell - dwell)
            rem_cool = 0
            rem_max = (
                max(0, spec.max_active_duration - dwell)
                if spec.max_active_duration is not None
                else None
            )
        else:
            rem_dwell = 0
            rem_cool = max(0, spec.min_inactive_cooldown - dwell)
            rem_max = spec.max_active_duration

        resolved.append(
            _ResolvedControl(
                name=name,
                slot=slot,
                is_binary=is_bin,
                spec=spec,
                is_continuous=is_cont,
                values=values,
                bounds=bounds,
                span=span if span > 0.0 else 1.0,
                u0=u0,
                u0_active=u0_act,
                dwell=dwell,
                c_rem=c_rem,
                rem_dwell=rem_dwell,
                rem_cool=rem_cool,
                rem_max=rem_max,
            )
        )
    return resolved


def _derive_horizon(
    model: CoupledForecaster,
    state_names: Sequence[str],
    lin: fs.LinearDynamics,
    ctrl_list: Sequence[_ResolvedControl],
    min_mode_dwell: int,
    rem_mode_dwell: int,
) -> int:
    """Derive a natural planning horizon from skill, settling time, and actuator limits."""
    h_act = max(0, min_mode_dwell)
    max_wait = max(0, rem_mode_dwell)
    max_coast = 0
    for rc in ctrl_list:
        wait_m = max(rc.c_rem, rc.rem_cool)
        if wait_m > max_wait:
            max_wait = wait_m
        if rc.spec.coast_steps > max_coast:
            max_coast = rc.spec.coast_steps
        req_m = (
            max(
                rc.spec.min_active_dwell,
                rc.spec.min_inactive_cooldown,
                rc.c_rem,
            )
            + rc.spec.coast_steps
        )
        if req_m > h_act:
            h_act = req_m
    if max_wait > 0:
        h_act = max(h_act, max_wait + max(4, max_coast + 2))

    # Linearized settling time constant 1 / min_damp over objective states
    lin_pos = {n: i for i, n in enumerate(lin.state_names)}
    damps: list[float] = []
    for name in state_names:
        idx = lin_pos.get(name)
        if idx is not None:
            a_ii = float(lin.A[idx, idx])
            if math.isfinite(a_ii):
                d_i = max(1.0 - a_ii, 0.002)
                if d_i > 1.0:
                    d_i = 1.0
                damps.append(d_i)
    tau_settle = (
        (1.0 / min(damps))
        if damps
        else (
            float(model.base.horizons[min(2, len(model.base.horizons) - 1)])
            if len(model.base.horizons) > 0
            else 30.0
        )
    )

    # Data-driven effective horizon from online forecast skill
    eff_map = model.effective_horizon(min_skill=0.1)
    eff_vals: list[float] = []
    for name in state_names:
        ev = eff_map.get(name)
        if ev is not None and math.isfinite(ev) and ev > 0.0:
            eff_vals.append(float(ev))

    hs = model.base.horizons
    h_floor = max(int(hs[0]), h_act) if len(hs) > 0 else max(10, h_act)
    h_cap_model = int(hs[min(3, len(hs) - 1)]) if len(hs) > 0 else 120
    h_cap = max(h_cap_model, h_act)

    if eff_vals:
        h_eff = max(eff_vals)
        h_phys = min(h_eff, tau_settle)
    else:
        h_phys = tau_settle

    h_raw = int(round(h_phys))
    if h_raw < h_floor:
        h_raw = h_floor
    if h_raw > h_cap:
        h_raw = h_cap
    return max(1, h_raw)


def _eval_exogenous(
    exogenous: Mapping[str, fs.HoldValue] | None,
    registry: Mapping[str, int],
    binary: BoolArray,
    horizon: int,
    d: int,
) -> tuple[BoolArray, FloatArray]:
    exo_mask = np.zeros(d, dtype=np.bool_)
    exo_traj = np.zeros((horizon, d), dtype=np.float64)
    if exogenous is None:
        return exo_mask, exo_traj

    for name, raw_val in exogenous.items():
        if name not in registry:
            raise KeyError(name)
        slot = registry[name]
        is_bin = bool(binary[slot])
        exo_mask[slot] = True
        if callable(raw_val):
            for t in range(horizon):
                fv = float(raw_val(t + 1))
                if not math.isfinite(fv):
                    raise ValueError(f"exogenous[{name!r}] values must be finite")
                if is_bin and fv not in (0.0, 1.0):
                    raise ValueError(f"binary exogenous[{name!r}] values must be 0 or 1")
                exo_traj[t, slot] = fv
        elif (seq_val := _as_float_sequence(raw_val, f"exogenous[{name!r}]")) is not None:
            if len(seq_val) == 0:
                raise ValueError(f"exogenous[{name!r}] sequence must be non-empty")
            n_seq = len(seq_val)
            for t in range(horizon):
                fv = seq_val[t if t < n_seq else n_seq - 1]
                if not math.isfinite(fv):
                    raise ValueError(f"exogenous[{name!r}] values must be finite")
                if is_bin and fv not in (0.0, 1.0):
                    raise ValueError(f"binary exogenous[{name!r}] values must be 0 or 1")
                exo_traj[t, slot] = fv
        else:
            fv = float(cast("float", raw_val))
            if not math.isfinite(fv):
                raise ValueError(f"exogenous[{name!r}] value must be finite")
            if is_bin and fv not in (0.0, 1.0):
                raise ValueError(f"binary exogenous[{name!r}] value must be 0 or 1")
            exo_traj[:, slot] = fv
    return exo_mask, exo_traj


def _forecast_reference_channel(
    model: CoupledForecaster,
    ref_name: str,
    horizon: int,
) -> FloatArray:
    """Forecast a reference (e.g. ``role='sink'``) channel across ticks ``1..horizon``."""
    reg = model.registry
    if ref_name not in reg:
        raise KeyError(ref_name)
    slot = reg[ref_name]
    hs = model.base.horizons
    h_max = float(hs[-1]) if len(hs) > 0 else 0.0

    knots = [0.0] + [float(h) for h in hs]
    knot_vals: list[float] = []
    valid = True
    for kt in knots:
        pred = model.predict(kt, arm="coupled")[ref_name]
        if pred is None or not math.isfinite(pred):
            valid = False
            break
        knot_vals.append(float(pred))

    out = np.full(horizon, np.nan, dtype=np.float64)
    if not valid:
        if np.isfinite(model.fusion.xhat[slot]):
            out[:] = float(model.fusion.xhat[slot])
        elif np.isfinite(model.base.state.last[slot]):
            out[:] = float(model.base.state.last[slot])
        return out

    t_grid = np.arange(1, horizon + 1, dtype=np.float64)
    in_range = t_grid <= h_max
    if bool(np.any(in_range)):
        out[in_range] = np.interp(
            t_grid[in_range],
            np.asarray(knots, dtype=np.float64),
            np.asarray(knot_vals, dtype=np.float64),
        )
    if bool(np.any(~in_range)):
        for idx in np.flatnonzero(~in_range):
            pred = model.predict(float(t_grid[int(idx)]), arm="coupled")[ref_name]
            if pred is not None and math.isfinite(pred):
                out[int(idx)] = float(pred)
            else:
                out[int(idx)] = knot_vals[-1]
    return out


def _compute_aleatoric_table(
    model: CoupledForecaster,
    state_names: Sequence[str],
    state_slots: Sequence[int],
    horizon: int,
) -> FloatArray:
    """Vectorized aleatoric open-loop uncertainty ``(H, n_s)`` matching ``Rollout.uncertainty``."""
    n_s = len(state_slots)
    alea = np.zeros((horizon, n_s), dtype=np.float64)
    if n_s == 0 or horizon == 0:
        return alea

    b = model.base
    st = b.state
    f = model.fusion
    t_now = b.count - 1
    t_grid = np.arange(1, horizon + 1, dtype=np.float64)
    err_cache: dict[int, Mapping[str, object]] = {}

    for si, (name, j) in enumerate(zip(state_names, state_slots, strict=True)):
        if b.binary[j] or not np.isfinite(st.last[j]):
            continue
        is_fresh = int(st.last_time[j]) == t_now
        u0 = (
            0.0
            if is_fresh
            else (
                float(f.shadow_err[j])
                if (int(f.shadow_count[j]) > 0 and np.isfinite(f.shadow_err[j]))
                else 0.0
            )
        )
        knots_t: list[float] = [0.0]
        knots_u: list[float] = [u0]
        running = u0
        for ai, age in enumerate(fs.SHADOW_AGES):
            if int(f.shadow_age_count[j, ai]) > 0 and np.isfinite(f.shadow_age_err[j, ai]):
                val = float(f.shadow_age_err[j, ai])
                if val > running:
                    running = val
                knots_t.append(float(age))
                knots_u.append(running)

        if len(knots_t) == 1:
            if int(f.shadow_count[j]) > 0 and np.isfinite(f.shadow_err[j]):
                val = float(f.shadow_err[j])
                if val > running:
                    running = val
                knots_t.append(30.0)
                knots_u.append(running)
            else:
                # Fallback to model.error at coarse knots
                hs = b.horizons
                for h_k in hs:
                    hi = int(h_k)
                    if hi not in err_cache:
                        err_cache[hi] = model.error(float(hi), arm="coupled")
                    fe = err_cache[hi].get(name)
                    if fe is not None:
                        u_val = float(getattr(fe, "uncertainty", 0.0))
                        if math.isfinite(u_val):
                            if u_val > running:
                                running = u_val
                            knots_t.append(float(hi))
                            knots_u.append(running)
                if len(knots_t) == 1:
                    continue

        t_last = knots_t[-1]
        u_last = knots_u[-1]
        in_knots = t_grid <= t_last
        if bool(np.any(in_knots)):
            alea[in_knots, si] = np.interp(
                t_grid[in_knots],
                np.asarray(knots_t, dtype=np.float64),
                np.asarray(knots_u, dtype=np.float64),
            )
        if bool(np.any(~in_knots)):
            sigma_inf = fs.channel_dispersion(
                float(st.low[j]),
                float(st.high[j]),
                float(st.scale[j]),
                False,
                float(f.eq_mad[j]),
            )
            u_inf = sigma_inf if sigma_inf > u_last else u_last
            tau_u = float(st.period[j])
            if t_last > tau_u:
                tau_u = t_last
            alea[~in_knots, si] = u_inf - (u_inf - u_last) * np.exp(
                -(t_grid[~in_knots] - t_last) / tau_u
            )
    return alea


def _merge_derived(
    base_u: Mapping[str, float],
    derived_controls: Callable[[Mapping[str, float]], Mapping[str, float]] | None,
    registry: Mapping[str, int],
    binary: BoolArray,
) -> dict[str, float]:
    full = {k: float(v) for k, v in base_u.items()}
    if derived_controls is None:
        return full
    derived = derived_controls(dict(full))
    for k, raw_v in derived.items():
        if k not in registry:
            raise KeyError(k)
        fv = float(raw_v)
        if not math.isfinite(fv):
            raise ValueError(f"derived control {k!r} must be finite")
        if binary[registry[k]] and fv not in (0.0, 1.0):
            raise ValueError(f"binary derived control {k!r} must be 0 or 1")
        full[k] = fv
    return full


def _check_instant_feasible(
    base_u: Mapping[str, float],
    full_u: Mapping[str, float],
    ctrl_map: Mapping[str, _ResolvedControl],
    mutex_groups: Sequence[Sequence[str]],
    max_active: int | None,
    feasible_fn: Callable[[Mapping[str, float]], bool] | None,
    *,
    check_feasible_fn: bool = True,
) -> bool:
    if max_active is not None:
        active_cnt = sum(1 for name, rc in ctrl_map.items() if _is_active(base_u[name], rc.spec))
        if active_cnt > max_active:
            return False
    for group in mutex_groups:
        grp_active = 0
        for name in group:
            if name in ctrl_map:
                if _is_active(base_u[name], ctrl_map[name].spec):
                    grp_active += 1
            elif name in full_u and abs(full_u[name]) >= 0.5:
                grp_active += 1
            if grp_active > 1:
                return False
    return not (check_feasible_fn and feasible_fn is not None and not bool(feasible_fn(full_u)))


def _check_tick1_temporal(
    base_u: Mapping[str, float],
    full_u: Mapping[str, float],
    ctrl_list: Sequence[_ResolvedControl],
    rem_mode_dwell: int,
    mode_fn: Callable[[Mapping[str, float]], Hashable] | None,
    cur_mode: Hashable,
) -> bool:
    for rc in ctrl_list:
        val = base_u[rc.name]
        act = _is_active(val, rc.spec)
        if rc.c_rem > 0:
            if abs(val - rc.spec.coast_value) > 1e-12:
                return False
        elif rc.u0_active:
            if rc.rem_max == 0:
                req_val = rc.spec.coast_value if rc.spec.coast_steps > 0 else rc.spec.idle_value
                if abs(val - req_val) > 1e-12:
                    return False
            elif rc.rem_dwell > 0 and not act:
                return False
        elif rc.rem_cool > 0 and act:
            return False
    return not (rem_mode_dwell > 0 and mode_fn is not None and mode_fn(full_u) != cur_mode)


def _is_pure_tick1_coast(
    base_u: Mapping[str, float],
    ctrl_list: Sequence[_ResolvedControl],
) -> bool:
    """Return True iff tick 1 is a pure forced coast state: at least one control is
    forced into coast on tick 1 and every non-coasting control is inactive."""
    any_coasting = False
    for rc in ctrl_list:
        coasting_t1 = rc.c_rem > 0 or (
            rc.u0_active and rc.rem_max == 0 and rc.spec.coast_steps > 0
        )
        if coasting_t1:
            any_coasting = True
        elif _is_active(base_u[rc.name], rc.spec):
            return False
    return any_coasting


def _build_unconstrained_candidate(
    u_mat: FloatArray,
    ctrl_list: Sequence[_ResolvedControl],
    horizon: int,
    base_traj: FloatArray,
    base_mask: BoolArray,
    registry: Mapping[str, int],
    binary: BoolArray,
    derived_controls: Callable[[Mapping[str, float]], Mapping[str, float]] | None,
    *,
    coast_mask: BoolArray | None = None,
) -> _ScheduleCandidate:
    """Build a schedule candidate without rejecting on temporal or static constraints.

    Used only as a last-resort fallback when runtime actuator constraints conflict
    so :func:`plan_control` can still return a consistent ``Plan(feasible=False)``.
    """
    n_c = len(ctrl_list)
    if horizon > 1:
        diff_mask = np.any(u_mat[1:] != u_mat[:-1], axis=1)
        change_pts = np.flatnonzero(diff_mask) + 1
        bounds = [0] + [int(p) for p in change_pts] + [horizon]
    else:
        bounds = [0, horizon]

    phases: list[Phase] = []
    traj = base_traj.copy()
    mask = base_mask.copy()
    effort = 0.0
    switching = 0.0
    n_trans = 0
    prev_vals = [rc.u0 for rc in ctrl_list]

    for p_idx in range(len(bounds) - 1):
        t_start = bounds[p_idx]
        t_end = bounds[p_idx + 1]
        dur = t_end - t_start
        row = u_mat[t_start]
        base_u = {ctrl_list[ci].name: float(row[ci]) for ci in range(n_c)}
        full_u = _merge_derived(base_u, derived_controls, registry, binary)
        for ch_name, ch_val in full_u.items():
            slot = registry[ch_name]
            traj[t_start:t_end, slot] = ch_val
            mask[slot] = True
        phases.append(Phase(duration=dur, controls=full_u))

        for ci, rc in enumerate(ctrl_list):
            cur_v = float(row[ci])
            if rc.spec.effort_cost > 0.0:
                diff_idle = abs(cur_v - rc.spec.idle_value)
                if diff_idle > 0.0:
                    if rc.spec.effort_power == 1.0:
                        effort += dur * rc.spec.effort_cost * diff_idle
                    elif rc.spec.effort_power == 2.0:
                        effort += dur * rc.spec.effort_cost * (diff_idle * diff_idle)
                    else:
                        effort += dur * rc.spec.effort_cost * (diff_idle**rc.spec.effort_power)
            delta = abs(cur_v - prev_vals[ci])
            if delta > 1e-12:
                n_trans += 1
                if rc.spec.switch_cost > 0.0:
                    switching += rc.spec.switch_cost * (delta / rc.span)
                prev_vals[ci] = cur_v

    return _ScheduleCandidate(
        phases=tuple(phases),
        traj=traj,
        hold_mask=mask,
        effort=effort,
        switching=switching,
        n_transitions=n_trans,
        coast_mask=coast_mask,
    )


def _temporal_conflict_violation(
    cand: _ScheduleCandidate,
    ctrl_list: Sequence[_ResolvedControl],
    ctrl_map: Mapping[str, _ResolvedControl],
    mutex_groups: Sequence[Sequence[str]],
    max_active: int | None,
    feasible_fn: Callable[[Mapping[str, float]], bool] | None,
    rem_mode_dwell: int,
    min_mode_dwell: int,
    mode_fn: Callable[[Mapping[str, float]], Hashable] | None,
    cur_mode: Hashable,
    *,
    coast_mask: BoolArray | None = None,
) -> float:
    """Deterministic finite positive penalty (``>= 1.0``) counting violated ticks
    for a relaxed fallback schedule when strict actuator constraints conflict."""
    eff_coast_mask = cand.coast_mask if coast_mask is None else coast_mask
    viol_ticks = 0
    t_cursor = 0
    last_mode: Hashable = cur_mode
    mode_run = 0
    mode_changed = False
    active_run = [0 for _ in ctrl_list]
    was_active = [rc.u0_active for rc in ctrl_list]
    in_init_run = [rc.u0_active for rc in ctrl_list]
    coast_rem = [rc.c_rem for rc in ctrl_list]
    prev_val = [rc.u0 for rc in ctrl_list]
    for ph in cand.phases:
        dur = ph.duration
        full_u = ph.controls
        base_u = {rc.name: float(full_u[rc.name]) for rc in ctrl_list}
        if not _check_instant_feasible(
            base_u, full_u, ctrl_map, mutex_groups, max_active, feasible_fn
        ):
            viol_ticks += dur
        for ci, rc in enumerate(ctrl_list):
            spec = rc.spec
            val = base_u[rc.name]
            act = _is_active(val, spec)
            at_coast = abs(val - spec.coast_value) <= 1e-12
            for tick in range(t_cursor, t_cursor + dur):
                if coast_rem[ci] > 0:
                    is_coast_tick = True
                elif was_active[ci] and spec.coast_steps > 0 and act:
                    if eff_coast_mask is not None:
                        is_coast_tick = bool(eff_coast_mask[tick, ci])
                    else:
                        max_lim = rc.rem_max if in_init_run[ci] else spec.max_active_duration
                        at_max_limit = max_lim is not None and active_run[ci] >= max_lim
                        is_coast_tick = at_coast and (
                            at_max_limit or abs(val - prev_val[ci]) > 1e-9
                        )
                else:
                    is_coast_tick = False

                if (
                    rc.u0_active
                    and rc.rem_dwell > 0
                    and tick < rc.rem_dwell
                    and (not act or is_coast_tick)
                ):
                    viol_ticks += 1
                if (
                    (not rc.u0_active)
                    and rc.rem_cool > 0
                    and rc.c_rem <= tick < rc.rem_cool
                    and act
                ):
                    viol_ticks += 1
                if coast_rem[ci] > 0:
                    if not at_coast:
                        viol_ticks += 1
                    coast_rem[ci] -= 1
                    was_active[ci] = False
                    in_init_run[ci] = False
                    active_run[ci] = 0
                elif is_coast_tick:
                    if not at_coast:
                        viol_ticks += 1
                    coast_rem[ci] = spec.coast_steps - 1
                    was_active[ci] = False
                    in_init_run[ci] = False
                    active_run[ci] = 0
                elif act:
                    active_run[ci] += 1
                    max_lim = rc.rem_max if in_init_run[ci] else spec.max_active_duration
                    if max_lim is not None and active_run[ci] > max_lim:
                        viol_ticks += 1
                    was_active[ci] = True
                else:
                    if was_active[ci] and spec.coast_steps > 0:
                        if not at_coast:
                            viol_ticks += 1
                        coast_rem[ci] = spec.coast_steps - 1
                    was_active[ci] = False
                    in_init_run[ci] = False
                    active_run[ci] = 0
                prev_val[ci] = val
        if mode_fn is not None and (rem_mode_dwell > 0 or min_mode_dwell > 0):
            ph_mode = mode_fn(full_u)
            if rem_mode_dwell > 0 and t_cursor < rem_mode_dwell and ph_mode != cur_mode:
                viol_ticks += min(t_cursor + dur, rem_mode_dwell) - t_cursor
            if min_mode_dwell > 0:
                if ph_mode != last_mode:
                    if mode_changed and mode_run < min_mode_dwell:
                        viol_ticks += min_mode_dwell - mode_run
                    last_mode = ph_mode
                    mode_run = dur
                    mode_changed = True
                else:
                    mode_run += dur
        t_cursor += dur
    return float(max(1, viol_ticks))


def _finalize_schedule(
    u_mat: FloatArray,
    ctrl_list: Sequence[_ResolvedControl],
    ctrl_map: Mapping[str, _ResolvedControl],
    horizon: int,
    base_traj: FloatArray,
    base_mask: BoolArray,
    registry: Mapping[str, int],
    binary: BoolArray,
    derived_controls: Callable[[Mapping[str, float]], Mapping[str, float]] | None,
    mutex_groups: Sequence[Sequence[str]],
    max_active: int | None,
    feasible_fn: Callable[[Mapping[str, float]], bool] | None,
    rem_mode_dwell: int,
    mode_fn: Callable[[Mapping[str, float]], Hashable] | None,
    cur_mode: Hashable,
    *,
    min_mode_dwell: int = 0,
    coast_mask: BoolArray | None = None,
) -> _ScheduleCandidate | None:
    """Validate per-phase constraints and compute phases, trajectory, effort, and switching.

    ``base_traj`` carries exogenous trajectories plus the current value of every other
    channel, so a derived-control key that only some phases emit is held at its current
    value (never ``0.0``) elsewhere; ``base_mask`` is the always-held channel set, extended
    per candidate with every key its phases emit.

    When ``coast_mask`` (shape ``(horizon, n_c)``) is supplied, ``feasible_fn`` is skipped
    only on pure coast phases: every tick in the phase has at least one coasting control
    and every active control in the phase is coasting across all ticks of the phase (no
    non-coasting control is actively commanded). ``derived_controls``, ``mutex_groups``,
    ``max_active``, ``mode_fn``, and hard state constraints always apply on every tick.
    """
    n_c = len(ctrl_list)
    if horizon > 1:
        diff_mask = np.any(u_mat[1:] != u_mat[:-1], axis=1)
        change_pts = np.flatnonzero(diff_mask) + 1
        bounds = [0] + [int(p) for p in change_pts] + [horizon]
    else:
        bounds = [0, horizon]

    phases: list[Phase] = []
    traj = base_traj.copy()
    mask = base_mask.copy()
    effort = 0.0
    switching = 0.0
    n_trans = 0
    prev_vals = [rc.u0 for rc in ctrl_list]
    last_mode: Hashable = cur_mode
    mode_run = 0
    mode_changed = False

    for p_idx in range(len(bounds) - 1):
        t_start = bounds[p_idx]
        t_end = bounds[p_idx + 1]
        dur = t_end - t_start
        row = u_mat[t_start]
        base_u = {ctrl_list[ci].name: float(row[ci]) for ci in range(n_c)}
        full_u = _merge_derived(base_u, derived_controls, registry, binary)
        is_pure_coast = (
            coast_mask is not None
            and bool(np.all(np.any(coast_mask[t_start:t_end], axis=1)))
            and all(
                bool(np.all(coast_mask[t_start:t_end, ci]))
                for ci, rc in enumerate(ctrl_list)
                if _is_active(float(row[ci]), rc.spec)
            )
        )
        if not _check_instant_feasible(
            base_u,
            full_u,
            ctrl_map,
            mutex_groups,
            max_active,
            feasible_fn,
            check_feasible_fn=not is_pure_coast,
        ):
            return None
        if mode_fn is not None and (rem_mode_dwell > 0 or min_mode_dwell > 0):
            ph_mode = mode_fn(full_u)
            if rem_mode_dwell > 0 and t_start < rem_mode_dwell and ph_mode != cur_mode:
                return None
            if min_mode_dwell > 0:
                if ph_mode != last_mode:
                    if mode_changed and mode_run < min_mode_dwell:
                        return None
                    last_mode = ph_mode
                    mode_run = dur
                    mode_changed = True
                else:
                    mode_run += dur
        for ch_name, ch_val in full_u.items():
            slot = registry[ch_name]
            traj[t_start:t_end, slot] = ch_val
            mask[slot] = True
        phases.append(Phase(duration=dur, controls=full_u))

        # Accumulate exact effort & switching costs per phase (O(n_phases * n_c))
        for ci, rc in enumerate(ctrl_list):
            cur_v = float(row[ci])
            if rc.spec.effort_cost > 0.0:
                diff_idle = abs(cur_v - rc.spec.idle_value)
                if diff_idle > 0.0:
                    if rc.spec.effort_power == 1.0:
                        effort += dur * rc.spec.effort_cost * diff_idle
                    elif rc.spec.effort_power == 2.0:
                        effort += dur * rc.spec.effort_cost * (diff_idle * diff_idle)
                    else:
                        effort += dur * rc.spec.effort_cost * (diff_idle**rc.spec.effort_power)
            delta = abs(cur_v - prev_vals[ci])
            if delta > 1e-12:
                n_trans += 1
                if rc.spec.switch_cost > 0.0:
                    switching += rc.spec.switch_cost * (delta / rc.span)
                prev_vals[ci] = cur_v

    return _ScheduleCandidate(
        phases=tuple(phases),
        traj=traj,
        hold_mask=mask,
        effort=effort,
        switching=switching,
        n_transitions=n_trans,
        coast_mask=coast_mask,
    )


def _build_cycling_schedule(
    u_on: Mapping[str, float],
    u_off: Mapping[str, float] | None,
    on_steps: int,
    rest_steps: int,
    ctrl_list: Sequence[_ResolvedControl],
    ctrl_map: Mapping[str, _ResolvedControl],
    horizon: int,
    base_traj: FloatArray,
    base_mask: BoolArray,
    registry: Mapping[str, int],
    binary: BoolArray,
    derived_controls: Callable[[Mapping[str, float]], Mapping[str, float]] | None,
    mutex_groups: Sequence[Sequence[str]],
    max_active: int | None,
    feasible_fn: Callable[[Mapping[str, float]], bool] | None,
    rem_mode_dwell: int,
    min_mode_dwell: int,
    mode_fn: Callable[[Mapping[str, float]], Hashable] | None,
    cur_mode: Hashable,
    *,
    idle_steps: int = 0,
    max_cycles: int | None = None,
    delay: int = 0,
    wait_mode: str = "idle",
) -> _ScheduleCandidate | None:
    """Build a temporally valid immediate (d=0) or delayed (d>0) cycling/alternating schedule."""
    if (
        on_steps < 1
        or rest_steps < 1
        or idle_steps < 0
        or delay < 0
        or delay >= horizon
        or (delay == 0 and on_steps >= horizon)
    ):
        return None
    if delay > 0 and u_off is not None:
        return None

    n_c = len(ctrl_list)
    u_mat = np.empty((horizon, n_c), dtype=np.float64)
    coast_mask = np.zeros((horizon, n_c), dtype=np.bool_)

    for ci, rc in enumerate(ctrl_list):
        spec = rc.spec
        u0_dom = _project_to_domain(spec, rc.u0)
        v_on = float(u_on[rc.name])
        on_act = _is_active(v_on, spec)
        v_off = float(u_off[rc.name]) if u_off is not None else spec.idle_value
        off_act = _is_active(v_off, spec)

        col = np.full(horizon, spec.idle_value, dtype=np.float64)

        if delay > 0:
            # Delayed cycling: wait 0..delay-1, then cycle [v_on for on_steps -> coast -> rest]
            if rc.c_rem > 0:
                c_end = min(rc.c_rem, horizon)
                col[:c_end] = spec.coast_value
                coast_mask[:c_end, ci] = True
                if on_act and (delay < rc.c_rem or delay < rc.rem_cool):
                    return None
            elif rc.u0_active:
                if wait_mode == "current":
                    if rc.rem_max is not None and delay > rc.rem_max:
                        return None
                    col[:delay] = u0_dom
                else:
                    d_end = 0 if rc.rem_max == 0 else min(rc.rem_dwell, horizon)
                    if d_end > 0:
                        col[:d_end] = u0_dom
                    c_end = min(d_end + spec.coast_steps, horizon)
                    if c_end > d_end:
                        col[d_end:c_end] = spec.coast_value
                        coast_mask[d_end:c_end, ci] = True
                    earliest = d_end + spec.coast_steps + spec.min_inactive_cooldown
                    if on_act and delay < earliest:
                        return None
            elif on_act and delay < rc.rem_cool:
                return None

            if on_act:
                dur_next = max(on_steps, spec.min_active_dwell)
                if spec.max_active_duration is not None:
                    dur_next = min(dur_next, spec.max_active_duration)
                gap = max(rest_steps + idle_steps, spec.coast_steps + spec.min_inactive_cooldown)
                if dur_next <= 0 or gap <= 0:
                    return None
                if rc.u0_active and wait_mode == "current":
                    already = rc.dwell + delay
                    if spec.max_active_duration is not None:
                        allowed = max(0, spec.max_active_duration - already)
                        dur1 = min(dur_next, allowed)
                        if dur1 == 0:
                            return None
                    else:
                        dur1 = dur_next
                else:
                    dur1 = dur_next

                cursor = delay
                cycles_done = 0
                while cursor < horizon:
                    if cycles_done > 0 and horizon - cursor < max(
                        spec.min_active_dwell, 2 if dur_next >= 2 else 1
                    ):
                        col[cursor:] = spec.idle_value
                        break
                    step_dur = dur1 if cycles_done == 0 else dur_next
                    end = min(cursor + step_dur, horizon)
                    col[cursor:end] = v_on
                    cursor = end
                    cycles_done += 1
                    if cursor >= horizon:
                        break
                    c_end = min(cursor + spec.coast_steps, horizon)
                    if c_end > cursor:
                        col[cursor:c_end] = spec.coast_value
                        coast_mask[cursor:c_end, ci] = True
                    if max_cycles is not None and cycles_done >= max_cycles:
                        if c_end < horizon:
                            col[c_end:] = spec.idle_value
                        break
                    r_end = min(cursor + gap, horizon)
                    if r_end > c_end:
                        col[c_end:r_end] = spec.idle_value
                    cursor = r_end
            else:
                if rc.u0_active and wait_mode == "current":
                    already = rc.dwell + delay
                    if spec.min_active_dwell > 0 and already < spec.min_active_dwell:
                        return None
                    c_end = min(delay + spec.coast_steps, horizon)
                    if c_end > delay:
                        col[delay:c_end] = spec.coast_value
                        coast_mask[delay:c_end, ci] = True
                    if c_end < horizon:
                        col[c_end:] = v_on
                elif rc.c_rem <= delay:
                    col[delay:] = v_on

            u_mat[:, ci] = col
            continue

        if on_act and not off_act:
            if (
                rc.c_rem > 0
                or (not rc.u0_active and rc.rem_cool > 0)
                or (rc.u0_active and rc.rem_max == 0)
            ):
                return None
            if rc.u0_active:
                dur1 = max(on_steps, rc.rem_dwell)
                if rc.rem_max is not None:
                    if rc.rem_dwell > rc.rem_max:
                        return None
                    dur1 = min(dur1, rc.rem_max)
            else:
                dur1 = max(on_steps, spec.min_active_dwell)
                if spec.max_active_duration is not None:
                    dur1 = min(dur1, spec.max_active_duration)
            if dur1 <= 0:
                return None

            dur_next = max(on_steps, spec.min_active_dwell)
            if spec.max_active_duration is not None:
                dur_next = min(dur_next, spec.max_active_duration)
            gap = max(rest_steps + idle_steps, spec.coast_steps + spec.min_inactive_cooldown)
            if gap <= 0:
                return None

            cursor = 0
            end = min(dur1, horizon)
            col[:end] = v_on
            cursor = end
            cycles_done = 1
            while cursor < horizon:
                c_end = min(cursor + spec.coast_steps, horizon)
                if c_end > cursor:
                    col[cursor:c_end] = spec.coast_value
                    coast_mask[cursor:c_end, ci] = True
                if max_cycles is not None and cycles_done >= max_cycles:
                    if c_end < horizon:
                        col[c_end:] = spec.idle_value
                    break
                r_end = min(cursor + gap, horizon)
                if r_end > c_end:
                    col[c_end:r_end] = v_off if idle_steps == 0 else spec.idle_value
                cursor = r_end
                if cursor >= horizon:
                    break
                # Skip tiny trailing reactivation (< min_active_dwell or 1 tick)
                if horizon - cursor < max(spec.min_active_dwell, 2 if dur_next >= 2 else 1):
                    col[cursor:] = spec.idle_value
                    break
                end = min(cursor + dur_next, horizon)
                col[cursor:end] = v_on
                cursor = end
                cycles_done += 1
        elif not on_act and off_act:
            if rc.c_rem > 0:
                c_end = min(rc.c_rem, horizon)
                col[:c_end] = spec.coast_value
                coast_mask[:c_end, ci] = True
                if on_steps < rc.c_rem or on_steps < rc.rem_cool:
                    return None
            elif rc.u0_active:
                d_end = 0 if rc.rem_max == 0 else min(rc.rem_dwell, horizon)
                if d_end > 0:
                    col[:d_end] = u0_dom
                c_end = min(d_end + spec.coast_steps, horizon)
                if c_end > d_end:
                    col[d_end:c_end] = spec.coast_value
                    coast_mask[d_end:c_end, ci] = True
                earliest = d_end + spec.coast_steps + spec.min_inactive_cooldown
                if on_steps < earliest:
                    return None
            else:
                if on_steps < rc.rem_cool:
                    return None
                col[: min(on_steps, horizon)] = v_on

            dur_alt = max(rest_steps, spec.min_active_dwell)
            if spec.max_active_duration is not None:
                dur_alt = min(dur_alt, spec.max_active_duration)
            gap_alt = max(on_steps + idle_steps, spec.coast_steps + spec.min_inactive_cooldown)
            if dur_alt <= 0 or gap_alt <= 0:
                return None

            cursor = on_steps
            cycles_done = 0
            while cursor < horizon:
                if max_cycles is not None and cycles_done >= max_cycles:
                    col[cursor:] = spec.idle_value
                    break
                if horizon - cursor < max(spec.min_active_dwell, 2 if dur_alt >= 2 else 1):
                    col[cursor:] = spec.idle_value
                    break
                end = min(cursor + dur_alt, horizon)
                col[cursor:end] = v_off
                cursor = end
                cycles_done += 1
                if cursor >= horizon:
                    break
                c_end = min(cursor + spec.coast_steps, horizon)
                if c_end > cursor:
                    col[cursor:c_end] = spec.coast_value
                    coast_mask[cursor:c_end, ci] = True
                if max_cycles is not None and cycles_done >= max_cycles:
                    if c_end < horizon:
                        col[c_end:] = spec.idle_value
                    break
                r_end = min(cursor + gap_alt, horizon)
                if r_end > c_end:
                    col[c_end:r_end] = v_on if idle_steps == 0 else spec.idle_value
                cursor = r_end
        elif on_act and off_act:
            if (
                rc.c_rem > 0
                or (not rc.u0_active and rc.rem_cool > 0)
                or (rc.u0_active and rc.rem_max == 0)
            ):
                return None
            cap_dur = rc.rem_max if rc.u0_active else spec.max_active_duration
            max_run = horizon if cap_dur is None else min(cap_dur, horizon)
            cursor = 0
            in_on = True
            while cursor < max_run:
                step_len = on_steps if in_on else rest_steps
                end = min(cursor + step_len, max_run)
                col[cursor:end] = v_on if in_on else v_off
                cursor = end
                in_on = not in_on
            if max_run < horizon and spec.coast_steps > 0:
                c_end = min(max_run + spec.coast_steps, horizon)
                col[max_run:c_end] = spec.coast_value
                coast_mask[max_run:c_end, ci] = True
        else:
            if rc.c_rem > 0:
                c_end = min(rc.c_rem, horizon)
                col[:c_end] = spec.coast_value
                coast_mask[:c_end, ci] = True
            elif rc.u0_active:
                d_end = 0 if rc.rem_max == 0 else min(rc.rem_dwell, horizon)
                if d_end > 0:
                    col[:d_end] = u0_dom
                c_end = min(d_end + spec.coast_steps, horizon)
                if c_end > d_end:
                    col[d_end:c_end] = spec.coast_value
                    coast_mask[d_end:c_end, ci] = True
                if c_end < horizon:
                    col[c_end:] = v_on
            else:
                col[:] = v_on

        u_mat[:, ci] = col

    return _finalize_schedule(
        u_mat,
        ctrl_list,
        ctrl_map,
        horizon,
        base_traj,
        base_mask,
        registry,
        binary,
        derived_controls,
        mutex_groups,
        max_active,
        feasible_fn,
        rem_mode_dwell,
        mode_fn,
        cur_mode,
        min_mode_dwell=min_mode_dwell,
        coast_mask=coast_mask,
    )


def _build_schedule(
    u_target: Mapping[str, float],
    ctrl_list: Sequence[_ResolvedControl],
    ctrl_map: Mapping[str, _ResolvedControl],
    horizon: int,
    d: int,
    base_traj: FloatArray,
    base_mask: BoolArray,
    registry: Mapping[str, int],
    binary: BoolArray,
    derived_controls: Callable[[Mapping[str, float]], Mapping[str, float]] | None,
    mutex_groups: Sequence[Sequence[str]],
    max_active: int | None,
    feasible_fn: Callable[[Mapping[str, float]], bool] | None,
    rem_mode_dwell: int,
    mode_fn: Callable[[Mapping[str, float]], Hashable] | None,
    cur_mode: Hashable,
    *,
    delay: int = 0,
    active_dur: int | None = None,
    wait_mode: str = "idle",
    min_mode_dwell: int = 0,
) -> _ScheduleCandidate | None:
    """Build a temporally valid piecewise-constant schedule and verify every tick."""
    if delay < 0 or delay >= horizon:
        return None

    # Per-control trajectory over ticks 0..horizon-1 (representing steps 1..horizon)
    n_c = len(ctrl_list)
    u_mat = np.empty((horizon, n_c), dtype=np.float64)
    coast_mask = np.zeros((horizon, n_c), dtype=np.bool_)

    for ci, rc in enumerate(ctrl_list):
        spec = rc.spec
        u0_dom = _project_to_domain(spec, rc.u0)
        v_tgt = float(u_target[rc.name])
        tgt_active = _is_active(v_tgt, spec)

        # Per-tick values respecting c_rem, rem_dwell, rem_cool, max_active_duration, coast
        col = np.full(horizon, spec.idle_value, dtype=np.float64)

        if delay == 0:
            if rc.c_rem > 0:
                c_end = min(rc.c_rem, horizon)
                col[:c_end] = spec.coast_value
                coast_mask[:c_end, ci] = True
                if tgt_active:
                    # Cannot activate during c_rem; remain idle after coast in d=0 schedule
                    pass
            elif rc.u0_active:
                if rc.rem_max == 0:
                    # Immediate mandatory shutoff -> coast -> idle
                    c_end = min(spec.coast_steps, horizon)
                    col[:c_end] = spec.coast_value
                    if c_end > 0:
                        coast_mask[:c_end, ci] = True
                elif tgt_active:
                    dur = horizon if active_dur is None else min(active_dur, horizon)
                    if rc.rem_dwell > 0 and dur < rc.rem_dwell:
                        dur = min(rc.rem_dwell, horizon)
                    if rc.rem_max is not None and dur > rc.rem_max:
                        dur = rc.rem_max
                    col[:dur] = v_tgt
                    if dur < horizon and spec.coast_steps > 0:
                        c_end = min(dur + spec.coast_steps, horizon)
                        col[dur:c_end] = spec.coast_value
                        coast_mask[dur:c_end, ci] = True
                else:
                    # Turning off an active control: respect rem_dwell, then mandatory coast
                    d_end = min(rc.rem_dwell, horizon)
                    if d_end > 0:
                        col[:d_end] = u0_dom
                    c_end = min(d_end + spec.coast_steps, horizon)
                    if c_end > d_end:
                        col[d_end:c_end] = spec.coast_value
                        coast_mask[d_end:c_end, ci] = True
                    # For non-idle inactive value (rare), apply after coast
                    if c_end < horizon:
                        col[c_end:] = v_tgt
            else:
                # Currently inactive
                if tgt_active:
                    if rc.rem_cool > 0:
                        return None
                    dur = horizon if active_dur is None else min(active_dur, horizon)
                    if spec.min_active_dwell > 0 and dur < spec.min_active_dwell:
                        dur = min(spec.min_active_dwell, horizon)
                    if spec.max_active_duration is not None and dur > spec.max_active_duration:
                        dur = spec.max_active_duration
                    col[:dur] = v_tgt
                    if dur < horizon and spec.coast_steps > 0:
                        c_end = min(dur + spec.coast_steps, horizon)
                        col[dur:c_end] = spec.coast_value
                        coast_mask[dur:c_end, ci] = True
                else:
                    col[:] = v_tgt
        else:
            # Delayed start: wait ticks 0..delay-1, then apply u_target for active_dur, then coast
            if rc.c_rem > 0:
                c_end = min(rc.c_rem, horizon)
                col[:c_end] = spec.coast_value
                coast_mask[:c_end, ci] = True
                if tgt_active and delay < rc.c_rem:
                    return None
                if tgt_active and delay < rc.rem_cool:
                    return None
            elif rc.u0_active:
                if wait_mode == "current":
                    # Hold u0 through delay (capped by rem_max)
                    w_end = delay
                    if rc.rem_max is not None and w_end > rc.rem_max:
                        return None
                    col[:w_end] = u0_dom
                else:
                    # Shut off during wait: respect rem_dwell then coast
                    if rc.rem_max == 0:
                        d_end = 0
                    else:
                        d_end = min(rc.rem_dwell, horizon)
                        if d_end > 0:
                            col[:d_end] = u0_dom
                    c_end = min(d_end + spec.coast_steps, horizon)
                    if c_end > d_end:
                        col[d_end:c_end] = spec.coast_value
                        coast_mask[d_end:c_end, ci] = True
                    # Cannot re-activate before dwell + coast + cooldown finishes
                    earliest = d_end + spec.coast_steps + spec.min_inactive_cooldown
                    if tgt_active and delay < earliest:
                        return None
            else:
                if tgt_active and delay < rc.rem_cool:
                    return None

            # Active window starting at `delay`
            rem_h = horizon - delay
            if tgt_active:
                dur = rem_h if active_dur is None else min(active_dur, rem_h)
                if rc.u0_active and wait_mode == "current":
                    already = rc.dwell + delay
                    if spec.min_active_dwell > 0 and already + dur < spec.min_active_dwell:
                        dur = min(spec.min_active_dwell - already, rem_h)
                    if spec.max_active_duration is not None:
                        allowed = max(0, spec.max_active_duration - already)
                        if dur > allowed:
                            dur = allowed
                        if dur == 0:
                            return None
                else:
                    if spec.min_active_dwell > 0 and dur < spec.min_active_dwell:
                        dur = min(spec.min_active_dwell, rem_h)
                    if spec.max_active_duration is not None and dur > spec.max_active_duration:
                        dur = spec.max_active_duration
                col[delay : delay + dur] = v_tgt
                a_end = delay + dur
                if a_end < horizon and spec.coast_steps > 0:
                    c_end = min(a_end + spec.coast_steps, horizon)
                    col[a_end:c_end] = spec.coast_value
                    coast_mask[a_end:c_end, ci] = True
            else:
                if rc.u0_active and wait_mode == "current":
                    # Transitioning from u0 (active during delay) -> off at delay
                    already = rc.dwell + delay
                    if spec.min_active_dwell > 0 and already < spec.min_active_dwell:
                        return None
                    c_end = min(delay + spec.coast_steps, horizon)
                    if c_end > delay:
                        col[delay:c_end] = spec.coast_value
                        coast_mask[delay:c_end, ci] = True
                    if c_end < horizon:
                        col[c_end:] = v_tgt
                else:
                    if rc.c_rem <= delay:
                        col[delay:] = v_tgt

        u_mat[:, ci] = col

    return _finalize_schedule(
        u_mat,
        ctrl_list,
        ctrl_map,
        horizon,
        base_traj,
        base_mask,
        registry,
        binary,
        derived_controls,
        mutex_groups,
        max_active,
        feasible_fn,
        rem_mode_dwell,
        mode_fn,
        cur_mode,
        min_mode_dwell=min_mode_dwell,
        coast_mask=coast_mask,
    )


def _schedule_key(
    cand: _ScheduleCandidate,
) -> tuple[tuple[int, tuple[tuple[str, float], ...]], ...]:
    return tuple(
        (ph.duration, tuple((k, round(v, 9)) for k, v in ph.controls.items())) for ph in cand.phases
    )


def _score_batch(
    candidates: Sequence[_ScheduleCandidate],
    xhat_paths: FloatArray,
    epi_paths: FloatArray,
    state_names: Sequence[str],
    state_slots: IntArray,
    lo_arr: FloatArray,
    hi_arr: FloatArray,
    w_under: FloatArray,
    w_over: FloatArray,
    powers: FloatArray,
    disc_arr: FloatArray,
    aleatoric_arr: FloatArray,
    risk_weights: FloatArray,
    any_risk: bool,
    epistemic_weight: float,
    epi_weights: FloatArray,
    hard_min_arr: FloatArray,
    hard_max_arr: FloatArray,
    any_hard_bounds: bool,
) -> list[_EvalResult]:
    n_cand = len(candidates)
    if n_cand == 0:
        return []

    n_s = len(state_slots)
    if n_s > 0:
        x_all = xhat_paths[:, :, state_slots]  # (K, H+1, n_s)
        x_sim = x_all[:, 1:, :]  # (K, H, n_s)
        epi_sim = epi_paths[:, 1:, state_slots]  # (K, H, n_s)

        under = np.maximum(0.0, lo_arr[None, :, :] - x_sim)
        over = np.maximum(0.0, x_sim - hi_arr[None, :, :])
        under = np.where(np.isfinite(under), under, 0.0)
        over = np.where(np.isfinite(over), over, 0.0)
        # Non-finite predictions (or a NaN reference trajectory) leave a state's cost and
        # bound satisfaction unknown: such candidates are infeasible, never zero-cost.
        ref_unknown = np.any(np.isnan(lo_arr) | np.isnan(hi_arr), axis=0)  # (n_s,)
        unknown_s = ~np.all(np.isfinite(x_all), axis=1) | ref_unknown[None, :]  # (K, n_s)

        if bool(np.all(powers == 2.0)):
            u_p = under * under
            o_p = over * over
        elif bool(np.all(powers == 1.0)):
            u_p = under
            o_p = over
        else:
            u_p = under ** powers[None, None, :]
            o_p = over ** powers[None, None, :]

        tracking = np.sum(
            disc_arr[None, :, :] * (w_under[None, None, :] * u_p + w_over[None, None, :] * o_p),
            axis=(1, 2),
        )

        if any_risk:
            sigma = np.hypot(aleatoric_arr[None, :, :], epi_sim)
            risk = np.sum(
                disc_arr[None, :, :] * risk_weights[None, None, :] * sigma,
                axis=(1, 2),
            )
        else:
            risk = np.zeros(n_cand, dtype=np.float64)

        if epistemic_weight != 0.0:
            exploration = epistemic_weight * np.sum(
                epi_weights[None, None, :] * epi_sim,
                axis=(1, 2),
            )
        else:
            exploration = np.zeros(n_cand, dtype=np.float64)

        if any_hard_bounds:
            v_lo = np.maximum(0.0, hard_min_arr[None, None, :] - x_all)
            v_hi = np.maximum(0.0, x_all - hard_max_arr[None, None, :])
            v_lo = np.where(np.isfinite(v_lo), v_lo, 0.0)
            v_hi = np.where(np.isfinite(v_hi), v_hi, 0.0)
            viol_lo_per_s = np.sum(v_lo, axis=1)  # (K, n_s)
            viol_hi_per_s = np.sum(v_hi, axis=1)  # (K, n_s)
            violation = np.sum(viol_lo_per_s + viol_hi_per_s, axis=1)
            # Detect bounds touched within _BOUND_TOUCH_EPS even when feasible
            min_gap_lo = np.min(
                np.where(np.isfinite(x_all), x_all - hard_min_arr[None, None, :], np.inf),
                axis=1,
            )
            min_gap_hi = np.min(
                np.where(np.isfinite(x_all), hard_max_arr[None, None, :] - x_all, np.inf),
                axis=1,
            )
        else:
            violation = np.zeros(n_cand, dtype=np.float64)
            viol_lo_per_s = np.zeros((n_cand, n_s), dtype=np.float64)
            viol_hi_per_s = np.zeros((n_cand, n_s), dtype=np.float64)
            min_gap_lo = np.full((n_cand, n_s), np.inf, dtype=np.float64)
            min_gap_hi = np.full((n_cand, n_s), np.inf, dtype=np.float64)
    else:
        unknown_s = np.zeros((n_cand, 0), dtype=np.bool_)
        tracking = np.zeros(n_cand, dtype=np.float64)
        risk = np.zeros(n_cand, dtype=np.float64)
        exploration = np.zeros(n_cand, dtype=np.float64)
        violation = np.zeros(n_cand, dtype=np.float64)
        viol_lo_per_s = np.zeros((n_cand, 0), dtype=np.float64)
        viol_hi_per_s = np.zeros((n_cand, 0), dtype=np.float64)
        min_gap_lo = np.full((n_cand, 0), np.inf, dtype=np.float64)
        min_gap_hi = np.full((n_cand, 0), np.inf, dtype=np.float64)

    results: list[_EvalResult] = []
    for b, cand in enumerate(candidates):
        tr = float(tracking[b])
        ef = cand.effort
        sw = cand.switching
        rk = float(risk[b])
        ex = float(exploration[b])
        vl = float(violation[b])
        tot = tr + ef + sw + rk + ex
        v_names: list[str] = []
        t_names: list[str] = []
        for si, sname in enumerate(state_names):
            if bool(unknown_s[b, si]):
                v_names.append(f"state:{sname}:unknown")
                vl = math.inf
        feas = vl <= 0.0
        if any_hard_bounds:
            for si, sname in enumerate(state_names):
                if float(viol_lo_per_s[b, si]) > 0.0:
                    v_names.append(f"state:{sname}:hard_min")
                elif float(min_gap_lo[b, si]) <= _BOUND_TOUCH_EPS:
                    t_names.append(f"state:{sname}:hard_min")
                if float(viol_hi_per_s[b, si]) > 0.0:
                    v_names.append(f"state:{sname}:hard_max")
                elif float(min_gap_hi[b, si]) <= _BOUND_TOUCH_EPS:
                    t_names.append(f"state:{sname}:hard_max")
        results.append(
            _EvalResult(
                candidate=cand,
                cost=CostBreakdown(
                    total=tot,
                    tracking=tr,
                    effort=ef,
                    switching=sw,
                    risk=rk,
                    exploration=ex,
                    constraint_violation=vl,
                ),
                feasible=feas,
                violated_bounds=tuple(v_names),
                touched_bounds=tuple(t_names),
            )
        )
    return results


def _result_sort_key(res: _EvalResult) -> tuple[int, float, float, int, float, float]:
    """Deterministic lexicographic comparison: feasible strictly beats infeasible."""
    return (
        0 if res.feasible else 1,
        round(res.cost.constraint_violation, 12),
        round(res.cost.total, 12),
        res.candidate.n_transitions,
        round(res.cost.switching, 12),
        round(res.cost.effort, 12),
    )


def _linear_control_proposal(
    lin: fs.LinearDynamics,
    ctrl_list: Sequence[_ResolvedControl],
    state_names: Sequence[str],
    lo_arr: FloatArray,
    hi_arr: FloatArray,
    w_under: FloatArray,
    w_over: FloatArray,
    horizon: int,
) -> tuple[dict[str, float], list[str]]:
    """Compute sensitivity-aligned continuous/discrete action proposal and ranked control names."""
    n_c = len(ctrl_list)
    if n_c == 0:
        return {}, []

    steps_lin = max(1, min(horizon, 30))
    sr = lin.step_response(steps_lin)  # (steps_lin, n_ls, n_lu)
    if sr.shape[0] == 0 or sr.shape[1] == 0 or sr.shape[2] == 0:
        return {rc.name: rc.u0 for rc in ctrl_list}, [rc.name for rc in ctrl_list]

    s_mean = np.mean(sr, axis=0)  # (n_ls, n_lu)
    lin_s_pos = {n: i for i, n in enumerate(lin.state_names)}
    lin_u_pos = {n: i for i, n in enumerate(lin.control_names)}

    # Weighted desired state move e_i = r_i - x0_i
    rows_s: list[int] = []
    err_vec: list[float] = []
    wt_vec: list[float] = []
    for si, sname in enumerate(state_names):
        lsi = lin_s_pos.get(sname)
        if lsi is None:
            continue
        x0_i = float(lin.x0[lsi])
        lo_slice = lo_arr[:steps_lin, si]
        hi_slice = hi_arr[:steps_lin, si]
        lo_m = float(np.mean(lo_slice)) if bool(np.all(np.isfinite(lo_slice))) else -math.inf
        hi_m = float(np.mean(hi_slice)) if bool(np.all(np.isfinite(hi_slice))) else math.inf
        if math.isfinite(lo_m) and x0_i < lo_m:
            e_i = lo_m - x0_i
            w_i = float(w_under[si])
        elif math.isfinite(hi_m) and x0_i > hi_m:
            e_i = hi_m - x0_i
            w_i = float(w_over[si])
        elif math.isfinite(lo_m) and math.isfinite(hi_m):
            e_i = 0.5 * (lo_m + hi_m) - x0_i
            w_i = 0.5 * (float(w_under[si]) + float(w_over[si]))
        else:
            e_i = 0.0
            w_i = 0.0
        if w_i > 0.0:
            rows_s.append(lsi)
            err_vec.append(e_i)
            wt_vec.append(math.sqrt(w_i))

    if not rows_s:
        return {rc.name: rc.u0 for rc in ctrl_list}, [rc.name for rc in ctrl_list]

    cols_u: list[int] = []
    ctrl_indices: list[int] = []
    for ci, rc in enumerate(ctrl_list):
        lui = lin_u_pos.get(rc.name)
        if lui is not None:
            cols_u.append(lui)
            ctrl_indices.append(ci)

    if not cols_u:
        return {rc.name: rc.u0 for rc in ctrl_list}, [rc.name for rc in ctrl_list]

    sw = s_mean[np.ix_(rows_s, cols_u)] * np.asarray(wt_vec, dtype=np.float64)[:, None]
    ew = np.asarray(err_vec, dtype=np.float64) * np.asarray(wt_vec, dtype=np.float64)

    # Regularized least squares step du = (S^T S + reg I)^-1 S^T e
    gram = sw.T @ sw
    rhs = sw.T @ ew
    diag_scale = float(np.mean(np.diag(gram))) if gram.shape[0] > 0 else 1.0
    reg = max(1e-6, 0.05 * diag_scale)
    try:
        du = np.linalg.solve(gram + reg * np.eye(len(cols_u)), rhs)
    except np.linalg.LinAlgError:
        du = np.zeros(len(cols_u), dtype=np.float64)

    proposal: dict[str, float] = {rc.name: rc.u0 for rc in ctrl_list}
    scores: list[tuple[float, str]] = []
    u_score_map: dict[str, float] = {}
    for k_idx, ci in enumerate(ctrl_indices):
        rc = ctrl_list[ci]
        raw_target = rc.u0 + float(du[k_idx])
        if rc.is_continuous and rc.bounds is not None:
            lo, hi = rc.bounds
            proposal[rc.name] = max(lo, min(hi, raw_target))
        else:
            best_v = min(rc.values, key=lambda v: abs(v - raw_target))
            proposal[rc.name] = best_v
        u_score_map[rc.name] = abs(float(rhs[k_idx])) * rc.span

    for rc in ctrl_list:
        scores.append((u_score_map.get(rc.name, 0.0), rc.name))
    scores.sort(key=lambda pair: (-pair[0], pair[1]))
    ranked = [name for _, name in scores]
    return proposal, ranked


def _allowed_tick1_values(rc: _ResolvedControl) -> tuple[float, ...]:
    if rc.c_rem > 0:
        return (rc.spec.coast_value,)
    if rc.u0_active:
        if rc.rem_max == 0:
            return (rc.spec.coast_value if rc.spec.coast_steps > 0 else rc.spec.idle_value,)
        if rc.rem_dwell > 0:
            acts = tuple(v for v in rc.values if _is_active(v, rc.spec))
            return acts if acts else (_project_to_domain(rc.spec, rc.u0),)
    elif rc.rem_cool > 0:
        inacts = tuple(v for v in rc.values if not _is_active(v, rc.spec))
        return inacts if inacts else (rc.spec.idle_value,)
    return rc.values


def _project_to_feasible(
    base_u: Mapping[str, float],
    ctrl_list: Sequence[_ResolvedControl],
    ctrl_map: Mapping[str, _ResolvedControl],
    ranked_names: Sequence[str],
    mutex_groups: Sequence[Sequence[str]],
    max_active: int | None,
    feasible_fn: Callable[[Mapping[str, float]], bool] | None,
    derived_controls: Callable[[Mapping[str, float]], Mapping[str, float]] | None,
    registry: Mapping[str, int],
    binary: BoolArray,
    rem_mode_dwell: int,
    mode_fn: Callable[[Mapping[str, float]], Hashable] | None,
    cur_mode: Hashable,
) -> dict[str, float] | None:
    """Greedily project an unconstrained proposal onto temporal, mutex, and max_active bounds."""
    out = dict(base_u)
    rank_pos = {n: i for i, n in enumerate(ranked_names)}

    # 1. Enforce per-control tick-1 temporal bounds
    for rc in ctrl_list:
        allowed = _allowed_tick1_values(rc)
        if (
            rc.is_continuous
            and rc.bounds is not None
            and rc.c_rem == 0
            and rc.rem_cool == 0
            and rc.rem_max != 0
        ):
            lo, hi = rc.bounds
            v = max(lo, min(hi, out[rc.name]))
            if rc.u0_active and rc.rem_dwell > 0 and not _is_active(v, rc.spec):
                v = _project_to_domain(rc.spec, rc.u0)
            out[rc.name] = v
        elif out[rc.name] not in allowed:
            out[rc.name] = min(allowed, key=lambda v: abs(v - out[rc.name]))

    # 2. Enforce mutex_groups (keep locked/highest-ranked active control)
    for group in mutex_groups:
        act_members = [
            name
            for name in group
            if name in ctrl_map and _is_active(out[name], ctrl_map[name].spec)
        ]
        if len(act_members) > 1:
            act_members.sort(
                key=lambda n: (
                    0 if (ctrl_map[n].u0_active and ctrl_map[n].rem_dwell > 0) else 1,
                    rank_pos.get(n, len(ranked_names)),
                    n,
                )
            )
            for drop in act_members[1:]:
                rc = ctrl_map[drop]
                if rc.u0_active and rc.rem_dwell > 0:
                    return None
                out[drop] = rc.spec.idle_value

    # 3. Enforce max_active
    if max_active is not None:
        act_all = [rc.name for rc in ctrl_list if _is_active(out[rc.name], rc.spec)]
        if len(act_all) > max_active:
            act_all.sort(
                key=lambda n: (
                    0 if (ctrl_map[n].u0_active and ctrl_map[n].rem_dwell > 0) else 1,
                    rank_pos.get(n, len(ranked_names)),
                    n,
                )
            )
            for drop in act_all[max_active:]:
                rc = ctrl_map[drop]
                if rc.u0_active and rc.rem_dwell > 0:
                    return None
                out[drop] = rc.spec.idle_value

    full_u = _merge_derived(out, derived_controls, registry, binary)
    if not _check_instant_feasible(
        out,
        full_u,
        ctrl_map,
        mutex_groups,
        max_active,
        feasible_fn,
        check_feasible_fn=not _is_pure_tick1_coast(out, ctrl_list),
    ):
        return None
    if not _check_tick1_temporal(out, full_u, ctrl_list, rem_mode_dwell, mode_fn, cur_mode):
        return None
    return out


def plan_control(
    model: CoupledForecaster,
    states: Mapping[str, StateObjective],
    controls: Mapping[str, ControlSpec],
    *,
    u_current: Mapping[str, float] | None = None,
    actuator_state: ActuatorHistory | None = None,
    exogenous: Mapping[str, fs.HoldValue] | None = None,
    derived_controls: Callable[[Mapping[str, float]], Mapping[str, float]] | None = None,
    feasible_fn: Callable[[Mapping[str, float]], bool] | None = None,
    mutex_groups: Sequence[Sequence[str]] = (),
    max_active: int | None = None,
    min_mode_dwell: int = 0,
    mode_fn: Callable[[Mapping[str, float]], Hashable] | None = None,
    horizon: int | None = None,
    discount_by_uncertainty: bool = True,
    epistemic_weight: float = 0.0,
    multi_phase: bool = True,
    include_disturbance: bool = True,
    max_candidates: int = 64,
) -> Plan:
    """Solve a constrained receding-horizon predictive control problem against ``model``.

    Pure read-only query (never mutates ``model``) and strictly deterministic.
    """
    b = model.base
    if b.timestamp is None:
        raise ValueError("model has no state yet")
    if len(controls) == 0:
        raise ValueError("controls must be non-empty")
    if max_active is not None and (
        isinstance(max_active, bool) or int(max_active) != max_active or max_active < 0
    ):
        raise ValueError("max_active must be a non-negative integer")
    if (
        isinstance(min_mode_dwell, bool)
        or int(min_mode_dwell) != min_mode_dwell
        or min_mode_dwell < 0
    ):
        raise ValueError("min_mode_dwell must be a non-negative integer")
    if (
        isinstance(max_candidates, bool)
        or int(max_candidates) != max_candidates
        or max_candidates < 1
    ):
        raise ValueError("max_candidates must be a positive integer")
    if not math.isfinite(epistemic_weight):
        raise ValueError("epistemic_weight must be finite")
    if horizon is not None and (
        isinstance(horizon, bool) or int(horizon) != horizon or horizon < 1
    ):
        raise ValueError("horizon must be a positive integer")

    reg = model.registry
    binary = b.binary
    d = len(binary)

    for sname, obj in states.items():
        if sname not in reg:
            raise KeyError(sname)
        if obj.reference_channel is not None and obj.reference_channel not in reg:
            raise KeyError(obj.reference_channel)

    # Causal role validation: only role="control" channels may be commanded, and a
    # channel cannot be both an objective state and a commanded control.
    ch_roles = model.channel_roles
    for cname in controls:
        if cname not in reg:
            raise KeyError(cname)
        c_role = ch_roles.get(cname)
        if c_role != "control":
            raise ValueError(
                f"control {cname!r} has role {c_role!r}; only role='control' channels "
                "can be planned as controls"
            )
    overlap = sorted(set(states) & set(controls))
    if overlap:
        raise ValueError(f"channels cannot be both states and controls: {overlap}")

    # A state with no finite current value cannot be predicted: refuse instead of
    # silently scoring it as zero cost / feasible.
    fus_state = model.fusion
    for sname in states:
        s_slot = reg[sname]
        if not (np.isfinite(fus_state.xhat[s_slot]) or np.isfinite(b.state.last[s_slot])):
            raise ValueError(f"state {sname!r} has no finite current value (never observed)")
    for group in mutex_groups:
        for name in group:
            if name not in reg:
                raise KeyError(name)

    hist = actuator_state if actuator_state is not None else ActuatorHistory()
    ctrl_list = _resolve_controls(model, controls, u_current, hist)
    ctrl_map = {rc.name: rc for rc in ctrl_list}

    u0_base = {rc.name: rc.u0 for rc in ctrl_list}
    u0_full = _merge_derived(u0_base, derived_controls, reg, binary)
    cur_mode: Hashable = mode_fn(u0_full) if mode_fn is not None else None
    rem_mode_dwell = (
        max(0, min_mode_dwell - hist.mode_dwell_steps)
        if (min_mode_dwell > 0 and mode_fn is not None)
        else 0
    )

    state_names = list(states.keys())
    state_slots = np.array([reg[n] for n in state_names], dtype=np.int64)
    n_s = len(state_names)

    # Local analytical linearization around current controls
    lin_hold: dict[str, float] = {}
    for ch_name, ch_val in u0_full.items():
        lin_hold[ch_name] = ch_val
    lin = model.linearize(hold=lin_hold, include_disturbance=include_disturbance)

    eff_horizon = (
        int(horizon)
        if horizon is not None
        else _derive_horizon(model, state_names, lin, ctrl_list, min_mode_dwell, rem_mode_dwell)
    )

    exo_mask, exo_traj = _eval_exogenous(exogenous, reg, binary, eff_horizon, d)

    # Always-held channels: exogenous + controls + derived channels at the current action.
    # Each candidate extends this with every key its phases emit (per-candidate mask).
    base_mask = exo_mask.copy()
    for ch_name in u0_full:
        base_mask[reg[ch_name]] = True
    # Fill every non-exogenous slot with its current value so held-but-unspecified
    # ticks (e.g. a derived key emitted by only some phases) hold the present value.
    base_traj = exo_traj.copy()
    for ch_name, slot in reg.items():
        if exo_mask[slot]:
            continue
        if ch_name in u0_full:
            fill = u0_full[ch_name]
        elif binary[slot] and np.isfinite(b.state.last[slot]):
            fill = float(b.state.last[slot])
        elif np.isfinite(fus_state.xhat[slot]):
            fill = float(fus_state.xhat[slot])
        elif np.isfinite(b.state.last[slot]):
            fill = float(b.state.last[slot])
        else:
            fill = 0.0
        base_traj[:, slot] = fill
    # Precompute objective target / deadband arrays (H, n_s)
    lo_arr = np.full((eff_horizon, n_s), -np.inf, dtype=np.float64)
    hi_arr = np.full((eff_horizon, n_s), np.inf, dtype=np.float64)
    w_under = np.zeros(n_s, dtype=np.float64)
    w_over = np.zeros(n_s, dtype=np.float64)
    powers = np.full(n_s, 2.0, dtype=np.float64)
    risk_weights = np.zeros(n_s, dtype=np.float64)
    epi_weights = np.ones(n_s, dtype=np.float64)
    hard_min_arr = np.full(n_s, -np.inf, dtype=np.float64)
    hard_max_arr = np.full(n_s, np.inf, dtype=np.float64)

    for si, sname in enumerate(state_names):
        obj = states[sname]
        w_under[si] = obj.weight if obj.under_weight is None else obj.under_weight
        w_over[si] = obj.weight if obj.over_weight is None else obj.over_weight
        powers[si] = obj.power
        risk_weights[si] = obj.risk_weight
        epi_weights[si] = obj.weight if obj.weight > 0.0 else 1.0
        if obj.hard_min is not None:
            hard_min_arr[si] = obj.hard_min
        if obj.hard_max is not None:
            hard_max_arr[si] = obj.hard_max

        if obj.low is not None or obj.high is not None:
            if obj.low is not None:
                lo_arr[:, si] = obj.low
            if obj.high is not None:
                hi_arr[:, si] = obj.high
        elif obj.target is not None:
            tgt = obj.target
            traj_t = np.empty(eff_horizon, dtype=np.float64)
            if callable(tgt):
                for t_idx in range(eff_horizon):
                    fv = float(tgt(t_idx + 1))
                    if not math.isfinite(fv):
                        raise ValueError(f"target callable for {sname!r} returned non-finite value")
                    traj_t[t_idx] = fv
            elif (tgt_seq := _as_float_sequence(tgt, "target")) is not None:
                n_seq = len(tgt_seq)
                for t_idx in range(eff_horizon):
                    traj_t[t_idx] = tgt_seq[t_idx if t_idx < n_seq else n_seq - 1]
            else:
                traj_t[:] = float(cast("float", tgt))
            lo_arr[:, si] = traj_t
            hi_arr[:, si] = traj_t
        elif obj.reference_channel is not None:
            ref_traj = _forecast_reference_channel(model, obj.reference_channel, eff_horizon)
            if not bool(np.all(np.isfinite(ref_traj))):
                raise ValueError(
                    f"reference_channel {obj.reference_channel!r} for state {sname!r} "
                    "has no finite forecast"
                )
            lo_arr[:, si] = ref_traj
            hi_arr[:, si] = ref_traj

    any_risk = bool(np.any(risk_weights > 0.0))
    any_hard_bounds = bool(np.any(np.isfinite(hard_min_arr)) or np.any(np.isfinite(hard_max_arr)))
    roles = b.roles
    need_epi = bool(any_risk or epistemic_weight != 0.0)
    need_sinks = any(int(roles[int(s)]) == ROLE_SINK for s in state_slots)

    # Precompute horizon aleatoric uncertainty and uncertainty discount weights
    alea_arr = _compute_aleatoric_table(model, state_names, state_slots.tolist(), eff_horizon)
    disc_arr = np.ones((eff_horizon, n_s), dtype=np.float64)
    if discount_by_uncertainty and n_s > 0:
        for si, slot in enumerate(state_slots):
            sc_i = float(b.state.scale[int(slot)])
            if not math.isfinite(sc_i) or sc_i <= 1e-9:
                sc_i = 1.0
            ratio = alea_arr[:, si] / sc_i
            disc_arr[:, si] = 1.0 / (1.0 + ratio * ratio)

    # Base O(D) cursor at t = 0 for fast batched evaluations
    base_cursor = model.rollout(None, include_disturbance=include_disturbance)

    def _make_sched(
        u_tgt: Mapping[str, float],
        *,
        delay: int = 0,
        active_dur: int | None = None,
        wait_mode: str = "idle",
    ) -> _ScheduleCandidate | None:
        return _build_schedule(
            u_tgt,
            ctrl_list,
            ctrl_map,
            eff_horizon,
            d,
            base_traj,
            base_mask,
            reg,
            binary,
            derived_controls,
            mutex_groups,
            max_active,
            feasible_fn,
            rem_mode_dwell,
            mode_fn,
            cur_mode,
            delay=delay,
            active_dur=active_dur,
            wait_mode=wait_mode,
            min_mode_dwell=min_mode_dwell,
        )

    evaluated_results: list[_EvalResult] = []
    seen_sched_keys: set[tuple[tuple[int, tuple[tuple[str, float], ...]], ...]] = set()
    candidates_evaluated = 0

    def _eval_candidates_from_t0(
        cands: Sequence[_ScheduleCandidate],
        *,
        limit: int | None = None,
    ) -> list[_EvalResult]:
        nonlocal candidates_evaluated
        # max_candidates is a hard cap on candidates_evaluated across every stage;
        # candidates are truncated deterministically in generation order.
        remaining = max_candidates - candidates_evaluated
        if limit is not None:
            remaining = min(remaining, max(0, limit))
        fresh: list[_ScheduleCandidate] = []
        for c in cands:
            if len(fresh) >= remaining:
                break
            key = _schedule_key(c)
            if key not in seen_sched_keys:
                seen_sched_keys.add(key)
                fresh.append(c)
        if not fresh:
            return []
        mask_batch = np.stack([c.hold_mask for c in fresh], axis=0)
        traj_batch = np.stack([c.traj for c in fresh], axis=0)
        x_paths, e_paths = fs.rollout_batch(
            base_cursor,
            mask_batch,
            traj_batch,
            compute_epistemic=need_epi,
            include_sinks=need_sinks,
        )
        candidates_evaluated += len(fresh)
        res = _score_batch(
            fresh,
            x_paths,
            e_paths,
            state_names,
            state_slots,
            lo_arr,
            hi_arr,
            w_under,
            w_over,
            powers,
            disc_arr,
            alea_arr,
            risk_weights,
            any_risk,
            epistemic_weight,
            epi_weights,
            hard_min_arr,
            hard_max_arr,
            any_hard_bounds,
        )
        evaluated_results.extend(res)
        return res

    # ---- Stage 1: Base action space exploration ----
    lin_proposal, ranked_names = _linear_control_proposal(
        lin, ctrl_list, state_names, lo_arr, hi_arr, w_under, w_over, eff_horizon
    )

    has_continuous = any(rc.is_continuous for rc in ctrl_list)
    allowed_lists: list[tuple[float, ...]] = []
    for rc in ctrl_list:
        vals = _allowed_tick1_values(rc)
        if rc.is_continuous and rc.bounds is not None and len(vals) > 1:
            # Add current value and linear proposal to warm-start grid
            lo, hi = rc.bounds
            grid: list[float] = [lo, 0.5 * (lo + hi), hi]
            for extra_v in (rc.u0, lin_proposal[rc.name]):
                clipped = max(lo, min(hi, extra_v))
                if all(abs(clipped - g) > 1e-9 for g in grid):
                    grid.append(clipped)
            if rc.u0_active and rc.rem_dwell > 0:
                grid = [v for v in grid if _is_active(v, rc.spec)]
                if not grid:
                    grid = [_project_to_domain(rc.spec, rc.u0)]
            allowed_lists.append(tuple(sorted(grid)))
        else:
            allowed_lists.append(vals)

    total_combos = 1
    for vals in allowed_lists:
        total_combos *= len(vals)

    u_idle_raw = {
        rc.name: (rc.spec.coast_value if rc.c_rem > 0 else rc.spec.idle_value) for rc in ctrl_list
    }
    u_idle_proj = _project_to_feasible(
        u_idle_raw,
        ctrl_list,
        ctrl_map,
        ranked_names,
        mutex_groups,
        max_active,
        feasible_fn,
        derived_controls,
        reg,
        binary,
        rem_mode_dwell,
        mode_fn,
        cur_mode,
    )
    u_cur_proj = _project_to_feasible(
        u0_base,
        ctrl_list,
        ctrl_map,
        ranked_names,
        mutex_groups,
        max_active,
        feasible_fn,
        derived_controls,
        reg,
        binary,
        rem_mode_dwell,
        mode_fn,
        cur_mode,
    )
    u_lin_proj = _project_to_feasible(
        lin_proposal,
        ctrl_list,
        ctrl_map,
        ranked_names,
        mutex_groups,
        max_active,
        feasible_fn,
        derived_controls,
        reg,
        binary,
        rem_mode_dwell,
        mode_fn,
        cur_mode,
    )

    stage1_actions: list[dict[str, float]] = []
    seen_action_keys: set[tuple[float, ...]] = set()

    def _add_action(u_dict: Mapping[str, float] | None) -> None:
        if u_dict is None:
            return
        key = tuple(round(float(u_dict[rc.name]), 9) for rc in ctrl_list)
        if key in seen_action_keys:
            return
        full_u = _merge_derived(u_dict, derived_controls, reg, binary)
        if not _check_instant_feasible(
            u_dict,
            full_u,
            ctrl_map,
            mutex_groups,
            max_active,
            feasible_fn,
            check_feasible_fn=not _is_pure_tick1_coast(u_dict, ctrl_list),
        ):
            return
        if not _check_tick1_temporal(u_dict, full_u, ctrl_list, rem_mode_dwell, mode_fn, cur_mode):
            return
        seen_action_keys.add(key)
        stage1_actions.append({rc.name: float(u_dict[rc.name]) for rc in ctrl_list})

    stage1_budget = (
        max_candidates if not has_continuous else min(max_candidates, max(16, max_candidates // 2))
    )

    if total_combos <= stage1_budget:
        for combo in itertools.product(*allowed_lists):
            cand_u = {ctrl_list[i].name: float(combo[i]) for i in range(len(ctrl_list))}
            _add_action(cand_u)
    else:
        # Large combinatorial space: sensitivity-guided seeds + exact single-actuator probes
        _add_action(u_cur_proj)
        _add_action(u_idle_proj)
        _add_action(u_lin_proj)

        # Single-actuator probes from idle and current
        seeds = [u for u in (u_idle_proj, u_cur_proj) if u is not None]
        for seed in seeds:
            for name in ranked_names:
                rc = ctrl_map[name]
                ci = ctrl_list.index(rc)
                for val in allowed_lists[ci]:
                    if abs(val - seed[name]) <= 1e-12:
                        continue
                    probe = dict(seed)
                    probe[name] = val
                    _add_action(
                        _project_to_feasible(
                            probe,
                            ctrl_list,
                            ctrl_map,
                            ranked_names,
                            mutex_groups,
                            max_active,
                            feasible_fn,
                            derived_controls,
                            reg,
                            binary,
                            rem_mode_dwell,
                            mode_fn,
                            cur_mode,
                        )
                    )
                    if len(stage1_actions) >= stage1_budget // 2:
                        break
                if len(stage1_actions) >= stage1_budget // 2:
                    break

        # Top-k prefix activations along sensitivity ranking
        if u_idle_proj is not None:
            prefix_u = dict(u_idle_proj)
            for name in ranked_names:
                prefix_u[name] = lin_proposal[name]
                _add_action(
                    _project_to_feasible(
                        prefix_u,
                        ctrl_list,
                        ctrl_map,
                        ranked_names,
                        mutex_groups,
                        max_active,
                        feasible_fn,
                        derived_controls,
                        reg,
                        binary,
                        rem_mode_dwell,
                        mode_fn,
                        cur_mode,
                    )
                )

    stage1_cands: list[_ScheduleCandidate] = []
    for u_dict in stage1_actions:
        sc = _make_sched(u_dict, delay=0, active_dur=None)
        if sc is not None:
            stage1_cands.append(sc)
    _eval_candidates_from_t0(stage1_cands)

    # Batched coordinate-descent refinement for large discrete spaces
    if total_combos > stage1_budget and evaluated_results:
        for _round in range(2):
            rem_budget = max_candidates - candidates_evaluated
            if rem_budget <= 0:
                break
            sorted_res = sorted(evaluated_results, key=_result_sort_key)
            top_bases = sorted_res[:2]
            nbr_cands: list[_ScheduleCandidate] = []
            for res in top_bases:
                base_a = {rc.name: res.candidate.phases[0].controls[rc.name] for rc in ctrl_list}
                for ci, rc in enumerate(ctrl_list):
                    for val in allowed_lists[ci]:
                        if abs(val - base_a[rc.name]) <= 1e-12:
                            continue
                        trial = dict(base_a)
                        trial[rc.name] = val
                        proj = _project_to_feasible(
                            trial,
                            ctrl_list,
                            ctrl_map,
                            ranked_names,
                            mutex_groups,
                            max_active,
                            feasible_fn,
                            derived_controls,
                            reg,
                            binary,
                            rem_mode_dwell,
                            mode_fn,
                            cur_mode,
                        )
                        if proj is None:
                            continue
                        key = tuple(round(proj[c.name], 9) for c in ctrl_list)
                        if key in seen_action_keys:
                            continue
                        seen_action_keys.add(key)
                        sc = _make_sched(proj, delay=0, active_dur=None)
                        if sc is not None:
                            nbr_cands.append(sc)
                        if len(nbr_cands) >= rem_budget:
                            break
                    if len(nbr_cands) >= rem_budget:
                        break
                if len(nbr_cands) >= rem_budget:
                    break
            if not nbr_cands:
                break
            prev_best_key = _result_sort_key(sorted_res[0])
            new_res = _eval_candidates_from_t0(nbr_cands)
            if not new_res or _result_sort_key(min(new_res, key=_result_sort_key)) >= prev_best_key:
                break

    # Continuous bounded actuator refinement (2 batched narrowing rounds)
    if has_continuous and evaluated_results:
        cont_ctrls = [rc for rc in ctrl_list if rc.is_continuous and rc.bounds is not None]
        for r_idx, half_frac in enumerate((0.25, 0.06)):
            best_now = min(evaluated_results, key=_result_sort_key)
            base_a = {rc.name: best_now.candidate.phases[0].controls[rc.name] for rc in ctrl_list}
            refine_cands: list[_ScheduleCandidate] = []
            for rc in cont_ctrls:
                assert rc.bounds is not None
                if rc.c_rem > 0 or rc.rem_cool > 0 or rc.rem_max == 0:
                    continue
                lo, hi = rc.bounds
                span = hi - lo
                center = base_a[rc.name]
                b_lo = max(lo, center - half_frac * span)
                b_hi = min(hi, center + half_frac * span)
                if r_idx == 0:
                    pts = [lo + f * span for f in (0.15, 0.35, 0.65, 0.85)] + [
                        b_lo + f * (b_hi - b_lo) for f in (0.0, 0.25, 0.5, 0.75, 1.0)
                    ]
                else:
                    pts = [b_lo + f * (b_hi - b_lo) for f in (0.0, 0.25, 0.5, 0.75, 1.0)]
                for v in pts:
                    if abs(v - center) <= 1e-9:
                        continue
                    trial = dict(base_a)
                    trial[rc.name] = v
                    proj = _project_to_feasible(
                        trial,
                        ctrl_list,
                        ctrl_map,
                        ranked_names,
                        mutex_groups,
                        max_active,
                        feasible_fn,
                        derived_controls,
                        reg,
                        binary,
                        rem_mode_dwell,
                        mode_fn,
                        cur_mode,
                    )
                    if proj is None:
                        continue
                    sc = _make_sched(proj, delay=0, active_dur=None)
                    if sc is not None:
                        refine_cands.append(sc)
            if refine_cands:
                _eval_candidates_from_t0(refine_cands)

    # ---- Stage 2: Multi-phase schedule optimization (early shutoff + coast + delayed start) ----
    if multi_phase and eff_horizon >= 2:
        # Build pool of distinct active actions (including those blocked at t=1 by cooldown)
        active_pool: list[dict[str, float]] = []
        seen_pool: set[tuple[float, ...]] = set()

        def _add_to_pool(u_dict: Mapping[str, float]) -> None:
            has_act = any(_is_active(u_dict[rc.name], rc.spec) for rc in ctrl_list)
            if not has_act:
                return
            full_u = _merge_derived(u_dict, derived_controls, reg, binary)
            if not _check_instant_feasible(
                u_dict, full_u, ctrl_map, mutex_groups, max_active, feasible_fn
            ):
                return
            key = tuple(round(float(u_dict[rc.name]), 9) for rc in ctrl_list)
            if key not in seen_pool:
                seen_pool.add(key)
                active_pool.append({rc.name: float(u_dict[rc.name]) for rc in ctrl_list})

        # 1. Include sensitivity-aligned linear proposal first (it captures multi-actuator
        # demand that constant-hold Stage 1 may penalize under tight hard bounds),
        # followed by top Stage-1 active actions by feasibility/cost and pure total cost.
        if u_lin_proj is not None:
            _add_to_pool(u_lin_proj)

        for res in sorted(evaluated_results, key=_result_sort_key):
            a0 = {rc.name: res.candidate.phases[0].controls[rc.name] for rc in ctrl_list}
            _add_to_pool(a0)
            if len(active_pool) >= 4:
                break

        # 2. Also include top action by pure total cost even if Stage-1 violated hard bounds
        for res in sorted(evaluated_results, key=lambda r: r.cost.total):
            a0 = {rc.name: res.candidate.phases[0].controls[rc.name] for rc in ctrl_list}
            _add_to_pool(a0)
            if len(active_pool) >= 5:
                break

        # 3. Include unconstrained-by-tick1-temporal proposals (for cooldown / coast / mode_dwell!)
        any_delayed_unlock = rem_mode_dwell > 0 or any(
            rc.rem_cool > 0 or rc.c_rem > 0 for rc in ctrl_list
        )
        if any_delayed_unlock or len(active_pool) == 0:
            # Linear proposal ignoring tick-1 cooldown/coast
            uncon_lin = dict(lin_proposal)
            for rc in ctrl_list:
                if rc.is_continuous and rc.bounds is not None:
                    uncon_lin[rc.name] = max(rc.bounds[0], min(rc.bounds[1], uncon_lin[rc.name]))
                elif uncon_lin[rc.name] not in rc.values:
                    uncon_lin[rc.name] = min(rc.values, key=lambda v: abs(v - uncon_lin[rc.name]))
            _add_to_pool(uncon_lin)
            # Single-control activations for controls currently blocked by cooldown/coast/mode_dwell
            base_idle_pure = {rc.name: rc.spec.idle_value for rc in ctrl_list}
            for name in ranked_names:
                rc = ctrl_map[name]
                if rc.rem_cool > 0 or rc.c_rem > 0 or rem_mode_dwell > 0 or len(active_pool) < 4:
                    act_vals = [v for v in rc.values if _is_active(v, rc.spec)]
                    if act_vals:
                        u_try = dict(base_idle_pure)
                        u_try[name] = act_vals[-1]
                        _add_to_pool(u_try)
                if len(active_pool) >= 6:
                    break

        # Budget split across Stage 2a (early shutoff / cycling / alternating),
        # Stage 2b (delayed starts & restarts), and Stage 2c (local timing polish)
        # so no family is silently starved under a tight max_candidates cap.
        stage2_budget = max_candidates - candidates_evaluated
        polish_reserve = min(4, stage2_budget // 8) if stage2_budget >= 16 else 0
        s2_work = max(0, stage2_budget - polish_reserve)
        s2a_cap = max(1, (s2_work * 55) // 100) if s2_work > 0 else 0

        min_dw_all = max((rc.spec.min_active_dwell for rc in ctrl_list), default=0)
        min_rest_all = max(
            (rc.spec.coast_steps + rc.spec.min_inactive_cooldown for rc in ctrl_list),
            default=0,
        )
        mode_floor = min_mode_dwell if (min_mode_dwell > 0 and mode_fn is not None) else 0
        min_pulse = max(min_dw_all, mode_floor)

        # 2a. Immediate start + early shutoff -> coast -> idle (d = 0, 1 <= tau < H)
        tau_set: set[int] = set()
        for frac in (0.1, 0.2, 0.35, 0.5, 0.65, 0.8):
            tv = int(round(frac * eff_horizon))
            if 1 <= tv < eff_horizon:
                tau_set.add(tv)
        if eff_horizon <= 15:
            tau_set.add(1)
        if any(rc.u0_active and rc.rem_dwell == 0 for rc in ctrl_list):
            for short_tau in (1, 2, 3):
                if short_tau < eff_horizon:
                    tau_set.add(short_tau)
        for rc in ctrl_list:
            if 1 <= rc.rem_dwell < eff_horizon:
                tau_set.add(rc.rem_dwell)
            if rc.rem_max is not None and 1 <= rc.rem_max < eff_horizon:
                tau_set.add(rc.rem_max)
            if 1 <= rc.spec.min_active_dwell < eff_horizon:
                tau_set.add(rc.spec.min_active_dwell)
            if (
                rc.spec.max_active_duration is not None
                and 1 <= rc.spec.max_active_duration < eff_horizon
            ):
                tau_set.add(rc.spec.max_active_duration)
        tau_grid = sorted(tau_set)

        shutoff_cands: list[_ScheduleCandidate] = []
        for band in (active_pool[:2], active_pool[2:4]):
            for tau in tau_grid:
                for u_act in band:
                    sc = _make_sched(u_act, delay=0, active_dur=tau)
                    if sc is not None:
                        shutoff_cands.append(sc)

        # Immediate-start (d = 0) cycling / re-actuating pulse schedules:
        # [u_act for tau -> coast/idle for rest -> u_act for tau -> ...]
        # Covers both high-duty cycling (tight bounds) and low-duty steady-state cycling.
        cycling_cands: list[_ScheduleCandidate] = []
        cycling_meta: dict[
            tuple[tuple[int, tuple[tuple[str, float], ...]], ...],
            tuple[dict[str, float], int, int],
        ] = {}
        alt_cands: list[_ScheduleCandidate] = []
        if eff_horizon >= 4 and active_pool:
            tau_base = max(2, min_dw_all, mode_floor)
            rest_base = max(2, min_rest_all, mode_floor)
            cyc_pairs: list[tuple[int, int]] = []
            for tv, rv in (
                (tau_base, rest_base),
                (tau_base, 2 * rest_base),
                (tau_base, 3 * rest_base),
                (tau_base, 4 * rest_base),
                (tau_base, max(5 * rest_base, eff_horizon // 3)),
                (tau_base, max(2 * rest_base, eff_horizon // 6)),
                (tau_base, max(rest_base + 2, 4)),
                (max(tau_base + 1, 3), max(rest_base + 2, 5)),
                (min(max(tau_base + 2, 4), max(tau_base, eff_horizon // 4)), max(rest_base + 2, 4)),
            ):
                if (
                    1 <= tv < eff_horizon
                    and 1 <= rv < eff_horizon
                    and tv + rv < eff_horizon
                    and (tv, rv) not in cyc_pairs
                ):
                    cyc_pairs.append((tv, rv))

            for band in (active_pool[:2], active_pool[2:4]):
                for tv, rv in cyc_pairs:
                    for u_act in band:
                        sc = _build_cycling_schedule(
                            u_act,
                            None,
                            tv,
                            rv,
                            ctrl_list,
                            ctrl_map,
                            eff_horizon,
                            base_traj,
                            base_mask,
                            reg,
                            binary,
                            derived_controls,
                            mutex_groups,
                            max_active,
                            feasible_fn,
                            rem_mode_dwell,
                            min_mode_dwell,
                            mode_fn,
                            cur_mode,
                        )
                        if sc is not None:
                            cycling_cands.append(sc)
                            cycling_meta.setdefault(_schedule_key(sc), (u_act, tv, rv))

            # Complementary alternating pulses [u_a -> u_b -> u_a -> ...] when multi-actuator
            # constraints (e.g. max_active / mutex) split demand across disjoint actuator subsets.
            if len(ctrl_list) >= 2 and len(active_pool) >= 1:
                alt_base = max(2, min_dw_all, min_rest_all, mode_floor)
                alt_durs: list[int] = []
                for dv in (
                    max(alt_base, 3),
                    min(max(alt_base + 3, 5), max(alt_base, eff_horizon // 3)),
                ):
                    if 1 <= dv < eff_horizon and 2 * dv <= eff_horizon and dv not in alt_durs:
                        alt_durs.append(dv)
                act_sets = [
                    {rc.name for rc in ctrl_list if _is_active(u[rc.name], rc.spec)}
                    for u in active_pool
                ]
                for idx_a in range(min(4, len(active_pool))):
                    u_a = active_pool[idx_a]
                    set_a = act_sets[idx_a]
                    # Build sensitivity-ranked disjoint complement from controls that linear
                    # proposal wants active (falling back to ranked_names if none).
                    comp = {rc.name: rc.spec.idle_value for rc in ctrl_list}
                    added = 0
                    cap_c = max_active if max_active is not None else len(ctrl_list)
                    pref_names = [
                        n
                        for n in ranked_names
                        if n not in set_a and _is_active(lin_proposal[n], ctrl_map[n].spec)
                    ]
                    cand_names = (
                        pref_names if pref_names else [n for n in ranked_names if n not in set_a]
                    )
                    for name in cand_names:
                        rc = ctrl_map[name]
                        act_vals = [v for v in rc.values if _is_active(v, rc.spec)]
                        if not act_vals:
                            continue
                        comp[name] = act_vals[-1]
                        full_c = _merge_derived(comp, derived_controls, reg, binary)
                        if _check_instant_feasible(
                            comp, full_c, ctrl_map, mutex_groups, max_active, feasible_fn
                        ):
                            added += 1
                            if added >= cap_c:
                                break
                        else:
                            comp[name] = rc.spec.idle_value
                    u_b: dict[str, float] | None = comp if added > 0 else None
                    if u_b is None:
                        for idx_b, cand_b in enumerate(active_pool):
                            if idx_b != idx_a and set_a.isdisjoint(act_sets[idx_b]):
                                u_b = cand_b
                                break
                    if u_b is not None:
                        for d_alt in alt_durs:
                            for idl, mcyc in ((0, None), (d_alt, None), (0, 1)):
                                sc = _build_cycling_schedule(
                                    u_a,
                                    u_b,
                                    d_alt,
                                    d_alt,
                                    ctrl_list,
                                    ctrl_map,
                                    eff_horizon,
                                    base_traj,
                                    base_mask,
                                    reg,
                                    binary,
                                    derived_controls,
                                    mutex_groups,
                                    max_active,
                                    feasible_fn,
                                    rem_mode_dwell,
                                    min_mode_dwell,
                                    mode_fn,
                                    cur_mode,
                                    idle_steps=idl,
                                    max_cycles=mcyc,
                                )
                                if sc is not None:
                                    alt_cands.append(sc)

        # Deduplicate Stage 2a buckets against already-seen schedules and split s2a_cap
        # cleanly across early shutoff, multi-duty cycling, and alternating pulses.
        staged_keys = set(seen_sched_keys)

        def _dedup_bucket(raw: Sequence[_ScheduleCandidate]) -> list[_ScheduleCandidate]:
            out: list[_ScheduleCandidate] = []
            for c in raw:
                k = _schedule_key(c)
                if k not in staged_keys:
                    staged_keys.add(k)
                    out.append(c)
            return out

        shut_uniq = _dedup_bucket(shutoff_cands)
        cyc_uniq = _dedup_bucket(cycling_cands)
        alt_uniq = _dedup_bucket(alt_cands)

        alt_take = min(len(alt_uniq), max(2, s2a_cap // 6)) if (alt_uniq and s2a_cap > 0) else 0
        rem_2a = max(0, s2a_cap - alt_take)
        cyc_take = (
            min(len(cyc_uniq), max(1, (rem_2a * 40) // 100)) if (cyc_uniq and rem_2a > 0) else 0
        )
        shut_take = min(len(shut_uniq), max(0, rem_2a - cyc_take))
        # Roll any unused Stage 2a share into remaining non-empty buckets
        spare_2a = max(0, s2a_cap - (shut_take + cyc_take + alt_take))
        if spare_2a > 0:
            add_shut = min(spare_2a, len(shut_uniq) - shut_take)
            shut_take += add_shut
            spare_2a -= add_shut
        if spare_2a > 0:
            add_cyc = min(spare_2a, len(cyc_uniq) - cyc_take)
            cyc_take += add_cyc
            spare_2a -= add_cyc
        if spare_2a > 0:
            add_alt = min(spare_2a, len(alt_uniq) - alt_take)
            alt_take += add_alt

        early_cands = shut_uniq[:shut_take] + cyc_uniq[:cyc_take] + alt_uniq[:alt_take]
        early_overflow = shut_uniq[shut_take:] + cyc_uniq[cyc_take:] + alt_uniq[alt_take:]
        s2a_results = _eval_candidates_from_t0(early_cands, limit=s2a_cap)

        # Top Stage 2a cycling specs (u_act, tv, rv) for phase-shifted delayed cycling in Stage 2b.
        # Also evaluate a 2-cycle immediate variant when the unbounded d=0 cycle ran >=3 pulses
        # so delayed cycling cannot win solely by truncating the final cycle off the horizon end.
        top_delayed_cycles: list[tuple[dict[str, float], int, int]] = []
        finite_cycle_cands: list[_ScheduleCandidate] = []
        for res in sorted(s2a_results, key=_result_sort_key):
            meta = cycling_meta.get(_schedule_key(res.candidate))
            if meta is not None and meta not in top_delayed_cycles:
                top_delayed_cycles.append(meta)
                cyc_u, cyc_tv, cyc_rv = meta
                n_act_ph = sum(
                    1
                    for ph in res.candidate.phases
                    if any(_is_active(ph.controls[rc.name], rc.spec) for rc in ctrl_list)
                )
                if n_act_ph >= 3:
                    sc2 = _build_cycling_schedule(
                        cyc_u,
                        None,
                        cyc_tv,
                        cyc_rv,
                        ctrl_list,
                        ctrl_map,
                        eff_horizon,
                        base_traj,
                        base_mask,
                        reg,
                        binary,
                        derived_controls,
                        mutex_groups,
                        max_active,
                        feasible_fn,
                        rem_mode_dwell,
                        min_mode_dwell,
                        mode_fn,
                        cur_mode,
                        max_cycles=2,
                    )
                    if sc2 is not None:
                        finite_cycle_cands.append(sc2)
                if len(top_delayed_cycles) >= 2:
                    break
        if finite_cycle_cands:
            _eval_candidates_from_t0(finite_cycle_cands, limit=len(finite_cycle_cands))

        # 2b. Delayed start & delayed restart via fork_from_prefix: [wait d -> u_act tau -> coast]
        delay_set: set[int] = set()
        for frac in (0.05, 0.15, 0.3, 0.5, 0.7):
            dv = int(round(frac * eff_horizon))
            if 1 <= dv < eff_horizon:
                delay_set.add(dv)
        if rem_mode_dwell > 0 and rem_mode_dwell < eff_horizon:
            delay_set.add(rem_mode_dwell)
        for rc in ctrl_list:
            for d_cand in (
                rc.c_rem,
                rc.rem_cool,
                rc.rem_dwell + rc.spec.coast_steps + rc.spec.min_inactive_cooldown,
            ):
                if 1 <= d_cand < eff_horizon:
                    delay_set.add(d_cand)
        delay_grid = sorted(delay_set)

        # Build shared prefix wait modes ("idle" and optionally "current" if active/mode-locked)
        wait_modes: list[str] = ["idle"]
        if any(rc.u0_active for rc in ctrl_list) and (
            rem_mode_dwell > 0 or any(rc.rem_dwell > 0 for rc in ctrl_list)
        ):
            wait_modes.append("current")

        for wm_idx, w_mode in enumerate(wait_modes):
            if not delay_grid or not active_pool:
                break
            s2b_rem_total = max(0, max_candidates - candidates_evaluated - polish_reserve)
            if s2b_rem_total <= 0:
                break
            wm_budget = (
                max(1, (s2b_rem_total * 65) // 100)
                if (len(wait_modes) > 1 and wm_idx == 0)
                else s2b_rem_total
            )
            # Build prefix hold trajectory for `w_mode` across 1..max(delay_grid)
            max_d = delay_grid[-1]
            prefix_ref_u = (
                {rc.name: _project_to_domain(rc.spec, rc.u0) for rc in ctrl_list}
                if w_mode == "current"
                else {rc.name: rc.spec.idle_value for rc in ctrl_list}
            )
            prefix_sched = _make_sched(prefix_ref_u, delay=0, active_dur=None)
            if prefix_sched is None:
                continue
            prefix_traj = prefix_sched.traj[:max_d]

            # Build per-delay suffix_taus prioritizing short min_dwell pulses and hold-to-horizon
            suffix_taus_by_d: dict[int, list[int | None]] = {}
            max_tiers = 0
            for d_val in delay_grid:
                rem_h = eff_horizon - d_val
                if rem_h < 1:
                    continue
                staus: list[int | None] = []
                if min_pulse > 0 and 1 <= min_pulse < rem_h:
                    staus.append(min_pulse)
                staus.append(None)
                if min_pulse > 0 and 1 <= 2 * min_pulse < rem_h and 2 * min_pulse not in staus:
                    staus.append(2 * min_pulse)
                for frac in (0.35, 0.65):
                    tv = int(round(frac * rem_h))
                    if 1 <= tv < rem_h and tv not in staus:
                        staus.append(tv)
                suffix_taus_by_d[d_val] = staus
                if len(staus) > max_tiers:
                    max_tiers = len(staus)

            # Select delayed candidates breadth-first across:
            # 1) phase-shifted delayed cycling for the best Stage 2a cycling spec(s)
            #    so immediate cycling (d=0) never beats deferral purely due to multi-pulse
            #    vs single-pulse horizon asymmetry, and
            # 2) delayed single pulses across (band, tau_tier, delay, action).
            cands_by_d: dict[int, list[_ScheduleCandidate]] = {d_val: [] for d_val in delay_grid}
            selected_2b = 0
            for cyc_u, cyc_tv, cyc_rv in top_delayed_cycles[:2]:
                for d_val in delay_grid:
                    if selected_2b >= wm_budget:
                        break
                    sc = _build_cycling_schedule(
                        cyc_u,
                        None,
                        cyc_tv,
                        cyc_rv,
                        ctrl_list,
                        ctrl_map,
                        eff_horizon,
                        base_traj,
                        base_mask,
                        reg,
                        binary,
                        derived_controls,
                        mutex_groups,
                        max_active,
                        feasible_fn,
                        rem_mode_dwell,
                        min_mode_dwell,
                        mode_fn,
                        cur_mode,
                        delay=d_val,
                        wait_mode=w_mode,
                    )
                    if sc is None:
                        continue
                    if not bool(np.all(sc.traj[:d_val] == prefix_traj[:d_val])):
                        continue
                    key = _schedule_key(sc)
                    if key not in seen_sched_keys:
                        seen_sched_keys.add(key)
                        cands_by_d[d_val].append(sc)
                        selected_2b += 1

            for band in (active_pool[:2], active_pool[2:4]):
                if selected_2b >= wm_budget:
                    break
                for tier in range(max_tiers):
                    if selected_2b >= wm_budget:
                        break
                    for d_val in delay_grid:
                        if selected_2b >= wm_budget:
                            break
                        d_staus = suffix_taus_by_d.get(d_val)
                        if d_staus is None or tier >= len(d_staus):
                            continue
                        stau = d_staus[tier]
                        for u_act in band:
                            if selected_2b >= wm_budget:
                                break
                            sc = _make_sched(u_act, delay=d_val, active_dur=stau, wait_mode=w_mode)
                            if sc is None:
                                continue
                            # Verify prefix matches shared prefix_traj exactly
                            if not bool(np.all(sc.traj[:d_val] == prefix_traj[:d_val])):
                                continue
                            key = _schedule_key(sc)
                            if key not in seen_sched_keys:
                                seen_sched_keys.add(key)
                                cands_by_d[d_val].append(sc)
                                selected_2b += 1

            # Shared simulated prefix paths, one per distinct candidate hold mask,
            # simulated once over 1..max_d and forked O(D) at every delay without
            # re-simulating the prefix.
            prefix_cache: dict[bytes, tuple[FloatArray, FloatArray]] = {}

            for d_val in delay_grid:
                d_cands = cands_by_d[d_val]
                if not d_cands:
                    continue

                # Group by hold mask (first-appearance order) so each group shares a prefix
                mask_groups: dict[bytes, list[int]] = {}
                for c_idx, c in enumerate(d_cands):
                    mask_groups.setdefault(c.hold_mask.tobytes(), []).append(c_idx)

                n_dc = len(d_cands)
                full_x = np.empty((n_dc, eff_horizon + 1, d), dtype=np.float64)
                full_e = np.empty((n_dc, eff_horizon + 1, d), dtype=np.float64)
                for m_key, idxs in mask_groups.items():
                    g_mask = d_cands[idxs[0]].hold_mask
                    entry = prefix_cache.get(m_key)
                    if entry is None:
                        # Exact prefix states from one 1-candidate batch of length max_d
                        px_all, pe_all = fs.rollout_batch(
                            base_cursor,
                            g_mask,
                            prefix_traj[None, :, :],
                            compute_epistemic=need_epi,
                            include_sinks=need_sinks,
                        )
                        entry = (px_all[0], pe_all[0])
                        prefix_cache[m_key] = entry
                    prefix_xhat, prefix_epi = entry

                    # Fork O(D) directly from cached prefix at d_val, batch (H - d_val) steps
                    forked = base_cursor._fork_from_prefix(  # pyright: ignore[reportPrivateUsage] - package-internal helper
                        d_val, prefix_xhat, prefix_epi
                    )
                    idx_arr = np.asarray(idxs, dtype=np.int64)
                    suffix_traj = np.stack([d_cands[i].traj[d_val:] for i in idxs], axis=0)
                    sx_paths, se_paths = fs.rollout_batch(
                        forked,
                        g_mask,
                        suffix_traj,
                        compute_epistemic=need_epi,
                        include_sinks=need_sinks,
                    )
                    full_x[idx_arr, : d_val + 1, :] = prefix_xhat[None, : d_val + 1, :]
                    full_x[idx_arr, d_val + 1 :, :] = sx_paths[:, 1:, :]
                    full_e[idx_arr, : d_val + 1, :] = prefix_epi[None, : d_val + 1, :]
                    full_e[idx_arr, d_val + 1 :, :] = se_paths[:, 1:, :]
                candidates_evaluated += n_dc

                res = _score_batch(
                    d_cands,
                    full_x,
                    full_e,
                    state_names,
                    state_slots,
                    lo_arr,
                    hi_arr,
                    w_under,
                    w_over,
                    powers,
                    disc_arr,
                    alea_arr,
                    risk_weights,
                    any_risk,
                    epistemic_weight,
                    epi_weights,
                    hard_min_arr,
                    hard_max_arr,
                    any_hard_bounds,
                )
                evaluated_results.extend(res)

        # 2c. Local timing polish around winning multi-phase schedule
        if evaluated_results:
            best_s2 = min(evaluated_results, key=_result_sort_key)
            phs = best_s2.candidate.phases
            if len(phs) >= 2:
                # Identify primary active phase to polish its duration +-delta
                step_delta = max(1, eff_horizon // 15)
                polish_cands: list[_ScheduleCandidate] = []
                # Check if phase 0 is active (early shutoff) or phase 1 is active (delayed start)
                p0_base = {rc.name: phs[0].controls[rc.name] for rc in ctrl_list}
                p0_act = any(_is_active(p0_base[rc.name], rc.spec) for rc in ctrl_list)
                if p0_act:
                    tau0 = phs[0].duration
                    for delta in (-2 * step_delta, -step_delta, step_delta, 2 * step_delta):
                        t_try = tau0 + delta
                        if 1 <= t_try < eff_horizon:
                            sc = _make_sched(p0_base, delay=0, active_dur=t_try)
                            if sc is not None:
                                polish_cands.append(sc)
                elif len(phs) >= 2:
                    d0 = phs[0].duration
                    p1_base = {rc.name: phs[1].controls[rc.name] for rc in ctrl_list}
                    tau1 = phs[1].duration
                    for delta in (-step_delta, step_delta):
                        d_try = d0 + delta
                        if 1 <= d_try < eff_horizon:
                            sc = _make_sched(p1_base, delay=d_try, active_dur=tau1)
                            if sc is not None:
                                polish_cands.append(sc)
                        t_try = tau1 + delta
                        if 1 <= t_try <= eff_horizon - d0:
                            sc = _make_sched(p1_base, delay=d0, active_dur=t_try)
                            if sc is not None:
                                polish_cands.append(sc)
                if polish_cands:
                    _eval_candidates_from_t0(polish_cands)

        if early_overflow and candidates_evaluated < max_candidates:
            _eval_candidates_from_t0(early_overflow)

    temporal_conflict = False
    if not evaluated_results:
        temporal_conflict = True
        relaxed_ctrls = [
            replace(
                rc,
                spec=replace(rc.spec, min_active_dwell=0, min_inactive_cooldown=0),
                rem_dwell=0,
                rem_cool=0,
            )
            for rc in ctrl_list
        ]
        relaxed_map = {rc.name: rc for rc in relaxed_ctrls}
        fallback_cands: list[_ScheduleCandidate] = []
        u_lin_clamped: dict[str, float] = {}
        for rc in ctrl_list:
            v_l = lin_proposal[rc.name]
            if rc.is_continuous and rc.bounds is not None:
                u_lin_clamped[rc.name] = max(rc.bounds[0], min(rc.bounds[1], v_l))
            else:
                u_lin_clamped[rc.name] = min(rc.values, key=lambda v: abs(v - v_l))
        u0_dom = {rc.name: _project_to_domain(rc.spec, rc.u0) for rc in ctrl_list}
        seed_actions: list[dict[str, float]] = [u_idle_raw, u0_dom, u_lin_clamped]
        seed_actions.extend(stage1_actions)
        for u_seed in seed_actions:
            sc = _build_schedule(
                u_seed,
                relaxed_ctrls,
                relaxed_map,
                eff_horizon,
                d,
                base_traj,
                base_mask,
                reg,
                binary,
                derived_controls,
                mutex_groups,
                max_active,
                feasible_fn,
                0,
                None,
                None,
                delay=0,
                active_dur=None,
                wait_mode="idle",
                min_mode_dwell=0,
            )
            if sc is not None:
                fallback_cands.append(sc)
        if not fallback_cands:
            n_c = len(ctrl_list)
            u_mat_safe_idle = np.empty((eff_horizon, n_c), dtype=np.float64)
            u_mat_safe_u0 = np.empty((eff_horizon, n_c), dtype=np.float64)
            u_mat_idle = np.empty((eff_horizon, n_c), dtype=np.float64)
            u_mat_hold = np.empty((eff_horizon, n_c), dtype=np.float64)
            coast_mask_safe_idle = np.zeros((eff_horizon, n_c), dtype=np.bool_)
            coast_mask_safe_u0 = np.zeros((eff_horizon, n_c), dtype=np.bool_)
            coast_mask_none = np.zeros((eff_horizon, n_c), dtype=np.bool_)
            for ci, rc in enumerate(ctrl_list):
                spec = rc.spec
                u0_dom_val = u0_dom[rc.name]
                u_mat_idle[:, ci] = spec.idle_value
                u_mat_hold[:, ci] = u0_dom_val
                col_i = np.full(eff_horizon, spec.idle_value, dtype=np.float64)
                if rc.c_rem > 0:
                    c_end = min(rc.c_rem, eff_horizon)
                    col_i[:c_end] = spec.coast_value
                    coast_mask_safe_idle[:c_end, ci] = True
                elif rc.u0_active and spec.coast_steps > 0:
                    c_end = min(spec.coast_steps, eff_horizon)
                    col_i[:c_end] = spec.coast_value
                    coast_mask_safe_idle[:c_end, ci] = True
                u_mat_safe_idle[:, ci] = col_i
                col_c = np.full(eff_horizon, spec.idle_value, dtype=np.float64)
                if rc.c_rem > 0:
                    c_end = min(rc.c_rem, eff_horizon)
                    col_c[:c_end] = spec.coast_value
                    coast_mask_safe_u0[:c_end, ci] = True
                elif rc.u0_active:
                    dur = eff_horizon if rc.rem_max is None else min(rc.rem_max, eff_horizon)
                    if dur > 0:
                        col_c[:dur] = u0_dom_val
                    if dur < eff_horizon and spec.coast_steps > 0:
                        c_end = min(dur + spec.coast_steps, eff_horizon)
                        col_c[dur:c_end] = spec.coast_value
                        coast_mask_safe_u0[dur:c_end, ci] = True
                else:
                    col_c[:] = u0_dom_val
                u_mat_safe_u0[:, ci] = col_c
            for u_mat_fb, cm_fb in (
                (u_mat_safe_idle, coast_mask_safe_idle),
                (u_mat_safe_u0, coast_mask_safe_u0),
                (u_mat_idle, coast_mask_none),
                (u_mat_hold, coast_mask_none),
            ):
                fallback_cands.append(
                    _build_unconstrained_candidate(
                        u_mat_fb,
                        ctrl_list,
                        eff_horizon,
                        base_traj,
                        base_mask,
                        reg,
                        binary,
                        derived_controls,
                        coast_mask=cm_fb,
                    )
                )
        raw_fb_results = _eval_candidates_from_t0(fallback_cands)
        evaluated_results = [
            _EvalResult(
                candidate=r.candidate,
                cost=CostBreakdown(
                    total=r.cost.total,
                    tracking=r.cost.tracking,
                    effort=r.cost.effort,
                    switching=r.cost.switching,
                    risk=r.cost.risk,
                    exploration=r.cost.exploration,
                    constraint_violation=r.cost.constraint_violation
                    + _temporal_conflict_violation(
                        r.candidate,
                        ctrl_list,
                        ctrl_map,
                        mutex_groups,
                        max_active,
                        feasible_fn,
                        rem_mode_dwell,
                        min_mode_dwell,
                        mode_fn,
                        cur_mode,
                    ),
                ),
                feasible=False,
                violated_bounds=r.violated_bounds,
                touched_bounds=r.touched_bounds,
            )
            for r in raw_fb_results
        ]

    winner = min(evaluated_results, key=_result_sort_key)

    # Assemble binding_constraints deterministically
    binding: list[str] = []

    def _add_binding(tag: str) -> None:
        if tag not in binding:
            binding.append(tag)

    if temporal_conflict:
        _add_binding("actuator:temporal_conflict")

    # Hard state bounds: violated (if infeasible), touched, or prevented cheaper infeasible plan
    for tag in winner.violated_bounds:
        _add_binding(tag)
    for tag in winner.touched_bounds:
        _add_binding(tag)
    if winner.feasible:
        uncon_best = min(evaluated_results, key=lambda r: r.cost.total)
        if not uncon_best.feasible and uncon_best.cost.total + _TIE_EPS < winner.cost.total:
            for tag in uncon_best.violated_bounds:
                _add_binding(tag)

    # Active actuator temporal constraints
    for rc in ctrl_list:
        if rc.c_rem > 0:
            _add_binding(f"control:{rc.name}:coast_remaining")
        if rc.u0_active and rc.rem_dwell > 0:
            _add_binding(f"control:{rc.name}:min_active_dwell")
        if (not rc.u0_active) and rc.rem_cool > 0:
            _add_binding(f"control:{rc.name}:min_inactive_cooldown")
        if rc.rem_max is not None and rc.u0_active and rc.rem_max < eff_horizon:
            _add_binding(f"control:{rc.name}:max_active_duration")
    if rem_mode_dwell > 0 or (temporal_conflict and min_mode_dwell > 0 and mode_fn is not None):
        _add_binding("mode:min_mode_dwell")

    # Build ready-to-query Rollout cursor for the winning schedule
    win_hold: dict[str, fs.HoldValue] = {}
    win_traj = winner.candidate.traj
    win_mask = winner.candidate.hold_mask
    for ch_name, slot in reg.items():
        if win_mask[slot]:
            col = win_traj[:, slot]
            if bool(np.all(col == col[0])):
                win_hold[ch_name] = float(col[0])
            else:
                win_hold[ch_name] = [float(v) for v in col]
    win_rollout = model.rollout(win_hold, include_disturbance=include_disturbance)

    action = dict(winner.candidate.phases[0].controls)
    return Plan(
        action=action,
        schedule=winner.candidate.phases,
        rollout=win_rollout,
        cost=winner.cost,
        feasible=winner.feasible,
        binding_constraints=tuple(binding),
        horizon=eff_horizon,
        candidates_evaluated=candidates_evaluated,
    )


__all__ = [
    "ActuatorHistory",
    "ControlSpec",
    "CostBreakdown",
    "Phase",
    "Plan",
    "StateObjective",
    "plan_control",
]
