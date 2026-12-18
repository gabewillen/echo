"""Domain-agnostic constrained receding-horizon predictive control for ECHO.

Scores single-step or multi-phase piecewise-constant actuator schedules
directly against ECHO's learned coupled nonlinear dynamics (:class:`echo.fusion.Rollout`),
local analytical linearization (:class:`echo.fusion.LinearDynamics`), online
aleatoric/epistemic uncertainty, and inferred latent disturbances.

Planning is schema-agnostic, read-only and deterministic. Optional control
products are registered separately before learning starts.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence, Sized
from dataclasses import dataclass, field, replace
from decimal import MAX_EMAX, MIN_EMIN, ROUND_HALF_EVEN, Context, Decimal, localcontext
from types import MappingProxyType
from typing import TYPE_CHECKING, cast

import numpy as np
import numpy.typing as npt

from echo import _telemetry as telemetry
from echo import fusion as fs
from echo._fusion_config import MIN_DAMP
from echo._numeric import (
    F64_MAX,
    F64_TINY,
    checked_bool,
    checked_items,
    checked_length,
    checked_real,
    exponential_tail,
    knot_interp,
    linear_value,
    midpoint,
    require_mapping,
    scaled_delta,
    segment_value,
)
from echo.ensemble import ROLE_SINK

if TYPE_CHECKING:
    from echo.coupled import CoupledForecaster

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]

_TIE_EPS = 1e-12
_BOUND_TOUCH_EPS = 1e-6
_FIRST_FORECAST_STEP = 1
_MIN_POST_WAIT_STEPS = 4
_POST_COAST_STEPS = 2
_SETTLING_HORIZON_INDEX = 2
_MAX_PLANNING_HORIZON_INDEX = 3
_DEFAULT_HORIZON_FLOOR = 10
_MIN_STAGE_ONE_CANDIDATES = 16
_COORDINATE_ROUNDS = 2
_CONTINUOUS_HALF_WIDTHS = (0.25, 0.06)
_MIN_POLISH_BUDGET = 16
_MAX_POLISH_CANDIDATES = 4
_MAX_ALTERNATING_STARTS = 4
_MIN_ALTERNATING_CANDIDATES = 2

# Candidate pulse durations in observation steps.
_MIN_PULSE_STEPS = 2
_SHORT_PULSE_STEPS = 3
_MEDIUM_PULSE_STEPS = 4
_LONG_PULSE_STEPS = 5
_PROPOSAL_HORIZON = 30  # maximum steps of linearized response used to propose an action
_COST_DIGITS = 34  # decimal128 precision for exceptional intermediate products
# localcontext copies this template. Specify every field so host defaults
# cannot change plan feasibility, even when set before Echo is imported.
_COST_CONTEXT = Context(
    prec=_COST_DIGITS,
    rounding=ROUND_HALF_EVEN,
    Emin=MIN_EMIN,
    Emax=MAX_EMAX,
    capitals=1,
    clamp=0,
    flags=[],
    traps=[],
)
_NORMAL_DISCOUNT_RATIO = 1.0 / math.sqrt(F64_TINY)
"""Larger uncertainty ratios give subnormal or smaller float64 discounts."""


def _plan_items[T](*, value: Iterable[T], field: str, limit: int | None = None) -> Iterator[T]:
    """Bound snapshots before iteration, even before a model has been selected."""
    if limit is None:
        limit = fs._row_limit(d=1) - 1  # pyright: ignore[reportPrivateUsage] - largest cursor
    sized = isinstance(value, Sized)
    count = checked_length(value=value, field=field, limit=limit) if sized else limit
    return checked_items(value=value, field=field, count=count, exact=sized)


def _plan_value(*, value: object, field: str, binary: bool | None) -> float:
    """Use the cursor domain when a hold belongs to a known channel."""
    if binary is None:
        return checked_real(value=value, field=field)
    return fs._checked_hold(value=value, binary=binary)  # pyright: ignore[reportPrivateUsage] - shared cursor domain


def _as_float_sequence(
    raw: object, what: str, *, limit: int | None = None, binary: bool | None = None
) -> tuple[float, ...] | None:
    """Return ``raw`` as a tuple of floats when it is a 1-D sequence or array, else ``None``.

    Accepts any non-string :class:`~collections.abc.Sequence` and 1-D :class:`numpy.ndarray`;
    0-d arrays are scalars (``None``); arrays with ``ndim > 1`` raise ``ValueError``.
    """
    if isinstance(raw, np.ndarray):
        arr = cast("npt.NDArray[np.generic]", raw)
        if arr.ndim == 0:
            return None
        if arr.ndim != 1:
            raise ValueError(f"{what} array must be 1-D")
    elif not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        return None
    items = _plan_items(value=cast("Iterable[object]", raw), field=what, limit=limit)
    return tuple(_plan_value(value=v, field=what, binary=binary) for v in items)


def _product(left: float, right: float) -> float:
    value = checked_real(value=left, field="control product") * checked_real(
        value=right, field="control product"
    )
    if not math.isfinite(value):
        raise ValueError("control product must be finite")
    return value


_Operand = float | tuple[float, ...] | Callable[[int], int | float]


def _operand(
    value: fs.HoldValue | None,
    *,
    field: str = "control product",
    limit: int | None = None,
    binary: bool | None = None,
) -> _Operand:
    if value is None:
        raise ValueError(f"{field} requires a value")
    if callable(value):
        return value
    path = _as_float_sequence(raw=value, what=field, limit=limit, binary=binary)
    if path is None:
        return _plan_value(value=value, field=field, binary=binary)
    if not path:
        raise ValueError(f"{field} sequence must be non-empty")
    return path


def _product_hold(left: _Operand, right: _Operand) -> fs.HoldValue:
    """Match rollout's 1-based indexing and hold the last item of a short path."""

    def at(value: _Operand, k: int) -> float:
        if callable(value):
            return value(k)
        if isinstance(value, tuple):
            return value[min(k, len(value)) - 1]
        return value

    def evaluate(k: int) -> float:
        return _product(left=at(value=left, k=k), right=at(value=right, k=k))

    if callable(left) or callable(right):
        return evaluate
    if isinstance(left, tuple) or isinstance(right, tuple):
        n = max(
            len(left) if isinstance(left, tuple) else 1,
            len(right) if isinstance(right, tuple) else 1,
        )
        return tuple(evaluate(k=k) for k in range(_FIRST_FORECAST_STEP, n + 1))
    return _product(left=left, right=right)


class ControlProducts:
    """Explicit pairwise interactions between registered control channels.

    Each configured pair consumes one additional control slot. Register once
    before collecting observations, expand each report and intervention, and
    pass ``derive`` as the planner's ``derived_controls`` callback. Only the
    original controls are decision variables. The helper keeps no live data.
    Pairs, reports, holds and commands must be mappings or raise ``TypeError``.
    Only explicit entries count. Missing factors raise ``KeyError`` for
    commands and holds and leave a report's product unobserved.
    """

    @telemetry.measured(operation="products.init")
    def __init__(self, pairs: Mapping[str, tuple[str, str]]) -> None:
        require_mapping(value=pairs, field="pairs")
        self._pairs = dict(pairs)
        seen: set[frozenset[str]] = set()
        for name, pair in self._pairs.items():
            if type(pair) is not tuple or len(pair) != 2:
                raise ValueError("each control product requires a pair of names")
            left, right = pair
            if any(type(key) is not str or not key for key in (name, left, right)):
                raise ValueError("control product names must be non-empty strings")
            if left == right or left in self._pairs or right in self._pairs:
                raise ValueError("control products require two distinct original controls")
            factors = frozenset(pair)
            if factors in seen:
                raise ValueError(f"duplicate control product for {left!r} and {right!r}")
            seen.add(factors)

    def _check_outputs(self, values: Mapping[str, object]) -> None:
        for name in self._pairs:
            if name in values:
                raise ValueError(f"control product {name!r} already exists")

    def _snapshot[T](self, *, values: Mapping[str, T], field: str) -> dict[str, T]:
        """Keep missing-key defaults out of collision checks and factor lookups."""
        require_mapping(value=values, field=field)
        inputs = dict(values)
        self._check_outputs(values=inputs)
        return inputs

    @telemetry.measured(operation="products.register")
    def register(self, model: CoupledForecaster) -> None:
        """Register all products atomically as binary or real control channels."""
        roles = model.channel_roles
        self._check_outputs(roles)
        for pair in self._pairs.values():
            for source in pair:
                if roles[source] != "control":
                    raise ValueError(f"{source!r} must have the control role")
        limit = model.base.max_capacity
        if limit is not None and len(roles) + len(self._pairs) > limit:
            raise ValueError("capacity exhausted by control products")
        channels = [
            (
                name,
                "binary" if all(model.base.binary[model.registry[k]] for k in pair) else "real",
                "control",
            )
            for name, pair in self._pairs.items()
        ]
        model._register_batch(channels=channels)  # pyright: ignore[reportPrivateUsage]

    @telemetry.measured(operation="products.observations")
    def observations(self, row: Mapping[str, float | None]) -> dict[str, float | None]:
        """Expand one report. A missing operand leaves its product unobserved."""
        result = self._snapshot(values=row, field="row")
        for name, (left, right) in self._pairs.items():
            a, b = result.get(left), result.get(right)
            result[name] = None if a is None or b is None else _product(left=a, right=b)
        return result

    @telemetry.measured(operation="products.derive")
    def derive(self, controls: Mapping[str, float]) -> dict[str, float]:
        """Return only product channels for one complete candidate action."""
        inputs = self._snapshot(values=controls, field="controls")
        return {
            name: _product(left=inputs[left], right=inputs[right])
            for name, (left, right) in self._pairs.items()
        }

    @telemetry.measured(operation="products.hold")
    def hold(self, values: Mapping[str, fs.HoldValue]) -> dict[str, fs.HoldValue]:
        """Snapshot all sequences and expand a complete intervention.

        Callables are retained without evaluation and must be pure functions of step.
        """
        result = self._snapshot(values=values, field="values")
        inputs = {name: _operand(value=value) for name, value in result.items()}
        result.update(inputs)
        for name, (left, right) in self._pairs.items():
            result[name] = _product_hold(left=inputs[left], right=inputs[right])
        return result


@dataclass(frozen=True, slots=True)
class StateObjective:
    """Tracking, deadband, hard-bound, and risk specification for one state channel.

    - If ``low`` and/or ``high`` is given, the deadband ``[low, high]`` takes
      precedence (zero tracking cost inside the band; excursions below ``low``
      or above ``high`` are penalized).
    - Otherwise, if ``target`` is given (scalar, step sequence, or 1-indexed
      callable ``target(t)``), the solver tracks ``target``.
    - Otherwise, if ``reference_channel`` is given (for example a ``role="sink"``
      schedule channel), the solver tracks the command path held by each
      candidate. An unheld reference uses its forecast across ``1..H``.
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

    @telemetry.measured(operation="state_objective.init")
    def __post_init__(self) -> None:
        for name in ("weight", "power", "risk_weight"):
            object.__setattr__(self, name, checked_real(value=getattr(self, name), field=name))
        for name in ("low", "high", "under_weight", "over_weight", "hard_min", "hard_max"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, checked_real(value=value, field=name))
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
            seq = _as_float_sequence(raw=self.target, what="target")
            if seq is not None:
                if len(seq) == 0:
                    raise ValueError("target sequence must be non-empty")
                for item in seq:
                    if not math.isfinite(item):
                        raise ValueError("target sequence values must be finite")
                # Normalize arrays / sequences to an immutable, hashable float tuple
                object.__setattr__(self, "target", seq)
            else:
                scalar = checked_real(value=self.target, field="target")
                if not math.isfinite(scalar):
                    raise ValueError("target must be finite")
                object.__setattr__(self, "target", scalar)


@dataclass(frozen=True, slots=True)
class ControlSpec:
    """Action domain, effort/switching costs, and temporal constraints for one actuator.

    Construction snapshots ``values`` and ``bounds`` as immutable float tuples.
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

    @telemetry.measured(operation="control_spec.init")
    def __post_init__(self) -> None:
        if self.values is not None and self.bounds is not None:
            raise ValueError("specify at most one of values or bounds")
        for name in (
            "effort_cost",
            "effort_power",
            "switch_cost",
            "coast_value",
            "active_threshold",
            "idle_value",
        ):
            object.__setattr__(self, name, checked_real(value=getattr(self, name), field=name))
        if self.values is not None:
            items = _plan_items(value=self.values, field="values")
            values = tuple(checked_real(value=v, field="values") for v in items)
            if not values:
                raise ValueError("values must be non-empty")
            if not all(math.isfinite(v) for v in values):
                raise ValueError("values must be finite")
            object.__setattr__(self, "values", values)
        if self.bounds is not None:
            endpoints = _plan_items(value=self.bounds, field="bounds")
            lo, hi = (checked_real(value=v, field="bounds") for v in endpoints)
            if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
                raise ValueError("bounds must be a finite (low, high) pair with low <= high")
            object.__setattr__(self, "bounds", (lo, hi))
        if not math.isfinite(self.effort_cost) or self.effort_cost < 0.0:
            raise ValueError("effort_cost must be finite and non-negative")
        if not math.isfinite(self.effort_power) or self.effort_power <= 0.0:
            raise ValueError("effort_power must be finite and positive")
        if not math.isfinite(self.switch_cost) or self.switch_cost < 0.0:
            raise ValueError("switch_cost must be finite and non-negative")
        for name in ("min_active_dwell", "min_inactive_cooldown", "coast_steps"):
            object.__setattr__(self, name, fs.checked_steps(value=getattr(self, name), field=name))
        if self.max_active_duration is not None:
            duration = fs.checked_steps(value=self.max_active_duration, field="max_active_duration")
            if not duration:
                raise ValueError("max_active_duration must be a positive integer")
            object.__setattr__(self, "max_active_duration", duration)
        if (
            self.max_active_duration is not None
            and self.min_active_dwell > self.max_active_duration
        ):
            raise ValueError("min_active_dwell cannot exceed max_active_duration")
        if not math.isfinite(self.coast_value):
            raise ValueError("coast_value must be finite")
        if not math.isfinite(self.active_threshold) or self.active_threshold < 0.0:
            raise ValueError("active_threshold must be finite and non-negative")
        if not math.isfinite(self.idle_value):
            raise ValueError("idle_value must be finite")
        if not _spec_in_domain(spec=self, value=self.idle_value):
            raise ValueError("idle_value must lie inside the declared values/bounds domain")
        if self.coast_steps > 0 and not _spec_in_domain(spec=self, value=self.coast_value):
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


def _nearest(*, values: Sequence[float], target: float, prefer_lower: bool = False) -> float:
    """Keep the tie rule for ordinary inputs, including unsorted command lists."""
    if prefer_lower:
        best = min(values, key=lambda v: (abs(v - target), v))
    else:
        best = min(values, key=lambda v: abs(v - target))
    if math.isfinite(best - target):
        return best
    # Every distance overflowed. The target lies beyond all available commands.
    return max(values) if target > 0.0 else min(values)


def _project_to_domain(spec: ControlSpec, value: float) -> float:
    """Project ``value`` onto ``spec``'s declared ``values``/``bounds`` domain."""
    fv = float(value)
    if spec.values is not None:
        return _nearest(values=spec.values, target=fv, prefer_lower=True)
    if spec.bounds is not None:
        lo, hi = float(spec.bounds[0]), float(spec.bounds[1])
        return max(lo, min(hi, fv))
    return fv


@dataclass(frozen=True, slots=True)
class ActuatorHistory:
    """Snapshot current commands and elapsed or remaining step counts.

    Each instance owns read-only copies of its mappings. Non-mapping
    commands or per-channel counts raise ``TypeError``. Construct a new
    history after each actuation to update dwell, cooldown, mode or coast.
    """

    current: Mapping[str, float] = field(default_factory=dict[str, float])
    dwell_steps: Mapping[str, int] = field(default_factory=dict[str, int])
    mode_dwell_steps: int = 0
    coast_remaining: Mapping[str, int] = field(default_factory=dict[str, int])

    @telemetry.measured(operation="actuator_history.init")
    def __post_init__(self) -> None:
        require_mapping(value=self.current, field="current")
        require_mapping(value=self.dwell_steps, field="dwell_steps")
        require_mapping(value=self.coast_remaining, field="coast_remaining")
        current: dict[str, float] = {}
        for k, v in self.current.items():
            current[k] = checked_real(value=v, field="current")
            if not math.isfinite(current[k]):
                raise ValueError(f"current[{k!r}] must be finite")
        object.__setattr__(self, "current", MappingProxyType(current))
        mode = fs.checked_steps(value=self.mode_dwell_steps, field="mode_dwell_steps")
        object.__setattr__(self, "mode_dwell_steps", mode)
        for name, counts in (
            ("dwell_steps", self.dwell_steps),
            ("coast_remaining", self.coast_remaining),
        ):
            steps = {
                k: fs.checked_steps(value=v, field=f"{name}[{k!r}]") for k, v in counts.items()
            }
            object.__setattr__(self, name, MappingProxyType(steps))


@dataclass(frozen=True, slots=True)
class Phase:
    """One phase of positive integer duration. The caller owns the controls dictionary."""

    duration: int
    controls: dict[str, float]

    @telemetry.measured(operation="phase.init")
    def __post_init__(self) -> None:
        duration = fs.checked_steps(value=self.duration, field="duration")
        if not duration:
            raise ValueError("duration must be a positive integer")
        object.__setattr__(self, "duration", duration)
        if not isinstance(cast(object, self.controls), dict):
            raise TypeError("controls must be a dictionary")
        for name, raw in self.controls.items():
            if not isinstance(cast(object, name), str) or not name:
                raise ValueError("control names must be nonempty strings")
            value = checked_real(value=raw, field=f"controls[{name!r}]")
            if not math.isfinite(value):
                raise ValueError(f"controls[{name!r}] must be finite")
        object.__setattr__(self, "controls", dict(self.controls))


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

    def __post_init__(self) -> None:
        for name in (
            "total",
            "tracking",
            "effort",
            "switching",
            "risk",
            "exploration",
            "constraint_violation",
        ):
            value = checked_real(value=getattr(self, name), field=name, allow_bool=False)
            if math.isnan(value):
                raise ValueError(f"{name} must not be NaN")
            object.__setattr__(self, name, value)
        if self.constraint_violation < 0:
            raise ValueError("constraint_violation must be nonnegative")


@dataclass(frozen=True, slots=True)
class Plan:
    """Result of :func:`plan_control` for one observation snapshot.

    At construction, the schedule has at least one phase, spans ``horizon``
    steps, and starts with ``action``. At least one candidate was evaluated.
    ``action`` and each phase's controls are independent caller-owned dictionaries.
    Editing one leaves other dictionaries, the cost and rollout unchanged. The cursor
    borrows the model and becomes stale on its next observation or schema change.
    Only use ``action`` when ``feasible`` is true. Otherwise inspect
    ``binding_constraints`` and ``cost.constraint_violation``.
    """

    action: dict[str, float]
    schedule: tuple[Phase, ...]
    rollout: fs.Rollout
    cost: CostBreakdown
    feasible: bool
    binding_constraints: tuple[str, ...]
    horizon: int
    candidates_evaluated: int

    def __post_init__(self) -> None:
        feasible = checked_bool(value=self.feasible, field="feasible")
        horizon = fs.checked_steps(value=self.horizon, field="horizon")
        if horizon == 0:
            raise ValueError("horizon must be positive")
        candidates = fs.checked_steps(value=self.candidates_evaluated, field="candidates_evaluated")
        if candidates == 0:
            raise ValueError("candidates_evaluated must be positive")
        if not isinstance(cast(object, self.schedule), tuple):
            raise TypeError("schedule must be a tuple of phases")
        if not self.schedule or any(
            not isinstance(cast(object, phase), Phase) for phase in self.schedule
        ):
            raise ValueError("schedule must contain phases")
        if sum(phase.duration for phase in self.schedule) != horizon:
            raise ValueError("schedule durations must sum to horizon")
        if not isinstance(cast(object, self.rollout), fs.Rollout):
            raise TypeError("rollout must be a Rollout")
        if not isinstance(cast(object, self.binding_constraints), tuple) or any(
            not isinstance(cast(object, name), str) or not name for name in self.binding_constraints
        ):
            raise ValueError("binding_constraints must be a tuple of nonempty strings")
        if not isinstance(cast(object, self.cost), CostBreakdown):
            raise TypeError("cost must be a CostBreakdown")
        if feasible != (self.cost.constraint_violation == 0.0):
            raise ValueError("feasible must match constraint_violation")
        if not isinstance(cast(object, self.action), dict):
            raise TypeError("action must be a dictionary")
        for name, raw in self.action.items():
            if not isinstance(cast(object, name), str) or not name:
                raise ValueError("action names must be nonempty strings")
            value = checked_real(value=raw, field=f"action[{name!r}]")
            if not math.isfinite(value):
                raise ValueError(f"action[{name!r}] must be finite")
        if self.action != self.schedule[0].controls:
            raise ValueError("action must match the first schedule phase")
        object.__setattr__(self, "feasible", feasible)
        object.__setattr__(self, "horizon", horizon)
        object.__setattr__(self, "candidates_evaluated", candidates)
        object.__setattr__(self, "action", dict(self.action))
        object.__setattr__(
            self,
            "schedule",
            tuple(
                Phase(duration=phase.duration, controls=phase.controls) for phase in self.schedule
            ),
        )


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
    doubled_span: bool  # full width is twice span when the difference exceeds float64
    u0: float
    has_current: bool  # False when u0 is only the optimizer's idle starting point.
    u0_active: bool
    projected_current: float
    dwell: int
    c_rem: int
    rem_dwell: int
    rem_cool: int
    rem_max: int | None

    @property
    def forced_coast_steps(self) -> int:
        """Length of the mandatory coast starting on the first forecast tick."""
        if self.u0_active and self.rem_max == 0:
            return self.spec.coast_steps
        return self.c_rem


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


def _current_commands(
    *,
    history: ActuatorHistory,
    u_current: Mapping[str, float] | None,
    registry: Mapping[str, int],
    roles: Mapping[str, str],
    binary: BoolArray,
) -> dict[str, float]:
    """Validate every supplied actuator, including entries shadowed by newer commands."""
    overrides: Mapping[str, float] = u_current if u_current is not None else {}
    for mapping in (history.dwell_steps, history.coast_remaining, history.current, overrides):
        for name in mapping:
            if name not in registry:
                raise KeyError(name)
            if roles[name] != "control":
                raise ValueError(f"actuator {name!r} must have role='control'")
    current: dict[str, float] = {}
    for commands in (history.current, overrides):
        for name, raw in commands.items():
            value = checked_real(value=raw, field="current")
            if not math.isfinite(value):
                raise ValueError(f"current value for control {name!r} must be finite")
            if binary[registry[name]] and value not in (0.0, 1.0):
                raise ValueError(f"binary control {name!r} current value must be 0 or 1")
            current[name] = value
    return current


def _resolve_controls(
    model: CoupledForecaster,
    controls: Mapping[str, ControlSpec],
    u_current: Mapping[str, float],
    actuator_state: ActuatorHistory,
) -> list[_ResolvedControl]:
    reg = model.registry
    binary = model.base.binary
    st = model.base.state
    fus = model.fusion
    resolved: list[_ResolvedControl] = []
    for name, spec in controls.items():
        if name not in reg:
            raise KeyError(name)
        slot = reg[name]
        is_bin = bool(binary[slot])

        has_current = True
        if name in u_current:
            u0 = u_current[name]
        elif np.isfinite(fus.xhat[slot]):
            u0 = float(fus.xhat[slot])
        elif np.isfinite(st.last[slot]):
            u0 = float(st.last[slot])
        else:
            u0 = float(spec.idle_value)
            has_current = False

        is_cont = False
        values: tuple[float, ...]
        bounds: tuple[float, float] | None = None

        if spec.bounds is not None:
            if is_bin:
                raise ValueError(f"binary control {name!r} cannot use continuous bounds")
            lo, hi = float(spec.bounds[0]), float(spec.bounds[1])
            bounds = (lo, hi)
            is_cont = lo < hi
            values = (lo,) if lo == hi else (lo, midpoint(low=lo, high=hi), hi)
        elif spec.values is not None:
            dedup: list[float] = []
            for raw_v in spec.values:
                fv = float(raw_v)
                if is_bin and fv not in (0.0, 1.0):
                    raise ValueError(f"binary control {name!r} values must be 0 or 1")
                if fv not in dedup:
                    dedup.append(fv)
            values = tuple(dedup)
        else:
            if is_bin:
                values = (0.0, 1.0)
            else:
                lo_obs = float(st.low[slot])
                hi_obs = float(st.high[slot])
                if math.isfinite(lo_obs) and math.isfinite(hi_obs) and hi_obs > lo_obs:
                    bounds = (lo_obs, hi_obs)
                    is_cont = True
                    values = (lo_obs, midpoint(low=lo_obs, high=hi_obs), hi_obs)
                else:
                    v_hi = max(spec.idle_value + 1.0, u0)
                    values = (spec.idle_value, v_hi) if v_hi > spec.idle_value else (0.0, 1.0)

        low, high = min(values), max(values)
        span = high - low
        doubled_span = not math.isfinite(span)
        if doubled_span:
            span = 0.5 * high - 0.5 * low

        if is_bin and spec.coast_value not in (0.0, 1.0):
            raise ValueError(f"binary control {name!r} coast_value must be 0 or 1")
        if is_bin and spec.idle_value not in (0.0, 1.0):
            raise ValueError(f"binary control {name!r} idle_value must be 0 or 1")

        dwell = int(actuator_state.dwell_steps.get(name, 0))
        c_rem = int(actuator_state.coast_remaining.get(name, 0))
        if c_rem > 0 and not _spec_in_domain(spec=spec, value=spec.coast_value):
            raise ValueError(
                f"control {name!r} is coasting but coast_value lies outside its declared domain"
            )
        u0_act = _is_active(val=u0, spec=spec) and c_rem == 0
        projected = _project_to_domain(spec=spec, value=u0)
        if u0_act and not _is_active(val=projected, spec=spec):
            # A hold of the present active command must preserve its activity.
            # An idle-only domain can still supply a relaxed diagnostic plan.
            active = tuple(v for v in values if _is_active(val=v, spec=spec))
            if active:
                projected = _nearest(values=active, target=u0, prefer_lower=True)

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
                doubled_span=doubled_span,
                u0=u0,
                has_current=has_current,
                u0_active=u0_act,
                projected_current=projected,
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
        h_act = max(h_act, max_wait + max(_MIN_POST_WAIT_STEPS, max_coast + _POST_COAST_STEPS))

    # Linearized settling time constant 1 / min_damp over objective states
    lin_pos = {n: i for i, n in enumerate(lin.state_names)}
    damps: list[float] = []
    for name in state_names:
        idx = lin_pos.get(name)
        if idx is not None:
            a_ii = float(lin.A[idx, idx])
            if math.isfinite(a_ii):
                d_i = max(1.0 - a_ii, MIN_DAMP)
                if d_i > 1.0:
                    d_i = 1.0
                damps.append(d_i)
    tau_settle = (
        (1.0 / min(damps))
        if damps
        else (
            float(model.base.horizons[min(_SETTLING_HORIZON_INDEX, len(model.base.horizons) - 1)])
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
    h_floor = max(int(hs[0]), h_act) if len(hs) > 0 else max(_DEFAULT_HORIZON_FLOOR, h_act)
    h_cap_model = int(hs[min(_MAX_PLANNING_HORIZON_INDEX, len(hs) - 1)]) if len(hs) > 0 else 120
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
    exogenous: Mapping[str, _Operand],
    registry: Mapping[str, int],
    binary: BoolArray,
    horizon: int,
    d: int,
) -> tuple[BoolArray, FloatArray]:
    exo_mask = np.zeros(d, dtype=np.bool_)
    exo_traj = np.zeros((horizon, d), dtype=np.float64)
    for name, raw_val in exogenous.items():
        slot = registry[name]
        is_bin = bool(binary[slot])
        exo_mask[slot] = True
        if callable(raw_val):
            for t in range(horizon):
                exo_traj[t, slot] = _plan_value(
                    value=raw_val(t + 1), field="exogenous", binary=is_bin
                )
        elif isinstance(raw_val, tuple):
            count = min(len(raw_val), horizon)
            exo_traj[:count, slot] = raw_val[:count]
            exo_traj[count:, slot] = raw_val[-1]
        else:
            exo_traj[:, slot] = raw_val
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
    knots = [0.0] + [float(h) for h in hs]
    knot_vals: list[float] = []
    valid = True
    for kt in knots:
        pred = model.predict(delta_t=kt, arm="coupled")[ref_name]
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

    # Use the same operation order and exceptional-segment arithmetic as predict().
    fitted = min(horizon, int(knots[-1]))
    times = np.asarray(knots[1:], dtype=np.float64)
    values = np.asarray(knot_vals[1:], dtype=np.float64)
    for step in range(_FIRST_FORECAST_STEP, fitted + 1):
        out[step - 1] = knot_interp(
            delta_t=float(step), knots=times, origin=knot_vals[0], values=values
        )
    for step in range(fitted + 1, horizon + 1):
        pred = model.predict(delta_t=float(step), arm="coupled")[ref_name]
        out[step - 1] = pred if pred is not None and math.isfinite(pred) else knot_vals[-1]
    return out


def _fill_forecast_uncertainty(*, model: CoupledForecaster, j: int, out: FloatArray) -> None:
    """Sample the coupled error curve in a zeroed column before shadow calibration.

    As in error(), each interval needs both adjacent MAEs, even when the
    later one is smaller. Only the final MAE is required beyond the last
    horizon. Read each knot once without computing residuals for other states.
    """
    left = 0
    start: float | None = 0.0
    for hi, knot in enumerate(model.base.horizons):
        right = int(knot)
        end = model._horizon_mae(hi=hi, j=j, arm="coupled")  # pyright: ignore[reportPrivateUsage] - same calibration as error()
        if start is not None and end is not None:
            for step in range(left + 1, min(right, len(out)) + 1):
                out[step - 1] = segment_value(x=step, x0=left, x1=right, y0=start, y1=end)
        if right >= len(out):
            return
        left, start = right, end

    if start is None:
        return
    dispersion = model._channel_dispersion(j=j)  # pyright: ignore[reportPrivateUsage] - same limit as error()
    limit = max(start, dispersion)
    tau = max(float(model.base.state.period[j]), float(left))
    for step in range(left + 1, len(out) + 1):
        out[step - 1] = exponential_tail(
            start=start, limit=limit, elapsed=float(step - left), tau=tau
        )


def _compute_aleatoric_table(
    *,
    model: CoupledForecaster,
    cursor: fs.Rollout,
    state_slots: Sequence[int],
    held: BoolArray,
    horizon: int,
) -> FloatArray:
    """Price each state's rollout curve once for all candidates, zero where unavailable."""
    alea = np.zeros((horizon, len(state_slots)), dtype=np.float64)
    for si, j in enumerate(state_slots):
        if held[j] or model.base.binary[j] or not math.isfinite(model.base.state.last[j]):
            continue
        curve = cursor._shadow_curve(j=j)  # pyright: ignore[reportPrivateUsage] - shared rollout calibration
        if curve is None:
            _fill_forecast_uncertainty(model=model, j=j, out=alea[:, si])
        else:
            for step in range(_FIRST_FORECAST_STEP, horizon + 1):
                alea[step - 1, si] = curve.at(hf=float(step))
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
        fv = checked_real(value=raw_v, field="derived control")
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
        active_cnt = sum(
            1 for name, rc in ctrl_map.items() if _is_active(val=base_u[name], spec=rc.spec)
        )
        if active_cnt > max_active:
            return False
    for group in mutex_groups:
        grp_active = 0
        for name in group:
            if name in ctrl_map:
                if _is_active(val=base_u[name], spec=ctrl_map[name].spec):
                    grp_active += 1
            elif name in full_u and abs(full_u[name]) >= 0.5:
                grp_active += 1
            if grp_active > 1:
                return False
    if check_feasible_fn and feasible_fn is not None:
        return checked_bool(value=feasible_fn(dict(full_u)), field="feasible_fn result")
    return True


def _modes_differ(*, mode: Hashable, previous: Hashable) -> bool:
    """Require definite, complementary answers even for two distinct labels."""
    equal = checked_bool(value=mode == previous, field="mode_fn equality")
    different = checked_bool(value=mode != previous, field="mode_fn inequality")
    if equal == different:
        raise ValueError("mode_fn labels have inconsistent equality and inequality")
    return different


def _command_mode(
    *, mode_fn: Callable[[Mapping[str, float]], Hashable], commands: Mapping[str, float]
) -> Hashable:
    """Validate the returned label without intercepting errors from the callback."""
    mode = mode_fn(dict(commands))
    if np.ma.is_masked(mode):
        raise ValueError("mode_fn returned a masked label")
    try:
        hash(mode)
    except TypeError as exc:
        raise ValueError("mode_fn must return a hashable label") from exc
    if _modes_differ(mode=mode, previous=mode):
        raise ValueError("mode_fn labels must compare equal to themselves")
    return mode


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
        act = _is_active(val=val, spec=rc.spec)
        if rc.c_rem > 0:
            if val != rc.spec.coast_value:
                return False
        elif rc.u0_active:
            if rc.rem_max == 0:
                req_val = rc.spec.coast_value if rc.spec.coast_steps > 0 else rc.spec.idle_value
                if val != req_val:
                    return False
            elif rc.rem_dwell > 0 and not act:
                return False
        elif rc.rem_cool > 0 and act:
            return False
    if rem_mode_dwell > 0 and mode_fn is not None:
        proposed = _command_mode(mode_fn=mode_fn, commands=full_u)
        return not _modes_differ(mode=proposed, previous=cur_mode)
    return True


def _is_forced_coast(
    base_u: Mapping[str, float],
    ctrl_list: Sequence[_ResolvedControl],
    *,
    through: int = _FIRST_FORECAST_STEP,
) -> bool:
    """Check that forced coast covers the interval and every active control in it."""
    any_coasting = False
    for rc in ctrl_list:
        if rc.forced_coast_steps >= through:
            any_coasting = True
        elif _is_active(val=base_u[rc.name], spec=rc.spec):
            return False
    return any_coasting


def _wide_weight(*, weight: float, uncertainty: float, discount_scale: float | None) -> Decimal:
    """Compute a price in the caller's wide context, before rounding the discount."""
    price = Decimal.from_float(weight)
    if discount_scale is not None:
        ratio = Decimal.from_float(uncertainty) / Decimal.from_float(discount_scale)
        price /= Decimal(1) + ratio * ratio
    return price


def _wide_cost(
    *,
    value: float,
    reference: float,
    weight: float,
    power: float = 1.0,
    multiplier: float = 1.0,
    domain: tuple[float, ...] | None = None,
    uncertainty: float = 0.0,
    discount_scale: float | None = None,
) -> float:
    """Retry an exceptional weighted distance before rounding to float64.

    A difference, power or quotient can leave float64 range even when the
    final price fits. Use a private decimal context, independent of caller
    settings. An unrepresentable final price remains infinite for scoring.
    """
    if not weight or not multiplier or value == reference:
        return 0.0
    with localcontext(_COST_CONTEXT):
        distance = abs(Decimal.from_float(value) - Decimal.from_float(reference))
        price = _wide_weight(
            weight=weight, uncertainty=uncertainty, discount_scale=discount_scale
        ) * Decimal.from_float(multiplier)
        if domain is not None:
            width = Decimal.from_float(max(domain)) - Decimal.from_float(min(domain))
            if width:
                price /= width
        return float(price * (distance ** Decimal.from_float(power)))


def _risk_costs(
    *,
    aleatoric: FloatArray,
    epistemic: FloatArray,
    weights: FloatArray,
    discounts: FloatArray,
    discount_scales: FloatArray | None,
) -> FloatArray:
    """Recover exceptional weighted norms from their unrounded factors."""
    sigma = np.hypot(aleatoric[None, :, :], epistemic)
    coefficient = discounts * weights
    terms = np.multiply(coefficient, sigma, out=np.zeros_like(sigma), where=weights > 0.0)
    retry = (weights > 0.0) & (
        (discounts < F64_TINY)
        | (coefficient < F64_TINY)
        | ~np.isfinite(sigma)
        | ((sigma > 0.0) & (sigma < F64_TINY))
    )
    if np.any(retry):
        with localcontext(_COST_CONTEXT):
            for ci, ti, si in np.argwhere(retry):
                uncertainty = float(aleatoric[ti, si])
                price = _wide_weight(
                    weight=float(weights[si]),
                    uncertainty=uncertainty,
                    discount_scale=None if discount_scales is None else float(discount_scales[si]),
                )
                a = Decimal.from_float(uncertainty)
                e = Decimal.from_float(float(epistemic[ci, ti, si]))
                terms[ci, ti, si] = float(price * (a * a + e * e).sqrt())
    return np.sum(terms, axis=(1, 2))


def _exploration_costs(
    *, epistemic: FloatArray, weights: FloatArray, multiplier: float
) -> FloatArray:
    """Retain the signed multiplier through exceptional products and sums."""
    terms = weights * epistemic
    subtotal = np.sum(terms, axis=(1, 2))
    costs = multiplier * subtotal
    lost = (epistemic > 0.0) & (terms < F64_TINY)
    retry = ~np.isfinite(subtotal) | np.any(lost, axis=(1, 2))
    if np.any(retry):
        with localcontext(_COST_CONTEXT):
            factor = Decimal.from_float(multiplier)
            prices = [Decimal.from_float(float(weight)) for weight in weights]
            for ci in np.flatnonzero(retry):
                amount = Decimal(0)
                for row in epistemic[ci]:
                    for price, value in zip(prices, row, strict=True):
                        amount += price * Decimal.from_float(float(value))
                costs[ci] = float(factor * amount)
    return costs


def _phase_effort(value: float, duration: int, spec: ControlSpec) -> float:
    distance = abs(value - spec.idle_value)
    if not distance:
        return 0.0
    coefficient = duration * spec.effort_cost
    try:
        if spec.effort_power == 1.0:
            powered = distance
        elif spec.effort_power == 2.0:
            powered = distance * distance
        else:
            powered = distance**spec.effort_power
    except OverflowError:
        powered = math.inf
    if F64_TINY <= powered <= F64_MAX and math.isfinite(coefficient):
        return coefficient * powered
    return _wide_cost(
        value=value,
        reference=spec.idle_value,
        weight=spec.effort_cost,
        power=spec.effort_power,
        multiplier=duration,
    )


def _switch_cost(*, value: float, previous: float, control: _ResolvedControl) -> float:
    """Price one transition relative to the control's full range."""
    weight = control.spec.switch_cost
    if not control.doubled_span:
        fraction = abs(value - previous) / control.span
        if F64_TINY <= fraction <= F64_MAX:
            return weight * fraction
    return _wide_cost(value=value, reference=previous, weight=weight, domain=control.values)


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
        full_u = _merge_derived(
            base_u=base_u, derived_controls=derived_controls, registry=registry, binary=binary
        )
        for ch_name, ch_val in full_u.items():
            slot = registry[ch_name]
            traj[t_start:t_end, slot] = ch_val
            mask[slot] = True
        phases.append(Phase(duration=dur, controls=full_u))

        for ci, rc in enumerate(ctrl_list):
            cur_v = float(row[ci])
            if rc.spec.effort_cost > 0.0:
                effort += _phase_effort(value=cur_v, duration=dur, spec=rc.spec)
            if cur_v != prev_vals[ci]:
                n_trans += 1
                if rc.spec.switch_cost > 0.0:
                    switching += _switch_cost(value=cur_v, previous=prev_vals[ci], control=rc)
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
    mixed_conflicts: BoolArray | None = None,
) -> float:
    """Deterministic finite positive penalty (``>= 1.0``) counting violated ticks
    for a relaxed fallback schedule when strict actuator constraints conflict."""
    eff_coast_mask = cand.coast_mask if coast_mask is None else coast_mask
    # A mixed fallback scores every phase, including its coast prefix. When
    # every phase is forced, only the structural and temporal penalties apply.
    coast_only = True
    through = 0
    for phase in cand.phases:
        through += phase.duration
        if not _is_forced_coast(base_u=phase.controls, ctrl_list=ctrl_list, through=through):
            coast_only = False
            break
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
        # A held peer can switch inside a phase. Charge each conflicting
        # tick once, even when a phase-wide constraint also fails.
        conflicts = (
            int(np.count_nonzero(mixed_conflicts[t_cursor : t_cursor + dur]))
            if mixed_conflicts is not None
            else 0
        )
        if conflicts == dur or not _check_instant_feasible(
            base_u=base_u,
            full_u=full_u,
            ctrl_map=ctrl_map,
            mutex_groups=mutex_groups,
            max_active=max_active,
            feasible_fn=feasible_fn,
            check_feasible_fn=not coast_only,
        ):
            conflicts = dur
        viol_ticks += conflicts
        for ci, rc in enumerate(ctrl_list):
            spec = rc.spec
            val = base_u[rc.name]
            act = _is_active(val=val, spec=spec)
            at_coast = val == spec.coast_value
            for tick in range(t_cursor, t_cursor + dur):
                if coast_rem[ci] > 0:
                    is_coast_tick = True
                elif was_active[ci] and spec.coast_steps > 0 and act:
                    if eff_coast_mask is not None:
                        is_coast_tick = bool(eff_coast_mask[tick, ci])
                    else:
                        max_lim = rc.rem_max if in_init_run[ci] else spec.max_active_duration
                        at_max_limit = max_lim is not None and active_run[ci] >= max_lim
                        is_coast_tick = at_coast and (at_max_limit or val != prev_val[ci])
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
            ph_mode = _command_mode(mode_fn=mode_fn, commands=full_u)
            if t_cursor < rem_mode_dwell and _modes_differ(mode=ph_mode, previous=cur_mode):
                viol_ticks += min(t_cursor + dur, rem_mode_dwell) - t_cursor
            if min_mode_dwell > 0:
                if _modes_differ(mode=ph_mode, previous=last_mode):
                    if mode_changed and mode_run < min_mode_dwell:
                        viol_ticks += min_mode_dwell - mode_run
                    last_mode = ph_mode
                    mode_run = dur
                    mode_changed = True
                else:
                    mode_run += dur
        t_cursor += dur
    # A mode switch can owe more dwell ticks than a float can represent.
    return float(min(F64_MAX, max(1, viol_ticks)))


def _valid_actuator_timing(
    *,
    commands: FloatArray,
    coast_mask: BoolArray | None,
    controls: Sequence[_ResolvedControl],
    bounds: list[int],
) -> bool:
    """Check the completed commands and coast flags before any phase is accepted.

    A coast and an active command can have the same value. Inspect each run
    where both the values and flags are constant, including the transition
    from the actual current command. Runs may continue past the horizon.
    """
    if coast_mask is not None and np.any(coast_mask):
        changes = np.flatnonzero(np.any(coast_mask[1:] != coast_mask[:-1], axis=1))
        bounds = sorted(set(bounds).union(int(i) + 1 for i in changes))

    for ci, rc in enumerate(controls):
        spec = rc.spec
        active = rc.u0_active
        active_ticks = rc.dwell if active else 0
        coast_left = rc.c_rem
        cool_left = rc.rem_cool
        for start, end in itertools.pairwise(bounds):
            duration = end - start
            value = float(commands[start, ci])
            coasting = coast_mask is not None and bool(coast_mask[start, ci])
            if not coasting and _is_active(val=value, spec=spec):
                if coast_left or cool_left:
                    return False
                active_ticks += duration
                if spec.max_active_duration is not None and active_ticks > spec.max_active_duration:
                    return False
                active = True
                continue

            if active:
                if active_ticks < spec.min_active_dwell:
                    return False
                active = False
                active_ticks = 0
                coast_left = spec.coast_steps
                cool_left = spec.min_inactive_cooldown
            if coasting:
                if value != spec.coast_value or duration > coast_left:
                    return False
                coast_left -= duration
            elif coast_left:
                return False
            cool_left = max(0, cool_left - duration)
    return True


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

    ``base_traj`` carries exogenous trajectories and known current values for
    ticks where a phase omits a derived key. The candidate mask extends the
    always-held channel set with every key its phases emit. A mask alone
    cannot establish that a reference has a known value at every tick.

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

    if not _valid_actuator_timing(
        commands=u_mat, coast_mask=coast_mask, controls=ctrl_list, bounds=bounds
    ):
        return None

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
        full_u = _merge_derived(
            base_u=base_u, derived_controls=derived_controls, registry=registry, binary=binary
        )
        is_pure_coast = (
            coast_mask is not None
            and bool(np.all(np.any(coast_mask[t_start:t_end], axis=1)))
            and all(
                bool(np.all(coast_mask[t_start:t_end, ci]))
                for ci, rc in enumerate(ctrl_list)
                if _is_active(val=float(row[ci]), spec=rc.spec)
            )
        )
        if not _check_instant_feasible(
            base_u=base_u,
            full_u=full_u,
            ctrl_map=ctrl_map,
            mutex_groups=mutex_groups,
            max_active=max_active,
            feasible_fn=feasible_fn,
            check_feasible_fn=not is_pure_coast,
        ):
            return None
        if mode_fn is not None and (rem_mode_dwell > 0 or min_mode_dwell > 0):
            ph_mode = _command_mode(mode_fn=mode_fn, commands=full_u)
            if t_start < rem_mode_dwell and _modes_differ(mode=ph_mode, previous=cur_mode):
                return None
            if min_mode_dwell > 0:
                if _modes_differ(mode=ph_mode, previous=last_mode):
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
                effort += _phase_effort(value=cur_v, duration=dur, spec=rc.spec)
            if cur_v != prev_vals[ci]:
                n_trans += 1
                if rc.spec.switch_cost > 0.0:
                    switching += _switch_cost(value=cur_v, previous=prev_vals[ci], control=rc)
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


def _write_delayed_prefix(
    *,
    control: _ResolvedControl,
    column: FloatArray,
    coasting: BoolArray,
    delay: int,
    wait_mode: str,
    activating: bool,
) -> int | None:
    """Reserve the required wait, active dwell and coast for one actuator.

    A delayed activation must be legal at its requested step. An inactive
    target can wait until this actuator's obligations end, independently
    of the delay chosen for another actuator.
    """
    spec = control.spec
    horizon = len(column)
    if not control.u0_active:
        if activating and delay < max(control.c_rem, control.rem_cool):
            return None
        start = 0
        end = min(control.c_rem, horizon)
    else:
        if wait_mode == "current":
            if control.rem_max is not None and delay > control.rem_max:
                return None
            if not _is_active(val=control.projected_current, spec=spec):
                return None
            if activating:
                column[:delay] = control.projected_current
                return delay
            start = min(max(delay, control.rem_dwell), horizon)
        else:
            start = min(control.rem_dwell, horizon)
        end = min(start + spec.coast_steps, horizon)
        if activating and delay < end + spec.min_inactive_cooldown:
            return None
        column[:start] = control.projected_current

    column[start:end] = spec.coast_value
    coasting[start:end] = True
    return max(delay, end)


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
    first_on_steps: int | None = None,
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
        u0_dom = rc.projected_current
        v_on = float(u_on[rc.name])
        on_act = _is_active(val=v_on, spec=spec)
        v_off = float(u_off[rc.name]) if u_off is not None else spec.idle_value
        off_act = _is_active(val=v_off, spec=spec)

        col = np.full(horizon, spec.idle_value, dtype=np.float64)

        if delay > 0:
            # Delayed cycling: wait 0..delay-1, then cycle [v_on for on_steps -> coast -> rest]
            suffix_start = _write_delayed_prefix(
                control=rc,
                column=col,
                coasting=coast_mask[:, ci],
                delay=delay,
                wait_mode=wait_mode,
                activating=on_act,
            )
            if suffix_start is None:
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
                        spec.min_active_dwell,
                        _MIN_PULSE_STEPS if dur_next >= _MIN_PULSE_STEPS else 1,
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
                col[suffix_start:] = v_on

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
                first_dur = first_on_steps if first_on_steps is not None else on_steps
                dur1 = max(first_dur, rc.rem_dwell)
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
                if horizon - cursor < max(
                    spec.min_active_dwell, _MIN_PULSE_STEPS if dur_next >= _MIN_PULSE_STEPS else 1
                ):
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
                if horizon - cursor < max(
                    spec.min_active_dwell, _MIN_PULSE_STEPS if dur_alt >= _MIN_PULSE_STEPS else 1
                ):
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
        u_mat=u_mat,
        ctrl_list=ctrl_list,
        ctrl_map=ctrl_map,
        horizon=horizon,
        base_traj=base_traj,
        base_mask=base_mask,
        registry=registry,
        binary=binary,
        derived_controls=derived_controls,
        mutex_groups=mutex_groups,
        max_active=max_active,
        feasible_fn=feasible_fn,
        rem_mode_dwell=rem_mode_dwell,
        mode_fn=mode_fn,
        cur_mode=cur_mode,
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
        u0_dom = rc.projected_current
        v_tgt = float(u_target[rc.name])
        tgt_active = _is_active(val=v_tgt, spec=spec)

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
            suffix_start = _write_delayed_prefix(
                control=rc,
                column=col,
                coasting=coast_mask[:, ci],
                delay=delay,
                wait_mode=wait_mode,
                activating=tgt_active,
            )
            if suffix_start is None:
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
                col[suffix_start:] = v_tgt

        u_mat[:, ci] = col

    return _finalize_schedule(
        u_mat=u_mat,
        ctrl_list=ctrl_list,
        ctrl_map=ctrl_map,
        horizon=horizon,
        base_traj=base_traj,
        base_mask=base_mask,
        registry=registry,
        binary=binary,
        derived_controls=derived_controls,
        mutex_groups=mutex_groups,
        max_active=max_active,
        feasible_fn=feasible_fn,
        rem_mode_dwell=rem_mode_dwell,
        mode_fn=mode_fn,
        cur_mode=cur_mode,
        min_mode_dwell=min_mode_dwell,
        coast_mask=coast_mask,
    )


def _schedule_key(
    cand: _ScheduleCandidate,
) -> tuple[tuple[int, tuple[tuple[str, float], ...]], ...]:
    # Distinct commands can differ by less than any absolute rounding threshold.
    return tuple((ph.duration, tuple(ph.controls.items())) for ph in cand.phases)


type _MutexGroup = tuple[tuple[int, ControlSpec | None], ...]


def _mutex_conflicts(traj: FloatArray, groups: Sequence[_MutexGroup]) -> BoolArray:
    """Mark distinct conflicting ticks, including holds and implicit phase fills."""
    conflict = np.zeros(shape=len(traj), dtype=np.bool_)
    for group in groups:
        occupied = np.zeros_like(conflict)
        for slot, spec in group:
            values = traj[:, slot]
            if spec is None:
                active = np.abs(values) >= 0.5
            else:
                # A distance beyond float64 exceeds every legal threshold.
                with np.errstate(over="ignore"):
                    distance = np.abs(values - spec.idle_value)
                threshold = spec.active_threshold
                active = distance >= threshold if threshold > 0.0 else distance > 0.0
            conflict |= occupied & active
            occupied |= active
    return conflict


# A single candidate may exceed float64 range. Keep evaluating its peers and
# explicitly mark nonfinite costs infeasible below.
@np.errstate(over="ignore", invalid="ignore", under="ignore")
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
    *,
    discount_scales: FloatArray | None = None,
    mixed_mutex: Sequence[_MutexGroup] = (),
    dynamic_references: Mapping[int, int] | None = None,
) -> list[_EvalResult]:
    n_cand = len(candidates)
    if n_cand == 0:
        return []

    n_s = len(state_slots)
    if n_s > 0:
        x_all = xhat_paths[:, :, state_slots]  # (K, H+1, n_s)
        x_sim = x_all[:, 1:, :]  # (K, H, n_s)
        epi_sim = epi_paths[:, 1:, state_slots]  # (K, H, n_s)

        # Planned or derived references may vary between candidates and
        # phases. Use the exact same filled paths as the batched simulation.
        lower = lo_arr[None, :, :]
        upper = hi_arr[None, :, :]
        if dynamic_references:
            lower = np.broadcast_to(lower, x_sim.shape).copy()
            upper = np.broadcast_to(upper, x_sim.shape).copy()
            for state_idx, slot in dynamic_references.items():
                for index, candidate in enumerate(candidates):
                    if candidate.hold_mask[slot]:
                        path = candidate.traj[:, slot]
                        lower[index, :, state_idx] = path
                        upper[index, :, state_idx] = path

        under = np.maximum(0.0, lower - x_sim)
        over = np.maximum(0.0, x_sim - upper)
        under = np.where(np.isnan(under) | (w_under == 0.0), 0.0, under)
        over = np.where(np.isnan(over) | (w_over == 0.0), 0.0, over)
        # Non-finite predictions (or a NaN reference trajectory) leave a state's cost and
        # bound satisfaction unknown: such candidates are infeasible, never zero-cost.
        ref_unknown = np.any(np.isnan(lower) | np.isnan(upper), axis=1)
        unknown_s = ~np.all(np.isfinite(x_all), axis=1) | ref_unknown

        if bool(np.all(powers == 2.0)):
            u_p = under * under
            o_p = over * over
        elif bool(np.all(powers == 1.0)):
            u_p = under
            o_p = over
        else:
            u_p = under ** powers[None, None, :]
            o_p = over ** powers[None, None, :]

        weighted = w_under * u_p + w_over * o_p
        terms = disc_arr * weighted
        # At most one side of the band contributes. Recover only terms whose
        # discount, difference, power or weighted price lost float64 range.
        retry_price = ~np.isfinite(weighted) | (disc_arr < F64_TINY)
        for delta, powered, limit, weights in (
            (under, u_p, lower, w_under),
            (over, o_p, upper, w_over),
        ):
            retry = (delta > 0.0) & ((powered < F64_TINY) | retry_price)
            for ci, ti, si in np.argwhere(retry):
                x = float(x_sim[ci, ti, si])
                if math.isfinite(x):
                    terms[ci, ti, si] = _wide_cost(
                        value=x,
                        reference=float(limit[ci if dynamic_references else 0, ti, si]),
                        weight=float(weights[si]),
                        power=float(powers[si]),
                        uncertainty=float(aleatoric_arr[ti, si]),
                        discount_scale=None
                        if discount_scales is None
                        else float(discount_scales[si]),
                    )
        tracking = np.sum(terms, axis=(1, 2))

        if any_risk:
            risk = _risk_costs(
                aleatoric=aleatoric_arr,
                epistemic=epi_sim,
                weights=risk_weights,
                discounts=disc_arr,
                discount_scales=discount_scales,
            )
        else:
            risk = np.zeros(n_cand, dtype=np.float64)

        if epistemic_weight != 0.0:
            exploration = _exploration_costs(
                epistemic=epi_sim, weights=epi_weights, multiplier=epistemic_weight
            )
        else:
            exploration = np.zeros(n_cand, dtype=np.float64)

        if any_hard_bounds:
            v_lo = np.maximum(0.0, hard_min_arr[None, None, :] - x_all)
            v_hi = np.maximum(0.0, x_all - hard_max_arr[None, None, :])
            v_lo = np.where(np.isnan(v_lo), 0.0, v_lo)
            v_hi = np.where(np.isnan(v_hi), 0.0, v_hi)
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
        if ex < 0.0 and math.isfinite(ex):
            # A reward can cancel costs whose positive subtotal alone would
            # overflow. Start with the sole negative term and preserve small
            # remaining charges across cancellation.
            try:
                tot = math.fsum((ex, tr, ef, sw, rk))
            except OverflowError:
                tot = math.inf
        v_names: list[str] = []
        t_names: list[str] = []
        if not math.isfinite(tot):
            v_names.append("cost:nonfinite")
            tot = vl = math.inf
        if mixed_mutex:
            conflicts = int(np.count_nonzero(_mutex_conflicts(traj=cand.traj, groups=mixed_mutex)))
            if conflicts:
                v_names.append("actuator:mutex")
                vl += conflicts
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


def _cost_key(*, value: float) -> float:
    """Keep small positive prices distinct from a free action."""
    return value if abs(value) < _TIE_EPS else round(value, ndigits=12)


def _result_sort_key(res: _EvalResult) -> tuple[int, float, float, int, float, float]:
    """Deterministic lexicographic comparison: feasible strictly beats infeasible."""
    return (
        0 if res.feasible else 1,
        _cost_key(value=res.cost.constraint_violation),
        _cost_key(value=res.cost.total),
        res.candidate.n_transitions,
        _cost_key(value=res.cost.switching),
        _cost_key(value=res.cost.effort),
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

    steps_lin = max(_FIRST_FORECAST_STEP, min(horizon, _PROPOSAL_HORIZON))
    sr = lin.step_response(steps=steps_lin)  # (steps_lin, n_ls, n_lu)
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
            e_i = midpoint(low=lo_m, high=hi_m) - x0_i
            w_i = midpoint(low=float(w_under[si]), high=float(w_over[si]))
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
    minimum_regularization = 1e-6
    regularization_fraction = 0.05
    reg = max(minimum_regularization, regularization_fraction * diag_scale)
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
            proposal[rc.name] = _nearest(values=rc.values, target=raw_target)
        score = abs(float(rhs[k_idx])) * rc.span
        u_score_map[rc.name] = score * 2.0 if rc.doubled_span else score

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
            acts = tuple(v for v in rc.values if _is_active(val=v, spec=rc.spec))
            return acts if acts else (rc.projected_current,)
    elif rc.rem_cool > 0:
        inacts = tuple(v for v in rc.values if not _is_active(val=v, spec=rc.spec))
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
            if rc.u0_active and rc.rem_dwell > 0 and not _is_active(val=v, spec=rc.spec):
                v = rc.projected_current
            out[rc.name] = v
        elif out[rc.name] not in allowed:
            out[rc.name] = _nearest(values=allowed, target=out[rc.name])

    # 2. Enforce mutex_groups (keep locked/highest-ranked active control)
    for group in mutex_groups:
        act_members = [
            name
            for name in group
            if name in ctrl_map and _is_active(val=out[name], spec=ctrl_map[name].spec)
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
        act_all = [rc.name for rc in ctrl_list if _is_active(val=out[rc.name], spec=rc.spec)]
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

    full_u = _merge_derived(
        base_u=out, derived_controls=derived_controls, registry=registry, binary=binary
    )
    if not _check_instant_feasible(
        base_u=out,
        full_u=full_u,
        ctrl_map=ctrl_map,
        mutex_groups=mutex_groups,
        max_active=max_active,
        feasible_fn=feasible_fn,
        check_feasible_fn=not _is_forced_coast(base_u=out, ctrl_list=ctrl_list),
    ):
        return None
    if not _check_tick1_temporal(
        base_u=out,
        full_u=full_u,
        ctrl_list=ctrl_list,
        rem_mode_dwell=rem_mode_dwell,
        mode_fn=mode_fn,
        cur_mode=cur_mode,
    ):
        return None
    return out


@telemetry.measured(operation="coupled.plan", success=None)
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

    The Python API contract in README.md covers ownership, metrics and errors.
    These planning rules also apply to ``CoupledForecaster.plan`` and ``optimize``.
    Register channels and observe a report before this synchronous runtime
    query. Serialize operations on one model, including use of its cursors.
    The solver leaves model state unchanged on success or failure. Horizon,
    dwell, coast and cooldown use observation steps.

    Total cost adds tracking, effort, switching, risk and exploration.
    Before discounting, each step's risk is the rollout uncertainty times
    the state's risk weight. Missing aleatoric calibration contributes zero
    to the norm and leaves tracking and risk undiscounted. The epistemic
    component still applies when available.
    Exploration equals ``epistemic_weight`` times the sum over future steps
    and states of each epistemic uncertainty times that state's positive
    ``weight`` (one when the weight is zero). A negative multiplier rewards
    exploration. If a cost component or the final sum is outside finite
    float64 range, the candidate is infeasible with ``cost:nonfinite``.

    Objective states, planned controls and exogenous holds must be disjoint.
    The planner checks every static exogenous value before callbacks, even
    past the horizon. It evaluates callable holds once per step from 1 to H.
    Derived outputs may vary by phase and must be separate control channels.
    A reference channel tracks the candidate's planned, derived or held
    values across phases. An unheld reference uses its forecast. Without
    a known current value or future hold, a derived reference must be
    present in every phase of the same candidate. Missing coverage raises
    ``ValueError``. Keep inputs stable. Callbacks must be deterministic and
    must not mutate the model. Predicates receive copies of proposed controls.

    At tick one, the planner skips ``feasible_fn`` when a control must coast
    and all other planned controls are inactive or also coasting. A phase
    skips the predicate when every tick includes a coasting control and
    every active planned control coasts throughout that phase. Derived
    commands, mutual exclusion, active-count limits, mode dwell and hard
    bounds still apply.

    The search may also test hypothetical commands repeatedly, even before
    their timing is known. The predicate receives the planned commands and
    their derived outputs. False rules out that proposal. Active commands
    confined to mandatory coast for the full horizon cannot seed a pulse.

    For an infeasible fallback, the planner skips the predicate if forced
    coast covers every tick and every active planned control is forced to
    coast whenever active. Otherwise it scores all phases, including coast.
    Each tick adds at most one penalty for exceeding the active limit,
    violating mutual exclusion or failing the predicate. A changing hold
    can conflict for part of a phase. The predicate runs only if some
    ticks pass both structural checks. Timing and state penalties are
    separate. Excessive dwell penalties and their sum with finite state
    violations saturate at the largest finite float. Callback exceptions
    propagate at every stage.

    Every key in ``actuator_state`` and ``u_current`` must name a registered
    control. Current commands come from ``u_current``, then the history, then
    the model. Dwell and coast counts apply to planned controls only. Other
    supplied commands are held in the scored paths and returned cursor unless
    a future hold or a derived command specifies the value for that tick.
    The initial ``mode_fn`` input contains planned controls and known
    outputs for their current commands. Supplied commands override
    derivations. If a planned control lacks a current value, its idle
    value seeds the search. Outputs derived from this assumption cannot
    override observed commands or supply missing reference values.
    Future modes use the commands and outputs derived for each proposal.

    Supply ``mode_fn`` to enforce ``min_mode_dwell``. Without it the minimum
    still sets a floor for an automatic horizon but does not restrict switches.
    With it, ``actuator_state.mode_dwell_steps`` credits time in the initial
    mode. Each subsequent change starts a new minimum interval. A mode label
    must be unmasked, hashable and equal to itself. Equality and inequality
    must return opposite Python or NumPy Boolean scalars. Invalid labels or
    comparison results raise ``ValueError``, even for the initial mode.

    A delayed command on one control preserves the required dwell and
    coast of every other control. A current command outside a new domain
    can continue its required active dwell only at a legal active value.
    Without such a value, the planner reports an infeasible schedule.

    Each mutex group names distinct registered controls. Only explicit entries
    in ``controls`` are planned. Those members use their specified idle value
    and activity threshold. Other members are active at absolute value 0.5
    or greater, using their hold, derived command or current value on each
    tick. A member needs a known value at planning time. A candidate cannot
    be feasible with two active members on any tick.

    An explicit or automatically selected horizon must fit a single rollout.
    The automatic horizon uses current commands before callbacks. Each batch
    of candidates must fit the rollout output limit. The planner checks the
    actual batch size, so a loose ``max_candidates`` does not reserve storage.

    Non-mapping channel inputs or derived outputs and incorrect objective,
    control specification or history types raise ``TypeError``.
    Unknown channels raise ``KeyError``. Invalid combinations and unavailable
    required values raise ``ValueError``. Callback exceptions propagate. Valid
    but unsatisfiable requests return a :class:`Plan` with ``feasible=False``.
    Check that flag before acting. Use the documented fields rather than error
    message text. Nonfinite total costs invalidate a candidate (``cost:nonfinite``).
    Replan after updates or schema changes invalidate the returned cursor.
    """
    require_mapping(value=states, field="states")
    require_mapping(value=controls, field="controls")
    if exogenous is not None:
        require_mapping(value=exogenous, field="exogenous")
    if u_current is not None:
        require_mapping(value=u_current, field="u_current")
    # Untyped callers can supply objects outside the annotated planning types.
    if actuator_state is not None and not isinstance(cast(object, actuator_state), ActuatorHistory):
        raise TypeError("actuator_state must be an ActuatorHistory")
    discount_by_uncertainty = checked_bool(
        value=discount_by_uncertainty, field="discount_by_uncertainty"
    )
    multi_phase = checked_bool(value=multi_phase, field="multi_phase")
    include_disturbance = checked_bool(value=include_disturbance, field="include_disturbance")
    b = model.base
    if b.timestamp is None:
        raise ValueError("model has no state yet")
    if len(controls) == 0:
        raise ValueError("controls must be non-empty")
    if max_active is not None:
        max_active = fs.checked_steps(value=max_active, field="max_active")
    min_mode_dwell = fs.checked_steps(value=min_mode_dwell, field="min_mode_dwell")
    max_candidates = fs.checked_steps(value=max_candidates, field="max_candidates")
    if not max_candidates:
        raise ValueError("max_candidates must be a positive integer")
    epistemic_weight = checked_real(value=epistemic_weight, field="epistemic_weight")
    if not math.isfinite(epistemic_weight):
        raise ValueError("epistemic_weight must be finite")
    reg = model.registry
    binary = b.binary
    d = len(binary)
    max_steps = fs._row_limit(d=d) - 1  # pyright: ignore[reportPrivateUsage] - shared cursor budget
    if horizon is not None:
        horizon = fs.checked_steps(value=horizon, field="horizon", limit=max_steps)
        if not horizon:
            raise ValueError("horizon must be a positive integer")

    for sname, obj in states.items():
        if sname not in reg:
            raise KeyError(sname)
        if not isinstance(cast(object, obj), StateObjective):
            raise TypeError("states must contain StateObjective values")
        if obj.reference_channel is not None and obj.reference_channel not in reg:
            raise KeyError(obj.reference_channel)
        target = obj.target
        if isinstance(target, tuple):
            checked_length(value=cast("tuple[float, ...]", target), field="target", limit=max_steps)

    # Causal role validation: only role="control" channels may be commanded, and a
    # channel cannot be both an objective state and a commanded control.
    ch_roles = model.channel_roles
    for cname, spec in controls.items():
        if cname not in reg:
            raise KeyError(cname)
        if not isinstance(cast(object, spec), ControlSpec):
            raise TypeError("controls must contain ControlSpec values")
        c_role = ch_roles.get(cname)
        if c_role != "control":
            raise ValueError(
                f"control {cname!r} has role {c_role!r}; only role='control' channels "
                "can be planned as controls"
            )
    overlap = sorted(set(states) & set(controls))
    if overlap:
        raise ValueError(f"channels cannot be both states and controls: {overlap}")

    reserved = set(states) | set(controls)
    future: dict[str, _Operand] = {}
    if exogenous is not None:
        for name, hold in exogenous.items():
            if name in reserved:
                raise ValueError(f"exogenous holds cannot override states or controls: {name!r}")
            if name not in reg:
                raise KeyError(name)
            # Validate the entire snapshot, including any unused suffix.
            future[name] = _operand(
                value=hold,
                field=f"exogenous[{name!r}]",
                limit=max_steps,
                binary=bool(binary[reg[name]]),
            )

    if derived_controls is not None:
        derive = derived_controls
        reserved.update(future)

        # A callback can emit different keys for each candidate and phase.
        def _checked_derived(u: Mapping[str, float]) -> Mapping[str, float]:
            outputs = derive(u)
            require_mapping(value=outputs, field="derived_controls result")
            for name in outputs:
                if name in reserved:
                    raise ValueError(f"derived control {name!r} conflicts with a plan input")
                if ch_roles[name] != "control":
                    raise ValueError(f"derived control {name!r} must have role='control'")
            return outputs

        derived_controls = _checked_derived

    # A state with no finite current value cannot be predicted: refuse instead of
    # silently scoring it as zero cost / feasible.
    fus_state = model.fusion
    for sname in states:
        s_slot = reg[sname]
        if not (np.isfinite(fus_state.xhat[s_slot]) or np.isfinite(b.state.last[s_slot])):
            raise ValueError(f"state {sname!r} has no finite current value (never observed)")
    groups: list[tuple[str, ...]] = []
    for members in _plan_items(value=mutex_groups, field="mutex groups"):
        group = tuple(_plan_items(value=members, field="mutex group", limit=len(reg)))
        if isinstance(members, str) or len(group) < 2 or len(set(group)) != len(group):
            raise ValueError("mutex groups require at least two distinct control names")
        for name in group:
            if name not in reg:
                raise KeyError(name)
            if ch_roles[name] != "control":
                raise ValueError(f"mutex member {name!r} must have role='control'")
        groups.append(group)
    mutex_groups = tuple(groups)

    hist = actuator_state if actuator_state is not None else ActuatorHistory()
    current = _current_commands(
        history=hist, u_current=u_current, registry=reg, roles=ch_roles, binary=binary
    )
    ctrl_list = _resolve_controls(
        model=model, controls=controls, u_current=current, actuator_state=hist
    )
    ctrl_map = {rc.name: rc for rc in ctrl_list}
    u0_base = {rc.name: rc.u0 for rc in ctrl_list}
    rem_mode_dwell = (
        max(0, min_mode_dwell - hist.mode_dwell_steps)
        if (min_mode_dwell > 0 and mode_fn is not None)
        else 0
    )
    state_names = list(states)

    # Determine the horizon from known commands before evaluating user callbacks.
    lin = None
    if horizon is None:
        lin = model.linearize(hold=u0_base | current, include_disturbance=include_disturbance)
        horizon = _derive_horizon(
            model=model,
            state_names=state_names,
            lin=lin,
            ctrl_list=ctrl_list,
            min_mode_dwell=min_mode_dwell,
            rem_mode_dwell=rem_mode_dwell,
        )
        if horizon > max_steps:
            raise ValueError(f"unsupported horizon, rollout limit is {max_steps} steps")
    eff_horizon = horizon
    batch_rows = fs._batch_row_limit(d=d, candidates=1)  # pyright: ignore[reportPrivateUsage] - shared batch budget
    batch_limit = batch_rows // (eff_horizon + 1)

    def _check_batch(*, count: int) -> None:
        if count > batch_limit:
            raise ValueError("plan exceeds rollout batch limit")

    u0_full = _merge_derived(
        base_u=u0_base, derived_controls=derived_controls, registry=reg, binary=binary
    )
    # A callback can depend on any planned input. If even one defaults to
    # idle, its hypothetical outputs cannot establish the current commands.
    # Keep the idle seed for planning and resolve those outputs independently.
    if all(rc.has_current for rc in ctrl_list):
        initial = u0_full | current
    else:
        initial = u0_base | current
        for name in u0_full:
            if name in initial:
                continue
            slot = reg[name]
            if np.isfinite(b.state.last[slot]):
                initial[name] = float(b.state.last[slot])
            elif np.isfinite(fus_state.xhat[slot]):
                initial[name] = float(fus_state.xhat[slot])
    # Decision-only groups are checked during phase construction. Mixed
    # groups also need the completed paths, since a hold can change mid-phase.
    mixed_mutex: list[_MutexGroup] = []
    for group in mutex_groups:
        if all(name in ctrl_map for name in group):
            continue
        for name in group:
            slot = reg[name]
            if (
                name not in future
                and name not in initial
                and not (np.isfinite(fus_state.xhat[slot]) or np.isfinite(b.state.last[slot]))
            ):
                raise ValueError(f"mutex member {name!r} has no current value or hold")
        mixed_mutex.append(
            tuple((reg[name], ctrl_map[name].spec if name in ctrl_map else None) for name in group)
        )
    # Include actual overrides for derived channels, but only expose keys
    # that belong to this decision and its derived outputs.
    cur_mode: Hashable = (
        _command_mode(
            mode_fn=mode_fn, commands={name: initial[name] for name in u0_full if name in initial}
        )
        if mode_fn is not None
        else None
    )
    state_slots = np.array([reg[n] for n in state_names], dtype=np.int64)
    n_s = len(state_names)

    if lin is None or derived_controls is not None:
        lin = model.linearize(hold=initial, include_disturbance=include_disturbance)

    exo_mask, exo_traj = _eval_exogenous(
        exogenous=future, registry=reg, binary=binary, horizon=eff_horizon, d=d
    )

    # Always-held channels include current commands outside the decision set.
    # Each candidate extends this with every key its phases emit (per-candidate mask).
    base_mask = exo_mask.copy()
    for ch_name in initial:
        base_mask[reg[ch_name]] = True
    # Fill every non-exogenous slot with its current value so held-but-unspecified
    # ticks (e.g. a derived key emitted by only some phases) hold the present value.
    base_traj = exo_traj.copy()
    for ch_name, slot in reg.items():
        if exo_mask[slot]:
            continue
        if ch_name in initial:
            fill = initial[ch_name]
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
    powers = np.full(shape=n_s, fill_value=2.0, dtype=np.float64)
    risk_weights = np.zeros(n_s, dtype=np.float64)
    epi_weights = np.ones(n_s, dtype=np.float64)
    hard_min_arr = np.full(n_s, -np.inf, dtype=np.float64)
    hard_max_arr = np.full(n_s, np.inf, dtype=np.float64)
    dynamic_references: dict[int, int] = {}
    unobserved_references: set[str] = set()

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
                    fv = checked_real(value=tgt(t_idx + 1), field="target")
                    if not math.isfinite(fv):
                        raise ValueError(f"target callable for {sname!r} returned non-finite value")
                    traj_t[t_idx] = fv
            elif (tgt_seq := _as_float_sequence(raw=tgt, what="target")) is not None:
                n_seq = len(tgt_seq)
                for t_idx in range(eff_horizon):
                    traj_t[t_idx] = tgt_seq[t_idx if t_idx < n_seq else n_seq - 1]
            else:
                traj_t[:] = float(cast("float", tgt))
            lo_arr[:, si] = traj_t
            hi_arr[:, si] = traj_t
        elif obj.reference_channel is not None:
            ref_slot = reg[obj.reference_channel]
            if obj.reference_channel in ctrl_map or (
                derived_controls is not None
                and ch_roles[obj.reference_channel] == "control"
                and not exo_mask[ref_slot]
            ):
                dynamic_references[si] = ref_slot
            ref_traj = (
                base_traj[:, ref_slot]
                if base_mask[ref_slot]
                else _forecast_reference_channel(
                    model=model, ref_name=obj.reference_channel, horizon=eff_horizon
                )
            )
            if not bool(np.all(np.isfinite(ref_traj))):
                if si not in dynamic_references:
                    raise ValueError(
                        f"reference_channel {obj.reference_channel!r} for state {sname!r} "
                        "has no finite forecast"
                    )
                # A derived key absent at the origin may appear on future commands.
                unobserved_references.add(obj.reference_channel)
            lo_arr[:, si] = ref_traj
            hi_arr[:, si] = ref_traj

    any_risk = bool(np.any(risk_weights > 0.0))
    any_hard_bounds = bool(np.any(np.isfinite(hard_min_arr)) or np.any(np.isfinite(hard_max_arr)))
    roles = b.roles
    need_epi = bool(any_risk or epistemic_weight != 0.0)
    need_sinks = any(int(roles[int(s)]) == ROLE_SINK for s in state_slots)

    # Share the base cursor's calibration across all candidate batches.
    base_cursor = model.rollout(hold=None, include_disturbance=include_disturbance)
    alea_arr = _compute_aleatoric_table(
        model=model,
        cursor=base_cursor,
        state_slots=state_slots.tolist(),
        held=base_mask,
        horizon=eff_horizon,
    )
    disc_arr = np.ones((eff_horizon, n_s), dtype=np.float64)
    discount_scales: FloatArray | None = None
    if discount_by_uncertainty and n_s > 0:
        discount_scales = np.empty(n_s, dtype=np.float64)
        for si, slot in enumerate(state_slots):
            sc_i = float(b.state.scale[int(slot)])
            if not math.isfinite(sc_i) or sc_i <= 1e-9:
                sc_i = 1.0
            discount_scales[si] = sc_i
            # Do not form a ratio that would overflow when squared. A zero
            # here marks a price to recompute from both original operands.
            uncertainty = alea_arr[:, si]
            ordinary = uncertainty <= _NORMAL_DISCOUNT_RATIO * sc_i
            disc_arr[~ordinary, si] = 0.0
            with np.errstate(under="ignore"):
                ratio = uncertainty[ordinary] / sc_i
                disc_arr[ordinary, si] = 1.0 / (1.0 + ratio * ratio)

    def _make_sched(
        u_tgt: Mapping[str, float],
        *,
        delay: int = 0,
        active_dur: int | None = None,
        wait_mode: str = "idle",
    ) -> _ScheduleCandidate | None:
        return _build_schedule(
            u_target=u_tgt,
            ctrl_list=ctrl_list,
            ctrl_map=ctrl_map,
            horizon=eff_horizon,
            d=d,
            base_traj=base_traj,
            base_mask=base_mask,
            registry=reg,
            binary=binary,
            derived_controls=derived_controls,
            mutex_groups=mutex_groups,
            max_active=max_active,
            feasible_fn=feasible_fn,
            rem_mode_dwell=rem_mode_dwell,
            mode_fn=mode_fn,
            cur_mode=cur_mode,
            delay=delay,
            active_dur=active_dur,
            wait_mode=wait_mode,
            min_mode_dwell=min_mode_dwell,
        )

    evaluated_results: list[_EvalResult] = []
    seen_sched_keys: set[tuple[tuple[int, tuple[tuple[str, float], ...]], ...]] = set()
    candidates_evaluated = 0
    missing_coverage = False

    def _has_targets(commands: Mapping[str, float]) -> bool:
        nonlocal missing_coverage
        if unobserved_references.issubset(commands):
            return True
        missing_coverage = True
        return False

    def _covers_references(candidate: _ScheduleCandidate) -> bool:
        # A phase emits one command for its entire duration. Checking its
        # keys proves coverage at every tick without expanding a second path.
        return not unobserved_references or all(
            _has_targets(phase.controls) for phase in candidate.phases
        )

    def _require_coverage() -> None:
        if not evaluated_results and missing_coverage:
            names = ", ".join(sorted(unobserved_references))
            raise ValueError(f"no candidate supplies all reference channels at every tick: {names}")

    def _eval_candidates_from_t0(
        cands: Sequence[_ScheduleCandidate],
        *,
        limit: int | None = None,
        fallback: bool = False,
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
            if not _covers_references(c):
                continue
            key = _schedule_key(c)
            if key not in seen_sched_keys:
                seen_sched_keys.add(key)
                fresh.append(c)
        if not fresh:
            return []
        _check_batch(count=len(fresh))
        mask_batch = np.stack([c.hold_mask for c in fresh], axis=0)
        traj_batch = np.stack([c.traj for c in fresh], axis=0)
        x_paths, e_paths = fs.rollout_batch(
            base=base_cursor,
            hold_mask=mask_batch,
            hold_traj=traj_batch,
            compute_epistemic=need_epi,
            include_sinks=need_sinks,
        )
        candidates_evaluated += len(fresh)
        res = _score_batch(
            candidates=fresh,
            xhat_paths=x_paths,
            epi_paths=e_paths,
            state_names=state_names,
            state_slots=state_slots,
            lo_arr=lo_arr,
            hi_arr=hi_arr,
            w_under=w_under,
            w_over=w_over,
            powers=powers,
            disc_arr=disc_arr,
            discount_scales=discount_scales,
            aleatoric_arr=alea_arr,
            risk_weights=risk_weights,
            any_risk=any_risk,
            epistemic_weight=epistemic_weight,
            epi_weights=epi_weights,
            hard_min_arr=hard_min_arr,
            hard_max_arr=hard_max_arr,
            any_hard_bounds=any_hard_bounds,
            # Fallback combines these ticks with the other structural conflicts.
            mixed_mutex=() if fallback else mixed_mutex,
            dynamic_references=dynamic_references,
        )
        evaluated_results.extend(res)
        return res

    # ---- Stage 1: Base action space exploration ----
    try:
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            lin_proposal, ranked_names = _linear_control_proposal(
                lin=lin,
                ctrl_list=ctrl_list,
                state_names=state_names,
                lo_arr=lo_arr,
                hi_arr=hi_arr,
                w_under=w_under,
                w_over=w_over,
                horizon=eff_horizon,
            )
    except FloatingPointError:
        # Extreme targets can exceed the range of the linear warm start.
        # Continue the ordinary candidate search with exact scoring.
        lin_proposal = dict(u0_base)
        ranked_names = list(u0_base)

    has_continuous = any(rc.is_continuous for rc in ctrl_list)
    allowed_lists: list[tuple[float, ...]] = []
    for rc in ctrl_list:
        vals = _allowed_tick1_values(rc)
        if rc.is_continuous and rc.bounds is not None and len(vals) > 1:
            # Add current value and linear proposal to warm-start grid
            lo, hi = rc.bounds
            grid = list(rc.values)
            for extra_v in (rc.u0, lin_proposal[rc.name]):
                clipped = max(lo, min(hi, extra_v))
                if clipped not in grid:
                    grid.append(clipped)
            if rc.u0_active and rc.rem_dwell > 0:
                grid = [v for v in grid if _is_active(val=v, spec=rc.spec)]
                if not grid:
                    grid = [rc.projected_current]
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
        base_u=u_idle_raw,
        ctrl_list=ctrl_list,
        ctrl_map=ctrl_map,
        ranked_names=ranked_names,
        mutex_groups=mutex_groups,
        max_active=max_active,
        feasible_fn=feasible_fn,
        derived_controls=derived_controls,
        registry=reg,
        binary=binary,
        rem_mode_dwell=rem_mode_dwell,
        mode_fn=mode_fn,
        cur_mode=cur_mode,
    )
    u_cur_proj = _project_to_feasible(
        base_u=u0_base,
        ctrl_list=ctrl_list,
        ctrl_map=ctrl_map,
        ranked_names=ranked_names,
        mutex_groups=mutex_groups,
        max_active=max_active,
        feasible_fn=feasible_fn,
        derived_controls=derived_controls,
        registry=reg,
        binary=binary,
        rem_mode_dwell=rem_mode_dwell,
        mode_fn=mode_fn,
        cur_mode=cur_mode,
    )
    u_lin_proj = _project_to_feasible(
        base_u=lin_proposal,
        ctrl_list=ctrl_list,
        ctrl_map=ctrl_map,
        ranked_names=ranked_names,
        mutex_groups=mutex_groups,
        max_active=max_active,
        feasible_fn=feasible_fn,
        derived_controls=derived_controls,
        registry=reg,
        binary=binary,
        rem_mode_dwell=rem_mode_dwell,
        mode_fn=mode_fn,
        cur_mode=cur_mode,
    )

    stage1_actions: list[dict[str, float]] = []
    seen_action_keys: set[tuple[float, ...]] = set()

    def _add_action(u_dict: Mapping[str, float] | None) -> None:
        if u_dict is None or len(stage1_actions) >= max_candidates:
            return
        key = tuple(u_dict[rc.name] for rc in ctrl_list)
        if key in seen_action_keys:
            return
        full_u = _merge_derived(
            base_u=u_dict, derived_controls=derived_controls, registry=reg, binary=binary
        )
        if not _check_instant_feasible(
            base_u=u_dict,
            full_u=full_u,
            ctrl_map=ctrl_map,
            mutex_groups=mutex_groups,
            max_active=max_active,
            feasible_fn=feasible_fn,
            check_feasible_fn=not _is_forced_coast(base_u=u_dict, ctrl_list=ctrl_list),
        ):
            return
        if not _check_tick1_temporal(
            base_u=u_dict,
            full_u=full_u,
            ctrl_list=ctrl_list,
            rem_mode_dwell=rem_mode_dwell,
            mode_fn=mode_fn,
            cur_mode=cur_mode,
        ):
            return
        # Keep a missing first tick from using the last proposal slot.
        if unobserved_references and not _has_targets(full_u):
            return
        _check_batch(count=len(stage1_actions) + 1)
        seen_action_keys.add(key)
        stage1_actions.append({rc.name: float(u_dict[rc.name]) for rc in ctrl_list})

    stage1_budget = (
        max_candidates
        if not has_continuous
        else min(max_candidates, max(_MIN_STAGE_ONE_CANDIDATES, max_candidates // 2))
    )

    # A loose candidate cap must not authorize exhausting a combinatorial grid.
    if total_combos <= min(stage1_budget, batch_limit):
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
        probe_budget = max(1, stage1_budget // 2)
        for seed in seeds:
            for name in ranked_names:
                rc = ctrl_map[name]
                ci = ctrl_list.index(rc)
                for val in allowed_lists[ci]:
                    if val == seed[name]:
                        continue
                    probe = dict(seed)
                    probe[name] = val
                    _add_action(
                        _project_to_feasible(
                            base_u=probe,
                            ctrl_list=ctrl_list,
                            ctrl_map=ctrl_map,
                            ranked_names=ranked_names,
                            mutex_groups=mutex_groups,
                            max_active=max_active,
                            feasible_fn=feasible_fn,
                            derived_controls=derived_controls,
                            registry=reg,
                            binary=binary,
                            rem_mode_dwell=rem_mode_dwell,
                            mode_fn=mode_fn,
                            cur_mode=cur_mode,
                        )
                    )
                    if len(stage1_actions) >= probe_budget:
                        break
                if len(stage1_actions) >= probe_budget:
                    break

        # Top-k prefix activations along sensitivity ranking
        if u_idle_proj is not None:
            prefix_u = dict(u_idle_proj)
            for name in ranked_names:
                prefix_u[name] = lin_proposal[name]
                _add_action(
                    _project_to_feasible(
                        base_u=prefix_u,
                        ctrl_list=ctrl_list,
                        ctrl_map=ctrl_map,
                        ranked_names=ranked_names,
                        mutex_groups=mutex_groups,
                        max_active=max_active,
                        feasible_fn=feasible_fn,
                        derived_controls=derived_controls,
                        registry=reg,
                        binary=binary,
                        rem_mode_dwell=rem_mode_dwell,
                        mode_fn=mode_fn,
                        cur_mode=cur_mode,
                    )
                )

    stage1_cands: list[_ScheduleCandidate] = []
    for u_dict in stage1_actions:
        sc = _make_sched(u_tgt=u_dict, delay=0, active_dur=None)
        if sc is not None:
            stage1_cands.append(sc)
    _eval_candidates_from_t0(stage1_cands)

    # Batched coordinate-descent refinement for large discrete spaces
    if total_combos > stage1_budget and evaluated_results:
        for _round in range(_COORDINATE_ROUNDS):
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
                        if val == base_a[rc.name]:
                            continue
                        trial = dict(base_a)
                        trial[rc.name] = val
                        proj = _project_to_feasible(
                            base_u=trial,
                            ctrl_list=ctrl_list,
                            ctrl_map=ctrl_map,
                            ranked_names=ranked_names,
                            mutex_groups=mutex_groups,
                            max_active=max_active,
                            feasible_fn=feasible_fn,
                            derived_controls=derived_controls,
                            registry=reg,
                            binary=binary,
                            rem_mode_dwell=rem_mode_dwell,
                            mode_fn=mode_fn,
                            cur_mode=cur_mode,
                        )
                        if proj is None:
                            continue
                        key = tuple(proj[c.name] for c in ctrl_list)
                        if key in seen_action_keys:
                            continue
                        seen_action_keys.add(key)
                        sc = _make_sched(u_tgt=proj, delay=0, active_dur=None)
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
    if has_continuous and evaluated_results and candidates_evaluated < max_candidates:
        cont_ctrls = [rc for rc in ctrl_list if rc.is_continuous and rc.bounds is not None]
        for r_idx, half_frac in enumerate(_CONTINUOUS_HALF_WIDTHS):
            best_now = min(evaluated_results, key=_result_sort_key)
            base_a = {rc.name: best_now.candidate.phases[0].controls[rc.name] for rc in ctrl_list}
            refine_cands: list[_ScheduleCandidate] = []
            for rc in cont_ctrls:
                assert rc.bounds is not None
                if rc.c_rem > 0 or rc.rem_cool > 0 or rc.rem_max == 0:
                    continue
                lo, hi = rc.bounds
                center = base_a[rc.name]
                radius = scaled_delta(value=hi, reference=lo, factor=half_frac)
                b_lo = max(lo, center - radius)
                b_hi = min(hi, center + radius)
                pts = [
                    linear_value(start=b_lo, end=b_hi, fraction=f)
                    for f in (0.0, 0.25, 0.5, 0.75, 1.0)
                ]
                if r_idx == 0:
                    pts = [
                        linear_value(start=lo, end=hi, fraction=f) for f in (0.15, 0.35, 0.65, 0.85)
                    ] + pts
                for v in pts:
                    if v == center:
                        continue
                    trial = dict(base_a)
                    trial[rc.name] = v
                    proj = _project_to_feasible(
                        base_u=trial,
                        ctrl_list=ctrl_list,
                        ctrl_map=ctrl_map,
                        ranked_names=ranked_names,
                        mutex_groups=mutex_groups,
                        max_active=max_active,
                        feasible_fn=feasible_fn,
                        derived_controls=derived_controls,
                        registry=reg,
                        binary=binary,
                        rem_mode_dwell=rem_mode_dwell,
                        mode_fn=mode_fn,
                        cur_mode=cur_mode,
                    )
                    if proj is None:
                        continue
                    sc = _make_sched(u_tgt=proj, delay=0, active_dur=None)
                    if sc is not None:
                        refine_cands.append(sc)
            if refine_cands:
                _eval_candidates_from_t0(refine_cands)

    # ---- Stage 2: Multi-phase schedule optimization (early shutoff + coast + delayed start) ----
    if multi_phase and eff_horizon >= 2 and candidates_evaluated < max_candidates:
        # Build pool of distinct active actions (including those blocked at t=1 by cooldown)
        active_pool: list[dict[str, float]] = []
        seen_pool: set[tuple[float, ...]] = set()

        def _add_to_pool(u_dict: Mapping[str, float]) -> None:
            # A forced coast value cannot seed a commanded pulse unless
            # another actuator can be active during this horizon.
            if not any(
                rc.forced_coast_steps < eff_horizon
                and _is_active(val=u_dict[rc.name], spec=rc.spec)
                for rc in ctrl_list
            ):
                return
            full_u = _merge_derived(
                base_u=u_dict, derived_controls=derived_controls, registry=reg, binary=binary
            )
            if not _check_instant_feasible(
                base_u=u_dict,
                full_u=full_u,
                ctrl_map=ctrl_map,
                mutex_groups=mutex_groups,
                max_active=max_active,
                feasible_fn=feasible_fn,
            ):
                return
            key = tuple(u_dict[rc.name] for rc in ctrl_list)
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
                    uncon_lin[rc.name] = _nearest(values=rc.values, target=uncon_lin[rc.name])
            _add_to_pool(uncon_lin)
            # Single-control activations for controls currently blocked by cooldown/coast/mode_dwell
            base_idle_pure = {rc.name: rc.spec.idle_value for rc in ctrl_list}
            for name in ranked_names:
                rc = ctrl_map[name]
                if rc.rem_cool > 0 or rc.c_rem > 0 or rem_mode_dwell > 0 or len(active_pool) < 4:
                    act_vals = [v for v in rc.values if _is_active(val=v, spec=rc.spec)]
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
        polish_reserve = (
            min(_MAX_POLISH_CANDIDATES, stage2_budget // 8)
            if stage2_budget >= _MIN_POLISH_BUDGET
            else 0
        )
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
            tau_set.add(_FIRST_FORECAST_STEP)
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
                    sc = _make_sched(u_tgt=u_act, delay=0, active_dur=tau)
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
        tau_base = max(_MIN_PULSE_STEPS, min_dw_all, mode_floor)
        rest_base = max(_MIN_PULSE_STEPS, min_rest_all, mode_floor)
        if eff_horizon >= 4 and active_pool:
            cyc_pairs: list[tuple[int, int]] = []
            for tv, rv in (
                (tau_base, rest_base),
                (tau_base, 2 * rest_base),
                (2 * tau_base, rest_base),
                (tau_base, 3 * rest_base),
                (tau_base, 4 * rest_base),
                (tau_base, max(5 * rest_base, eff_horizon // 3)),
                (tau_base, max(2 * rest_base, eff_horizon // 6)),
                (tau_base, max(rest_base + _MIN_PULSE_STEPS, _MEDIUM_PULSE_STEPS)),
                (
                    max(tau_base + 1, _SHORT_PULSE_STEPS),
                    max(rest_base + _MIN_PULSE_STEPS, _LONG_PULSE_STEPS),
                ),
                (
                    min(
                        max(tau_base + _MIN_PULSE_STEPS, _MEDIUM_PULSE_STEPS),
                        max(tau_base, eff_horizon // 4),
                    ),
                    max(rest_base + _MIN_PULSE_STEPS, _MEDIUM_PULSE_STEPS),
                ),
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
                            u_on=u_act,
                            u_off=None,
                            on_steps=tv,
                            rest_steps=rv,
                            ctrl_list=ctrl_list,
                            ctrl_map=ctrl_map,
                            horizon=eff_horizon,
                            base_traj=base_traj,
                            base_mask=base_mask,
                            registry=reg,
                            binary=binary,
                            derived_controls=derived_controls,
                            mutex_groups=mutex_groups,
                            max_active=max_active,
                            feasible_fn=feasible_fn,
                            rem_mode_dwell=rem_mode_dwell,
                            min_mode_dwell=min_mode_dwell,
                            mode_fn=mode_fn,
                            cur_mode=cur_mode,
                        )
                        if sc is not None:
                            cycling_cands.append(sc)
                            cycling_meta.setdefault(_schedule_key(sc), (u_act, tv, rv))

            # Complementary alternating pulses [u_a -> u_b -> u_a -> ...] when multi-actuator
            # constraints (e.g. max_active / mutex) split demand across disjoint actuator subsets.
            if len(ctrl_list) >= 2 and len(active_pool) >= 1:
                alt_base = max(_MIN_PULSE_STEPS, min_dw_all, min_rest_all, mode_floor)
                alt_durs: list[int] = []
                for dv in (
                    max(alt_base, _SHORT_PULSE_STEPS),
                    min(
                        max(alt_base + _SHORT_PULSE_STEPS, _LONG_PULSE_STEPS),
                        max(alt_base, eff_horizon // 3),
                    ),
                ):
                    if 1 <= dv < eff_horizon and 2 * dv <= eff_horizon and dv not in alt_durs:
                        alt_durs.append(dv)
                act_sets = [
                    {rc.name for rc in ctrl_list if _is_active(val=u[rc.name], spec=rc.spec)}
                    for u in active_pool
                ]
                for idx_a in range(min(_MAX_ALTERNATING_STARTS, len(active_pool))):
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
                        if n not in set_a and _is_active(val=lin_proposal[n], spec=ctrl_map[n].spec)
                    ]
                    cand_names = (
                        pref_names if pref_names else [n for n in ranked_names if n not in set_a]
                    )
                    for name in cand_names:
                        rc = ctrl_map[name]
                        if rc.forced_coast_steps >= eff_horizon:
                            continue
                        act_vals = [v for v in rc.values if _is_active(val=v, spec=rc.spec)]
                        if not act_vals:
                            continue
                        comp[name] = act_vals[-1]
                        full_c = _merge_derived(
                            base_u=comp,
                            derived_controls=derived_controls,
                            registry=reg,
                            binary=binary,
                        )
                        if _check_instant_feasible(
                            base_u=comp,
                            full_u=full_c,
                            ctrl_map=ctrl_map,
                            mutex_groups=mutex_groups,
                            max_active=max_active,
                            feasible_fn=feasible_fn,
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
                                    u_on=u_a,
                                    u_off=u_b,
                                    on_steps=d_alt,
                                    rest_steps=d_alt,
                                    ctrl_list=ctrl_list,
                                    ctrl_map=ctrl_map,
                                    horizon=eff_horizon,
                                    base_traj=base_traj,
                                    base_mask=base_mask,
                                    registry=reg,
                                    binary=binary,
                                    derived_controls=derived_controls,
                                    mutex_groups=mutex_groups,
                                    max_active=max_active,
                                    feasible_fn=feasible_fn,
                                    rem_mode_dwell=rem_mode_dwell,
                                    min_mode_dwell=min_mode_dwell,
                                    mode_fn=mode_fn,
                                    cur_mode=cur_mode,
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
                if not _covers_references(c):
                    continue
                k = _schedule_key(c)
                if k not in staged_keys:
                    staged_keys.add(k)
                    out.append(c)
            return out

        shut_uniq = _dedup_bucket(shutoff_cands)
        cyc_uniq = _dedup_bucket(cycling_cands)
        alt_uniq = _dedup_bucket(alt_cands)

        alt_take = (
            min(len(alt_uniq), max(_MIN_ALTERNATING_CANDIDATES, s2a_cap // 6))
            if (alt_uniq and s2a_cap > 0)
            else 0
        )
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
        s2a_results = _eval_candidates_from_t0(cands=early_cands, limit=s2a_cap)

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
                    if any(_is_active(val=ph.controls[rc.name], spec=rc.spec) for rc in ctrl_list)
                )
                if n_act_ph >= 3:
                    sc2 = _build_cycling_schedule(
                        u_on=cyc_u,
                        u_off=None,
                        on_steps=cyc_tv,
                        rest_steps=cyc_rv,
                        ctrl_list=ctrl_list,
                        ctrl_map=ctrl_map,
                        horizon=eff_horizon,
                        base_traj=base_traj,
                        base_mask=base_mask,
                        registry=reg,
                        binary=binary,
                        derived_controls=derived_controls,
                        mutex_groups=mutex_groups,
                        max_active=max_active,
                        feasible_fn=feasible_fn,
                        rem_mode_dwell=rem_mode_dwell,
                        min_mode_dwell=min_mode_dwell,
                        mode_fn=mode_fn,
                        cur_mode=cur_mode,
                        max_cycles=2,
                    )
                    if sc2 is not None:
                        finite_cycle_cands.append(sc2)
                if len(top_delayed_cycles) >= 2:
                    break
        # When an actuator is already active past min_active_dwell, also test short remaining
        # first-cycle continuations followed by the top steady-state cycle so receding-horizon
        # planning can finish the current pulse cleanly without overshooting or shutting off early.
        if top_delayed_cycles and any(rc.u0_active and rc.rem_dwell == 0 for rc in ctrl_list):
            cyc_u0, cyc_tv0, cyc_rv0 = top_delayed_cycles[0]
            if cyc_tv0 > tau_base:
                for short_first in (2, 4):
                    if short_first < cyc_tv0 and short_first < eff_horizon:
                        sc_tail = _build_cycling_schedule(
                            u_on=cyc_u0,
                            u_off=None,
                            on_steps=cyc_tv0,
                            rest_steps=cyc_rv0,
                            ctrl_list=ctrl_list,
                            ctrl_map=ctrl_map,
                            horizon=eff_horizon,
                            base_traj=base_traj,
                            base_mask=base_mask,
                            registry=reg,
                            binary=binary,
                            derived_controls=derived_controls,
                            mutex_groups=mutex_groups,
                            max_active=max_active,
                            feasible_fn=feasible_fn,
                            rem_mode_dwell=rem_mode_dwell,
                            min_mode_dwell=min_mode_dwell,
                            mode_fn=mode_fn,
                            cur_mode=cur_mode,
                            first_on_steps=short_first,
                        )
                        if sc_tail is not None:
                            finite_cycle_cands.append(sc_tail)
        if finite_cycle_cands:
            _eval_candidates_from_t0(cands=finite_cycle_cands, limit=len(finite_cycle_cands))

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
                {rc.name: rc.projected_current for rc in ctrl_list}
                if w_mode == "current"
                else {rc.name: rc.spec.idle_value for rc in ctrl_list}
            )
            prefix_sched = _make_sched(u_tgt=prefix_ref_u, delay=0, active_dur=None)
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
                        u_on=cyc_u,
                        u_off=None,
                        on_steps=cyc_tv,
                        rest_steps=cyc_rv,
                        ctrl_list=ctrl_list,
                        ctrl_map=ctrl_map,
                        horizon=eff_horizon,
                        base_traj=base_traj,
                        base_mask=base_mask,
                        registry=reg,
                        binary=binary,
                        derived_controls=derived_controls,
                        mutex_groups=mutex_groups,
                        max_active=max_active,
                        feasible_fn=feasible_fn,
                        rem_mode_dwell=rem_mode_dwell,
                        min_mode_dwell=min_mode_dwell,
                        mode_fn=mode_fn,
                        cur_mode=cur_mode,
                        delay=d_val,
                        wait_mode=w_mode,
                    )
                    if sc is None or not _covers_references(sc):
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
                            sc = _make_sched(
                                u_tgt=u_act, delay=d_val, active_dur=stau, wait_mode=w_mode
                            )
                            if sc is None or not _covers_references(sc):
                                continue
                            # Verify prefix matches shared prefix_traj exactly
                            if not bool(np.all(sc.traj[:d_val] == prefix_traj[:d_val])):
                                continue
                            key = _schedule_key(sc)
                            if key not in seen_sched_keys:
                                seen_sched_keys.add(key)
                                cands_by_d[d_val].append(sc)
                                selected_2b += 1

            # Simulate one prefix per hold mask, then copy the relevant part of
            # that shared path at each delay without repeating its simulation.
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
                _check_batch(count=n_dc)
                full_x = np.empty((n_dc, eff_horizon + 1, d), dtype=np.float64)
                full_e = np.empty((n_dc, eff_horizon + 1, d), dtype=np.float64)
                for m_key, idxs in mask_groups.items():
                    g_mask = d_cands[idxs[0]].hold_mask
                    entry = prefix_cache.get(m_key)
                    if entry is None:
                        # Exact prefix states from one 1-candidate batch of length max_d
                        px_all, pe_all = fs.rollout_batch(
                            base=base_cursor,
                            hold_mask=g_mask,
                            hold_traj=prefix_traj[None, :, :],
                            compute_epistemic=need_epi,
                            include_sinks=need_sinks,
                        )
                        entry = (px_all[0], pe_all[0])
                        prefix_cache[m_key] = entry
                    prefix_xhat, prefix_epi = entry

                    # Copy the simulated prefix and batch the remaining H - d_val steps.
                    forked = base_cursor._fork_from_prefix(  # pyright: ignore[reportPrivateUsage] - package-internal helper
                        step_k=d_val,
                        prefix_xhat=prefix_xhat,
                        prefix_epi=prefix_epi,
                        prefix_hold_mask=g_mask,
                    )
                    idx_arr = np.asarray(idxs, dtype=np.int64)
                    suffix_traj = np.stack([d_cands[i].traj[d_val:] for i in idxs], axis=0)
                    sx_paths, se_paths = fs.rollout_batch(
                        base=forked,
                        hold_mask=g_mask,
                        hold_traj=suffix_traj,
                        compute_epistemic=need_epi,
                        include_sinks=need_sinks,
                    )
                    full_x[idx_arr, : d_val + 1, :] = prefix_xhat[None, : d_val + 1, :]
                    full_x[idx_arr, d_val + 1 :, :] = sx_paths[:, 1:, :]
                    full_e[idx_arr, : d_val + 1, :] = prefix_epi[None, : d_val + 1, :]
                    full_e[idx_arr, d_val + 1 :, :] = se_paths[:, 1:, :]
                candidates_evaluated += n_dc

                res = _score_batch(
                    candidates=d_cands,
                    xhat_paths=full_x,
                    epi_paths=full_e,
                    state_names=state_names,
                    state_slots=state_slots,
                    lo_arr=lo_arr,
                    hi_arr=hi_arr,
                    w_under=w_under,
                    w_over=w_over,
                    powers=powers,
                    disc_arr=disc_arr,
                    discount_scales=discount_scales,
                    aleatoric_arr=alea_arr,
                    risk_weights=risk_weights,
                    any_risk=any_risk,
                    epistemic_weight=epistemic_weight,
                    epi_weights=epi_weights,
                    hard_min_arr=hard_min_arr,
                    hard_max_arr=hard_max_arr,
                    any_hard_bounds=any_hard_bounds,
                    mixed_mutex=mixed_mutex,
                    dynamic_references=dynamic_references,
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
                p0_act = any(_is_active(val=p0_base[rc.name], spec=rc.spec) for rc in ctrl_list)
                if p0_act:
                    tau0 = phs[0].duration
                    for delta in (-2 * step_delta, -step_delta, step_delta, 2 * step_delta):
                        t_try = tau0 + delta
                        if 1 <= t_try < eff_horizon:
                            sc = _make_sched(u_tgt=p0_base, delay=0, active_dur=t_try)
                            if sc is not None:
                                polish_cands.append(sc)
                elif len(phs) >= 2:
                    d0 = phs[0].duration
                    p1_base = {rc.name: phs[1].controls[rc.name] for rc in ctrl_list}
                    tau1 = phs[1].duration
                    for delta in (-step_delta, step_delta):
                        d_try = d0 + delta
                        if 1 <= d_try < eff_horizon:
                            sc = _make_sched(u_tgt=p1_base, delay=d_try, active_dur=tau1)
                            if sc is not None:
                                polish_cands.append(sc)
                        t_try = tau1 + delta
                        if 1 <= t_try <= eff_horizon - d0:
                            sc = _make_sched(u_tgt=p1_base, delay=d0, active_dur=t_try)
                            if sc is not None:
                                polish_cands.append(sc)
                if polish_cands:
                    _eval_candidates_from_t0(polish_cands)

        if early_overflow and candidates_evaluated < max_candidates:
            _eval_candidates_from_t0(early_overflow)

    # Relaxing actuator timing cannot repair an unknown tracking target.
    _require_coverage()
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
                u_lin_clamped[rc.name] = _nearest(values=rc.values, target=v_l)
        u0_dom = {rc.name: rc.projected_current for rc in ctrl_list}
        seed_actions: list[dict[str, float]] = [u_idle_raw, u0_dom, u_lin_clamped]
        seed_actions.extend(stage1_actions)
        for u_seed in seed_actions:
            sc = _build_schedule(
                u_target=u_seed,
                ctrl_list=relaxed_ctrls,
                ctrl_map=relaxed_map,
                horizon=eff_horizon,
                d=d,
                base_traj=base_traj,
                base_mask=base_mask,
                registry=reg,
                binary=binary,
                derived_controls=derived_controls,
                mutex_groups=mutex_groups,
                max_active=max_active,
                feasible_fn=feasible_fn,
                rem_mode_dwell=0,
                mode_fn=None,
                cur_mode=None,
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
                        u_mat=u_mat_fb,
                        ctrl_list=ctrl_list,
                        horizon=eff_horizon,
                        base_traj=base_traj,
                        base_mask=base_mask,
                        registry=reg,
                        binary=binary,
                        derived_controls=derived_controls,
                        coast_mask=cm_fb,
                    )
                )
        raw_fb_results = _eval_candidates_from_t0(cands=fallback_cands, fallback=True)
        evaluated_results = []
        for result in raw_fb_results:
            candidate = result.candidate
            violations = result.violated_bounds
            mixed = None
            if mixed_mutex:
                mixed = _mutex_conflicts(traj=candidate.traj, groups=mixed_mutex)
                if np.any(mixed):
                    violations += ("actuator:mutex",)
            penalty = _temporal_conflict_violation(
                cand=candidate,
                ctrl_list=ctrl_list,
                ctrl_map=ctrl_map,
                mutex_groups=mutex_groups,
                max_active=max_active,
                feasible_fn=feasible_fn,
                rem_mode_dwell=rem_mode_dwell,
                min_mode_dwell=min_mode_dwell,
                mode_fn=mode_fn,
                cur_mode=cur_mode,
                mixed_conflicts=mixed,
            )
            violation = result.cost.constraint_violation
            if math.isfinite(violation):
                violation = min(F64_MAX, violation + penalty)
            evaluated_results.append(
                replace(
                    result,
                    cost=replace(result.cost, constraint_violation=violation),
                    feasible=False,
                    violated_bounds=violations,
                )
            )

    _require_coverage()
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
    win_rollout = model.rollout(hold=win_hold, include_disturbance=include_disturbance)

    action = dict(winner.candidate.phases[0].controls)
    plan = Plan(
        action=action,
        schedule=winner.candidate.phases,
        rollout=win_rollout,
        cost=winner.cost,
        feasible=winner.feasible,
        binding_constraints=tuple(binding),
        horizon=eff_horizon,
        candidates_evaluated=candidates_evaluated,
    )
    telemetry.completed(
        operation="coupled.plan", outcome="feasible" if plan.feasible else "infeasible"
    )
    return plan


__all__ = [
    "ActuatorHistory",
    "ControlProducts",
    "ControlSpec",
    "CostBreakdown",
    "Phase",
    "Plan",
    "StateObjective",
    "plan_control",
]
