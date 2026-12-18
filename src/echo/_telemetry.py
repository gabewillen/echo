"""Opt-in OpenTelemetry counters for the public Python API. No model state is retained."""

from __future__ import annotations

from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from importlib import import_module
from typing import Any, Literal, Protocol

type _Operation = Literal[
    "products.init",
    "products.register",
    "products.observations",
    "products.derive",
    "products.hold",
    "state_objective.init",
    "control_spec.init",
    "actuator_history.init",
    "phase.init",
    "fusion.first_passage",
    "linear.impulse_response",
    "linear.step_response",
    "ensemble.init",
    "ensemble.register",
    "ensemble.retire",
    "coupled.init",
    "coupled.register",
    "coupled.retire",
    "coupled.observation_faults",
    "coupled.disturbances",
    "coupled.error",
    "coupled.skill",
    "coupled.effective_horizon",
    "coupled.linearize",
    "rollout.init",
    "rollout.fork",
    "rollout.clone",
    "rollout.sample",
    "rollout.at",
    "rollout.batch",
    "rollout.uncertainty",
    "rollout.epistemic_uncertainty",
    "rollout.time_to",
    "ensemble.observe",
    "ensemble.predict",
    "ensemble.time_to_threshold",
    "ensemble.save",
    "ensemble.load",
    "coupled.observe",
    "coupled.predict",
    "coupled.predict_from",
    "coupled.rollout",
    "coupled.time_to",
    "coupled.plan",
    "coupled.save",
    "coupled.load",
]
type _Outcome = Literal[
    "ok",
    "empty",
    "admitted",
    "rejected",
    "held",
    "feasible",
    "infeasible",
    "invalid",
    "io_error",
    "error",
]


# Keep the optional SDK out of the import graph, including for typed NumPy-only clients.
class _Counter(Protocol):
    def add(self, *, amount: int, attributes: Mapping[str, str], context: Any) -> None: ...


class _Meter(Protocol):
    def create_counter(self, *, name: str, unit: str, description: str) -> _Counter: ...


class _Recording:
    def __init__(self, *, meter: _Meter) -> None:
        self.counter = meter.create_counter(
            name="echo.operations",
            unit="{call}",
            description="Completed Echo Python operations by boundary and outcome.",
        )
        # Some SDKs fall back to the ambient span when the context is empty.
        # A detached invalid span prevents correlation with caller trace identifiers.
        trace = import_module("opentelemetry.trace")
        self.context: object = trace.set_span_in_context(
            span=trace.INVALID_SPAN, context=import_module("opentelemetry.context").Context()
        )
        self.failed = False


_active = ContextVar[_Recording | None]("echo_metrics", default=None)
# A planner can derive products and construct phases for every candidate. Only the
# plan outcome counts that work. A separate recording in a callback stays independent.
_planning = ContextVar[_Recording | None]("echo_planning", default=None)


@contextmanager
def record_metrics(*, meter: _Meter) -> Generator[_Recording]:
    """Count operations in this execution context using a caller-owned OpenTelemetry meter.

    Enter at application setup. Supply a nonblocking, thread-safe meter and keep
    its provider alive for the scope and any tasks inheriting it. No provider is
    configured or shut down here. Setup errors propagate. A counter write failure
    sets the yielded recording's ``failed`` flag and disables further writes in it
    without changing a model result or exception. Nested scopes restore the outer
    recording on exit. See the Python API contract in README.md for dimensions.
    """
    if not isinstance(meter, import_module("opentelemetry.metrics").Meter):
        raise TypeError("meter must be an OpenTelemetry Meter")
    recording = _Recording(meter=meter)
    token = _active.set(recording)
    try:
        yield recording
    finally:
        _active.reset(token)


def enabled() -> bool:
    recording = _active.get()
    return recording is not None and not recording.failed


def observed(
    *,
    operation: Literal["ensemble.observe", "coupled.observe"],
    present: int,
    admitted: int,
    held: bool = False,
) -> None:
    """Count one tick. A held report takes precedence over other admission decisions."""
    if held:
        outcome = "held"
    elif not present:
        outcome = "empty"
    elif admitted < present:
        outcome = "rejected"
    else:
        outcome = "admitted"
    completed(operation=operation, outcome=outcome)


def completed(*, operation: _Operation, outcome: _Outcome) -> None:
    recording = _active.get()
    if recording is None or recording.failed:
        return
    try:
        recording.counter.add(
            amount=1,
            attributes={"operation": operation, "outcome": outcome},
            context=recording.context,
        )
    except Exception:
        # Delivery is best effort. Neither report the SDK exception nor mask the caller's.
        recording.failed = True


def measured[**P, R](
    *, operation: _Operation, success: _Outcome | None = "ok"
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Pass through the original signature. With success=None the owner records its decision."""

    candidate_work = operation in ("products.derive", "phase.init")

    def decorate(function: Callable[P, R]) -> Callable[P, R]:
        @wraps(function)
        def invoke(*args: P.args, **kwargs: P.kwargs) -> R:
            recording = _active.get()
            if recording is None or recording.failed:
                return function(*args, **kwargs)
            if candidate_work and _planning.get() is recording:
                return function(*args, **kwargs)
            token = _planning.set(recording) if operation == "coupled.plan" else None
            try:
                result = function(*args, **kwargs)
            except (KeyError, TypeError, ValueError, OverflowError):
                completed(operation=operation, outcome="invalid")
                raise
            except OSError:
                completed(operation=operation, outcome="io_error")
                raise
            except Exception:
                completed(operation=operation, outcome="error")
                raise
            finally:
                if token is not None:
                    _planning.reset(token)
            if success is not None:
                completed(operation=operation, outcome=success)
            return result

        return invoke

    return decorate
