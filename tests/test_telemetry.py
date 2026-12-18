"""Public boundary checks with a caller-owned, in-memory OpenTelemetry SDK."""

from __future__ import annotations

import json
import math
import re
import zipfile
from collections.abc import Generator, Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any, cast

import numpy as np
import pytest

import echo
from echo import ControlSpec, CoupledForecaster, EnsembleForecaster, StateObjective
from echo import _fast as acceleration

_BACKENDS = ("numpy", "numba") if acceleration.available() else ("numpy",)
_README = Path(__file__).resolve().parents[1] / "README.md"
pytestmark = pytest.mark.integration


@pytest.fixture
def metrics() -> Generator[tuple[Any, Any]]:
    """Only the integration tests require Echo's development SDK dependency."""
    sdk = pytest.importorskip("opentelemetry.sdk.metrics")
    export = pytest.importorskip("opentelemetry.sdk.metrics.export")
    reader = export.InMemoryMetricReader()
    provider = sdk.MeterProvider(metric_readers=[reader], shutdown_on_exit=False)
    try:
        yield provider.get_meter(name="echo"), reader
    finally:
        provider.shutdown()


def _counts(*, reader: Any) -> dict[tuple[str, str], int]:
    data = reader.get_metrics_data()
    assert data is not None
    (resource,) = data.resource_metrics
    (scope,) = resource.scope_metrics
    (metric,) = scope.metrics
    assert metric.name == "echo.operations"
    assert metric.unit == "{call}"
    counts: dict[tuple[str, str], int] = {}
    for point in metric.data.data_points:
        assert set(point.attributes) == {"operation", "outcome"}
        assert not point.exemplars
        counts[point.attributes["operation"], point.attributes["outcome"]] = point.value
    return counts


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("layer", ["ensemble", "coupled"])
def test_recording_reports_only_fixed_outcomes(
    backend: str, layer: str, metrics: tuple[Any, Any], tmp_path: Path
) -> None:
    meter, reader = metrics
    cls = CoupledForecaster if layer == "coupled" else EnsembleForecaster
    model = cls(capacity=2, horizons=(1, 3), backend=backend)
    channel = "untrusted-name"
    model.register(name=channel)
    model.register(name="u", kind="binary")
    model.predict(delta_t=1)
    assert reader.get_metrics_data() is None

    # A sampled caller span must not attach its identifiers to any metric exemplar.
    trace = pytest.importorskip("opentelemetry.trace")
    sampled = trace.TraceFlags.SAMPLED
    span = trace.NonRecordingSpan(
        context=trace.SpanContext(
            trace_id=123, span_id=456, is_remote=False, trace_flags=trace.TraceFlags(sampled)
        )
    )
    path = tmp_path / "private-filename.npz"
    with trace.use_span(span=span), echo.record_metrics(meter=meter) as recording:
        for t in range(7):
            model.observe(timestamp=t, observations={channel: 23.125, "u": 0})
        model.observe(timestamp=7, observations={channel: None})
        expected = model.predict(delta_t=1)
        for value, reason in [(math.nan, "finite"), (2.0, "binary")]:
            with pytest.raises(ValueError, match=reason):
                model.observe(timestamp=8, observations={channel: 4.0, "u": value})
        with pytest.raises(KeyError):
            model.observe(timestamp=8, observations={"private-unknown": 0.0})
        with pytest.raises(ValueError, match="unsupported horizon"):
            model.predict(delta_t=-1)
        model.save(path=path)
        restored = cls.load(path=path, backend=backend)
        with pytest.raises(OSError):
            model.save(path=path / "nested")
        with pytest.raises(OSError):
            cls.load(path=tmp_path / "missing", backend=backend)
        with zipfile.ZipFile(file=path) as archive:
            header, closing_brace, payload = archive.read("metadata.npy").partition(b"}")
        assert closing_brace == b"}"
        with zipfile.ZipFile(file=path, mode="w") as archive:
            archive.writestr("metadata.npy", header + b" " + payload)
        with pytest.raises(ValueError, match="invalid checkpoint array header"):
            cls.load(path=path, backend=backend)
        path.write_bytes(b"malformed private archive")
        with pytest.raises(ValueError):
            cls.load(path=path, backend=backend)
        with (
            zipfile.ZipFile(file=path, mode="w") as archive,
            archive.open(name="metadata.npy", mode="w") as member,
        ):
            np.lib.format.write_array_header_1_0(
                member, {"descr": (), "shape": (), "fortran_order": False}
            )
        with pytest.raises(ValueError):
            cls.load(path=path, backend=backend)
        assert not recording.failed
    assert model.predict(delta_t=1) == restored.predict(delta_t=1) == expected
    rejected = 6 if layer == "coupled" else 0
    expected_counts = {
        ("ensemble.init", "ok"): 1,
        (f"{layer}.observe", "admitted"): 7 - rejected,
        (f"{layer}.observe", "empty"): 1,
        (f"{layer}.observe", "invalid"): 3,
        (f"{layer}.predict", "ok"): 1,
        (f"{layer}.predict", "invalid"): 1,
        (f"{layer}.save", "ok"): 1,
        (f"{layer}.save", "io_error"): 1,
        (f"{layer}.load", "ok"): 1,
        (f"{layer}.load", "io_error"): 1,
        (f"{layer}.load", "invalid"): 3,
    }
    if rejected:
        expected_counts["coupled.init", "ok"] = 1
        expected_counts[f"{layer}.observe", "rejected"] = rejected
    assert _counts(reader=reader) == expected_counts


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("layer", ["ensemble", "coupled"])
def test_malformed_reports_are_invalid_and_retryable(
    backend: str, layer: str, metrics: tuple[Any, Any]
) -> None:
    meter, reader = metrics
    cls = CoupledForecaster if layer == "coupled" else EnsembleForecaster
    model = cls(capacity=1, width=25, horizons=(1,), backend=backend)
    model.register(name="x")
    tick = 8
    for t in range(tick):
        model.observe(timestamp=t, observations={"x": 1.0})
    base = model.base if isinstance(model, CoupledForecaster) else model
    issued = base.state.issued.copy()
    cursor = model.rollout() if isinstance(model, CoupledForecaster) else None
    invalid: tuple[object, ...] = (None, [], [("x", 1.0)], "x", 0, False, np.array([1, 2]))
    with echo.record_metrics(meter=meter):
        for raw in invalid:
            # Exercise an untyped caller without coercing the incoming report.
            report = cast("Mapping[str, float | None]", raw)
            with pytest.raises(TypeError, match="observations"):
                model.observe(timestamp=tick, observations=report)
            assert base.count == tick and base.timestamp == tick - 1
    assert _counts(reader=reader) == {(f"{layer}.observe", "invalid"): len(invalid)}
    np.testing.assert_array_equal(actual=base.state.issued, desired=issued)
    if cursor is not None:
        assert cursor.at(t=0)["x"] == 1.0
    model.observe(timestamp=tick, observations=MappingProxyType({"x": 1.0}))
    model.observe(timestamp=tick + 1, observations={"x": None})
    model.observe(timestamp=tick + 2, observations={})
    assert base.count == tick + 3 and base.timestamp == tick + 2


@pytest.mark.parametrize("backend", _BACKENDS)
def test_creation_registry_and_diagnostics(backend: str, metrics: tuple[Any, Any]) -> None:
    meter, reader = metrics
    for cls in (EnsembleForecaster, CoupledForecaster):
        with echo.record_metrics(meter=meter):
            with pytest.raises(ValueError):
                cls(capacity=0, backend=backend)
            m = cls(capacity=1, backend=backend)
            with pytest.raises(ValueError):
                m.register(name="")
            m.register(name="private")
            m.retire(name="private")
            with pytest.raises(KeyError):
                m.retire(name="private")
    model = CoupledForecaster(capacity=1, backend=backend)
    model.register(name="private")
    for t in range(12):
        model.observe(timestamp=t, observations={"private": float(t)})
    with echo.record_metrics(meter=meter):
        model.observation_faults()
        model.disturbances()
        model.error(delta_t=1)
        model.skill(delta_t=1)
        model.effective_horizon()
        model.linearize()
        with pytest.raises(ValueError):
            model.effective_horizon(min_skill=0)
    counts = _counts(reader=reader)
    for layer in ("coupled", "ensemble"):
        for operation in ("init", "register", "retire"):
            for outcome in ("ok", "invalid"):
                assert counts[f"{layer}.{operation}", outcome] >= 1
    for operation in (
        "observation_faults",
        "disturbances",
        "error",
        "skill",
        "effective_horizon",
        "linearize",
    ):
        assert counts[f"coupled.{operation}", "ok"] >= 1
    assert counts["coupled.effective_horizon", "invalid"] == 1
    assert all("private" not in field for key in counts for field in key)


@pytest.mark.parametrize("backend", _BACKENDS)
def test_cursor_calls_from_an_independent_recording(backend: str, metrics: tuple[Any, Any]) -> None:
    meter, reader = metrics
    model = CoupledForecaster(capacity=1, backend=backend)
    model.register(name="private")
    for t in range(12):
        model.observe(timestamp=t, observations={"private": float(t)})
    cursor = model.rollout(hold={"private": [12.0, 13.0]})
    mask = np.array([True])
    trajectory = np.ones((1, 2, 1))
    before = model.base.state.issued.copy()
    with echo.record_metrics(meter=meter):
        assert cursor.at(t=1.5)["private"] == 12.5
        assert cursor.sample(times=[1.5])["private"] == [(1.5, 12.5)]
        cursor.fork()
        cursor.clone()
        cursor.batch(hold_mask=mask, hold_traj=trajectory)
        cursor.uncertainty(t=1, epistemic=False)
        cursor.epistemic_uncertainty(t=1)
        cursor.time_to(name="private", level=13, direction="above", max_steps=2)
        with pytest.raises(ValueError):
            cursor.at(t=cursor.max_steps + 1)
        with pytest.raises(ValueError):
            cursor.sample(times=[-1])
        with pytest.raises(KeyError):
            cursor.fork(hold={"private-unknown": 1.0})
        with pytest.raises(KeyError):
            cursor.clone(hold={"private-unknown": 1.0})
        with pytest.raises(ValueError):
            cursor.batch(hold_mask=mask, hold_traj=trajectory[0])
        with pytest.raises(ValueError):
            cursor.uncertainty(t=-1)
        with pytest.raises(ValueError):
            cursor.epistemic_uncertainty(t=-1)
        with pytest.raises(KeyError):
            cursor.time_to(name="private-unknown", level=0)
    counts = _counts(reader=reader)
    for operation in (
        "at",
        "sample",
        "fork",
        "clone",
        "batch",
        "uncertainty",
        "epistemic_uncertainty",
        "time_to",
    ):
        for outcome in ("ok", "invalid"):
            # clone delegates to fork, so both direct and nested forks count.
            assert counts[f"rollout.{operation}", outcome] == (2 if operation == "fork" else 1)
    assert all("private" not in field for key in counts for field in key)
    np.testing.assert_array_equal(actual=model.base.state.issued, desired=before)


@pytest.mark.parametrize("backend", _BACKENDS)
def test_held_reports_and_planning_are_observational(
    backend: str, metrics: tuple[Any, Any]
) -> None:
    meter, reader = metrics
    models = [
        CoupledForecaster(capacity=2, backend=backend, horizons=(1, 3), observation_guard=True)
        for _ in range(2)
    ]
    plain, measured = models
    for model in models:
        model.register(name="x")
        model.register(name="u", kind="binary")

    def train(*, model: CoupledForecaster) -> int:
        held = 0
        for t in range(160):
            phase = (t // 4) % 40
            x = 10.0 + 0.5 * min(phase, 40 - phase) + 0.05 * max(0, t - 143)
            model.observe(timestamp=t, observations={"x": x, "u": t % 2})
            held += bool(model.observation_faults())
        return held

    states = {"x": StateObjective(target=15.0)}
    controls = {"u": ControlSpec()}
    count = train(model=plain)
    assert count > 0
    reference = plain.plan(states=states, controls=controls, horizon=3)
    with echo.record_metrics(meter=meter):
        assert train(model=measured) == count
        plan = measured.plan(states=states, controls=controls, horizon=3)
        assert plan.feasible and plan.schedule == reference.schedule and plan.cost == reference.cost
        infeasible = echo.plan_control(
            model=measured, states=states, controls=controls, horizon=3, feasible_fn=lambda _: False
        )
        assert not infeasible.feasible
        with pytest.raises(ValueError):
            measured.plan(states=states, controls={}, horizon=3)
        measured.predict_from(hold={"u": 1}, at=[0, 2])
        measured.time_to(hold={"u": 0}, name="x", level=18, max_steps=3)
        measured.base.time_to_threshold(name="x", value=18)
        with pytest.raises(KeyError):
            measured.rollout(hold={"unknown": 1})

        def broken(_: int) -> float:
            raise RuntimeError("untrusted callback text")

        with pytest.raises(RuntimeError, match="untrusted callback text"):
            measured.predict_from(hold={"u": broken}, at=[1])
    assert plain.predict(delta_t=1) == measured.predict(delta_t=1)
    np.testing.assert_array_equal(
        actual=plain.base.state.issued, desired=measured.base.state.issued
    )
    counts = _counts(reader=reader)
    assert counts["coupled.observe", "held"] == count
    assert sum(v for (op, _), v in counts.items() if op == "coupled.observe") == 160
    for outcome in ("feasible", "infeasible", "invalid"):
        assert counts["coupled.plan", outcome] == 1
    assert counts["coupled.predict_from", "ok"] == 1
    assert counts["coupled.predict_from", "error"] == 1
    assert counts["coupled.time_to", "ok"] == 1
    assert counts["ensemble.time_to_threshold", "ok"] == 1
    assert counts["coupled.rollout", "invalid"] == 1
    assert counts["coupled.rollout", "ok"] > 0
    assert all("untrusted" not in field for key in counts for field in key)


def test_direct_products_count_calls_and_preserve_privacy(metrics: tuple[Any, Any]) -> None:
    meter, reader = metrics
    pairs = {"private_ab": ("private_a", "private_b"), "private_ac": ("private_a", "private_c")}
    values = {"private_a": 2.0, "private_b": 3.0, "private_c": 4.0}
    expected = {"private_ab": 6.0, "private_ac": 8.0}
    model = CoupledForecaster(capacity=5, backend="numpy")
    for name in values:
        model.register(name=name, role="control")
    helper = echo.ControlProducts(pairs=pairs)
    assert helper.derive(controls=values) == expected
    assert reader.get_metrics_data() is None
    with echo.record_metrics(meter=meter) as recording:
        echo.ControlProducts(pairs=pairs)
        with pytest.raises(ValueError):
            echo.ControlProducts(pairs={"private_alias": ("private_a", "private_a")})
        helper.register(model=model)
        with pytest.raises(ValueError):
            helper.register(model=model)
        assert helper.observations(row=values) == {**values, **expected}
        assert helper.derive(controls=values) == expected
        assert helper.hold(values=values) == {**values, **expected}
        with pytest.raises(ValueError):
            helper.observations(row=expected)
        with pytest.raises(KeyError):
            helper.derive(controls={})
        with pytest.raises(ValueError):
            helper.hold(values=expected)
        assert not recording.failed
    helper.hold(values=values)
    counts = {
        (f"products.{operation}", outcome): 1
        for operation in ("init", "register", "observations", "derive", "hold")
        for outcome in ("ok", "invalid")
    }
    # One public registration on each model layer for each configured pair.
    counts["coupled.register", "ok"] = counts["ensemble.register", "ok"] = len(pairs)
    assert _counts(reader=reader) == counts


def test_direct_control_validation_and_queries(metrics: tuple[Any, Any]) -> None:
    meter, reader = metrics
    model = CoupledForecaster(capacity=2, backend="numpy")
    model.register(name="private_state")
    model.register(name="private_control", kind="binary")
    model.observe(timestamp=0, observations={"private_state": 1.0, "private_control": 0.0})
    linear = model.linearize()
    times, values = np.array([0.0, 1.0, 2.0]), np.array([0.0, 2.0, 0.0])
    with echo.record_metrics(meter=meter) as recording:
        StateObjective(target=1.0)
        ControlSpec(values=(0.0, 1.0))
        echo.ActuatorHistory(current={"private_control": 0.0})
        echo.Phase(duration=1, controls={"private_control": 0.0})
        with pytest.raises(ValueError):
            StateObjective(target=math.nan)
        with pytest.raises(ValueError):
            ControlSpec(min_active_dwell=-1)
        with pytest.raises(ValueError):
            echo.ActuatorHistory(dwell_steps={"private_control": -1})
        with pytest.raises(ValueError):
            echo.Phase(duration=0, controls={})
        assert echo.first_passage(knots_t=times, knots_y=values, level=1, direction="above") == 0.5
        with pytest.raises(ValueError):
            echo.first_passage(knots_t=times, knots_y=values, level=1, direction="private")
        for query in (linear.step_response, linear.impulse_response):
            assert query(steps=2).shape[0] == 2
            with pytest.raises(ValueError):
                query(steps=-1)
        assert not recording.failed
    counts = {
        (operation, outcome): 1
        for operation in (
            "state_objective.init",
            "control_spec.init",
            "actuator_history.init",
            "phase.init",
            "fusion.first_passage",
            "linear.step_response",
        )
        for outcome in ("ok", "invalid")
    }
    # Step response delegates to impulse response on both paths.
    counts["linear.impulse_response", "ok"] = counts["linear.impulse_response", "invalid"] = 2
    assert _counts(reader=reader) == counts


def test_planning_skips_per_candidate_measurements(metrics: tuple[Any, Any]) -> None:
    meter, reader = metrics
    model = CoupledForecaster(capacity=4, backend="numpy")
    model.register(name="x")
    for name in ("a", "b"):
        model.register(name=name, kind="binary")
    products = echo.ControlProducts(pairs={"ab": ("a", "b")})
    products.register(model=model)
    startup_reports = 7  # Establish a real state beyond startup quarantine.
    for tick in range(startup_reports):
        model.observe(timestamp=tick, observations={"x": 1.0, "a": 0, "b": 0, "ab": 0})
    states = {"x": StateObjective(target=1.5)}
    controls = {"a": ControlSpec(), "b": ControlSpec()}
    with echo.record_metrics(meter=meter):
        plan = model.plan(
            states=states, controls=controls, derived_controls=products.derive, horizon=3
        )
        assert plan.feasible and plan.schedule
        with pytest.raises(ValueError):
            model.plan(states=states, controls={}, horizon=3)
        assert products.derive(controls={"a": 1.0, "b": 1.0}) == {"ab": 1.0}
        echo.Phase(duration=1, controls={})
    counts = _counts(reader=reader)
    assert counts["coupled.plan", "feasible"] == counts["coupled.plan", "invalid"] == 1
    assert counts["products.derive", "ok"] == counts["phase.init", "ok"] == 1


def test_counter_failure_and_scope_cleanup(
    metrics: tuple[Any, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    meter, reader = metrics
    model = EnsembleForecaster(capacity=1, backend="numpy")
    model.register(name="x")

    def fail(**_: object) -> None:
        raise RuntimeError("failed delivery")

    with echo.record_metrics(meter=meter) as outer:
        with echo.record_metrics(meter=meter) as inner, monkeypatch.context() as patch:
            patch.setattr(inner.counter, "add", fail)
            model.observe(timestamp=0, observations={"x": 5})
            assert inner.failed and not outer.failed
        assert model.predict(delta_t=0) == {"x": 5.0}
        with (
            pytest.raises(ValueError, match="unsupported horizon"),
            echo.record_metrics(meter=meter) as broken,
            monkeypatch.context() as patch,
        ):
            patch.setattr(broken.counter, "add", fail)
            model.predict(delta_t=-1)
        assert broken.failed
        model.predict(delta_t=0)
    model.predict(delta_t=0)
    assert _counts(reader=reader) == {("ensemble.predict", "ok"): 2}


def test_readme_examples_and_checkpoint_versions(tmp_path: Path) -> None:
    """Execute the checked-in examples with each CI environment's default backend."""
    readme = _README.read_text(encoding="utf-8")
    quickstart, products, _ = re.findall(r"```python\n(.*?)```", readme, flags=re.DOTALL)
    for source in (quickstart, products):
        scope: dict[str, object] = {}
        exec(compile(source=source, filename="README.md", mode="exec"), scope)
        model, plan = scope["model"], scope["plan"]
        assert isinstance(model, CoupledForecaster) and model.backend == _BACKENDS[-1]
        assert isinstance(plan, echo.Plan) and plan.feasible
        assert model.predict(delta_t=1)["x_a"] is not None

    for cls in (EnsembleForecaster, CoupledForecaster):
        path = tmp_path / f"{cls.__name__}.npz"
        cls(capacity=1).save(path=path)
        with np.load(file=path, allow_pickle=False) as archive:
            metadata = json.loads(s=str(archive["metadata"]))
            assert f"| `{metadata['format']}` v{metadata['format_version']} |" in readme


def test_readme_metrics_example() -> None:
    pytest.importorskip("opentelemetry.sdk.metrics")
    readme = _README.read_text(encoding="utf-8")
    source = re.findall(r"```python\n(.*?)```", readme, flags=re.DOTALL)[-1]
    exec(compile(source=source, filename="README.md", mode="exec"), {})
