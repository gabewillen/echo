"""Sparse interactions share a definition across learning and counterfactuals."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pytest

import echo._fast as acceleration
from echo import ControlProducts, ControlSpec, CoupledForecaster, StateObjective, record_metrics


def test_register_products_checks_all_inputs_before_adding_slots() -> None:
    model = CoupledForecaster(capacity=4, max_capacity=5)
    model.register("x")
    model.register(name="a", kind="binary")
    model.register(name="b", kind="binary")
    model.register(name="c", kind="real", role="control")
    before = dict(model.registry)
    with pytest.raises(ValueError, match="control role"):
        ControlProducts({"ab": ("a", "b"), "ax": ("a", "x")}).register(model)
    with pytest.raises(KeyError, match="unknown"):
        ControlProducts({"ab": ("a", "b"), "other": ("a", "unknown")}).register(model)
    with pytest.raises(ValueError, match="capacity"):
        ControlProducts({"ab": ("a", "b"), "ac": ("a", "c")}).register(model)
    with pytest.raises(ValueError, match="already exists"):
        ControlProducts({"x": ("a", "b")}).register(model)
    for duplicate in (("a", "b"), ("b", "a")):
        with pytest.raises(ValueError, match="duplicate control product"):
            ControlProducts({"ab": ("a", "b"), "alias": duplicate})
    assert model.registry == before

    products = ControlProducts({"ac": ("a", "c")})
    products.register(model)
    assert model.channel_roles["ac"] == "control"
    assert not model.base.binary[model.registry["ac"]]
    assert len(model.registry) == 5
    with pytest.raises(ValueError, match="already exists"):
        products.register(model)
    with pytest.raises(ValueError, match="distinct"):
        ControlProducts({"ab": ("a", "b"), "abc": ("ab", "c")})


@pytest.mark.parametrize("backend", ("numpy", "numba") if acceleration.available() else ("numpy",))
@pytest.mark.parametrize("fault_site", ("echo.coupled.resize_state", "echo.ensemble.resize_state"))
def test_register_products_rolls_back_when_later_growth_fails(
    backend: str, fault_site: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = CoupledForecaster(capacity=4, backend=backend, observation_guard=True)
    for name in ("a", "b", "c"):
        model.register(name=name, kind="binary", role="control")
    products = ControlProducts({"ab": ("a", "b"), "ac": ("a", "c")})
    registry = model.registry
    before = dict(registry)
    binary = model.base.binary.copy()
    roles = model.base.roles.copy()
    base_state = model.base.state
    coupled_state = model.extra
    fusion_state = model.fusion

    def fail_growth(*args: object, **kwargs: object) -> None:
        raise MemoryError("injected second-slot allocation failure")

    with monkeypatch.context() as patch:
        patch.setattr(fault_site, fail_growth)
        with pytest.raises(MemoryError, match="second-slot"):
            products.register(model)

    assert registry == before == model.registry
    assert np.array_equal(model.base.binary, binary)
    assert np.array_equal(model.base.roles, roles)
    assert model.base.state is base_state
    assert model.extra is coupled_state
    assert model.fusion is fusion_state
    assert len(model.base.binary) == 4
    products.register(model)
    assert set(model.registry) == {*before, "ab", "ac"}
    assert len(model.base.binary) >= 5


def test_products_require_known_values_and_never_overwrite_reports() -> None:
    products = ControlProducts({"ab": ("a", "b")})
    row = {"a": 3.0, "x": 9.0}
    assert products.observations(row) == {**row, "ab": None}
    assert products.observations({**row, "b": None})["ab"] is None
    assert "ab" not in row
    for expand in (products.hold, products.derive):
        with pytest.raises(KeyError, match="b"):
            expand(row)
    for transform in (products.observations, products.hold, products.derive):
        with pytest.raises(ValueError, match="already exists"):
            transform({**row, "b": 0.1, "ab": 1.0})
        with pytest.raises(ValueError, match="finite"):
            transform({"a": 1e300, "b": 1e300})
    controls = {"a": 2.0, "b": -3.0}
    assert products.observations(controls) == products.hold(controls) == {**controls, "ab": -6.0}
    assert products.derive(controls) == {"ab": -6.0}


class _DefaultingMapping(Mapping[str, float]):
    """Missing lookups, including membership checks, report a default value."""

    def __init__(self, *, entries: Mapping[str, float]) -> None:
        self.entries = entries

    def __getitem__(self, key: str) -> float:
        return self.entries.get(key, 1.0)

    def __iter__(self) -> Iterator[str]:
        return iter(self.entries)

    def __len__(self) -> int:
        return len(self.entries)


@pytest.mark.parametrize(("present", "missing"), [("a", "b"), ("b", "a")])
@pytest.mark.parametrize("proxy", [False, True])
def test_product_factors_must_be_explicit(present: str, missing: str, proxy: bool) -> None:
    products = ControlProducts(pairs={"ab": ("a", "b")})

    def unexpected_default() -> float:
        pytest.fail("product lookup invoked a missing-key factory")

    for extra in ({}, {missing: 0}, {"ab": 0}):
        entries = {present: 3, **extra}
        mappings: tuple[Mapping[str, float], ...] = (
            defaultdict(unexpected_default, entries),
            Counter(entries),
            _DefaultingMapping(entries=entries),
        )
        for source in mappings:
            values = MappingProxyType(source) if proxy else source
            if "ab" in entries:
                for transform in (products.observations, products.hold, products.derive):
                    with pytest.raises(ValueError, match="already exists"):
                        transform(values)
            elif missing in entries:
                expanded = {**entries, "ab": 0.0}
                assert products.observations(row=values) == expanded
                assert products.hold(values=values) == expanded
                assert products.derive(controls=values) == {"ab": 0.0}
            else:
                assert products.observations(row=values) == {**entries, "ab": None}
                with pytest.raises(KeyError, match=missing):
                    products.hold(values=values)
                with pytest.raises(KeyError, match=missing):
                    products.derive(controls=values)
            assert dict(source) == entries


@pytest.mark.integration
def test_missing_product_commands_count_as_invalid() -> None:
    sdk = pytest.importorskip("opentelemetry.sdk.metrics")
    export = pytest.importorskip("opentelemetry.sdk.metrics.export")
    reader = export.InMemoryMetricReader()
    provider = sdk.MeterProvider(metric_readers=[reader], shutdown_on_exit=False)
    products = ControlProducts(pairs={"ab": ("a", "b")})
    controls = defaultdict(float, a=3.0)
    try:
        with record_metrics(meter=provider.get_meter(name="echo")):
            with pytest.raises(KeyError, match="b"):
                products.derive(controls=controls)
            with pytest.raises(KeyError, match="b"):
                products.hold(values=controls)
            assert products.observations(row=controls)["ab"] is None
            assert products.derive(controls=Counter(a=3, b=0)) == {"ab": 0.0}
        assert dict(controls) == {"a": 3.0}
        (resource,) = reader.get_metrics_data().resource_metrics
        (scope,) = resource.scope_metrics
        (metric,) = scope.metrics
        assert metric.name == "echo.operations"
        counts = {
            (point.attributes["operation"], point.attributes["outcome"]): point.value
            for point in metric.data.data_points
        }
        assert counts == {
            ("products.derive", "invalid"): 1,
            ("products.derive", "ok"): 1,
            ("products.hold", "invalid"): 1,
            ("products.observations", "ok"): 1,
        }
    finally:
        provider.shutdown()


def test_product_paths_match_scalar_sequence_and_lazy_hold_rules() -> None:
    products = ControlProducts({"ab": ("a", "b"), "ac": ("a", "c")})
    a = np.array([0.0, 2.0])
    calls: list[int] = []

    def c(k: int) -> float:
        calls.append(k)
        return 0.1 * k

    paths = products.hold({"a": a, "b": [1, 2, 3], "c": c, "ext": 9.0})
    assert calls == []
    a[:] = 100.0
    assert paths["a"] == (0.0, 2.0)
    assert paths["ab"] == (0.0, 4.0, 6.0)
    assert paths["ext"] == 9.0
    ac = paths["ac"]
    assert callable(ac)
    assert [ac(k) for k in (1, 2, 10)] == pytest.approx([0.0, 0.4, 2.0])
    assert calls == [1, 2, 10]
    with pytest.raises(ValueError, match="non-empty"):
        products.hold({"a": [], "b": 1.0, "c": 0.0})
    with pytest.raises(ValueError, match="1-D"):
        products.hold({"a": np.zeros((2, 3)), "b": 1.0, "c": 0.0})
    broken = products.hold({"a": 1, "b": 1, "c": lambda k: 2.0 if k == 1 else np.nan})["ac"]
    valid_step, invalid_step = 1, 2
    assert callable(broken) and broken(valid_step) == 2.0
    with pytest.raises(ValueError, match="finite"):
        broken(invalid_step)


@pytest.mark.parametrize("pairs", [{}, {"ab": ("a", "b")}])
def test_products_snapshot_independent_sequences_and_retain_pure_functions(
    pairs: dict[str, tuple[str, str]],
) -> None:
    products = ControlProducts(pairs=pairs)
    independent = [1.0, 2.0]
    array = np.array(independent)
    calls: list[int] = []

    def constant(step: int) -> float:
        calls.append(step)
        return 3.0

    paths = products.hold(
        values={"a": 2.0, "b": constant, "list": independent, "array": array, "fn": constant}
    )
    independent[1] = 8.0
    array[1] = 9.0
    assert paths["list"] == paths["array"] == (1.0, 2.0)
    assert paths["fn"] is constant and not calls
    model = CoupledForecaster(capacity=6, backend="numpy")
    for name in ("a", "b", "list", "array", "fn"):
        model.register(name=name, role="control")
    products.register(model=model)
    model.observe(timestamp=0, observations={})
    point = model.rollout(hold=paths).at(t=2)
    assert point["list"] == point["array"] == 2.0
    assert point["fn"] == 3.0 and calls
    if pairs:
        assert point["ab"] == 6.0


@pytest.mark.integration
def test_gated_control_forecasts_plans_and_reload(tmp_path: Path) -> None:
    """A change in a can affect x only while b is active."""
    products = ControlProducts({"ab": ("a", "b")})

    def effect(forecaster: CoupledForecaster, expanded: bool) -> tuple[float, float]:
        def at(a: float, b: float) -> float:
            inputs = {"a": a, "b": b}
            hold = products.hold(inputs) if expanded else inputs
            value = forecaster.rollout(hold=hold, include_disturbance=False).at(t=20)["x"]
            assert value is not None
            return value

        return at(a=1, b=1) - at(a=1, b=0), abs(at(a=1, b=0) - at(a=0, b=0))

    outcomes: dict[str, tuple[float, float]] = {}
    for backend in ("numpy", "numba") if acceleration.available() else ("numpy",):
        plain = CoupledForecaster(capacity=4, backend=backend)
        model = CoupledForecaster(capacity=4, backend=backend)
        for m in (plain, model):
            m.register("x")
            m.register(name="a", kind="binary")
            m.register(name="b", kind="binary")
        products.register(model)
        assert model.base.binary[model.registry["ab"]]
        x = 4.0
        for t in range(480):
            a, b = (t // 11) % 2, (t // 17) % 2
            x += 0.3 * a * b - 0.04 * x
            report = {"x": x, "a": float(a), "b": float(b)}
            plain.observe(timestamp=t, observations=report)
            model.observe(timestamp=t, observations=products.observations(report))

        baseline, leak = effect(forecaster=plain, expanded=False)
        gap, spurious = outcomes[backend] = effect(forecaster=model, expanded=True)
        expected = 0.3 * (1.0 - 0.96**20) / 0.04
        assert abs(expected - gap) < 0.5 * abs(expected - baseline)
        assert spurious < 0.25 * leak

        varied = products.hold({"a": lambda k: k % 2, "b": [0, 0, 1]})
        explicit = {"a": [1, 0, 1, 0, 1], "b": [0, 0, 1], "ab": [0, 0, 1, 0, 1]}
        assert model.rollout(varied).at(t=5) == model.rollout(explicit).at(t=5)

        plan = model.plan(
            states={"x": StateObjective(target=3.0)},
            controls={"a": ControlSpec(), "b": ControlSpec()},
            derived_controls=products.derive,
            horizon=15,
        )
        assert plan.feasible
        for phase in plan.schedule:
            u = phase.controls
            assert u["ab"] == u["a"] * u["b"]
        inputs = {
            k: [phase.controls[k] for phase in plan.schedule for _ in range(phase.duration)]
            for k in ("a", "b")
        }
        scenario = model.rollout(products.hold(inputs))
        assert scenario.sample([1, 5, 15]) == plan.rollout.sample([1, 5, 15])

        path = tmp_path / f"products-{backend}.npz"
        model.save(path)
        restored = CoupledForecaster.load(path=path, backend="numpy")
        assert effect(forecaster=restored, expanded=True) == pytest.approx(
            (gap, spurious), rel=1e-6
        )
    if "numba" in outcomes:
        assert outcomes["numba"] == pytest.approx(outcomes["numpy"], rel=1e-6)
