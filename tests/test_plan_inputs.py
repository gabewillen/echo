"""Planner inputs may constrain a candidate, never replace its scored state or action."""

from __future__ import annotations

import math
import sys
from collections import UserDict
from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
from dataclasses import replace
from functools import partial
from types import MappingProxyType
from typing import Never, cast

import numpy as np
import pytest

import echo._fast as acceleration
import echo.control as control
import echo.fusion as fusion
from echo import (
    ActuatorHistory,
    ControlProducts,
    ControlSpec,
    CoupledForecaster,
    Phase,
    Plan,
    StateObjective,
)
from echo.fusion import HoldValue


@pytest.fixture(
    scope="module", params=["numpy", "numba"] if acceleration.available() else ["numpy"]
)
def model(request: pytest.FixtureRequest) -> CoupledForecaster:
    model = CoupledForecaster(capacity=6, backend=request.param)
    assert model.backend == request.param
    model.register(name="x")
    model.register(name="a", kind="binary")
    model.register(name="b", kind="real", role="control")
    model.register(name="e", role="exogenous")
    model.register(name="ref", role="sink")
    model.register(name="gone", kind="binary")
    for t in range(40):
        model.observe(
            timestamp=t,
            observations={"x": 4 + 0.01 * t, "a": 0, "b": 0, "e": 3, "ref": 1, "gone": 1},
        )
    model.retire(name="gone")
    model.register(name="cold", role="sink")
    return model


def _fixed(
    model: CoupledForecaster,
    obj: StateObjective | None = None,
    *,
    derived_controls: Callable[[Mapping[str, float]], Mapping[str, float]] | None = None,
    exogenous: Mapping[str, HoldValue] | None = None,
    feasible_fn: Callable[[Mapping[str, float]], bool] | None = None,
    mode_fn: Callable[[Mapping[str, float]], bool] | None = None,
) -> Plan:
    return model.plan(
        states={"x": obj or StateObjective(target=9)},
        controls={"a": ControlSpec(values=(0.0,))},
        horizon=5,
        max_candidates=4,
        derived_controls=derived_controls,
        exogenous=exogenous,
        feasible_fn=feasible_fn,
        mode_fn=mode_fn,
        min_mode_dwell=4 if mode_fn else 0,
    )


@pytest.mark.parametrize("name", ["x", "a", "e", "ref", "cold"])
def test_derived_outputs_must_be_separate_controls(model: CoupledForecaster, name: str) -> None:
    with pytest.raises(ValueError, match="derived"):
        _fixed(model=model, derived_controls=lambda _: {name: 1.0})


def test_derived_validation_runs_for_later_candidates(model: CoupledForecaster) -> None:
    with pytest.raises(ValueError, match="derived"):
        model.plan(
            states={"x": StateObjective(target=9)},
            controls={"a": ControlSpec()},
            derived_controls=lambda u: {"b": 1.0} if u["a"] else {},
            exogenous={"b": 0.0},
            horizon=5,
        )
    with pytest.raises(ValueError, match="derived"):
        model.plan(
            states={"b": StateObjective(target=1)},
            controls={"a": ControlSpec()},
            derived_controls=lambda _: {"b": 1.0},
            horizon=5,
        )


@pytest.mark.parametrize("name", ["x", "a"])
def test_holds_cannot_override_objectives_or_actions(model: CoupledForecaster, name: str) -> None:
    with pytest.raises(ValueError, match="exogenous"):
        _fixed(model=model, exogenous={name: 1.0})


@pytest.mark.parametrize("raises", [False, True])
def test_mapping_entries_determine_scenarios_and_plan_reservations(
    model: CoupledForecaster, raises: bool
) -> None:
    class Entries[T](UserDict[str, T]):
        def __bool__(self) -> bool:
            if raises:
                raise AssertionError("mapping truth value queried")
            return False

    assert model.predict_from(hold=Entries[float](), at=[1]) == model.predict_from(hold={}, at=[1])
    values: tuple[HoldValue, ...] = (9.0, (9.0, 4.0), lambda _: 9.0)
    for value in values:
        hold = Entries({"x": value})
        expected = model.predict_from(hold=dict(hold), at=[1, 2])
        assert model.predict_from(hold=hold, at=[1, 2]) == expected
        assert model.rollout(hold=hold).sample(times=[1, 2]) == expected
        assert model.rollout().fork(hold=hold).at(t=1)["x"] == 9.0
        crossing = model.time_to(hold=dict(hold), name="x", level=6.0, direction="above")
        assert model.time_to(hold=hold, name="x", level=6.0, direction="above") == crossing
    for name in ("x", "a"):
        with pytest.raises(ValueError, match="exogenous"):
            _fixed(model=model, exogenous=Entries({name: _unexpected_work}))
    with pytest.raises(ValueError, match="derived"):
        _fixed(model=model, exogenous=Entries({"b": 1.0}), derived_controls=lambda _: {"b": 0.0})

    plain = _fixed(model=model, exogenous={"b": 1.0})
    plan = model.plan(
        states=Entries({"x": StateObjective(target=9)}),
        controls=Entries({"a": ControlSpec(values=(0.0,))}),
        exogenous=Entries({"b": 1.0}),
        u_current=Entries({"a": 0.0}),
        actuator_state=ActuatorHistory(current=Entries({"a": 0.0})),
        derived_controls=lambda _: Entries[float](),
        horizon=5,
        max_candidates=4,
    )
    assert plan.schedule == plain.schedule and plan.cost == plain.cost
    assert plan.rollout.at(t=1)["b"] == 1.0
    products = ControlProducts(pairs=Entries({"ab": ("a", "b")}))
    inputs = Entries({"a": 1.0, "b": 2.0})
    assert products.hold(values=inputs)["ab"] == 2.0
    assert products.observations(row=inputs)["ab"] == 2.0
    assert products.derive(controls=inputs) == {"ab": 2.0}


@pytest.mark.parametrize("invalid", [None, [], [("a", 0)], "", 0, False, np.array([1, 2])])
def test_product_history_and_planning_mappings_precede_use_and_callbacks(
    model: CoupledForecaster, invalid: object
) -> None:
    # An untyped input must fail the container check before any entry is inspected.
    bad = cast("Mapping[str, Never]", invalid)
    products = ControlProducts(pairs={"ab": ("a", "b")})
    plan = partial(
        model.plan,
        states={"x": StateObjective(target=_unexpected_work)},
        controls={"a": ControlSpec()},
        feasible_fn=_unexpected_work,
        horizon=1,
    )
    for run in (
        lambda: ControlProducts(pairs=bad),
        lambda: products.observations(row=bad),
        lambda: products.derive(controls=bad),
        lambda: products.hold(values=bad),
        lambda: ActuatorHistory(current=bad),
        lambda: ActuatorHistory(dwell_steps=bad),
        lambda: ActuatorHistory(coast_remaining=bad),
        lambda: plan(states=bad),
        lambda: plan(controls=bad),
        lambda: plan(derived_controls=lambda _: bad),
    ):
        with pytest.raises(TypeError, match="mapping"):
            run()
    if invalid is not None:
        with pytest.raises(TypeError, match="exogenous"):
            plan(exogenous=bad)
        with pytest.raises(TypeError, match="u_current"):
            plan(u_current=bad)


def test_planner_requires_typed_objectives_controls_and_history(model: CoupledForecaster) -> None:
    # Model an untyped caller passing plain dictionaries instead of the records.
    raw: object = {}
    plan = partial(
        model.plan,
        states={"x": StateObjective(target=_unexpected_work)},
        controls={"a": ControlSpec()},
        derived_controls=_unexpected_work,
        horizon=1,
    )
    with pytest.raises(TypeError, match="StateObjective"):
        plan(states={"x": cast(StateObjective, raw)})
    with pytest.raises(TypeError, match="ControlSpec"):
        plan(controls={"a": cast(ControlSpec, raw)})
    with pytest.raises(TypeError, match="ActuatorHistory"):
        plan(actuator_state=cast(ActuatorHistory, raw))


@pytest.mark.parametrize("name", ["missing", "gone"])
def test_unknown_and_retired_inputs_are_rejected_after_reuse(
    model: CoupledForecaster, name: str
) -> None:
    with pytest.raises(KeyError):
        _fixed(model=model, exogenous={name: 1})
    with pytest.raises(KeyError):
        _fixed(model=model, derived_controls=lambda _: {name: 1})


def test_nonfinite_inputs_are_rejected(model: CoupledForecaster) -> None:
    with pytest.raises(ValueError, match="finite"):
        _fixed(model=model, derived_controls=lambda _: {"b": math.nan})
    with pytest.raises(ValueError, match="finite"):
        _fixed(model=model, exogenous={"b": lambda k: 0.0 if k == 1 else math.inf})


@pytest.mark.parametrize("callback", ["mode_fn", "feasible_fn"])
def test_predicates_cannot_mutate_schedules(model: CoupledForecaster, callback: str) -> None:
    def mutate(values: Mapping[str, float]) -> bool:
        cast("dict[str, float]", values).update(a=1.0, x=9.0)
        return True

    plain = _fixed(model=model)
    result = (
        _fixed(model=model, mode_fn=mutate)
        if callback == "mode_fn"
        else _fixed(model=model, feasible_fn=mutate)
    )
    assert result.feasible
    assert result.action == {"a": 0.0}
    assert result.schedule == plain.schedule
    assert result.cost == plain.cost
    assert result.rollout.at(t=5) == plain.rollout.at(t=5)


@pytest.mark.parametrize("name", ["ref", "cold"])
def test_held_reference_supplies_the_target_even_before_first_observation(
    model: CoupledForecaster, name: str
) -> None:
    path = [9.0, 8.0]
    held = {name: path}
    ref = _fixed(model=model, obj=StateObjective(reference_channel=name), exogenous=held)
    explicit = _fixed(model=model, obj=StateObjective(target=path), exogenous=held)
    assert ref.schedule == explicit.schedule
    assert ref.cost == explicit.cost
    assert [ref.rollout.at(t=k)[name] for k in range(1, 6)] == [9, 8, 8, 8, 8]


@pytest.mark.parametrize("target", [1e160, 1e308])
def test_nonfinite_tracking_is_infeasible_but_zero_weight_is_ignored(
    model: CoupledForecaster, target: float
) -> None:
    with np.errstate(over="raise", invalid="raise"):
        bad = _fixed(model=model, obj=StateObjective(target=target))
        ignored = _fixed(model=model, obj=StateObjective(target=target, weight=0))
    assert not bad.feasible and math.isinf(bad.cost.total)
    assert "cost:nonfinite" in bad.binding_constraints
    assert ignored.feasible and ignored.cost.total == 0


def test_extreme_objective_respects_finite_weights(model: CoupledForecaster) -> None:
    with np.errstate(over="raise", invalid="raise"):
        weighted = _fixed(model=model, obj=StateObjective(target=1e160, weight=1e-160))
        linear = _fixed(model=model, obj=StateObjective(target=1e160, power=1))
        mixed = model.plan(
            states={
                "x": StateObjective(target=1e160, weight=1e-160),
                "e": StateObjective(power=1),
            },
            controls={"a": ControlSpec(values=(0.0,))},
            horizon=5,
        )
    assert weighted.feasible
    assert weighted.cost.total == pytest.approx(linear.cost.total)
    assert mixed.feasible and mixed.cost.total == pytest.approx(linear.cost.total)


def test_overflowing_effort_does_not_abort_a_valid_alternative(model: CoupledForecaster) -> None:
    result = model.plan(
        states={"x": StateObjective(target=4.0)},
        controls={"b": ControlSpec(values=(0.0, 2.0), effort_cost=1, effort_power=2048)},
        horizon=4,
    )
    assert result.feasible and math.isfinite(result.cost.total)
    assert result.action == {"b": 0.0}


@pytest.mark.parametrize(
    ("held", "feasible"), [(0.0, True), (1.0, False), ([0.0, 1.0, 0.0], False)]
)
def test_mutex_uses_each_tick_of_a_held_command(
    model: CoupledForecaster, held: HoldValue, feasible: bool
) -> None:
    plan = model.plan(
        states={"x": StateObjective(target=1.0)},
        controls={"a": ControlSpec(min_active_dwell=10)},
        actuator_state=ActuatorHistory(current={"a": 1.0}, dwell_steps={"a": 1}),
        exogenous={"b": held},
        mutex_groups=(("a", "b"),),
        horizon=3,
    )
    assert plan.feasible is feasible
    if feasible:
        assert plan.action == {"a": 1.0}
    else:
        assert plan.cost.constraint_violation > 0
        assert "actuator:mutex" in plan.binding_constraints


class _SpecDefaults(Mapping[str, ControlSpec]):
    """Supply a default through get alone or through both get and membership."""

    def __init__(self, *, entries: dict[str, ControlSpec], implicit_membership: bool) -> None:
        self.entries = entries
        self.implicit_membership = implicit_membership
        self.missing: list[str] = []

    def __getitem__(self, key: str) -> ControlSpec:
        if key not in self.entries:
            self.missing.append(key)
            return ControlSpec(active_threshold=2.0)
        return self.entries[key]

    def __contains__(self, key: object) -> bool:
        if self.implicit_membership:
            return super().__contains__(key)
        return key in self.entries

    def __iter__(self) -> Iterator[str]:
        return iter(self.entries)

    def __len__(self) -> int:
        return len(self.entries)


@pytest.mark.parametrize(("held", "conflicts"), [(1.0, 3), ((0.0, 1.0), 2), (0.0, 0)])
def test_missing_control_specs_never_override_mixed_mutex_checks(
    model: CoupledForecaster, held: HoldValue, conflicts: int
) -> None:
    entries = {"a": ControlSpec(min_active_dwell=10)}
    history = ActuatorHistory(current={"a": 1.0}, dwell_steps={"a": 1})
    for solve in (model.plan, model.optimize, partial(control.plan_control, model=model)):
        plan = partial(
            solve,
            states={"x": StateObjective(target=1.0)},
            actuator_state=history,
            exogenous={"b": held},
            mutex_groups=(("a", "b"),),
            horizon=3,
        )
        expected = plan(controls=entries)
        assert expected.feasible is (conflicts == 0)
        assert expected.cost.constraint_violation == conflicts
        assert ("actuator:mutex" in expected.binding_constraints) is (conflicts > 0)
        for implicit in (False, True):
            defaults = _SpecDefaults(entries=entries, implicit_membership=implicit)
            for controls in (defaults, MappingProxyType(defaults)):
                actual = plan(controls=controls)
                assert actual.feasible is expected.feasible
                assert actual.cost == expected.cost
                assert actual.binding_constraints == expected.binding_constraints
                assert actual.schedule == expected.schedule
                assert not defaults.missing


def test_control_defaults_do_not_supply_an_unobserved_reference(model: CoupledForecaster) -> None:
    entries = {"a": ControlSpec()}
    defaults = _SpecDefaults(entries=entries, implicit_membership=True)
    for controls in (entries, defaults, MappingProxyType(defaults)):
        with pytest.raises(ValueError, match="no finite forecast"):
            model.plan(
                states={"x": StateObjective(reference_channel="cold")},
                controls=controls,
                feasible_fn=_unexpected_work,
                horizon=3,
            )
    assert not defaults.missing


def test_mutex_checks_implicit_fill_of_partial_derived_output(model: CoupledForecaster) -> None:
    # At the present action b is held at 1. When a becomes active the callback
    # stops emitting b, so the schedule still has both controls active.
    plan = model.optimize(
        states={"x": StateObjective(target=1.0)},
        controls={"a": ControlSpec()},
        derived_controls=lambda u: {"b": 1.0} if u["a"] == 0.0 else {},
        feasible_fn=lambda u: u["a"] == 1.0,
        mutex_groups=(("a", "b"),),
        horizon=3,
    )
    assert not plan.feasible
    assert plan.cost.constraint_violation > 0
    assert "actuator:mutex" in plan.binding_constraints


@pytest.mark.parametrize("other", ["x", "e", "ref", "a"])
def test_mutex_rejects_unsupported_members(model: CoupledForecaster, other: str) -> None:
    with pytest.raises(ValueError, match="mutex"):
        model.plan(
            states={"x": StateObjective(target=1.0)},
            controls={"a": ControlSpec()},
            mutex_groups=(("a", other),),
            horizon=3,
        )


def test_control_domains_and_history_own_validated_inputs(model: CoupledForecaster) -> None:
    values = [0.0, 1.0]
    bounds = [0.0, 1.0]
    commands = {"a": 1.0}
    durations = {"a": 1}
    coast = {"a": 0}
    spec = ControlSpec(values=values, min_active_dwell=10)
    bounded = ControlSpec(bounds=cast("tuple[float, float]", bounds))
    history = ActuatorHistory(current=commands, dwell_steps=durations, coast_remaining=coast)
    values.clear()
    bounds.clear()
    commands.clear()
    durations.clear()
    coast.clear()
    assert spec.values == bounded.bounds == (0.0, 1.0)
    assert history.current == {"a": 1.0}
    assert history.dwell_steps == {"a": 1} and history.coast_remaining == {"a": 0}
    with pytest.raises(TypeError):
        cast("dict[str, int]", history.dwell_steps)["a"] = -1
    first, second = ActuatorHistory(), ActuatorHistory()
    assert first.current is not second.current
    assert first.dwell_steps is not second.dwell_steps
    assert first.coast_remaining is not second.coast_remaining
    result = model.plan(
        states={"x": StateObjective(target=1.0)},
        controls={"a": spec},
        actuator_state=history,
        horizon=3,
    )
    assert result.feasible and result.action == {"a": 1.0}


@pytest.mark.parametrize("name", ["missing", "gone", "x", "e", "ref", "cold"])
def test_all_actuator_inputs_require_registered_controls(
    model: CoupledForecaster, name: str
) -> None:
    error = KeyError if name in {"missing", "gone"} else ValueError
    states = {"x": StateObjective(target=1.0)}
    controls = {"a": ControlSpec()}
    for history in (
        ActuatorHistory(current={name: 1.0}),
        ActuatorHistory(dwell_steps={name: 0}),
        ActuatorHistory(coast_remaining={name: 0}),
    ):
        with pytest.raises(error):
            model.plan(states=states, controls=controls, actuator_state=history, horizon=3)
    with pytest.raises(error):
        model.plan(states=states, controls=controls, u_current={name: 1.0}, horizon=3)


def test_unplanned_current_values_are_validated(model: CoupledForecaster) -> None:
    states = {"x": StateObjective(target=1.0)}
    controls = {"b": ControlSpec()}
    for value in (math.nan, math.inf, 0.5):
        with pytest.raises(ValueError):
            model.plan(states=states, controls=controls, u_current={"a": value}, horizon=3)
    with pytest.raises(ValueError):
        model.plan(
            states=states,
            controls=controls,
            actuator_state=ActuatorHistory(current={"a": 0.5}),
            u_current={"a": 0.0},
            horizon=3,
        )


@pytest.mark.parametrize("current", [0.0, 1.0])
@pytest.mark.parametrize("override", [False, True])
def test_mutex_uses_unplanned_current_for_constraints_scoring_and_rollout(
    model: CoupledForecaster, current: float, override: bool
) -> None:
    local = CoupledForecaster(capacity=3, backend=model.backend)
    local.register(name="x")
    local.register(name="a", kind="binary")
    local.register(name="b", role="control")
    observed = 1.0 - current
    for tick in range(60):
        local.observe(timestamp=tick, observations={"x": 12.0, "a": 1.0, "b": observed})
    states = {"x": StateObjective(target=10.0)}
    controls = {"a": ControlSpec(min_active_dwell=12)}
    history = ActuatorHistory(
        current={"a": 1.0, "b": observed if override else current},
        dwell_steps={"a": 1, "b": 5},
        coast_remaining={"b": 0},
    )
    plan = local.plan(
        states=states,
        controls=controls,
        actuator_state=history,
        u_current={"b": current} if override else None,
        mutex_groups=(("a", "b"),),
        horizon=3,
    )
    held = local.plan(
        states=states,
        controls=controls,
        actuator_state=ActuatorHistory(current={"a": 1.0}, dwell_steps={"a": 1}),
        exogenous={"b": current},
        mutex_groups=(("a", "b"),),
        horizon=3,
    )
    assert plan.feasible is (current == 0.0)
    assert plan.action == {"a": 1.0}
    assert plan.cost == held.cost
    assert plan.binding_constraints == held.binding_constraints
    for step in (1, 2, 3):
        assert plan.rollout.at(t=step)["b"] == current
        assert plan.rollout.at(t=step) == held.rollout.at(t=step)
    assert local.rollout().at(t=1)["b"] == observed


@pytest.mark.parametrize("source", ["exogenous", "derived", "omitted"])
def test_unplanned_current_yields_to_explicit_future_commands(
    model: CoupledForecaster, source: str
) -> None:
    def derive(u: Mapping[str, float]) -> Mapping[str, float]:
        return {"b": 0.0} if source == "derived" or not u["a"] else {}

    plan = model.plan(
        states={"x": StateObjective(target=1.0)},
        controls={"a": ControlSpec()},
        u_current={"b": 1.0},
        exogenous={"b": 0.0} if source == "exogenous" else None,
        derived_controls=None if source == "exogenous" else derive,
        feasible_fn=lambda u: u["a"] == 1.0,
        mutex_groups=(("a", "b"),),
        horizon=3,
        multi_phase=False,
    )
    assert plan.feasible is (source != "omitted")
    assert plan.rollout.at(t=1)["b"] == float(source == "omitted")


@pytest.mark.parametrize("horizon", [1, 2, 3])
@pytest.mark.parametrize("exhausted", [False, True])
def test_forced_coast_avoids_predicate_in_proposals_and_conflict_scoring(
    model: CoupledForecaster, horizon: int, exhausted: bool
) -> None:
    controls = {
        "a": ControlSpec(values=(0.0,)),
        "b": ControlSpec(
            values=(0.0, 1.0, 2.0), coast_steps=horizon, coast_value=1.0, max_active_duration=2
        ),
    }
    history = ActuatorHistory(
        current={"b": 2.0 if exhausted else 0.0},
        dwell_steps={"b": 2 if exhausted else 0},
        coast_remaining={} if exhausted else {"b": horizon},
    )
    calls: list[Mapping[str, float]] = []
    for conflict in ("none", "dwell", "active"):
        plan = partial(
            model.plan,
            controls=controls,
            states={},
            actuator_state=history,
            horizon=horizon,
            mode_fn=lambda u: u["b"],
            min_mode_dwell=horizon if conflict == "dwell" else 0,
            max_active=0 if conflict == "active" else None,
        )
        expected = plan()
        assert expected.feasible is (conflict == "none")
        assert expected.cost.constraint_violation == (0 if conflict == "none" else horizon)
        for answer in (True, False, None):

            def predicate(u: Mapping[str, float], result: bool | None = answer) -> bool:
                calls.append(u)
                if result is None:
                    raise RuntimeError("forced coast")
                return result

            actual = plan(feasible_fn=predicate)
            assert not calls
            assert actual.feasible is expected.feasible
            assert actual.schedule == expected.schedule
            assert actual.cost == expected.cost
            assert actual.binding_constraints == expected.binding_constraints


def test_active_command_during_forced_coast_still_invokes_predicate(
    model: CoupledForecaster,
) -> None:
    def reject_command(u: Mapping[str, float]) -> bool:
        assert u == {"a": 1.0, "b": 1.0}
        raise RuntimeError("active command")

    with pytest.raises(RuntimeError, match="active command"):
        model.plan(
            states={},
            controls={
                "a": ControlSpec(),
                "b": ControlSpec(values=(0.0, 1.0), coast_value=1.0, coast_steps=3),
            },
            actuator_state=ActuatorHistory(coast_remaining={"b": 3}),
            horizon=3,
            feasible_fn=reject_command,
        )


def test_mixed_coast_diagnostics_score_each_phase_and_propagate_errors(
    model: CoupledForecaster,
) -> None:
    plan = partial(
        model.plan,
        states={},
        controls={"a": ControlSpec(coast_steps=1, coast_value=1.0)},
        actuator_state=ActuatorHistory(coast_remaining={"a": 1}),
        horizon=3,
    )
    # Both requests reject the two idle ticks. A rejected coast adds one
    # more tick during mixed fallback scoring, even though tick one is forced.
    reject_idle = plan(multi_phase=False, feasible_fn=lambda u: u["a"] == 1.0)
    reject_all = plan(multi_phase=False, feasible_fn=lambda _: False)
    assert not reject_idle.feasible and not reject_all.feasible
    assert reject_idle.cost.constraint_violation == 2.0
    assert reject_all.cost.constraint_violation == 3.0

    def reject_rest(u: Mapping[str, float]) -> bool:
        if u["a"] == 1.0:
            raise RuntimeError("mixed fallback")
        return False

    def allow_rest(u: Mapping[str, float]) -> bool:
        if u["a"] == 1.0:
            raise RuntimeError("hypothetical activation")
        return True

    with pytest.raises(RuntimeError, match="mixed fallback"):
        plan(multi_phase=False, feasible_fn=reject_rest)
    assert plan(multi_phase=False, feasible_fn=allow_rest).feasible
    with pytest.raises(RuntimeError, match="hypothetical activation"):
        plan(multi_phase=True, feasible_fn=allow_rest)


@pytest.fixture(scope="module")
def mode_model(model: CoupledForecaster) -> CoupledForecaster:
    local = CoupledForecaster(capacity=1, backend=model.backend, width=25, horizons=(1,))
    local.register(name="a", kind="binary")
    local.observe(timestamp=0, observations={"a": 1.0})
    return local


def test_mode_dwell_without_a_selector_only_sets_the_automatic_horizon_floor(
    mode_model: CoupledForecaster,
) -> None:
    minimum = 4

    def mode(u: Mapping[str, float]) -> int:
        return int(u["a"])

    for solve in (
        mode_model.plan,
        mode_model.optimize,
        partial(control.plan_control, model=mode_model),
    ):
        plan = partial(solve, states={}, controls={"a": ControlSpec(effort_cost=1.0)})
        assert plan().horizon == 1
        automatic = plan(min_mode_dwell=minimum)
        assert automatic.horizon == minimum and automatic.action["a"] == 0.0
        assert "mode:min_mode_dwell" not in automatic.binding_constraints
        for elapsed in (0, minimum):
            explicit = partial(
                plan,
                min_mode_dwell=minimum,
                horizon=3,
                actuator_state=ActuatorHistory(mode_dwell_steps=elapsed),
            )
            free = explicit()
            locked = explicit(mode_fn=mode)
            assert free.horizon == locked.horizon == 3
            assert free.feasible and locked.feasible and free.action["a"] == 0.0
            assert locked.action["a"] == float(elapsed < minimum)
            assert ("mode:min_mode_dwell" in locked.binding_constraints) is (elapsed < minimum)


@pytest.mark.parametrize("initial", [False, True])
@pytest.mark.parametrize(
    "invalid", [np.ma.masked, [], ([],), np.array([0]), math.nan, np.datetime64("NaT", "s")]
)
def test_invalid_initial_or_proposed_modes_cannot_unlock_a_switch(
    mode_model: CoupledForecaster, initial: bool, invalid: object
) -> None:
    def mode(u: Mapping[str, float]) -> Hashable:
        # Exercise invalid return types from an untyped callback.
        return cast(Hashable, invalid) if bool(u["a"]) == initial else int(u["a"])

    if initial:
        with pytest.raises(ValueError, match="mode_fn"):
            mode_model.plan(states={}, controls={"a": ControlSpec()}, mode_fn=mode, horizon=1)
    with pytest.raises(ValueError, match="mode_fn"):
        mode_model.plan(
            states={},
            controls={"a": ControlSpec(effort_cost=1.0)},
            min_mode_dwell=4,
            mode_fn=mode,
            horizon=3,
        )


@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize("comparison", [np.ma.masked, np.array([False]), False])
def test_phase_and_fallback_require_definite_mode_comparisons(
    mode_model: CoupledForecaster, fallback: bool, comparison: object
) -> None:
    class Mode:
        def __init__(self, *, value: float) -> None:
            self.value = value

        def __hash__(self) -> int:
            return hash(self.value)

        def __eq__(self, other: object) -> bool:
            return isinstance(other, Mode) and self.value == other.value

        def __ne__(self, other: object) -> bool:
            # Model an ambiguous or contradictory result only across distinct labels.
            return False if self == other else cast(bool, comparison)

    # Elapsed dwell skips the tick-one mode check. Rejecting all proposals
    # also skips normal phase checks and forces relaxed fallback scoring.
    with pytest.raises(ValueError, match="mode_fn"):
        mode_model.plan(
            states={},
            controls={"a": ControlSpec(effort_cost=1.0)},
            actuator_state=ActuatorHistory(mode_dwell_steps=4),
            min_mode_dwell=4,
            mode_fn=lambda u: Mode(value=u["a"]),
            feasible_fn=lambda _: not fallback,
            horizon=3,
        )


def test_stable_mode_labels_and_callback_errors(mode_model: CoupledForecaster) -> None:
    plan = partial(
        mode_model.plan,
        states={},
        controls={"a": ControlSpec(effort_cost=1.0)},
        min_mode_dwell=4,
        horizon=3,
    )
    selectors: tuple[Callable[[Mapping[str, float]], Hashable], ...] = (
        lambda u: np.int64(u["a"]),
        lambda u: np.bool_(u["a"]),
        lambda u: ("band", u["a"]),
        lambda u: "on" if u["a"] else None,
    )
    for selector in selectors:
        result = plan(mode_fn=selector)
        assert result.feasible and result.action["a"] == 1.0
    fault = TypeError("mode callback failed")

    def failed(u: Mapping[str, float]) -> int:
        if not u["a"]:
            raise fault
        return 1

    with pytest.raises(TypeError) as caught:
        plan(mode_fn=failed)
    assert caught.value is fault


@pytest.mark.parametrize("multi_phase", [False, True])
@pytest.mark.parametrize(
    ("override", "previous", "actual"),
    [(1.0, None, 1.0), (None, 1.0, 1.0), (1.0, 0.0, 1.0), (0.0, 1.0, 0.0)],
)
def test_mode_dwell_uses_actual_derived_command_only_at_the_origin(
    model: CoupledForecaster,
    multi_phase: bool,
    override: float | None,
    previous: float | None,
    actual: float,
) -> None:
    local = CoupledForecaster(capacity=3, backend=model.backend, width=25, horizons=(1,))
    for name in ("a", "b", "other"):
        local.register(name=name, kind="binary")
    local.observe(timestamp=0, observations={"a": 0, "b": 1, "other": 0})
    current = {"other": 1.0}
    if override is not None:
        current["b"] = override
    modes: list[float] = []

    def mode(u: Mapping[str, float]) -> float:
        assert set(u) == {"a", "b"}
        modes.append(u["b"])
        return u["b"]

    horizon, minimum = 2, 4
    for elapsed in (1, 3, 4):
        history = ActuatorHistory(
            current={} if previous is None else {"b": previous}, mode_dwell_steps=elapsed
        )
        plan = partial(
            local.plan,
            states={},
            controls={"a": ControlSpec()},
            u_current=current,
            actuator_state=history,
            mode_fn=mode,
            min_mode_dwell=minimum,
            horizon=horizon,
            multi_phase=multi_phase,
        )
        held = min(horizon, minimum - elapsed)
        modes.clear()
        fixed = plan(derived_controls=lambda _: {"b": 1 - actual})
        assert modes[0] == actual
        assert fixed.feasible is (held == 0)
        assert fixed.cost.constraint_violation == held
        assert all(phase.controls["b"] == 1 - actual for phase in fixed.schedule)

        modes.clear()
        alternative = plan(derived_controls=lambda u: {"b": u["a"]})
        assert modes[0] == actual and alternative.feasible
        path = [p.controls["b"] for p in alternative.schedule for _ in range(p.duration)]
        assert path[:held] == [actual] * held
        assert all(p.controls["b"] == p.controls["a"] for p in alternative.schedule)
        if held == horizon and actual:
            # This alternative can hold the correct mode for one tick only.
            short = plan(
                controls={"a": ControlSpec(max_active_duration=1)},
                derived_controls=lambda u: {"b": u["a"]},
            )
            assert not short.feasible and short.cost.constraint_violation > 0


def _unexpected_work(*args: object, **kwargs: object) -> Never:
    pytest.fail("planner expanded an unsupported request")


@pytest.mark.parametrize(("name", "invalid"), [("a", 0.5), ("a", math.inf), ("e", math.nan)])
def test_static_holds_are_checked_in_full_before_callbacks(
    model: CoupledForecaster, name: str, invalid: float
) -> None:
    holds: tuple[HoldValue, ...] = (
        invalid,
        [invalid, 1.0],
        (0.0, 1.0, invalid),
        np.array([0.0, 1.0, 0.0, invalid]),
    )
    for hold in holds:
        with pytest.raises(ValueError, match="finite|binary"):
            model.plan(
                states={"x": StateObjective(target=_unexpected_work)},
                controls={"b": ControlSpec(values=(0.0,))},
                exogenous={"ref": _unexpected_work, name: hold},
                derived_controls=_unexpected_work,
                mode_fn=_unexpected_work,
                feasible_fn=_unexpected_work,
                horizon=2,
            )


def test_static_hold_checks_leave_callable_evaluation_to_the_horizon(
    model: CoupledForecaster,
) -> None:
    calls: list[int] = []

    def command(step: int) -> float:
        calls.append(step)
        return float(step % 2)

    plan = model.plan(
        states={},
        controls={"a": ControlSpec(values=(0.0,))},
        exogenous={"b": command, "e": [1.0, 2.0], "ref": [0.0, 1.0, 2.0, 3.0]},
        horizon=3,
    )
    rows = [plan.rollout.at(t=t) for t in (1, 2, 3)]
    assert [row["b"] for row in rows] == [1.0, 0.0, 1.0]
    assert [row["e"] for row in rows] == [1.0, 2.0, 2.0]
    assert [row["ref"] for row in rows] == [0.0, 1.0, 2.0]
    assert calls == [1, 2, 3]


@pytest.mark.parametrize("size", [sys.maxsize, sys.maxsize + 1])
def test_oversized_planner_sequences_are_rejected_before_iteration(
    model: CoupledForecaster, size: int
) -> None:
    class Oversized(Sequence[float]):
        def __len__(self) -> int:
            return size

        def __getitem__(self, index: int | slice) -> Never:
            _unexpected_work()

    path = Oversized()
    products = ControlProducts(pairs={"ab": ("a", "b")})
    plan = partial(
        model.plan,
        states={"x": StateObjective(target=_unexpected_work)},
        controls={"a": ControlSpec()},
        derived_controls=_unexpected_work,
        feasible_fn=_unexpected_work,
        horizon=2,
    )
    for run in (
        lambda: StateObjective(target=path),
        lambda: ControlSpec(values=path),
        lambda: ControlSpec(bounds=cast("tuple[float, float]", path)),
        lambda: products.hold(values={"a": path, "b": 1.0}),
        lambda: products.hold(values={"a": 0.0, "b": 1.0, "extra": path}),
        lambda: plan(exogenous={"b": _unexpected_work, "e": path}),
        lambda: plan(mutex_groups=cast("Sequence[Sequence[str]]", path)),
        lambda: plan(mutex_groups=(cast("Sequence[str]", path),)),
    ):
        with pytest.raises(ValueError, match="length"):
            run()

    assert StateObjective(target=range(2)).target == (0.0, 1.0)
    assert ControlSpec(values=range(2)).values == (0.0, 1.0)
    assert products.hold(values={"a": range(2), "b": 1.0})["ab"] == (0.0, 1.0)


@pytest.mark.parametrize("declared", [1, 3])
def test_planner_snapshots_match_declared_lengths(model: CoupledForecaster, declared: int) -> None:
    class Miscounted[T](list[T]):
        def __len__(self) -> int:
            return declared

    path = Miscounted([0.0, 1.0])
    products = ControlProducts(pairs={"ab": ("a", "b")})
    plan = partial(
        model.plan,
        states={},
        controls={"a": ControlSpec()},
        derived_controls=_unexpected_work,
        horizon=2,
    )
    for run in (
        lambda: StateObjective(target=path),
        lambda: ControlSpec(values=path),
        lambda: ControlSpec(bounds=cast("tuple[float, float]", path)),
        lambda: products.hold(values={"a": path, "b": 1.0}),
        lambda: plan(exogenous={"e": path}),
        lambda: plan(mutex_groups=(Miscounted(["a", "b"]),)),
        lambda: plan(mutex_groups=Miscounted([("a", "b"), ("b", "a")])),
    ):
        with pytest.raises(ValueError, match="length"):
            run()


def test_attached_path_limits_precede_callbacks(
    model: CoupledForecaster, monkeypatch: pytest.MonkeyPatch
) -> None:
    limit = 65
    monkeypatch.setattr(fusion, "_ROLLOUT_BYTES", 17 * len(model.base.binary) * (limit + 1))
    path = range(limit + 1)
    with pytest.raises(ValueError, match="target"):
        _fixed(model=model, obj=StateObjective(target=path), derived_controls=_unexpected_work)
    with pytest.raises(ValueError, match="exogenous"):
        _fixed(model=model, exogenous={"e": path}, derived_controls=_unexpected_work)


@pytest.mark.parametrize(
    "invalid", ["false", math.nan, 0, 1, None, np.array([False]), np.ma.masked]
)
def test_boolean_flags_precede_planner_callbacks_and_invalid_decisions_fail(
    model: CoupledForecaster, invalid: object
) -> None:
    # Exercise untyped callers without coercing the malformed option or callback result.
    flag = cast(bool, invalid)
    plan = partial(
        model.plan,
        states={"x": StateObjective(target=_unexpected_work)},
        controls={"a": ControlSpec()},
        feasible_fn=_unexpected_work,
        horizon=3,
    )
    with pytest.raises(ValueError, match="discount_by_uncertainty"):
        plan(discount_by_uncertainty=flag)
    with pytest.raises(ValueError, match="multi_phase"):
        plan(multi_phase=flag)
    with pytest.raises(ValueError, match="include_disturbance"):
        plan(include_disturbance=flag)
    with pytest.raises(ValueError, match="feasible_fn"):
        _fixed(model=model, feasible_fn=lambda _: flag)
    with pytest.raises(ValueError, match="feasible"):
        replace(_fixed(model=model), feasible=flag)


@pytest.mark.parametrize("decision", [True, False])
def test_feasibility_predicates_require_a_boolean_and_propagate_errors(
    model: CoupledForecaster, decision: bool
) -> None:
    # NumPy predicates return numpy.bool_ even when the annotation says bool.
    for answer in (decision, cast(bool, np.bool_(decision))):

        def predicate(_: Mapping[str, float], result: bool = answer) -> bool:
            return result

        assert _fixed(model=model, feasible_fn=predicate).feasible is decision

    def failed(_: Mapping[str, float]) -> bool:
        raise RuntimeError("predicate failed")

    with pytest.raises(RuntimeError, match="predicate failed"):
        _fixed(model=model, feasible_fn=failed)


_ONE = 1
_TRUE = True
_NANOSECONDS = "ns"


@pytest.mark.parametrize(
    "invalid", [True, np.bool_(_TRUE), 1.0, np.float64(_ONE), np.timedelta64(_ONE, _NANOSECONDS)]
)
def test_duration_boundaries_reject_nonintegers(model: CoupledForecaster, invalid: object) -> None:
    # Pass invalid runtime types through the annotated public boundary.
    step = cast(int, invalid)
    for constructor in (
        lambda: ControlSpec(min_active_dwell=step),
        lambda: ControlSpec(min_inactive_cooldown=step),
        lambda: ControlSpec(max_active_duration=step),
        lambda: ControlSpec(coast_steps=step),
        lambda: ActuatorHistory(dwell_steps={"a": step}),
        lambda: ActuatorHistory(coast_remaining={"a": step}),
        lambda: ActuatorHistory(mode_dwell_steps=step),
        lambda: Phase(duration=step, controls={"a": 1.0}),
    ):
        with pytest.raises(ValueError):
            constructor()
    plan = partial(
        model.plan,
        states={"x": StateObjective(target=_unexpected_work)},
        controls={"a": ControlSpec()},
        feasible_fn=_unexpected_work,
    )
    with pytest.raises(ValueError, match="horizon"):
        plan(horizon=step)
    with pytest.raises(ValueError, match="max_candidates"):
        plan(max_candidates=step)
    with pytest.raises(ValueError, match="min_mode_dwell"):
        plan(min_mode_dwell=step)
    with pytest.raises(ValueError, match="max_active"):
        plan(max_active=step)


def test_numpy_counts_are_native_before_scheduling_an_active_command(
    model: CoupledForecaster,
) -> None:
    # The runtime accepts NumPy integer types as well as Python ints.
    step = cast(int, np.int64(_ONE))
    spec = ControlSpec(
        min_active_dwell=step,
        min_inactive_cooldown=step,
        max_active_duration=step,
        coast_steps=step,
    )
    history = ActuatorHistory(
        current={"a": 1.0},
        dwell_steps={"a": step},
        coast_remaining={"a": step},
        mode_dwell_steps=step,
    )
    for count in (
        spec.min_active_dwell,
        spec.min_inactive_cooldown,
        spec.max_active_duration,
        spec.coast_steps,
        history.dwell_steps["a"],
        history.coast_remaining["a"],
        history.mode_dwell_steps,
        Phase(duration=step, controls={}).duration,
    ):
        assert type(count) is int and count == 1
    plan = model.plan(
        states={"x": StateObjective(target=4.0)},
        controls={"a": spec},
        actuator_state=history,
        horizon=step,
        max_candidates=step,
    )
    assert type(plan.horizon) is int and plan.horizon == 1
    assert sum(phase.duration for phase in plan.schedule) == 1


@pytest.mark.filterwarnings("error::numpy.exceptions.ComplexWarning")
@pytest.mark.parametrize(
    "invalid",
    [np.complex128(complex(real=1.0, imag=math.nan)), np.timedelta64(_ONE, _NANOSECONDS)],
)
def test_lossy_commands_and_callback_values_are_rejected(
    model: CoupledForecaster, invalid: object
) -> None:
    # Exercise untyped callers and callback results without first coercing the data.
    raw = cast(float, invalid)
    product = ControlProducts(pairs={"ab": ("a", "b")})
    for constructor in (
        lambda: StateObjective(weight=raw),
        lambda: StateObjective(high=raw),
        lambda: StateObjective(target=raw),
        lambda: StateObjective(target=np.array([raw])),
        lambda: ControlSpec(values=(0.0, raw)),
        lambda: ControlSpec(bounds=(0.0, raw)),
        lambda: ControlSpec(switch_cost=raw),
        lambda: ActuatorHistory(current={"a": raw}),
        lambda: product.derive(controls={"a": raw, "b": 1.0}),
        lambda: product.hold(values={"a": 1.0, "b": [raw]}),
        lambda: _fixed(model=model, obj=StateObjective(target=lambda _: raw)),
        lambda: _fixed(model=model, exogenous={"b": lambda _: raw}),
        lambda: _fixed(model=model, derived_controls=lambda _: {"b": raw}),
        lambda: model.plan(
            states={"x": StateObjective(target=4)},
            controls={"a": ControlSpec()},
            u_current={"a": raw},
            horizon=3,
        ),
    ):
        with pytest.raises(ValueError):
            constructor()
    callback = product.hold(values={"a": 1.0, "b": lambda _: raw})["ab"]
    assert callable(callback)
    with pytest.raises(ValueError):
        callback(_ONE)


@pytest.mark.parametrize("horizon", [80, None])
def test_planning_budget_precedes_callbacks_and_trajectory_allocation(
    model: CoupledForecaster, monkeypatch: pytest.MonkeyPatch, horizon: int | None
) -> None:
    limit = 65
    monkeypatch.setattr(fusion, "_ROLLOUT_BYTES", 17 * len(model.base.binary) * (limit + 1))
    monkeypatch.setattr(control, "_eval_exogenous", _unexpected_work)
    with pytest.raises(ValueError, match="horizon"):
        model.plan(
            states={"x": StateObjective(target=_unexpected_work)},
            controls={"a": ControlSpec(min_active_dwell=80)},
            horizon=horizon,
            derived_controls=_unexpected_work,
            mode_fn=_unexpected_work,
            feasible_fn=_unexpected_work,
            exogenous={"b": _unexpected_work},
        )


def test_planner_checks_actual_batch_before_stacking(
    model: CoupledForecaster, monkeypatch: pytest.MonkeyPatch
) -> None:
    limit = 65
    monkeypatch.setattr(fusion, "_ROLLOUT_BYTES", 17 * len(model.base.binary) * (limit + 1))
    states = {"x": StateObjective(target=1.0)}
    plan = model.plan(
        states=states,
        controls={"a": ControlSpec(values=(0.0,))},
        horizon=limit,
        max_candidates=2**100,
    )
    assert plan.feasible and plan.candidates_evaluated == 1
    assert plan.rollout.max_steps == limit
    monkeypatch.setattr(np, "stack", _unexpected_work)
    with pytest.raises(ValueError, match="batch limit"):
        model.plan(states=states, controls={"a": ControlSpec()}, horizon=40)
