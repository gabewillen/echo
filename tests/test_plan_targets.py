"""Tracking follows the scored command path. Structural conflicts count once per tick."""

from __future__ import annotations

from collections.abc import Mapping
from functools import partial

import pytest

import echo._fast as acceleration
from echo import ActuatorHistory, ControlSpec, CoupledForecaster, Plan, StateObjective

_BACKENDS = ("numpy", "numba") if acceleration.available() else ("numpy",)


@pytest.fixture(scope="module", params=_BACKENDS)
def model(request: pytest.FixtureRequest) -> CoupledForecaster:
    model = CoupledForecaster(capacity=8, width=25, horizons=(1, 3), backend=request.param)
    model.register(name="x")
    model.register(name="y")
    for name in ("u", "r", "cold", "other"):
        model.register(name=name, role="control")
    for name in ("a", "b"):
        model.register(name=name, kind="binary")
    for tick in range(40):
        model.observe(
            timestamp=tick,
            observations={"x": 4.0, "y": 0.0, "r": 0.0, "u": 0.0, "a": 1.0, "b": 1.0},
        )
    return model


def _check_path(*, plan: Plan, reference: str, expected: list[float]) -> None:
    assert plan.feasible
    path = [plan.rollout.at(t=t) for t in range(1, plan.horizon + 1)]
    assert [point[reference] for point in path] == expected
    assert [point["x"] for point in path] == [4.0] * plan.horizon
    assert plan.cost.tracking == pytest.approx(sum((4.0 - value) ** 2 for value in expected))


@pytest.mark.parametrize("name", ["r", "cold"])
def test_held_reference_priority(model: CoupledForecaster, name: str) -> None:
    horizon = 4
    solve = partial(
        model.plan,
        states={"x": StateObjective(reference_channel=name)},
        controls={"u": ControlSpec(values=(0.0,))},
        actuator_state=ActuatorHistory(current={name: 12.0}),
        horizon=horizon,
        discount_by_uncertainty=False,
    )
    _check_path(plan=solve(), reference=name, expected=[12.0] * horizon)
    current = {name: 8.0}
    _check_path(plan=solve(u_current=current), reference=name, expected=[8.0] * horizon)
    future = [2.0, 3.0, 4.0, 5.0]
    _check_path(
        plan=solve(u_current=current, exogenous={name: future}), reference=name, expected=future
    )


@pytest.mark.parametrize("name", ["u", "a"])
def test_planned_reference_changes_the_winner(model: CoupledForecaster, name: str) -> None:
    plan = model.plan(
        states={"x": StateObjective(reference_channel=name)},
        controls={name: ControlSpec(values=(0.0, 1.0))},
        u_current={name: 0.0},
        horizon=1,
        discount_by_uncertainty=False,
    )
    assert plan.feasible and plan.action[name] == 1.0
    assert plan.cost.tracking == pytest.approx(9.0)


def test_derived_reference_changes_the_winner_and_tracks_partial_phases(
    model: CoupledForecaster,
) -> None:
    solve = partial(
        model.plan,
        states={"x": StateObjective(reference_channel="cold")},
        controls={"u": ControlSpec(values=(0.0, 1.0), min_active_dwell=2, max_active_duration=2)},
        discount_by_uncertainty=False,
    )
    plan = solve(horizon=1, derived_controls=lambda u: {"cold": 10.0 - 7.0 * u["u"]})
    assert plan.action["u"] == 1.0
    _check_path(plan=plan, reference="cold", expected=[3.0])
    partial_plan = solve(
        horizon=3,
        actuator_state=ActuatorHistory(current={"u": 1.0, "cold": 12.0}, dwell_steps={"u": 0}),
        derived_controls=lambda u: {"cold": 3.0} if u["u"] else {},
    )
    _check_path(plan=partial_plan, reference="cold", expected=[3.0, 3.0, 12.0])


@pytest.mark.parametrize("multi_phase", [False, True])
def test_cold_reference_requires_every_phase(model: CoupledForecaster, multi_phase: bool) -> None:
    horizon = 5
    solve = partial(
        model.plan,
        states={"x": StateObjective(reference_channel="cold")},
        derived_controls=lambda u: {"cold": 12.0} if u["u"] else {},
        multi_phase=multi_phase,
        horizon=horizon,
        discount_by_uncertainty=False,
    )
    # Missing ticks priced at zero would make a short pulse look cheaper.
    domain = (0.0, 1.0)
    full = solve(controls={"u": ControlSpec(values=domain)})
    _check_path(plan=full, reference="cold", expected=[12.0] * horizon)
    capped = solve(controls={"u": ControlSpec(values=domain)}, max_candidates=1)
    _check_path(plan=capped, reference="cold", expected=[12.0] * horizon)
    assert capped.candidates_evaluated == 1
    for spec in (
        ControlSpec(values=domain, min_inactive_cooldown=2),
        ControlSpec(values=domain, max_active_duration=2),
    ):
        with pytest.raises(ValueError, match="reference.*cold"):
            solve(controls={"u": spec})


@pytest.mark.parametrize("name", ["r", "cold"])
def test_delayed_reference_preserves_observed_and_supplied_zero(
    model: CoupledForecaster, name: str
) -> None:
    plan = model.plan(
        states={"x": StateObjective(reference_channel=name)},
        controls={"u": ControlSpec(values=(0.0, 1.0), min_inactive_cooldown=2)},
        derived_controls=lambda u: {name: 4.0} if u["u"] else {},
        u_current={name: 0.0} if name == "cold" else None,
        horizon=4,
        discount_by_uncertainty=False,
    )
    _check_path(plan=plan, reference=name, expected=[0.0, 0.0, 4.0, 4.0])


@pytest.mark.parametrize("budget", [1, 64])
def test_one_schedule_must_cover_all_references(model: CoupledForecaster, budget: int) -> None:
    def separate(u: Mapping[str, float]) -> dict[str, float]:
        if u["u"] == 1.0:
            return {"cold": 4.0}
        return {"other": 0.0} if u["u"] == 2.0 else {}

    solve = partial(
        model.plan,
        states={
            "x": StateObjective(reference_channel="cold"),
            "y": StateObjective(reference_channel="other"),
        },
        controls={"u": ControlSpec(values=(0.0, 1.0, 2.0, 3.0))},
        max_candidates=budget,
        horizon=3,
        discount_by_uncertainty=False,
    )
    with pytest.raises(ValueError, match="reference.*cold.*other"):
        solve(derived_controls=separate)
    complete = solve(
        derived_controls=lambda u: {"cold": 5.0, "other": 2.0} if u["u"] == 3.0 else separate(u)
    )
    assert complete.feasible and complete.action["u"] == 3.0
    assert complete.cost.tracking == 5.0 * complete.horizon


def test_fallback_also_requires_reference_coverage(model: CoupledForecaster) -> None:
    solve = partial(
        model.plan,
        states={"x": StateObjective(reference_channel="cold")},
        controls={"u": ControlSpec(values=(0.0, 1.0))},
        feasible_fn=lambda _: False,
        derived_controls=lambda u: {"cold": 4.0} if u["u"] else {},
        horizon=3,
        discount_by_uncertainty=False,
    )
    with pytest.raises(ValueError, match="reference.*cold"):
        solve()
    fallback = solve(u_current={"cold": 0.0})
    assert not fallback.feasible and fallback.cost.tracking == 16.0 * fallback.horizon


@pytest.mark.parametrize("multi_phase", [False, True])
def test_assumed_idle_cannot_supply_a_derived_reference(
    model: CoupledForecaster, multi_phase: bool
) -> None:
    solve = partial(
        model.plan,
        states={"x": StateObjective(reference_channel="other")},
        controls={"cold": ControlSpec(values=(-1.0, 1.0, 2.0), idle_value=-1.0)},
        feasible_fn=lambda u: u["cold"] > 0,
        horizon=3,
        multi_phase=multi_phase,
        discount_by_uncertainty=False,
    )

    def partial_reference(u: Mapping[str, float]) -> dict[str, float]:
        return {"other": 4.0} if u["cold"] < 0 else {}

    with pytest.raises(ValueError, match="reference.*other"):
        solve(derived_controls=partial_reference)
    plan = solve(
        derived_controls=lambda u: {"other": 3.0} if u["cold"] == 2 else partial_reference(u)
    )
    assert plan.action["cold"] == 2.0
    _check_path(plan=plan, reference="other", expected=[3.0] * plan.horizon)

    # A real command equal to idle does establish the origin. An explicit
    # value for the output still takes precedence over that derivation.
    actual = solve(derived_controls=partial_reference, u_current={"cold": -1.0})
    _check_path(plan=actual, reference="other", expected=[4.0] * actual.horizon)
    override = solve(derived_controls=partial_reference, u_current={"cold": -1.0, "other": 0.0})
    _check_path(plan=override, reference="other", expected=[0.0] * override.horizon)


@pytest.mark.parametrize("observed", [0.0, 1.0])
def test_assumed_idle_preserves_observed_outputs_in_mode_mutex_and_rollout(
    model: CoupledForecaster, observed: float
) -> None:
    local = CoupledForecaster(capacity=3, backend=model.backend, width=25, horizons=(1,))
    local.register(name="x")
    local.register(name="u", kind="binary")
    local.register(name="r", role="control")
    for tick in range(30):
        local.observe(timestamp=tick, observations={"x": 4.0, "r": observed})
    modes: list[dict[str, float]] = []

    def mode(u: Mapping[str, float]) -> float:
        modes.append(dict(u))
        return u.get("r", observed)

    solve = partial(
        local.plan,
        states={"x": StateObjective(reference_channel="r")},
        controls={"u": ControlSpec()},
        derived_controls=lambda u: {} if u["u"] else {"r": 1.0 - observed},
        feasible_fn=lambda u: bool(u["u"]),
        mode_fn=mode,
        horizon=3,
        discount_by_uncertainty=False,
    )
    unconstrained = solve()
    assert modes[0] == {"u": 0.0, "r": observed}
    _check_path(plan=unconstrained, reference="r", expected=[observed] * unconstrained.horizon)
    constrained = solve(mutex_groups=(("u", "r"),))
    assert constrained.feasible is (observed == 0.0)
    assert constrained.cost.constraint_violation == observed * constrained.horizon
    explicit = solve(mutex_groups=(("u", "r"),), u_current={"r": 0.0})
    _check_path(plan=explicit, reference="r", expected=[0.0] * explicit.horizon)


@pytest.mark.parametrize(("cap", "expected"), [(0, 3), (1, 2)])
def test_mixed_conflict_mask_counts_only_distinct_ticks(
    model: CoupledForecaster, cap: int, expected: int
) -> None:
    horizon = 3
    plan = model.plan(
        states={},
        controls={"a": ControlSpec(coast_steps=horizon, coast_value=1.0)},
        actuator_state=ActuatorHistory(current={"a": 1.0}, coast_remaining={"a": horizon}),
        exogenous={"b": [1.0, 0.0, 1.0]},
        mutex_groups=(("a", "b"),),
        max_active=cap,
        max_candidates=1,
        horizon=horizon,
    )
    assert not plan.feasible
    assert plan.cost.constraint_violation == expected


def test_joint_mutex_preserves_independent_state_and_timing_penalties(
    model: CoupledForecaster,
) -> None:
    horizon = 3
    names = ("a", "b")
    solve = partial(
        model.plan,
        controls={n: ControlSpec(coast_steps=horizon, coast_value=1.0) for n in names},
        actuator_state=ActuatorHistory(
            current={"a": 0.0, "b": 1.0}, coast_remaining=dict.fromkeys(names, horizon)
        ),
        derived_controls=lambda _: {"r": 1.0},
        mutex_groups=(("a", "b"), ("a", "r")),
        max_active=0,
        max_candidates=1,
        horizon=horizon,
    )
    structural = solve(states={})
    assert not structural.feasible and structural.cost.constraint_violation == horizon
    timed = solve(states={}, mode_fn=lambda u: u["a"], min_mode_dwell=horizon)
    assert timed.cost.constraint_violation == 2 * horizon
    bounded = solve(states={"x": StateObjective(hard_max=3.0)})
    assert bounded.cost.constraint_violation == horizon + horizon + 1


def test_failed_predicate_overlaps_only_some_held_mutex_ticks(model: CoupledForecaster) -> None:
    held = [1.0, 0.0, 1.0]
    plan = model.plan(
        states={},
        controls={"u": ControlSpec(values=(0.0,))},
        exogenous={"a": 1.0, "b": held},
        mutex_groups=(("a", "b"),),
        feasible_fn=lambda _: False,
        horizon=len(held),
        max_candidates=1,
    )
    assert not plan.feasible
    assert plan.cost.constraint_violation == len(held)
