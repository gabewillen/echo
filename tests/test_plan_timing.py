"""Dwell and coast obligations belong to each actuator, independent of start order."""

from __future__ import annotations

import sys
from collections.abc import Mapping
from dataclasses import replace
from functools import partial

import numpy as np
import pytest

import echo._fast as acceleration
import echo.control as control
from echo import ActuatorHistory, ControlSpec, CoupledForecaster, Plan, StateObjective

_BACKENDS = ("numpy", "numba") if acceleration.available() else ("numpy",)


@pytest.fixture(scope="module", params=_BACKENDS)
def model(request: pytest.FixtureRequest) -> CoupledForecaster:
    model = CoupledForecaster(capacity=2, backend=request.param, width=25, horizons=(1,))
    model.register(name="a", role="control")
    model.register(name="b", kind="binary")
    model.observe(timestamp=0, observations={"a": 2.0, "b": 0.0})
    return model


def _replay(*, plan: Plan) -> list[float]:
    values = [phase.controls["a"] for phase in plan.schedule for _ in range(phase.duration)]
    assert len(values) == plan.horizon and values[0] == plan.action["a"]
    assert values == [plan.rollout.at(t=step)["a"] for step in range(1, plan.horizon + 1)]
    return values


@pytest.mark.parametrize("multi_phase", [False, True])
def test_impossible_mode_dwell_keeps_a_finite_diagnostic(
    model: CoupledForecaster, multi_phase: bool
) -> None:
    largest = sys.float_info.max
    # The first tick must coast in a new mode, then the command returns to idle.
    plan = partial(
        model.plan,
        controls={"b": ControlSpec(coast_steps=1, coast_value=1.0)},
        actuator_state=ActuatorHistory(coast_remaining={"b": 1}),
        mode_fn=lambda u: u["b"],
        horizon=2,
        multi_phase=multi_phase,
    )
    with np.errstate(all="raise"):
        for ticks in (10, 2**64, int(largest), 10**320):
            outcome = plan(states={}, min_mode_dwell=ticks)
            assert not outcome.feasible
            assert outcome.cost.constraint_violation == float(min(ticks, largest))
        # A finite state violation can carry a representable dwell penalty
        # beyond the float range even when neither term overflows on its own.
        combined = plan(
            states={"a": StateObjective(hard_min=largest / 4)},
            min_mode_dwell=int(largest / 2),
        )
    assert not combined.feasible
    assert combined.cost.constraint_violation == largest


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    ("elapsed", "minimum", "maximum", "remaining", "required_active"),
    [
        (1, 6, 6, 0, 5),
        (1, 0, 1, 0, 0),
        (2, 0, 1, 0, 0),
        (0, 6, 6, 0, 6),
        (0, 0, 6, 6, 0),
        (2, 5, 5, 0, 3),
    ],
)
def test_delaying_a_peer_preserves_the_required_prefix(
    model: CoupledForecaster,
    reverse: bool,
    elapsed: int,
    minimum: int,
    maximum: int,
    remaining: int,
    required_active: int,
) -> None:
    horizon = 6
    controls = {
        "a": ControlSpec(
            values=(0.0, 1.0, 2.0),
            min_active_dwell=minimum,
            max_active_duration=maximum,
            coast_steps=horizon,
            coast_value=1.0,
            effort_cost=1.0,
        ),
        "b": ControlSpec(min_inactive_cooldown=2),
    }
    history = ActuatorHistory(
        current={"a": 1.0 if remaining else 2.0, "b": 0.0},
        dwell_steps={"a": elapsed, "b": 1},
        coast_remaining={"a": remaining},
    )
    plan = model.plan(
        controls=dict(reversed(controls.items())) if reverse else controls,
        states={},
        horizon=horizon,
        actuator_state=history,
    )
    assert plan.feasible and plan.action["b"] == 0.0
    values = _replay(plan=plan)
    assert all(value > 0 for value in values[:required_active])
    assert values[required_active:] == [1.0] * (horizon - required_active)


@pytest.mark.parametrize(
    ("current", "domain", "active"),
    [
        (2.0, ControlSpec(values=(0.0, 5.0)), 5.0),
        (-2.0, ControlSpec(values=(0.0, 5.0)), 5.0),
        (2.0, ControlSpec(bounds=(-0.5, 0.0)), -0.5),
        (-2.0, ControlSpec(bounds=(0.0, 0.5)), 0.5),
        (2.0, ControlSpec(values=(0.0,)), None),
        (-2.0, ControlSpec(bounds=(-0.25, 0.25)), None),
        (2.0, ControlSpec(values=(3.0, 3.25, 5.0), idle_value=3.0), 5.0),
    ],
)
@pytest.mark.parametrize("multi_phase", [False, True])
def test_active_dwell_survives_a_new_domain_or_is_infeasible(
    model: CoupledForecaster,
    current: float,
    domain: ControlSpec,
    active: float | None,
    multi_phase: bool,
) -> None:
    horizon = 4
    spec = replace(domain, min_active_dwell=horizon + 2, effort_cost=1.0)
    plan = model.plan(
        states={},
        controls={"a": spec, "b": ControlSpec(min_inactive_cooldown=1)},
        actuator_state=ActuatorHistory(current={"a": current}, dwell_steps={"a": 2}),
        horizon=horizon,
        multi_phase=multi_phase,
    )
    assert plan.feasible is (active is not None)
    if active is not None:
        assert _replay(plan=plan) == [active] * horizon
    else:
        assert "actuator:temporal_conflict" in plan.binding_constraints
        assert plan.cost.constraint_violation >= horizon


def test_delayed_cycle_preserves_the_prefix_and_detects_a_stale_coast_mask(
    model: CoupledForecaster,
) -> None:
    horizon = 8
    specs = {
        "a": ControlSpec(
            values=(0.0, 0.25, 1.0, 2.0),
            min_active_dwell=4,
            max_active_duration=4,
            coast_steps=2,
            coast_value=1.0,
        ),
        "b": ControlSpec(min_inactive_cooldown=1),
    }
    controls = control._resolve_controls(  # pyright: ignore[reportPrivateUsage] - inspect cycle flags
        model=model,
        controls=specs,
        u_current={"a": 2.0, "b": 0.0},
        actuator_state=ActuatorHistory(dwell_steps={"a": 1}),
    )
    cycle = control._build_cycling_schedule(  # pyright: ignore[reportPrivateUsage] - inspect cycle flags
        u_on={"a": 0.25, "b": 1.0},
        u_off=None,
        on_steps=1,
        rest_steps=1,
        ctrl_list=controls,
        ctrl_map={c.name: c for c in controls},
        horizon=horizon,
        base_traj=np.zeros(shape=(horizon, 2)),
        base_mask=np.zeros(shape=2, dtype=np.bool_),
        registry=model.registry,
        binary=model.base.binary,
        derived_controls=None,
        mutex_groups=(),
        max_active=None,
        feasible_fn=None,
        rem_mode_dwell=0,
        min_mode_dwell=0,
        mode_fn=None,
        cur_mode=None,
        delay=1,
    )
    assert cycle is not None and cycle.coast_mask is not None
    assert list(cycle.traj[:, 0]) == [2.0] * 3 + [1.0] * 2 + [0.25] * 3
    assert list(cycle.traj[:, 1]) == [0.0, 1.0] * 4
    assert list(cycle.coast_mask[:, 0]) == [False] * 3 + [True] * 2 + [False] * 3
    check = control._valid_actuator_timing  # pyright: ignore[reportPrivateUsage] - corrupt one interval
    for index in (1, 3, 4, 6):
        stale = cycle.coast_mask.copy()
        stale[index, 0] = not stale[index, 0]
        assert not check(
            commands=cycle.traj,
            coast_mask=stale,
            controls=controls,
            bounds=list(range(horizon + 1)),
        )


def test_discount_underflow_stays_local_to_the_calculation(model: CoupledForecaster) -> None:
    tiny = 1e-170
    local = CoupledForecaster(capacity=2, backend=model.backend, width=25, horizons=(1,))
    local.register(name="x")
    local.register(name="u", kind="binary")
    warmup = 180
    for tick in range(warmup):
        local.observe(timestamp=tick, observations={"x": (tick // 3 % 7) * tiny, "u": tick % 2})
    plan = partial(
        local.plan,
        states={"x": StateObjective(target=0.0, risk_weight=0.1)},
        controls={"u": ControlSpec()},
        horizon=3,
        max_candidates=6,
    )
    with np.errstate(all="raise", under="ignore"):
        expected = plan()

    def trigger(_: Mapping[str, float]) -> bool:
        assert set(np.geterr().values()) == {"raise"}
        value = np.float64(tiny)
        return bool(value * value)

    with np.errstate(all="raise"):
        actual = plan()
        assert actual.schedule == expected.schedule and actual.cost == expected.cost
        assert actual.feasible is expected.feasible
        with pytest.raises(FloatingPointError, match="underflow"):
            plan(feasible_fn=trigger)
        with pytest.raises(FloatingPointError, match="underflow"):
            plan(mode_fn=trigger)
        assert set(np.geterr().values()) == {"raise"}
