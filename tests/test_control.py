"""Tests for the native constrained receding-horizon trajectory optimizer (plan / optimize)."""

from __future__ import annotations

import copy
import dataclasses
import math
from collections.abc import Hashable, Mapping
from typing import Any

import numpy as np
import pytest

import echo._fast as acceleration
import echo.control as control_mod
from echo import (
    ROLE_SINK,
    ActuatorHistory,
    ControlSpec,
    CostBreakdown,
    CoupledForecaster,
    Phase,
    Plan,
    StateObjective,
    plan_control,
    rollout_batch,
)

HAS_NUMBA = acceleration.available()


def test_direct_phase_cost_and_plan_constructors_reject_inconsistent_results() -> None:
    with pytest.raises(ValueError, match="finite"):
        Phase(duration=1, controls={"u": math.nan})
    with pytest.raises(ValueError, match="constraint_violation"):
        CostBreakdown(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0)
    model = CoupledForecaster(capacity=1, backend="numpy", horizons=(1,), width=25)
    model.register(name="x")
    model.observe(timestamp=0, observations={"x": 0.0})
    cost = CostBreakdown(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    plan = Plan(
        action={"u": 0.0},
        schedule=(Phase(duration=1, controls={"u": 0.0}),),
        rollout=model.rollout(),
        cost=cost,
        feasible=True,
        binding_constraints=(),
        horizon=1,
        candidates_evaluated=1,
    )
    assert plan.feasible
    with pytest.raises(ValueError, match="action"):
        dataclasses.replace(plan, action={"u": math.nan})
    violated = dataclasses.replace(cost, constraint_violation=1.0)
    with pytest.raises(ValueError, match="feasible"):
        dataclasses.replace(plan, cost=violated)
    for changes, message in (
        ({"horizon": 0}, "horizon"),
        ({"schedule": ()}, "schedule"),
        ({"schedule": (Phase(duration=2, controls={"u": 0.0}),)}, "horizon"),
        ({"action": {"u": 1.0}}, "action"),
        ({"candidates_evaluated": 0}, "candidates_evaluated"),
    ):
        with pytest.raises(ValueError, match=message):
            dataclasses.replace(plan, **changes)
    extended = dataclasses.replace(
        plan,
        horizon=2,
        candidates_evaluated=2,
        schedule=(
            Phase(duration=1, controls={"u": 0.0}),
            Phase(duration=1, controls={"u": 1.0}),
        ),
    )
    assert extended.horizon == 2 and len(extended.schedule) == 2
    varying_derived = dataclasses.replace(
        plan,
        horizon=2,
        schedule=(
            Phase(duration=1, controls={"u": 0.0}),
            Phase(duration=1, controls={"u": 1.0, "derived": 2.0}),
        ),
    )
    assert varying_derived.schedule[1].controls["derived"] == 2.0
    plan.action["u"] = 2.0
    assert plan.schedule[0].controls["u"] == 0.0
    extended.schedule[0].controls["u"] = 3.0
    assert plan.schedule[0].controls["u"] == 0.0


def _train_two_zone_system(
    minutes: int = 360,
    backend: str = "numpy",
) -> tuple[CoupledForecaster, dict[str, float], int]:
    """Train a coupled 2-state, 2-binary + 1-continuous actuator, exogenous + sink system."""
    m = CoupledForecaster(capacity=10, backend=backend)
    m.register(name="x1", kind="real", role="state")
    m.register(name="x2", kind="real", role="state")
    m.register(name="exo", kind="real", role="exogenous")
    m.register(name="u1", kind="binary", role="control")
    m.register(name="u2", kind="binary", role="control")
    m.register(name="u_mod", kind="real", role="control")
    m.register(name="u_psi", kind="binary", role="control")
    m.register(name="ref", kind="real", role="sink")

    rng = np.random.default_rng(seed=42)
    x1, x2 = 20.0, 20.0
    for t in range(minutes):
        exo = 12.0 + 4.0 * math.sin(2.0 * math.pi * t / 180.0)
        u1 = float((t // 15) % 2)
        u2 = float(((t + 7) // 20) % 2)
        u_mod = 80.0 if ((t // 25) % 2 == 1) else (30.0 if ((t // 12) % 2 == 1) else 0.0)
        u_psi = 1.0 if (u1 > 0.5 or u2 > 0.5) else 0.0
        # Periodic sink reference schedule
        ref = 23.0 if (t % 120) >= 60 else 19.0
        dx1 = (
            0.22 * u1
            + 0.0025 * u_mod
            + 0.04 * u_psi
            + 0.015 * (x2 - x1)
            + 0.012 * (exo - x1)
            + float(rng.normal(loc=0.0, scale=0.004))
        )
        dx2 = (
            0.20 * u2
            + 0.04 * u_psi
            + 0.015 * (x1 - x2)
            + 0.012 * (exo - x2)
            + float(rng.normal(loc=0.0, scale=0.004))
        )
        x1 += dx1
        x2 += dx2
        m.observe(
            timestamp=t,
            observations={
                "x1": round(x1, ndigits=4),
                "x2": round(x2, ndigits=4),
                "exo": round(exo, ndigits=4),
                "u1": u1,
                "u2": u2,
                "u_mod": u_mod,
                "u_psi": u_psi,
                "ref": ref,
            },
        )
    return m, {"x1": x1, "x2": x2, "exo": 12.0}, minutes


def _train_single_zone_bipolar(
    minutes: int = 360,
    backend: str = "numpy",
) -> tuple[CoupledForecaster, float, int]:
    """Train a 1-state system with opposing positive/negative actuators and exogenous drift."""
    m = CoupledForecaster(capacity=8, backend=backend)
    m.register(name="s", kind="real", role="state")
    m.register(name="exo", kind="real", role="exogenous")
    m.register(name="u_pos", kind="binary", role="control")
    m.register(name="u_neg", kind="binary", role="control")
    m.register(name="u_cont", kind="real", role="control")

    rng = np.random.default_rng(seed=107)
    s = 50.0
    for t in range(minutes):
        exo = 46.0 + 3.0 * math.sin(2.0 * math.pi * t / 180.0)
        if t >= minutes - 5:
            u_pos, u_neg, u_cont = 0.0, 0.0, 0.0
        else:
            u_pos = float((t % 30) < 10)
            u_neg = float(15 <= (t % 30) < 25)
            u_cont = float(((t // 18) % 5) * 25.0)
        s += (
            0.35 * u_pos
            - 0.35 * u_neg
            + 0.004 * u_cont
            + 0.015 * (exo - s)
            + float(rng.normal(loc=0.0, scale=0.004))
        )
        m.observe(
            timestamp=t,
            observations={
                "s": round(s, ndigits=4),
                "exo": round(exo, ndigits=4),
                "u_pos": u_pos,
                "u_neg": u_neg,
                "u_cont": u_cont,
            },
        )
    return m, s, minutes


def test_coupled_tracking_deadband_asymmetric_priority_and_sink_reference() -> None:
    """Test multi-channel tracking, deadband zero-cost region, asymmetric weights,
    channel priorities, and sink reference_channel forecasting."""
    m, cur, _ = _train_two_zone_system(minutes=360)
    x1_now, x2_now = cur["x1"], cur["x2"]

    # 1. Multi-channel coupled tracking: x1 needs raising, x2 is already above target
    plan = m.plan(
        states={
            "x1": StateObjective(target=x1_now + 3.0, weight=2.0),
            "x2": StateObjective(target=x2_now - 2.0, weight=2.0),
        },
        controls={"u1": ControlSpec(), "u2": ControlSpec()},
        u_current={"u1": 0.0, "u2": 0.0},
        horizon=25,
    )
    assert isinstance(plan, Plan)
    assert isinstance(plan.cost, CostBreakdown)
    assert plan.feasible
    assert plan.horizon == 25
    assert plan.candidates_evaluated >= 4
    assert plan.action["u1"] == 1.0
    assert plan.action["u2"] == 0.0
    assert sum(ph.duration for ph in plan.schedule) == 25
    # optimize() alias produces identical result
    plan_opt = m.optimize(
        states={
            "x1": StateObjective(target=x1_now + 3.0, weight=2.0),
            "x2": StateObjective(target=x2_now - 2.0, weight=2.0),
        },
        controls={"u1": ControlSpec(), "u2": ControlSpec()},
        u_current={"u1": 0.0, "u2": 0.0},
        horizon=25,
    )
    assert plan_opt.action == plan.action
    assert plan_opt.cost == plan.cost

    # 2. Deadband: wide band containing current trajectory -> zero tracking cost, stays idle
    plan_band = m.plan(
        states={
            "x1": StateObjective(low=x1_now - 10.0, high=x1_now + 10.0),
            "x2": StateObjective(low=x2_now - 10.0, high=x2_now + 10.0),
        },
        controls={
            "u1": ControlSpec(effort_cost=0.1),
            "u2": ControlSpec(effort_cost=0.1),
        },
        u_current={"u1": 0.0, "u2": 0.0},
        horizon=20,
    )
    assert plan_band.cost.tracking == 0.0
    assert plan_band.action["u1"] == 0.0
    assert plan_band.action["u2"] == 0.0

    # 3. Asymmetric weights: heavily penalizing under-shoot vs over-shoot activates actuator
    m_bi, s_now, _ = _train_single_zone_bipolar(minutes=360)
    plan_under_heavy = m_bi.plan(
        states={
            "s": StateObjective(
                target=s_now + 0.3,
                under_weight=50.0,
                over_weight=0.1,
            )
        },
        controls={"u_pos": ControlSpec(effort_cost=0.05)},
        u_current={"u_pos": 0.0},
        horizon=20,
        multi_phase=False,
    )
    plan_over_heavy = m_bi.plan(
        states={
            "s": StateObjective(
                target=s_now + 0.3,
                under_weight=0.1,
                over_weight=50.0,
            )
        },
        controls={"u_pos": ControlSpec(effort_cost=0.05)},
        u_current={"u_pos": 0.0},
        horizon=20,
        multi_phase=False,
    )
    assert plan_under_heavy.action["u_pos"] == 1.0
    assert plan_over_heavy.action["u_pos"] == 0.0

    # 4. Priority weights with max_active=1: higher-weight node wins the shared actuator slot
    plan_p1 = m.plan(
        states={
            "x1": StateObjective(target=x1_now + 4.0, weight=20.0),
            "x2": StateObjective(target=x2_now + 4.0, weight=1.0),
        },
        controls={"u1": ControlSpec(), "u2": ControlSpec()},
        u_current={"u1": 0.0, "u2": 0.0},
        max_active=1,
        horizon=20,
    )
    plan_p2 = m.plan(
        states={
            "x1": StateObjective(target=x1_now + 4.0, weight=1.0),
            "x2": StateObjective(target=x2_now + 4.0, weight=20.0),
        },
        controls={"u1": ControlSpec(), "u2": ControlSpec()},
        u_current={"u1": 0.0, "u2": 0.0},
        max_active=1,
        horizon=20,
    )
    assert plan_p1.action["u1"] == 1.0 and plan_p1.action["u2"] == 0.0
    assert plan_p2.action["u2"] == 1.0 and plan_p2.action["u1"] == 0.0

    # 5. Sink reference_channel drives tracking without explicit numeric target
    plan_sink = m.plan(
        states={"x1": StateObjective(reference_channel="ref", weight=2.0)},
        controls={"u1": ControlSpec()},
        u_current={"u1": 0.0},
        horizon=20,
    )
    assert plan_sink.feasible
    assert math.isfinite(plan_sink.cost.tracking)
    # Rollout cursor is pre-configured and matches finite forecast
    at_h = plan_sink.rollout.at(t=20)
    assert at_h["x1"] is not None and math.isfinite(at_h["x1"])


def test_effort_and_switching_cost_eliminate_chatter() -> None:
    """Closed-loop switching count drops sharply with switch_cost > 0 vs switch_cost == 0."""
    m0, s0, t0 = _train_single_zone_bipolar(minutes=360)
    rng = np.random.default_rng(seed=99)
    noise = rng.normal(loc=0.0, scale=0.22, size=50)

    def _run_closed_loop(switch_cost: float) -> int:
        # Rebuild identical fresh model for fair comparison
        m, s_cur, t_cur = _train_single_zone_bipolar(minutes=360)
        target = s_cur + 0.1
        u_prev = 0.0
        switches = 0
        for step_i in range(len(noise)):
            plan = m.plan(
                states={"s": StateObjective(target=target, weight=1.0)},
                controls={
                    "u_pos": ControlSpec(effort_cost=0.02, switch_cost=switch_cost),
                },
                u_current={"u_pos": u_prev},
                horizon=12,
                multi_phase=False,
            )
            u_cmd = plan.action["u_pos"]
            if u_cmd != u_prev:
                switches += 1
            u_prev = u_cmd
            exo = 46.0
            s_cur += 0.35 * u_cmd + 0.015 * (exo - s_cur) + float(noise[step_i])
            m.observe(
                timestamp=t_cur + step_i,
                observations={
                    "s": round(s_cur, ndigits=4),
                    "exo": exo,
                    "u_pos": u_cmd,
                    "u_neg": 0.0,
                    "u_cont": 0.0,
                },
            )
        return switches

    switches_zero = _run_closed_loop(switch_cost=0.0)
    switches_penalized = _run_closed_loop(switch_cost=25.0)
    assert switches_penalized < switches_zero

    # Also verify effort_cost suppresses wasteful activation near target
    plan_free = m0.plan(
        states={"s": StateObjective(target=s0 + 0.25, weight=1.0)},
        controls={"u_pos": ControlSpec(effort_cost=0.0)},
        u_current={"u_pos": 0.0},
        horizon=10,
        multi_phase=False,
    )
    plan_costly = m0.plan(
        states={"s": StateObjective(target=s0 + 0.25, weight=1.0)},
        controls={"u_pos": ControlSpec(effort_cost=50.0)},
        u_current={"u_pos": 0.0},
        horizon=10,
        multi_phase=False,
    )
    assert plan_free.action["u_pos"] == 1.0
    assert plan_costly.action["u_pos"] == 0.0
    assert t0 == 360


def test_hard_state_bounds_and_infeasible_fallback() -> None:
    """Hard bounds strictly beat infeasible trajectories; impossible bounds return
    feasible=False with named binding_constraints and minimum violation."""
    m, s_now, _ = _train_single_zone_bipolar(minutes=360)

    # Without hard_max, target = s_now + 6.0 activates u_pos=1 continuously.
    # With hard_max = s_now + 0.5, solver must stay within hard_max across 0..H.
    hard_cap = s_now + 0.5
    plan_safe = m.plan(
        states={"s": StateObjective(target=s_now + 6.0, hard_max=hard_cap)},
        controls={"u_pos": ControlSpec(), "u_neg": ControlSpec()},
        u_current={"u_pos": 0.0, "u_neg": 0.0},
        mutex_groups=(("u_pos", "u_neg"),),
        horizon=20,
    )
    assert plan_safe.feasible
    assert plan_safe.cost.constraint_violation == 0.0
    for k in range(21):
        val = plan_safe.rollout.at(t=k)["s"]
        assert val is not None and val <= hard_cap + 1e-6
    assert "state:s:hard_max" in plan_safe.binding_constraints

    # Impossible hard_min far above current state -> feasible=False, minimum-violation u_pos=1
    plan_infeas = m.plan(
        states={"s": StateObjective(target=s_now + 30.0, hard_min=s_now + 25.0)},
        controls={"u_pos": ControlSpec(), "u_neg": ControlSpec()},
        u_current={"u_pos": 0.0, "u_neg": 0.0},
        mutex_groups=(("u_pos", "u_neg"),),
        horizon=15,
    )
    assert not plan_infeas.feasible
    assert plan_infeas.cost.constraint_violation > 0.0
    assert "state:s:hard_min" in plan_infeas.binding_constraints
    assert plan_infeas.action["u_pos"] == 1.0
    assert plan_infeas.action["u_neg"] == 0.0


def test_actuator_temporal_constraints() -> None:
    """Test min_active_dwell, min_inactive_cooldown (via delayed start), max_active_duration,
    min_mode_dwell, coast_remaining, and mandatory post-action coast_steps."""
    m, s_now, _ = _train_single_zone_bipolar(minutes=360)

    # 1. min_active_dwell: u_pos currently active for 3 ticks with min_active_dwell=8
    # Even though target is far below s_now, u_pos must remain active at tick 1 (for 5 more ticks)
    plan_dwell = m.plan(
        states={"s": StateObjective(target=s_now - 6.0)},
        controls={"u_pos": ControlSpec(min_active_dwell=8)},
        actuator_state=ActuatorHistory(current={"u_pos": 1.0}, dwell_steps={"u_pos": 3}),
        horizon=20,
    )
    assert plan_dwell.action["u_pos"] == 1.0
    assert plan_dwell.schedule[0].duration >= 5
    assert "control:u_pos:min_active_dwell" in plan_dwell.binding_constraints

    # 2. min_inactive_cooldown satisfied via delayed start!
    # u_pos inactive for 2 ticks with cooldown=8 -> must stay idle 6 ticks, then activate
    plan_rho = m.plan(
        states={"s": StateObjective(target=s_now + 8.0)},
        controls={"u_pos": ControlSpec(min_inactive_cooldown=8)},
        actuator_state=ActuatorHistory(current={"u_pos": 0.0}, dwell_steps={"u_pos": 2}),
        horizon=25,
        multi_phase=True,
    )
    assert plan_rho.action["u_pos"] == 0.0
    assert "control:u_pos:min_inactive_cooldown" in plan_rho.binding_constraints
    assert len(plan_rho.schedule) >= 2
    assert plan_rho.schedule[0].controls["u_pos"] == 0.0
    assert plan_rho.schedule[0].duration >= 6
    assert any(ph.controls["u_pos"] == 1.0 for ph in plan_rho.schedule[1:])

    # 3. max_active_duration:
    # (a) u_pos active for 8 ticks with max_active_duration=10 & cooldown=20 -> stays on 2 then off
    plan_max = m.plan(
        states={"s": StateObjective(target=s_now + 10.0)},
        controls={"u_pos": ControlSpec(max_active_duration=10, min_inactive_cooldown=20)},
        actuator_state=ActuatorHistory(current={"u_pos": 1.0}, dwell_steps={"u_pos": 8}),
        horizon=20,
    )
    assert plan_max.action["u_pos"] == 1.0
    assert plan_max.schedule[0].duration == 2
    assert plan_max.schedule[1].controls["u_pos"] == 0.0
    assert "control:u_pos:max_active_duration" in plan_max.binding_constraints

    # (b) u_pos already at max_active_duration (dwell=10) -> forced immediate shutoff at tick 1
    plan_max_zero = m.plan(
        states={"s": StateObjective(target=s_now + 10.0)},
        controls={"u_pos": ControlSpec(max_active_duration=10)},
        actuator_state=ActuatorHistory(current={"u_pos": 1.0}, dwell_steps={"u_pos": 10}),
        horizon=20,
    )
    assert plan_max_zero.action["u_pos"] == 0.0
    assert "control:u_pos:max_active_duration" in plan_max_zero.binding_constraints

    # 4. min_mode_dwell: in "pos" mode for 3 ticks, min_mode_dwell=7 -> cannot flip to "neg"
    def _mode(u: dict[str, float] | object) -> str:
        assert isinstance(u, dict)
        if u["u_pos"] > 0.5:
            return "pos"
        if u["u_neg"] > 0.5:
            return "neg"
        return "idle"

    plan_mode = m.plan(
        states={"s": StateObjective(target=s_now - 8.0)},
        controls={"u_pos": ControlSpec(), "u_neg": ControlSpec()},
        actuator_state=ActuatorHistory(
            current={"u_pos": 1.0, "u_neg": 0.0},
            mode_dwell_steps=3,
        ),
        mutex_groups=(("u_pos", "u_neg"),),
        min_mode_dwell=7,
        mode_fn=_mode,
        horizon=20,
    )
    assert _mode(plan_mode.action) == "pos"
    assert plan_mode.schedule[0].duration >= 4
    assert "mode:min_mode_dwell" in plan_mode.binding_constraints

    # 5. coast_remaining: modulating control currently in coast at coast_value=20.0 for 4 ticks
    plan_crem = m.plan(
        states={"s": StateObjective(target=s_now + 10.0)},
        controls={
            "u_cont": ControlSpec(
                bounds=(0.0, 100.0),
                coast_steps=4,
                coast_value=20.0,
                idle_value=0.0,
                active_threshold=25.0,
            )
        },
        actuator_state=ActuatorHistory(current={"u_cont": 20.0}, coast_remaining={"u_cont": 4}),
        horizon=20,
        multi_phase=True,
    )
    assert plan_crem.action["u_cont"] == 20.0
    assert plan_crem.schedule[0].duration >= 4
    assert "control:u_cont:coast_remaining" in plan_crem.binding_constraints
    assert any(ph.controls["u_cont"] > 50.0 for ph in plan_crem.schedule[1:])

    # 6. Mandatory post-action coast_steps (active -> coast -> idle)
    plan_coast = m.plan(
        states={"s": StateObjective(target=s_now + 1.0)},
        controls={
            "u_cont": ControlSpec(
                values=(0.0, 20.0, 100.0),
                min_active_dwell=3,
                max_active_duration=5,
                min_inactive_cooldown=15,
                coast_steps=4,
                coast_value=20.0,
                idle_value=0.0,
                active_threshold=25.0,
            )
        },
        actuator_state=ActuatorHistory(current={"u_cont": 100.0}, dwell_steps={"u_cont": 2}),
        horizon=20,
        multi_phase=True,
    )
    # Active (1..3 ticks) -> Coast (20.0 for 4 ticks) -> Idle (0.0)
    vals_seq = [ph.controls["u_cont"] for ph in plan_coast.schedule]
    assert vals_seq == [100.0, 20.0, 0.0]
    assert 1 <= plan_coast.schedule[0].duration <= 3
    assert plan_coast.schedule[1].duration == 4


def test_derived_controls_mutex_max_active_and_feasible_fn() -> None:
    """Test derived_controls merge, mutex_groups, max_active, and custom feasible_fn."""
    m, cur, _ = _train_two_zone_system(minutes=360)
    x1_now, x2_now = cur["x1"], cur["x2"]

    # derived_controls sets u_psi = 1 whenever u1 or u2 is active
    plan_der = m.plan(
        states={
            "x1": StateObjective(target=x1_now + 4.0),
            "x2": StateObjective(target=x2_now + 4.0),
        },
        controls={"u1": ControlSpec(), "u2": ControlSpec()},
        u_current={"u1": 0.0, "u2": 0.0},
        derived_controls=lambda u: {"u_psi": 1.0 if (u["u1"] > 0.5 or u["u2"] > 0.5) else 0.0},
        horizon=20,
    )
    assert plan_der.action["u1"] == 1.0
    assert plan_der.action["u2"] == 1.0
    assert plan_der.action["u_psi"] == 1.0
    for ph in plan_der.schedule:
        expected_psi = 1.0 if (ph.controls["u1"] > 0.5 or ph.controls["u2"] > 0.5) else 0.0
        assert ph.controls["u_psi"] == expected_psi

    # mutex_groups forbids u1 and u2 active simultaneously
    plan_mux = m.plan(
        states={
            "x1": StateObjective(target=x1_now + 5.0),
            "x2": StateObjective(target=x2_now + 5.0),
        },
        controls={"u1": ControlSpec(), "u2": ControlSpec()},
        u_current={"u1": 0.0, "u2": 0.0},
        mutex_groups=(("u1", "u2"),),
        horizon=20,
    )
    for ph in plan_mux.schedule:
        assert not (ph.controls["u1"] > 0.5 and ph.controls["u2"] > 0.5)

    # feasible_fn rejects u1 == 1.0 -> only u2 can activate
    plan_fn = m.plan(
        states={
            "x1": StateObjective(target=x1_now + 5.0),
            "x2": StateObjective(target=x2_now + 5.0),
        },
        controls={"u1": ControlSpec(), "u2": ControlSpec()},
        u_current={"u1": 0.0, "u2": 0.0},
        feasible_fn=lambda u: u["u1"] < 0.5,
        horizon=20,
    )
    for ph in plan_fn.schedule:
        assert ph.controls["u1"] == 0.0
    assert plan_fn.action["u2"] == 1.0


def test_multi_phase_early_shutoff_and_delayed_start() -> None:
    """Multi-phase early shutoff beats constant hold by avoiding overshoot, and delayed
    start beats constant hold when target ramp arrives later in the horizon."""
    m, s_now, _ = _train_single_zone_bipolar(minutes=360)

    # 1. Early shutoff into coast avoids overshoot
    target_modest = s_now + 2.0
    plan_const = m.plan(
        states={"s": StateObjective(target=target_modest)},
        controls={"u_pos": ControlSpec(coast_steps=3)},
        u_current={"u_pos": 0.0},
        horizon=30,
        multi_phase=False,
    )
    plan_mp = m.plan(
        states={"s": StateObjective(target=target_modest)},
        controls={"u_pos": ControlSpec(coast_steps=3)},
        u_current={"u_pos": 0.0},
        horizon=30,
        multi_phase=True,
    )
    assert plan_mp.action["u_pos"] == 1.0
    assert len(plan_mp.schedule) >= 2
    assert plan_mp.schedule[0].controls["u_pos"] == 1.0
    assert plan_mp.schedule[0].duration < 30
    assert plan_mp.schedule[-1].controls["u_pos"] == 0.0
    assert plan_mp.cost.total < plan_const.cost.total

    # 2. Delayed start beats constant hold when target is current level for 25 ticks then ramps up
    def _late_ramp(t: int) -> float:
        return s_now if t <= 25 else s_now + 5.0

    plan_delay_const = m.plan(
        states={"s": StateObjective(target=_late_ramp)},
        controls={"u_pos": ControlSpec()},
        u_current={"u_pos": 0.0},
        horizon=45,
        discount_by_uncertainty=False,
        multi_phase=False,
    )
    plan_delay_mp = m.plan(
        states={"s": StateObjective(target=_late_ramp)},
        controls={"u_pos": ControlSpec()},
        u_current={"u_pos": 0.0},
        horizon=45,
        discount_by_uncertainty=False,
        multi_phase=True,
    )
    assert plan_delay_mp.action["u_pos"] == 0.0
    assert len(plan_delay_mp.schedule) >= 2
    assert plan_delay_mp.schedule[0].controls["u_pos"] == 0.0
    assert any(ph.controls["u_pos"] == 1.0 for ph in plan_delay_mp.schedule[1:])
    assert plan_delay_mp.cost.total < plan_delay_const.cost.total


def test_continuous_mixed_and_large_12_actuator_space() -> None:
    """Test bounded continuous modulating control, mixed binary+continuous, and
    12-actuator (2^12=4096) sensitivity-guided search well within max_candidates."""
    m, s_now, _ = _train_single_zone_bipolar(minutes=360)

    # 1. Continuous bounded control picks interior modulation (0 < u < 100) near equilibrium
    plan_cont = m.plan(
        states={"s": StateObjective(target=s_now + 0.1)},
        controls={"u_cont": ControlSpec(bounds=(0.0, 100.0), effort_cost=0.0005)},
        u_current={"u_cont": 0.0},
        horizon=25,
        multi_phase=False,
    )
    assert 10.0 < plan_cont.action["u_cont"] < 90.0

    # 2. Mixed binary + continuous control
    m2, cur2, _ = _train_two_zone_system(minutes=360)
    plan_mix = m2.plan(
        states={
            "x1": StateObjective(target=cur2["x1"] + 3.0),
            "x2": StateObjective(target=cur2["x2"] + 2.5),
        },
        controls={
            "u1": ControlSpec(),
            "u2": ControlSpec(),
            "u_mod": ControlSpec(bounds=(0.0, 100.0)),
        },
        u_current={"u1": 0.0, "u2": 0.0, "u_mod": 0.0},
        horizon=20,
    )
    assert plan_mix.feasible
    assert plan_mix.action["u2"] == 1.0
    assert 0.0 <= plan_mix.action["u_mod"] <= 100.0

    # 3. 12 binary actuators (2^12 = 4096 combinations): must NOT brute-force
    m12 = CoupledForecaster(capacity=16, backend="numpy")
    m12.register(name="y1", kind="real", role="state")
    m12.register(name="y2", kind="real", role="state")
    for idx in range(12):
        m12.register(name=f"a{idx}", kind="binary", role="control")

    rng = np.random.default_rng(seed=77)
    y1, y2 = 10.0, 10.0
    for t in range(320):
        acts = {f"a{i}": float((t // (7 + i)) % 2) for i in range(12)}
        # a0, a1 strongly drive y1 up; a2, a3 drive y2 up; others weak/zero
        y1 += (
            0.25 * acts["a0"]
            + 0.20 * acts["a1"]
            - 0.03 * (y1 - 10.0)
            + float(rng.normal(loc=0, scale=0.005))
        )
        y2 += (
            0.25 * acts["a2"]
            + 0.20 * acts["a3"]
            - 0.03 * (y2 - 10.0)
            + float(rng.normal(loc=0, scale=0.005))
        )
        m12.observe(
            timestamp=t,
            observations={"y1": round(y1, ndigits=4), "y2": round(y2, ndigits=4), **acts},
        )

    plan12 = m12.plan(
        states={
            "y1": StateObjective(target=y1 + 4.0),
            "y2": StateObjective(target=y2 - 2.0),
        },
        controls={f"a{i}": ControlSpec(effort_cost=0.05) for i in range(12)},
        u_current={f"a{i}": 0.0 for i in range(12)},
        horizon=20,
        max_candidates=48,
        multi_phase=False,
    )
    assert plan12.feasible
    assert plan12.candidates_evaluated <= 48
    # Sensitivity-guided search identifies y1 drivers (a0, a1) without activating a2, a3
    assert plan12.action["a0"] == 1.0
    assert plan12.action["a1"] == 1.0
    assert plan12.action["a2"] == 0.0
    assert plan12.action["a3"] == 0.0


def test_epistemic_uncertainty_risk_aversion_and_safe_exploration() -> None:
    """epistemic_weight > 0 avoids unvisited actuator in favor of identified actuator;
    epistemic_weight < 0 yields safe exploration bonus while respecting hard bounds."""
    m = CoupledForecaster(capacity=6, backend="numpy")
    m.register(name="x", kind="real", role="state")
    m.register(name="u_known", kind="binary", role="control")
    m.register(name="u_unseen", kind="binary", role="control")

    rng = np.random.default_rng(seed=55)
    x = 30.0
    for t in range(300):
        # Exercise u_known heavily, NEVER activate u_unseen during training!
        uk = float((t // 12) % 2)
        x += 0.25 * uk - 0.02 * (x - 30.0) + float(rng.normal(loc=0.0, scale=0.005))
        m.observe(
            timestamp=t, observations={"x": round(x, ndigits=4), "u_known": uk, "u_unseen": 0.0}
        )

    # Verify u_unseen produces strictly higher epistemic std than u_known
    epi_known = m.rollout({"u_known": 1.0, "u_unseen": 0.0}).epistemic_uncertainty(t=15)["x"]
    epi_unseen = m.rollout({"u_known": 0.0, "u_unseen": 1.0}).epistemic_uncertainty(t=15)["x"]
    assert epi_known is not None and epi_unseen is not None
    assert epi_unseen > epi_known * 1.5

    # Risk-averse (epistemic_weight > 0): avoids u_unseen
    plan_averse = m.plan(
        states={"x": StateObjective(low=x - 10.0, high=x + 10.0)},
        controls={"u_known": ControlSpec(), "u_unseen": ControlSpec()},
        u_current={"u_known": 0.0, "u_unseen": 0.0},
        mutex_groups=(("u_known", "u_unseen"),),
        feasible_fn=lambda u: (u["u_known"] > 0.5) or (u["u_unseen"] > 0.5),
        epistemic_weight=5.0,
        horizon=15,
        multi_phase=False,
    )
    assert plan_averse.action["u_known"] == 1.0
    assert plan_averse.action["u_unseen"] == 0.0
    assert plan_averse.cost.exploration > 0.0

    # Safe exploration (epistemic_weight < 0): selects u_unseen for information gain
    plan_explore = m.plan(
        states={"x": StateObjective(low=x - 10.0, high=x + 10.0)},
        controls={"u_known": ControlSpec(), "u_unseen": ControlSpec()},
        u_current={"u_known": 0.0, "u_unseen": 0.0},
        mutex_groups=(("u_known", "u_unseen"),),
        feasible_fn=lambda u: (u["u_known"] > 0.5) or (u["u_unseen"] > 0.5),
        epistemic_weight=-5.0,
        horizon=15,
        multi_phase=False,
    )
    assert plan_explore.action["u_unseen"] == 1.0
    assert plan_explore.action["u_known"] == 0.0
    assert plan_explore.cost.exploration < 0.0


def test_exogenous_conditioning_and_latent_disturbance_compensation() -> None:
    """Future exogenous drop and active latent disturbance both induce proactive control."""
    m = CoupledForecaster(capacity=6, backend="numpy")
    m.register(name="s", kind="real", role="state")
    m.register(name="exo", kind="real", role="exogenous")
    m.register(name="u_pos", kind="binary", role="control")

    rng = np.random.default_rng(seed=123)
    s = 50.0
    t_cur = 360
    for t in range(t_cur):
        exo = 45.0 + 10.0 * math.sin(2.0 * math.pi * t / 180.0)
        u_pos = 0.0 if t >= t_cur - 5 else float((t // 15) % 2)
        s += 0.20 * u_pos + 0.025 * (exo - s) + float(rng.normal(loc=0.0, scale=0.003))
        m.observe(
            timestamp=t,
            observations={"s": round(s, ndigits=4), "exo": round(exo, ndigits=4), "u_pos": u_pos},
        )
    s_now = s

    # 1. Exogenous trajectory conditioning: warm vs freezing exogenous forecast
    plan_warm_exo = m.plan(
        states={"s": StateObjective(target=s_now)},
        controls={"u_pos": ControlSpec(effort_cost=0.15)},
        u_current={"u_pos": 0.0},
        exogenous={"exo": s_now + 12.0},
        horizon=20,
        multi_phase=True,
    )
    plan_cold_exo = m.plan(
        states={"s": StateObjective(target=s_now)},
        controls={"u_pos": ControlSpec(effort_cost=0.15)},
        u_current={"u_pos": 0.0},
        exogenous={"exo": s_now - 20.0},
        horizon=20,
        multi_phase=True,
    )
    assert plan_warm_exo.action["u_pos"] == 0.0
    assert plan_cold_exo.action["u_pos"] == 1.0

    # 2. Active latent disturbance compensation: inject sustained unmodeled negative drift
    for k in range(15):
        t_step = t_cur + k
        exo = 45.0 + 10.0 * math.sin(2.0 * math.pi * t_step / 180.0)
        s += -0.25 + 0.025 * (exo - s) + float(rng.normal(loc=0.0, scale=0.003))
        m.observe(
            timestamp=t_step,
            observations={"s": round(s, ndigits=4), "exo": round(exo, ndigits=4), "u_pos": 0.0},
        )
    dist = m.disturbances()["s"]
    assert dist is not None and dist.active and dist.drift < -0.15

    plan_with_dist = m.plan(
        states={"s": StateObjective(target=s)},
        controls={"u_pos": ControlSpec(effort_cost=0.15)},
        u_current={"u_pos": 0.0},
        exogenous={"exo": s},
        horizon=20,
        include_disturbance=True,
        multi_phase=False,
    )
    plan_no_dist = m.plan(
        states={"s": StateObjective(target=s)},
        controls={"u_pos": ControlSpec(effort_cost=0.15)},
        u_current={"u_pos": 0.0},
        exogenous={"exo": s},
        horizon=20,
        include_disturbance=False,
        multi_phase=False,
    )
    assert plan_with_dist.action["u_pos"] == 1.0
    assert plan_no_dist.action["u_pos"] == 0.0


def test_determinism_auto_horizon_and_validation() -> None:
    """Derive a horizon, validate inputs and repeat identical plans without model writes."""
    backend = "numba" if HAS_NUMBA else "numpy"
    m = CoupledForecaster(capacity=12, backend=backend)
    for i in range(6):
        m.register(name=f"z{i}", kind="real", role="state")
    for i in range(5):
        m.register(name=f"c{i}", kind="binary", role="control")
    m.register(name="exo", kind="real", role="exogenous")

    rng = np.random.default_rng(seed=2026)
    z = np.full(shape=6, fill_value=20.0, dtype=np.float64)
    for t in range(300):
        exo = 10.0 + 5.0 * math.sin(2.0 * math.pi * t / 180.0)
        c = np.array([float((t // (11 + 3 * i)) % 2) for i in range(5)], dtype=np.float64)
        for i in range(6):
            drive = 0.25 * c[i] if i < 5 else 0.15 * c[0]
            neigh = 0.01 * (z[(i + 1) % 6] - z[i])
            z[i] += drive + neigh + 0.01 * (exo - z[i]) + float(rng.normal(loc=0.0, scale=0.005))
        obs: dict[str, float | None] = {"exo": round(exo, ndigits=4)}
        for i in range(6):
            obs[f"z{i}"] = round(float(z[i]), ndigits=4)
        for i in range(5):
            obs[f"c{i}"] = float(c[i])
        m.observe(timestamp=t, observations=obs)

    states = {
        f"z{i}": StateObjective(target=float(z[i]) + (2.0 if i % 2 == 0 else -1.0))
        for i in range(6)
    }
    controls = {f"c{i}": ControlSpec(effort_cost=0.05, switch_cost=0.5) for i in range(5)}
    u_cur = {f"c{i}": 0.0 for i in range(5)}

    # Auto-derived horizon (horizon=None)
    p_auto = m.plan(states=states, controls=controls, u_current=u_cur)
    assert p_auto.horizon >= 10
    assert p_auto.feasible
    assert isinstance(p_auto.schedule[0], Phase)

    # Strict determinism across repeated calls (and zero model mutation)
    xhat_before = m.fusion.xhat.copy()
    p1 = plan_control(model=m, states=states, controls=controls, u_current=u_cur, horizon=30)
    p2 = plan_control(model=m, states=states, controls=controls, u_current=u_cur, horizon=30)
    assert p1.action == p2.action
    assert p1.schedule == p2.schedule
    assert p1.cost == p2.cost
    assert p1.binding_constraints == p2.binding_constraints
    assert p1.candidates_evaluated == p2.candidates_evaluated
    assert np.array_equal(m.fusion.xhat, xhat_before, equal_nan=True)

    assert p1.horizon == p2.horizon == 30
    assert 1 <= p1.candidates_evaluated <= 64

    # Input validation
    with pytest.raises(KeyError):
        m.plan(states={"missing": StateObjective(target=1.0)}, controls=controls)
    with pytest.raises(KeyError):
        m.plan(states=states, controls={"missing": ControlSpec()})
    with pytest.raises(ValueError):
        m.plan(states=states, controls={})
    cold = CoupledForecaster(capacity=4)
    cold.register(name="a", kind="real", role="state")
    cold.register(name="u", kind="binary", role="control")
    with pytest.raises(ValueError):
        cold.plan(states={"a": StateObjective(target=1.0)}, controls={"u": ControlSpec()})


@pytest.mark.skipif(not HAS_NUMBA, reason="numba backend unavailable")
def test_numpy_numba_plan_parity() -> None:
    """NumPy and Numba backends return matching plans and costs."""
    m_np, cur, _ = _train_two_zone_system(minutes=300, backend="numpy")
    m_nb, _, _ = _train_two_zone_system(minutes=300, backend="numba")

    states = {
        "x1": StateObjective(target=cur["x1"] + 2.5, hard_max=cur["x1"] + 6.0),
        "x2": StateObjective(target=cur["x2"] + 1.5),
    }
    controls = {
        "u1": ControlSpec(effort_cost=0.05, switch_cost=0.5, coast_steps=2),
        "u2": ControlSpec(effort_cost=0.05, switch_cost=0.5),
    }
    p_np = m_np.plan(states=states, controls=controls, u_current={"u1": 0.0, "u2": 0.0}, horizon=25)
    p_nb = m_nb.plan(states=states, controls=controls, u_current={"u1": 0.0, "u2": 0.0}, horizon=25)
    assert p_np.action == p_nb.action
    assert p_np.schedule == p_nb.schedule
    assert math.isclose(p_np.cost.total, p_nb.cost.total, rel_tol=1e-6, abs_tol=1e-6)


def test_cycling_pulse_prevents_single_pulse_procrastination() -> None:
    """With a strong actuator and tight hard_max, Stage 2a cycling pulses start immediately
    at d=0 instead of procrastinating with delayed-start idle."""
    m = CoupledForecaster(capacity=6, backend="numpy")
    m.register(name="z", kind="real", role="state")
    m.register(name="exo", kind="real", role="exogenous")
    m.register(name="u", kind="binary", role="control")

    rng = np.random.default_rng(seed=314)
    z = 20.0
    for t in range(360):
        exo = 4.0 + 2.0 * math.sin(2.0 * math.pi * t / 180.0)
        u = 0.0 if t >= 355 else float((t // 4) % 2)
        # Strong positive drive (+0.55/step) with meaningful passive decay (~ -0.24/step)
        z += 0.55 * u + 0.015 * (exo - z) + float(rng.normal(loc=0.0, scale=0.004))
        m.observe(
            timestamp=t,
            observations={"z": round(z, ndigits=4), "exo": round(exo, ndigits=4), "u": u},
        )

    # Target slightly above current state, tight hard_max prevents long single pulses
    target = z + 0.5
    hard_cap = target + 0.9
    plan = m.plan(
        states={"z": StateObjective(target=target, hard_max=hard_cap)},
        controls={
            "u": ControlSpec(
                effort_cost=0.05,
                switch_cost=1.0,
                min_active_dwell=2,
                min_inactive_cooldown=2,
            )
        },
        actuator_state=ActuatorHistory(current={"u": 0.0}, dwell_steps={"u": 10}),
        exogenous={"exo": 4.0},
        horizon=20,
        multi_phase=True,
    )
    assert plan.feasible
    assert plan.cost.constraint_violation == 0.0
    # Must act immediately (no procrastination!) and cycle cleanly within hard_max
    assert plan.action["u"] == 1.0
    assert len(plan.schedule) >= 3
    assert sum(ph.duration for ph in plan.schedule) == 20
    # Verify dwell/cooldown respected across every phase and switching cost matches transitions
    n_sw = 0
    prev_u = 0.0
    for idx, ph in enumerate(plan.schedule):
        cur_u = ph.controls["u"]
        if cur_u != prev_u:
            n_sw += 1
            prev_u = cur_u
        if idx < len(plan.schedule) - 1:
            assert ph.duration >= 2
    assert plan.cost.switching == pytest.approx(float(n_sw), abs=1e-9)
    for k in range(21):
        val = plan.rollout.at(t=k)["z"]
        assert val is not None and val <= hard_cap + 1e-6


# ---------------------------------------------------------------------------
# Planner constraints and validation
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def two_zone() -> tuple[CoupledForecaster, dict[str, float]]:
    """Shared read-only two-node model (``plan`` never mutates the forecaster)."""
    m, cur, _ = _train_two_zone_system(minutes=360)
    return m, cur


def test_plan_never_schedules_values_outside_declared_domain(
    two_zone: tuple[CoupledForecaster, dict[str, float]],
) -> None:
    """idle/coast values outside a declared values/bounds domain are rejected, and plans
    with a valid in-domain idle value never leave the domain."""
    m, _ = two_zone
    with pytest.raises(ValueError, match="idle_value"):
        ControlSpec(bounds=(40.0, 80.0))
    with pytest.raises(ValueError, match="idle_value"):
        ControlSpec(values=(30.0, 80.0))
    with pytest.raises(ValueError, match="coast_value"):
        ControlSpec(values=(0.0, 100.0), coast_steps=2, coast_value=20.0)
    # coast_value is unused (and therefore unchecked) without coast_steps
    ControlSpec(values=(0.0, 100.0), coast_value=20.0)

    specs = (
        ControlSpec(bounds=(40.0, 80.0), idle_value=40.0),
        ControlSpec(values=(30.0, 80.0), idle_value=30.0),
        ControlSpec(bounds=(40.0, 80.0), idle_value=40.0, coast_steps=2, coast_value=50.0),
    )
    for spec in specs:
        plan = m.plan(
            states={"x1": StateObjective(target=5.0)},
            controls={"u_mod": spec},
            u_current={"u_mod": spec.idle_value},
            horizon=15,
        )
        for ph in plan.schedule:
            v = ph.controls["u_mod"]
            if spec.bounds is not None:
                assert spec.bounds[0] <= v <= spec.bounds[1], plan.schedule
            else:
                assert spec.values is not None
                assert v in spec.values, plan.schedule

    # A coasting actuator whose coast_value is outside the domain cannot be planned
    with pytest.raises(ValueError, match="coast"):
        m.plan(
            states={"x1": StateObjective(target=5.0)},
            controls={"u_mod": ControlSpec(bounds=(40.0, 80.0), idle_value=40.0, coast_value=10.0)},
            actuator_state=ActuatorHistory(current={"u_mod": 40.0}, coast_remaining={"u_mod": 2}),
            horizon=10,
        )


def test_unobserved_state_or_reference_is_rejected_not_zero_cost(
    two_zone: tuple[CoupledForecaster, dict[str, float]],
) -> None:
    """A never-observed state (even with a hard bound) or reference channel must not be
    scored as zero-cost and feasible."""
    base, _ = two_zone
    m = copy.deepcopy(base)
    m.register(name="ghost", kind="real", role="state")
    m.register(name="ghost_ref", kind="real", role="sink")
    with pytest.raises(ValueError, match="ghost"):
        m.plan(
            states={"ghost": StateObjective(target=50.0, hard_max=0.0)},
            controls={"u1": ControlSpec()},
            u_current={"u1": 0.0},
            horizon=10,
        )
    with pytest.raises(ValueError, match="ghost_ref"):
        m.plan(
            states={"x1": StateObjective(reference_channel="ghost_ref")},
            controls={"u1": ControlSpec()},
            u_current={"u1": 0.0},
            horizon=10,
        )


def _make_candidate(horizon: int, d: int) -> Any:
    kwargs: dict[str, Any] = {
        "phases": (Phase(duration=horizon, controls={}),),
        "traj": np.zeros((horizon, d), dtype=np.float64),
        "effort": 0.0,
        "switching": 0.0,
        "n_transitions": 0,
    }
    names = {f.name for f in dataclasses.fields(control_mod._ScheduleCandidate)}  # pyright: ignore[reportPrivateUsage]
    if "hold_mask" in names:
        kwargs["hold_mask"] = np.zeros(d, dtype=np.bool_)
    return control_mod._ScheduleCandidate(**kwargs)  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize("bad_reference", [False, True])
def test_score_batch_marks_nonfinite_predictions_infeasible(bad_reference: bool) -> None:
    """Non-finite predicted states (or a NaN reference trajectory) mark a candidate
    infeasible with a ``state:<name>:unknown`` tag instead of zero cost."""
    horizon, d = 4, 1
    cands = [_make_candidate(horizon=horizon, d=d), _make_candidate(horizon=horizon, d=d)]
    x_paths = np.zeros((2, horizon + 1, d), dtype=np.float64)
    x_paths[1, 2, 0] = np.nan  # candidate 1 loses its prediction mid-horizon
    e_paths = np.zeros_like(x_paths)
    ref = np.full((horizon, 1), np.nan if bad_reference else 0.0, dtype=np.float64)
    res = control_mod._score_batch(  # pyright: ignore[reportPrivateUsage]
        candidates=cands,
        xhat_paths=x_paths,
        epi_paths=e_paths,
        state_names=["s"],
        state_slots=np.array([0], dtype=np.int64),
        lo_arr=ref,
        hi_arr=ref.copy(),
        w_under=np.ones(shape=1),
        w_over=np.ones(shape=1),
        powers=np.full(shape=1, fill_value=2.0),
        disc_arr=np.ones((horizon, 1)),
        aleatoric_arr=np.zeros((horizon, 1)),
        risk_weights=np.zeros(shape=1),
        any_risk=False,
        epistemic_weight=0.0,
        epi_weights=np.ones(shape=1),
        hard_min_arr=np.full(shape=1, fill_value=-np.inf),
        hard_max_arr=np.full(shape=1, fill_value=0.0),
        any_hard_bounds=True,
    )
    assert not res[1].feasible
    assert "state:s:unknown" in res[1].violated_bounds
    if bad_reference:
        assert not res[0].feasible
        assert "state:s:unknown" in res[0].violated_bounds
    else:
        assert res[0].feasible
        best = min(res, key=control_mod._result_sort_key)  # pyright: ignore[reportPrivateUsage]
        assert best is res[0]


@pytest.mark.parametrize("max_candidates", [1, 5, 20, 64])
def test_max_candidates_is_a_hard_cap(
    two_zone: tuple[CoupledForecaster, dict[str, float]], max_candidates: int
) -> None:
    """candidates_evaluated never exceeds max_candidates across all stages, and the
    hold-current baseline is always evaluated first."""
    m, cur = two_zone
    plan = m.plan(
        states={
            "x1": StateObjective(target=cur["x1"] + 3.0),
            "x2": StateObjective(target=cur["x2"] + 2.5),
        },
        controls={
            "u1": ControlSpec(),
            "u2": ControlSpec(),
            "u_mod": ControlSpec(bounds=(0.0, 100.0)),
        },
        u_current={"u1": 0.0, "u2": 0.0, "u_mod": 0.0},
        horizon=20,
        max_candidates=max_candidates,
    )
    assert 1 <= plan.candidates_evaluated <= max_candidates
    if max_candidates == 1:
        assert plan.action == {"u1": 0.0, "u2": 0.0, "u_mod": 0.0}
        assert len(plan.schedule) == 1


def test_min_mode_dwell_enforced_for_every_candidate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every candidate schedule (not only cycling ones) respects min_mode_dwell inside the
    horizon: no mode run shorter than min_mode_dwell between two mode changes."""
    m, s_now, _ = _train_single_zone_bipolar(minutes=360)
    min_dwell = 6

    def _mode(u: Mapping[str, float]) -> Hashable:
        if u["u_pos"] > 0.5:
            return "pos"
        if u["u_neg"] > 0.5:
            return "neg"
        return "idle"

    produced: list[Any] = []
    orig = control_mod._finalize_schedule  # pyright: ignore[reportPrivateUsage]

    def _recording(*args: Any, **kwargs: Any) -> Any:
        out = orig(*args, **kwargs)
        if out is not None:
            produced.append(out)
        return out

    monkeypatch.setattr(control_mod, "_finalize_schedule", _recording)
    m.plan(
        states={"s": StateObjective(target=s_now + 3.0)},
        controls={"u_pos": ControlSpec(), "u_neg": ControlSpec()},
        actuator_state=ActuatorHistory(current={"u_pos": 0.0, "u_neg": 0.0}, mode_dwell_steps=50),
        mutex_groups=(("u_pos", "u_neg"),),
        min_mode_dwell=min_dwell,
        mode_fn=_mode,
        horizon=12,
    )
    assert produced
    for cand in produced:
        runs: list[list[Any]] = []
        for ph in cand.phases:
            md = _mode(ph.controls)
            if runs and runs[-1][0] == md:
                runs[-1][1] += ph.duration
            else:
                runs.append([md, ph.duration])
        # The first run continues the current mode when unchanged; the last run is cut
        # by the horizon. Every interior run started by a mode change must be long enough.
        for idx, (md, dur) in enumerate(runs[:-1]):
            if idx == 0 and md == "idle":
                continue
            assert dur >= min_dwell, [(p.duration, p.controls) for p in cand.phases]


def test_partial_derived_controls_are_not_held_at_zero(
    two_zone: tuple[CoupledForecaster, dict[str, float]],
) -> None:
    """A derived key emitted only for some actions is not forced to 0.0 for candidates
    that do not emit it, scores do not depend on batch order, and Plan.rollout matches."""
    m, _ = two_zone

    def _partial(u: Mapping[str, float]) -> Mapping[str, float]:
        return {"u_mod": 80.0} if u["u1"] >= 0.5 else {}

    kwargs: dict[str, Any] = {
        "states": {"x1": StateObjective(target=5.0)},
        "controls": {"u1": ControlSpec()},
        "u_current": {"u1": 0.0},
        "horizon": 10,
    }
    p_der = m.plan(derived_controls=_partial, **kwargs)
    p_plain = m.plan(**kwargs)
    assert [ph.controls for ph in p_der.schedule] == [{"u1": 0.0}]
    assert p_der.schedule == p_plain.schedule
    assert p_der.cost == p_plain.cost
    free = m.rollout({"u1": 0.0}).at(t=10)["x1"]
    held = p_der.rollout.at(t=10)["x1"]
    assert free is not None and held is not None
    assert held == pytest.approx(free, rel=0.0, abs=1e-12)


def test_controls_must_have_control_role_and_not_overlap_states(
    two_zone: tuple[CoupledForecaster, dict[str, float]],
) -> None:
    m, cur = two_zone
    target = {"x1": StateObjective(target=cur["x1"] + 1.0)}
    for bad in ("x2", "exo", "ref"):  # state, exogenous and sink roles
        with pytest.raises(ValueError, match="role"):
            m.plan(states=target, controls={bad: ControlSpec()}, horizon=10)
    with pytest.raises(ValueError, match="both states and controls"):
        m.plan(
            states={"u1": StateObjective(target=1.0)}, controls={"u1": ControlSpec()}, horizon=10
        )
    with pytest.raises(KeyError):
        m.plan(states=target, controls={"missing": ControlSpec()}, horizon=10)


_INF = math.inf
_NAN = math.nan


@pytest.mark.parametrize(
    ("factory", "kwargs", "match"),
    [
        (StateObjective, {"weight": -1.0}, "weight must be"),
        (StateObjective, {"weight": _NAN}, "weight must be"),
        (StateObjective, {"under_weight": -1.0}, "under_weight"),
        (StateObjective, {"under_weight": _INF}, "under_weight"),
        (StateObjective, {"over_weight": -1.0}, "over_weight"),
        (StateObjective, {"power": 0.0}, "power"),
        (StateObjective, {"power": _INF}, "power"),
        (StateObjective, {"risk_weight": -0.1}, "risk_weight"),
        (StateObjective, {"low": _INF}, "low must be finite"),
        (StateObjective, {"high": _NAN}, "high must be finite"),
        (StateObjective, {"low": 2.0, "high": 1.0}, "low must be <= high"),
        (StateObjective, {"hard_min": -_INF}, "hard_min must be finite"),
        (StateObjective, {"hard_max": _NAN}, "hard_max must be finite"),
        (StateObjective, {"hard_min": 2.0, "hard_max": 1.0}, "hard_min must be <= hard_max"),
        (StateObjective, {"target": []}, "non-empty"),
        (StateObjective, {"target": np.array([], dtype=np.float64)}, "non-empty"),
        (StateObjective, {"target": [1.0, _NAN]}, "sequence values must be finite"),
        (StateObjective, {"target": np.zeros((2, 2))}, "1-D"),
        (StateObjective, {"target": _INF}, "target must be finite"),
        (ControlSpec, {"values": (0.0, 1.0), "bounds": (0.0, 1.0)}, "at most one"),
        (ControlSpec, {"values": ()}, "values must be non-empty"),
        (ControlSpec, {"values": (0.0, _NAN)}, "values must be finite"),
        (ControlSpec, {"bounds": (1.0, 0.0)}, "bounds must be"),
        (ControlSpec, {"bounds": (0.0, _INF)}, "bounds must be"),
        (ControlSpec, {"effort_cost": -1.0}, "effort_cost"),
        (ControlSpec, {"effort_power": 0.0}, "effort_power"),
        (ControlSpec, {"switch_cost": _NAN}, "switch_cost"),
        (ControlSpec, {"min_active_dwell": -1}, "min_active_dwell must be"),
        (ControlSpec, {"min_active_dwell": 1.5}, "min_active_dwell must be"),
        (ControlSpec, {"min_active_dwell": True}, "min_active_dwell must be"),
        (ControlSpec, {"min_inactive_cooldown": -1}, "min_inactive_cooldown"),
        (ControlSpec, {"min_inactive_cooldown": False}, "min_inactive_cooldown"),
        (ControlSpec, {"max_active_duration": 0}, "max_active_duration must be"),
        (ControlSpec, {"max_active_duration": True}, "max_active_duration must be"),
        (
            ControlSpec,
            {"min_active_dwell": 5, "max_active_duration": 3},
            "cannot exceed max_active_duration",
        ),
        (ControlSpec, {"coast_steps": -1}, "coast_steps"),
        (ControlSpec, {"coast_steps": 2.5}, "coast_steps"),
        (ControlSpec, {"coast_value": _INF}, "coast_value must be finite"),
        (ControlSpec, {"active_threshold": -0.5}, "active_threshold"),
        (ControlSpec, {"idle_value": _NAN}, "idle_value must be finite"),
        (ControlSpec, {"bounds": (40.0, 80.0)}, "idle_value must lie"),
        (ControlSpec, {"values": (1.0, 2.0)}, "idle_value must lie"),
        (
            ControlSpec,
            {"bounds": (0.0, 10.0), "coast_steps": 1, "coast_value": 20.0},
            "coast_value must lie",
        ),
        (ActuatorHistory, {"mode_dwell_steps": -1}, "mode_dwell_steps"),
        (ActuatorHistory, {"dwell_steps": {"u": -1}}, "dwell_steps"),
        (ActuatorHistory, {"coast_remaining": {"u": 1.5}}, "coast_remaining"),
    ],
)
def test_constructor_validation_branches(factory: Any, kwargs: dict[str, Any], match: str) -> None:
    """Every ValueError branch of StateObjective/ControlSpec/ActuatorHistory is pinned."""
    with pytest.raises(ValueError, match=match):
        factory(**kwargs)


def test_numpy_array_targets_and_exogenous_trajectories(
    two_zone: tuple[CoupledForecaster, dict[str, float]],
) -> None:
    """1-D numpy arrays are accepted wherever a sequence target/trajectory is."""
    m, cur = two_zone
    tgt_list = [cur["x1"] + 1.0, cur["x1"] + 2.0, cur["x1"] + 3.0]
    obj_arr = StateObjective(target=np.asarray(tgt_list))
    assert obj_arr.target == tuple(tgt_list)
    assert obj_arr == StateObjective(target=tgt_list)
    scalar_target = 3.0
    assert StateObjective(target=np.float64(scalar_target)).target == np.float64(scalar_target)
    exo_list = [12.0, 13.0, 14.0]
    common: dict[str, Any] = {
        "controls": {"u1": ControlSpec()},
        "u_current": {"u1": 0.0},
        "horizon": 12,
    }
    p_arr = m.plan(states={"x1": obj_arr}, exogenous={"exo": np.asarray(exo_list)}, **common)
    p_list = m.plan(
        states={"x1": StateObjective(target=tgt_list)}, exogenous={"exo": exo_list}, **common
    )
    assert p_arr.schedule == p_list.schedule
    assert p_arr.cost == p_list.cost


def test_auto_horizon_with_fewer_than_three_model_horizons() -> None:
    """_derive_horizon must not index past a short ``horizons`` tuple (no states)."""
    m = CoupledForecaster(capacity=4, horizons=(10, 20), backend="numpy")
    m.register(name="a", kind="real", role="state")
    m.register(name="u", kind="binary", role="control")
    a = 20.0
    for t in range(120):
        u = float((t // 10) % 2)
        a += 0.2 * u - 0.02 * (a - 20.0)
        m.observe(timestamp=t, observations={"a": round(a, ndigits=4), "u": u})
    plan = m.plan(states={}, controls={"u": ControlSpec()}, u_current={"u": 0.0})
    assert plan.horizon >= 1
    assert sum(ph.duration for ph in plan.schedule) == plan.horizon


@pytest.mark.parametrize("backend", ["numpy", "numba"] if HAS_NUMBA else ["numpy"])
def test_rollout_batch_compute_epistemic_and_include_sinks_parity(backend: str) -> None:
    """Rollout.batch(compute_epistemic=False, include_sinks=False) is bit-exact on all
    non-sink channels vs (True, True) on both numpy and numba backends, zeroes epi_paths
    when compute_epistemic=False, and matches fork_from_prefix suffix batching."""
    m = CoupledForecaster(capacity=10, backend=backend)
    m.register(name="x1", kind="real", role="state")
    m.register(name="x2", kind="real", role="state")
    m.register(name="exo", kind="real", role="exogenous")
    m.register(name="u_bin", kind="binary", role="control")
    m.register(name="u_real", kind="real", role="control")
    m.register(name="sink1", kind="real", role="sink")
    m.register(name="sink2", kind="real", role="sink")

    rng = np.random.default_rng(seed=123)
    x1, x2 = 20.0, 19.5
    for t in range(180):
        exo = 10.0 + 3.0 * math.sin(2.0 * math.pi * t / 90.0)
        u_bin = float((t // 12) % 2)
        u_real = 75.0 if ((t // 18) % 2 == 1) else 20.0
        x1 = x1 + 0.18 * u_bin + 0.002 * u_real + 0.02 * (x2 - x1) + 0.01 * (exo - x1)
        x2 = x2 + 0.06 * u_bin + 0.03 * (x1 - x2) + 0.01 * (exo - x2)
        sink1 = 0.7 * x1 + 0.3 * x2 + 0.02 * float(rng.normal())
        sink2 = 1.2 * x2 - 0.1 * exo + 0.02 * float(rng.normal())
        m.observe(
            timestamp=t,
            observations={
                "x1": round(x1, ndigits=4),
                "x2": round(x2, ndigits=4),
                "exo": round(exo, ndigits=4),
                "u_bin": u_bin,
                "u_real": u_real,
                "sink1": round(sink1, ndigits=4),
                "sink2": round(sink2, ndigits=4),
            },
        )

    reg = m.registry
    d = len(m.base.binary)
    non_sink_slots = np.array(
        [slot for slot in range(d) if int(m.base.roles[slot]) != ROLE_SINK], dtype=np.int64
    )
    state_slots = np.array([reg["x1"], reg["x2"]], dtype=np.int64)
    sink_slots = np.array([reg["sink1"], reg["sink2"]], dtype=np.int64)

    mask = np.zeros(d, dtype=np.bool_)
    for cname in ("exo", "u_bin", "u_real"):
        mask[reg[cname]] = True

    k_cand = 6
    horizon = 24
    traj = np.zeros((k_cand, horizon, d), dtype=np.float64)
    for b in range(k_cand):
        traj[b, :, reg["exo"]] = 11.0 + 0.5 * b
        traj[b, :, reg["u_bin"]] = float(b % 2)
        traj[b, :, reg["u_real"]] = 15.0 * (b + 1)

    cur = m.rollout(None)
    x_tt, e_tt = cur.batch(hold_mask=mask, hold_traj=traj)
    x_ft, e_ft = cur.batch(
        hold_mask=mask, hold_traj=traj, compute_epistemic=False, include_sinks=True
    )
    x_tf, e_tf = cur.batch(
        hold_mask=mask, hold_traj=traj, compute_epistemic=True, include_sinks=False
    )
    x_ff, e_ff = rollout_batch(
        base=cur, hold_mask=mask, hold_traj=traj, compute_epistemic=False, include_sinks=False
    )

    # Bit-exact parity on all non-sink channels across all flag combinations
    assert np.array_equal(x_ft, x_tt, equal_nan=True)
    assert np.array_equal(x_tf[:, :, non_sink_slots], x_tt[:, :, non_sink_slots], equal_nan=True)
    assert np.array_equal(x_ff[:, :, non_sink_slots], x_tt[:, :, non_sink_slots], equal_nan=True)
    assert np.array_equal(e_tf[:, :, non_sink_slots], e_tt[:, :, non_sink_slots])

    # Epistemic paths are strictly zeroed when compute_epistemic=False, nonzero when True
    assert bool(np.all(e_ft == 0.0))
    assert bool(np.all(e_ff == 0.0))
    assert bool(np.any(e_tt[:, 1:, state_slots] > 0.0))
    # Sinks are skipped (not simulated) when include_sinks=False
    assert bool(np.all(x_ff[:, 1:, sink_slots] == x_ff[:, 0:1, sink_slots]))

    # _fork_from_prefix + suffix batching matches full batch bit-for-bit
    split_k = 10
    px, pe = cur.batch(
        hold_mask=mask,
        hold_traj=traj[:1, :split_k, :],
        compute_epistemic=False,
        include_sinks=False,
    )
    forked = cur._fork_from_prefix(step_k=split_k, prefix_xhat=px[0], prefix_epi=pe[0])  # pyright: ignore[reportPrivateUsage]
    sx, se = forked.batch(
        hold_mask=mask,
        hold_traj=traj[:1, split_k:, :],
        compute_epistemic=False,
        include_sinks=False,
    )
    assert np.array_equal(
        sx[:, 1:, non_sink_slots], x_ff[:1, split_k + 1 :, non_sink_slots], equal_nan=True
    )
    assert bool(np.all(se == 0.0))

    # _fork_from_prefix with step_k > 64 (default cache capacity) maintains full Rollout
    # cache invariants for .at(step_k), .at(step_k + 1), and .fork().
    long_k = 68
    long_traj = np.zeros((1, long_k + 2, d), dtype=np.float64)
    long_traj[0, :, reg["exo"]] = 12.0
    long_traj[0, :, reg["u_bin"]] = 1.0
    long_traj[0, :, reg["u_real"]] = 45.0
    px_long, pe_long = cur.batch(
        hold_mask=mask,
        hold_traj=long_traj[:, :long_k, :],
        compute_epistemic=True,
        include_sinks=True,
    )
    long_fork = cur._fork_from_prefix(  # pyright: ignore[reportPrivateUsage]
        step_k=long_k, prefix_xhat=px_long[0], prefix_epi=pe_long[0]
    )
    assert long_fork.steps_simulated == long_k
    at_k = long_fork.at(t=long_k)
    assert at_k["x1"] == pytest.approx(float(px_long[0, long_k, reg["x1"]]), abs=1e-12)
    assert at_k["u_bin"] is None  # binary channels stay masked to NaN/None in _cache
    at_k1 = long_fork.at(t=long_k + 1)
    assert at_k1["x1"] is not None and math.isfinite(at_k1["x1"])
    sub_fork = long_fork.fork({"u_bin": 0.0})
    assert sub_fork.steps_simulated == long_k + 1
    assert sub_fork.at(t=long_k)["x1"] == pytest.approx(
        float(px_long[0, long_k, reg["x1"]]), abs=1e-12
    )
    sub_next = sub_fork.at(t=long_k + 2)
    assert sub_next["x1"] is not None and math.isfinite(sub_next["x1"])
    with pytest.raises(ValueError, match="prefix_xhat"):
        cur._fork_from_prefix(step_k=1, prefix_xhat=px_long[0, :, : d - 1], prefix_epi=pe_long[0])  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(ValueError, match="prefix_epi"):
        cur._fork_from_prefix(step_k=1, prefix_xhat=px_long[0], prefix_epi=pe_long[0, :2, :])  # pyright: ignore[reportPrivateUsage]


def test_coupled_actuator_coast_phase_feasibility_and_derived_controls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """feasible_fn gates commanded non-coast phases without rejecting auto-generated
    coast_steps phases (and derived_controls still runs on every coast tick)."""
    m = CoupledForecaster(capacity=8, backend="numpy")
    m.register(name="s", kind="real", role="state")
    m.register(name="u_main", kind="binary", role="control")
    m.register(name="u_coast", kind="binary", role="control")
    m.register(name="u_derived", kind="binary", role="control")

    s = 20.0
    for t in range(360):
        # Train with main+coast pulses followed by 4-tick coast tails and idle periods
        cyc = t % 24
        u_main = 1.0 if cyc < 8 else 0.0
        u_coast = 1.0 if cyc < 12 else 0.0
        u_derived = 1.0 if (u_main > 0.5 or u_coast > 0.5) else 0.0
        s = s + 0.30 * u_main + 0.08 * u_coast + 0.02 * u_derived - 0.04 * (s - 20.0)
        m.observe(
            timestamp=t,
            observations={
                "s": round(s, ndigits=4),
                "u_main": u_main,
                "u_coast": u_coast,
                "u_derived": u_derived,
            },
        )
    s_now = s

    controls = {
        "u_main": ControlSpec(values=(0.0, 1.0), effort_cost=0.15, coast_steps=0),
        "u_coast": ControlSpec(
            values=(0.0, 1.0),
            effort_cost=0.02,
            coast_steps=4,
            coast_value=1.0,
            idle_value=0.0,
        ),
    }

    def _derived(u: Mapping[str, float]) -> dict[str, float]:
        return {"u_derived": 1.0 if (u["u_main"] > 0.5 or u["u_coast"] > 0.5) else 0.0}

    # Forbid standalone (u_coast=1, u_main=0) as a commanded action
    def _feasible(u: Mapping[str, float]) -> bool:
        return not (u["u_coast"] > 0.5 and u["u_main"] < 0.5)

    # 1. Early shutoff from idle: auto-generated coast phase is allowed & scored,
    #    with derived_controls active during coast; standalone (0, 1) is never commanded.
    produced: list[Any] = []
    orig = control_mod._finalize_schedule  # pyright: ignore[reportPrivateUsage]

    def _recording(*args: Any, **kwargs: Any) -> Any:
        out = orig(*args, **kwargs)
        if out is not None:
            produced.append(out)
        return out

    monkeypatch.setattr(control_mod, "_finalize_schedule", _recording)
    plan_mp = plan_control(
        model=m,
        states={"s": StateObjective(target=s_now + 1.8)},
        controls=controls,
        u_current={"u_main": 0.0, "u_coast": 0.0},
        derived_controls=_derived,
        feasible_fn=_feasible,
        horizon=24,
        multi_phase=True,
    )
    assert produced
    for cand in produced:
        # Standalone (u_main=0, u_coast=1) must never start a schedule from idle,
        # and whenever it appears it must immediately follow u_main=1 with duration <= 4.
        assert not (
            cand.phases[0].controls["u_main"] < 0.5 and cand.phases[0].controls["u_coast"] > 0.5
        )
        for p_idx, ph in enumerate(cand.phases):
            if ph.controls["u_main"] < 0.5 and ph.controls["u_coast"] > 0.5:
                assert p_idx > 0
                assert cand.phases[p_idx - 1].controls["u_main"] > 0.5
                assert ph.duration <= 4
                assert ph.controls["u_derived"] == 1.0

    # Winning schedule should turn on (1, 1) and enter a 4-tick coast (0, 1) with
    # u_derived == 1.0 during both active and coast phases (either single-pulse or cycling).
    assert plan_mp.action == {"u_main": 1.0, "u_coast": 1.0, "u_derived": 1.0}
    pairs = [
        (ph.controls["u_main"], ph.controls["u_coast"], ph.controls["u_derived"])
        for ph in plan_mp.schedule
    ]
    assert pairs[:2] == [
        (1.0, 1.0, 1.0),
        (0.0, 1.0, 1.0),
    ]
    assert all(p in {(1.0, 1.0, 1.0), (0.0, 1.0, 1.0), (0.0, 0.0, 0.0)} for p in pairs)
    assert plan_mp.schedule[1].duration == 4

    # 2. Small target from idle where standalone u_coast=1 would be cheaper than u_main=1:
    #    planner must NEVER choose standalone (u_main=0, u_coast=1).
    plan_small = plan_control(
        model=m,
        states={"s": StateObjective(target=s_now + 0.15)},
        controls=controls,
        u_current={"u_main": 0.0, "u_coast": 0.0},
        derived_controls=_derived,
        feasible_fn=_feasible,
        horizon=16,
        multi_phase=True,
    )
    assert not (plan_small.action["u_main"] < 0.5 and plan_small.action["u_coast"] > 0.5)

    # 3. Immediate shutoff from currently active (1, 1) when already above target:
    #    coast phase (0, 1) for 4 ticks -> idle (0, 0) is feasible and chosen.
    plan_off = plan_control(
        model=m,
        states={"s": StateObjective(target=s_now - 2.0)},
        controls=controls,
        u_current={"u_main": 1.0, "u_coast": 1.0},
        derived_controls=_derived,
        feasible_fn=_feasible,
        horizon=16,
        multi_phase=True,
    )
    assert plan_off.action == {"u_main": 0.0, "u_coast": 1.0, "u_derived": 1.0}
    off_pairs = [
        (ph.controls["u_main"], ph.controls["u_coast"], ph.controls["u_derived"])
        for ph in plan_off.schedule
    ]
    assert off_pairs == [
        (0.0, 1.0, 1.0),
        (0.0, 0.0, 0.0),
    ]
    assert plan_off.schedule[0].duration == 4

    # 4. Mid-coast continuation via coast_remaining=2:
    #    feasible_fn must not reject forced remaining coast ticks.
    plan_crem = plan_control(
        model=m,
        states={"s": StateObjective(target=s_now - 2.0)},
        controls=controls,
        actuator_state=ActuatorHistory(
            current={"u_main": 0.0, "u_coast": 1.0},
            coast_remaining={"u_coast": 2},
        ),
        derived_controls=_derived,
        feasible_fn=_feasible,
        horizon=16,
        multi_phase=True,
    )
    assert plan_crem.action == {"u_main": 0.0, "u_coast": 1.0, "u_derived": 1.0}
    assert plan_crem.schedule[0].duration == 2
    assert plan_crem.schedule[1].controls == {"u_main": 0.0, "u_coast": 0.0, "u_derived": 0.0}


def test_long_horizon_low_duty_cycling_delayed_min_dwell_and_short_extension() -> None:
    """Over H=120 with dwell/cooldown constraints, plan_control covers:
    1) low-duty steady-state cycling (rest >= 2 * rest_base),
    2) delayed min-dwell pulses / delayed cycling beating premature d=0 firing,
    3) short 1..3 step extensions when already active past min_active_dwell."""
    m = CoupledForecaster(capacity=6, backend="numpy")
    m.register(name="x", kind="real", role="state")
    m.register(name="exo", kind="real", role="exogenous")
    m.register(name="u", kind="binary", role="control")

    # Strong actuator (+0.25/step) against gentle passive decay (~ -0.04/step at x=20, exo=10):
    # steady-state duty is ~16% (6 steps on every ~36 steps).
    rng = np.random.default_rng(seed=77)
    x = 20.0
    for t in range(420):
        exo = 10.0 + 1.0 * math.sin(2.0 * math.pi * t / 180.0)
        cyc = t % 36
        u = 1.0 if cyc < 6 else 0.0
        x = x + 0.25 * u + 0.004 * (exo - x) + float(rng.normal(loc=0.0, scale=0.003))
        m.observe(
            timestamp=t,
            observations={"x": round(x, ndigits=4), "exo": round(exo, ndigits=4), "u": u},
        )
    x_now = x

    spec = ControlSpec(
        effort_cost=0.05,
        switch_cost=0.2,
        min_active_dwell=6,
        min_inactive_cooldown=6,
    )

    # 1. Low-duty steady-state cycling on H=120: state starts below target so immediate
    #    6-step pulse fires, then rests for >= 2 * rest_base (low duty, >= 2 pulses).
    plan_cyc = plan_control(
        model=m,
        states={"x": StateObjective(target=x_now + 0.9)},
        controls={"u": spec},
        actuator_state=ActuatorHistory(current={"u": 0.0}, dwell_steps={"u": 20}),
        exogenous={"exo": 10.0},
        horizon=120,
        discount_by_uncertainty=False,
        multi_phase=True,
    )
    assert plan_cyc.action["u"] == 1.0
    active_phases = [ph for ph in plan_cyc.schedule if ph.controls["u"] > 0.5]
    idle_phases = [ph for ph in plan_cyc.schedule[:-1] if ph.controls["u"] < 0.5]
    assert len(active_phases) >= 2
    assert any(ph.duration >= 12 for ph in idle_phases)

    # 2. Delayed min-dwell pulse / delayed cycling on H=120: state starts just below target
    #    where firing a mandatory 6-step pulse (+1.3F) at d=0 would overshoot strongly;
    #    deferring (d > 0) with a min_dwell (6-step) pulse beats immediate d=0 firing.
    plan_delay = plan_control(
        model=m,
        states={"x": StateObjective(target=x_now + 0.15)},
        controls={"u": spec},
        actuator_state=ActuatorHistory(current={"u": 0.0}, dwell_steps={"u": 20}),
        exogenous={"exo": 10.0},
        horizon=120,
        discount_by_uncertainty=False,
        multi_phase=True,
    )
    assert plan_delay.action["u"] == 0.0
    assert plan_delay.schedule[0].controls["u"] == 0.0
    assert any(ph.controls["u"] == 1.0 and ph.duration == 6 for ph in plan_delay.schedule[1:])

    # 3. Short extension (tau in {1, 2, 3}) when already active past min_active_dwell
    #    (rem_dwell == 0) on H=120: target matches a 2-step extension trajectory, so
    #    tau=2 beats both immediate shutoff (0) and jumping to min_active_dwell (6).
    ext_ref_cur = m.rollout({"u": [1.0, 1.0] + [0.0] * 118, "exo": 10.0})
    ext_ref = [float(ext_ref_cur.at(t=k)["x"] or x_now) for k in range(1, 121)]
    plan_ext = plan_control(
        model=m,
        states={"x": StateObjective(target=ext_ref)},
        controls={"u": ControlSpec(effort_cost=0.05, min_active_dwell=6, min_inactive_cooldown=6)},
        actuator_state=ActuatorHistory(current={"u": 1.0}, dwell_steps={"u": 8}),
        exogenous={"exo": 10.0},
        horizon=120,
        discount_by_uncertainty=False,
        multi_phase=True,
    )
    assert plan_ext.feasible
    assert plan_ext.action["u"] == 1.0
    assert 1 <= plan_ext.schedule[0].duration <= 3

    # 4. Currently active with rem_dwell == 0 + tight hard_max: immediate shutoff into
    #    cooldown/rest followed by delayed restart beats staying on and violating hard_max.
    ext_target = x_now + 0.50
    plan_restart = plan_control(
        model=m,
        states={"x": StateObjective(target=ext_target, hard_max=ext_target + 0.35)},
        controls={"u": ControlSpec(effort_cost=0.05, min_active_dwell=6, min_inactive_cooldown=6)},
        actuator_state=ActuatorHistory(current={"u": 1.0}, dwell_steps={"u": 8}),
        exogenous={"exo": 10.0},
        horizon=120,
        discount_by_uncertainty=False,
        multi_phase=True,
    )
    assert plan_restart.feasible
    assert plan_restart.action["u"] == 0.0
    assert plan_restart.schedule[0].duration >= 6
    assert any(ph.controls["u"] == 1.0 for ph in plan_restart.schedule[1:])


def test_feasible_fn_enforced_when_non_coasting_control_activates_during_coast(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Per-control coast_mask only skips feasible_fn on pure coast phases/ticks.
    Illegal activation of another control during a coast window must still be rejected."""
    # Case A: Mid-coast illegal activation (u_coast coasting, u_s1 on cooldown, u_s2 requires u_s1)
    m = CoupledForecaster(capacity=8, backend="numpy")
    m.register(name="s", kind="real", role="state")
    m.register(name="u_s1", kind="binary", role="control")
    m.register(name="u_s2", kind="binary", role="control")
    m.register(name="u_coast", kind="binary", role="control")

    s = 20.0
    for t in range(300):
        cyc = t % 20
        u_s1 = 1.0 if cyc < 6 else 0.0
        u_s2 = 1.0 if cyc < 3 else 0.0
        u_coast = 1.0 if cyc < 9 else 0.0
        s = s + 0.18 * u_s1 + 0.35 * u_s2 + 0.04 * u_coast - 0.04 * (s - 20.0)
        m.observe(
            timestamp=t,
            observations={"s": round(s, ndigits=4), "u_s1": u_s1, "u_s2": u_s2, "u_coast": u_coast},
        )
    s_now = s

    def _feasible_staged(u: Mapping[str, float]) -> bool:
        # u_s2 strictly requires u_s1; standalone u_coast without u_s1 is forbidden as commanded
        if u["u_s2"] > 0.5 and u["u_s1"] < 0.5:
            return False
        return not (u["u_coast"] > 0.5 and u["u_s1"] < 0.5)

    produced_a: list[Any] = []
    orig = control_mod._finalize_schedule  # pyright: ignore[reportPrivateUsage]

    def _rec_a(*args: Any, **kwargs: Any) -> Any:
        out = orig(*args, **kwargs)
        if out is not None:
            produced_a.append(out)
        return out

    monkeypatch.setattr(control_mod, "_finalize_schedule", _rec_a)
    plan_a = plan_control(
        model=m,
        states={"s": StateObjective(target=s_now + 4.0)},
        controls={
            "u_s1": ControlSpec(values=(0.0, 1.0), min_inactive_cooldown=5),
            "u_s2": ControlSpec(values=(0.0, 1.0)),
            "u_coast": ControlSpec(
                values=(0.0, 1.0), coast_steps=3, coast_value=1.0, idle_value=0.0
            ),
        },
        actuator_state=ActuatorHistory(
            current={"u_s1": 0.0, "u_s2": 0.0, "u_coast": 1.0},
            dwell_steps={"u_s1": 1},
            coast_remaining={"u_coast": 3},
        ),
        feasible_fn=_feasible_staged,
        horizon=20,
        multi_phase=True,
    )
    assert produced_a
    # No candidate (nor winner) may EVER activate u_s2 without u_s1, even during u_coast's coast
    for cand in produced_a:
        for ph in cand.phases:
            assert not (ph.controls["u_s2"] > 0.5 and ph.controls["u_s1"] < 0.5)
    # Pure coast (u_coast=1, u_s1=0, u_s2=0) on ticks 0..2 must still be allowed
    assert plan_a.action == {"u_s1": 0.0, "u_s2": 0.0, "u_coast": 1.0}
    assert plan_a.schedule[0].duration >= 3

    # Case B: Alternating overlap during coast (u_a coasts at 1.0 while u_b tries to activate;
    # feasible_fn is the sole guard forbidding u_a == 1 and u_b == 1 simultaneously).
    m2 = CoupledForecaster(capacity=6, backend="numpy")
    m2.register(name="y", kind="real", role="state")
    m2.register(name="u_a", kind="binary", role="control")
    m2.register(name="u_b", kind="binary", role="control")

    y = 20.0
    for t in range(300):
        cyc = t % 20
        u_a = 1.0 if cyc < 8 else 0.0
        u_b = 1.0 if 11 <= cyc < 17 else 0.0
        y = y + 0.25 * u_a + 0.30 * u_b - 0.04 * (y - 20.0)
        m2.observe(timestamp=t, observations={"y": round(y, ndigits=4), "u_a": u_a, "u_b": u_b})
    y_now = y

    def _feasible_no_overlap(u: Mapping[str, float]) -> bool:
        return not (u["u_a"] > 0.5 and u["u_b"] > 0.5)

    produced_b: list[Any] = []

    def _rec_b(*args: Any, **kwargs: Any) -> Any:
        out = orig(*args, **kwargs)
        if out is not None:
            produced_b.append(out)
        return out

    monkeypatch.setattr(control_mod, "_finalize_schedule", _rec_b)
    plan_b = plan_control(
        model=m2,
        states={"y": StateObjective(target=y_now + 3.0)},
        controls={
            "u_a": ControlSpec(
                values=(0.0, 1.0),
                coast_steps=3,
                coast_value=1.0,
                idle_value=0.0,
                min_inactive_cooldown=4,
            ),
            "u_b": ControlSpec(values=(0.0, 1.0)),
        },
        actuator_state=ActuatorHistory(
            current={"u_a": 1.0, "u_b": 0.0},
            dwell_steps={"u_a": 5},
        ),
        feasible_fn=_feasible_no_overlap,
        horizon=24,
        multi_phase=True,
    )
    assert produced_b
    for cand in produced_b:
        for ph in cand.phases:
            assert not (ph.controls["u_a"] > 0.5 and ph.controls["u_b"] > 0.5)
    assert all(
        not (ph.controls["u_a"] > 0.5 and ph.controls["u_b"] > 0.5) for ph in plan_b.schedule
    )


def test_rollout_lazy_epistemic_parity() -> None:
    """Lazy epistemic on both NumPy and Numba matches eager epistemic bit-for-bit across
    at(), sample(), time_to(), fork(), chained fork().uncertainty(), and batch()."""

    def _build_model(backend: str, d: int = 12, steps: int = 140) -> CoupledForecaster:
        rng = np.random.default_rng(seed=91)
        m = CoupledForecaster(capacity=d, backend=backend)
        for i in range(d):
            if i < 2:
                m.register(name=f"c{i}", kind="binary" if i == 0 else "real", role="control")
            elif i < 4:
                m.register(name=f"c{i}", kind="real", role="exogenous")
            elif i < min(d, 8):
                m.register(name=f"c{i}", kind="real", role="state")
            else:
                m.register(name=f"c{i}", kind="real", role="sink")
        for t in range(steps):
            obs: dict[str, float] = {
                "c0": float((t // 10) % 2),
                "c1": 80.0 if (t // 14) % 2 else 15.0,
            }
            for i in range(2, d):
                obs[f"c{i}"] = float(
                    20.0 + 0.25 * i + 0.8 * math.sin(0.06 * t + i) + 0.04 * float(rng.normal())
                )
            m.observe(timestamp=t, observations=obs)
        return m

    backends = ("numpy", "numba") if HAS_NUMBA else ("numpy",)
    cross_x: dict[str, dict[str, float | None]] = {}
    cross_u: dict[str, dict[str, float | None]] = {}
    for backend in backends:
        m = _build_model(backend=backend, d=12, steps=140)
        # Compare lazy cursor vs eager cursor (forced eager at t=0) on the same backend
        r_lazy = m.rollout({"c0": 1.0, "c1": 60.0})
        r_eager = m.rollout({"c0": 1.0, "c1": 60.0})
        r_eager._ensure_epi_eager()  # pyright: ignore[reportPrivateUsage]

        at_lazy = r_lazy.at(t=12)
        at_eager = r_eager.at(t=12)
        for ch, v_e in at_eager.items():
            assert at_lazy[ch] == v_e

        samp_lazy = r_lazy.sample([5, 10, 18])
        samp_eager = r_eager.sample([5, 10, 18])
        assert samp_lazy == samp_eager

        # time_to parity on lazy vs eager
        cur_c4 = float(at_eager["c4"] or 20.0)
        t_lazy = r_lazy.time_to(name="c4", level=cur_c4 + 0.05, direction="above", max_steps=30)
        t_eager = r_eager.time_to(name="c4", level=cur_c4 + 0.05, direction="above", max_steps=30)
        assert t_lazy == t_eager

        # Chained fork (including zero-length fork + new hold) then uncertainty()
        f1_lazy = r_lazy.fork({"c0": 0.0})
        f1_eager = r_eager.fork({"c0": 0.0})
        assert f1_lazy.at(t=f1_lazy.steps_simulated + 8) == f1_eager.at(
            t=f1_eager.steps_simulated + 8
        )
        f2_lazy = f1_lazy.fork().fork({"c1": 30.0})
        f2_eager = f1_eager.fork().fork({"c1": 30.0})
        t_end = f2_lazy.steps_simulated + 10
        x_end_lazy = f2_lazy.at(t=t_end)
        x_end_eager = f2_eager.at(t=t_end)
        for ch, v_e in x_end_eager.items():
            assert x_end_lazy[ch] == v_e
        # Pure aleatoric query stays bit-identical
        assert f2_lazy.uncertainty(t=t_end, epistemic=False) == f2_eager.uncertainty(
            t=t_end, epistemic=False
        )
        # Materializing epistemic on the chained fork matches eager bit-for-bit (max|de| == 0.0)
        epi_lazy = f2_lazy.epistemic_uncertainty(t=t_end)
        epi_eager = f2_eager.epistemic_uncertainty(t=t_end)
        for ch, v_e in epi_eager.items():
            assert epi_lazy[ch] == v_e
        u_lazy = f2_lazy.uncertainty(t=t_end)
        u_eager = f2_eager.uncertainty(t=t_end)
        for ch, v_e in u_eager.items():
            assert u_lazy[ch] == v_e

        # batch(compute_epistemic=True) from a lazy cursor matches eager bit-for-bit
        b_lazy = m.rollout({"c0": 1.0})
        b_eager = m.rollout({"c0": 1.0})
        b_eager._ensure_epi_eager()  # pyright: ignore[reportPrivateUsage]
        b_lazy.at(t=10)
        b_eager.at(t=10)
        hmask = np.zeros(shape=12, dtype=np.bool_)
        hmask[0] = True
        htraj = np.zeros((2, 8, 12), dtype=np.float64)
        htraj[1, :, 0] = 1.0
        xl, el = b_lazy.batch(hold_mask=hmask, hold_traj=htraj, compute_epistemic=True)
        xe, ee = b_eager.batch(hold_mask=hmask, hold_traj=htraj, compute_epistemic=True)
        assert np.array_equal(xl, xe, equal_nan=True)
        assert np.array_equal(el, ee)

        cross_x[backend] = x_end_lazy
        cross_u[backend] = u_lazy

    if HAS_NUMBA:
        # Cross-backend parity (numpy vs numba) on chained fork xhat & uncertainty
        for ch, v_np in cross_x["numpy"].items():
            v_nb = cross_x["numba"][ch]
            if v_np is None:
                assert v_nb is None
            else:
                assert v_nb is not None and abs(v_np - v_nb) <= 1e-12
        for ch, v_np in cross_u["numpy"].items():
            v_nb = cross_u["numba"][ch]
            if v_np is None:
                assert v_nb is None
            else:
                assert v_nb is not None and abs(v_np - v_nb) <= 1e-12

        # Exercise the same large workload as the separate latency benchmark.
        large = _build_model(backend="numba", d=48, steps=110)
        for command in (0.0, 1.0):
            hold = {"c0": command}
            lazy = large.rollout(hold=hold)
            eager = large.rollout(hold=hold)
            expected = eager.uncertainty(t=120)
            assert lazy.at(t=120) == eager.at(t=120)
            assert lazy.steps_simulated == eager.steps_simulated == 120
            assert lazy.uncertainty(t=120) == expected


def test_plan_conflicting_future_temporal_constraints_returns_infeasible_plan() -> None:
    """conflicting future temporal constraints (e.g. max_active_duration
    expiring before min_mode_dwell) must return Plan(feasible=False) with positive
    constraint_violation, binding tags, and a valid queryable rollout (no ValueError)."""
    m = CoupledForecaster(capacity=8)
    m.register(name="x", kind="real", role="state")
    m.register(name="u", kind="binary", role="control")
    for t in range(120):
        u = 1.0 if (t // 15) % 2 == 0 else 0.0
        m.observe(timestamp=t, observations={"x": 70.0 + 2.0 * u, "u": u})

    # Tier 1 conflict: rem_max=3 < rem_mode_dwell=10 on mode_fn distinguishing active vs idle
    plan = m.plan(
        states={"x": StateObjective(low=69.0, high=71.0)},
        controls={"u": ControlSpec(values=(0.0, 1.0), max_active_duration=10)},
        u_current={"u": 1.0},
        actuator_state=ActuatorHistory(dwell_steps={"u": 7}, mode_dwell_steps=0),
        mode_fn=lambda u: "active" if u["u"] > 0.5 else "idle",
        min_mode_dwell=10,
        horizon=20,
    )
    assert isinstance(plan, Plan)
    assert not plan.feasible
    assert plan.cost.constraint_violation > 0.0
    assert math.isfinite(plan.cost.constraint_violation)
    assert "actuator:temporal_conflict" in plan.binding_constraints
    assert "control:u:max_active_duration" in plan.binding_constraints
    assert "mode:min_mode_dwell" in plan.binding_constraints
    assert sum(ph.duration for ph in plan.schedule) == 20
    # Safety cap max_active_duration respected: shuts off after rem_max=3 ticks
    assert plan.schedule[0].duration == 3 and plan.schedule[0].controls["u"] == 1.0
    assert plan.schedule[1].controls["u"] == 0.0
    val10 = plan.rollout.at(t=10)["x"]
    assert val10 is not None and math.isfinite(val10)

    # Tier 2 conflict: feasible_fn rejects every action across 1..H
    plan_t2 = m.plan(
        states={"x": StateObjective(low=69.0, high=71.0)},
        controls={"u": ControlSpec(values=(0.0, 1.0), max_active_duration=10)},
        u_current={"u": 1.0},
        actuator_state=ActuatorHistory(dwell_steps={"u": 7}),
        feasible_fn=lambda _u: False,
        horizon=15,
    )
    assert isinstance(plan_t2, Plan)
    assert not plan_t2.feasible
    assert plan_t2.cost.constraint_violation > 0.0
    assert "actuator:temporal_conflict" in plan_t2.binding_constraints
    assert sum(ph.duration for ph in plan_t2.schedule) == 15
    val5 = plan_t2.rollout.at(t=5)["x"]
    assert val5 is not None and math.isfinite(val5)

    # even when tracking strongly prefers u=1.0, Tier 2 must
    # penalize max_active_duration excess so u_mat_safe_u0 strictly beats u_mat_hold
    # and shuts off right at rem_max=3.
    plan_t2_cap = m.plan(
        states={"x": StateObjective(low=71.5, high=73.0)},
        controls={"u": ControlSpec(values=(0.0, 1.0), max_active_duration=10)},
        u_current={"u": 1.0},
        actuator_state=ActuatorHistory(dwell_steps={"u": 7}),
        feasible_fn=lambda _u: False,
        horizon=15,
    )
    assert not plan_t2_cap.feasible
    assert "actuator:temporal_conflict" in plan_t2_cap.binding_constraints
    assert plan_t2_cap.schedule[0].duration == 3
    assert plan_t2_cap.schedule[0].controls["u"] == 1.0
    assert plan_t2_cap.schedule[1].controls["u"] == 0.0
    assert plan_t2_cap.cost.constraint_violation == pytest.approx(expected=15.0)

    # Tier 2 must project out-of-domain u_current onto declared
    # bounds/values so Plan.action and Plan.schedule never emit out-of-domain controls.
    mc = CoupledForecaster(capacity=4)
    mc.register(name="x", kind="real", role="state")
    mc.register(name="u", kind="real", role="control")
    for t in range(120):
        uc = 25.0 if (t // 15) % 2 == 0 else 0.0
        mc.observe(timestamp=t, observations={"x": 70.0 + 0.1 * uc, "u": uc})

    plan_dom = mc.plan(
        states={"x": StateObjective(low=71.0, high=73.0)},
        controls={"u": ControlSpec(bounds=(0.0, 50.0), idle_value=0.0)},
        u_current={"u": 90.0},
        feasible_fn=lambda _u: False,
        horizon=10,
    )
    assert not plan_dom.feasible
    assert "actuator:temporal_conflict" in plan_dom.binding_constraints
    assert 0.0 <= plan_dom.action["u"] <= 50.0
    for ph in plan_dom.schedule:
        assert 0.0 <= ph.controls["u"] <= 50.0

    plan_disc = mc.plan(
        states={"x": StateObjective(low=71.0, high=73.0)},
        controls={"u": ControlSpec(values=(0.0, 10.0, 20.0), idle_value=0.0)},
        u_current={"u": 90.0},
        feasible_fn=lambda _u: False,
        horizon=10,
    )
    assert not plan_disc.feasible
    assert plan_disc.action["u"] in (0.0, 10.0, 20.0)
    for ph in plan_disc.schedule:
        assert ph.controls["u"] in (0.0, 10.0, 20.0)

    # Mandatory coast_steps after active->inactive and active coast_value during c_rem
    # (must NOT be double-penalized by rem_rho while tick < c_rem).
    plan_coast = mc.plan(
        states={"x": StateObjective(low=71.0, high=73.0)},
        controls={
            "u": ControlSpec(
                bounds=(0.0, 50.0),
                idle_value=0.0,
                coast_steps=3,
                coast_value=10.0,
                min_inactive_cooldown=5,
            )
        },
        u_current={"u": 10.0},
        actuator_state=ActuatorHistory(coast_remaining={"u": 3}, dwell_steps={"u": 0}),
        feasible_fn=lambda _u: False,
        horizon=10,
    )
    assert not plan_coast.feasible
    # Compliant coast (10.0 for 3 ticks, then 0.0 for 7 ticks) incurs ONLY feasible_fn=10.0
    # (zero false rem_rho penalty during c_rem=3!).
    assert plan_coast.cost.constraint_violation == pytest.approx(expected=10.0)
    assert plan_coast.schedule[0].duration == 3
    assert plan_coast.schedule[0].controls["u"] == pytest.approx(expected=10.0)
    assert plan_coast.schedule[1].controls["u"] == pytest.approx(expected=0.0)


def test_plan_temporal_conflict_active_coast_value_scoring() -> None:
    """Active-valued mandatory coast_steps (where _is_active(coast_value) is True)
    must not be mis-scored as max_active_duration excess or missing coast ticks."""
    mc = CoupledForecaster(capacity=4)
    mc.register(name="x", kind="real", role="state")
    mc.register(name="u", kind="real", role="control")
    for t in range(120):
        uc = 50.0 if (t // 15) % 2 == 0 else 0.0
        mc.observe(timestamp=t, observations={"x": 70.0 + 0.1 * uc, "u": uc})

    spec_active_coast = ControlSpec(
        bounds=(0.0, 50.0),
        idle_value=0.0,
        max_active_duration=10,
        coast_steps=3,
        coast_value=10.0,
    )

    # Case 1: rem_max=0 -> compliant [(3, 10.0), (7, 0.0)] scores viol=10.0 and
    # strictly beats [(10, 0.0)] (viol=13.0) and [(10, 50.0)] (viol=20.0).
    plan_rem0 = mc.plan(
        states={"x": StateObjective(low=70.0, high=72.0)},
        controls={"u": spec_active_coast},
        u_current={"u": 50.0},
        actuator_state=ActuatorHistory(dwell_steps={"u": 10}),
        feasible_fn=lambda _u: False,
        horizon=10,
    )
    assert not plan_rem0.feasible
    assert "actuator:temporal_conflict" in plan_rem0.binding_constraints
    assert plan_rem0.cost.constraint_violation == pytest.approx(expected=10.0)
    assert plan_rem0.action == {"u": pytest.approx(expected=10.0)}
    assert [(ph.duration, ph.controls["u"]) for ph in plan_rem0.schedule] == [
        (3, pytest.approx(expected=10.0)),
        (7, pytest.approx(expected=0.0)),
    ]

    # Case 2: rem_max=3 with objective favoring active -> compliant u_mat_safe_u0
    # [(3, 50.0), (3, 10.0), (4, 0.0)] scores viol=10.0 with zero false penalties.
    plan_rem3 = mc.plan(
        states={"x": StateObjective(low=75.0, high=80.0)},
        controls={"u": spec_active_coast},
        u_current={"u": 50.0},
        actuator_state=ActuatorHistory(dwell_steps={"u": 7}),
        feasible_fn=lambda _u: False,
        horizon=10,
    )
    assert not plan_rem3.feasible
    assert "actuator:temporal_conflict" in plan_rem3.binding_constraints
    assert plan_rem3.cost.constraint_violation == pytest.approx(expected=10.0)
    assert plan_rem3.action == {"u": pytest.approx(expected=50.0)}
    assert [(ph.duration, ph.controls["u"]) for ph in plan_rem3.schedule] == [
        (3, pytest.approx(expected=50.0)),
        (3, pytest.approx(expected=10.0)),
        (4, pytest.approx(expected=0.0)),
    ]

    # Case 3: binary active coast_value=1.0, rem_max=0 -> [(3, 1.0), (7, 0.0)]
    # scores viol=10.0 and strictly beats both [(10, 0.0)] (13.0) and [(10, 1.0)] (20.0).
    mb = CoupledForecaster(capacity=4)
    mb.register(name="x", kind="real", role="state")
    mb.register(name="u", kind="binary", role="control")
    for t in range(120):
        ub = 1.0 if (t // 15) % 2 == 0 else 0.0
        mb.observe(timestamp=t, observations={"x": 70.0 + 2.0 * ub, "u": ub})

    plan_bin_coast = mb.plan(
        states={"x": StateObjective(low=75.0, high=80.0)},
        controls={
            "u": ControlSpec(
                values=(0.0, 1.0),
                idle_value=0.0,
                max_active_duration=10,
                coast_steps=3,
                coast_value=1.0,
            )
        },
        u_current={"u": 1.0},
        actuator_state=ActuatorHistory(dwell_steps={"u": 10}),
        feasible_fn=lambda _u: False,
        horizon=10,
    )
    assert not plan_bin_coast.feasible
    assert plan_bin_coast.cost.constraint_violation == pytest.approx(expected=10.0)
    assert [(ph.duration, ph.controls["u"]) for ph in plan_bin_coast.schedule] == [
        (3, pytest.approx(expected=1.0)),
        (7, pytest.approx(expected=0.0)),
    ]

    # Case 4: heuristic fallback when coast_mask is None also scores active-coast cleanly
    ctrls_r0 = control_mod._resolve_controls(  # pyright: ignore[reportPrivateUsage]
        model=mc,
        controls={"u": spec_active_coast},
        u_current={"u": 50.0},
        actuator_state=ActuatorHistory(dwell_steps={"u": 10}),
    )
    cand_r0 = control_mod._ScheduleCandidate(  # pyright: ignore[reportPrivateUsage]
        phases=(Phase(duration=3, controls={"u": 10.0}), Phase(duration=7, controls={"u": 0.0})),
        traj=np.zeros((10, 2), dtype=np.float64),
        hold_mask=np.zeros(shape=2, dtype=np.bool_),
        effort=0.0,
        switching=0.0,
        n_transitions=2,
        coast_mask=None,
    )
    cand_skip = control_mod._ScheduleCandidate(  # pyright: ignore[reportPrivateUsage]
        phases=(Phase(duration=10, controls={"u": 0.0}),),
        traj=np.zeros((10, 2), dtype=np.float64),
        hold_mask=np.zeros(shape=2, dtype=np.bool_),
        effort=0.0,
        switching=0.0,
        n_transitions=1,
        coast_mask=None,
    )
    v_r0 = control_mod._temporal_conflict_violation(  # pyright: ignore[reportPrivateUsage]
        cand=cand_r0,
        ctrl_list=ctrls_r0,
        ctrl_map={"u": ctrls_r0[0]},
        mutex_groups=(),
        max_active=None,
        feasible_fn=lambda _u: False,
        rem_mode_dwell=0,
        min_mode_dwell=0,
        mode_fn=None,
        cur_mode=None,
    )
    v_skip = control_mod._temporal_conflict_violation(  # pyright: ignore[reportPrivateUsage]
        cand=cand_skip,
        ctrl_list=ctrls_r0,
        ctrl_map={"u": ctrls_r0[0]},
        mutex_groups=(),
        max_active=None,
        feasible_fn=lambda _u: False,
        rem_mode_dwell=0,
        min_mode_dwell=0,
        mode_fn=None,
        cur_mode=None,
    )
    assert v_r0 == pytest.approx(expected=10.0)
    assert v_skip == pytest.approx(expected=13.0)

    ctrls_r3 = control_mod._resolve_controls(  # pyright: ignore[reportPrivateUsage]
        model=mc,
        controls={"u": spec_active_coast},
        u_current={"u": 50.0},
        actuator_state=ActuatorHistory(dwell_steps={"u": 7}),
    )
    cand_r3 = control_mod._ScheduleCandidate(  # pyright: ignore[reportPrivateUsage]
        phases=(
            Phase(duration=3, controls={"u": 50.0}),
            Phase(duration=3, controls={"u": 10.0}),
            Phase(duration=4, controls={"u": 0.0}),
        ),
        traj=np.zeros((10, 2), dtype=np.float64),
        hold_mask=np.zeros(shape=2, dtype=np.bool_),
        effort=0.0,
        switching=0.0,
        n_transitions=2,
        coast_mask=None,
    )
    v_r3 = control_mod._temporal_conflict_violation(  # pyright: ignore[reportPrivateUsage]
        cand=cand_r3,
        ctrl_list=ctrls_r3,
        ctrl_map={"u": ctrls_r3[0]},
        mutex_groups=(),
        max_active=None,
        feasible_fn=lambda _u: False,
        rem_mode_dwell=0,
        min_mode_dwell=0,
        mode_fn=None,
        cur_mode=None,
    )
    assert v_r3 == pytest.approx(expected=10.0)


def test_plan_tier1_fallback_projects_out_of_domain_u_current() -> None:
    """Tier 1 temporal-conflict fallback must project out-of-domain u_current onto
    declared bounds/values so action and all schedule phases never emit out-of-domain values."""
    mc = CoupledForecaster(capacity=4)
    mc.register(name="x", kind="real", role="state")
    mc.register(name="u", kind="real", role="control")
    for t in range(120):
        uc = 25.0 if (t // 15) % 2 == 0 else 0.0
        mc.observe(timestamp=t, observations={"x": 70.0 + 0.1 * uc, "u": uc})

    # Continuous bounds=(0.0, 50.0), u_current=90.0, rem_max=3 < rem_mode_dwell=10 (Tier 1)
    plan_bounds = mc.plan(
        states={"x": StateObjective(low=75.0, high=80.0)},
        controls={"u": ControlSpec(bounds=(0.0, 50.0), idle_value=0.0, max_active_duration=10)},
        u_current={"u": 90.0},
        actuator_state=ActuatorHistory(dwell_steps={"u": 7}, mode_dwell_steps=0),
        mode_fn=lambda u: "active" if u["u"] > 0.5 else "idle",
        min_mode_dwell=10,
        horizon=15,
    )
    assert not plan_bounds.feasible
    assert "actuator:temporal_conflict" in plan_bounds.binding_constraints
    assert plan_bounds.action["u"] == pytest.approx(expected=50.0)
    assert 0.0 <= plan_bounds.action["u"] <= 50.0
    for ph in plan_bounds.schedule:
        assert 0.0 <= ph.controls["u"] <= 50.0
    assert [(ph.duration, ph.controls["u"]) for ph in plan_bounds.schedule] == [
        (3, pytest.approx(expected=50.0)),
        (12, pytest.approx(expected=0.0)),
    ]

    # Discrete values=(0.0, 10.0, 20.0), u_current=90.0, rem_max=3 < rem_mode_dwell=10 (Tier 1)
    plan_values = mc.plan(
        states={"x": StateObjective(low=75.0, high=80.0)},
        controls={
            "u": ControlSpec(values=(0.0, 10.0, 20.0), idle_value=0.0, max_active_duration=10)
        },
        u_current={"u": 90.0},
        actuator_state=ActuatorHistory(dwell_steps={"u": 7}, mode_dwell_steps=0),
        mode_fn=lambda u: "active" if u["u"] > 0.5 else "idle",
        min_mode_dwell=10,
        horizon=15,
    )
    assert not plan_values.feasible
    assert "actuator:temporal_conflict" in plan_values.binding_constraints
    assert plan_values.action["u"] == pytest.approx(expected=20.0)
    assert plan_values.action["u"] in (0.0, 10.0, 20.0)
    for ph in plan_values.schedule:
        assert ph.controls["u"] in (0.0, 10.0, 20.0)
    assert [(ph.duration, ph.controls["u"]) for ph in plan_values.schedule] == [
        (3, pytest.approx(expected=20.0)),
        (12, pytest.approx(expected=0.0)),
    ]


def test_plan_high_duty_cycling_beats_delayed_megapulse_sustained_load() -> None:
    """Under a ~52% sustained load over a long horizon with min_active_dwell and
    min_inactive_cooldown, Stage 2a explores higher-duty cycling (2 * tau_base, rest_base)
    and selects an immediate multi-pulse high-duty schedule rather than a delayed pulse or
    under-powered low-duty cycle."""
    mc = CoupledForecaster(capacity=4)
    mc.register(name="x", kind="real", role="state")
    mc.register(name="u", kind="binary", role="control")
    mc.register(name="e", kind="real", role="exogenous")

    # Plant with steady exogenous pull and downward binary actuation requiring ~52% duty cycle,
    # above (tau_base=6, rest_base=11) = 35%.
    x = 50.0
    for t in range(600):
        e = 65.0 + 10.0 * math.sin(2.0 * math.pi * t / 180.0)
        u = 1.0 if ((t // 12) % 2 == 0 and (t % 29) < 15) else 0.0
        x = x + 0.015 * (e - x) - 0.55 * u
        mc.observe(timestamp=t, observations={"x": x, "u": u, "e": e})

    # Place state above target under sustained load with actuator idle past cooldown.
    for k in range(6):
        x = 51.0 + 0.15 * k
        mc.observe(timestamp=600 + k, observations={"x": x, "u": 0.0, "e": 65.0}, learn=False)

    plan = mc.plan(
        states={"x": StateObjective(target=49.5, weight=10.0)},
        controls={
            "u": ControlSpec(
                values=(0.0, 1.0),
                idle_value=0.0,
                min_active_dwell=6,
                min_inactive_cooldown=11,
                max_active_duration=90,
                effort_cost=0.05,
                switch_cost=0.5,
            )
        },
        u_current={"u": 0.0},
        actuator_state=ActuatorHistory(dwell_steps={"u": 20}),
        horizon=120,
        max_candidates=64,
    )
    assert plan.feasible
    assert plan.action["u"] == pytest.approx(expected=1.0)
    active_phases = [ph for ph in plan.schedule if ph.controls["u"] > 0.5]
    assert len(active_phases) >= 3, plan.schedule
    assert active_phases[0].duration >= 12, plan.schedule
    assert plan.cost.total < 1500.0, plan.cost.total
