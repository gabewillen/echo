"""A change of command units must preserve representable prices and legal actions."""

from __future__ import annotations

import decimal
import math
from collections.abc import Mapping
from decimal import Decimal, localcontext

import numpy as np
import pytest

import echo._fast as acceleration
from echo import ActuatorHistory, ControlSpec, CoupledForecaster, StateObjective

pytestmark = pytest.mark.filterwarnings("error::RuntimeWarning")
_BACKENDS = ("numpy", "numba") if acceleration.available() else ("numpy",)


@pytest.fixture(scope="module", params=_BACKENDS)
def model(request: pytest.FixtureRequest) -> CoupledForecaster:
    model = CoupledForecaster(capacity=1, width=25, horizons=(1,), backend=request.param)
    model.register(name="u", role="control")
    model.observe(timestamp=0, observations={"u": 0.0})
    return model


@pytest.mark.parametrize("sign", [-1.0, 1.0])
@pytest.mark.parametrize("inferred", [False, True])
def test_signed_grid_and_refinement_remain_in_range(
    model: CoupledForecaster, sign: float, inferred: bool
) -> None:
    low, high = sorted((sign * 1e308, sign * 1.7e308))
    local = CoupledForecaster(capacity=1, width=25, horizons=(1,), backend=model.backend)
    local.register(name="u", role="control")
    for step, value in enumerate((low, high) * 16):
        local.observe(timestamp=step, observations={"u": value})
    midpoint = low / 2 + high / 2
    seen: set[float] = set()

    def derived(command: Mapping[str, float]) -> dict[str, float]:
        assert low <= command["u"] <= high
        seen.add(command["u"])
        return {}

    def feasible(command: Mapping[str, float]) -> bool:
        assert low <= command["u"] <= high
        return command["u"] == midpoint

    spec = ControlSpec(bounds=None if inferred else (low, high), idle_value=low, switch_cost=2)
    plan = local.plan(
        states={},
        controls={"u": spec},
        u_current={"u": low},
        derived_controls=derived,
        feasible_fn=feasible,
        horizon=4,
        multi_phase=False,
    )
    assert plan.feasible and plan.action["u"] == midpoint
    assert math.isclose(plan.cost.total, 1.0)
    assert {low, midpoint, high} < seen


@pytest.mark.parametrize("sign", [-1.0, 1.0])
@pytest.mark.parametrize("continuous", [False, True])
def test_normalized_switching_matches_across_scales(
    model: CoupledForecaster, sign: float, continuous: bool
) -> None:
    for scale in (1.0, 1e308, 1e-175):
        lo, hi = -scale, scale
        spec = (
            ControlSpec(bounds=(lo, hi), switch_cost=2)
            if continuous
            else ControlSpec(values=(lo, 0.0, hi), switch_cost=2)
        )
        desired = sign * scale

        def require_endpoint(u: Mapping[str, float], target: float = desired) -> bool:
            assert math.isfinite(u["u"])
            return u["u"] == target

        for current, cost in ((-desired, 2.0), (0.0, 1.0), (desired, 0.0)):
            plan = model.plan(
                states={},
                controls={"u": spec},
                horizon=1,
                u_current={"u": current},
                feasible_fn=require_endpoint,
            )
            assert plan.feasible and plan.action["u"] / scale == sign
            assert plan.cost.total == plan.cost.switching == cost


@pytest.mark.parametrize("sign", [-1.0, 1.0])
@pytest.mark.parametrize(
    ("idle", "value", "power", "weight", "expected"),
    [
        (0.0, 1e160, 2.0, 1e-160, 1e160),
        (0.0, 1e110, 3.0, 1e-220, 1e110),
        (0.0, 1e-175, 2.0, 1e280, 1e-70),
        (0.0, 1e270, 1.5, 1e-140, 1e265),
        (-1e308, 1e308, 1.0, 1e-308, 2.0),
        (0.0, 1e-308, 1.0, 1e308, 1.0),
    ],
)
def test_representable_effort_survives_intermediate_overflow_and_underflow(
    model: CoupledForecaster,
    sign: float,
    idle: float,
    value: float,
    power: float,
    weight: float,
    expected: float,
) -> None:
    required = sign * value
    rest = sign * idle
    spec = ControlSpec(
        values=(rest, required), idle_value=rest, effort_cost=weight, effort_power=power
    )
    plan = model.plan(
        states={},
        controls={"u": spec},
        horizon=3,
        feasible_fn=lambda command: command["u"] == required,
    )
    assert plan.feasible and plan.action["u"] == required
    assert math.isclose(plan.cost.effort, 3 * expected, rel_tol=1e-13)
    assert plan.cost.total == plan.cost.effort


def test_tiny_price_remains_distinct_from_zero_and_overflow_is_infeasible(
    model: CoupledForecaster,
) -> None:
    small, excessive = 1e-175, 1e200
    spec = ControlSpec(values=(small, 0.0, excessive), effort_power=2, effort_cost=1e280)
    chosen = model.plan(states={}, controls={"u": spec}, horizon=1, u_current={"u": small})
    assert chosen.feasible and chosen.action["u"] == 0.0 and chosen.cost.total == 0.0
    forced = model.plan(
        states={}, controls={"u": spec}, horizon=1, feasible_fn=lambda u: u["u"] == excessive
    )
    assert not forced.feasible and math.isinf(forced.cost.total)
    assert "cost:nonfinite" in forced.binding_constraints


def test_relaxed_and_constrained_schedules_price_the_same_switch(model: CoupledForecaster) -> None:
    spec = ControlSpec(values=(1e308,), idle_value=1e308, switch_cost=1e-308)
    for allowed in (False, True):

        def predicate(_: Mapping[str, float], result: bool = allowed) -> bool:
            return result

        plan = model.plan(
            states={},
            controls={"u": spec},
            u_current={"u": -1e308},
            feasible_fn=predicate,
            horizon=1,
        )
        assert plan.feasible is allowed
        assert math.isclose(plan.cost.switching, 2.0)


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_projecting_a_prior_command_uses_the_nearest_endpoint(
    model: CoupledForecaster, sign: float
) -> None:
    far, near = sign * 1.5e308, sign * 1e308
    plan = model.plan(
        states={},
        controls={"u": ControlSpec(values=(far, near), idle_value=far, switch_cost=2)},
        u_current={"u": -near},
        horizon=1,
        max_candidates=1,
    )
    assert plan.feasible and plan.action["u"] == near
    assert math.isclose(plan.cost.switching, 8.0)


def test_opposite_sign_reference_knots_interpolate_before_tracking(
    model: CoupledForecaster, monkeypatch: pytest.MonkeyPatch
) -> None:
    local = CoupledForecaster(capacity=3, width=25, horizons=(2,), backend=model.backend)
    local.register(name="u", role="control")
    local.register(name="x")
    local.register(name="reference", role="sink")
    warmup = 36
    for step in range(warmup):
        local.observe(timestamp=step, observations={"u": 0.0, "x": 0.0, "reference": 0.0})

    def predict(self: CoupledForecaster, *, delta_t: float, arm: str) -> dict[str, float]:
        assert self is local and arm == "coupled"
        return {"reference": -1e308 if delta_t == 0 else 1e308}

    monkeypatch.setattr(CoupledForecaster, "predict", predict)
    plan = local.plan(
        states={"x": StateObjective(reference_channel="reference", weight=1e-308, power=1)},
        controls={"u": ControlSpec(values=(0.0,))},
        horizon=2,
        discount_by_uncertainty=False,
    )
    assert plan.feasible and math.isclose(plan.cost.tracking, 1.0)


@pytest.mark.parametrize(
    ("origin", "amplitude", "horizon", "power", "weight"),
    [
        (0.0, 10 * math.ulp(0.0), 3, 0.5, 1e162),
        (0.0, -10 * math.ulp(0.0), 7, 0.5, 1e162),
        # The first tick is near the zero crossing of two opposite-sign knots.
        (-0.050539987866454736, 1.0, 1, 1.0, 1e18),
    ],
)
def test_unheld_reference_cost_matches_public_forecast(
    model: CoupledForecaster,
    origin: float,
    amplitude: float,
    horizon: int,
    power: float,
    weight: float,
) -> None:
    local = CoupledForecaster(capacity=3, width=25, horizons=(5,), backend=model.backend)
    local.register(name="x")
    local.register(name="r", role="control")
    local.register(name="u", kind="binary")
    for tick in range(10):
        reference = origin + amplitude * (1 - tick % 2)
        local.observe(timestamp=tick, observations={"x": 0.0, "r": reference, "u": 0.0})
    forecast: list[float] = []
    for step in range(1, horizon + 1):
        value = local.predict(delta_t=step)["r"]
        assert value is not None
        forecast.append(value)

    def tracking(objective: StateObjective) -> float:
        plan = local.plan(
            states={"x": objective},
            controls={"u": ControlSpec(values=(0.0,))},
            horizon=horizon,
            discount_by_uncertainty=False,
        )
        assert plan.feasible
        return plan.cost.tracking

    explicit = tracking(StateObjective(target=forecast, weight=weight, power=power))
    assert explicit > 0.0
    assert tracking(StateObjective(reference_channel="r", weight=weight, power=power)) == explicit


@pytest.mark.parametrize(
    ("origin", "target", "weight", "power", "expected"),
    [
        (0.0, 1e-175, 1e280, 2.0, 1e-70),
        (-1e308, 1e308, 1e-308, 1.0, 2.0),
        (1e308, -1e308, 1.0, 0.5, 2.0**0.5 * 1e154),
    ],
)
def test_representable_tracking_cost(
    model: CoupledForecaster,
    origin: float,
    target: float,
    weight: float,
    power: float,
    expected: float,
) -> None:
    local = CoupledForecaster(capacity=2, width=25, horizons=(1,), backend=model.backend)
    local.register(name="u", role="control")
    local.register(name="x")
    warmup = 36
    for step in range(warmup):
        local.observe(timestamp=step, observations={"u": 0.0, "x": origin})
    plan = local.plan(
        states={"x": StateObjective(target=target, weight=weight, power=power)},
        controls={"u": ControlSpec(values=(0.0,))},
        horizon=1,
        discount_by_uncertainty=False,
    )
    assert plan.feasible and math.isclose(plan.cost.tracking, expected, rel_tol=1e-11)


def _uncertain_model(*, backend: str, level: float) -> CoupledForecaster:
    """Start at the median zero, then forecast one step at the full spread."""
    local = CoupledForecaster(capacity=2, width=25, horizons=(1,), backend=backend)
    local.register(name="u", role="control")
    local.register(name="x")
    for step, value in enumerate([-level, 0.0, level] * 7 + [level]):
        local.observe(timestamp=step, observations={"x": value, "u": 0.0})
    return local


@pytest.mark.parametrize("discount", [False, True])
def test_risk_tracks_the_rollout_through_calibration(
    model: CoupledForecaster, discount: bool
) -> None:
    local = CoupledForecaster(capacity=2, width=25, horizons=(1, 2, 5, 12), backend=model.backend)
    local.register(name="x")
    local.register(name="u", kind="binary")
    horizon = 17
    # No error samples, a partial curve, decreasing MAEs, then fresh and
    # silent shadow estimates. The last ticks extend past each fitted curve.
    checkpoints = {20: 0, 22: 2, 26: 5, 33: horizon, 101: horizon, 110: horizon}
    for tick in range(max(checkpoints) + 1):
        readings = {"u": float((tick // 11) % 2)}
        if tick != 110:
            readings["x"] = math.sin(0.4 * tick) + 0.03 * ((tick % 3) - 1)
        local.observe(timestamp=tick, observations=readings)
        if tick not in checkpoints:
            continue
        plan = local.plan(
            states={"x": StateObjective(risk_weight=1.0)},
            controls={"u": ControlSpec(values=(0.0,))},
            horizon=horizon,
            discount_by_uncertainty=discount,
        )
        assert plan.feasible
        scale = float(local.base.state.scale[local.registry["x"]])
        terms: list[float] = []
        for step in range(1, horizon + 1):
            total = plan.rollout.uncertainty(t=step)["x"]
            aleatoric = plan.rollout.uncertainty(t=step, epistemic=False)["x"]
            if total is None:
                assert aleatoric is None and plan.rollout.epistemic_uncertainty(t=step)["x"] == 0.0
                continue
            assert aleatoric is not None
            terms.append(total / (1.0 + (aleatoric / scale) ** 2) if discount else total)
        assert len(terms) == checkpoints[tick]
        assert math.isclose(plan.cost.risk, math.fsum(terms), rel_tol=1e-12)


def test_supplied_command_has_zero_rollout_risk(model: CoupledForecaster) -> None:
    local = CoupledForecaster(capacity=2, width=25, horizons=(1, 2), backend=model.backend)
    local.register(name="r", role="control")
    local.register(name="u", kind="binary")
    for tick in range(32):
        local.observe(timestamp=tick, observations={"r": float(tick % 5), "u": 0.0})
    plan = local.plan(
        states={"r": StateObjective(risk_weight=1.0)},
        controls={"u": ControlSpec(values=(0.0,))},
        u_current={"r": 2.0},
        horizon=5,
        discount_by_uncertainty=False,
    )
    assert plan.feasible
    assert all(plan.rollout.uncertainty(t=k)["r"] == 0.0 for k in range(1, plan.horizon + 1))
    assert plan.cost.risk == 0.0


@pytest.mark.parametrize("multi", (False, True))
@pytest.mark.parametrize(
    ("level", "weight", "risk_weight", "discount"),
    [
        (2.0, 3.0, 4.0, True),
        (2.0, 3.0, 4.0, False),
        (2e120, 0.0, 1e-100, True),
        (2e153, 1.0, 0.0, True),
        (1e180, 1e-125, 1e100, True),
        (1e300, 1e110, 1.0, True),
        (1e180, 1e-125, 1e-100, False),
    ],
)
def test_discounted_prices_round_after_weighting(
    model: CoupledForecaster,
    multi: bool,
    level: float,
    weight: float,
    risk_weight: float,
    discount: bool,
) -> None:
    local = _uncertain_model(backend=model.backend, level=level)
    cursor = local.rollout()
    assert cursor.at(t=1)["x"] == level
    assert cursor.uncertainty(t=1, epistemic=False)["x"] == level
    assert cursor.epistemic_uncertainty(t=1)["x"] == 0.0
    with localcontext() as context:
        context.prec = 100
        x = Decimal.from_float(level)
        scale = Decimal.from_float(float(local.base.state.scale[local.registry["x"]]))
        divisor = 1 + (x / scale) ** 2 if discount else Decimal(1)
        tracking = float(Decimal.from_float(weight) * x**2 / divisor)
        risk = float(Decimal.from_float(risk_weight) * x / divisor)
    objective = StateObjective(target=0.0, weight=weight, risk_weight=risk_weight)
    with np.errstate(all="raise"):
        plan = local.plan(
            states={"x": objective},
            controls={"u": ControlSpec()},
            horizon=1,
            multi_phase=multi,
            discount_by_uncertainty=discount,
        )
    assert plan.feasible
    assert math.isclose(plan.cost.tracking, tracking, rel_tol=1e-12)
    assert math.isclose(plan.cost.risk, risk, rel_tol=1e-12)
    assert math.isclose(plan.cost.total, tracking + risk, rel_tol=1e-12)


@pytest.mark.parametrize("multi", (False, True))
def test_action_improving_a_heavily_discounted_forecast_still_wins(
    model: CoupledForecaster, multi: bool
) -> None:
    level = 1e180
    local = _uncertain_model(backend=model.backend, level=level)
    # Tracking at zero costs 0.01. Matching the forecast costs half as much.
    control = ControlSpec(values=(0.0, level), effort_cost=0.005 / level)
    with np.errstate(all="raise"):
        plan = local.plan(
            states={"x": StateObjective(reference_channel="u")},
            controls={"u": control},
            horizon=1,
            multi_phase=multi,
        )
    assert plan.feasible and plan.action == {"u": level}
    assert math.isclose(plan.cost.total, 0.005)


@pytest.fixture(scope="module")
def exploration_model(model: CoupledForecaster) -> CoupledForecaster:
    local = CoupledForecaster(capacity=2, width=25, horizons=(1,), backend=model.backend)
    local.register(name="x")
    local.register(name="u", kind="binary")
    for step in range(100):
        local.observe(timestamp=step, observations={"x": float(step % 9), "u": 0.0})
    return local


@pytest.mark.parametrize("multi", (False, True))
@pytest.mark.parametrize("multiplier", (-1.0, 1.0))
def test_equivalent_exploration_prices_and_actions(
    exploration_model: CoupledForecaster, multi: bool, multiplier: float
) -> None:
    local = exploration_model
    for horizon in (1, 12):
        with np.errstate(all="raise"):
            reference = local.plan(
                states={"x": StateObjective()},
                controls={"u": ControlSpec()},
                epistemic_weight=multiplier,
                horizon=horizon,
                multi_phase=multi,
            )
            assert reference.feasible and reference.cost.exploration != 0.0
            for exponent in (-1023, 1023):
                factor = 2.0**exponent
                result = local.plan(
                    states={"x": StateObjective(weight=factor)},
                    controls={"u": ControlSpec()},
                    epistemic_weight=multiplier / factor,
                    horizon=horizon,
                    multi_phase=multi,
                )
                assert result.feasible and result.action == reference.action
                assert math.isclose(
                    result.cost.exploration, reference.cost.exploration, rel_tol=2e-13
                )
                assert math.isclose(result.cost.total, reference.cost.total, rel_tol=2e-13)


def test_exploration_reward_offsets_an_overflowing_subtotal(
    exploration_model: CoupledForecaster,
) -> None:
    with np.errstate(all="raise"):
        result = exploration_model.plan(
            states={"x": StateObjective(target=1e308, power=1.0)},
            controls={"u": ControlSpec(values=(0.0, 1.0), effort_cost=1e308)},
            feasible_fn=lambda command: command["u"] == 1.0,
            epistemic_weight=-5e307,
            horizon=1,
            multi_phase=False,
            discount_by_uncertainty=False,
        )
    cost = result.cost
    assert result.feasible and result.action["u"] == 1.0
    assert cost.tracking == cost.effort == 1e308
    assert math.isclose(cost.total, cost.tracking + (cost.effort + cost.exploration))


def test_wide_prices_are_independent_of_host_decimal_defaults(model: CoupledForecaster) -> None:
    local = _uncertain_model(backend=model.backend, level=1e180)
    defaults = decimal.DefaultContext
    before = defaults.copy()
    current = repr(decimal.getcontext())
    try:
        for exponent in (15, 999999, 200):
            defaults.Emax = exponent
            defaults.Emin = -exponent
            defaults.prec = 9
            defaults.rounding = decimal.ROUND_UP
            defaults.clamp = 1
            defaults.capitals = 0
            for signal in defaults.traps:
                defaults.traps[signal] = True
            active = repr(defaults)
            effort = model.plan(
                states={},
                controls={
                    "u": ControlSpec(values=(0.0, 1e160), effort_cost=1e-160, effort_power=2.0)
                },
                horizon=3,
                feasible_fn=lambda u: u["u"] == 1e160,
            )
            priced = local.plan(
                states={"x": StateObjective(target=0.0, risk_weight=1e100)},
                controls={"u": ControlSpec()},
                horizon=1,
            )
            assert effort.feasible and effort.action["u"] == 1e160
            assert math.isclose(effort.cost.effort, 3e160)
            assert priced.feasible and math.isclose(priced.cost.tracking, 0.01)
            assert math.isclose(priced.cost.risk, 1e-82)
            assert repr(defaults) == active and repr(decimal.getcontext()) == current
    finally:
        for field in ("Emin", "Emax", "prec", "rounding", "capitals", "clamp", "flags", "traps"):
            setattr(defaults, field, getattr(before, field))
    assert repr(defaults) == repr(before)


def test_pure_forced_coast_skips_predicate_but_respects_active_limit(
    model: CoupledForecaster,
) -> None:
    controls = {"u": ControlSpec(values=(0.0, 1.0), coast_value=1.0, coast_steps=1)}
    history = ActuatorHistory(coast_remaining={"u": 1})
    for limit in (0, 1):
        plan = model.plan(
            states={},
            controls=controls,
            actuator_state=history,
            max_active=limit,
            feasible_fn=lambda _: False,
            horizon=1,
        )
        assert plan.feasible is (limit == 1)
