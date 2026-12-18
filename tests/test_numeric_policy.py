"""Public numerical boundaries must be independent of the caller's underflow policy."""

from __future__ import annotations

import math
import sys
from fractions import Fraction
from pathlib import Path
from typing import cast

import numpy as np
import pytest

from echo import CoupledForecaster, EnsembleForecaster, first_passage
from echo import _fast as acceleration

_BACKENDS = ("numpy", "numba") if acceleration.available() else ("numpy",)
_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize(("sign", "direction"), ((1.0, "above"), (-1.0, "below")))
def test_seasonal_knot_crossing_and_value_round_only_the_result(
    backend: str, sign: float, direction: str
) -> None:
    # Two reports put the first reading at the next daily seasonal knot.
    horizon = 24 * 60 - 1
    arm = "seasonal_day"
    tiny = math.ulp(0.0)
    for exponent in (900, 1010):
        top = sign * 2.0**exponent
        model = EnsembleForecaster(
            capacity=1, width=25, horizons=(horizon,), gate=False, backend=backend
        )
        model.register(name="x")
        model.observe(timestamp=0, observations={"x": top})
        model.observe(timestamp=1, observations={"x": 0.0})
        assert model.predict(delta_t=horizon, arm=arm)["x"] == top
        with np.errstate(all="raise"):
            for level in (top * tiny / 2, top * tiny * 1.5):
                expected = float(Fraction(level) * horizon / Fraction(top))
                crossing = model.time_to_threshold(
                    name="x", arm=arm, value=level, direction=direction
                )
                assert crossing["status"] == "issued_mean_curve_crossing"
                assert crossing["minutes"] == expected > 0.0
                assert (
                    first_passage(
                        knots_t=np.array([0.0, float(horizon)]),
                        knots_y=np.array([0.0, top]),
                        level=level,
                        direction=direction,
                    )
                    == expected
                )
            for offset in (tiny, horizon * tiny / 2, horizon * tiny * 1.5):
                target = float(Fraction(offset) * Fraction(top) / horizon)
                assert target != 0.0
                assert model.predict(delta_t=offset, arm=arm)["x"] == target


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("sign", (-1.0, 1.0))
def test_forecast_near_a_zero_of_a_seasonal_segment(backend: str, sign: float) -> None:
    horizon = 24 * 60 - 1
    arm = "seasonal_day"
    for exponent in (0, 1010):
        start = sign * 2.0**exponent
        for factor in (0.0, -1.0, -2.0):
            end = start * factor
            model = EnsembleForecaster(
                capacity=1, width=25, horizons=(horizon,), gate=False, backend=backend
            )
            model.register(name="x")
            model.observe(timestamp=0, observations={"x": end})
            model.observe(timestamp=1, observations={"x": start})
            root = horizon / (1.0 - factor)
            with np.errstate(all="raise"):
                for offset in (math.nextafter(root, 0.0), root, math.nextafter(root, horizon)):
                    expected = float(
                        Fraction(start)
                        + (Fraction(end) - Fraction(start)) * Fraction(offset) / horizon
                    )
                    assert model.predict(delta_t=offset, arm=arm)["x"] == expected


@pytest.mark.parametrize("backend", _BACKENDS)
def test_coupled_uncertainty_recovers_a_tiny_offset(backend: str) -> None:
    horizon = 3
    model = CoupledForecaster(capacity=1, width=25, horizons=(horizon,), backend=backend)
    model.register(name="x")
    high = 2.0**1010
    for tick, value in enumerate([-high, 0.0, high] * 7 + [high] * horizon):
        model.observe(timestamp=tick, observations={"x": value})
    knot = model.error(delta_t=horizon)["x"]
    assert knot is not None and knot.uncertainty > 0.0
    offset = math.ulp(0.0)
    expected = float(Fraction(offset) * Fraction(knot.uncertainty) / horizon)
    with np.errstate(all="raise"):
        near = model.error(delta_t=offset)["x"]
        assert near is not None and near.uncertainty == expected > 0.0
        assert model.rollout().uncertainty(t=offset, epistemic=False)["x"] == expected


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("cls", [EnsembleForecaster, CoupledForecaster])
def test_horizon_count_checked_before_materialization(
    backend: str, cls: type[EnsembleForecaster] | type[CoupledForecaster]
) -> None:
    for count in (sys.maxsize, sys.maxsize + 1):
        with pytest.raises(ValueError, match="horizons"):
            cls(capacity=1, horizons=range(1, count + 1), backend=backend)


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("cls", [EnsembleForecaster, CoupledForecaster])
def test_scalar_timestamps_preserve_precision_and_allow_retry(
    backend: str, cls: type[EnsembleForecaster] | type[CoupledForecaster]
) -> None:
    fractional = np.nextafter(np.longdouble("1"), np.longdouble("2"))
    invalid = (
        np.float16("0.5"),
        np.float16("nan"),
        np.float16("inf"),
        fractional,
        np.uint64(_INT64_MAX + 1),
        _INT64_MIN - 1,
    )
    # Some platforms represent all signed 64-bit integers in long double.
    largest = np.longdouble(_INT64_MAX)
    for strict in (True, False):
        with np.errstate(all="raise" if strict else "ignore"):
            policy = np.geterr()
            for start in (np.float16("-1"), np.int64(_INT64_MIN), np.uint64(_INT64_MAX), largest):
                model = cls(capacity=1, horizons=(1,), backend=backend)
                model.register(name="x", role="control")
                base = model.base if isinstance(model, CoupledForecaster) else model
                for bad in invalid:
                    with pytest.raises(ValueError):
                        model.observe(timestamp=cast(int, bad), observations={"x": 1.0})
                    assert base.timestamp is None and base.count == base.state.packets[0] == 0
                if int(start) > _INT64_MAX:
                    with pytest.raises(ValueError):
                        model.observe(timestamp=cast(int, start), observations={"x": 1.0})
                    assert base.count == 0
                    continue
                model.observe(timestamp=cast(int, start), observations={"x": 1.0})
                assert base.timestamp == int(start) and base.count == 1
                with pytest.raises(ValueError):
                    model.observe(timestamp=cast(int, start), observations={"x": 2.0})
                assert base.count == base.state.packets[0] == 1
                if int(start) < _INT64_MAX:
                    model.observe(timestamp=int(start) + 1, observations={"x": 2.0})
                    assert base.count == 2
            assert np.geterr() == policy


@pytest.mark.integration
@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("cls", [EnsembleForecaster, CoupledForecaster])
def test_extreme_initial_scale_is_stable_with_strict_underflow(
    backend: str, cls: type[EnsembleForecaster] | type[CoupledForecaster], tmp_path: Path
) -> None:
    path = tmp_path / "first.npz"
    with np.errstate(all="raise"):
        for first in (0.0, -5e-324, 1e-307, -float(np.finfo(float).max)):
            model = cls(capacity=1, width=25, horizons=(1,), backend=backend)
            model.register(name="x", role="control")
            model.observe(timestamp=0, observations={"x": first})
            model.observe(timestamp=1, observations={})
            model.save(path=path)
            restored = cls.load(path=path, backend=backend)
            assert restored.predict(delta_t=1) == model.predict(delta_t=1)
            restored.observe(timestamp=2, observations={"x": first})
            assert restored.predict(delta_t=0) == {"x": first}


@pytest.mark.integration
@pytest.mark.parametrize("backend", _BACKENDS)
def test_subnormal_sensor_resolution_survives_restore(backend: str, tmp_path: Path) -> None:
    model = CoupledForecaster(
        capacity=1, width=25, horizons=(1,), backend=backend, observation_guard=True
    )
    model.register(name="x")
    path = tmp_path / "guard.npz"
    with np.errstate(all="raise"):
        for tick in range(136):
            model.observe(timestamp=tick, observations={"x": (tick // 3 % 6) * 1e-310})
        model.observe(timestamp=136, observations={})
        model.save(path=path)
    with np.load(file=path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    grid = arrays.pop("cpl_observation_guard")
    assert 0.0 < grid[0, 0] < np.finfo(np.float64).tiny
    # The missing final report leaves room for a hold, but the offset
    # cannot reach one quarter of the learned grid spacing.
    bad = tmp_path / "offset.npz"
    grid[0, 1] = 0.0
    grid[0, 2] = grid[0, 0]
    np.savez(file=bad, cpl_observation_guard=grid, **arrays)
    for strict in (True, False):
        with np.errstate(all="raise", under="raise" if strict else "ignore"):
            policy = np.geterr()
            with pytest.raises(ValueError, match="observation guard"):
                CoupledForecaster.load(path=bad, backend=backend)
            restored = CoupledForecaster.load(path=path, backend=backend)
            assert restored.predict(delta_t=1) == model.predict(delta_t=1)
            restored.observe(timestamp=137, observations={"x": 2e-310})
            assert restored.base.count == 138
            assert np.geterr() == policy


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("initial", [0.0, 1e308, -1e308])
def test_affine_map_matches_one_step_with_wide_controls(backend: str, initial: float) -> None:
    model = CoupledForecaster(capacity=2, width=25, horizons=(1,), backend=backend)
    model.register(name="x")
    model.register(name="u", role="control")
    for tick in range(72):
        model.observe(timestamp=tick, observations={"x": 1.0, "u": initial})
    for value in (0.0, 1e308, -1e308):
        hold = {"u": value}
        expected = model.rollout(hold=hold).at(t=1)["x"]
        assert expected == 1.0
        for policy in ("raise", "ignore"):
            with np.errstate(all=policy):
                dynamics = model.linearize(hold=hold)
                for a in (dynamics.A, dynamics.B, dynamics.c):
                    assert np.all(np.isfinite(a))
                actual = dynamics.A @ dynamics.x0 + dynamics.B @ dynamics.u0 + dynamics.c
                assert actual[0] == pytest.approx(expected)


@pytest.mark.parametrize("backend", _BACKENDS)
def test_affine_map_preserves_large_asinh_gradient_or_rejects_overflow(backend: str) -> None:
    model = CoupledForecaster(capacity=2, width=25, horizons=(1,), backend=backend)
    model.register(name="x")
    model.register(name="u", role="control")
    for tick in range(72):
        model.observe(timestamp=tick, observations={"x": 1e308, "u": 0.0})
    # Isolate a small known gain on both the level and the ten-step lag.
    x, u = model.registry["x"], model.registry["u"]
    weights = model.fusion.rate_weights[x]
    weights[1 + u] = 1e-6
    weights[1 + len(model.registry) + u] = 2e-6
    value = 1e200
    hold = {"u": value}
    with np.errstate(all="raise"):
        dynamics = model.linearize(hold=hold)
        expected = model.rollout(hold=hold).at(t=1)["x"]
        assert expected is not None
        # At this magnitude the derivatives of the two features round to
        # 3 / value and 1 / value. Squaring the normalized input would overflow.
        gain = float(model.base.state.scale[x]) * 5e-6 / value
        assert dynamics.B[0, 0] == pytest.approx(gain, rel=1e-12)
        actual = dynamics.A @ dynamics.x0 + dynamics.B @ dynamics.u0 + dynamics.c
        assert actual[0] == pytest.approx(expected)
    weights[1 + u] = 50.0
    for policy in ("raise", "ignore"):
        with np.errstate(all=policy), pytest.raises(ValueError, match="linearization"):
            model.linearize(hold={"u": 0.0})


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("scale", [5e-324, 1e-307, 1e-155])
def test_tiny_rollouts_and_linearization_preserve_caller_policy(backend: str, scale: float) -> None:
    model = CoupledForecaster(capacity=2, width=25, horizons=(1,), backend=backend)
    model.register(name="x")
    model.register(name="u", kind="binary", role="control")
    for tick in range(180):
        model.observe(
            timestamp=tick, observations={"x": (tick // 3 % 7) * scale, "u": float(tick % 2)}
        )

    def simulate() -> tuple[object, ...]:
        cursor = model.rollout()
        dynamics = model.linearize(hold={"u": 1.0})
        return (
            cursor.at(t=3),
            cursor.uncertainty(t=3),
            cursor.epistemic_uncertainty(t=2.5),
            model.predict_from(hold={"u": [1.0, 0.0, 1.0]}, at=[1, 2, 3], response=True),
            model.time_to(hold={}, name="x", level=-1.0, response=True, max_steps=3),
            dynamics.A,
            dynamics.B,
            dynamics.c,
            dynamics.impulse_response(steps=3),
            dynamics.step_response(steps=3),
            *model.rollout().batch(
                hold_mask=np.array([False, True]), hold_traj=np.zeros((2, 3, 2))
            ),
        )

    with np.errstate(all="raise", under="ignore"):
        expected = simulate()
    with np.errstate(all="raise"):
        policy = np.geterr()
        for actual, reference in zip(simulate(), expected, strict=True):
            np.testing.assert_equal(actual, reference)
        assert np.geterr() == policy

        def hold(_step: int) -> float:
            assert np.geterr() == policy
            tiny = 1e-300
            return float(np.multiply(tiny, tiny))

        with pytest.raises(FloatingPointError, match="underflow"):
            model.rollout(hold={"u": hold}).at(t=1)
        assert np.geterr() == policy
