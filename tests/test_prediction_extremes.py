"""Forecast knots, continuations and crossings near the float64 limits."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from echo import CoupledForecaster, EnsembleForecaster
from echo import _fast as acceleration
from echo.ensemble import ARMS, extrapolate_prediction
from echo.fusion import first_passage

pytestmark = pytest.mark.filterwarnings("error::RuntimeWarning")
_BACKENDS = ["numpy", "numba"] if acceleration.available() else ["numpy"]
_MAX = float(np.finfo(float).max)


@pytest.mark.integration
@pytest.mark.parametrize("backend", _BACKENDS)
def test_exact_knot_recovers_small_value_after_large_forecast(backend: str, tmp_path: Path) -> None:
    model = EnsembleForecaster(capacity=1, horizons=(1, 3), backend=backend)
    model.register(name="x")
    model.observe(timestamp=0, observations={"x": 1e60})
    model.observe(timestamp=1, observations={"x": 1.0})
    path = tmp_path / "mixed.npz"
    model.save(path=path)
    for m in (model, EnsembleForecaster.load(path=path, backend=backend)):
        for arm in ("candidate", "nlinear_online", "seasonal_residual_adaptive"):
            first = m.predict(delta_t=1, arm=arm)["x"]
            assert first is not None and first < -1e58
            assert m.predict(delta_t=3, arm=arm)["x"] == 1.0


@pytest.mark.integration
@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("value", [1e308, -1e308, _MAX, -_MAX])
def test_constant_extremes_remain_finite_across_reload(
    backend: str, value: float, tmp_path: Path
) -> None:
    model = CoupledForecaster(capacity=1, horizons=(1, 2), backend=backend)
    model.register(name="x")
    for t in range(26):
        model.observe(timestamp=t, observations={"x": value})
    path = tmp_path / "warm.npz"
    model.save(path=path)
    restored = CoupledForecaster.load(path=path, backend=backend)
    for h in (0.5, 1.0, 1.5, 2.0, 2.01, 3.0, 90.0, 1800.0, 1e9):
        for arm in ARMS:
            forecast = model.base.predict(delta_t=h, arm=arm)["x"]
            assert forecast is not None and math.isfinite(forecast)
            assert forecast == pytest.approx(value, rel=1e-7)
            assert restored.base.predict(delta_t=h, arm=arm)["x"] == forecast
        for arm in ("base", "coupled"):
            forecast = model.predict(delta_t=h, arm=arm)["x"]
            assert forecast is not None and math.isfinite(forecast)
            assert forecast == pytest.approx(value, rel=1e-7)
            assert restored.predict(delta_t=h, arm=arm)["x"] == forecast


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_threshold_uses_decoded_endpoint_differences(backend: str, sign: float) -> None:
    model = EnsembleForecaster(capacity=1, horizons=(1, 3), gate=False, backend=backend)
    model.register(name="x")
    start = sign * 1.4e308
    for t, value in enumerate((start, -start, start)):
        model.observe(timestamp=t, observations={"x": value})
    arm = "nlinear_online"
    end = model.predict(delta_t=1, arm=arm)["x"]
    assert end is not None and sign * end < -1e308
    assert model.predict(delta_t=0.5, arm=arm)["x"] == 0.5 * (start + end)
    for level in (0.0, end / 2, end):
        eta = model.time_to_threshold(
            name="x", value=level, direction="below" if sign > 0 else "above", arm=arm
        )
        assert eta["minutes"] == pytest.approx((level / start - 1) / (end / start - 1))


@pytest.mark.integration
@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("start", [1e308, -1e308, _MAX, -_MAX])
@pytest.mark.parametrize("warmup", [20, 100])
def test_sustained_sign_change_keeps_the_coupled_fit_finite(
    backend: str, start: float, warmup: int, tmp_path: Path
) -> None:
    model = CoupledForecaster(capacity=1, horizons=(1, 3), backend=backend)
    model.register(name="x")
    for t in range(warmup + 16):
        model.observe(timestamp=t, observations={"x": start if t < warmup else -start})
    assert model.predict(delta_t=0)["x"] == -start
    for field in (
        model.extra.gate_mae,
        model.extra.risk,
        model.extra.reference_scale,
        model.extra.precision,
        model.extra.weights,
        model.extra.ewma_fast,
        model.extra.ewma_slow,
        model.extra.contexts,
        model.extra.bounds,
        model.fusion.rate_precision,
    ):
        assert np.all(np.isfinite(field))
    path = tmp_path / "change.npz"
    model.save(path=path)
    other = "numba" if backend == "numpy" and acceleration.available() else "numpy"
    restored = CoupledForecaster.load(path=path, backend=other)
    for h in (1, 1.5, 3, 4, 24, 1000):
        forecast = model.predict(delta_t=h)["x"]
        assert forecast is not None and math.isfinite(forecast)
        assert restored.predict(delta_t=h)["x"] == forecast
    for m in (model, restored):
        cursor = m.rollout()
        batch, _ = cursor.batch(hold_mask=np.array([False]), hold_traj=np.zeros((1, 3, 1)))
        for t in (1, 2, 3):
            forecast = cursor.at(t=t)["x"]
            assert forecast is not None and math.isfinite(forecast)
            assert forecast == pytest.approx(batch[0, t, 0], rel=1e-7)
        assert m.rollout(hold={"x": [start, -start]}).at(t=1.5)["x"] == 0.0


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("start", [1.0, -1.0, 1e308, -1e308, _MAX, -_MAX])
def test_held_interpolation_and_first_passage_agree(backend: str, start: float) -> None:
    model = CoupledForecaster(capacity=1, horizons=(1, 3), backend=backend)
    model.register(name="x")
    anchor = math.copysign(1.0, start)
    for t in range(30):
        model.observe(timestamp=t, observations={"x": anchor})
    hold = {"x": [start, -start]}
    cached = model.rollout(hold=hold)
    times = [1.0, 1.5, 2.0]
    assert cached.sample(times=times)["x"] == [(1.0, start), (1.5, 0.0), (2.0, -start)]
    assert cached.at(t=1.5)["x"] == 0.0
    direction = "below" if start > 0 else "above"
    for level, expected in ((0.0, 1.5), (-start / 2, 1.75), (-start, 2.0)):
        for cursor in (cached, model.rollout(hold=hold)):
            assert (
                cursor.time_to(name="x", level=level, direction=direction, max_steps=2) == expected
            )
        assert (
            first_passage(
                knots_t=np.array([0.0, 1.0, 2.0]),
                knots_y=np.array([anchor, start, -start]),
                level=level,
                direction=direction,
            )
            == expected
        )


@pytest.mark.parametrize("value", [1e308, -1e308])
def test_seasonal_median_interpolation_and_damped_anomaly(value: float) -> None:
    history_size = 4
    constant = extrapolate_prediction(
        history=np.full(shape=(history_size, 1), fill_value=value),
        stamps=np.arange(history_size),
        t_now=3,
        j=0,
        h=2.0,
        h_max=1.0,
        p_max=-value,
        period=2,
        mu_j=value,
        is_binary=False,
    )
    assert constant == pytest.approx(value * (1.0 - 2.0 * math.exp(-0.5)))
    cycles = np.array([[value], [-value]] * 3 + [[value]])
    alternating = extrapolate_prediction(
        history=cycles,
        stamps=np.arange(len(cycles)),
        t_now=6,
        j=0,
        h=2.5,
        h_max=1.0,
        p_max=-value,
        period=2,
        mu_j=0.0,
        is_binary=False,
    )
    assert alternating == 0.0
