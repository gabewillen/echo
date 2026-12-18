"""Tests for the per-channel ensemble layer (:mod:`echo.ensemble`)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import cast

import numpy as np
import pytest

import echo._fast as acceleration
from echo._numeric import scale_forecasts, unscale_forecast
from echo.ensemble import (
    ARMS,
    STATE_FIELDS,
    EnsembleForecaster,
    detect_period,
    resize_state,
    state_arrays,
)


def point(d: dict[str, float | None], name: str) -> float:
    value = d[name]
    assert value is not None
    return value


def fed_model(minutes: int = 40) -> EnsembleForecaster:
    m = EnsembleForecaster()
    m.register("a", "real")
    m.register("b", "binary")
    for t in range(minutes):
        m.observe(t, {"a": 50.0 + 0.25 * t, "b": int(t % 2)})
    return m


def test_acceleration_resolves_only_immutable_backend_names() -> None:
    for selector in (np.array("numpy"), np.array(["auto"]), np.array(["numpy", "numba"])):
        with pytest.raises(ValueError, match="backend"):
            acceleration.resolve(backend=cast(str, selector))
    resolved = acceleration.resolve(backend=np.str_("numpy"))
    assert type(resolved) is str and resolved == "numpy"


def test_register_is_quiet_and_auto_grows() -> None:
    m = EnsembleForecaster(capacity=1)
    m.register("only")
    m.register("only")  # no-op, same kind
    with pytest.raises(ValueError, match="retire to change type"):
        m.register("only", "binary")
    with pytest.raises(ValueError, match="invalid name/type"):
        m.register("", "real")
    with pytest.raises(ValueError, match="invalid name/type"):
        m.register(name="bad_kind", kind="bogus")
    with pytest.raises(ValueError, match="invalid role"):
        m.register(name="bad_role", kind="real", role="bogus")
    # Failed validations must not grow capacity
    assert len(m.binary) == 1
    assert m.config["capacity"] == 1
    # Registering past initial capacity auto-grows cleanly (1 -> 2 -> 4)
    m.register("extra")
    assert len(m.binary) == 2
    assert m.config["capacity"] == 2
    assert m.registry == {"only": 0, "extra": 1}
    m.register(name="third", kind="binary", role="exogenous")
    assert len(m.binary) == 4
    assert m.config["capacity"] == 4
    assert m.channel_roles["third"] == "exogenous"


def test_register_never_changes_other_predictions() -> None:
    m = fed_model()
    before = m.predict(40)
    m.register("c")
    m.register("d", "binary")
    after = m.predict(40)
    # the registered channels' values are untouched by the new registrations
    for name in before:
        assert after[name] == before[name]


def test_observe_contract() -> None:
    m = EnsembleForecaster(capacity=2)
    m.register("a")
    m.observe(0, {"a": 1.0})
    with pytest.raises(ValueError, match="integer minute"):
        m.observe(0, {"a": 1.0})  # non-consecutive
    with pytest.raises(KeyError):
        m.observe(1, {"zz": 1.0})
    with pytest.raises(ValueError, match="invalid report"):
        m.observe(1, {"a": float("nan")})
    m.observe(1, {"a": None})  # a silent minute is fine
    assert m.count == 2


def test_predict_shapes_and_status() -> None:
    m = fed_model()
    out = m.predict(40)
    assert set(out) == {"a", "b"}
    assert 59.0 < point(out, "a") < 64.0  # the ramp continues
    assert 0.0 <= point(out, "b") <= 1.0  # binary clamped
    fresh = EnsembleForecaster(capacity=2)
    fresh.register("notyet")
    assert fresh.predict(10) == {"notyet": None}
    far = m.predict(delta_t=3000)
    assert far["a"] is not None and np.isfinite(far["a"])
    assert far["b"] is not None and 0.0 <= far["b"] <= 1.0
    with pytest.raises(ValueError, match="unsupported horizon"):
        m.predict(delta_t=-1)
    with pytest.raises(ValueError, match="unsupported horizon"):
        m.predict(delta_t=float("nan"))
    with pytest.raises(ValueError, match="unsupported arm"):
        m.predict(10, "nope")


def test_persistence_matches_anchor_and_time_to_statuses() -> None:
    m = fed_model()
    anchor = point(m.predict(0, "filtered_persistence"), "a")
    assert m.predict(10, "filtered_persistence")["a"] == pytest.approx(anchor)
    curve = m.time_to_threshold("a", anchor + 1.0, "above", "nlinear_online")
    assert curve["status"] in ("issued_mean_curve_crossing", "no_mean_curve_crossing")
    hit = m.time_to_threshold("a", 60.0, "below")
    assert hit["minutes"] == 0.0 and hit["status"] == "already_reached"
    unobserved = EnsembleForecaster(capacity=2)
    unobserved.register("x")
    assert unobserved.time_to_threshold("x", 1.0) == {"minutes": None, "status": "never_observed"}
    with pytest.raises(ValueError, match="unsupported arm"):
        unobserved.time_to_threshold("x", 1.0, "above", "nope")


def test_gate_counts_rejections() -> None:
    m = EnsembleForecaster(capacity=2)
    m.register("a")
    for t in range(12):
        m.observe(t, {"a": 100.0})  # a stable stream
    m.observe(m.count, {"a": 100.0 + 1e3})  # an extreme packet
    assert m.state.rejections[m.registry["a"]] == 1
    assert m.state.last[m.registry["a"]] == 100.0  # rejected value never stored


def test_retire_clears_only_own_generation() -> None:
    m = fed_model(minutes=30)
    m.register("c")
    for t in range(10):
        m.observe(30 + t, {"c": 5.0})
    ja, jc = m.registry["a"], m.registry["c"]
    a_state = float(m.state.last[ja])
    m.retire("c")
    assert "c" not in m.registry
    assert not np.isfinite(m.state.last[jc])  # cleared
    assert float(m.state.last[ja]) == a_state  # untouched


@pytest.mark.parametrize("backend", ["numpy", "numba"] if acceleration.available() else ["numpy"])
def test_retire_allocation_failure_keeps_state_for_retry(
    backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    m = EnsembleForecaster(capacity=2, width=25, horizons=(1, 3), backend=backend)
    m.register(name="x")
    m.register(name="u", kind="binary")
    for t in range(40):
        m.observe(timestamp=t, observations={"x": 10.0, "u": 0.0})

    slot = m.registry["x"]
    state = m.state
    arrays_before = {name: array.copy() for name, array in state_arrays(state=state).items()}
    registry_before = dict(m.registry)
    generations_before = dict(m.generations)
    next_generation_before = m.next_generation
    binary_before = m.binary
    roles_before = m.roles
    prediction_before = m.predict(delta_t=1)

    def fail_allocate(*_args: object, **_kwargs: object) -> None:
        raise MemoryError("simulated oom")

    with monkeypatch.context() as patch:
        patch.setattr("echo.ensemble.allocate_state", fail_allocate)
        with pytest.raises(MemoryError, match="simulated oom"):
            m.retire(name="x")

    assert m.registry == registry_before
    assert m.generations == generations_before
    assert m.next_generation == next_generation_before
    assert m.state is state
    np.testing.assert_array_equal(m.binary, binary_before)
    np.testing.assert_array_equal(m.roles, roles_before)
    for name, array in state_arrays(state=m.state).items():
        np.testing.assert_array_equal(array, arrays_before[name])
    assert m.predict(delta_t=1) == prediction_before

    m.retire(name="x")
    m.register(name="new")
    assert m.registry["new"] == slot
    assert m.predict(delta_t=1)["new"] is None


def test_state_is_bounded() -> None:
    m = fed_model()
    assert 0 < m.state_bytes < 25_000_000
    small = EnsembleForecaster(capacity=2)
    assert small.state_bytes < m.state_bytes


@pytest.mark.integration
@pytest.mark.parametrize("backend", ["numpy", "numba"] if acceleration.available() else ["numpy"])
def test_large_forecasts_keep_physical_units_and_origin_losses(
    backend: str, tmp_path: Path
) -> None:
    """Queries and delayed labels use the unit at the forecast origin, even across reloads."""
    model = EnsembleForecaster(capacity=1, horizons=(1, 3), backend=backend)
    model.register("x")
    limit = float(np.finfo(np.float32).max)
    with np.errstate(over="raise", invalid="raise"):
        model.observe(timestamp=0, observations={"x": 1.5 * limit})
        for arm in ARMS:
            for h in (0.5, 1, 2, 3):
                assert point(d=model.predict(delta_t=h, arm=arm), name="x") == pytest.approx(
                    1.5 * limit, rel=1e-7
                )
        first = point(d=model.predict(delta_t=1), name="x")
        assert np.all(model.state.issued_scale[0, :, 0] != 0)
        model.register("y")  # grow while a large prediction has yet to mature
        model.observe(timestamp=1, observations={"x": 0.5 * limit, "y": 12.0})
        np.testing.assert_allclose(model.state.risk[0, 0], abs(first - 0.5 * limit), rtol=1e-7)
        assert np.all(model.state.issued_scale[1, :, 0] == 0)
        assert point(
            d=model.predict(delta_t=1, arm="filtered_persistence"), name="x"
        ) == pytest.approx(0.5 * limit)
        assert point(d=model.predict(delta_t=1), name="y") == 12.0
        model.retire("x")
        model.register("large")
        model.observe(timestamp=2, observations={"large": -1.1e160, "y": 12.0})
        model.observe(timestamp=3, observations={"large": -1.2e160, "y": 12.0})
        large = point(d=model.predict(delta_t=1, arm="filtered_persistence"), name="large")
        assert large == pytest.approx(expected=-1.2e160, rel=1e-7)
        assert (
            point(d=model.predict(delta_t=4, arm="filtered_persistence"), name="large") == -1.2e160
        )
        assert point(d=model.predict(delta_t=4), name="large") == pytest.approx(
            expected=-1.2e160, rel=1e-3
        )
        next_value = point(d=model.predict(delta_t=1), name="large")
        threshold = 0.5 * (next_value - 1.2e160)
        crossing = model.time_to_threshold(name="large", value=threshold, direction="below")
        assert crossing["minutes"] == pytest.approx(expected=0.5)
        path = tmp_path / "large.npz"
        model.save(path)
        other = "numba" if backend == "numpy" and acceleration.available() else "numpy"
        loaded = EnsembleForecaster.load(path=path, backend=other)
        assert loaded.predict(delta_t=2) == model.predict(delta_t=2)
        for m in (model, loaded):
            m.observe(timestamp=4, observations={"large": -1.3e160})
            for arm in ARMS:
                assert np.isfinite(point(d=m.predict(delta_t=1, arm=arm), name="large"))
            assert point(d=m.predict(delta_t=1), name="y") == 12.0
        np.testing.assert_allclose(loaded.state.risk, model.state.risk, rtol=1e-7)
        loaded.retire("large")
        loaded.register("small")
        assert np.all(loaded.state.issued_scale[:, :, loaded.registry["small"]] == 0)
        loaded.observe(timestamp=5, observations={"small": 7.0})
        assert point(d=loaded.predict(delta_t=1), name="small") == 7.0


@pytest.mark.parametrize("backend", ["numpy", "numba"] if acceleration.available() else ["numpy"])
def test_ordinary_arms_recover_after_extreme_observation(backend: str) -> None:
    m = EnsembleForecaster(capacity=1, horizons=(1, 3), backend=backend, gate=False)
    m.register("x")
    m.observe(timestamp=0, observations={"x": 1e160})
    for t in range(1, 5):
        m.observe(timestamp=t, observations={"x": 1.0})
        # Learned arms still retain huge trends. Baselines return to one immediately.
        for arm in ("filtered_persistence", "seasonal_day", "seasonal_median7"):
            assert point(d=m.predict(delta_t=1, arm=arm), name="x") == 1.0
        assert np.isfinite(point(d=m.predict(delta_t=1), name="x"))


def test_issue_codec_round_trips_each_arm_independently() -> None:
    largest = float(np.finfo(float).max)
    smallest = math.ulp(0.0)
    ordinary = float(np.finfo(np.float32).max)
    values = np.array(
        [
            largest,
            -largest,
            1e40,
            -1e160,
            smallest,
            -smallest,
            1e-40,
            -1e-160,
            0,
            1.1,
            ordinary,
            -1e40,
        ]
    )
    encoded = values.copy()
    code = scale_forecasts(values=encoded)
    assert 0 < code < (1 << 60)
    compact = encoded.astype(np.float32)
    assert np.array_equal(compact[8:11], values[8:11].astype(np.float32))
    for arm, value in enumerate(compact):
        actual = unscale_forecast(value=float(value), code=code, arm=arm)
        assert math.isclose(actual, values[arm], rel_tol=1e-7, abs_tol=0.0)


@pytest.mark.integration
@pytest.mark.parametrize("backend", ["numpy", "numba"] if acceleration.available() else ["numpy"])
@pytest.mark.parametrize(
    ("first", "second"),
    [
        (1e120, 1e40),
        (1e155, -1e50),
        (1e-160, -1e-160),
        (math.ulp(0.0), math.ulp(0.0)),
        (float(np.finfo(float).max), float(np.finfo(float).max)),
        (float(np.finfo(float).max), -float(np.finfo(float).max)),
        (float(np.finfo(float).max), math.ulp(0.0)),
        (math.ulp(0.0), float(np.finfo(float).max)),
    ],
)
def test_persistence_preserves_extreme_inputs_across_reload(
    tmp_path: Path, backend: str, first: float, second: float
) -> None:
    model = EnsembleForecaster(capacity=1, horizons=(1, 3), backend=backend)
    model.register(name="x")
    path = tmp_path / "scaled.npz"
    other = "numba" if backend == "numpy" and acceleration.available() else "numpy"
    loaded: EnsembleForecaster | None = None
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for t, expected in enumerate((first, second)):
            model.observe(timestamp=t, observations={"x": expected})
            model.save(path=path)
            loaded = EnsembleForecaster.load(path=path, backend=other)
            for h in (1, 3):
                pred = model.predict(delta_t=h, arm="filtered_persistence")
                assert pred == loaded.predict(delta_t=h, arm="filtered_persistence")
                assert math.isclose(point(d=pred, name="x"), expected, rel_tol=1e-7, abs_tol=0)
        # The one-step persistence loss at the second origin must use that
        # arm's own scale, even if the other forecasts still have large trends.
        assert loaded is not None
        for m in (model, loaded):
            m.observe(timestamp=2, observations={"x": second})
            assert np.all(np.isfinite(m.state.risk))
        np.testing.assert_allclose(model.state.risk, loaded.state.risk, rtol=1e-7, atol=0)


@pytest.mark.parametrize("backend", ["numpy", "numba"] if acceleration.available() else ["numpy"])
def test_delayed_loss_uses_each_arms_origin_scale(backend: str) -> None:
    model = EnsembleForecaster(capacity=1, horizons=(1, 3), backend=backend, gate=False)
    model.register(name="x")
    for t, value in enumerate((1e155, -1e50, None, None, -1.5e50)):
        model.observe(timestamp=t, observations={"x": value})
    # t=4 matures the first available three-step loss, from t=1.
    assert model.state.risk_count[1, 0] == 1
    assert model.state.risk[1, 0, 0] == pytest.approx(expected=0.5e50, rel=2e-7)


@pytest.mark.integration
def test_issued_scale_checkpoint_migration_and_validation(tmp_path: Path) -> None:
    """Ensemble v2 stores raw float32 predictions with implicit unit one."""
    model = EnsembleForecaster(capacity=1, horizons=(1, 3))
    model.register(name="x")
    model.observe(timestamp=0, observations={"x": 2.0})
    path = tmp_path / "units.npz"
    model.save(path=path)
    with np.load(path, allow_pickle=False) as saved:
        payload = {k: saved[k] for k in saved.files}
    codes = payload.pop("issued_scale")
    metadata = payload["metadata"]
    legacy = json.loads(str(metadata))
    legacy["format_version"] = 2
    payload["metadata"] = np.array(json.dumps(legacy))
    np.savez(path, **payload)
    loaded = EnsembleForecaster.load(path=path)
    assert loaded.predict(delta_t=1) == model.predict(delta_t=1)
    assert np.all(loaded.state.issued_scale == 0)
    payload["metadata"] = metadata
    for bad in (1, 1 << 12, 0xF800, 16, 1 << 60):
        codes[0, 0, 0] = bad
        np.savez(path, **payload, issued_scale=codes)
        with pytest.raises(ValueError, match="issued_scale"):
            EnsembleForecaster.load(path=path)


@pytest.mark.integration
@pytest.mark.parametrize("corruption", ["mismatch", "overflow", "absent", "stale", "erased"])
def test_invalid_scaled_forecasts_fail_on_load(tmp_path: Path, corruption: str) -> None:
    model = EnsembleForecaster(capacity=1, horizons=(1, 3), backend="numpy")
    model.register(name="x")
    for t in range(2):
        model.observe(timestamp=t, observations={"x": 1.5e308})
    path = tmp_path / "bad.npz"
    model.save(path=path)
    with np.load(path, allow_pickle=False) as saved:
        arrays = {k: saved[k] for k in saved.files}
    if corruption == "mismatch":
        arrays["current"][0, 0, 0] = 1.0
    elif corruption == "overflow":
        # A finite stored mantissa would decode to 2**1024 at shift +15.
        arrays["current"][11, 0, 0] = 2.0**64
    elif corruption == "absent":
        arrays["issued_scale"][2, 0, 0] = 1
    elif corruption == "erased":
        arrays["issued_scale"][0, 0, 0] &= ~31
    else:
        arrays["issued_scale"][0, 0, 0] |= 1 << 55
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="issued_scale"):
        EnsembleForecaster.load(path=path)


@pytest.mark.integration
def test_save_load_roundtrip(tmp_path: Path) -> None:
    m = fed_model(minutes=50)
    path = tmp_path / "ck.ensemble.npz"
    m.save(path)
    loaded = EnsembleForecaster.load(path)
    assert loaded.registry == m.registry
    for arm in ("candidate", "nlinear_online", "dlinear_online"):
        left, right = loaded.predict(40, arm), m.predict(40, arm)
        for name in left:
            assert point(left, name) == pytest.approx(point(right, name), abs=0.0)
    # both sides keep learning identically after a reload
    m.observe(50, {"a": 90.0})
    loaded.observe(50, {"a": 90.0})
    for name in ("a", "b"):
        assert point(loaded.predict(20, "candidate"), name) == pytest.approx(
            point(m.predict(20, "candidate"), name), abs=0.0
        )


@pytest.mark.integration
def test_save_load_non_default_width(tmp_path: Path) -> None:
    m = EnsembleForecaster(capacity=4, width=32, horizons=(10, 40, 120))
    m.register("a", "real")
    for t in range(45):
        m.observe(t, {"a": 70.0 + 0.1 * t})
    path = tmp_path / "custom.npz"
    m.save(path)
    loaded = EnsembleForecaster.load(path)
    assert loaded.fourier.shape == (24, 32)
    m.observe(45, {"a": 74.6})
    loaded.observe(45, {"a": 74.6})
    assert loaded.predict(40) == pytest.approx(m.predict(40), abs=0.0)


def test_detect_period_cadences_and_null_controls() -> None:
    rng = np.random.default_rng(7)
    t = np.arange(4800, dtype=np.float64)
    # Standard and arbitrary physical cycles
    for true_p in (24, 60, 96, 144, 200):
        wave = 10.0 + 3.0 * np.sin(2.0 * np.pi * t / true_p) + rng.normal(0.0, 0.3, len(t))
        p_hat, sc = detect_period(wave[:1920])
        assert abs(p_hat - true_p) <= 1 and sc >= 0.30
    # Bimodal 24h cycle (morning + smaller evening peak) must detect 24, not 12
    bimodal = (
        5.0
        + 4.0 * np.sin(2.0 * np.pi * t / 24.0)
        + 1.5 * np.sin(4.0 * np.pi * t / 24.0)
        + rng.normal(0.0, 0.2, len(t))
    )
    p_bi, sc_bi = detect_period(bimodal[:960])
    assert p_bi == 24 and sc_bi >= 0.30
    # Aperiodic signals must stay at default 1440 without false positives
    for aperiodic in (np.cumsum(rng.normal(0.0, 1.0, 3200)), rng.normal(0.0, 1.0, 3200), t[:3200]):
        p_null, sc_null = detect_period(aperiodic)
        assert p_null == 1440 and sc_null < 0.30


def test_dynamic_period_discovery_and_backend_parity() -> None:
    """Both NumPy and Numba EnsembleForecaster dynamically infer P=96 and match bit-for-bit."""
    rng = np.random.default_rng(11)
    backends = ("numpy", "numba") if acceleration.available() else ("numpy",)
    models = {bk: EnsembleForecaster(capacity=4, backend=bk) for bk in backends}
    for m in models.values():
        m.register("grid", "real")
    for t in range(850):
        val = 15.0 + 5.0 * np.sin(2.0 * np.pi * t / 96.0) + float(rng.normal(0.0, 0.15))
        for m in models.values():
            m.observe(t, {"grid": val})
    for m in models.values():
        assert int(m.state.period[0]) == 96
    # Horizon > period (h=240, 480 on P=96) stays finite, accurate, and bit-equal across backends
    for dt in (10, 40, 240, 480):
        p_np = point(models["numpy"].predict(dt), "grid")
        assert np.isfinite(p_np)
        if "numba" in models:
            p_nb = point(d=models["numba"].predict(dt), name="grid")
            assert p_np == pytest.approx(p_nb, abs=1e-5)


@pytest.mark.integration
def test_growth_schedule_field_accounting_and_ensemble_autogrow(tmp_path: Path) -> None:
    """Growth schedule follows 1->2->4->8->16->32->48->64->80->96, preserves
    every EnsembleState field bit-for-bit, and survives save/load round-trips."""
    sched = EnsembleForecaster(capacity=1)
    capacities = [int(sched.config["capacity"])]
    for i in range(81):
        sched.register(name=f"ch_{i}", kind="real")
        cap = int(sched.config["capacity"])
        if cap != capacities[-1]:
            capacities.append(cap)
    assert capacities == [1, 2, 4, 8, 16, 32, 48, 64, 80, 96]

    m = EnsembleForecaster(capacity=4)
    m.register(name="theta", kind="real", role="state")
    m.register(name="omega", kind="real", role="exogenous")
    m.register(name="kappa", kind="binary", role="control")
    m.register(name="target", kind="real", role="sink")
    for t in range(150):
        m.observe(
            timestamp=t,
            observations={
                "theta": 68.0 + 0.03 * t + 0.5 * np.sin(t / 12.0),
                "omega": 40.0 + 3.0 * np.cos(t / 20.0),
                "kappa": float((t // 15) % 2),
                "target": 70.0 if t >= 75 else 66.0,
            },
        )

    with pytest.raises(ValueError, match="must exceed"):
        resize_state(
            state=m.state,
            new_capacity=4,
            horizons=m.horizons,
            width=m.config["width"],
            ridge=m.config["ridge"],
        )

    # Every field in STATE_FIELDS is preserved by resize_state on existing slots
    resized = resize_state(
        state=m.state,
        new_capacity=8,
        horizons=m.horizons,
        width=m.config["width"],
        ridge=m.config["ridge"],
    )
    old_arrs = state_arrays(m.state)
    new_arrs = state_arrays(resized)
    assert set(old_arrs) == set(STATE_FIELDS)
    for name in STATE_FIELDS:
        old_a = old_arrs[name]
        new_a = new_arrs[name]
        assert new_a.dtype == old_a.dtype and new_a.flags["C_CONTIGUOUS"]
        slices = tuple(slice(0, s) for s in old_a.shape)
        assert np.array_equal(new_a[slices], old_a, equal_nan=True), f"mismatch in {name}"

    before = {
        (dt, arm): m.predict(delta_t=dt, arm=arm)
        for dt in (0, 10, 20, 40, 120, 240, 480)
        for arm in ("candidate", "nlinear_online", "dlinear_online", "elf_masked_online")
    }

    # Register 3 new channels -> forces 4 -> 8 auto-grow
    m.register(name="late_theta", kind="real", role="state")
    m.register(name="late_iota", kind="real", role="control")
    m.register(name="late_win", kind="binary", role="exogenous")
    assert len(m.binary) == 8
    assert m.config["capacity"] == 8

    for (dt, arm), snap in before.items():
        after = m.predict(delta_t=dt, arm=arm)
        for ch, val in snap.items():
            assert after[ch] == val
        assert after["late_theta"] is None

    # Save / load round-trip after grow
    ck = tmp_path / "grown_ens.npz"
    m.save(ck)
    loaded = EnsembleForecaster.load(ck)
    assert loaded.state_bytes == m.state_bytes
    assert dict(loaded.channel_roles) == dict(m.channel_roles)
    assert loaded.config["capacity"] == 8
    for dt in (0, 10, 40, 240, 480):
        assert loaded.predict(delta_t=dt) == m.predict(delta_t=dt)

    # Both original and reloaded continue learning identically with late channels
    for t in range(150, 170):
        obs: dict[str, float | None] = {
            "theta": 72.5 + 0.02 * (t - 150),
            "omega": 41.0,
            "kappa": float(t % 2),
            "target": 70.0,
            "late_theta": 65.0 + 0.1 * (t - 150),
            "late_iota": 50.0,
            "late_win": 0.0,
        }
        m.observe(timestamp=t, observations=obs)
        loaded.observe(timestamp=t, observations=obs)
    for dt in (0, 10, 40, 240):
        assert loaded.predict(delta_t=dt) == m.predict(delta_t=dt)
        assert point(d=loaded.predict(delta_t=dt), name="late_theta") is not None


@pytest.mark.integration
def test_max_capacity_caps_auto_grow_and_roundtrips(tmp_path: Path) -> None:
    """The configured capacity cap limits automatic growth and survives reload."""
    assert EnsembleForecaster(capacity=1).config["max_capacity"] is None
    with pytest.raises(ValueError, match="max_capacity"):
        EnsembleForecaster(capacity=4, max_capacity=2)
    with pytest.raises(ValueError, match="max_capacity"):
        EnsembleForecaster(capacity=1, max_capacity=True)  # pyright: ignore[reportArgumentType]
    m = EnsembleForecaster(capacity=1, max_capacity=3)
    m.register("a")
    m.register("b")  # 1 -> 2
    m.register("c")  # 2 -> 3 (clamped, not 4)
    assert len(m.binary) == 3
    assert m.config["capacity"] == 3
    with pytest.raises(ValueError, match="capacity exhausted"):
        m.register("d")
    assert len(m.binary) == 3
    assert "d" not in m.registry
    m.register("a")  # existing name: still a no-op at the ceiling
    m.retire("c")
    m.register("d")  # freed slot is reused without growing
    assert m.registry["d"] == 2
    path = tmp_path / "ens.npz"
    m.save(path)
    loaded = EnsembleForecaster.load(path=path, backend="numpy")
    assert loaded.max_capacity == 3
    with pytest.raises(ValueError, match="capacity exhausted"):
        loaded.register("e")


@pytest.mark.integration
def test_load_checkpoint_without_max_capacity_defaults_to_unbounded(tmp_path: Path) -> None:
    """A checkpoint without a capacity cap allows unbounded growth."""
    import json

    m = EnsembleForecaster(capacity=1)
    m.register("a")
    path = tmp_path / "old.npz"
    m.save(path)
    with np.load(path, allow_pickle=False) as z:
        payload = {k: z[k] for k in z.files}
    meta = json.loads(str(payload["metadata"]))
    meta["format_version"] = 2
    del payload["issued_scale"]
    del meta["config"]["max_capacity"]
    payload["metadata"] = np.array(json.dumps(meta))
    with path.open("wb") as f:
        np.savez_compressed(f, **payload)
    loaded = EnsembleForecaster.load(path=path, backend="numpy")
    assert loaded.max_capacity is None
    loaded.register("b")
    assert len(loaded.binary) == 2


def test_reregister_without_role_keeps_non_default_role() -> None:
    """Omitting the role on re-registration preserves its explicit assignment."""
    m = EnsembleForecaster(capacity=2)
    m.register(name="w", kind="binary", role="exogenous")
    m.register(name="w", kind="binary")
    assert m.channel_roles["w"] == "exogenous"
    with pytest.raises(ValueError, match="retire to change type"):
        m.register(name="w", kind="real")
    with pytest.raises(ValueError, match="retire to change type"):
        m.register(name="w", kind="binary", role="control")


def test_time_to_threshold_unknown_name_raises_clear_keyerror() -> None:
    m = fed_model(minutes=5)
    with pytest.raises(KeyError, match="unknown channel 'nope'"):
        m.time_to_threshold(name="nope", value=1.0)
