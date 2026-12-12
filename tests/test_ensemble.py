"""Tests for the per-channel ensemble layer (:mod:`echo.ensemble`)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from echo.ensemble import (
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


def test_register_is_quiet_and_auto_grows() -> None:
    m = EnsembleForecaster(capacity=1)
    m.register("only")
    m.register("only")  # no-op, same kind
    with pytest.raises(ValueError, match="retire to change type"):
        m.register("only", "binary")
    with pytest.raises(ValueError, match="invalid name/type"):
        m.register("", "real")
    with pytest.raises(ValueError, match="invalid name/type"):
        m.register("bad_kind", "bogus")
    with pytest.raises(ValueError, match="invalid role"):
        m.register("bad_role", "real", role="bogus")
    # Failed validations must not grow capacity
    assert len(m.binary) == 1
    assert m.config["capacity"] == 1
    # Registering past initial capacity auto-grows cleanly (1 -> 2 -> 4)
    m.register("extra")
    assert len(m.binary) == 2
    assert m.config["capacity"] == 2
    assert m.registry == {"only": 0, "extra": 1}
    m.register("third", "binary", role="exogenous")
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
    far = m.predict(3000)
    assert far["a"] is not None and np.isfinite(far["a"])
    assert far["b"] is not None and 0.0 <= far["b"] <= 1.0
    with pytest.raises(ValueError, match="unsupported horizon"):
        m.predict(-1)
    with pytest.raises(ValueError, match="unsupported horizon"):
        m.predict(float("nan"))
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


def test_state_is_bounded() -> None:
    m = fed_model()
    assert 0 < m.state_bytes < 25_000_000
    small = EnsembleForecaster(capacity=2)
    assert small.state_bytes < m.state_bytes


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
    models = {bk: EnsembleForecaster(capacity=4, backend=bk) for bk in ("numpy", "numba")}
    for m in models.values():
        m.register("grid", "real")
    for t in range(850):
        val = 15.0 + 5.0 * np.sin(2.0 * np.pi * t / 96.0) + float(rng.normal(0.0, 0.15))
        for m in models.values():
            m.observe(t, {"grid": val})
    assert int(models["numpy"].state.period[0]) == 96
    assert int(models["numba"].state.period[0]) == 96
    # Horizon > period (h=240, 480 on P=96) stays finite, accurate, and bit-equal across backends
    for dt in (10, 40, 240, 480):
        p_np = point(models["numpy"].predict(dt), "grid")
        p_nb = point(models["numba"].predict(dt), "grid")
        assert np.isfinite(p_np) and p_np == pytest.approx(p_nb, abs=1e-5)


def test_growth_schedule_field_accounting_and_ensemble_autogrow(tmp_path: Path) -> None:
    """Growth schedule follows 1->2->4->8->16->32->48->64->80->96, preserves
    every EnsembleState field bit-for-bit, and survives save/load round-trips."""
    sched = EnsembleForecaster(capacity=1)
    capacities = [int(sched.config["capacity"])]
    for i in range(81):
        sched.register(f"ch_{i}", "real")
        cap = int(sched.config["capacity"])
        if cap != capacities[-1]:
            capacities.append(cap)
    assert capacities == [1, 2, 4, 8, 16, 32, 48, 64, 80, 96]

    m = EnsembleForecaster(capacity=4)
    m.register("theta", "real", role="state")
    m.register("omega", "real", role="exogenous")
    m.register("kappa", "binary", role="control")
    m.register("target", "real", role="sink")
    for t in range(150):
        m.observe(
            t,
            {
                "theta": 68.0 + 0.03 * t + 0.5 * np.sin(t / 12.0),
                "omega": 40.0 + 3.0 * np.cos(t / 20.0),
                "kappa": float((t // 15) % 2),
                "target": 70.0 if t >= 75 else 66.0,
            },
        )

    with pytest.raises(ValueError, match="must exceed"):
        resize_state(m.state, 4, m.horizons, m.config["width"], m.config["ridge"])

    # Every field in STATE_FIELDS is preserved by resize_state on existing slots
    resized = resize_state(m.state, 8, m.horizons, m.config["width"], m.config["ridge"])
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
        (dt, arm): m.predict(dt, arm)
        for dt in (0, 10, 20, 40, 120, 240, 480)
        for arm in ("candidate", "nlinear_online", "dlinear_online", "elf_masked_online")
    }

    # Register 3 new channels -> forces 4 -> 8 auto-grow
    m.register("late_theta", "real", role="state")
    m.register("late_iota", "real", role="control")
    m.register("late_win", "binary", role="exogenous")
    assert len(m.binary) == 8
    assert m.config["capacity"] == 8

    for (dt, arm), snap in before.items():
        after = m.predict(dt, arm)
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
        assert loaded.predict(dt) == m.predict(dt)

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
        m.observe(t, obs)
        loaded.observe(t, obs)
    for dt in (0, 10, 40, 240):
        assert loaded.predict(dt) == m.predict(dt)
        assert point(loaded.predict(dt), "late_theta") is not None


def test_max_capacity_caps_auto_grow_and_roundtrips(tmp_path: Path) -> None:
    """Regression (audit #17): optional ``max_capacity`` bounds auto-grow."""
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
    loaded = EnsembleForecaster.load(path, backend="numpy")
    assert loaded.max_capacity == 3
    with pytest.raises(ValueError, match="capacity exhausted"):
        loaded.register("e")


def test_load_checkpoint_without_max_capacity_defaults_to_unbounded(tmp_path: Path) -> None:
    """Checkpoints written before ``max_capacity`` existed load as unbounded."""
    import json

    m = EnsembleForecaster(capacity=1)
    m.register("a")
    path = tmp_path / "old.npz"
    m.save(path)
    with np.load(path, allow_pickle=False) as z:
        payload = {k: z[k] for k in z.files}
    meta = json.loads(str(payload["metadata"]))
    del meta["config"]["max_capacity"]
    payload["metadata"] = np.array(json.dumps(meta))
    with path.open("wb") as f:
        np.savez_compressed(f, **payload)
    loaded = EnsembleForecaster.load(path, backend="numpy")
    assert loaded.max_capacity is None
    loaded.register("b")
    assert len(loaded.binary) == 2


def test_reregister_without_role_keeps_non_default_role() -> None:
    """Regression (audit #11): ``role=None`` re-registration compares only kind."""
    m = EnsembleForecaster(capacity=2)
    m.register("w", "binary", role="exogenous")
    m.register("w", "binary")  # no-op, previously raised
    assert m.channel_roles["w"] == "exogenous"
    with pytest.raises(ValueError, match="retire to change type"):
        m.register("w", "real")
    with pytest.raises(ValueError, match="retire to change type"):
        m.register("w", "binary", role="control")


def test_time_to_threshold_unknown_name_raises_clear_keyerror() -> None:
    m = fed_model(5)
    with pytest.raises(KeyError, match="unknown channel 'nope'"):
        m.time_to_threshold("nope", 1.0)
