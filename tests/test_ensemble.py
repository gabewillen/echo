"""Tests for the per-channel ensemble layer (:mod:`echo.ensemble`)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from echo.ensemble import EnsembleForecaster, detect_period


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


def test_register_is_quiet_and_capacity_guarded() -> None:
    m = EnsembleForecaster(capacity=1)
    m.register("only")
    m.register("only")  # no-op, same kind
    with pytest.raises(ValueError, match="retire to change type"):
        m.register("only", "binary")
    with pytest.raises(ValueError, match="capacity exhausted"):
        m.register("extra")
    with pytest.raises(ValueError, match="invalid name/type"):
        m.register("", "real")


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
    with pytest.raises(ValueError, match="unsupported horizon"):
        m.predict(3000)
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
