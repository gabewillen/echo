"""Tests for the coupled layer (:mod:`echo.coupled`) - the public ECHO stack."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from echo import LAGS, CoupledForecaster, EnsembleForecaster, ForecastError, first_passage
from echo import fusion as fs
from echo.coupled import (
    NPOOL,
    STATE_FIELDS,
    admit,
    allocate_state,
    n_context,
    resize_state,
    state_arrays,
)


def point(d: dict[str, float | None], name: str) -> float:
    value = d[name]
    assert value is not None
    return value


def trained_model(minutes: int = 600) -> CoupledForecaster:
    m = CoupledForecaster(4)
    m.register("x", "real")
    m.register("u", "binary")
    rng = np.random.default_rng(0)
    level, u = 70.0, 0
    for t in range(minutes):
        if t % 30 == 0:
            u = 1 - u
        level += (-0.05 if u else 0.05) + rng.normal(0, 0.01)
        m.observe(t, {"x": round(level, 2), "u": u})
    return m


def test_quarantine_before_enough_real_reports() -> None:
    m = CoupledForecaster(4)
    m.register("x", "real")
    m.observe(0, {"x": 70.0})
    assert m.predict(10)["x"] is None  # cold real reports stay unsupported
    state = m.extra
    assert state.quarantined[m.registry["x"]] == 1
    for t in range(1, 21):
        m.observe(t, {"x": 70.0 + 0.01 * t})
    assert m.predict(10)["x"] is not None  # seed complete -> supported


def test_admit_binary_domain_and_reference_discipline() -> None:
    state = allocate_state(2, 3, 64)
    binary = np.array([True, False])
    clean = np.array([1.0, 70.0])
    out = admit(clean, binary, state)
    assert out[0] == 1.0
    assert np.isnan(out[1])  # real channel still in quarantine
    bad = np.array([0.5, np.nan])
    out2 = admit(bad, binary, state)
    assert np.isnan(out2[0]) and state.clipped[0] == 1  # binary domain violation counted
    # 21 clean reports seed the real channel to its median
    for i in range(21):
        admit(np.array([np.nan, 70.0 + i * 0.01]), binary, state)
    fresh = admit(np.array([np.nan, 70.05]), binary, state)
    assert 69.0 < fresh[1] < 71.0
    wild = admit(np.array([np.nan, 1e6]), binary, state)
    assert np.isnan(wild[1]) and state.rejected_extreme[1] >= 1


def test_admit_does_not_lag_quantized_sensor_step() -> None:
    """A flat sensor stepping by 0.02 should not be clipped when mad_7 == 0."""
    state = allocate_state(1, 3, 64)
    binary = np.array([False])
    for _ in range(21):
        admit(np.array([70.0]), binary, state)
    for _ in range(7):
        admit(np.array([70.0]), binary, state)
    before_clips = int(state.clipped[0])
    out = admit(np.array([70.02]), binary, state)
    assert out[0] == pytest.approx(70.02)
    assert int(state.clipped[0]) == before_clips


def test_admit_self_heals_sustained_regime_shift_while_blocking_sentinels() -> None:
    """5 consecutive coherent readings at a new physical regime re-anchor admit(),
    while isolated spikes and stuck extreme sentinels (1e6) stay rejected."""
    state = allocate_state(1, 3, 64)
    binary = np.array([False])
    for _ in range(30):
        admit(np.array([420.0]), binary, state)

    # Stuck absurd sentinel (1e6) must stay rejected even for 10 consecutive ticks
    for _ in range(10):
        out_absurd = admit(np.array([1e6]), binary, state)
        assert np.isnan(out_absurd[0])
    assert int(state.pending_count[0]) == 0

    # Isolated/alternating spikes must be rejected without re-anchoring
    for spike in (1200.0, 50.0, 1300.0, 420.0):
        out_s = admit(np.array([spike]), binary, state)
        if spike == 420.0:
            assert out_s[0] == pytest.approx(420.0)
        else:
            assert np.isnan(out_s[0])

    # Genuine sustained regime shift (e.g. office CO2 surge 420 -> 1500 ppm)
    # holds back 4 ticks cautiously, then self-heals on tick 5
    for k in range(4):
        out_k = admit(np.array([1500.0 + k]), binary, state)
        assert np.isnan(out_k[0])
    out_5 = admit(np.array([1504.0]), binary, state)
    assert out_5[0] == pytest.approx(1504.0)
    # Subsequent readings in the new regime are admitted immediately
    out_6 = admit(np.array([1510.0]), binary, state)
    assert out_6[0] == pytest.approx(1510.0)


def test_admit_regime_shift_backend_parity() -> None:
    """NumPy and Numba backends match bit-for-bit across a sustained step-regime shift."""
    models = {bk: CoupledForecaster(4, backend=bk) for bk in ("numpy", "numba")}
    for m in models.values():
        m.register("x", "real")
        m.register("y", "real")
    for t in range(120):
        # Step regime drop at t=60 (55 -> 14, mimicking wind turbine shutdown)
        x_val = 55.0 if t < 60 else 14.0 + 0.05 * (t - 60)
        y_val = 20.0 + 0.01 * t
        for m in models.values():
            m.observe(t, {"x": x_val, "y": y_val})
    assert models["numpy"].predict(0)["x"] == pytest.approx(14.0 + 0.05 * 59, abs=1e-6)
    for dt in (0, 10, 40):
        assert models["numpy"].predict(dt)["x"] == pytest.approx(
            models["numba"].predict(dt)["x"], rel=1e-6, abs=1e-9
        )


def test_admit_adaptive_startup_fast_on_clean_and_cautious_on_boot_spike() -> None:
    """Clean low-spread startup graduates in 7 reports; corrupted boot packets
    hold quarantine until the full 21-report robust seed completes."""
    clean_model = CoupledForecaster(4)
    clean_model.register("x", "real")
    for t in range(6):
        clean_model.observe(t, {"x": 70.0 + 0.01 * t})
        assert clean_model.predict(10)["x"] is None
    clean_model.observe(6, {"x": 70.06})
    assert clean_model.predict(10)["x"] is not None  # graduated on 7th clean report

    noisy_model = CoupledForecaster(4)
    noisy_model.register("x", "real")
    noisy_model.observe(0, {"x": 1e6})  # corrupted boot packet!
    for t in range(1, 20):
        noisy_model.observe(t, {"x": 70.0 + 0.01 * t})
        assert noisy_model.predict(10)["x"] is None  # stays quarantined through tick 19
    noisy_model.observe(20, {"x": 70.20})
    pred = noisy_model.predict(0)["x"]
    assert pred is not None and 69.5 < pred < 70.5  # boot spike excluded cleanly


def test_admit_cross_channel_corroboration_and_simultaneous_spike_immunity() -> None:
    """Corroborated peer/binary shifts confirm in 2 ticks (1 tick when clean-peer
    equilibrium predicts the jump), while simultaneous 1-tick spikes stay rejected
    and NumPy/Numba maintain parity."""
    models = {bk: CoupledForecaster(4, backend=bk) for bk in ("numpy", "numba")}
    for m in models.values():
        m.register("a", "real")
        m.register("b", "real")
        m.register("u", "binary")

    # Warm up coupled channels: a and b track together around 50
    for t in range(120):
        val = 50.0 + 0.05 * np.sin(t / 15.0)
        for m in models.values():
            m.observe(t, {"a": val, "b": val, "u": 0})

    # Simultaneous 1-tick adversarial spike on BOTH channels while binary u flips!
    # Must STILL be 100% rejected (req_streak >= 2 for peer/binary corroboration).
    for m in models.values():
        m.observe(120, {"a": 150.0, "b": 150.0, "u": 1})
    for m in models.values():
        pa = m.predict(0)["a"]
        pb = m.predict(0)["b"]
        assert pa is not None and abs(pa - 50.0) < 2.0
        assert pb is not None and abs(pb - 50.0) < 2.0

    # Return to normal -> pending streaks reset cleanly
    for t in range(121, 130):
        for m in models.values():
            m.observe(t, {"a": 50.0, "b": 50.0, "u": 0})

    # Genuine corroborated 2-channel step shift (both drop 50 -> 15 at t=130):
    # holds back 1 tick cautiously, then confirms on tick 2 (t=131) instead of tick 5!
    for m in models.values():
        m.observe(130, {"a": 15.0, "b": 15.0, "u": 1})
    assert abs(point(models["numpy"].predict(0), "a") - 50.0) < 5.0
    for m in models.values():
        m.observe(131, {"a": 15.1, "b": 15.1, "u": 1})
    assert point(models["numpy"].predict(0), "a") == pytest.approx(15.1, abs=1e-6)
    assert point(models["numba"].predict(0), "a") == pytest.approx(15.1, abs=1e-6)

    # Parity across horizons
    for dt in (0, 10, 40):
        assert models["numpy"].predict(dt)["a"] == pytest.approx(
            models["numba"].predict(dt)["a"], rel=1e-6, abs=1e-9
        )


def test_coupled_multiscale_ewma_retire_checkpoint_and_parity(tmp_path: Path) -> None:
    """Multi-scale EWMA momentum tracks updates, clears cleanly on retire(),
    maintains NumPy<->Numba parity, and loads early-v3 checkpoints without
    ewma_fast/ewma_slow."""
    models = {bk: CoupledForecaster(4, backend=bk) for bk in ("numpy", "numba")}
    for m in models.values():
        m.register("a", "real")
        m.register("b", "real")
    for t in range(180):
        a = 10.0 + 12.0 * np.sin(2.0 * np.pi * t / 24.0)
        b = 5.0 + 6.0 * np.cos(2.0 * np.pi * t / 24.0)
        for m in models.values():
            m.observe(t, {"a": float(a), "b": float(b)})

    m_np, m_nb = models["numpy"], models["numba"]
    assert np.all(np.isfinite(m_np.extra.ewma_fast[:2]))
    assert np.all(np.isfinite(m_np.extra.ewma_slow[:2]))
    np.testing.assert_allclose(m_np.extra.ewma_fast[:2], m_nb.extra.ewma_fast[:2], rtol=1e-12)
    np.testing.assert_allclose(m_np.extra.ewma_slow[:2], m_nb.extra.ewma_slow[:2], rtol=1e-12)
    for dt in (10, 40, 120, 480):
        assert m_np.predict(dt)["a"] == pytest.approx(m_nb.predict(dt)["a"], rel=1e-6, abs=1e-9)

    # Early-v3 checkpoint without cpl_ewma_fast/cpl_ewma_slow loads cleanly
    ck = tmp_path / "v3_no_ewma.npz"
    m_np.save(ck)
    with np.load(ck, allow_pickle=False) as z:
        stripped = {k: z[k] for k in z.files if k not in ("cpl_ewma_fast", "cpl_ewma_slow")}
    ck_old = tmp_path / "v3_old.npz"
    with ck_old.open("wb") as fh:
        np.savez_compressed(fh, **stripped)
    loaded = CoupledForecaster.load(ck_old)
    assert np.all(np.isnan(loaded.extra.ewma_fast))
    loaded.observe(180, {"a": 10.5, "b": 5.5})
    assert np.all(np.isfinite(loaded.extra.ewma_fast[:2]))

    # retire() clears ewma_fast and ewma_slow for the retired slot only
    jb = m_np.registry["b"]
    m_np.retire("b")
    assert np.isnan(m_np.extra.ewma_fast[jb])
    assert np.isnan(m_np.extra.ewma_slow[jb])
    assert np.isfinite(m_np.extra.ewma_fast[m_np.registry["a"]])


def test_error_residuals_uncertainty_silent_and_open_window_anomaly() -> None:
    """model.error(delta_t) returns signed residuals, rolling normal MAE, and
    self-calibrated z-scores purely from tracked state, handles silent sensors
    honestly, and flags abnormal cooling (open-window style) cleanly."""
    m = CoupledForecaster(4)
    m.register("room", "real")
    m.register("outdoor", "real")
    m.register("heat", "binary")

    # Cold / empty state
    assert m.error(20)["room"] is None
    assert m.error(9999)["room"] is None
    with pytest.raises(ValueError, match="unsupported horizon"):
        m.error(-1)
    with pytest.raises(ValueError, match="unsupported horizon"):
        m.error(float("nan"))
    with pytest.raises(KeyError, match="unsupported arm"):
        m.error(20, "made_up")

    rng = np.random.default_rng(7)
    room = 70.0
    for t in range(300):
        outdoor = 35.0 + 3.0 * np.sin(2.0 * np.pi * t / 1440.0)
        heat = 1 if room < 69.8 else (0 if room > 70.2 else int(t % 20 < 4))
        room += (0.08 if heat else -0.02) + rng.normal(0.0, 0.01)
        m.observe(t, {"room": round(room, 3), "outdoor": round(outdoor, 2), "heat": float(heat)})

    # Purity check: error() does not mutate state
    before_last = m.base.state.last.copy()
    before_risk = m.extra.risk.copy()
    e0 = m.error(0)["room"]
    e15 = m.error(15)["room"]
    e20 = m.error(20)["room"]
    e20_base = m.error(20, arm="base")["room"]
    assert np.array_equal(before_last, m.base.state.last, equal_nan=True)
    assert np.array_equal(before_risk, m.extra.risk)

    assert e0 == ForecastError(residual=0.0, uncertainty=0.0, z_score=0.0)
    assert e15 is not None and e15.residual is not None and e15.z_score is not None
    assert e20 is not None and e20.residual is not None and e20.z_score is not None
    assert e20_base is not None and e20_base.residual is not None and e20_base.uncertainty > 0.0
    assert e20.uncertainty > 0.0 and e15.uncertainty > 0.0
    assert abs(e20.z_score) < 5.0  # normal behavior stays well-calibrated

    # Exact residual identity at an exact horizon knot (delta_t=20):
    origin_ring = (m.base.count - 1 - 20) % len(m.extra.stamps)
    expected_res = float(m.base.state.last[0]) - float(m.extra.blended_ring[origin_ring, 1, 0])
    assert e20.residual == pytest.approx(expected_res, abs=1e-12)

    # Silent sensor: residual & z_score become None, while uncertainty remains available
    m.observe(300, {"outdoor": 35.0, "heat": 0.0})
    e_sil_20 = m.error(20)["room"]
    assert e_sil_20 is not None
    assert e_sil_20.residual is None and e_sil_20.z_score is None and e_sil_20.uncertainty > 0.0
    e_sil_0 = m.error(0)["room"]
    assert e_sil_0 is not None
    assert e_sil_0.residual is None and e_sil_0.z_score is None and e_sil_0.uncertainty > 0.0

    # Open-window anomaly: sudden abnormal cooling (-0.25/min for 15 ticks)
    for k in range(15):
        room -= 0.25
        m.observe(301 + k, {"room": round(room, 3), "outdoor": 35.0, "heat": 1.0})
    e_win = m.error(20)["room"]
    assert e_win is not None and e_win.residual is not None and e_win.z_score is not None
    assert e_win.residual < -2.0
    assert e_win.z_score < -4.0

    # Also works cleanly when gate_alpha=0.0 (fallback to risk-weighted uncertainty)
    m_nogate = CoupledForecaster(4, gate_alpha=0.0)
    m_nogate.register("x", "real")
    for t in range(80):
        m_nogate.observe(t, {"x": 70.0 + 0.05 * np.sin(t / 10.0)})
    en = m_nogate.error(20)["x"]
    assert en is not None and en.residual is not None and en.uncertainty > 0.0


def test_predict_from_real_mixed_and_trajectory_counterfactuals() -> None:
    """predict_from() and time_to() accept real channels (e.g. outdoor temp,
    UV index), mixed real+binary holds, and step-by-step future trajectories
    purely without mutating model state."""
    m = CoupledForecaster(6)
    m.register("room", "real")
    m.register("outdoor", "real")
    m.register("uv", "real")
    m.register("heat", "binary")

    rng = np.random.default_rng(19)
    room = 70.0
    for t in range(600):
        outdoor = 40.0 + 18.0 * np.sin(2.0 * np.pi * t / 360.0)
        uv = max(0.0, 8.0 * np.sin(2.0 * np.pi * (t - 60) / 360.0))
        heat = 1 if room < 69.0 else (0 if room > 71.0 else int((t // 15) % 2))
        room += 0.09 * heat + 0.004 * (outdoor - room) + 0.015 * uv + float(rng.normal(0.0, 0.005))
        m.observe(
            t,
            {
                "room": round(room, 3),
                "outdoor": round(outdoor, 2),
                "uv": round(uv, 2),
                "heat": float(heat),
            },
        )

    before_xhat = m.fusion.xhat.copy()
    before_ring = m.fusion.ring.copy()
    before_rw = m.fusion.rate_weights.copy()

    # 1. Real-only scalar hold: cold outdoor (15F) cools room below warm outdoor (75F)
    cold = m.predict_from({"outdoor": 15.0})["room"]
    warm = m.predict_from({"outdoor": 75.0})["room"]
    assert cold is not None and warm is not None
    assert dict(cold)[120] < dict(warm)[120] - 0.5

    # 2. Real-only scalar hold on UV index: clouds (uv=0) cooler than bright sun (uv=8)
    cloudy = m.predict_from({"uv": 0.0})["room"]
    sunny = m.predict_from({"uv": 8.0})["room"]
    assert cloudy is not None and sunny is not None
    assert dict(cloudy)[120] < dict(sunny)[120] - 0.2

    # 3. Held channel itself reflects the counterfactual value in its returned path
    held_out = m.predict_from({"outdoor": 15.0})["outdoor"]
    assert held_out is not None and dict(held_out)[60] == pytest.approx(15.0)

    # 4. Mixed real + binary + time-varying trajectory (cold front + heat off vs on)
    cold_front = [45.0 - 0.1 * k for k in range(240)]
    path_off = m.predict_from({"outdoor": cold_front, "uv": 0.0, "heat": 0})["room"]
    path_on = m.predict_from({"outdoor": cold_front, "uv": 0.0, "heat": 1})["room"]
    assert path_off is not None and path_on is not None
    assert dict(path_off)[120] < dict(path_on)[120] - 0.5

    # 5. time_to() works seamlessly with real + mixed counterfactuals
    anchor = dict(path_off)[0]
    eta_cool = m.time_to({"outdoor": 10.0, "uv": 0.0, "heat": 0}, "room", anchor - 1.0, "below")
    assert math.isfinite(eta_cool) and eta_cool > 0.0

    # 6. Purity: nothing inside fusion or base was mutated
    assert np.array_equal(before_xhat, m.fusion.xhat, equal_nan=True)
    assert np.array_equal(before_ring, m.fusion.ring, equal_nan=True)
    assert np.array_equal(before_rw, m.fusion.rate_weights)


def test_pool_context_follows_capacity() -> None:
    m = CoupledForecaster(5)
    assert m.extra.contexts.shape[1] == n_context(5)
    assert n_context(5) == NPOOL + 2 * 5


def test_coupled_forecaster_predict_from_is_pure_and_time_to() -> None:
    m = trained_model()
    before = (
        m.base.state.last.copy(),
        m.fusion.rate_weights.copy(),
        m.base.timestamp,
        m.base.count,
    )
    empty = m.predict_from({})["x"]
    assert empty is not None and empty[0] == (0, m.predict(0)["x"])
    path = m.predict_from({"u": 0})["x"]
    assert path is not None and path[0] == (0, m.predict(0)["x"])
    assert [t for t, _ in path] == [0] + [int(v) for v in LAGS]
    cool = m.predict_from({"u": 1})["x"]
    assert cool is not None and path is not None and cool[3][1] < path[3][1]  # held-on cools here
    anchor = point(m.predict(0), "x")
    assert m.time_to({}, "x", anchor + 5.0, "above") == math.inf
    assert m.time_to({"u": 1}, "x", anchor + 5.0, "above") == math.inf
    eta_warm = m.time_to({"u": 0}, "x", anchor + 5.0, "above")
    assert math.isfinite(eta_warm) and eta_warm > 0.0  # held u=0 warms at +0.05/min
    assert m.time_to({"u": 0}, "x", anchor, "below") == 0.0
    eta = m.time_to({"u": 1}, "x", anchor - 0.3, "below")
    assert math.isfinite(eta) and eta > 0.0
    # nothing was learned or copied by the queries
    assert np.array_equal(before[0], m.base.state.last, equal_nan=True)
    assert np.array_equal(before[1], m.fusion.rate_weights)
    assert (m.base.timestamp, m.base.count) == before[2:]
    with pytest.raises(ValueError, match="0/1 on binary"):
        m.predict_from({"u": 0.5})
    with pytest.raises(ValueError, match="must be finite"):
        m.predict_from({"x": float("nan")})
    with pytest.raises(ValueError, match="non-empty"):
        m.predict_from({"x": []})
    with pytest.raises(KeyError):
        m.predict_from({"nope": 1})
    with pytest.raises(KeyError):
        m.predict(0, "made_up_arm")


def test_held_switch_direction_follows_learned_effect() -> None:
    # the ported directional claim: in this stream u=1 drives the level down,
    # so the held-on path sits below the held-off path at the same knot
    m = trained_model()
    off = m.predict_from({"u": 0})["x"]
    on = m.predict_from({"u": 1})["x"]
    assert off is not None and on is not None
    assert on[3][1] < off[3][1]


def test_save_load_roundtrip(tmp_path: Path) -> None:
    m = trained_model()
    path = tmp_path / "ck.coupled.npz"
    m.save(path)
    loaded = CoupledForecaster.load(path)
    assert loaded.registry == m.registry
    for arm in ("base", "coupled"):
        for dt in (0, 17, 240):
            assert loaded.predict(dt, arm) == pytest.approx(m.predict(dt, arm), abs=0.0)
    l_path = loaded.predict_from({"u": 1})["x"]
    r_path = m.predict_from({"u": 1})["x"]
    assert l_path is not None and r_path is not None
    assert l_path == pytest.approx(r_path, abs=0.0)
    # both sides keep learning identically after a reload
    m.observe(600, {"x": 71.23, "u": 0})
    loaded.observe(600, {"x": 71.23, "u": 0})
    assert loaded.predict(40, "coupled") == pytest.approx(m.predict(40, "coupled"), abs=0.0)


def test_save_load_non_default_config(tmp_path: Path) -> None:
    m = CoupledForecaster(4, horizons=(10, 40, 120), width=32)
    m.register("x", "real")
    m.register("u", "binary")
    for t in range(50):
        m.observe(t, {"x": 70.0 + 0.05 * t, "u": int((t // 10) % 2)})
    path = tmp_path / "custom.coupled.npz"
    m.save(path)
    loaded = CoupledForecaster.load(path)
    assert loaded.base.fourier.shape == (24, 32)
    m.observe(50, {"x": 72.5, "u": 1})
    loaded.observe(50, {"x": 72.5, "u": 1})
    assert loaded.predict(40) == pytest.approx(m.predict(40), abs=0.0)


def test_retire_isolates_generations_and_cross_columns() -> None:
    d = 6
    m = CoupledForecaster(d)
    m.register("a", "real")
    m.register("b", "real")
    m.register("u", "binary")
    for t in range(120):
        m.observe(t, {"a": 70.0 + 0.1 * t, "b": 50.0 - 0.1 * t, "u": int((t // 20) % 2)})
    a_pred = m.predict(40)["a"]
    jb = m.registry["b"]
    ju = m.registry["u"]
    m.retire("b")
    assert "b" not in m.registry
    assert m.predict(40)["a"] == pytest.approx(a_pred)  # other channels untouched
    # Retired slot's cross-channel feature columns in other targets are cleared
    assert np.all(m.extra.weights[:, :, NPOOL + jb] == 0.0)
    assert np.all(m.extra.weights[:, :, NPOOL + d + jb] == 0.0)
    assert np.all(m.extra.gate_count[:, jb] == 0)
    # Retiring a binary input clears its fusion feature columns
    m.retire("u")
    assert np.all(m.fusion.rate_weights[:, 1 + ju] == 0.0)
    assert np.all(m.fusion.rate_weights[:, 1 + d + ju] == 0.0)


def test_first_passage_statuses() -> None:
    t = np.array([0.0, 10.0, 20.0])
    below = np.array([70.0, 68.0, 60.0])
    assert first_passage(t, below, 71.0, "below") == 0.0
    assert first_passage(t, below, 69.0, "below") == pytest.approx(5.0)
    assert first_passage(t, below, 55.0, "below") == math.inf
    above = np.array([70.0, 71.0, 75.0])
    assert first_passage(t, above, 70.5, "above") == pytest.approx(5.0)
    gapped = np.array([70.0, np.nan, 60.0])
    assert first_passage(t, gapped, 61.0, "below") == math.inf
    assert LAGS[0] == 5 and LAGS[-1] == 480


def test_compact_ram_and_checkpoints(tmp_path: Path) -> None:
    """CoupledForecaster runs all counterfactuals on echo.fusion and shares
    per-horizon coupled precision (H, F, F) for compact RAM and checkpoints."""
    m = CoupledForecaster(32)
    assert m.extra.precision.shape == (6, n_context(32), n_context(32))
    assert m.state_bytes < 18 * 1024 * 1024  # ~15.9 MiB (was 82.7 MiB originally)
    m.register("room", "real")
    m.register("heat", "binary")
    for t in range(30):
        m.observe(t, {"room": 70.0 + 0.02 * t, "heat": int(t % 2)})
    ck = tmp_path / "compact.npz"
    m.save(ck)
    with np.load(ck, allow_pickle=False) as z:
        assert not any(k.startswith("rsp_") for k in z.files)
    loaded = CoupledForecaster.load(ck)
    assert loaded.state_bytes == m.state_bytes


def test_base_install_shape_matches_coupled() -> None:
    m = CoupledForecaster(4)
    assert isinstance(m.base, EnsembleForecaster)
    assert m.base.gate is False  # the coupled layer owns admission
    assert m.extra.contexts.shape == (481, NPOOL + 2 * 4)


def test_loads_lab_coupled4g_checkpoint_key_names(tmp_path: Path) -> None:
    """coupled4g v6-v8 checkpoints use legacy tensor widths and singular names."""
    m = CoupledForecaster(8, budget=1.0, gate_alpha=0.1)
    m.register("x", "real")
    for t in range(40):
        m.observe(t, {"x": 70.0 + 0.01 * t})
    m.save(tmp_path / "echo.npz")
    with np.load(tmp_path / "echo.npz", allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    meta = json.loads(str(arrays.pop("metadata")))
    d = 8
    old_f = NPOOL + d
    from typing import Any

    legacy: dict[str, Any] = {}
    for k, v in arrays.items():
        if k.startswith("fus_") or k in (
            "ens_n_inverse",
            "cpl_gate_mae",
            "cpl_gate_count",
            "cpl_gate_clock",
            "cpl_blended_ring",
        ):
            continue
        name = k.replace("ens_", "b_", 1).replace("cpl_", "e_", 1)
        if name == "e_contexts":
            name = "e_context"
        elif name == "e_counts":
            name = "e_count"
        if name == "b_n_weights":
            v = np.zeros((6, d, 49))
        elif name in ("b_a_weights", "b_c_weights"):
            v = v[..., :15]
        elif name in ("b_a_inverse", "b_c_inverse"):
            v = v[..., :15, :15]
        elif name in ("e_context", "e_W"):
            v = v[..., :old_f]
        elif name == "e_P":
            # Legacy coupled4g checkpoints stored per-channel 4D (H, d, old_f, old_f) precision
            v = np.broadcast_to(v[:, None, :old_f, :old_f], (v.shape[0], d, old_f, old_f)).copy()
        legacy[name] = v
    # Legacy checkpoints may still carry old r_W / r_P response tensors; loader ignores them
    legacy["r_W"] = np.zeros((d, len(LAGS), 4 * (1 + d)))
    legacy["r_P"] = np.zeros((d, len(LAGS), 4 * (1 + d), 4 * (1 + d)))
    meta.update(format="coupled4g", format_version=8)
    legacy["metadata"] = np.array(json.dumps(meta))
    with (tmp_path / "lab.npz").open("wb") as fh:
        np.savez_compressed(fh, **legacy)
    loaded = CoupledForecaster.load(tmp_path / "lab.npz")
    assert loaded.predict(40) == m.predict(40)
    # Continues learning cleanly after legacy migration
    loaded.observe(40, {"x": 70.45})
    assert loaded.predict(40)["x"] is not None


def test_resize_state_field_accounting_and_atomic_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every CoupledState and FusionState field is preserved by resize_state,
    non-growing capacities raise ValueError, and a mid-grow allocation failure
    leaves base/extra/fusion completely synchronized."""
    # Populate non-default sentinels in every field of CoupledState & FusionState
    # and verify resize_state preserves every single one with C-contiguity & dtype.
    old_d, new_d = 3, 6
    cpl_old = allocate_state(old_d, H=2, B=16)
    for idx, name in enumerate(STATE_FIELDS, start=1):
        arr = state_arrays(cpl_old)[name]
        arr[...] = idx if arr.dtype.kind in ("i", "u") else float(idx) + 0.25
    cpl_new = resize_state(cpl_old, new_d)
    for name in STATE_FIELDS:
        old_a = state_arrays(cpl_old)[name]
        new_a = state_arrays(cpl_new)[name]
        assert new_a.dtype == old_a.dtype and new_a.flags["C_CONTIGUOUS"]
        if name == "contexts":
            assert np.array_equal(new_a[:, : NPOOL + old_d], old_a[:, : NPOOL + old_d])
            assert np.array_equal(
                new_a[:, NPOOL + new_d : NPOOL + new_d + old_d], old_a[:, NPOOL + old_d :]
            )
        elif name == "weights":
            assert np.array_equal(new_a[:, :old_d, : NPOOL + old_d], old_a[:, :, : NPOOL + old_d])
            assert np.array_equal(
                new_a[:, :old_d, NPOOL + new_d : NPOOL + new_d + old_d],
                old_a[:, :, NPOOL + old_d :],
            )
        elif name == "precision":
            ob = (slice(0, NPOOL + old_d), slice(NPOOL + old_d, NPOOL + 2 * old_d))
            nb = (slice(0, NPOOL + old_d), slice(NPOOL + new_d, NPOOL + new_d + old_d))
            for so_i, sn_i in zip(ob, nb, strict=True):
                for so_j, sn_j in zip(ob, nb, strict=True):
                    assert np.array_equal(new_a[:, sn_i, sn_j], old_a[:, so_i, so_j])
        else:
            slices = tuple(slice(0, s) for s in old_a.shape)
            assert np.array_equal(new_a[slices], old_a, equal_nan=True), f"mismatch in {name}"

    fus_old = fs.allocate_state(old_d)
    for idx, name in enumerate(fs.STATE_FIELDS, start=1):
        arr_f = fs.state_arrays(fus_old)[name]
        arr_f[...] = idx if arr_f.dtype.kind in ("i", "u") else float(idx) + 0.5
    fus_new = fs.resize_state(fus_old, new_d)
    f_ob = (
        slice(0, 1 + old_d),
        slice(1 + old_d, 1 + 2 * old_d),
        slice(2 * old_d + 1, 2 * old_d + 2),
    )
    f_nb = (
        slice(0, 1 + old_d),
        slice(1 + new_d, 1 + new_d + old_d),
        slice(2 * new_d + 1, 2 * new_d + 2),
    )
    for name in fs.STATE_FIELDS:
        old_a = fs.state_arrays(fus_old)[name]
        new_a = fs.state_arrays(fus_new)[name]
        assert new_a.dtype == old_a.dtype and new_a.flags["C_CONTIGUOUS"]
        if name in ("rate_weights", "phi_acc"):
            for so, sn in zip(f_ob, f_nb, strict=True):
                assert np.array_equal(new_a[:old_d, sn], old_a[:, so])
        elif name == "rate_precision":
            for so_i, sn_i in zip(f_ob, f_nb, strict=True):
                for so_j, sn_j in zip(f_ob, f_nb, strict=True):
                    assert np.array_equal(new_a[:old_d, sn_i, sn_j], old_a[:, so_i, so_j])
        else:
            slices = tuple(slice(0, s) for s in old_a.shape)
            assert np.array_equal(new_a[slices], old_a, equal_nan=True), f"mismatch in {name}"

    m = CoupledForecaster(2)
    m.register("a", "real")
    m.register("b", "binary")
    with pytest.raises(ValueError, match="must exceed"):
        resize_state(m.extra, 2)
    with pytest.raises(ValueError, match="must exceed"):
        fs.resize_state(m.fusion, 2)

    # Validation errors on full forecaster never grow any layer
    with pytest.raises(ValueError, match="invalid name/type"):
        m.register("", "real")
    with pytest.raises(ValueError, match="invalid role"):
        m.register("c", "real", role="bogus")
    with pytest.raises(ValueError, match="retire to change type"):
        m.register("a", "binary")
    assert len(m.base.binary) == 2
    assert m.extra.buffer.shape[0] == 2
    assert len(m.fusion.xhat) == 2

    # Simulated MemoryError during fusion resize leaves all three layers intact
    def _boom(_state: fs.FusionState, _new_cap: int) -> fs.FusionState:
        raise MemoryError("simulated oom")

    monkeypatch.setattr(fs, "resize_state", _boom)
    with pytest.raises(MemoryError, match="simulated oom"):
        m.register("c", "real")
    assert "c" not in m.registry
    assert len(m.base.binary) == 2
    assert m.extra.buffer.shape[0] == 2
    assert len(m.fusion.xhat) == 2

    # Retiring a channel frees its slot and reuses it without growing
    monkeypatch.undo()
    m.retire("b")
    m.register("c", "real")
    assert len(m.base.binary) == 2
    assert m.registry["c"] == 1


@pytest.mark.parametrize("backend", ("numpy", "numba"))
def test_coupled_autogrow_bit_identical_preservation_and_in_flight_maturation(
    backend: str,
) -> None:
    """Growing a warm CoupledForecaster (4 -> 8) with mixed causal roles and active
    in-flight horizons + non-zero fusion.phi_acc preserves every existing channel's
    predict(), error(), and predict_from() bit-for-bit (0.0 diff), AND continues
    maturing in-flight horizons identically to an ungrown twin."""
    import echo._fast as acceleration

    if backend == "numba" and not acceleration.available():
        pytest.skip("numba backend unavailable")

    def _make_warm() -> CoupledForecaster:
        mod = CoupledForecaster(capacity=4, backend=backend)
        mod.register("room", "real", role="state")
        mod.register("heat", "binary", role="control")
        mod.register("outdoor", "real", role="exogenous")
        mod.register("target", "real", role="sink")
        rng = np.random.default_rng(31)
        room = 68.0
        for t in range(150):
            outdoor = 38.0 + 8.0 * float(np.sin(2.0 * np.pi * t / 240.0))
            target = 70.0 if (t // 50) % 2 == 1 else 66.0
            heat = 1 if room < target - 0.3 else (0 if room > target + 0.3 else int((t // 15) % 2))
            room += 0.08 * heat + 0.003 * (outdoor - room) + float(rng.normal(0.0, 0.008))
            obs: dict[str, float | None] = {
                "outdoor": round(outdoor, 3),
                "heat": float(heat),
                "target": target,
            }
            # Brief silence on room right before grow so fusion.phi_acc & dt_acc are non-zero!
            if t < 147:
                obs["room"] = round(room, 3)
            mod.observe(t, obs)
        return mod

    m = _make_warm()
    twin = _make_warm()
    assert int(m.fusion.dt_acc[m.registry["room"]]) == 3
    assert bool(np.any(m.fusion.phi_acc[m.registry["room"]] != 0.0))

    horizons = (0, 10, 20, 40, 120, 240, 480)
    pred_before = {(dt, arm): m.predict(dt, arm) for dt in horizons for arm in ("base", "coupled")}
    err_before = {
        (dt, arm): m.error(dt, arm) for dt in (0, 10, 20, 40, 120) for arm in ("base", "coupled")
    }
    holds: tuple[dict[str, float], ...] = (
        {},
        {"heat": 1.0},
        {"heat": 0.0},
        {"outdoor": 25.0},
        {"heat": 0.0, "target": 72.0},
    )
    pf_before = [m.predict_from(h) for h in holds]

    # Register 3 new channels -> forces 4 -> 8 auto-grow across base, extra, fusion!
    m.register("bedroom", "real", role="state")
    m.register("damper", "real", role="control")
    m.register("solar", "real", role="exogenous")

    assert len(m.base.binary) == 8
    assert m.base.config["capacity"] == 8
    assert m.extra.buffer.shape == (8, 7)
    assert m.extra.contexts.shape[1] == n_context(8)
    assert m.extra.weights.shape[1:] == (8, n_context(8))
    assert m.extra.precision.shape[1:] == (n_context(8), n_context(8))
    assert m.fusion.xhat.shape == (8,)
    assert m.fusion.rate_weights.shape == (8, 2 * 8 + 2)
    assert m.fusion.rate_precision.shape == (8, 2 * 8 + 2, 2 * 8 + 2)
    assert m.fusion.eq_weights.shape == (8, 8 + 1)
    assert m.fusion.eq_precision.shape == (8, 8 + 1, 8 + 1)

    # Bit-for-bit identical (0.0 diff) on predict(), error(), and predict_from()
    for (dt, arm), snap in pred_before.items():
        after = m.predict(dt, arm)
        for ch, val in snap.items():
            assert after[ch] == val
        assert after["bedroom"] is None
    for (dt, arm), snap in err_before.items():
        after_err = m.error(dt, arm)
        for ch, fe in snap.items():
            assert after_err[ch] == fe
        assert after_err["bedroom"] is None
    for hold, snap in zip(holds, pf_before, strict=True):
        after_pf = m.predict_from(hold)
        for ch, path in snap.items():
            assert after_pf[ch] == path

    # In-flight horizons + non-zero phi_acc mature bit-identically against ungrown twin
    rng_cont = np.random.default_rng(99)
    room_val = point(m.predict(0), "room")
    for t in range(150, 210):
        outdoor = 38.0 + 8.0 * float(np.sin(2.0 * np.pi * t / 240.0))
        target = 70.0 if (t // 50) % 2 == 1 else 66.0
        heat = 1 if room_val < target else 0
        room_val += 0.08 * heat + 0.003 * (outdoor - room_val) + float(rng_cont.normal(0.0, 0.008))
        obs_c: dict[str, float | None] = {
            "room": round(room_val, 3),
            "outdoor": round(outdoor, 3),
            "heat": float(heat),
            "target": target,
        }
        m.observe(t, obs_c)
        twin.observe(t, obs_c)

    for arm in ("base", "coupled"):
        for dt in horizons:
            p_grown = m.predict(dt, arm)
            p_twin = twin.predict(dt, arm)
            for ch in ("room", "heat", "outdoor", "target"):
                assert p_grown[ch] == p_twin[ch]
    for hold in holds:
        pf_grown = m.predict_from(hold)
        pf_twin = twin.predict_from(hold)
        for ch in ("room", "heat", "outdoor", "target"):
            assert pf_grown[ch] == pf_twin[ch]


def test_coupled_autogrow_scale_past_32_to_64_and_save_load(tmp_path: Path) -> None:
    """Continued learning with late-arriving channels scaling past 32 -> 48 -> 64
    (55 channels total) stays finite, preserves roles, matures horizons cleanly,
    and round-trips bit-identically through save()/load()."""
    m = CoupledForecaster(capacity=4)
    m.register("living_temp", "real", role="state")
    m.register("outdoor_temp", "real", role="exogenous")
    m.register("furnace_heat", "binary", role="control")
    m.register("thermostat_target", "real", role="sink")

    rng = np.random.default_rng(7)
    living = 68.0
    for t in range(60):
        outdoor = 42.0 + 4.0 * float(np.sin(t / 40.0))
        heat = 1 if living < 69.0 else 0
        living += (0.06 if heat else -0.02) + float(rng.normal(0.0, 0.01))
        m.observe(
            t,
            {
                "living_temp": round(living, 3),
                "outdoor_temp": round(outdoor, 2),
                "furnace_heat": float(heat),
                "thermostat_target": 70.0,
            },
        )

    # Register 51 additional channels (55 total) -> crosses 4->8->16->32->48->64
    expected_roles: dict[str, str] = {
        "living_temp": "state",
        "outdoor_temp": "exogenous",
        "furnace_heat": "control",
        "thermostat_target": "sink",
    }
    for i in range(51):
        if i % 4 == 0:
            name, kind, role = f"room_{i}_temp", "real", "state"
        elif i % 4 == 1:
            name, kind, role = f"zone_{i}_damper", "binary", "control"
        elif i % 4 == 2:
            name, kind, role = f"ext_{i}_sensor", "real", "exogenous"
        else:
            name, kind, role = f"setpoint_{i}", "real", "sink"
        m.register(name, kind, role=role)
        expected_roles[name] = role

    assert len(m.registry) == 55
    assert len(m.base.binary) == 64
    assert m.base.config["capacity"] == 64
    assert m.extra.buffer.shape[0] == 64
    assert m.extra.contexts.shape[1] == n_context(64)
    assert len(m.fusion.xhat) == 64
    assert dict(m.channel_roles) == expected_roles

    # Observe 100 more ticks with old + newly registered channels (including late BTHome sensor!)
    for t in range(60, 160):
        if t == 110:
            m.register("late_bthome_sensor", "real", role="state")
            expected_roles["late_bthome_sensor"] = "state"
        outdoor = 42.0 + 4.0 * float(np.sin(t / 40.0))
        heat = 1 if living < 69.0 else 0
        living += (0.06 if heat else -0.02) + float(rng.normal(0.0, 0.01))
        obs: dict[str, float | None] = {
            "living_temp": round(living, 3),
            "outdoor_temp": round(outdoor, 2),
            "furnace_heat": float(heat),
            "thermostat_target": 70.0,
        }
        for i in range(51):
            if i % 4 == 0:
                obs[f"room_{i}_temp"] = round(67.0 + 0.05 * i + 0.3 * float(np.sin(t / 25.0)), 3)
            elif i % 4 == 1:
                obs[f"zone_{i}_damper"] = float((t + i) % 2)
            elif i % 4 == 2:
                obs[f"ext_{i}_sensor"] = round(40.0 + 0.1 * i + float(np.cos(t / 30.0)), 3)
            else:
                obs[f"setpoint_{i}"] = 69.0 if t >= 100 else 66.0
        if t >= 110:
            obs["late_bthome_sensor"] = round(68.5 + 0.02 * (t - 110), 3)
        m.observe(t, obs)

    assert len(m.registry) == 56
    assert len(m.base.binary) == 64
    assert dict(m.channel_roles) == expected_roles

    # Every observed channel has finite predictions and zero NaNs; in-flight horizons matured
    for dt in (0, 10, 40, 120, 480):
        preds = m.predict(dt)
        for ch, val in preds.items():
            assert val is not None and np.isfinite(val), f"non-finite {ch} at dt={dt}"
    assert int(m.extra.counts[0, m.registry["living_temp"]]) > 0
    assert int(m.extra.counts[0, m.registry["room_0_temp"]]) > 0
    assert int(m.extra.counts[0, m.registry["late_bthome_sensor"]]) > 0

    # Save / load round-trip after multi-step auto-grow
    ck = tmp_path / "grown_64.coupled.npz"
    m.save(ck)
    loaded = CoupledForecaster.load(ck)
    assert loaded.state_bytes == m.state_bytes
    assert loaded.base.config["capacity"] == 64
    assert dict(loaded.channel_roles) == expected_roles
    for arm in ("base", "coupled"):
        for dt in (0, 10, 40, 240, 480):
            assert loaded.predict(dt, arm) == m.predict(dt, arm)
    assert loaded.predict_from({"furnace_heat": 1}) == m.predict_from({"furnace_heat": 1})
    assert loaded.predict_from({}) == m.predict_from({})


def _sine_pair_model(backend: str) -> CoupledForecaster:
    m = CoupledForecaster(capacity=4, backend=backend)
    m.register("a")
    m.register("b")
    for t in range(720):
        m.observe(
            t,
            {
                "a": 20 + 3 * math.sin(2 * math.pi * t / 60),
                "b": 10 + 2 * math.sin(2 * math.pi * t / 60 + 1),
            },
        )
    return m


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_learn_false_channel_is_frozen_through_period_refresh(backend: str) -> None:
    """Regression (audit #12): ``learn={ch: False}`` at a refresh minute must not
    change ``ch``'s period nor reset its learners/risk/issued, while unfrozen
    channels still refresh; ensemble and coupled layers stay consistent."""
    m = _sine_pair_model(backend)
    s = m.base.state
    ja, jb = m.registry["a"], m.registry["b"]
    assert int(s.period[ja]) == 1440 and int(s.period[jb]) == 1440
    period_a = int(s.period[ja])
    score_a = float(s.period_score[ja])
    elf_a = s.elf_weights[:, ja].copy()
    dl_a = s.dlinear_weights[:, ja].copy()
    risk_a = s.risk[:, ja].copy()
    rc_a = s.risk_count[:, ja].copy()
    issued_a = s.issued[:, :, ja].copy()
    counts_a = m.extra.counts[:, ja].copy()
    t = 720
    m.observe(
        t,
        {
            "a": 20 + 3 * math.sin(2 * math.pi * t / 60),
            "b": 10 + 2 * math.sin(2 * math.pi * t / 60 + 1),
        },
        learn={"a": False},
    )
    assert int(s.period[ja]) == period_a
    assert float(s.period_score[ja]) == score_a
    assert np.array_equal(s.elf_weights[:, ja], elf_a)
    assert np.array_equal(s.dlinear_weights[:, ja], dl_a)
    assert np.array_equal(s.risk_count[:, ja], rc_a)
    np.testing.assert_array_equal(s.risk[:, ja], risk_a)
    # Only this minute's issued row is rewritten (live tracking); no nan wipe.
    row_now = t % s.issued.shape[0]
    np.testing.assert_array_equal(
        np.delete(s.issued[:, :, ja], row_now, axis=0), np.delete(issued_a, row_now, axis=0)
    )
    assert np.array_equal(m.extra.counts[:, ja], counts_a)
    # The unfrozen channel still refreshes its cadence.
    assert int(s.period[jb]) == 60


def test_learn_accepts_numpy_bools_and_numbers() -> None:
    """Regression (audit low #10): numpy scalars are accepted for ``learn``."""
    m = CoupledForecaster(capacity=2, backend="numpy")
    m.register("a")
    m.register("b")
    m.observe(0, {"a": 1.0, "b": 2.0}, learn=np.bool_(True))
    m.observe(1, {"a": 1.0, "b": 2.0}, learn=np.bool_(False))
    m.observe(2, {"a": 1.0}, learn={"a": np.bool_(False), "b": np.float64(0.5)})
    m.observe(3, {"a": 1.0}, learn={"a": np.float32(1.0), "b": np.int64(0)})
    with pytest.raises(TypeError, match="learn must be"):
        m.observe(4, {"a": 1.0}, learn=1.0)  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="learn weight"):
        m.observe(4, {"a": 1.0}, learn={"a": np.float64("nan")})


def test_numpy_bool_learn_matches_python_bool() -> None:
    def run(flag: object) -> dict[str, float | None]:
        m = CoupledForecaster(capacity=2, backend="numpy")
        m.register("a")
        for t in range(40):
            m.observe(t, {"a": 50.0 + 0.25 * t}, learn=flag)  # pyright: ignore[reportArgumentType]
        return m.predict(10)

    assert run(np.bool_(False)) == run(False)
    assert run(np.bool_(True)) == run(True)


def test_time_to_unknown_channel_raises_keyerror() -> None:
    """Regression (audit low #9): unknown names raise a clear KeyError on
    every path, even before the first observation."""
    m = CoupledForecaster(capacity=2, backend="numpy")
    m.register("u1", "binary")
    with pytest.raises(KeyError, match="unknown channel 'nope'"):
        m.time_to({}, "nope", 1.0)
    for t in range(5):
        m.observe(t, {"u1": 1.0})
    with pytest.raises(KeyError, match="unknown channel 'nope'"):
        m.time_to({}, "nope", 1.0)
    with pytest.raises(KeyError, match="unknown channel 'nope'"):
        m.time_to({"u1": 1.0}, "nope", 1.0)


def test_coupled_max_capacity_atomic_and_roundtrip(tmp_path: Path) -> None:
    """Regression (audit #17): coupled ``max_capacity`` caps growth across all
    three layers atomically and persists in checkpoints."""
    m = CoupledForecaster(capacity=1, backend="numpy", max_capacity=2)
    m.register("a")
    m.register("b")
    assert len(m.base.binary) == 2 and len(m.fusion.xhat) == 2
    before = m.state_bytes
    with pytest.raises(ValueError, match="capacity exhausted"):
        m.register("c")
    assert m.state_bytes == before
    assert "c" not in m.registry
    assert m.extra.buffer.shape[0] == 2
    path = tmp_path / "cpl.npz"
    m.save(path)
    loaded = CoupledForecaster.load(path, backend="numpy")
    assert loaded.base.max_capacity == 2
    with pytest.raises(ValueError, match="capacity exhausted"):
        loaded.register("c")
    assert CoupledForecaster(capacity=1).base.max_capacity is None


def test_fast_actuated_state_not_censored_and_obeys_hard_max_with_parity() -> None:
    """Wave 1 Fix 1: fast-swinging intermittently actuated ROLE_STATE channels
    must not be censored by admit() or rate_cap_n, remain non-frozen after long
    idle stretches, obey plan() hard_max bounds, preserve 1-tick spike rejection,
    keep uncoupled random walks shrunk, and match NumPy<->Numba."""
    from echo import ControlSpec, StateObjective

    models = {bk: CoupledForecaster(capacity=8, backend=bk) for bk in ("numpy", "numba")}
    for m in models.values():
        m.register("slow", "real", role="state")
        m.register("fast", "real", role="state")
        m.register("indep", "real", role="state")
        m.register("u_drive", "binary", role="control")
        m.register("u_aux", "binary", role="control")

    rng = np.random.default_rng(2026)
    slow = 68.0
    fast = 68.0
    indep = 50.0
    for t in range(1600):
        # Intermittent active bursts followed by a 500-tick idle stretch at the end
        if t < 1100 and (t % 90) < 18:
            u_drive, u_aux = 1.0, 1.0
        else:
            u_drive, u_aux = 0.0, 0.0
        fast += 0.35 * ((116.0 if u_drive > 0.5 else slow) - fast)
        slow += 0.015 * (fast - slow) + 0.003 * (65.0 - slow)
        indep += float(rng.normal(0.0, 0.12))
        obs = {
            "slow": round(slow, 3),
            "fast": round(fast, 3),
            "indep": round(indep, 3),
            "u_drive": u_drive,
            "u_aux": u_aux,
        }
        for m in models.values():
            m.observe(t, obs)

    m_np, m_nb = models["numpy"], models["numba"]
    jf = m_np.registry["fast"]
    ji = m_np.registry["indep"]
    js = m_np.registry["slow"]

    # NumPy <-> Numba parity on fusion state & rollouts
    np.testing.assert_allclose(
        m_np.fusion.xhat, m_nb.fusion.xhat, rtol=0.0, atol=1e-11, equal_nan=True
    )
    np.testing.assert_allclose(
        m_np.fusion.rate_weights[jf], m_nb.fusion.rate_weights[jf], rtol=0.0, atol=1e-10
    )

    # Fast channel remained largely unclipped and stayed responsive after 500m idle
    assert int(m_np.extra.clipped[jf]) < 40
    r_on_np = m_np.rollout({"u_drive": 1.0, "u_aux": 1.0}).at(20)["fast"]
    r_off_np = m_np.rollout({"u_drive": 0.0, "u_aux": 0.0}).at(20)["fast"]
    r_on_nb = m_nb.rollout({"u_drive": 1.0, "u_aux": 1.0}).at(20)["fast"]
    assert r_on_np is not None and r_off_np is not None and r_on_nb is not None
    assert r_on_np == pytest.approx(r_on_nb, abs=1e-9)
    assert r_on_np - r_off_np > 25.0

    # Linearization B matrix for fast channel is strictly non-zero
    lin = m_np.linearize(hold={"u_drive": 1.0, "u_aux": 1.0})
    fi = lin.state_names.index("fast")
    ui = lin.control_names.index("u_drive")
    assert abs(float(lin.B[fi, ui])) > 0.1

    # plan() with hard_max=90.0 on fast channel must NOT hold u_drive=1 predicting flat baseline
    m_np.fusion.xhat[js] = 66.0
    m_np.fusion.xhat[jf] = 70.0
    pl = m_np.plan(
        {
            "slow": StateObjective(low=69.0, high=71.0, weight=5.0),
            "fast": StateObjective(hard_max=90.0),
        },
        {
            "u_drive": ControlSpec(values=(0.0, 1.0), effort_cost=0.05),
            "u_aux": ControlSpec(values=(0.0, 1.0)),
        },
        feasible_fn=lambda u: u["u_aux"] >= u["u_drive"],
        horizon=25,
    )
    pred_max = max(float(pl.rollout.at(k)["fast"] or 0.0) for k in range(1, 26))
    assert pl.feasible
    assert pred_max <= 90.0 + 1e-6
    assert "state:fast:hard_max" in pl.binding_constraints

    # Uncoupled random walk stays tightly shrunk under counterfactual control changes
    indep_on = m_np.rollout({"u_drive": 1.0, "u_aux": 1.0}).at(30)["indep"]
    indep_off = m_np.rollout({"u_drive": 0.0, "u_aux": 0.0}).at(30)["indep"]
    assert indep_on is not None and indep_off is not None
    assert abs(indep_on - indep_off) < 0.25
    assert abs(indep_on - float(m_np.fusion.xhat[ji])) < 0.25

    # 1-tick extreme spikes (including during control switch) remain 100% rejected
    anchor_f = float(m_nb.fusion.xhat[jf])
    for idx, bad_val in enumerate((0.0, -40.0, 999.0)):
        t_sp = 1600 + 2 * idx
        rej_before = int(m_nb.extra.rejected_extreme[jf])
        last_before = float(m_nb.base.state.last[jf])
        m_nb.observe(
            t_sp,
            {"slow": slow, "fast": bad_val, "indep": indep, "u_drive": 1.0, "u_aux": 1.0},
        )
        assert int(m_nb.extra.rejected_extreme[jf]) == rej_before + 1
        assert float(m_nb.base.state.last[jf]) == last_before
        cur_f = float(m_nb.fusion.xhat[jf])
        assert abs(cur_f - anchor_f) < 10.0
        m_nb.observe(
            t_sp + 1,
            {"slow": slow, "fast": anchor_f, "indep": indep, "u_drive": 0.0, "u_aux": 0.0},
        )
    with pytest.raises(ValueError, match="invalid observation"):
        m_nb.observe(1606, {"fast": float("nan")})


def test_moderate_1tick_spike_inside_range_clipped_during_active_ramp() -> None:
    """Wave 1 review Fix 3: a moderate 1-tick sensor spike inside [low, high]
    that jumps >1.35x the previous ramp step must be clipped during an active
    control ramp across both NumPy and Numba backends."""
    models = {bk: CoupledForecaster(capacity=8, backend=bk) for bk in ("numpy", "numba")}
    for m in models.values():
        m.register("slow", "real", role="state")
        m.register("fast", "real", role="state")
        m.register("u_drive", "binary", role="control")

    slow, fast = 68.0, 68.0
    for t in range(1200):
        u = 1.0 if (t < 1100 and (t % 90) < 18) else 0.0
        fast += 0.35 * ((116.0 if u > 0.5 else slow) - fast)
        slow += 0.015 * (fast - slow) + 0.003 * (65.0 - slow)
        obs = {"slow": round(slow, 3), "fast": round(fast, 3), "u_drive": u}
        for m in models.values():
            m.observe(t, obs)

    # First genuine active ramp tick, then inject a 1-tick spike to 116.0 inside [low, high]
    fast += 0.35 * (116.0 - fast)
    slow += 0.015 * (fast - slow) + 0.003 * (65.0 - slow)
    for m in models.values():
        m.observe(1200, {"slow": round(slow, 3), "fast": round(fast, 3), "u_drive": 1.0})

    for m in models.values():
        jf = m.registry["fast"]
        clip_before = int(m.extra.clipped[jf])
        m.observe(1201, {"slow": round(slow, 3), "fast": 116.0, "u_drive": 1.0})
        assert int(m.extra.clipped[jf]) == clip_before + 1
        assert float(m.fusion.xhat[jf]) < 110.0

    assert float(models["numpy"].fusion.xhat[models["numpy"].registry["fast"]]) == pytest.approx(
        float(models["numba"].fusion.xhat[models["numba"].registry["fast"]]), abs=1e-12
    )


def test_duty_cycled_small_range_channel_rejects_75_100_glitch() -> None:
    """Wave 1 review Fix 2: a duty-cycled [0.0, 0.85] channel with mad63=0.425
    rejects 100% of 75..100 glitches (both corroborated and uncorroborated) and
    keeps base.high <= 0.85 across NumPy and Numba."""
    for corroborated in (False, True):
        models = {bk: CoupledForecaster(capacity=4, backend=bk) for bk in ("numpy", "numba")}
        for m in models.values():
            m.register("sp", "real", role="state")
            m.register("u", "binary", role="control")

        for t in range(126):
            p = t % 20
            u = 1.0 if p < 10 else 0.0
            sp = 0.425 if p in (0, 10) else (0.85 if p < 10 else 0.0)
            for m in models.values():
                m.observe(t, {"sp": sp, "u": u})

        for k in range(10):
            t = 126 + k
            u = 1.0 if (corroborated and k == 0) else 0.0
            glitch = 75.0 + 25.0 * (k / 9.0)
            for m in models.values():
                m.observe(t, {"sp": glitch, "u": u})

        for m in models.values():
            js = m.registry["sp"]
            assert float(m.base.state.high[js]) <= 0.85 + 1e-12
            assert float(m.fusion.xhat[js]) < 1.0
            assert int(m.extra.rejected_extreme[js]) >= 10

        m_np, m_nb = models["numpy"], models["numba"]
        np.testing.assert_allclose(m_np.fusion.xhat, m_nb.fusion.xhat, rtol=0.0, atol=1e-12)


def test_uncoupled_random_walks_stay_shrunk_across_seeds() -> None:
    """Wave 1 review Fix 1: _compute_trust ctrl_trust stays 0.0 across 10 seeds of
    both quiet-stretch i.i.d. random walks and AR(1)-velocity random walks."""
    from echo.fusion import _compute_trust  # pyright: ignore[reportPrivateUsage]

    # 1. Quiet-stretch i.i.d. random walk (10 seeds): full trust == 0.0 on 10/10 seeds
    for seed in range(10):
        rng = np.random.default_rng(100 + seed)
        m = CoupledForecaster(capacity=4, backend="numba")
        m.register("rw", "real", role="state")
        m.register("u", "binary", role="control")
        x = 50.0
        for t in range(700):
            u = 1.0 if (t < 400 and (t // 20) % 2 == 0) else 0.0
            if t < 400:
                x += float(rng.normal(0.0, 0.25))
            m.observe(t, {"rw": x, "u": u})
        j = m.registry["rw"]
        tr = _compute_trust(
            m.fusion,
            j,
            0,
            4,
            m.base.roles,
            float(m.base.state.scale[j]),
            float(m.base.state.high[j] - m.base.state.low[j]),
            int(m.fusion.rate_labels[j]) >= 60,
            int(m.fusion.eq_labels[j]) >= 60,
        )
        assert tr == 0.0
        r_on = m.rollout({"u": 1.0}).at(30)["rw"]
        r_off = m.rollout({"u": 0.0}).at(30)["rw"]
        assert r_on is not None and r_off is not None
        assert abs(r_on - r_off) < 1e-9

    # 2. AR(1)-velocity random walk (10 seeds): ctrl_trust z-stat stays below 6.0 on 10/10 seeds
    for seed in range(10):
        rng = np.random.default_rng(200 + seed)
        m = CoupledForecaster(capacity=4, backend="numba")
        m.register("rw", "real", role="state")
        m.register("u", "binary", role="control")
        x, v = 50.0, 0.0
        for t in range(600):
            u = 1.0 if (t % 60) < 30 else 0.0
            v = 0.92 * v + float(rng.normal(0.0, 0.08))
            x += v
            m.observe(t, {"rw": x, "u": u})
        j = m.registry["rw"]
        s = m.fusion
        sc_j = float(m.base.state.scale[j])
        span_j = float(m.base.state.high[j] - m.base.state.low[j])
        p0 = float(s.rate_precision[j, 1 + j, 1 + j])
        sig_n = max(
            float(s.step_speed[j]),
            float(s.dist_scale[j]) / sc_j if int(s.dist_count[j]) > 0 else 0.0,
            float(s.shadow_err[j]) / (30.0 * sc_j),
            0.02 * (span_j / sc_j),
            1e-4,
        )
        max_z = 0.0
        for col in (2, 6):
            pc = float(s.rate_precision[j, col, col])
            if pc > 1e-12 and pc < 0.5 * p0:
                max_z = max(max_z, abs(float(s.rate_weights[j, col])) / (sig_n * math.sqrt(pc)))
        assert max_z < 6.0


def test_novel_control_after_idle_does_not_freeze_rls_on_fast_channel() -> None:
    """Wave 1 review Fix 4: activating a novel control u2=1.0 after 300 idle ticks
    on a fast-actuated channel keeps dist_prob < 0.5 and learns u2 cleanly across
    NumPy and Numba."""
    models = {bk: CoupledForecaster(capacity=6, backend=bk) for bk in ("numpy", "numba")}
    for m in models.values():
        m.register("fast", "real", role="state")
        m.register("u1", "binary", role="control")
        m.register("u2", "binary", role="control")

    fast = 68.0
    for t in range(800):
        u1 = 1.0 if (t < 500 and (t % 60) < 15) else 0.0
        fast += 0.35 * ((116.0 if u1 > 0.5 else 68.0) - fast)
        for m in models.values():
            m.observe(t, {"fast": round(fast, 3), "u1": u1, "u2": 0.0})

    max_dp = {"numpy": 0.0, "numba": 0.0}
    for k in range(15):
        t = 800 + k
        fast += 0.35 * (130.0 - fast)
        for bk, m in models.items():
            m.observe(t, {"fast": round(fast, 3), "u1": 0.0, "u2": 1.0})
            jf = m.registry["fast"]
            max_dp[bk] = max(max_dp[bk], float(m.fusion.dist_prob[jf]))

    for bk, m in models.items():
        jf = m.registry["fast"]
        ju2 = m.registry["u2"]
        assert max_dp[bk] < 0.5
        w_u2 = float(m.fusion.rate_weights[jf, 1 + ju2]) + float(
            m.fusion.rate_weights[jf, 1 + 6 + ju2]
        )
        assert w_u2 > 0.35

    m_np, m_nb = models["numpy"], models["numba"]
    np.testing.assert_allclose(
        m_np.fusion.rate_weights[m_np.registry["fast"]],
        m_nb.fusion.rate_weights[m_nb.registry["fast"]],
        rtol=0.0,
        atol=1e-11,
    )
    assert max_dp["numpy"] == pytest.approx(max_dp["numba"], abs=1e-12)


def test_admit_scale_invariant_absurd_cap_and_zero_baseline_ramp() -> None:
    """Wave 1 Fix 2: small-unit channels reject multi-tick ~800x scale glitches
    cleanly without poisoning base.high, while zero-baseline ramps (0 -> 800)
    admit cleanly across both NumPy and Numba backends."""
    models = {bk: CoupledForecaster(capacity=4, backend=bk) for bk in ("numpy", "numba")}
    for m in models.values():
        m.register("small_sig", "real", role="state")
        m.register("zero_ramp", "real", role="exogenous")

    rng = np.random.default_rng(91)
    # 1. Warm up small_sig in [0.05, 0.85] and zero_ramp flat at 0.0
    for t in range(120):
        sv = 0.45 + 0.30 * math.sin(2.0 * math.pi * t / 30.0) + float(rng.normal(0.0, 0.01))
        for m in models.values():
            m.observe(t, {"small_sig": round(sv, 4), "zero_ramp": 0.0})

    # 2. Inject a sustained 50-tick 75..100 glitch on small_sig (~800x scale)
    for k in range(50):
        t = 120 + k
        glitch = 75.0 + 25.0 * ((k % 7) / 6.0)
        for m in models.values():
            m.observe(t, {"small_sig": glitch, "zero_ramp": 0.0})

    for m in models.values():
        js = m.registry["small_sig"]
        assert float(m.base.state.high[js]) < 1.0
        assert float(m.fusion.xhat[js]) < 1.0
        assert int(m.extra.rejected_extreme[js]) >= 50

    # 3. Sunrise ramp from 0.0 -> 0.5 -> 2 -> 8 -> 25 -> 100 -> 800 on zero_ramp
    # (multiple ticks per stage to mirror realistic smooth ramp)
    ramp_vals = [0.5, 1.0, 2.0, 4.0, 8.0, 15.0, 25.0, 50.0, 100.0, 200.0, 400.0, 600.0, 800.0]
    t = 170
    for rv in ramp_vals:
        for _ in range(6):
            sv = 0.45 + 0.30 * math.sin(2.0 * math.pi * t / 30.0)
            for m in models.values():
                m.observe(t, {"small_sig": round(sv, 4), "zero_ramp": rv})
            t += 1

    m_np, m_nb = models["numpy"], models["numba"]
    jz = m_np.registry["zero_ramp"]
    assert float(m_np.fusion.xhat[jz]) == pytest.approx(800.0, abs=1e-6)
    assert float(m_nb.fusion.xhat[jz]) == pytest.approx(800.0, abs=1e-6)
    assert float(m_np.base.state.high[jz]) == pytest.approx(800.0, abs=1e-6)
    assert int(m_np.extra.rejected_extreme[jz]) == int(m_nb.extra.rejected_extreme[jz])
    assert m_np.predict(10) == pytest.approx(m_nb.predict(10), abs=1e-11)



@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_multi_control_fast_channel_bootstrap_rollout_not_clipped(backend: str) -> None:
    """A fast state driven jointly by three always-coincident controls, started after an idle
    stretch, must roll out the combined response: the rate cap sums the per-control gains
    instead of scaling only the largest share (Wave 1 reached 94% of truth here)."""
    import echo._fast as acceleration

    if backend == "numba" and not acceleration.available():
        pytest.skip("numba backend unavailable")
    rng = np.random.default_rng(7)
    m = CoupledForecaster(capacity=8, backend=backend)
    m.register("room", "real", role="state")
    m.register("supply", "real", role="state")
    m.register("heat", "binary", role="control")
    m.register("fan", "binary", role="control")
    m.register("aux", "binary", role="control")
    room, sup = 68.0, 66.0
    idle = 240
    for t in range(3000):
        on = t >= idle and ((t - idle) // 20) % 3 == 0
        sup += (66.0 + 50.0 * on - sup) / 4.0 + float(rng.normal(0.0, 0.05))
        room += (sup - room) * 0.004 - (room - 60.0) * 0.002 + float(rng.normal(0.0, 0.01))
        m.observe(
            t,
            {
                "room": round(room, 2),
                "supply": round(sup, 3),
                "heat": float(on),
                "fan": float(on),
                "aux": float(on),
            },
        )
    on20 = m.rollout({"heat": 1.0, "fan": 1.0, "aux": 1.0}).at(20.0)["supply"]
    off20 = m.rollout({"heat": 0.0, "fan": 0.0, "aux": 0.0}).at(20.0)["supply"]
    assert on20 is not None and off20 is not None
    s_on = s_off = sup
    for _ in range(20):
        s_on += (116.0 - s_on) / 4.0
        s_off += (66.0 - s_off) / 4.0
    assert on20 - off20 >= 0.955 * (s_on - s_off)
