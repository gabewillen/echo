"""Tests for the coupled layer (:mod:`echo.coupled`) - the public ECHO stack."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from echo import CoupledForecaster, EnsembleForecaster, ForecastError
from echo.coupled import NPOOL, admit, allocate_state, n_context
from echo.whatif import INPUT_OFFSET, LAGS, NS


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
    with pytest.raises(ValueError, match="unsupported horizon"):
        m.error(-1)
    with pytest.raises(ValueError, match="unsupported horizon"):
        m.error(9999)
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
    assert m.resp is None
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
    # Default model does not allocate legacy whatif; retiring a binary input
    # clears its fusion columns and leaves resp unallocated.
    assert m.resp is None
    m.retire("u")
    assert np.all(m.fusion.rate_weights[:, 1 + ju] == 0.0)
    assert np.all(m.fusion.rate_weights[:, 1 + d + ju] == 0.0)

    # When adjust_labels=True allocates legacy whatif, retire clears it too.
    m_adj = CoupledForecaster(d, adjust_labels=True)
    m_adj.register("a", "real")
    m_adj.register("u", "binary")
    for t in range(40):
        m_adj.observe(t, {"a": 70.0 + 0.1 * t, "u": int((t // 10) % 2)})
    ju_adj = m_adj.registry["u"]
    m_adj.retire("u")
    assert m_adj.resp is not None
    assert np.all(m_adj.resp.held_levels[:, ju_adj] == 0.0)
    for k in range(1 + NS):
        assert np.all(m_adj.resp.weights[:, :, INPUT_OFFSET + k * d + ju_adj] == 0.0)


def test_default_model_omits_whatif_for_compact_ram_and_checkpoints(tmp_path: Path) -> None:
    """Default CoupledForecaster runs all counterfactuals on echo.fusion and
    shares per-horizon coupled precision (H, F, F) for compact RAM."""
    m = CoupledForecaster(32)
    assert m.resp is None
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
    assert loaded.resp is None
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
    old_wi_f = (1 + NS) * (1 + d)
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
        name = k.replace("ens_", "b_", 1).replace("cpl_", "e_", 1).replace("rsp_", "r_", 1)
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
        elif name == "r_W":
            v = np.zeros((d, len(LAGS), old_wi_f))
        elif name == "r_P":
            v = np.zeros((d, len(LAGS), old_wi_f, old_wi_f))
        legacy[name] = v
    meta.update(format="coupled4g", format_version=8)
    legacy["metadata"] = np.array(json.dumps(meta))
    with (tmp_path / "lab.npz").open("wb") as fh:
        np.savez_compressed(fh, **legacy)
    loaded = CoupledForecaster.load(tmp_path / "lab.npz")
    assert loaded.predict(40) == m.predict(40)
    # Continues learning cleanly after legacy migration
    loaded.observe(40, {"x": 70.45})
    assert loaded.predict(40)["x"] is not None
