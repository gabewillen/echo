"""Tests for cross-channel state fusion (:mod:`echo.fusion`) integrated in ECHO."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from echo import CoupledForecaster, FusionState


def _trained_two_theta_model(minutes: int = 360) -> CoupledForecaster:
    """Two coupled real channels + one binary actuator driving ``x`` upward when on."""
    m = CoupledForecaster(6)
    m.register("x", "real")
    m.register("y", "real")
    m.register("u", "binary")
    rng = np.random.default_rng(42)
    x, y, u = 68.0, 66.0, 0
    for t in range(minutes):
        if t % 20 == 0:
            u = 1 - u
        y += 0.015 * np.sin(t / 35.0) + rng.normal(0, 0.005)
        x += (0.08 if u else -0.04) + 0.015 * (y - x) + rng.normal(0, 0.005)
        m.observe(t, {"x": round(x, 3), "y": round(y, 3), "u": u})
    return m


def test_fusion_state_attached_and_live_predict_zero_exact() -> None:
    m = _trained_two_theta_model(minutes=120)
    assert isinstance(m.fusion, FusionState)
    prev_x = m.predict(0.0)["x"]
    prev_y = m.predict(0.0)["y"]
    assert prev_x is not None and prev_y is not None
    next_x = round(prev_x + 0.03, 3)
    next_y = round(prev_y - 0.01, 3)
    m.observe(120, {"x": next_x, "y": next_y, "u": 1})
    p0 = m.predict(0.0)
    assert p0["x"] == pytest.approx(next_x, abs=0.0)
    assert p0["y"] == pytest.approx(next_y, abs=0.0)
    assert p0["x"] == pytest.approx(float(m.base.state.last[m.registry["x"]]), abs=0.0)
    assert m.state_bytes > 0


def test_fusion_propagates_silent_channel_by_binary_actuator() -> None:
    """When ``x`` goes silent, ``predict(0)``, ``predict(40)``, and ``predict_from``
    propagate in the learned direction of the live binary actuator ``u``."""
    base_hi = _trained_two_theta_model(minutes=360)
    base_lo = _trained_two_theta_model(minutes=360)
    start_x = base_hi.predict(0.0)["x"]
    assert start_x is not None

    for t in range(360, 450):
        # Silence x for 90 minutes while holding u=1 vs u=0
        base_hi.observe(t, {"y": 66.0, "u": 1})
        base_lo.observe(t, {"y": 66.0, "u": 0})

    p0_hi = base_hi.predict(0.0)["x"]
    p0_lo = base_lo.predict(0.0)["x"]
    p40_hi = base_hi.predict(40.0)["x"]
    p40_lo = base_lo.predict(40.0)["x"]
    base_arm = base_hi.predict(0.0, arm="base")["x"]
    assert p0_hi is not None and p0_lo is not None
    assert p40_hi is not None and p40_lo is not None
    assert base_arm == pytest.approx(start_x, abs=0.0)  # base arm remains unshifted
    assert p0_hi > start_x + 0.5
    assert p0_lo < start_x - 0.5
    assert p0_hi > p0_lo + 1.5
    assert p40_hi > p40_lo + 1.5

    # predict_from starts at the fused anchor when silent
    path = base_hi.predict_from({"u": 0})["x"]
    assert path is not None and path[0] == (0, p0_hi)


def test_fusion_tracks_correlated_real_neighbor_during_outage() -> None:
    """A silent real channel tracks a correlated live real neighbor via fusion."""
    m = CoupledForecaster(4)
    m.register("x", "real")
    m.register("y", "real")
    rng = np.random.default_rng(11)
    for t in range(420):
        y = 65.0 + 3.0 * np.sin(t / 40.0)
        x = y + 2.0 + rng.normal(0, 0.02)
        m.observe(t, {"x": round(x, 3), "y": round(y, 3)})

    last_x = m.predict(0.0)["x"]
    assert last_x is not None
    # Silence x for 180 minutes while y climbs steadily by +4.0
    errs_fused: list[float] = []
    errs_frozen: list[float] = []
    y0 = m.predict(0.0)["y"]
    assert y0 is not None
    for k in range(1, 181):
        y_now = y0 + 4.0 * (k / 180.0)
        x_true = y_now + 2.0
        m.observe(419 + k, {"y": round(y_now, 3)})
        pred = m.predict(0.0)["x"]
        assert pred is not None
        errs_fused.append(abs(pred - x_true))
        errs_frozen.append(abs(last_x - x_true))
    assert float(np.mean(errs_fused)) < 0.65 * float(np.mean(errs_frozen))


def test_fusion_single_channel_outage_stays_bounded() -> None:
    """With no other live channels, a silent channel stays finite and bounded."""
    m = CoupledForecaster(4)
    m.register("solo", "real")
    for t in range(150):
        m.observe(t, {"solo": 70.0 + 0.5 * np.sin(t / 15.0)})
    for t in range(150, 450):
        m.observe(t, {})
    val = m.predict(0.0)["solo"]
    assert val is not None and np.isfinite(val)
    lo = float(m.base.state.low[0]) - 4.0 * float(m.base.state.scale[0])
    hi = float(m.base.state.high[0]) + 4.0 * float(m.base.state.scale[0])
    assert lo - 1e-9 <= val <= hi + 1e-9


def test_admit_age_aware_recovery_and_spike_rejection() -> None:
    """After a multi-hour outage, legitimate drift is admitted immediately (0-min lag),
    while an extreme post-outage spike is still rejected."""
    m = _trained_two_theta_model(minutes=300)
    # 240-minute outage on x while u=1 kappas the theta
    for t in range(300, 540):
        m.observe(t, {"y": 66.5, "u": 1})
    # Extreme spike on return must be rejected
    m.observe(540, {"x": 1e6, "y": 66.5, "u": 1})
    assert int(m.extra.rejected_extreme[m.registry["x"]]) >= 1
    p_after_spike = m.predict(0.0)["x"]
    assert p_after_spike is not None and p_after_spike < 200.0
    # Legitimate post-outage reading (+10 above pre-outage last) must snap immediately
    recovered = float(m.base.state.last[m.registry["x"]]) + 10.0
    m.observe(541, {"x": recovered, "y": 66.5, "u": 1})
    assert m.predict(0.0)["x"] == pytest.approx(recovered, abs=0.0)


def test_fusion_retire_clears_target_and_predictor_columns() -> None:
    d = 6
    m = _trained_two_theta_model(minutes=200)
    jy = m.registry["y"]
    ju = m.registry["u"]
    m.retire("y")
    assert np.isnan(m.fusion.xhat[jy])
    assert np.all(m.fusion.rate_weights[jy, :] == 0.0)
    assert np.all(m.fusion.eq_weights[jy, :] == 0.0)
    assert np.all(m.fusion.rate_weights[:, 1 + jy] == 0.0)
    assert np.all(m.fusion.rate_weights[:, 1 + d + jy] == 0.0)
    assert np.all(m.fusion.eq_weights[:, 1 + jy] == 0.0)
    m.retire("u")
    assert np.all(m.fusion.rate_weights[:, 1 + ju] == 0.0)


@pytest.mark.integration
def test_fusion_checkpoint_roundtrip_and_v3_v2_migration(tmp_path: Path) -> None:
    m = _trained_two_theta_model(minutes=240)
    # Put x into an active outage before saving
    for t in range(240, 280):
        m.observe(timestamp=t, observations={"y": 66.5, "u": 1})
    current = tmp_path / "current.npz"
    m.save(path=current)
    with np.load(file=current, allow_pickle=False) as z:
        meta = json.loads(str(z["metadata"]))
        assert meta["format_version"] == 5
        raw_arrays: dict[str, Any] = {k: z[k] for k in z.files}

    # Exact current roundtrip during ongoing outage
    reloaded = CoupledForecaster.load(path=current)
    for dt in (0, 10, 40, 240):
        assert reloaded.predict(delta_t=dt) == pytest.approx(m.predict(delta_t=dt), abs=0.0)
    for t in range(280, 300):
        obs = {"y": 66.6, "u": 1}
        m.observe(timestamp=t, observations=obs)
        reloaded.observe(timestamp=t, observations=obs)
    assert reloaded.predict(delta_t=0.0) == pytest.approx(m.predict(delta_t=0.0), abs=0.0)
    assert reloaded.predict(delta_t=40.0) == pytest.approx(m.predict(delta_t=40.0), abs=0.0)

    # Synthetic v3 checkpoint before disturbance inference and scale encoding.
    v3_arrays = {
        k: v
        for k, v in raw_arrays.items()
        if not k.startswith("fus_dist_") and k != "ens_issued_scale"
    }
    v3_meta = dict(meta)
    v3_meta["format_version"] = 3
    v3_arrays["metadata"] = np.array(json.dumps(v3_meta))
    p3 = tmp_path / "v3.npz"
    with p3.open("wb") as fh:
        np.savez_compressed(file=fh, **v3_arrays)
    migrated_v3 = CoupledForecaster.load(path=p3)
    assert np.all(migrated_v3.fusion.dist_prob == 0.0)
    assert np.all(migrated_v3.fusion.dist_count == 0)
    assert migrated_v3.predict(delta_t=0.0)["x"] == pytest.approx(
        float(raw_arrays["fus_xhat"][migrated_v3.registry["x"]]), abs=0.0
    )

    # Synthetic v2 checkpoint (no fus_* arrays) migrates cleanly via seed_from_base
    v2_arrays = {k: v for k, v in v3_arrays.items() if not k.startswith("fus_")}
    v2_meta = dict(meta)
    v2_meta["format_version"] = 2
    v2_arrays["metadata"] = np.array(json.dumps(v2_meta))
    p2 = tmp_path / "v2.npz"
    with p2.open("wb") as fh:
        np.savez_compressed(file=fh, **v2_arrays)
    migrated = CoupledForecaster.load(path=p2)
    assert migrated.fusion.xhat[migrated.registry["x"]] == pytest.approx(
        migrated.base.state.last[migrated.registry["x"]]
    )
    migrated.observe(timestamp=280, observations={"x": 70.0, "y": 66.6, "u": 1})
    assert migrated.predict(delta_t=0.0)["x"] == pytest.approx(70.0, abs=0.0)


@pytest.mark.integration
def test_fusion_checkpoint_early_v3_backward_compatibility(tmp_path: Path) -> None:
    """Earlier v3 checkpoints lacking optional adaptive fusion stat arrays load cleanly."""
    m = _trained_two_theta_model(minutes=240)
    for t in range(240, 260):
        m.observe(timestamp=t, observations={"y": 66.5, "u": 1})
    p_full = tmp_path / "full.npz"
    m.save(path=p_full)

    optional_keys = {
        "fus_step_speed",
        "fus_obs_mean",
        "fus_eq_err",
        "fus_eq_mad",
        "fus_shadow_xhat",
        "fus_shadow_anchor",
        "fus_shadow_age",
        "fus_shadow_err",
        "fus_shadow_frz",
        "fus_shadow_count",
        "fus_shadow_long_xhat",
        "fus_shadow_long_age",
        "fus_shadow_age_err",
        "fus_shadow_age_count",
        "fus_dist_prob",
        "fus_dist_drift",
        "fus_dist_scale",
        "fus_dist_count",
        "fus_dist_cusum_pos",
        "fus_dist_cusum_neg",
        "fus_dist_bias",
        "ens_issued_scale",
        "cpl_pending_buffer",
        "cpl_pending_count",
        "ens_period",
        "ens_period_score",
    }
    with np.load(file=p_full, allow_pickle=False) as z:
        assert optional_keys.issubset(set(z.files))
        meta = json.loads(str(z["metadata"]))
        meta["format_version"] = 3
        early_v3: dict[str, Any] = {k: z[k] for k in z.files if k not in optional_keys}
        early_v3["metadata"] = np.array(json.dumps(meta))

    p_early = tmp_path / "v3_early.npz"
    with p_early.open("wb") as fh:
        np.savez_compressed(file=fh, **early_v3)

    reloaded = CoupledForecaster.load(path=p_early)
    assert reloaded.predict(delta_t=0.0)["x"] == pytest.approx(m.predict(delta_t=0.0)["x"], abs=0.0)
    assert np.all(reloaded.fusion.step_speed == 0.0)
    assert np.all(np.isnan(reloaded.fusion.obs_mean))
    # Subsequent live and silent steps succeed and populate the new stats cleanly
    cur_x = reloaded.predict(delta_t=0.0)["x"]
    assert cur_x is not None
    next_x = round(cur_x + 0.1, 3)
    reloaded.observe(timestamp=260, observations={"x": next_x, "y": 66.6, "u": 1})
    assert reloaded.predict(delta_t=0.0)["x"] == pytest.approx(next_x, abs=0.0)
    assert np.isfinite(reloaded.fusion.obs_mean[reloaded.registry["x"]])
    reloaded.observe(timestamp=261, observations={"y": 66.7, "u": 1})
    p_silent = reloaded.predict(delta_t=0.0)["x"]
    assert p_silent is not None and np.isfinite(p_silent)


def test_fusion_asymmetric_physical_floor_prevents_blowout() -> None:
    """A right-skewed floor-bounded signal (e.g. CO2 / power) does not drift far below
    its observed physical floor during an extended idle-regime outage."""
    m = CoupledForecaster(6)
    m.register("floor_sig", "real")
    m.register(name="psi", kind="real")
    m.register("occ", "binary")
    rng = np.random.default_rng(7)
    val = 420.0
    for t in range(1800):
        # Occupied ~18% of the time -> right-skewed distribution hugging 410 floor
        occ = 1 if (t % 300) < 55 else 0
        target = 1250.0 if occ else 410.0
        val += 0.08 * (target - val) + rng.normal(0.0, 2.0)
        val = max(410.0, val)
        psi = 20.0 + 0.004 * (val - 410.0) + rng.normal(loc=0.0, scale=0.05)
        m.observe(
            timestamp=t, observations={"floor_sig": round(val, 2), "psi": round(psi, 3), "occ": occ}
        )

    lo_obs = float(m.base.state.low[m.registry["floor_sig"]])
    sc_obs = float(m.base.state.scale[m.registry["floor_sig"]])
    # Long idle outage: occ=0 and psi slightly rho -> naive symmetric clamp would dive to lo - 4*sc
    min_pred = float("inf")
    for t in range(1800, 2400):
        m.observe(timestamp=t, observations={"psi": 19.6, "occ": 0})
        p = m.predict(0.0)["floor_sig"]
        assert p is not None and np.isfinite(p)
        min_pred = min(min_pred, p)
    # Asymmetric floor clamp keeps predictions tightly anchored near the physical floor
    assert min_pred >= lo_obs - 0.5 * sc_obs


def test_fusion_coarse_cadence_and_high_dynamic_range_tracking() -> None:
    """Coarse-cadence streams with large per-step jumps and wide dynamic range
    (> 15 * initial scale) adapt both rate cap and equilibrium pull cleanly."""
    m = CoupledForecaster(6)
    m.register("target", "real")
    m.register("driver_a", "real")
    m.register("driver_b", "real")
    rng = np.random.default_rng(19)
    # Start near a small initial value (small base.scale) and oscillate smoothly across wide span
    for t in range(1000):
        phase = t / 12.0  # fast cadence (~75 steps/cycle, like 10m-1h telemetry)
        a = 15.0 + 12.0 * np.sin(phase) + rng.normal(0.0, 0.05)
        b = 50.0 - 16.0 * np.cos(phase) + rng.normal(0.0, 0.1)
        y = 1.15 * a - 0.25 * b + 1.0 + rng.normal(0.0, 0.08)
        m.observe(t, {"target": round(y, 3), "driver_a": round(a, 3), "driver_b": round(b, 3)})

    j_t = m.registry["target"]
    span = float(m.base.state.high[j_t] - m.base.state.low[j_t])
    assert span > 15.0 * float(m.base.state.scale[j_t])

    last_live = m.predict(0.0)["target"]
    assert last_live is not None
    y_true: list[float] = []
    y_fused: list[float] = []
    y_frozen: list[float] = []
    for t in range(1000, 1180):
        phase = t / 12.0
        a = 15.0 + 12.0 * np.sin(phase) + rng.normal(0.0, 0.05)
        b = 50.0 - 16.0 * np.cos(phase) + rng.normal(0.0, 0.1)
        y = 1.15 * a - 0.25 * b + 1.0
        m.observe(t, {"driver_a": round(a, 3), "driver_b": round(b, 3)})
        p = m.predict(0.0)["target"]
        assert p is not None and np.isfinite(p)
        y_true.append(y)
        y_fused.append(p)
        y_frozen.append(last_live)

    mae_fused = float(np.mean(np.abs(np.array(y_fused) - np.array(y_true))))
    mae_frozen = float(np.mean(np.abs(np.array(y_frozen) - np.array(y_true))))
    corr = float(np.corrcoef(y_true, y_fused)[0, 1])
    assert mae_fused < 0.25 * mae_frozen
    assert corr > 0.90


def test_fusion_numpy_numba_parity_adaptive_and_asymmetric() -> None:
    """Python and Numba fusion kernels match bit-for-bit across adaptive cadence,
    skill tracking, and asymmetric boundary clamping."""
    import echo._fast as acceleration

    if not acceleration.available():
        pytest.skip("numba backend unavailable")

    m_py = CoupledForecaster(6, backend="numpy")
    m_nb = CoupledForecaster(6, backend="numba")
    for m in (m_py, m_nb):
        m.register("fast", "real")
        m.register("skew", "real")
        m.register("drv", "real")
        m.register("u", "binary")

    rng = np.random.default_rng(123)
    skew = 415.0
    for t in range(420):
        u = 1 if (t % 120) < 20 else 0
        drv = 10.0 + (0.0 if t < 50 else 15.0 * np.sin(t / 10.0)) + rng.normal(0.0, 0.1)
        fast = 2.0 * drv + 5.0 + rng.normal(0.0, 0.1)
        skew = max(410.0, skew + 0.1 * ((950.0 if u else 410.0) - skew) + rng.normal(0.0, 1.5))
        obs: dict[str, float | None]
        if t < 320:
            obs = {
                "fast": round(fast, 3),
                "skew": round(skew, 3),
                "drv": round(drv, 3),
                "u": float(u),
            }
        else:
            obs = {"drv": round(drv, 3), "u": 0.0}
        m_py.observe(t, obs)
        m_nb.observe(t, obs)

    for dt in (0.0, 40.0, 240.0):
        assert m_py.predict(dt) == pytest.approx(m_nb.predict(dt), abs=1e-11)
    for arr_name in (
        "xhat",
        "step_speed",
        "obs_mean",
        "eq_err",
        "eq_mad",
        "shadow_xhat",
        "shadow_anchor",
        "shadow_err",
        "shadow_frz",
        "shadow_long_xhat",
        "shadow_age_err",
    ):
        np.testing.assert_allclose(
            getattr(m_py.fusion, arr_name),
            getattr(m_nb.fusion, arr_name),
            rtol=0.0,
            atol=1e-11,
            equal_nan=True,
        )


def test_fusion_predictability_gate_shrinks_uncoupled_channel_toward_persistence() -> None:
    """When a channel is driven by an unobserved independent process, online
    shadow-blackout validation shrinks silent drift toward Frozen persistence."""
    m = CoupledForecaster(6)
    for name in ("indep", "peer1", "peer2"):
        m.register(name, "real")
    rng = np.random.default_rng(42)
    x0, x1, x2 = 50.0, 20.0, 80.0
    for t in range(900):
        x0 += float(rng.normal(0.0, 0.15))
        x1 += 0.25 * float(np.sin(t / 18.0)) + float(rng.normal(0.0, 0.1))
        x2 -= 0.20 * float(np.cos(t / 25.0)) + float(rng.normal(0.0, 0.1))
        m.observe(t, {"indep": round(x0, 3), "peer1": round(x1, 3), "peer2": round(x2, 3)})

    j0 = m.registry["indep"]
    assert int(m.fusion.shadow_count[j0]) >= 60
    anchor = float(m.fusion.xhat[j0])
    max_drift = 0.0
    for t in range(900, 1100):
        # Peers swing wildly during outage of indep
        x1 += 1.0 * float(np.sin(t / 8.0))
        x2 -= 1.0 * float(np.cos(t / 9.0))
        m.observe(t, {"peer1": round(x1, 3), "peer2": round(x2, 3)})
        pred = m.predict(0.0)["indep"]
        assert pred is not None
        max_drift = max(max_drift, abs(pred - anchor))
    # Should stay tightly anchored near persistence instead of wandering with peers
    assert max_drift < 0.25


def test_fusion_static_algebraic_boost_tracks_fast_waves_tightly() -> None:
    """On an unactuated high-skill algebraic sensor array, dynamic eq_pull relaxes
    smoothly to track fast swings tightly without needing a static-mode knob."""
    import echo._fast as acceleration

    m_py = CoupledForecaster(6, backend="numpy")
    m_nb = CoupledForecaster(capacity=6, backend="numba") if acceleration.available() else None
    models = (m_py, m_nb) if m_nb is not None else (m_py,)
    for m in models:
        m.register("target", "real")
        m.register("peer", "real")
    rng = np.random.default_rng(17)
    for t in range(500):
        peer = 10.0 + 8.0 * float(np.sin(2.0 * np.pi * t / 24.0)) + float(rng.normal(0.0, 0.1))
        tgt = 2.5 * peer - 3.0 + float(rng.normal(0.0, 0.15))
        for m in models:
            m.observe(t, {"target": round(tgt, 3), "peer": round(peer, 3)})

    errs_py: list[float] = []
    errs_frz: list[float] = []
    anchor = float(m_py.fusion.xhat[m_py.registry["target"]])
    for t in range(500, 620):
        peer = 10.0 + 10.0 * float(np.sin(2.0 * np.pi * t / 24.0))
        tgt = 2.5 * peer - 3.0
        for m in models:
            m.observe(t, {"peer": round(peer, 3)})
        p_py = m_py.predict(0.0)["target"]
        assert p_py is not None
        if m_nb is not None:
            p_nb = m_nb.predict(delta_t=0.0)["target"]
            assert p_nb is not None
            assert p_py == pytest.approx(p_nb, abs=1e-9)
        errs_py.append(abs(p_py - tgt))
        errs_frz.append(abs(anchor - tgt))
    # Tight instantaneous tracking (>92% MAE reduction vs Frozen)
    assert float(np.mean(errs_py)) < 0.08 * float(np.mean(errs_frz))
