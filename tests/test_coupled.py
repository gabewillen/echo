"""Tests for the coupled layer (:mod:`echo.coupled`) - the public ECHO stack."""

from __future__ import annotations

import json
import math
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import echo._fast as acceleration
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
from echo.ensemble import state_arrays as ensemble_state_arrays

_BACKENDS = ("numpy", "numba") if acceleration.available() else ("numpy",)


def test_exported_result_constructors_reject_invalid_states() -> None:
    assert ForecastError(residual=None, uncertainty=0.0, z_score=None).z_score is None
    assert ForecastError(residual=0.0, uncertainty=0.0, z_score=0.0).residual == 0.0
    with pytest.raises(ValueError, match="uncertainty"):
        ForecastError(residual=None, uncertainty=-1.0, z_score=None)
    with pytest.raises(ValueError, match="together"):
        ForecastError(residual=None, uncertainty=1.0, z_score=1.0)
    with pytest.raises(ValueError, match="together"):
        ForecastError(residual=1.0, uncertainty=1.0, z_score=None)
    with pytest.raises(ValueError, match="finite"):
        ForecastError(residual=math.nan, uncertainty=1.0, z_score=1.0)

    with pytest.raises(ValueError, match="inconsistent"):
        ForecastError(residual=5.0, uncertainty=2.0, z_score=0.0)
    with pytest.raises(ValueError, match="sign"):
        ForecastError(residual=1.0, uncertainty=1.0, z_score=-1.0)
    assert ForecastError(residual=2.0, uncertainty=2.0, z_score=1.0).z_score == 1.0

    assert (
        fs.DisturbanceEstimate(
            probability=0.5, drift=0.0, active=False, innovation_scale=0.0
        ).probability
        == 0.5
    )
    with pytest.raises(ValueError, match="probability"):
        fs.DisturbanceEstimate(probability=math.nan, drift=0.0, active=False, innovation_scale=1.0)
    with pytest.raises(ValueError, match="probability"):
        fs.DisturbanceEstimate(probability=1.1, drift=0.0, active=False, innovation_scale=1.0)
    with pytest.raises(ValueError, match="drift"):
        fs.DisturbanceEstimate(probability=0.5, drift=math.inf, active=False, innovation_scale=1.0)
    with pytest.raises(ValueError, match="innovation_scale"):
        fs.DisturbanceEstimate(probability=0.5, drift=0.0, active=False, innovation_scale=-1.0)


def point[K](d: dict[K, float | None], name: K) -> float:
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
    models = {bk: CoupledForecaster(capacity=4, backend=bk) for bk in _BACKENDS}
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
    if "numba" in models:
        for dt in (0, 10, 40):
            assert models["numpy"].predict(delta_t=dt)["x"] == pytest.approx(
                models["numba"].predict(delta_t=dt)["x"], rel=1e-6, abs=1e-9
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
    models = {bk: CoupledForecaster(capacity=4, backend=bk) for bk in _BACKENDS}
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

    # The simultaneous drop on two channels requires a second confirming report.
    for m in models.values():
        m.observe(130, {"a": 15.0, "b": 15.0, "u": 1})
    assert abs(point(models["numpy"].predict(0), "a") - 50.0) < 5.0
    for m in models.values():
        m.observe(131, {"a": 15.1, "b": 15.1, "u": 1})
    assert point(models["numpy"].predict(0), "a") == pytest.approx(15.1, abs=1e-6)
    if "numba" in models:
        assert point(d=models["numba"].predict(delta_t=0), name="a") == pytest.approx(
            15.1, abs=1e-6
        )

        # Parity across horizons
        for dt in (0, 10, 40):
            assert models["numpy"].predict(delta_t=dt)["a"] == pytest.approx(
                models["numba"].predict(delta_t=dt)["a"], rel=1e-6, abs=1e-9
            )


@pytest.mark.integration
def test_coupled_multiscale_ewma_retire_checkpoint_and_parity(tmp_path: Path) -> None:
    """Multi-scale EWMA momentum tracks updates, clears cleanly on retire(),
    maintains NumPy<->Numba parity, and loads early-v3 checkpoints without
    ewma_fast/ewma_slow."""
    models = {bk: CoupledForecaster(capacity=4, backend=bk) for bk in _BACKENDS}
    for m in models.values():
        m.register(name="a", kind="real")
        m.register(name="b", kind="real")
    for t in range(180):
        a = 10.0 + 12.0 * np.sin(2.0 * np.pi * t / 24.0)
        b = 5.0 + 6.0 * np.cos(2.0 * np.pi * t / 24.0)
        for m in models.values():
            m.observe(timestamp=t, observations={"a": float(a), "b": float(b)})

    m_np = models["numpy"]
    assert np.all(np.isfinite(m_np.extra.ewma_fast[:2]))
    assert np.all(np.isfinite(m_np.extra.ewma_slow[:2]))
    if (m_nb := models.get("numba")) is not None:
        np.testing.assert_allclose(m_np.extra.ewma_fast[:2], m_nb.extra.ewma_fast[:2], rtol=1e-12)
        np.testing.assert_allclose(m_np.extra.ewma_slow[:2], m_nb.extra.ewma_slow[:2], rtol=1e-12)
        for dt in (10, 40, 120, 480):
            assert m_np.predict(delta_t=dt)["a"] == pytest.approx(
                m_nb.predict(delta_t=dt)["a"], rel=1e-6, abs=1e-9
            )

    # Early-v3 checkpoint without cpl_ewma_fast/cpl_ewma_slow loads cleanly
    ck = tmp_path / "v3_no_ewma.npz"
    m_np.save(path=ck)
    with np.load(file=ck, allow_pickle=False) as z:
        stripped = {
            k: z[k]
            for k in z.files
            if k not in ("cpl_ewma_fast", "cpl_ewma_slow", "ens_issued_scale")
            and not k.startswith("fus_dist_")
        }
        meta = json.loads(str(stripped["metadata"]))
        meta["format_version"] = 3
        stripped["metadata"] = np.array(json.dumps(meta))
    ck_old = tmp_path / "v3_old.npz"
    with ck_old.open("wb") as fh:
        np.savez_compressed(file=fh, **stripped)
    loaded = CoupledForecaster.load(path=ck_old)
    assert np.all(np.isnan(loaded.extra.ewma_fast))
    loaded.save(path=ck)
    loaded = CoupledForecaster.load(path=ck)
    assert np.all(np.isnan(loaded.extra.ewma_fast))
    loaded.observe(timestamp=180, observations={"a": 10.5, "b": 5.5})
    assert np.all(np.isfinite(loaded.extra.ewma_fast[:2]))

    # retire() clears ewma_fast and ewma_slow for the retired slot only
    jb = m_np.registry["b"]
    m_np.retire(name="b")
    assert np.isnan(m_np.extra.ewma_fast[jb])
    assert np.isnan(m_np.extra.ewma_slow[jb])
    assert np.isfinite(m_np.extra.ewma_fast[m_np.registry["a"]])


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize(
    ("period", "kind", "horizons", "dispersion"),
    [(6, "real", (1, 3), 1.25), (2, "binary", (1,), 0.5), (70, "real", (1, 3), 16.5)],
)
def test_far_uncertainty_and_conditional_skill_limit(
    backend: str, period: int, kind: str, horizons: tuple[int, ...], dispersion: float
) -> None:
    model = CoupledForecaster(capacity=1, width=25, horizons=horizons, backend=backend)
    model.register(name="x", kind=kind)
    far = 1e9
    for tick in range(120):
        model.observe(timestamp=tick, observations={"x": float(tick % period)})
        if tick == 0:
            assert model.error(delta_t=far)["x"] is None
            assert model.skill(delta_t=far)["x"] is None

    for arm in ("base", "coupled"):
        final = model.error(delta_t=horizons[-1], arm=arm)["x"]
        estimate = model.error(delta_t=far, arm=arm)["x"]
        skill = model.skill(delta_t=far, arm=arm)["x"]
        assert final is not None and estimate is not None and skill is not None
        assert estimate.residual is None and estimate.z_score is None
        if period == 70:
            assert final.uncertainty < dispersion
            assert estimate.uncertainty == dispersion and skill == 0.0
        else:
            assert final.uncertainty > dispersion
            assert estimate.uncertainty == final.uncertainty
            assert skill == pytest.approx(1.0 - final.uncertainty / dispersion)
            assert skill < 0.0
        assert model.skill(delta_t=1e-15, arm=arm)["x"] == 0.0


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("warmup", [2, 72])
def test_uncertainty_and_skill_just_past_the_final_knot(backend: str, warmup: int) -> None:
    model = CoupledForecaster(capacity=1, width=25, horizons=(1,), backend=backend)
    model.register(name="x", role="control")
    for tick in range(warmup):
        model.observe(timestamp=tick, observations={"x": float(tick % 7)})
    # Widen the physical range while keeping the measured errors fixed.
    maximum = 1e18
    model.observe(timestamp=warmup, observations={"x": maximum}, learn=False)
    sigma = maximum / 4.0
    persistence = float(model.base.state.risk[0, 0, 0])
    cursor = model.rollout()
    for arm in ("base", "coupled"):
        knot = model.error(delta_t=1, arm=arm)["x"]
        assert knot is not None
        last = knot.uncertainty
        if warmup == 2:
            assert last == 1.0
        else:
            skill = point(d=model.skill(delta_t=1, arm=arm), name="x")
            assert skill > 0.0
            # Half the initial skill is reached before the decay factor
            # differs from one at float precision.
            crossing = model.effective_horizon(min_skill=skill / 2.0, arm=arm)["x"]
            expected = 1.0 + 1440 * math.log1p(persistence / sigma)
            assert crossing == expected > 1.0
        for h in (math.nextafter(1.0, math.inf), 1.0 + 1e-14, 1.001, 2.0, 1000.0):
            with np.errstate(all="raise"):
                fraction = -math.expm1(-(h - 1.0) / 1440.0)
                expected = knot.uncertainty + fraction * (sigma - knot.uncertainty)
                baseline = persistence + fraction * (sigma - persistence)
                estimate = model.error(delta_t=h, arm=arm)["x"]
                assert estimate is not None
                assert last <= estimate.uncertainty <= sigma
                assert estimate.uncertainty == pytest.approx(expected, rel=1e-14)
                assert model.skill(delta_t=h, arm=arm)["x"] == pytest.approx(
                    1.0 - expected / baseline, abs=1e-14
                )
                if arm == "coupled":
                    assert cursor.uncertainty(t=h, epistemic=False)["x"] == estimate.uncertainty
                last = estimate.uncertainty


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("initial", [1e18, -1e18])
def test_damped_anomaly_starts_at_the_issued_forecast(backend: str, initial: float) -> None:
    model = CoupledForecaster(capacity=1, width=25, horizons=(1,), backend=backend)
    model.register(name="x", role="control")
    for tick, value in enumerate((initial, 1.0, 1.0)):
        model.observe(timestamp=tick, observations={"x": value}, learn=tick == 0)
    # No seasonal history exists at these offsets. The target is the midpoint.
    mean = (initial + 1.0) / 2.0
    for arm in ("base", "coupled"):
        assert model.predict(delta_t=1, arm=arm)["x"] == 1.0
        for h in (math.nextafter(1.0, math.inf), 1.0 + 1e-14, 1.001):
            expected = 1.0 + (mean - 1.0) * -math.expm1(-(h - 1.0) / 1440.0)
            assert model.predict(delta_t=h, arm=arm)["x"] == pytest.approx(expected, rel=1e-14)


@pytest.mark.parametrize("backend", _BACKENDS)
def test_damped_anomaly_retains_a_small_seasonal_shift(backend: str) -> None:
    model = CoupledForecaster(capacity=1, width=25, horizons=(1,), backend=backend)
    model.register(name="x", role="control")
    period = 1440
    high = 1e18
    for tick in range(period):
        model.observe(
            timestamp=tick, observations={"x": high if tick == 0 else 1.0}, learn=tick == 0
        )
    # A single prior cycle gives its phase one third of the weight. The
    # displacement over one ulp of time is smaller than one ulp of the target.
    baseline = (high + high + 1.0) / 3.0
    slope = (1.0 - high) / 3.0
    for h in (math.nextafter(1.0, math.inf), 1.001, 1.25, 1.75, math.nextafter(2.0, 1.0)):
        growth = -math.expm1(-(h - 1.0) / period)
        expected = 1.0 + (h - 1.0) * slope + (baseline - 1.0) * growth
        for arm in ("base", "coupled"):
            assert model.predict(delta_t=h, arm=arm)["x"] == pytest.approx(expected, rel=1e-14)


def test_error_residuals_uncertainty_silent_and_open_window_anomaly() -> None:
    """model.error(delta_t) returns signed residuals, rolling normal MAE, and
    self-calibrated z-scores purely from tracked state, handles silent sensors
    honestly, and flags an abnormal decay step cleanly."""
    m = CoupledForecaster(4)
    m.register(name="theta", kind="real")
    m.register(name="omega", kind="real")
    m.register(name="kappa", kind="binary")

    # Cold / empty state
    assert m.error(delta_t=20)["theta"] is None
    assert m.error(delta_t=9999)["theta"] is None
    with pytest.raises(ValueError, match="unsupported horizon"):
        m.error(-1)
    with pytest.raises(ValueError, match="unsupported horizon"):
        m.error(delta_t=float("nan"))
    with pytest.raises(KeyError, match="unsupported arm"):
        m.error(20, "made_up")

    rng = np.random.default_rng(7)
    theta = 70.0
    forecast: float | None = None
    for t in range(300):
        omega = 35.0 + 3.0 * np.sin(2.0 * np.pi * t / 1440.0)
        kappa = 1 if theta < 69.8 else (0 if theta > 70.2 else int(t % 20 < 4))
        theta += (0.08 if kappa else -0.02) + rng.normal(loc=0.0, scale=0.01)
        m.observe(
            timestamp=t,
            observations={
                "theta": round(theta, 3),
                "omega": round(omega, 2),
                "kappa": float(kappa),
            },
        )
        if t == 299 - 20:
            forecast = m.predict(delta_t=20)["theta"]

    # Purity check: error() does not mutate state
    before_last = m.base.state.last.copy()
    before_risk = m.extra.risk.copy()
    e0 = m.error(delta_t=0)["theta"]
    e15 = m.error(delta_t=15)["theta"]
    e20 = m.error(delta_t=20)["theta"]
    e20_base = m.error(delta_t=20, arm="base")["theta"]
    assert np.array_equal(before_last, m.base.state.last, equal_nan=True)
    assert np.array_equal(before_risk, m.extra.risk)

    assert e0 == ForecastError(residual=0.0, uncertainty=0.0, z_score=0.0)
    assert e15 is not None and e15.residual is not None and e15.z_score is not None
    assert e20 is not None and e20.residual is not None and e20.z_score is not None
    assert e20_base is not None and e20_base.residual is not None and e20_base.uncertainty > 0.0
    assert e20.uncertainty > 0.0 and e15.uncertainty > 0.0
    assert abs(e20.z_score) < 5.0  # normal behavior stays well-calibrated

    # Exact residual identity at an exact horizon knot (delta_t=20):
    assert forecast is not None
    expected_res = point(d=m.predict(delta_t=0), name="theta") - forecast
    assert e20.residual == pytest.approx(expected_res, abs=1e-12)

    # Silent sensor: residual & z_score become None, while uncertainty remains available
    m.observe(timestamp=300, observations={"omega": 35.0, "kappa": 0.0})
    e_sil_20 = m.error(delta_t=20)["theta"]
    assert e_sil_20 is not None
    assert e_sil_20.residual is None and e_sil_20.z_score is None and e_sil_20.uncertainty > 0.0
    e_sil_0 = m.error(delta_t=0)["theta"]
    assert e_sil_0 is not None
    assert e_sil_0.residual is None and e_sil_0.z_score is None and e_sil_0.uncertainty > 0.0

    # Step anomaly: sudden abnormal decay (-0.25/min for 15 ticks)
    for k in range(15):
        theta -= 0.25
        m.observe(
            timestamp=301 + k, observations={"theta": round(theta, 3), "omega": 35.0, "kappa": 1.0}
        )
    e_win = m.error(delta_t=20)["theta"]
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
    """predict_from() and time_to() accept real channels (e.g. omega level,
    drive input), mixed real+binary holds, and step-by-step future trajectories
    purely without mutating model state."""
    m = CoupledForecaster(6)
    m.register(name="theta", kind="real")
    m.register(name="omega", kind="real")
    m.register(name="drv", kind="real")
    m.register(name="kappa", kind="binary")

    rng = np.random.default_rng(19)
    theta = 70.0
    for t in range(600):
        omega = 40.0 + 18.0 * np.sin(2.0 * np.pi * t / 360.0)
        drv = max(0.0, 8.0 * np.sin(2.0 * np.pi * (t - 60) / 360.0))
        kappa = 1 if theta < 69.0 else (0 if theta > 71.0 else int((t // 15) % 2))
        noise = float(rng.normal(loc=0.0, scale=0.005))
        theta += 0.09 * kappa + 0.004 * (omega - theta) + 0.015 * drv + noise
        m.observe(
            timestamp=t,
            observations={
                "theta": round(theta, 3),
                "omega": round(omega, 2),
                "drv": round(drv, 2),
                "kappa": float(kappa),
            },
        )

    before_xhat = m.fusion.xhat.copy()
    before_ring = m.fusion.ring.copy()
    before_rw = m.fusion.rate_weights.copy()

    # 1. Real-only scalar hold: low omega (15) pulls theta below high omega (75)
    low_o = m.predict_from(hold={"omega": 15.0})["theta"]
    high_o = m.predict_from(hold={"omega": 75.0})["theta"]
    assert low_o is not None and high_o is not None
    assert point(d=dict(low_o), name=120) < point(d=dict(high_o), name=120) - 0.5

    # 2. Real-only scalar hold on drive input: low drive (drv=0) lower than high drive (drv=8)
    low_drive = m.predict_from(hold={"drv": 0.0})["theta"]
    high_drive = m.predict_from(hold={"drv": 8.0})["theta"]
    assert low_drive is not None and high_drive is not None
    assert point(d=dict(low_drive), name=120) < point(d=dict(high_drive), name=120) - 0.2

    # 3. Held channel itself reflects the counterfactual value in its returned path
    held_out = m.predict_from(hold={"omega": 15.0})["omega"]
    assert held_out is not None and dict(held_out)[60] == pytest.approx(15.0)

    # 4. Mixed real + binary + time-varying trajectory (exogenous drop + kappa off vs on)
    exo_drop = [45.0 - 0.1 * k for k in range(240)]
    path_off = m.predict_from(hold={"omega": exo_drop, "drv": 0.0, "kappa": 0})["theta"]
    path_on = m.predict_from(hold={"omega": exo_drop, "drv": 0.0, "kappa": 1})["theta"]
    assert path_off is not None and path_on is not None
    assert point(d=dict(path_off), name=120) < point(d=dict(path_on), name=120) - 0.5

    # 5. time_to() works seamlessly with real + mixed counterfactuals
    anchor = point(d=dict(path_off), name=0)
    eta_rho = m.time_to(
        hold={"omega": 10.0, "drv": 0.0, "kappa": 0},
        name="theta",
        level=anchor - 1.0,
        direction="below",
    )
    assert math.isfinite(eta_rho) and eta_rho > 0.0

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
    rho = m.predict_from(hold={"u": 1})["x"]
    assert rho is not None and rho[3][1] is not None and path[3][1] is not None
    assert rho[3][1] < path[3][1]  # held-on lowers it here
    anchor = point(m.predict(0), "x")
    assert m.time_to({}, "x", anchor + 5.0, "above") == math.inf
    assert m.time_to({"u": 1}, "x", anchor + 5.0, "above") == math.inf
    eta_warm = m.time_to({"u": 0}, "x", anchor + 5.0, "above")
    assert math.isfinite(eta_warm) and eta_warm > 0.0  # held u=0 raises at +0.05/min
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
    assert on[3][1] is not None and off[3][1] is not None
    assert on[3][1] < off[3][1]


@pytest.mark.integration
def test_save_load_roundtrip(tmp_path: Path) -> None:
    m = trained_model()
    path = tmp_path / "ck.coupled.npz"
    m.save(path=path)
    loaded = CoupledForecaster.load(path=path)
    assert loaded.registry == m.registry
    for arm in ("base", "coupled"):
        for dt in (0, 17, 240):
            assert loaded.predict(delta_t=dt, arm=arm) == pytest.approx(
                m.predict(delta_t=dt, arm=arm), abs=0.0
            )
    l_path = loaded.predict_from(hold={"u": 1})["x"]
    r_path = m.predict_from(hold={"u": 1})["x"]
    assert l_path is not None and r_path is not None
    assert l_path == pytest.approx(r_path, abs=0.0)
    # both sides keep learning identically after a reload
    m.observe(timestamp=600, observations={"x": 71.23, "u": 0})
    loaded.observe(timestamp=600, observations={"x": 71.23, "u": 0})
    assert loaded.predict(delta_t=40, arm="coupled") == pytest.approx(
        m.predict(delta_t=40, arm="coupled"), abs=0.0
    )


@pytest.mark.integration
def test_save_load_non_default_config(tmp_path: Path) -> None:
    m = CoupledForecaster(capacity=4, horizons=(10, 40, 120), width=32)
    m.register(name="x", kind="real")
    m.register(name="u", kind="binary")
    for t in range(50):
        m.observe(timestamp=t, observations={"x": 70.0 + 0.05 * t, "u": int((t // 10) % 2)})
    path = tmp_path / "custom.coupled.npz"
    m.save(path=path)
    loaded = CoupledForecaster.load(path=path)
    assert loaded.base.fourier.shape == (24, 32)
    m.observe(timestamp=50, observations={"x": 72.5, "u": 1})
    loaded.observe(timestamp=50, observations={"x": 72.5, "u": 1})
    assert loaded.predict(delta_t=40) == pytest.approx(m.predict(delta_t=40), abs=0.0)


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


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("failed_layer", ["ensemble", "coupled"])
def test_retire_allocation_failure_keeps_all_layers_for_retry(
    backend: str, failed_layer: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    m = CoupledForecaster(capacity=2, width=25, horizons=(1, 3), backend=backend)
    m.register(name="x")
    m.register(name="u", kind="binary")
    for t in range(40):
        m.observe(timestamp=t, observations={"x": 10.0, "u": 0.0})

    slot = m.registry["x"]
    base_state, extra_state, fusion_state = m.base.state, m.extra, m.fusion
    arrays_before = (
        {name: array.copy() for name, array in ensemble_state_arrays(state=base_state).items()},
        {name: array.copy() for name, array in state_arrays(state=extra_state).items()},
        {name: array.copy() for name, array in fs.state_arrays(state=fusion_state).items()},
    )
    registry_before = dict(m.registry)
    generations_before = dict(m.base.generations)
    next_generation_before = m.base.next_generation
    binary_before = m.base.binary
    roles_before = m.base.roles
    prediction_before = m.predict(delta_t=1)

    def fail_allocate(*_args: object, **_kwargs: object) -> None:
        raise MemoryError("simulated oom")

    with monkeypatch.context() as patch:
        patch.setattr(f"echo.{failed_layer}.allocate_state", fail_allocate)
        with pytest.raises(MemoryError, match="simulated oom"):
            m.retire(name="x")

    assert m.registry == registry_before
    assert m.base.generations == generations_before
    assert m.base.next_generation == next_generation_before
    assert m.base.state is base_state
    assert m.extra is extra_state
    assert m.fusion is fusion_state
    np.testing.assert_array_equal(m.base.binary, binary_before)
    np.testing.assert_array_equal(m.base.roles, roles_before)
    for current, before in zip(
        (
            ensemble_state_arrays(state=m.base.state),
            state_arrays(state=m.extra),
            fs.state_arrays(state=m.fusion),
        ),
        arrays_before,
        strict=True,
    ):
        for name, array in current.items():
            np.testing.assert_array_equal(array, before[name])
    assert m.predict(delta_t=1) == prediction_before

    m.retire(name="x")
    m.register(name="new")
    assert m.registry["new"] == slot
    assert m.predict(delta_t=1)["new"] is None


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


@pytest.mark.integration
@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("gate_alpha", [0.0, 0.1])
def test_error_matches_issued_curve_after_holds_and_reloads(
    backend: str, gate_alpha: float, tmp_path: Path
) -> None:
    """A periodic wave favors shrinkage at one period. Gaps also move the fused anchor."""
    model = CoupledForecaster(
        capacity=1, horizons=(2, 3, 40, 60), gate_alpha=gate_alpha, backend=backend
    )
    model.register(name="x")
    path = tmp_path / "curve.npz"
    issued: dict[tuple[int, str, float], float | None] = {}
    period = 60
    ticks = 160
    for tick in range(ticks):
        x = 10 + 0.3 * math.sin(tick * 2 * math.pi / period)
        missing = tick % 12 == 1
        model.observe(timestamp=tick, observations={} if missing else {"x": x})
        if tick in (74, 121):
            model.save(path=path)
            model = CoupledForecaster.load(path=path, backend=backend)
        for arm in ("base", "coupled"):
            for h in (1.0, 2.0, 3.0, 3.5, 52.5, 60.0):
                issued[tick, arm, h] = model.predict(delta_t=h, arm=arm)["x"]
                if tick < 72:
                    continue
                error = model.error(delta_t=h, arm=arm)["x"]
                assert error is not None
                if missing:
                    assert error.residual is None and error.z_score is None
                    continue
                prior = issued[tick - round(h), arm, h]
                assert prior is not None
                assert error.residual == x - prior
                assert error.z_score is not None


@pytest.mark.parametrize("backend", _BACKENDS)
def test_coupled_query_scalars_reject_complex_and_temporal(backend: str) -> None:
    model = CoupledForecaster(capacity=1, backend=backend)
    complex_value, seconds = 0.5 + 1j, 1
    invalid: tuple[Any, ...] = (np.complex128(complex_value), np.timedelta64(seconds, "s"))
    for value in invalid:
        for query in (model.predict, model.error, model.skill):
            with pytest.raises(ValueError, match="horizon"):
                query(delta_t=value)
        with pytest.raises(ValueError, match="min_skill"):
            model.effective_horizon(min_skill=value)


@pytest.mark.integration
def test_compact_ram_and_checkpoints(tmp_path: Path) -> None:
    """CoupledForecaster runs all counterfactuals on echo.fusion and shares
    per-horizon coupled precision (H, F, F) for compact RAM and checkpoints."""
    m = CoupledForecaster(capacity=32)
    assert m.extra.precision.shape == (6, n_context(d=32), n_context(d=32))
    # The 32-channel model must keep its shared state within the 18 MiB budget.
    assert m.state_bytes < 18 * 1024 * 1024
    m.register(name="theta", kind="real")
    m.register(name="kappa", kind="binary")
    for t in range(30):
        m.observe(timestamp=t, observations={"theta": 70.0 + 0.02 * t, "kappa": int(t % 2)})
    ck = tmp_path / "compact.npz"
    m.save(path=ck)
    with np.load(file=ck, allow_pickle=False) as z:
        assert not any(k.startswith("rsp_") for k in z.files)
    loaded = CoupledForecaster.load(path=ck)
    assert loaded.state_bytes == m.state_bytes


def test_base_install_shape_matches_coupled() -> None:
    m = CoupledForecaster(4)
    assert isinstance(m.base, EnsembleForecaster)
    assert m.base.gate is False  # the coupled layer owns admission
    assert m.extra.contexts.shape == (481, NPOOL + 2 * 4)


@pytest.mark.integration
@pytest.mark.parametrize(("d", "old_f"), [(8, NPOOL + 8), (30, 54), (48, 54)])
def test_loads_lab_coupled4g_checkpoint_key_names(tmp_path: Path, d: int, old_f: int) -> None:
    """coupled4g v6-v8 checkpoints use legacy tensor widths and singular names."""
    m = CoupledForecaster(capacity=d, budget=1.0, gate_alpha=0.1)
    m.register(name="x", kind="real")
    for t in range(40):
        m.observe(timestamp=t, observations={"x": 70.0 + 0.01 * t})
    m.save(path=tmp_path / "echo.npz")
    with np.load(file=tmp_path / "echo.npz", allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    meta = json.loads(str(arrays.pop("metadata")))
    legacy: dict[str, Any] = {}
    for k, v in arrays.items():
        if k.startswith("fus_") or k in (
            "ens_n_inverse",
            "ens_issued_scale",
            "cpl_gate_mae",
            "cpl_gate_count",
            "cpl_gate_clock",
            "cpl_blended_ring",
            "cpl_history_starts",
            "cpl_forecast_ring",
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
    if d == 8:
        legacy["r_W"] = np.zeros((d, len(LAGS), 4 * (1 + d)))
        legacy["r_P"] = np.zeros((d, len(LAGS), 4 * (1 + d), 4 * (1 + d)))
    meta.update(format="coupled4g", format_version=8)
    del meta["forecast_history"]
    legacy["metadata"] = np.array(json.dumps(meta))
    with (tmp_path / "lab.npz").open("wb") as fh:
        np.savez_compressed(file=fh, **legacy)
    loaded = CoupledForecaster.load(path=tmp_path / "lab.npz")
    assert loaded.predict(delta_t=40) == m.predict(delta_t=40)
    keep = min(old_f, NPOOL + d)
    expected = allocate_state(d=d, H=6, B=481)
    expected.contexts[..., :keep] = legacy["e_context"][..., :keep]
    expected.weights[..., :keep] = legacy["e_W"][..., :keep]
    expected.precision[..., :keep, :keep] = np.mean(legacy["e_P"], axis=1)[..., :keep, :keep]
    for field in ("contexts", "weights", "precision"):
        np.testing.assert_array_equal(
            actual=getattr(loaded.extra, field), desired=getattr(expected, field)
        )
    # Continues learning cleanly after legacy migration
    loaded.save(path=tmp_path / "migrated.npz")
    loaded = CoupledForecaster.load(path=tmp_path / "migrated.npz")
    loaded.observe(timestamp=40, observations={"x": 70.45})
    assert loaded.predict(delta_t=40)["x"] is not None


def test_resize_state_field_accounting_and_atomic_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every CoupledState and FusionState field is preserved by resize_state,
    non-growing capacities raise ValueError, and a mid-grow allocation failure
    leaves base/extra/fusion completely synchronized."""
    # Populate non-default sentinels in every field of CoupledState & FusionState
    # and verify resize_state preserves every single one with C-contiguity & dtype.
    old_d, new_d = 3, 6
    cpl_old = allocate_state(d=old_d, H=2, B=16)
    for idx, name in enumerate(STATE_FIELDS, start=1):
        arr = state_arrays(state=cpl_old)[name]
        arr[...] = idx if arr.dtype.kind in ("i", "u") else float(idx) + 0.25
    cpl_new = resize_state(state=cpl_old, new_capacity=new_d)
    for name in STATE_FIELDS:
        old_a = state_arrays(state=cpl_old)[name]
        new_a = state_arrays(state=cpl_new)[name]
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

    fus_old = fs.allocate_state(d=old_d)
    for idx, name in enumerate(fs.STATE_FIELDS, start=1):
        arr_f = fs.state_arrays(state=fus_old)[name]
        arr_f[...] = idx if arr_f.dtype.kind in ("i", "u") else float(idx) + 0.5
    fus_new = fs.resize_state(state=fus_old, new_capacity=new_d)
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
        old_a = fs.state_arrays(state=fus_old)[name]
        new_a = fs.state_arrays(state=fus_new)[name]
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

    m = CoupledForecaster(capacity=2)
    m.register(name="a", kind="real")
    m.register(name="b", kind="binary")
    with pytest.raises(ValueError, match="must exceed"):
        resize_state(state=m.extra, new_capacity=2)
    with pytest.raises(ValueError, match="must exceed"):
        fs.resize_state(state=m.fusion, new_capacity=2)

    # Validation errors on full forecaster never grow any layer
    with pytest.raises(ValueError, match="invalid name/type"):
        m.register(name="", kind="real")
    with pytest.raises(ValueError, match="invalid role"):
        m.register(name="c", kind="real", role="bogus")
    with pytest.raises(ValueError, match="retire to change type"):
        m.register(name="a", kind="binary")
    assert len(m.base.binary) == 2
    assert m.extra.buffer.shape[0] == 2
    assert len(m.fusion.xhat) == 2

    # Simulated MemoryError during fusion resize leaves all three layers intact
    def _boom(state: fs.FusionState, new_capacity: int) -> fs.FusionState:
        raise MemoryError("simulated oom")

    monkeypatch.setattr(fs, "resize_state", _boom)
    with pytest.raises(MemoryError, match="simulated oom"):
        m.register(name="c", kind="real")
    assert "c" not in m.registry
    assert len(m.base.binary) == 2
    assert m.extra.buffer.shape[0] == 2
    assert len(m.fusion.xhat) == 2

    # Retiring a channel frees its slot and reuses it without growing
    monkeypatch.undo()
    m.retire(name="b")
    m.register(name="c", kind="real")
    assert len(m.base.binary) == 2
    assert m.registry["c"] == 1


@pytest.mark.parametrize("backend", _BACKENDS)
def test_coupled_autogrow_bit_identical_preservation_and_in_flight_maturation(
    backend: str,
) -> None:
    """Growing a warm CoupledForecaster (4 -> 8) with mixed causal roles and active
    in-flight horizons + non-zero fusion.phi_acc preserves every existing channel's
    predict(), error(), and predict_from() bit-for-bit (0.0 diff), AND continues
    maturing in-flight horizons identically to an ungrown twin."""

    def _make_warm() -> CoupledForecaster:
        mod = CoupledForecaster(capacity=4, backend=backend)
        mod.register(name="theta", kind="real", role="state")
        mod.register(name="kappa", kind="binary", role="control")
        mod.register(name="omega", kind="real", role="exogenous")
        mod.register(name="target", kind="real", role="sink")
        rng = np.random.default_rng(seed=31)
        theta = 68.0
        for t in range(150):
            omega = 38.0 + 8.0 * float(np.sin(2.0 * np.pi * t / 240.0))
            target = 70.0 if (t // 50) % 2 == 1 else 66.0
            dither = int((t // 15) % 2)
            kappa = 1 if theta < target - 0.3 else (0 if theta > target + 0.3 else dither)
            theta += (
                0.08 * kappa + 0.003 * (omega - theta) + float(rng.normal(loc=0.0, scale=0.008))
            )
            obs: dict[str, float | None] = {
                "omega": round(omega, 3),
                "kappa": float(kappa),
                "target": target,
            }
            # Brief silence on theta right before grow so fusion.phi_acc & dt_acc are non-zero!
            if t < 147:
                obs["theta"] = round(theta, 3)
            mod.observe(timestamp=t, observations=obs)
        return mod

    m = _make_warm()
    twin = _make_warm()
    assert int(m.fusion.dt_acc[m.registry["theta"]]) == 3
    assert bool(np.any(m.fusion.phi_acc[m.registry["theta"]] != 0.0))

    horizons = (0, 10, 20, 40, 120, 240, 480)
    pred_before = {
        (dt, arm): m.predict(delta_t=dt, arm=arm) for dt in horizons for arm in ("base", "coupled")
    }
    err_before = {
        (dt, arm): m.error(delta_t=dt, arm=arm)
        for dt in (0, 10, 20, 40, 120)
        for arm in ("base", "coupled")
    }
    holds: tuple[dict[str, float], ...] = (
        {},
        {"kappa": 1.0},
        {"kappa": 0.0},
        {"omega": 25.0},
        {"kappa": 0.0, "target": 72.0},
    )
    pf_before = [m.predict_from(hold=h) for h in holds]

    # Register 3 new channels -> forces 4 -> 8 auto-grow across base, extra, fusion!
    m.register(name="epsilon", kind="real", role="state")
    m.register(name="upsilon", kind="real", role="control")
    m.register(name="drive", kind="real", role="exogenous")

    assert len(m.base.binary) == 8
    assert m.base.config["capacity"] == 8
    assert m.extra.buffer.shape == (8, 7)
    assert m.extra.contexts.shape[1] == n_context(d=8)
    assert m.extra.weights.shape[1:] == (8, n_context(d=8))
    assert m.extra.precision.shape[1:] == (n_context(d=8), n_context(d=8))
    assert m.fusion.xhat.shape == (8,)
    assert m.fusion.rate_weights.shape == (8, 2 * 8 + 2)
    assert m.fusion.rate_precision.shape == (8, 2 * 8 + 2, 2 * 8 + 2)
    assert m.fusion.eq_weights.shape == (8, 8 + 1)
    assert m.fusion.eq_precision.shape == (8, 8 + 1, 8 + 1)

    # Bit-for-bit identical (0.0 diff) on predict(), error(), and predict_from()
    for (dt, arm), snap in pred_before.items():
        after = m.predict(delta_t=dt, arm=arm)
        for ch, val in snap.items():
            assert after[ch] == val
        assert after["epsilon"] is None
    for (dt, arm), snap in err_before.items():
        after_err = m.error(delta_t=dt, arm=arm)
        for ch, fe in snap.items():
            assert after_err[ch] == fe
        assert after_err["epsilon"] is None
    for hold, snap in zip(holds, pf_before, strict=True):
        after_pf = m.predict_from(hold=hold)
        for ch, path in snap.items():
            assert after_pf[ch] == path

    # In-flight horizons + non-zero phi_acc mature bit-identically against ungrown twin
    rng_cont = np.random.default_rng(seed=99)
    theta_val = point(d=m.predict(delta_t=0), name="theta")
    for t in range(150, 210):
        omega = 38.0 + 8.0 * float(np.sin(2.0 * np.pi * t / 240.0))
        target = 70.0 if (t // 50) % 2 == 1 else 66.0
        kappa = 1 if theta_val < target else 0
        theta_val += (
            0.08 * kappa
            + 0.003 * (omega - theta_val)
            + float(rng_cont.normal(loc=0.0, scale=0.008))
        )
        obs_c: dict[str, float | None] = {
            "theta": round(theta_val, 3),
            "omega": round(omega, 3),
            "kappa": float(kappa),
            "target": target,
        }
        m.observe(timestamp=t, observations=obs_c)
        twin.observe(timestamp=t, observations=obs_c)

    for arm in ("base", "coupled"):
        for dt in horizons:
            p_grown = m.predict(delta_t=dt, arm=arm)
            p_twin = twin.predict(delta_t=dt, arm=arm)
            for ch in ("theta", "kappa", "omega", "target"):
                assert p_grown[ch] == p_twin[ch]
    for hold in holds:
        pf_grown = m.predict_from(hold=hold)
        pf_twin = twin.predict_from(hold=hold)
        for ch in ("theta", "kappa", "omega", "target"):
            assert pf_grown[ch] == pf_twin[ch]


@pytest.mark.integration
def test_coupled_autogrow_scale_past_32_to_64_and_save_load(tmp_path: Path) -> None:
    """Continued learning with late-arriving channels scaling past 32 -> 48 -> 64
    (55 channels total) stays finite, preserves roles, matures horizons cleanly,
    and round-trips bit-identically through save()/load()."""
    m = CoupledForecaster(capacity=4)
    m.register(name="gamma_val", kind="real", role="state")
    m.register(name="omega_val", kind="real", role="exogenous")
    m.register(name="nu_kappa", kind="binary", role="control")
    m.register(name="trigger_target", kind="real", role="sink")

    rng = np.random.default_rng(seed=7)
    gamma = 68.0
    for t in range(60):
        omega = 42.0 + 4.0 * float(np.sin(t / 40.0))
        kappa = 1 if gamma < 69.0 else 0
        gamma += (0.06 if kappa else -0.02) + float(rng.normal(loc=0.0, scale=0.01))
        m.observe(
            timestamp=t,
            observations={
                "gamma_val": round(gamma, 3),
                "omega_val": round(omega, 2),
                "nu_kappa": float(kappa),
                "trigger_target": 70.0,
            },
        )

    # Register 51 additional channels (55 total) -> crosses 4->8->16->32->48->64
    expected_roles: dict[str, str] = {
        "gamma_val": "state",
        "omega_val": "exogenous",
        "nu_kappa": "control",
        "trigger_target": "sink",
    }
    for i in range(51):
        if i % 4 == 0:
            name, kind, role = f"theta_{i}_val", "real", "state"
        elif i % 4 == 1:
            name, kind, role = f"zone_{i}_upsilon", "binary", "control"
        elif i % 4 == 2:
            name, kind, role = f"ext_{i}_sensor", "real", "exogenous"
        else:
            name, kind, role = f"setpoint_{i}", "real", "sink"
        m.register(name=name, kind=kind, role=role)
        expected_roles[name] = role

    assert len(m.registry) == 55
    assert len(m.base.binary) == 64
    assert m.base.config["capacity"] == 64
    assert m.extra.buffer.shape[0] == 64
    assert m.extra.contexts.shape[1] == n_context(d=64)
    assert len(m.fusion.xhat) == 64
    assert dict(m.channel_roles) == expected_roles

    # Observe 100 more ticks with old + newly registered channels (including late BTHome sensor!)
    for t in range(60, 160):
        if t == 110:
            m.register(name="late_bthome_sensor", kind="real", role="state")
            expected_roles["late_bthome_sensor"] = "state"
        omega = 42.0 + 4.0 * float(np.sin(t / 40.0))
        kappa = 1 if gamma < 69.0 else 0
        gamma += (0.06 if kappa else -0.02) + float(rng.normal(loc=0.0, scale=0.01))
        obs: dict[str, float | None] = {
            "gamma_val": round(gamma, 3),
            "omega_val": round(omega, 2),
            "nu_kappa": float(kappa),
            "trigger_target": 70.0,
        }
        for i in range(51):
            if i % 4 == 0:
                obs[f"theta_{i}_val"] = round(67.0 + 0.05 * i + 0.3 * float(np.sin(t / 25.0)), 3)
            elif i % 4 == 1:
                obs[f"zone_{i}_upsilon"] = float((t + i) % 2)
            elif i % 4 == 2:
                obs[f"ext_{i}_sensor"] = round(40.0 + 0.1 * i + float(np.cos(t / 30.0)), 3)
            else:
                obs[f"setpoint_{i}"] = 69.0 if t >= 100 else 66.0
        if t >= 110:
            obs["late_bthome_sensor"] = round(68.5 + 0.02 * (t - 110), 3)
        m.observe(timestamp=t, observations=obs)

    assert len(m.registry) == 56
    assert len(m.base.binary) == 64
    assert dict(m.channel_roles) == expected_roles

    # Every observed channel has finite predictions and zero NaNs; in-flight horizons matured
    for dt in (0, 10, 40, 120, 480):
        preds = m.predict(delta_t=dt)
        for ch, val in preds.items():
            assert val is not None and np.isfinite(val), f"non-finite {ch} at dt={dt}"
    assert int(m.extra.counts[0, m.registry["gamma_val"]]) > 0
    assert int(m.extra.counts[0, m.registry["theta_0_val"]]) > 0
    assert int(m.extra.counts[0, m.registry["late_bthome_sensor"]]) > 0

    # Save / load round-trip after multi-step auto-grow
    ck = tmp_path / "grown_64.coupled.npz"
    m.save(path=ck)
    loaded = CoupledForecaster.load(path=ck)
    assert loaded.state_bytes == m.state_bytes
    assert loaded.base.config["capacity"] == 64
    assert dict(loaded.channel_roles) == expected_roles
    for arm in ("base", "coupled"):
        for dt in (0, 10, 40, 240, 480):
            assert loaded.predict(delta_t=dt, arm=arm) == m.predict(delta_t=dt, arm=arm)
    assert loaded.predict_from(hold={"nu_kappa": 1}) == m.predict_from(hold={"nu_kappa": 1})
    assert loaded.predict_from(hold={}) == m.predict_from(hold={})


def _sine_pair_model(backend: str) -> CoupledForecaster:
    m = CoupledForecaster(capacity=4, backend=backend)
    m.register(name="a")
    m.register(name="b")
    for t in range(720):
        m.observe(
            timestamp=t,
            observations={
                "a": 20 + 3 * math.sin(2 * math.pi * t / 60),
                "b": 10 + 2 * math.sin(2 * math.pi * t / 60 + 1),
            },
        )
    return m


@pytest.mark.parametrize("backend", _BACKENDS)
def test_learn_false_channel_is_frozen_through_period_refresh(backend: str) -> None:
    """Frozen channels retain their period, learners, risks and issued forecasts
    while other channels refresh in both the ensemble and coupled layers."""
    m = _sine_pair_model(backend=backend)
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
        timestamp=t,
        observations={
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
    """Learning weights accept NumPy Boolean and numeric scalars."""
    m = CoupledForecaster(capacity=2, backend="numpy")
    m.register(name="a")
    m.register(name="b")
    half_weight, full_weight, frozen = 0.5, 1.0, 0
    m.observe(timestamp=0, observations={"a": 1.0, "b": 2.0}, learn=np.True_)
    m.observe(timestamp=1, observations={"a": 1.0, "b": 2.0}, learn=np.False_)
    m.observe(
        timestamp=2, observations={"a": 1.0}, learn={"a": np.False_, "b": np.float64(half_weight)}
    )
    m.observe(
        timestamp=3,
        observations={"a": 1.0},
        learn={"a": np.float32(full_weight), "b": np.int64(frozen)},
    )
    with pytest.raises(TypeError, match="learn must be"):
        m.observe(timestamp=4, observations={"a": 1.0}, learn=1.0)  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="learn weight"):
        m.observe(timestamp=4, observations={"a": 1.0}, learn={"a": np.float64("nan")})


def test_numpy_bool_learn_matches_python_bool() -> None:
    def run(flag: object) -> dict[str, float | None]:
        m = CoupledForecaster(capacity=2, backend="numpy")
        m.register(name="a")
        for t in range(40):
            m.observe(timestamp=t, observations={"a": 50.0 + 0.25 * t}, learn=flag)  # pyright: ignore[reportArgumentType]
        return m.predict(delta_t=10)

    assert run(flag=np.False_) == run(flag=False)
    assert run(flag=np.True_) == run(flag=True)


def test_time_to_unknown_channel_raises_keyerror() -> None:
    """Unknown channels raise KeyError on every path, even before the first observation."""
    m = CoupledForecaster(capacity=2, backend="numpy")
    m.register(name="u1", kind="binary")
    with pytest.raises(KeyError, match="unknown channel 'nope'"):
        m.time_to(hold={}, name="nope", level=1.0)
    for t in range(5):
        m.observe(timestamp=t, observations={"u1": 1.0})
    with pytest.raises(KeyError, match="unknown channel 'nope'"):
        m.time_to(hold={}, name="nope", level=1.0)
    with pytest.raises(KeyError, match="unknown channel 'nope'"):
        m.time_to(hold={"u1": 1.0}, name="nope", level=1.0)


@pytest.mark.integration
def test_coupled_max_capacity_atomic_and_roundtrip(tmp_path: Path) -> None:
    """The capacity limit applies atomically across all three layers and survives reload."""
    m = CoupledForecaster(capacity=1, backend="numpy", max_capacity=2)
    m.register(name="a")
    m.register(name="b")
    assert len(m.base.binary) == 2 and len(m.fusion.xhat) == 2
    before = m.state_bytes
    with pytest.raises(ValueError, match="capacity exhausted"):
        m.register(name="c")
    assert m.state_bytes == before
    assert "c" not in m.registry
    assert m.extra.buffer.shape[0] == 2
    path = tmp_path / "cpl.npz"
    m.save(path=path)
    loaded = CoupledForecaster.load(path=path, backend="numpy")
    assert loaded.base.max_capacity == 2
    with pytest.raises(ValueError, match="capacity exhausted"):
        loaded.register(name="c")
    assert CoupledForecaster(capacity=1).base.max_capacity is None


def test_fast_actuated_state_not_censored_and_obeys_hard_max_with_parity() -> None:
    """fast-swinging intermittently actuated ROLE_STATE channels
    must not be censored by admit() or rate_cap_n, remain non-frozen after long
    idle stretches, obey plan() hard_max bounds, preserve 1-tick spike rejection,
    keep uncoupled random walks shrunk, and match NumPy<->Numba."""
    from echo import ControlSpec, StateObjective

    models = {bk: CoupledForecaster(capacity=8, backend=bk) for bk in _BACKENDS}
    for m in models.values():
        m.register(name="slow", kind="real", role="state")
        m.register(name="fast", kind="real", role="state")
        m.register(name="indep", kind="real", role="state")
        m.register(name="u_drive", kind="binary", role="control")
        m.register(name="u_psi", kind="binary", role="control")

    rng = np.random.default_rng(seed=2026)
    slow = 68.0
    fast = 68.0
    indep = 50.0
    for t in range(1600):
        # Intermittent active bursts followed by a 500-tick idle stretch at the end
        if t < 1100 and (t % 90) < 18:
            u_drive, u_psi = 1.0, 1.0
        else:
            u_drive, u_psi = 0.0, 0.0
        fast += 0.35 * ((116.0 if u_drive > 0.5 else slow) - fast)
        slow += 0.015 * (fast - slow) + 0.003 * (65.0 - slow)
        indep += float(rng.normal(loc=0.0, scale=0.12))
        obs = {
            "slow": round(slow, 3),
            "fast": round(fast, 3),
            "indep": round(indep, 3),
            "u_drive": u_drive,
            "u_psi": u_psi,
        }
        for m in models.values():
            m.observe(timestamp=t, observations=obs)

    m_np, m_nb = models["numpy"], models.get("numba")
    jf = m_np.registry["fast"]
    ji = m_np.registry["indep"]
    js = m_np.registry["slow"]

    if m_nb is not None:
        # NumPy <-> Numba parity on fusion state & rollouts
        np.testing.assert_allclose(
            m_np.fusion.xhat, m_nb.fusion.xhat, rtol=0.0, atol=1e-11, equal_nan=True
        )
        np.testing.assert_allclose(
            m_np.fusion.rate_weights[jf], m_nb.fusion.rate_weights[jf], rtol=0.0, atol=1e-10
        )

    # Fast channel remained largely unclipped and stayed responsive after 500m idle
    assert int(m_np.extra.clipped[jf]) < 40
    r_on_np = m_np.rollout(hold={"u_drive": 1.0, "u_psi": 1.0}).at(t=20)["fast"]
    r_off_np = m_np.rollout(hold={"u_drive": 0.0, "u_psi": 0.0}).at(t=20)["fast"]
    if m_nb is not None:
        r_on_nb = m_nb.rollout(hold={"u_drive": 1.0, "u_psi": 1.0}).at(t=20)["fast"]
        assert r_on_nb is not None
        assert r_on_np == pytest.approx(r_on_nb, abs=1e-9)
    assert r_on_np is not None and r_off_np is not None
    assert r_on_np - r_off_np > 25.0

    # Linearization B matrix for fast channel is strictly non-zero
    lin = m_np.linearize(hold={"u_drive": 1.0, "u_psi": 1.0})
    fi = lin.state_names.index("fast")
    ui = lin.control_names.index("u_drive")
    assert abs(float(lin.B[fi, ui])) > 0.1

    # plan() with hard_max=90.0 on fast channel must NOT hold u_drive=1 predicting flat baseline
    spike_model = m_nb if m_nb is not None else deepcopy(m_np)
    m_np.fusion.xhat[js] = 66.0
    m_np.fusion.xhat[jf] = 70.0
    pl = m_np.plan(
        states={
            "slow": StateObjective(low=69.0, high=71.0, weight=5.0),
            "fast": StateObjective(hard_max=90.0),
        },
        controls={
            "u_drive": ControlSpec(values=(0.0, 1.0), effort_cost=0.05),
            "u_psi": ControlSpec(values=(0.0, 1.0)),
        },
        feasible_fn=lambda u: u["u_psi"] >= u["u_drive"],
        horizon=25,
    )
    pred_max = max(float(pl.rollout.at(t=k)["fast"] or 0.0) for k in range(1, 26))
    assert pl.feasible
    assert pred_max <= 90.0 + 1e-6
    assert "state:fast:hard_max" in pl.binding_constraints

    # Uncoupled random walk stays tightly shrunk under counterfactual control changes
    indep_on = m_np.rollout(hold={"u_drive": 1.0, "u_psi": 1.0}).at(t=30)["indep"]
    indep_off = m_np.rollout(hold={"u_drive": 0.0, "u_psi": 0.0}).at(t=30)["indep"]
    assert indep_on is not None and indep_off is not None
    assert abs(indep_on - indep_off) < 0.25
    assert abs(indep_on - float(m_np.fusion.xhat[ji])) < 0.25

    # 1-tick extreme spikes (including during control switch) remain 100% rejected
    anchor_f = float(spike_model.fusion.xhat[jf])
    for idx, bad_val in enumerate((0.0, -40.0, 999.0)):
        t_sp = 1600 + 2 * idx
        rej_before = int(spike_model.extra.rejected_extreme[jf])
        last_before = float(spike_model.base.state.last[jf])
        spike_model.observe(
            timestamp=t_sp,
            observations={
                "slow": slow,
                "fast": bad_val,
                "indep": indep,
                "u_drive": 1.0,
                "u_psi": 1.0,
            },
        )
        assert int(spike_model.extra.rejected_extreme[jf]) == rej_before + 1
        assert float(spike_model.base.state.last[jf]) == last_before
        cur_f = float(spike_model.fusion.xhat[jf])
        assert abs(cur_f - anchor_f) < 10.0
        spike_model.observe(
            timestamp=t_sp + 1,
            observations={
                "slow": slow,
                "fast": anchor_f,
                "indep": indep,
                "u_drive": 0.0,
                "u_psi": 0.0,
            },
        )
    with pytest.raises(ValueError, match="invalid observation"):
        spike_model.observe(timestamp=1606, observations={"fast": float("nan")})


def test_moderate_1tick_spike_inside_range_clipped_during_active_ramp() -> None:
    """a moderate 1-tick sensor spike inside [low, high]
    that jumps >1.35x the previous ramp step must be clipped during an active
    control ramp across both NumPy and Numba backends."""
    models = {bk: CoupledForecaster(capacity=8, backend=bk) for bk in _BACKENDS}
    for m in models.values():
        m.register(name="slow", kind="real", role="state")
        m.register(name="fast", kind="real", role="state")
        m.register(name="u_drive", kind="binary", role="control")

    slow, fast = 68.0, 68.0
    for t in range(1200):
        u = 1.0 if (t < 1100 and (t % 90) < 18) else 0.0
        fast += 0.35 * ((116.0 if u > 0.5 else slow) - fast)
        slow += 0.015 * (fast - slow) + 0.003 * (65.0 - slow)
        obs = {"slow": round(slow, 3), "fast": round(fast, 3), "u_drive": u}
        for m in models.values():
            m.observe(timestamp=t, observations=obs)

    # First genuine active ramp tick, then inject a 1-tick spike to 116.0 inside [low, high]
    fast += 0.35 * (116.0 - fast)
    slow += 0.015 * (fast - slow) + 0.003 * (65.0 - slow)
    for m in models.values():
        m.observe(
            timestamp=1200,
            observations={"slow": round(slow, 3), "fast": round(fast, 3), "u_drive": 1.0},
        )

    for m in models.values():
        jf = m.registry["fast"]
        clip_before = int(m.extra.clipped[jf])
        m.observe(
            timestamp=1201, observations={"slow": round(slow, 3), "fast": 116.0, "u_drive": 1.0}
        )
        assert int(m.extra.clipped[jf]) == clip_before + 1
        assert float(m.fusion.xhat[jf]) < 110.0

    if "numba" in models:
        assert float(
            models["numpy"].fusion.xhat[models["numpy"].registry["fast"]]
        ) == pytest.approx(
            float(models["numba"].fusion.xhat[models["numba"].registry["fast"]]), abs=1e-12
        )


def test_duty_cycled_small_range_channel_rejects_75_100_glitch() -> None:
    """a duty-cycled [0.0, 0.85] channel with mad63=0.425
    rejects 100% of 75..100 glitches (both corroborated and uncorroborated) and
    keeps base.high <= 0.85 across NumPy and Numba."""
    for corroborated in (False, True):
        models = {bk: CoupledForecaster(capacity=4, backend=bk) for bk in _BACKENDS}
        for m in models.values():
            m.register(name="sp", kind="real", role="state")
            m.register(name="u", kind="binary", role="control")

        for t in range(126):
            p = t % 20
            u = 1.0 if p < 10 else 0.0
            sp = 0.425 if p in (0, 10) else (0.85 if p < 10 else 0.0)
            for m in models.values():
                m.observe(timestamp=t, observations={"sp": sp, "u": u})

        for k in range(10):
            t = 126 + k
            u = 1.0 if (corroborated and k == 0) else 0.0
            glitch = 75.0 + 25.0 * (k / 9.0)
            for m in models.values():
                m.observe(timestamp=t, observations={"sp": glitch, "u": u})

        for m in models.values():
            js = m.registry["sp"]
            assert float(m.base.state.high[js]) <= 0.85 + 1e-12
            assert float(m.fusion.xhat[js]) < 1.0
            assert int(m.extra.rejected_extreme[js]) >= 10

        if "numba" in models:
            m_np, m_nb = models["numpy"], models["numba"]
            np.testing.assert_allclose(m_np.fusion.xhat, m_nb.fusion.xhat, rtol=0.0, atol=1e-12)


def test_uncoupled_random_walks_stay_shrunk_across_seeds() -> None:
    """_compute_trust ctrl_trust stays 0.0 across 10 seeds of
    both quiet-stretch i.i.d. random walks and AR(1)-velocity random walks."""
    from echo.fusion import _compute_trust  # pyright: ignore[reportPrivateUsage]

    # 1. Quiet-stretch i.i.d. random walk (10 seeds): full trust == 0.0 on 10/10 seeds
    for seed in range(10):
        rng = np.random.default_rng(100 + seed)
        m = CoupledForecaster(capacity=4)
        m.register(name="rw", kind="real", role="state")
        m.register(name="u", kind="binary", role="control")
        x = 50.0
        for t in range(700):
            u = 1.0 if (t < 400 and (t // 20) % 2 == 0) else 0.0
            if t < 400:
                x += float(rng.normal(loc=0.0, scale=0.25))
            m.observe(timestamp=t, observations={"rw": x, "u": u})
        j = m.registry["rw"]
        tr = _compute_trust(
            s=m.fusion,
            j=j,
            rj=0,
            d=4,
            eff_roles=m.base.roles,
            sc_j=float(m.base.state.scale[j]),
            span_j=float(m.base.state.high[j] - m.base.state.low[j]),
            has_rate=int(m.fusion.rate_labels[j]) >= 60,
            has_eq=int(m.fusion.eq_labels[j]) >= 60,
        )
        assert tr == 0.0
        r_on = m.rollout(hold={"u": 1.0}).at(t=30)["rw"]
        r_off = m.rollout(hold={"u": 0.0}).at(t=30)["rw"]
        assert r_on is not None and r_off is not None
        assert abs(r_on - r_off) < 1e-9

    # 2. AR(1)-velocity random walk (10 seeds): ctrl_trust z-stat stays below 6.0 on 10/10 seeds
    for seed in range(10):
        rng = np.random.default_rng(200 + seed)
        m = CoupledForecaster(capacity=4)
        m.register(name="rw", kind="real", role="state")
        m.register(name="u", kind="binary", role="control")
        x, v = 50.0, 0.0
        for t in range(600):
            u = 1.0 if (t % 60) < 30 else 0.0
            v = 0.92 * v + float(rng.normal(loc=0.0, scale=0.08))
            x += v
            m.observe(timestamp=t, observations={"rw": x, "u": u})
        from echo._fusion_config import SHADOW_SIGMA_SCALE

        j = m.registry["rw"]
        s = m.fusion
        sc_j = float(m.base.state.scale[j])
        p0 = float(s.rate_precision[j, 1 + j, 1 + j])
        sh_base = (
            float(s.shadow_noise[j]) if float(s.shadow_noise[j]) > 0.0 else float(s.shadow_err[j])
        )
        sig_n = max(
            float(s.step_speed[j]),
            float(s.dist_scale[j]) / sc_j if int(s.dist_count[j]) > 0 else 0.0,
            (SHADOW_SIGMA_SCALE * sh_base) / sc_j,
            1e-4,
        )
        max_z = 0.0
        for col in (2, 6):
            pc = float(s.rate_precision[j, col, col])
            if pc > 1e-12 and pc < 0.5 * p0:
                max_z = max(max_z, abs(float(s.rate_weights[j, col])) / (sig_n * math.sqrt(pc)))
        assert max_z < 6.0


def test_novel_control_after_idle_does_not_freeze_rls_on_fast_channel() -> None:
    """activating a novel control u2=1.0 after 300 idle ticks
    on a fast-actuated channel keeps dist_prob < 0.5 and learns u2 cleanly across
    NumPy and Numba."""
    models = {bk: CoupledForecaster(capacity=6, backend=bk) for bk in _BACKENDS}
    for m in models.values():
        m.register(name="fast", kind="real", role="state")
        m.register(name="u1", kind="binary", role="control")
        m.register(name="u2", kind="binary", role="control")

    fast = 68.0
    for t in range(800):
        u1 = 1.0 if (t < 500 and (t % 60) < 15) else 0.0
        fast += 0.35 * ((116.0 if u1 > 0.5 else 68.0) - fast)
        for m in models.values():
            m.observe(timestamp=t, observations={"fast": round(fast, 3), "u1": u1, "u2": 0.0})

    max_dp = dict.fromkeys(models, 0.0)
    for k in range(15):
        t = 800 + k
        fast += 0.35 * (130.0 - fast)
        for bk, m in models.items():
            m.observe(timestamp=t, observations={"fast": round(fast, 3), "u1": 0.0, "u2": 1.0})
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

    if "numba" in models:
        m_np, m_nb = models["numpy"], models["numba"]
        np.testing.assert_allclose(
            m_np.fusion.rate_weights[m_np.registry["fast"]],
            m_nb.fusion.rate_weights[m_nb.registry["fast"]],
            rtol=0.0,
            atol=1e-11,
        )
        assert max_dp["numpy"] == pytest.approx(max_dp["numba"], abs=1e-12)


def test_admit_scale_invariant_absurd_cap_and_zero_baseline_ramp() -> None:
    """small-unit channels reject multi-tick ~800x scale glitches
    cleanly without poisoning base.high, while zero-baseline ramps (0 -> 800)
    admit cleanly across both NumPy and Numba backends."""
    models = {bk: CoupledForecaster(capacity=4, backend=bk) for bk in _BACKENDS}
    for m in models.values():
        m.register(name="small_sig", kind="real", role="state")
        m.register(name="zero_ramp", kind="real", role="exogenous")

    rng = np.random.default_rng(seed=91)
    # 1. Warm up small_sig in [0.05, 0.85] and zero_ramp flat at 0.0
    for t in range(120):
        sv = (
            0.45
            + 0.30 * math.sin(2.0 * math.pi * t / 30.0)
            + float(rng.normal(loc=0.0, scale=0.01))
        )
        for m in models.values():
            m.observe(timestamp=t, observations={"small_sig": round(sv, 4), "zero_ramp": 0.0})

    # 2. Inject a sustained 50-tick 75..100 glitch on small_sig (~800x scale)
    for k in range(50):
        t = 120 + k
        glitch = 75.0 + 25.0 * ((k % 7) / 6.0)
        for m in models.values():
            m.observe(timestamp=t, observations={"small_sig": glitch, "zero_ramp": 0.0})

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
                m.observe(timestamp=t, observations={"small_sig": round(sv, 4), "zero_ramp": rv})
            t += 1

    for m in models.values():
        jz = m.registry["zero_ramp"]
        assert float(m.fusion.xhat[jz]) == pytest.approx(800.0, abs=1e-6)
        assert float(m.base.state.high[jz]) == pytest.approx(800.0, abs=1e-6)
    if "numba" in models:
        m_np, m_nb = models["numpy"], models["numba"]
        jz = m_np.registry["zero_ramp"]
        assert int(m_np.extra.rejected_extreme[jz]) == int(m_nb.extra.rejected_extreme[jz])
        assert m_np.predict(delta_t=10) == pytest.approx(m_nb.predict(delta_t=10), abs=1e-11)


@pytest.mark.parametrize("backend", _BACKENDS)
def test_control_bootstrap_learns_first_confirmed_ramp(backend: str) -> None:
    """A newly admitted ramp must teach the control gain before the rate model is warm."""
    m = CoupledForecaster(capacity=2, backend=backend)
    m.register(name="x", role="state")
    m.register(name="u", kind="binary", role="control")
    for t in range(24):
        m.observe(timestamp=t, observations={"x": 10.0, "u": 0.0})

    j = m.registry["x"]
    labels = int(m.fusion.rate_labels[j])
    # The first jump is provisional. The next reading confirms a sustained ramp.
    m.observe(timestamp=24, observations={"x": 22.5, "u": 1.0})
    m.observe(timestamp=25, observations={"x": 31.875, "u": 1.0})
    assert m.fusion.last_obs[j] == 31.875
    assert m.fusion.rate_labels[j] > labels
    assert m.fusion.rate_weights[j, 1 + m.registry["u"]] > 0.0


@pytest.mark.parametrize("backend", _BACKENDS)
def test_multi_control_fast_channel_bootstrap_rollout_not_clipped(backend: str) -> None:
    """The rate cap must preserve at least 95.5% of the combined response after idle.

    Three coincident controls split the learned gain across their feature weights.
    The 20-step rollout needs the sum of those contributions.
    """
    rng = np.random.default_rng(seed=7)
    m = CoupledForecaster(capacity=8, backend=backend)
    m.register(name="theta", kind="real", role="state")
    m.register(name="beta", kind="real", role="state")
    m.register(name="kappa", kind="binary", role="control")
    m.register(name="mu", kind="binary", role="control")
    m.register(name="psi", kind="binary", role="control")
    theta, sup = 68.0, 66.0
    idle = 240
    for t in range(3000):
        on = t >= idle and ((t - idle) // 20) % 3 == 0
        sup += (66.0 + 50.0 * on - sup) / 4.0 + float(rng.normal(loc=0.0, scale=0.05))
        theta += (
            (sup - theta) * 0.004 - (theta - 60.0) * 0.002 + float(rng.normal(loc=0.0, scale=0.01))
        )
        m.observe(
            timestamp=t,
            observations={
                "theta": round(theta, 2),
                "beta": round(sup, 3),
                "kappa": float(on),
                "mu": float(on),
                "psi": float(on),
            },
        )
    on20 = m.rollout(hold={"kappa": 1.0, "mu": 1.0, "psi": 1.0}).at(t=20.0)["beta"]
    off20 = m.rollout(hold={"kappa": 0.0, "mu": 0.0, "psi": 0.0}).at(t=20.0)["beta"]
    assert on20 is not None and off20 is not None
    s_on = s_off = sup
    for _ in range(20):
        s_on += (116.0 - s_on) / 4.0
        s_off += (66.0 - s_off) / 4.0
    assert on20 - off20 >= 0.955 * (s_on - s_off)
