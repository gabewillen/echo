"""Tests for explicit causal channel roles across ECHO (NumPy & Numba parity)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import echo._fast as acceleration
from echo import (
    ROLE_CONTROL,
    ROLE_EXOGENOUS,
    ROLE_SINK,
    ROLE_STATE,
    ROLES,
    CoupledForecaster,
    EnsembleForecaster,
)

HAS_NUMBA = acceleration.available()
BACKENDS = ("numpy", "numba") if HAS_NUMBA else ("numpy",)


def _point(d: dict[str, float | None], name: str) -> float:
    value = d[name]
    assert value is not None
    return value


def _path_value(path: list[tuple[int, float | None]] | None, step: int) -> float:
    assert path is not None
    value = dict(path)[step]
    assert value is not None
    return value


def _assert_path_close(
    a: list[tuple[int, float | None]] | None,
    b: list[tuple[int, float | None]] | None,
    *,
    rel: float = 1e-6,
    abs_: float = 1e-9,
) -> None:
    assert a is not None and b is not None
    assert len(a) == len(b)
    for (ta, va), (tb, vb) in zip(a, b, strict=True):
        assert ta == tb
        assert va is not None and vb is not None
        assert va == pytest.approx(vb, rel=rel, abs=abs_)


def _assert_path_exact(
    a: list[tuple[int, float | None]] | None,
    b: list[tuple[int, float | None]] | None,
) -> None:
    assert a is not None and b is not None
    assert a == b


# ---------------------------------------------------------------------------
# 1. Zero causal leak (sink -> state) + accurate sink forecasting & admission
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", BACKENDS)
def test_sink_zero_causal_leak_and_step_admission(backend: str) -> None:
    """A trigger sink_ref registered as role='sink' never leaks into
    role='state' predictions or counterfactuals (bit-identical to a model
    without target), while admitting step jumps with 0 lag/clipping and
    blocking 1e6 sentinels."""
    m_with = CoupledForecaster(capacity=6, backend=backend)
    m_with.register(name="theta_now", kind="real", role="state")
    m_with.register(name="omega", kind="real", role="exogenous")
    m_with.register(name="kappa_1", kind="binary", role="control")
    m_with.register(name="target", kind="real", role="sink")

    m_without = CoupledForecaster(capacity=6, backend=backend)
    m_without.register(name="theta_now", kind="real", role="state")
    m_without.register(name="omega", kind="real", role="exogenous")
    m_without.register(name="kappa_1", kind="binary", role="control")

    rng = np.random.default_rng(seed=101)
    theta = 66.0
    kappa = 0
    n_steps = 420
    for t in range(n_steps):
        omega = 35.0 + 10.0 * float(np.sin(2.0 * np.pi * t / 1440.0))
        target = 70.0 if (t // 90) % 2 == 1 else 66.0
        # Relay hysteresis: kappa turns on right after target bumps to 70
        if theta < target - 0.5:
            kappa = 1
        elif theta > target + 0.5:
            kappa = 0
        theta += (
            (0.09 if kappa else 0.0)
            + 0.0012 * (omega - theta)
            + float(rng.normal(loc=0.0, scale=0.008))
        )
        r_val = round(theta, 3)
        o_val = round(omega, 2)
        m_with.observe(
            timestamp=t,
            observations={
                "theta_now": r_val,
                "omega": o_val,
                "kappa_1": float(kappa),
                "target": target,
            },
        )
        m_without.observe(
            timestamp=t, observations={"theta_now": r_val, "omega": o_val, "kappa_1": float(kappa)}
        )

    # 1a. Counterfactual invariance: holding target at 72 vs 65 with kappa_1=0 is bit-identical!
    p_hi = m_with.predict_from(hold={"kappa_1": 0, "target": 72.0})["theta_now"]
    p_lo = m_with.predict_from(hold={"kappa_1": 0, "target": 65.0})["theta_now"]
    _assert_path_exact(a=p_hi, b=p_lo)

    # 1b. Online forecast invariance: theta_now forecasts match the sink-free model bit-for-bit!
    for arm in ("base", "coupled"):
        for dt in (0, 10, 40, 120, 240, 480):
            assert (
                m_with.predict(delta_t=dt, arm=arm)["theta_now"]
                == m_without.predict(delta_t=dt, arm=arm)["theta_now"]
            )

    # 1c. Sink itself produces valid forecasts, predict_from paths, and error() stats
    pf_empty = m_with.predict_from(hold={})["target"]
    pf_hold = m_with.predict_from(hold={"kappa_1": 1})["target"]
    assert pf_empty is not None and pf_hold is not None
    assert all(v is not None and np.isfinite(v) for _, v in pf_empty)
    assert all(v is not None and np.isfinite(v) for _, v in pf_hold)

    err_40 = m_with.error(delta_t=40)["target"]
    assert err_40 is not None
    assert err_40.uncertainty >= 0.0
    assert err_40.residual is not None and np.isfinite(err_40.residual)
    assert err_40.z_score is not None and np.isfinite(err_40.z_score)

    # 1d. Intentional step jump 66 -> 70F (and 55 -> 72F) admitted with 0 lag and 0 clipping
    clips_before = int(m_with.extra.clipped[m_with.registry["target"]])
    m_with.observe(
        timestamp=n_steps,
        observations={"theta_now": round(theta, 3), "omega": 35.0, "kappa_1": 1.0, "target": 70.0},
    )
    assert _point(d=m_with.predict(delta_t=0), name="target") == pytest.approx(70.0, abs=0.0)
    assert int(m_with.extra.clipped[m_with.registry["target"]]) == clips_before

    m_with.observe(
        timestamp=n_steps + 1,
        observations={"theta_now": round(theta, 3), "omega": 35.0, "kappa_1": 0.0, "target": 55.0},
    )
    assert _point(d=m_with.predict(delta_t=0), name="target") == pytest.approx(55.0, abs=0.0)
    m_with.observe(
        timestamp=n_steps + 2,
        observations={"theta_now": round(theta, 3), "omega": 35.0, "kappa_1": 1.0, "target": 72.0},
    )
    assert _point(d=m_with.predict(delta_t=0), name="target") == pytest.approx(72.0, abs=0.0)
    assert int(m_with.extra.clipped[m_with.registry["target"]]) == clips_before

    # 1e. Absurd 1e6 sentinel is still rejected on sink
    rej_before = int(m_with.extra.rejected_extreme[m_with.registry["target"]])
    m_with.observe(
        timestamp=n_steps + 3,
        observations={"theta_now": round(theta, 3), "omega": 35.0, "kappa_1": 1.0, "target": 1e6},
    )
    assert int(m_with.extra.rejected_extreme[m_with.registry["target"]]) == rej_before + 1
    assert _point(d=m_with.predict(delta_t=0), name="target") == pytest.approx(72.0, abs=0.0)


def test_sink_diurnal_morning_bump_forecast() -> None:
    """Over 3.5 days of a scheduled trigger, role='sink' forecasts the 07:00
    morning bump (66 -> 70F) accurately while maintaining zero causal leak."""
    m = CoupledForecaster(capacity=6)
    m.register(name="theta_now", kind="real", role="state")
    m.register(name="omega", kind="real", role="exogenous")
    m.register(name="kappa_1", kind="binary", role="control")
    m.register(name="target", kind="real", role="sink")

    rng = np.random.default_rng(seed=101)
    theta = 66.0
    kappa = 0
    # 3 days + 400 min -> stops at 06:40, 20 min before the 07:00 morning bump (66 -> 70F)
    for t in range(3 * 1440 + 400):
        tod = t % 1440
        omega = 35.0 + 12.0 * float(np.sin(2.0 * np.pi * (tod - 480) / 1440.0))
        target = 70.0 if 420 <= tod < 1320 else 66.0
        if theta < target - 0.5:
            kappa = 1
        elif theta > target + 0.5:
            kappa = 0
        theta += (
            (0.09 if kappa else 0.0)
            + 0.0012 * (omega - theta)
            + float(rng.normal(loc=0.0, scale=0.008))
        )
        m.observe(
            timestamp=t,
            observations={
                "theta_now": round(theta, 3),
                "omega": round(omega, 2),
                "kappa_1": float(kappa),
                "target": target,
            },
        )

    assert _point(d=m.predict(delta_t=40), name="target") > 69.0
    assert abs(_point(d=m.predict(delta_t=120), name="target") - 70.0) < 0.5
    pf_empty = m.predict_from(hold={})["target"]
    assert _path_value(path=pf_empty, step=120) > 69.0
    _assert_path_exact(
        a=m.predict_from(hold={"kappa_1": 0, "target": 72.0})["theta_now"],
        b=m.predict_from(hold={"kappa_1": 0, "target": 65.0})["theta_now"],
    )


@pytest.mark.skipif(not HAS_NUMBA, reason="numba not installed")
def test_sink_numpy_numba_parity() -> None:
    """NumPy and Numba backends match across sink forecasting, step jumps, and zero leak."""
    models = {bk: CoupledForecaster(capacity=6, backend=bk) for bk in ("numpy", "numba")}
    for m in models.values():
        m.register(name="theta_now", kind="real", role="state")
        m.register(name="kappa_1", kind="binary", role="control")
        m.register(name="target", kind="real", role="sink")

    rng = np.random.default_rng(seed=7)
    theta = 67.0
    for t in range(400):
        target = 71.0 if (t // 80) % 2 == 1 else 66.0
        kappa = 1 if theta < target else 0
        theta += (0.07 if kappa else -0.03) + float(rng.normal(loc=0.0, scale=0.01))
        obs: dict[str, float | None] = {
            "theta_now": round(theta, 3),
            "kappa_1": float(kappa),
            "target": target,
        }
        for m in models.values():
            m.observe(timestamp=t, observations=obs)

    for dt in (0, 10, 40, 120):
        for ch in ("theta_now", "target"):
            assert _point(d=models["numpy"].predict(delta_t=dt), name=ch) == pytest.approx(
                _point(d=models["numba"].predict(delta_t=dt), name=ch), rel=1e-6, abs=1e-9
            )
    for hold in ({"kappa_1": 0, "target": 72.0}, {"kappa_1": 1}):
        for ch in ("theta_now", "target"):
            _assert_path_close(
                a=models["numpy"].predict_from(hold=hold)[ch],
                b=models["numba"].predict_from(hold=hold)[ch],
            )


# ---------------------------------------------------------------------------
# 2. Zero reverse feedback (state/control -> exogenous) + exo <-> exo coupling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", BACKENDS)
def test_exogenous_zero_reverse_feedback_and_exo_coupling(backend: str) -> None:
    """Internal state and controls have zero feedback into exogenous exogenous channels
    in both predict_from() and predict(), while exogenous channels still couple to
    each other (ext.drive -> ext.level)."""
    m_a = CoupledForecaster(capacity=6, backend=backend)
    m_b = CoupledForecaster(capacity=6, backend=backend)
    for m in (m_a, m_b):
        m.register(name="theta_now", kind="real", role="state")
        m.register(name="kappa_1", kind="binary", role="control")
        m.register(name="ext.level", kind="real", role="exogenous")
        m.register(name="ext.drive", kind="real", role="exogenous")

    rng = np.random.default_rng(seed=23)
    theta_a, theta_b = 70.0, 64.0
    ext_val = 45.0
    for t in range(420):
        drive = max(0.0, 600.0 * float(np.sin(2.0 * np.pi * t / 180.0)))
        ext_val += (
            0.00012 * drive - 0.015 * (ext_val - 42.0) + float(rng.normal(loc=0.0, scale=0.005))
        )
        kappa_a = 1 if (t // 25) % 2 == 0 else 0
        kappa_b = 1 - kappa_a
        theta_a += (
            0.08 * kappa_a + 0.004 * (ext_val - theta_a) + float(rng.normal(loc=0.0, scale=0.005))
        )
        theta_b += (
            0.06 * kappa_b + 0.003 * (ext_val - theta_b) + float(rng.normal(loc=0.0, scale=0.005))
        )
        ot_r = round(ext_val, 3)
        sol_r = round(drive, 2)
        m_a.observe(
            timestamp=t,
            observations={
                "theta_now": round(theta_a, 3),
                "kappa_1": float(kappa_a),
                "ext.level": ot_r,
                "ext.drive": sol_r,
            },
        )
        m_b.observe(
            timestamp=t,
            observations={
                "theta_now": round(theta_b, 3),
                "kappa_1": float(kappa_b),
                "ext.level": ot_r,
                "ext.drive": sol_r,
            },
        )

    # 2a. Zero reverse feedback in predict_from: holding kappa_1=1 vs kappa_1=0 is bit-identical
    _assert_path_exact(
        a=m_a.predict_from(hold={"kappa_1": 1})["ext.level"],
        b=m_a.predict_from(hold={"kappa_1": 0})["ext.level"],
    )
    _assert_path_exact(
        a=m_a.predict_from(hold={"theta_now": 90.0, "kappa_1": 1})["ext.level"],
        b=m_a.predict_from(hold={"theta_now": 50.0, "kappa_1": 0})["ext.level"],
    )

    # 2b. Zero reverse feedback in online predict(dt): different inner histories give
    # bit-identical forecasts on ext.level and ext.drive!
    for arm in ("base", "coupled"):
        for dt in (0, 10, 40, 120, 240, 480):
            assert (
                m_a.predict(delta_t=dt, arm=arm)["ext.level"]
                == (m_b.predict(delta_t=dt, arm=arm)["ext.level"])
            )
            assert (
                m_a.predict(delta_t=dt, arm=arm)["ext.drive"]
                == m_b.predict(delta_t=dt, arm=arm)["ext.drive"]
            )

    # 2c. Exogenous-to-exogenous coupling still works: high drive raises ext.level
    p_high = m_a.predict_from(hold={"ext.drive": 800.0})["ext.level"]
    p_dark = m_a.predict_from(hold={"ext.drive": 0.0})["ext.level"]
    assert _path_value(path=p_high, step=60) > _path_value(path=p_dark, step=60) + 0.5


@pytest.mark.skipif(not HAS_NUMBA, reason="numba not installed")
def test_exogenous_numpy_numba_parity() -> None:
    """NumPy and Numba backends match on exogenous isolation and exo-exo coupling."""
    models = {bk: CoupledForecaster(capacity=6, backend=bk) for bk in ("numpy", "numba")}
    for m in models.values():
        m.register(name="theta_now", kind="real", role="state")
        m.register(name="kappa_1", kind="binary", role="control")
        m.register(name="ext.level", kind="real", role="exogenous")
        m.register(name="ext.drive", kind="real", role="exogenous")

    rng = np.random.default_rng(seed=29)
    theta, ext_val = 70.0, 45.0
    for t in range(300):
        drive = max(0.0, 500.0 * float(np.sin(2.0 * np.pi * t / 180.0)))
        ext_val += (
            0.0001 * drive - 0.015 * (ext_val - 42.0) + float(rng.normal(loc=0.0, scale=0.005))
        )
        kappa = int((t // 20) % 2)
        theta += 0.08 * kappa + 0.004 * (ext_val - theta) + float(rng.normal(loc=0.0, scale=0.005))
        obs: dict[str, float | None] = {
            "theta_now": round(theta, 3),
            "kappa_1": float(kappa),
            "ext.level": round(ext_val, 3),
            "ext.drive": round(drive, 2),
        }
        for m in models.values():
            m.observe(timestamp=t, observations=obs)

    for dt in (0, 10, 40, 240):
        for ch in ("theta_now", "ext.level", "ext.drive"):
            assert _point(d=models["numpy"].predict(delta_t=dt), name=ch) == pytest.approx(
                _point(d=models["numba"].predict(delta_t=dt), name=ch), rel=1e-6, abs=1e-9
            )
    _assert_path_close(
        a=models["numpy"].predict_from(hold={"ext.drive": 800.0})["ext.level"],
        b=models["numba"].predict_from(hold={"ext.drive": 800.0})["ext.level"],
    )


# ---------------------------------------------------------------------------
# 3. Modulating continuous actuator (kind="real", role="control")
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", BACKENDS)
def test_modulating_real_control_admission_fixed_unheld_and_proportional(backend: str) -> None:
    """A modulating 0-100% continuous actuator (kind='real', role='control'):
    - admits 0 -> 100% steps immediately in both CoupledForecaster and EnsembleForecaster(gate=True)
    - stays fixed when unheld in predict_from() and when silent
    - drives state monotonically and proportionally at 0% / 50% / 100%
    - triggers the generalized actuation guard during blackout."""
    # 3a. Standalone EnsembleForecaster(gate=True) never rejects step on real control or sink
    ens = EnsembleForecaster(capacity=4, gate=True, backend=backend)
    ens.register(name="iota", kind="real", role="control")
    ens.register(name="sink_ref", kind="real", role="sink")
    for t in range(15):
        ens.observe(timestamp=t, observations={"iota": 0.0, "sink_ref": 66.0})
    ens.observe(timestamp=15, observations={"iota": 100.0, "sink_ref": 72.0})
    assert int(ens.state.rejections[ens.registry["iota"]]) == 0
    assert int(ens.state.rejections[ens.registry["sink_ref"]]) == 0
    assert _point(d=ens.predict(delta_t=0), name="iota") == pytest.approx(100.0, abs=0.0)
    assert _point(d=ens.predict(delta_t=0), name="sink_ref") == pytest.approx(72.0, abs=0.0)

    # 3b. CoupledForecaster modulating inverter control plant:
    # Boots at nu_pct = 0.0, then steps across 0 / 25 / 50 / 75 / 100%
    m = CoupledForecaster(capacity=6, backend=backend)
    m.register(name="theta_now", kind="real", role="state")
    m.register(name="node_h", kind="real", role="state")
    m.register(name="omega", kind="real", role="exogenous")
    m.register(name="nu_pct", kind="real", role="control")

    rng = np.random.default_rng(seed=42)
    theta = 68.0
    node_h_v = 67.5
    levels = (0.0, 25.0, 50.0, 75.0, 100.0, 50.0, 0.0, 100.0, 25.0, 75.0)
    for t in range(600):
        omega = 38.0 + 6.0 * float(np.sin(2.0 * np.pi * t / 360.0))
        pct = 0.0 if t < 15 else levels[((t - 15) // 20) % len(levels)]
        # Verify instant 0 -> 100% step admission with zero quarantine / clipping
        theta += 0.0014 * pct + 0.002 * (omega - theta) + float(rng.normal(loc=0.0, scale=0.004))
        node_h_v += 0.0005 * pct + 0.002 * (omega - node_h_v) + 0.015 * (theta - node_h_v)
        m.observe(
            timestamp=t,
            observations={
                "theta_now": round(theta, 3),
                "node_h": round(node_h_v, 3),
                "omega": round(omega, 2),
                "nu_pct": pct,
            },
        )
        if t == 0:
            # Real control answers on tick 0 (zero startup quarantine!)
            assert _point(d=m.predict(delta_t=0), name="nu_pct") == pytest.approx(0.0, abs=0.0)
        if t == 15 + 20 * 4:  # step directly into 100.0
            assert _point(d=m.predict(delta_t=0), name="nu_pct") == pytest.approx(100.0, abs=0.0)

    jf = m.registry["nu_pct"]
    assert int(m.extra.clipped[jf]) == 0
    assert int(m.extra.quarantined[jf]) == 0

    # 3c. Stays strictly fixed when unheld during predict_from()
    cur_pct = _point(d=m.predict(delta_t=0), name="nu_pct")
    unheld_pf = m.predict_from(hold={"omega": 20.0})["nu_pct"]
    assert unheld_pf is not None
    for _, val in unheld_pf:
        assert val == pytest.approx(cur_pct, abs=0.0)

    # 3d. Drives theta_now monotonically and proportionally at 0% vs 50% vs 100%
    p0, p50, p100 = (
        _path_value(path=m.predict_from(hold={"nu_pct": pct, "omega": 38.0})["theta_now"], step=40)
        for pct in (0.0, 50.0, 100.0)
    )
    assert p0 < p50 < p100
    assert p100 - p0 > 2.5
    ratio = (p50 - p0) / (p100 - p0)
    assert 0.35 <= ratio <= 0.65

    # 3e. Generalized actuation guard + silent-control hold:
    # Silence theta_now and drive nu_pct=100% while node_h stays flat ->
    # theta_now must climb under nu_pct (not collapse to node_h via static algebraic override)
    start_theta = _point(d=m.predict(delta_t=0), name="theta_now")
    for k in range(40):
        m.observe(timestamp=600 + k, observations={"node_h": 66.0, "omega": 38.0, "nu_pct": 100.0})
    after_xi = _point(d=m.predict(delta_t=0), name="theta_now")
    assert after_xi > start_theta + 1.0
    assert after_xi > 66.0 + 5.0

    # When nu_pct itself goes silent, it stays held at 100.0
    m.observe(timestamp=640, observations={"node_h": 66.0, "omega": 38.0})
    assert _point(d=m.predict(delta_t=0), name="nu_pct") == pytest.approx(100.0, abs=0.0)


@pytest.mark.skipif(not HAS_NUMBA, reason="numba not installed")
def test_modulating_real_control_numpy_numba_parity() -> None:
    """NumPy and Numba backends match on modulating continuous actuators."""
    models = {bk: CoupledForecaster(capacity=6, backend=bk) for bk in ("numpy", "numba")}
    for m in models.values():
        m.register(name="theta_now", kind="real", role="state")
        m.register(name="omega", kind="real", role="exogenous")
        m.register(name="nu_pct", kind="real", role="control")

    rng = np.random.default_rng(seed=55)
    theta = 68.0
    for t in range(300):
        omega = 40.0 + 4.0 * float(np.sin(t / 50.0))
        pct = float(((t // 15) % 5) * 25.0)
        theta += 0.0012 * pct + 0.002 * (omega - theta) + float(rng.normal(loc=0.0, scale=0.005))
        obs: dict[str, float | None] = {
            "theta_now": round(theta, 3),
            "omega": round(omega, 2),
            "nu_pct": pct,
        }
        for m in models.values():
            m.observe(timestamp=t, observations=obs)

    for pct in (0.0, 50.0, 100.0):
        _assert_path_close(
            a=models["numpy"].predict_from(hold={"nu_pct": pct})["theta_now"],
            b=models["numba"].predict_from(hold={"nu_pct": pct})["theta_now"],
        )
    for dt in (0, 10, 40, 120):
        assert _point(d=models["numpy"].predict(delta_t=dt), name="theta_now") == pytest.approx(
            _point(d=models["numba"].predict(delta_t=dt), name="theta_now"), rel=1e-6, abs=1e-9
        )


# ---------------------------------------------------------------------------
# 4. Binary disturbance (kind="binary", role="exogenous")
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", BACKENDS)
def test_binary_exogenous_disturbance_drives_state_without_actuation_guard(backend: str) -> None:
    """An open-window sensor (kind='binary', role='exogenous') drives theta_now
    rho_on without being driven by theta_now and without tripping _ACT_GUARD."""
    m_exo = CoupledForecaster(capacity=6, backend=backend)
    m_exo.register(name="theta_now", kind="real", role="state")
    m_exo.register(name="peer_temp", kind="real", role="state")
    m_exo.register(name="window_open", kind="binary", role="exogenous")

    m_ctrl = CoupledForecaster(capacity=6, backend=backend)
    m_ctrl.register(name="theta_now", kind="real", role="state")
    m_ctrl.register(name="peer_temp", kind="real", role="state")
    m_ctrl.register(name="window_open", kind="binary", role="control")

    m_isolated = CoupledForecaster(capacity=6, backend=backend)
    m_isolated.register(name="window_open", kind="binary", role="exogenous")

    rng = np.random.default_rng(seed=77)
    for t in range(520):
        window = 1 if (t % 90) < 20 else 0
        # Fast algebraic sensor pair (peer_temp -> theta_now) with open-window rho_on
        peer = (
            65.0
            + 7.0 * float(np.sin(2.0 * np.pi * t / 36.0))
            + float(rng.normal(loc=0.0, scale=0.05))
        )
        theta = 1.2 * peer - 10.0 - 1.5 * window + float(rng.normal(loc=0.0, scale=0.08))
        obs: dict[str, float | None] = {
            "theta_now": round(theta, 3),
            "peer_temp": round(peer, 3),
            "window_open": float(window),
        }
        m_exo.observe(timestamp=t, observations=obs)
        m_ctrl.observe(timestamp=t, observations=obs)
        m_isolated.observe(timestamp=t, observations={"window_open": float(window)})

    # 4a. Window open rhos theta_now below window closed in predict_from()
    p_open = m_exo.predict_from(hold={"window_open": 1})["theta_now"]
    p_closed = m_exo.predict_from(hold={"window_open": 0})["theta_now"]
    assert _path_value(path=p_open, step=20) < _path_value(path=p_closed, step=20) - 0.5

    # 4b. window_open is binary (returns None in predict_from) and its online forecast
    # is bit-identical to an isolated model with no theta_now/peer_temp!
    assert m_exo.predict_from(hold={"theta_now": 95.0})["window_open"] is None
    for arm in ("base", "coupled"):
        for dt in (0, 10, 40, 120):
            assert (
                m_exo.predict(delta_t=dt, arm=arm)["window_open"]
                == (m_isolated.predict(delta_t=dt, arm=arm)["window_open"])
            )

    # 4c. Does NOT falsely trip _ACT_GUARD: during theta_now blackout while peer_temp
    # oscillates smoothly, role='exogenous' keeps the static algebraic override active
    # and tracks theta_now significantly tighter than mis-tagging window_open as role='control'!
    j_theta = m_exo.registry["theta_now"]
    j_win = m_exo.registry["window_open"]
    assert abs(float(m_exo.fusion.rate_weights[j_theta, 1 + j_win])) > 0.01

    errs_exo: list[float] = []
    errs_ctrl: list[float] = []
    for k in range(60):
        t = 520 + k
        peer_now = 65.0 + 7.0 * float(np.sin(2.0 * np.pi * t / 36.0))
        true_theta = 1.2 * peer_now - 10.0
        obs_b: dict[str, float | None] = {"peer_temp": round(peer_now, 3), "window_open": 0.0}
        m_exo.observe(timestamp=t, observations=obs_b)
        m_ctrl.observe(timestamp=t, observations=obs_b)
        errs_exo.append(abs(_point(d=m_exo.predict(delta_t=0), name="theta_now") - true_theta))
        errs_ctrl.append(abs(_point(d=m_ctrl.predict(delta_t=0), name="theta_now") - true_theta))
    assert float(np.mean(errs_exo)) < 0.75 * float(np.mean(errs_ctrl))
    assert float(np.mean(errs_exo)) < 1.2


@pytest.mark.skipif(not HAS_NUMBA, reason="numba not installed")
def test_binary_exogenous_numpy_numba_parity() -> None:
    """NumPy and Numba backends match on binary exogenous disturbances."""
    models = {bk: CoupledForecaster(capacity=4, backend=bk) for bk in ("numpy", "numba")}
    for m in models.values():
        m.register(name="theta_now", kind="real", role="state")
        m.register(name="window_open", kind="binary", role="exogenous")

    rng = np.random.default_rng(seed=88)
    theta = 70.0
    for t in range(260):
        window = 1 if (t % 60) < 15 else 0
        theta += (-0.09 if window else 0.025) + float(rng.normal(loc=0.0, scale=0.005))
        obs: dict[str, float | None] = {"theta_now": round(theta, 3), "window_open": float(window)}
        for m in models.values():
            m.observe(timestamp=t, observations=obs)

    for w in (0, 1):
        _assert_path_close(
            a=models["numpy"].predict_from(hold={"window_open": w})["theta_now"],
            b=models["numba"].predict_from(hold={"window_open": w})["theta_now"],
        )


# ---------------------------------------------------------------------------
# 5. Persistence, defaults, retire(), validation, and state_bytes
# ---------------------------------------------------------------------------


def test_role_constants_defaults_validation_and_retire() -> None:
    """Exported constants, default role resolution, validation errors, and retire()."""
    assert ROLES == ("state", "control", "exogenous", "sink")
    assert (ROLE_STATE, ROLE_CONTROL, ROLE_EXOGENOUS, ROLE_SINK) == (0, 1, 2, 3)

    for cls in (EnsembleForecaster, CoupledForecaster):
        m = cls(capacity=6)
        m.register(name="s_default", kind="real")
        m.register(name="c_default", kind="binary")
        m.register(name="c_real", kind="real", role="control")
        m.register(name="e_real", kind="real", role="exogenous")
        m.register(name="e_bin", kind="binary", role="exogenous")
        m.register(name="k_sink", kind="real", role="sink")

        assert dict(m.channel_roles) == {
            "s_default": "state",
            "c_default": "control",
            "c_real": "control",
            "e_real": "exogenous",
            "e_bin": "exogenous",
            "k_sink": "sink",
        }
        assert int(m.roles[m.registry["s_default"]]) == ROLE_STATE
        assert int(m.roles[m.registry["c_default"]]) == ROLE_CONTROL
        assert int(m.roles[m.registry["c_real"]]) == ROLE_CONTROL
        assert int(m.roles[m.registry["e_real"]]) == ROLE_EXOGENOUS
        assert int(m.roles[m.registry["e_bin"]]) == ROLE_EXOGENOUS
        assert int(m.roles[m.registry["k_sink"]]) == ROLE_SINK

        # Idempotent re-registration (with omitted or explicit matching role)
        m.register(name="s_default", kind="real")
        m.register(name="s_default", kind="real", role="state")
        m.register(name="c_default", kind="binary", role="control")
        m.register(name="k_sink", kind="real", role="sink")

        # Invalid role or role mismatch
        with pytest.raises(ValueError, match="invalid role"):
            m.register(name="bad", kind="real", role="bogus")
        with pytest.raises(ValueError, match="retire to change type"):
            m.register(name="s_default", kind="real", role="sink")
        with pytest.raises(ValueError, match="retire to change type"):
            m.register(name="c_real", kind="real", role="state")

        # retire() resets slot role cleanly and allows re-registering with a new role
        jk = m.registry["k_sink"]
        m.retire(name="k_sink")
        assert "k_sink" not in m.channel_roles
        assert int(m.roles[jk]) == ROLE_STATE
        m.register(name="k_sink", kind="real", role="exogenous")
        assert m.channel_roles["k_sink"] == "exogenous"


def test_default_roles_bit_identical_to_explicit_defaults() -> None:
    """Omitting role produces bit-identical predictions to explicit state/control defaults."""
    m_implicit = CoupledForecaster(capacity=4, backend="numpy")
    m_explicit = CoupledForecaster(capacity=4, backend="numpy")
    m_implicit.register(name="x", kind="real")
    m_implicit.register(name="u", kind="binary")
    m_explicit.register(name="x", kind="real", role="state")
    m_explicit.register(name="u", kind="binary", role="control")

    rng = np.random.default_rng(seed=3)
    x = 70.0
    for t in range(180):
        u = int((t // 15) % 2)
        x += (0.06 if u else -0.04) + float(rng.normal(loc=0.0, scale=0.01))
        obs: dict[str, float | None] = {"x": round(x, 3), "u": float(u)}
        m_implicit.observe(timestamp=t, observations=obs)
        m_explicit.observe(timestamp=t, observations=obs)

    for dt in (0, 10, 40, 240):
        assert m_implicit.predict(delta_t=dt) == m_explicit.predict(delta_t=dt)
    _assert_path_exact(
        a=m_implicit.predict_from(hold={"u": 1})["x"],
        b=m_explicit.predict_from(hold={"u": 1})["x"],
    )


@pytest.mark.integration
def test_checkpoint_roundtrip_legacy_fallback_and_cross_backend(tmp_path: Path) -> None:
    """Current ensemble and coupled checkpoints preserve all four roles across backends.

    Loading rejects invalid roles and infers defaults for legacy archives without roles.
    """
    # --- EnsembleForecaster ---
    ens = EnsembleForecaster(capacity=6, backend="numpy")
    ens.register(name="st", kind="real", role="state")
    ens.register(name="ct", kind="real", role="control")
    ens.register(name="ex", kind="real", role="exogenous")
    ens.register(name="sk", kind="real", role="sink")
    ens.register(name="bx", kind="binary", role="exogenous")
    for t in range(80):
        ens.observe(
            timestamp=t,
            observations={
                "st": 70.0 + 0.05 * t,
                "ct": 100.0 if t >= 20 else 0.0,
                "ex": 40.0 + 2.0 * float(np.sin(t / 15.0)),
                "sk": 72.0 if t >= 40 else 66.0,
                "bx": float(t % 2),
            },
        )
    p_ens = tmp_path / "ens_roles.npz"
    ens.save(path=p_ens)
    with np.load(file=p_ens, allow_pickle=False) as z:
        meta = json.loads(str(z["metadata"]))
        assert meta["format_version"] == 3
        assert "roles" in z.files
        ens_raw: dict[str, Any] = {k: z[k] for k in z.files}

    ens_reloaded = EnsembleForecaster.load(path=p_ens, backend="numba" if HAS_NUMBA else "numpy")
    assert dict(ens_reloaded.channel_roles) == dict(ens.channel_roles)
    assert ens_reloaded.state_bytes == ens.state_bytes
    assert ens_reloaded.predict(delta_t=40) == pytest.approx(ens.predict(delta_t=40), abs=0.0)

    # Construct an ensemble v2 fixture without roles or issued scales.
    p_ens_legacy = tmp_path / "ens_legacy.npz"
    legacy = {k: v for k, v in ens_raw.items() if k not in ("roles", "issued_scale")}
    legacy["metadata"] = np.array(json.dumps({**meta, "format_version": 2}))
    with p_ens_legacy.open("wb") as fh:
        np.savez_compressed(file=fh, **legacy)
    ens_leg = EnsembleForecaster.load(path=p_ens_legacy)
    assert ens_leg.channel_roles["st"] == "state"
    assert ens_leg.channel_roles["ct"] == "state"
    assert ens_leg.channel_roles["bx"] == "control"

    # --- CoupledForecaster ---
    cpl = CoupledForecaster(capacity=6, backend="numpy")
    cpl.register(name="theta", kind="real", role="state")
    cpl.register(name="iota", kind="real", role="control")
    cpl.register(name="omega", kind="real", role="exogenous")
    cpl.register(name="window", kind="binary", role="exogenous")
    cpl.register(name="target", kind="real", role="sink")
    for t in range(140):
        cpl.observe(
            timestamp=t,
            observations={
                "theta": 69.0 + 0.02 * float(np.sin(t / 20.0)),
                "iota": 50.0 if t % 30 < 15 else 0.0,
                "omega": 42.0 + 3.0 * float(np.cos(t / 25.0)),
                "window": float(t % 40 < 10),
                "target": 71.0 if t >= 70 else 67.0,
            },
        )
    p_cpl = tmp_path / "cpl_roles.npz"
    cpl.save(path=p_cpl)
    with np.load(file=p_cpl, allow_pickle=False) as z:
        meta_c = json.loads(str(z["metadata"]))
        assert meta_c["format_version"] == 5
        assert "roles" in z.files
        cpl_raw: dict[str, Any] = {k: z[k] for k in z.files}

    cpl_reloaded = CoupledForecaster.load(path=p_cpl, backend="numba" if HAS_NUMBA else "numpy")
    assert dict(cpl_reloaded.channel_roles) == dict(cpl.channel_roles)
    assert cpl_reloaded.state_bytes == cpl.state_bytes
    for dt in (0, 10, 40, 120):
        assert cpl_reloaded.predict(delta_t=dt) == pytest.approx(cpl.predict(delta_t=dt), abs=1e-9)
    _assert_path_close(
        a=cpl_reloaded.predict_from(hold={"iota": 100.0})["theta"],
        b=cpl.predict_from(hold={"iota": 100.0})["theta"],
    )

    # Construct a coupled v3 fixture without roles, issued scales or disturbance state.
    p_cpl_legacy = tmp_path / "cpl_legacy.npz"
    legacy = {
        k: v
        for k, v in cpl_raw.items()
        if k not in ("roles", "ens_issued_scale") and not k.startswith("fus_dist_")
    }
    legacy["metadata"] = np.array(json.dumps({**meta_c, "format_version": 3}))
    with p_cpl_legacy.open("wb") as fh:
        np.savez_compressed(file=fh, **legacy)
    cpl_leg = CoupledForecaster.load(path=p_cpl_legacy)
    assert cpl_leg.channel_roles["theta"] == "state"
    assert cpl_leg.channel_roles["iota"] == "state"
    assert cpl_leg.channel_roles["window"] == "control"

    # Corrupted roles payload in checkpoint raises ValueError
    p_bad = tmp_path / "cpl_bad_roles.npz"
    bad_raw = dict(cpl_raw)
    bad_raw["roles"] = np.full(shape=6, fill_value=99, dtype=np.uint8)
    with p_bad.open("wb") as fh:
        np.savez_compressed(file=fh, **bad_raw)
    with pytest.raises(ValueError, match="invalid roles"):
        CoupledForecaster.load(path=p_bad)
