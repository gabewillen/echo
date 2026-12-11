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


def _assert_path_close(
    a: list[tuple[int, float]] | None,
    b: list[tuple[int, float]] | None,
    *,
    rel: float = 1e-6,
    abs_: float = 1e-9,
) -> None:
    assert a is not None and b is not None
    assert len(a) == len(b)
    for (ta, va), (tb, vb) in zip(a, b, strict=True):
        assert ta == tb
        assert va == pytest.approx(vb, rel=rel, abs=abs_)


def _assert_path_exact(
    a: list[tuple[int, float]] | None,
    b: list[tuple[int, float]] | None,
) -> None:
    assert a is not None and b is not None
    assert a == b


# ---------------------------------------------------------------------------
# 1. Zero causal leak (sink -> state) + accurate sink forecasting & admission
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", BACKENDS)
def test_sink_zero_causal_leak_and_step_admission(backend: str) -> None:
    """A thermostat setpoint registered as role='sink' never leaks into
    role='state' predictions or counterfactuals (bit-identical to a model
    without target), while admitting step jumps with 0 lag/clipping and
    blocking 1e6 sentinels."""
    m_with = CoupledForecaster(6, backend=backend)
    m_with.register("room_temp", "real", role="state")
    m_with.register("outdoor", "real", role="exogenous")
    m_with.register("heat_1", "binary", role="control")
    m_with.register("target", "real", role="sink")

    m_without = CoupledForecaster(6, backend=backend)
    m_without.register("room_temp", "real", role="state")
    m_without.register("outdoor", "real", role="exogenous")
    m_without.register("heat_1", "binary", role="control")

    rng = np.random.default_rng(101)
    room = 66.0
    heat = 0
    n_steps = 420
    for t in range(n_steps):
        outdoor = 35.0 + 10.0 * float(np.sin(2.0 * np.pi * t / 1440.0))
        target = 70.0 if (t // 90) % 2 == 1 else 66.0
        # Thermostat hysteresis: heat turns on right after target bumps to 70
        if room < target - 0.5:
            heat = 1
        elif room > target + 0.5:
            heat = 0
        room += (0.09 if heat else 0.0) + 0.0012 * (outdoor - room) + float(rng.normal(0.0, 0.008))
        r_val = round(room, 3)
        o_val = round(outdoor, 2)
        m_with.observe(
            t, {"room_temp": r_val, "outdoor": o_val, "heat_1": float(heat), "target": target}
        )
        m_without.observe(t, {"room_temp": r_val, "outdoor": o_val, "heat_1": float(heat)})

    # 1a. Counterfactual invariance: holding target at 72 vs 65 with heat_1=0 is bit-identical!
    p_hi = m_with.predict_from({"heat_1": 0, "target": 72.0})["room_temp"]
    p_lo = m_with.predict_from({"heat_1": 0, "target": 65.0})["room_temp"]
    _assert_path_exact(p_hi, p_lo)

    # 1b. Online forecast invariance: room_temp forecasts match the sink-free model bit-for-bit!
    for arm in ("base", "coupled"):
        for dt in (0, 10, 40, 120, 240, 480):
            assert m_with.predict(dt, arm)["room_temp"] == m_without.predict(dt, arm)["room_temp"]

    # 1c. Sink itself produces valid forecasts, predict_from paths, and error() stats
    pf_empty = m_with.predict_from({})["target"]
    pf_hold = m_with.predict_from({"heat_1": 1})["target"]
    assert pf_empty is not None and pf_hold is not None
    assert all(np.isfinite(v) for _, v in pf_empty)
    assert all(np.isfinite(v) for _, v in pf_hold)

    err_40 = m_with.error(40)["target"]
    assert err_40 is not None
    assert err_40.uncertainty >= 0.0
    assert err_40.residual is not None and np.isfinite(err_40.residual)
    assert err_40.z_score is not None and np.isfinite(err_40.z_score)

    # 1d. Intentional step jump 66 -> 70F (and 55 -> 72F) admitted with 0 lag and 0 clipping
    clips_before = int(m_with.extra.clipped[m_with.registry["target"]])
    m_with.observe(
        n_steps, {"room_temp": round(room, 3), "outdoor": 35.0, "heat_1": 1.0, "target": 70.0}
    )
    assert _point(m_with.predict(0), "target") == pytest.approx(70.0, abs=0.0)
    assert int(m_with.extra.clipped[m_with.registry["target"]]) == clips_before

    m_with.observe(
        n_steps + 1, {"room_temp": round(room, 3), "outdoor": 35.0, "heat_1": 0.0, "target": 55.0}
    )
    assert _point(m_with.predict(0), "target") == pytest.approx(55.0, abs=0.0)
    m_with.observe(
        n_steps + 2, {"room_temp": round(room, 3), "outdoor": 35.0, "heat_1": 1.0, "target": 72.0}
    )
    assert _point(m_with.predict(0), "target") == pytest.approx(72.0, abs=0.0)
    assert int(m_with.extra.clipped[m_with.registry["target"]]) == clips_before

    # 1e. Absurd 1e6 sentinel is still rejected on sink
    rej_before = int(m_with.extra.rejected_extreme[m_with.registry["target"]])
    m_with.observe(
        n_steps + 3, {"room_temp": round(room, 3), "outdoor": 35.0, "heat_1": 1.0, "target": 1e6}
    )
    assert int(m_with.extra.rejected_extreme[m_with.registry["target"]]) == rej_before + 1
    assert _point(m_with.predict(0), "target") == pytest.approx(72.0, abs=0.0)


def test_sink_diurnal_morning_bump_forecast() -> None:
    """Over 3.5 days of a scheduled thermostat, role='sink' forecasts the 07:00
    morning bump (66 -> 70F) accurately while maintaining zero causal leak."""
    m = CoupledForecaster(6)
    m.register("room_temp", "real", role="state")
    m.register("outdoor", "real", role="exogenous")
    m.register("heat_1", "binary", role="control")
    m.register("target", "real", role="sink")

    rng = np.random.default_rng(101)
    room = 66.0
    heat = 0
    # 3 days + 400 min -> stops at 06:40, 20 min before the 07:00 morning bump (66 -> 70F)
    for t in range(3 * 1440 + 400):
        tod = t % 1440
        outdoor = 35.0 + 12.0 * float(np.sin(2.0 * np.pi * (tod - 480) / 1440.0))
        target = 70.0 if 420 <= tod < 1320 else 66.0
        if room < target - 0.5:
            heat = 1
        elif room > target + 0.5:
            heat = 0
        room += (0.09 if heat else 0.0) + 0.0012 * (outdoor - room) + float(rng.normal(0.0, 0.008))
        m.observe(
            t,
            {
                "room_temp": round(room, 3),
                "outdoor": round(outdoor, 2),
                "heat_1": float(heat),
                "target": target,
            },
        )

    assert _point(m.predict(40), "target") > 69.0
    assert abs(_point(m.predict(120), "target") - 70.0) < 0.5
    pf_empty = m.predict_from({})["target"]
    assert pf_empty is not None and dict(pf_empty)[120] > 69.0
    _assert_path_exact(
        m.predict_from({"heat_1": 0, "target": 72.0})["room_temp"],
        m.predict_from({"heat_1": 0, "target": 65.0})["room_temp"],
    )


@pytest.mark.skipif(not HAS_NUMBA, reason="numba not installed")
def test_sink_numpy_numba_parity() -> None:
    """NumPy and Numba backends match across sink forecasting, step jumps, and zero leak."""
    models = {bk: CoupledForecaster(6, backend=bk) for bk in ("numpy", "numba")}
    for m in models.values():
        m.register("room_temp", "real", role="state")
        m.register("heat_1", "binary", role="control")
        m.register("target", "real", role="sink")

    rng = np.random.default_rng(7)
    room = 67.0
    for t in range(400):
        target = 71.0 if (t // 80) % 2 == 1 else 66.0
        heat = 1 if room < target else 0
        room += (0.07 if heat else -0.03) + float(rng.normal(0.0, 0.01))
        obs: dict[str, float | None] = {
            "room_temp": round(room, 3),
            "heat_1": float(heat),
            "target": target,
        }
        for m in models.values():
            m.observe(t, obs)

    for dt in (0, 10, 40, 120):
        for ch in ("room_temp", "target"):
            assert _point(models["numpy"].predict(dt), ch) == pytest.approx(
                _point(models["numba"].predict(dt), ch), rel=1e-6, abs=1e-9
            )
    for hold in ({"heat_1": 0, "target": 72.0}, {"heat_1": 1}):
        for ch in ("room_temp", "target"):
            _assert_path_close(
                models["numpy"].predict_from(hold)[ch],
                models["numba"].predict_from(hold)[ch],
            )


# ---------------------------------------------------------------------------
# 2. Zero reverse feedback (state/control -> exogenous) + exo <-> exo coupling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", BACKENDS)
def test_exogenous_zero_reverse_feedback_and_exo_coupling(backend: str) -> None:
    """Indoor state and controls have zero feedback into exogenous weather channels
    in both predict_from() and predict(), while exogenous channels still couple to
    each other (outside.solar -> outside.temperature)."""
    m_a = CoupledForecaster(6, backend=backend)
    m_b = CoupledForecaster(6, backend=backend)
    for m in (m_a, m_b):
        m.register("room_temp", "real", role="state")
        m.register("heat_1", "binary", role="control")
        m.register("outside.temperature", "real", role="exogenous")
        m.register("outside.solar", "real", role="exogenous")

    rng = np.random.default_rng(23)
    room_a, room_b = 70.0, 64.0
    out_temp = 45.0
    for t in range(420):
        solar = max(0.0, 600.0 * float(np.sin(2.0 * np.pi * t / 180.0)))
        out_temp += 0.00012 * solar - 0.015 * (out_temp - 42.0) + float(rng.normal(0.0, 0.005))
        heat_a = 1 if (t // 25) % 2 == 0 else 0
        heat_b = 1 - heat_a
        room_a += 0.08 * heat_a + 0.004 * (out_temp - room_a) + float(rng.normal(0.0, 0.005))
        room_b += 0.06 * heat_b + 0.003 * (out_temp - room_b) + float(rng.normal(0.0, 0.005))
        ot_r = round(out_temp, 3)
        sol_r = round(solar, 2)
        m_a.observe(
            t,
            {
                "room_temp": round(room_a, 3),
                "heat_1": float(heat_a),
                "outside.temperature": ot_r,
                "outside.solar": sol_r,
            },
        )
        m_b.observe(
            t,
            {
                "room_temp": round(room_b, 3),
                "heat_1": float(heat_b),
                "outside.temperature": ot_r,
                "outside.solar": sol_r,
            },
        )

    # 2a. Zero reverse feedback in predict_from: holding heat_1=1 vs heat_1=0 is bit-identical
    _assert_path_exact(
        m_a.predict_from({"heat_1": 1})["outside.temperature"],
        m_a.predict_from({"heat_1": 0})["outside.temperature"],
    )
    _assert_path_exact(
        m_a.predict_from({"room_temp": 90.0, "heat_1": 1})["outside.temperature"],
        m_a.predict_from({"room_temp": 50.0, "heat_1": 0})["outside.temperature"],
    )

    # 2b. Zero reverse feedback in online predict(dt): different indoor histories give
    # bit-identical forecasts on outside.temperature and outside.solar!
    for arm in ("base", "coupled"):
        for dt in (0, 10, 40, 120, 240, 480):
            assert m_a.predict(dt, arm)["outside.temperature"] == (
                m_b.predict(dt, arm)["outside.temperature"]
            )
            assert m_a.predict(dt, arm)["outside.solar"] == m_b.predict(dt, arm)["outside.solar"]

    # 2c. Exogenous-to-exogenous coupling still works: high solar warms outside.temperature
    p_sunny = m_a.predict_from({"outside.solar": 800.0})["outside.temperature"]
    p_dark = m_a.predict_from({"outside.solar": 0.0})["outside.temperature"]
    assert p_sunny is not None and p_dark is not None
    assert dict(p_sunny)[60] > dict(p_dark)[60] + 0.5


@pytest.mark.skipif(not HAS_NUMBA, reason="numba not installed")
def test_exogenous_numpy_numba_parity() -> None:
    """NumPy and Numba backends match on exogenous isolation and exo-exo coupling."""
    models = {bk: CoupledForecaster(6, backend=bk) for bk in ("numpy", "numba")}
    for m in models.values():
        m.register("room_temp", "real", role="state")
        m.register("heat_1", "binary", role="control")
        m.register("outside.temperature", "real", role="exogenous")
        m.register("outside.solar", "real", role="exogenous")

    rng = np.random.default_rng(29)
    room, out_temp = 70.0, 45.0
    for t in range(300):
        solar = max(0.0, 500.0 * float(np.sin(2.0 * np.pi * t / 180.0)))
        out_temp += 0.0001 * solar - 0.015 * (out_temp - 42.0) + float(rng.normal(0.0, 0.005))
        heat = int((t // 20) % 2)
        room += 0.08 * heat + 0.004 * (out_temp - room) + float(rng.normal(0.0, 0.005))
        obs: dict[str, float | None] = {
            "room_temp": round(room, 3),
            "heat_1": float(heat),
            "outside.temperature": round(out_temp, 3),
            "outside.solar": round(solar, 2),
        }
        for m in models.values():
            m.observe(t, obs)

    for dt in (0, 10, 40, 240):
        for ch in ("room_temp", "outside.temperature", "outside.solar"):
            assert _point(models["numpy"].predict(dt), ch) == pytest.approx(
                _point(models["numba"].predict(dt), ch), rel=1e-6, abs=1e-9
            )
    _assert_path_close(
        models["numpy"].predict_from({"outside.solar": 800.0})["outside.temperature"],
        models["numba"].predict_from({"outside.solar": 800.0})["outside.temperature"],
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
    ens.register("valve", "real", role="control")
    ens.register("setpoint", "real", role="sink")
    for t in range(15):
        ens.observe(t, {"valve": 0.0, "setpoint": 66.0})
    ens.observe(15, {"valve": 100.0, "setpoint": 72.0})
    assert int(ens.state.rejections[ens.registry["valve"]]) == 0
    assert int(ens.state.rejections[ens.registry["setpoint"]]) == 0
    assert _point(ens.predict(0), "valve") == pytest.approx(100.0, abs=0.0)
    assert _point(ens.predict(0), "setpoint") == pytest.approx(72.0, abs=0.0)

    # 3b. CoupledForecaster modulating inverter HVAC plant:
    # Boots at furnace_pct = 0.0, then steps across 0 / 25 / 50 / 75 / 100%
    m = CoupledForecaster(6, backend=backend)
    m.register("room_temp", "real", role="state")
    m.register("hallway", "real", role="state")
    m.register("outdoor", "real", role="exogenous")
    m.register("furnace_pct", "real", role="control")

    rng = np.random.default_rng(42)
    room = 68.0
    hall = 67.5
    levels = (0.0, 25.0, 50.0, 75.0, 100.0, 50.0, 0.0, 100.0, 25.0, 75.0)
    for t in range(600):
        outdoor = 38.0 + 6.0 * float(np.sin(2.0 * np.pi * t / 360.0))
        pct = 0.0 if t < 15 else levels[((t - 15) // 20) % len(levels)]
        # Verify instant 0 -> 100% step admission with zero quarantine / clipping
        room += 0.0014 * pct + 0.002 * (outdoor - room) + float(rng.normal(0.0, 0.004))
        hall += 0.0005 * pct + 0.002 * (outdoor - hall) + 0.015 * (room - hall)
        m.observe(
            t,
            {
                "room_temp": round(room, 3),
                "hallway": round(hall, 3),
                "outdoor": round(outdoor, 2),
                "furnace_pct": pct,
            },
        )
        if t == 0:
            # Real control answers on tick 0 (zero startup quarantine!)
            assert _point(m.predict(0), "furnace_pct") == pytest.approx(0.0, abs=0.0)
        if t == 15 + 20 * 4:  # step directly into 100.0
            assert _point(m.predict(0), "furnace_pct") == pytest.approx(100.0, abs=0.0)

    jf = m.registry["furnace_pct"]
    assert int(m.extra.clipped[jf]) == 0
    assert int(m.extra.quarantined[jf]) == 0

    # 3c. Stays strictly fixed when unheld during predict_from()
    cur_pct = _point(m.predict(0), "furnace_pct")
    unheld_pf = m.predict_from({"outdoor": 20.0})["furnace_pct"]
    assert unheld_pf is not None
    for _, val in unheld_pf:
        assert val == pytest.approx(cur_pct, abs=0.0)

    # 3d. Drives room_temp monotonically and proportionally at 0% vs 50% vs 100%
    p0 = dict(m.predict_from({"furnace_pct": 0.0, "outdoor": 38.0})["room_temp"] or [])
    p50 = dict(m.predict_from({"furnace_pct": 50.0, "outdoor": 38.0})["room_temp"] or [])
    p100 = dict(m.predict_from({"furnace_pct": 100.0, "outdoor": 38.0})["room_temp"] or [])
    assert p0[40] < p50[40] < p100[40]
    assert p100[40] - p0[40] > 2.5
    ratio = (p50[40] - p0[40]) / (p100[40] - p0[40])
    assert 0.35 <= ratio <= 0.65

    # 3e. Generalized actuation guard + silent-control hold:
    # Silence room_temp and drive furnace_pct=100% while hallway stays flat ->
    # room_temp must climb under furnace_pct (not collapse to hallway via static algebraic override)
    start_room = _point(m.predict(0), "room_temp")
    for k in range(40):
        m.observe(600 + k, {"hallway": 66.0, "outdoor": 38.0, "furnace_pct": 100.0})
    after_boost = _point(m.predict(0), "room_temp")
    assert after_boost > start_room + 1.0
    assert after_boost > 66.0 + 5.0

    # When furnace_pct itself goes silent, it stays held at 100.0
    m.observe(640, {"hallway": 66.0, "outdoor": 38.0})
    assert _point(m.predict(0), "furnace_pct") == pytest.approx(100.0, abs=0.0)


@pytest.mark.skipif(not HAS_NUMBA, reason="numba not installed")
def test_modulating_real_control_numpy_numba_parity() -> None:
    """NumPy and Numba backends match on modulating continuous actuators."""
    models = {bk: CoupledForecaster(6, backend=bk) for bk in ("numpy", "numba")}
    for m in models.values():
        m.register("room_temp", "real", role="state")
        m.register("outdoor", "real", role="exogenous")
        m.register("furnace_pct", "real", role="control")

    rng = np.random.default_rng(55)
    room = 68.0
    for t in range(300):
        outdoor = 40.0 + 4.0 * float(np.sin(t / 50.0))
        pct = float(((t // 15) % 5) * 25.0)
        room += 0.0012 * pct + 0.002 * (outdoor - room) + float(rng.normal(0.0, 0.005))
        obs: dict[str, float | None] = {
            "room_temp": round(room, 3),
            "outdoor": round(outdoor, 2),
            "furnace_pct": pct,
        }
        for m in models.values():
            m.observe(t, obs)

    for pct in (0.0, 50.0, 100.0):
        _assert_path_close(
            models["numpy"].predict_from({"furnace_pct": pct})["room_temp"],
            models["numba"].predict_from({"furnace_pct": pct})["room_temp"],
        )
    for dt in (0, 10, 40, 120):
        assert _point(models["numpy"].predict(dt), "room_temp") == pytest.approx(
            _point(models["numba"].predict(dt), "room_temp"), rel=1e-6, abs=1e-9
        )


# ---------------------------------------------------------------------------
# 4. Binary disturbance (kind="binary", role="exogenous")
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", BACKENDS)
def test_binary_exogenous_disturbance_drives_state_without_actuation_guard(backend: str) -> None:
    """An open-window sensor (kind='binary', role='exogenous') drives room_temp
    cooling without being driven by room_temp and without tripping _ACT_GUARD."""
    m_exo = CoupledForecaster(6, backend=backend)
    m_exo.register("room_temp", "real", role="state")
    m_exo.register("peer_temp", "real", role="state")
    m_exo.register("window_open", "binary", role="exogenous")

    m_ctrl = CoupledForecaster(6, backend=backend)
    m_ctrl.register("room_temp", "real", role="state")
    m_ctrl.register("peer_temp", "real", role="state")
    m_ctrl.register("window_open", "binary", role="control")

    m_isolated = CoupledForecaster(6, backend=backend)
    m_isolated.register("window_open", "binary", role="exogenous")

    rng = np.random.default_rng(77)
    for t in range(520):
        window = 1 if (t % 90) < 20 else 0
        # Fast algebraic sensor pair (peer_temp -> room_temp) with open-window cooling
        peer = 65.0 + 7.0 * float(np.sin(2.0 * np.pi * t / 36.0)) + float(rng.normal(0.0, 0.05))
        room = 1.2 * peer - 10.0 - 1.5 * window + float(rng.normal(0.0, 0.08))
        obs: dict[str, float | None] = {
            "room_temp": round(room, 3),
            "peer_temp": round(peer, 3),
            "window_open": float(window),
        }
        m_exo.observe(t, obs)
        m_ctrl.observe(t, obs)
        m_isolated.observe(t, {"window_open": float(window)})

    # 4a. Window open cools room_temp below window closed in predict_from()
    p_open = m_exo.predict_from({"window_open": 1})["room_temp"]
    p_closed = m_exo.predict_from({"window_open": 0})["room_temp"]
    assert p_open is not None and p_closed is not None
    assert dict(p_open)[20] < dict(p_closed)[20] - 0.5

    # 4b. window_open is binary (returns None in predict_from) and its online forecast
    # is bit-identical to an isolated model with no room_temp/peer_temp!
    assert m_exo.predict_from({"room_temp": 95.0})["window_open"] is None
    for arm in ("base", "coupled"):
        for dt in (0, 10, 40, 120):
            assert m_exo.predict(dt, arm)["window_open"] == (
                m_isolated.predict(dt, arm)["window_open"]
            )

    # 4c. Does NOT falsely trip _ACT_GUARD: during room_temp blackout while peer_temp
    # oscillates smoothly, role='exogenous' keeps the static algebraic override active
    # and tracks room_temp significantly tighter than mis-tagging window_open as role='control'!
    j_room = m_exo.registry["room_temp"]
    j_win = m_exo.registry["window_open"]
    assert abs(float(m_exo.fusion.rate_weights[j_room, 1 + j_win])) > 0.01

    errs_exo: list[float] = []
    errs_ctrl: list[float] = []
    for k in range(60):
        t = 520 + k
        peer_now = 65.0 + 7.0 * float(np.sin(2.0 * np.pi * t / 36.0))
        true_room = 1.2 * peer_now - 10.0
        obs_b: dict[str, float | None] = {"peer_temp": round(peer_now, 3), "window_open": 0.0}
        m_exo.observe(t, obs_b)
        m_ctrl.observe(t, obs_b)
        errs_exo.append(abs(_point(m_exo.predict(0), "room_temp") - true_room))
        errs_ctrl.append(abs(_point(m_ctrl.predict(0), "room_temp") - true_room))
    assert float(np.mean(errs_exo)) < 0.75 * float(np.mean(errs_ctrl))
    assert float(np.mean(errs_exo)) < 1.2


@pytest.mark.skipif(not HAS_NUMBA, reason="numba not installed")
def test_binary_exogenous_numpy_numba_parity() -> None:
    """NumPy and Numba backends match on binary exogenous disturbances."""
    models = {bk: CoupledForecaster(4, backend=bk) for bk in ("numpy", "numba")}
    for m in models.values():
        m.register("room_temp", "real", role="state")
        m.register("window_open", "binary", role="exogenous")

    rng = np.random.default_rng(88)
    room = 70.0
    for t in range(260):
        window = 1 if (t % 60) < 15 else 0
        room += (-0.09 if window else 0.025) + float(rng.normal(0.0, 0.005))
        obs: dict[str, float | None] = {"room_temp": round(room, 3), "window_open": float(window)}
        for m in models.values():
            m.observe(t, obs)

    for w in (0, 1):
        _assert_path_close(
            models["numpy"].predict_from({"window_open": w})["room_temp"],
            models["numba"].predict_from({"window_open": w})["room_temp"],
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
        m.register("s_default", "real")
        m.register("c_default", "binary")
        m.register("c_real", "real", role="control")
        m.register("e_real", "real", role="exogenous")
        m.register("e_bin", "binary", role="exogenous")
        m.register("k_sink", "real", role="sink")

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
        m.register("s_default", "real")
        m.register("s_default", "real", role="state")
        m.register("c_default", "binary", role="control")
        m.register("k_sink", "real", role="sink")

        # Invalid role or role mismatch
        with pytest.raises(ValueError, match="invalid role"):
            m.register("bad", "real", role="bogus")
        with pytest.raises(ValueError, match="retire to change type"):
            m.register("s_default", "real", role="sink")
        with pytest.raises(ValueError, match="retire to change type"):
            m.register("c_real", "real", role="state")

        # retire() resets slot role cleanly and allows re-registering with a new role
        jk = m.registry["k_sink"]
        m.retire("k_sink")
        assert "k_sink" not in m.channel_roles
        assert int(m.roles[jk]) == ROLE_STATE
        m.register("k_sink", "real", role="exogenous")
        assert m.channel_roles["k_sink"] == "exogenous"


def test_default_roles_bit_identical_to_explicit_defaults() -> None:
    """Omitting role produces bit-identical predictions to explicit state/control defaults."""
    m_implicit = CoupledForecaster(4, backend="numpy")
    m_explicit = CoupledForecaster(4, backend="numpy")
    m_implicit.register("x", "real")
    m_implicit.register("u", "binary")
    m_explicit.register("x", "real", role="state")
    m_explicit.register("u", "binary", role="control")

    rng = np.random.default_rng(3)
    x = 70.0
    for t in range(180):
        u = int((t // 15) % 2)
        x += (0.06 if u else -0.04) + float(rng.normal(0.0, 0.01))
        obs: dict[str, float | None] = {"x": round(x, 3), "u": float(u)}
        m_implicit.observe(t, obs)
        m_explicit.observe(t, obs)

    for dt in (0, 10, 40, 240):
        assert m_implicit.predict(dt) == m_explicit.predict(dt)
    _assert_path_exact(
        m_implicit.predict_from({"u": 1})["x"],
        m_explicit.predict_from({"u": 1})["x"],
    )


def test_checkpoint_roundtrip_legacy_fallback_and_cross_backend(tmp_path: Path) -> None:
    """save()/load() preserves all 4 roles on EnsembleForecaster (v2) and
    CoupledForecaster (v3), supports NumPy<->Numba cross-load, rejects invalid
    role payloads, and defaults legacy checkpoints without 'roles' cleanly."""
    # --- EnsembleForecaster ---
    ens = EnsembleForecaster(capacity=6, backend="numpy")
    ens.register("st", "real", role="state")
    ens.register("ct", "real", role="control")
    ens.register("ex", "real", role="exogenous")
    ens.register("sk", "real", role="sink")
    ens.register("bx", "binary", role="exogenous")
    for t in range(80):
        ens.observe(
            t,
            {
                "st": 70.0 + 0.05 * t,
                "ct": 100.0 if t >= 20 else 0.0,
                "ex": 40.0 + 2.0 * float(np.sin(t / 15.0)),
                "sk": 72.0 if t >= 40 else 66.0,
                "bx": float(t % 2),
            },
        )
    p_ens = tmp_path / "ens_roles.npz"
    ens.save(p_ens)
    with np.load(p_ens, allow_pickle=False) as z:
        meta = json.loads(str(z["metadata"]))
        assert meta["format_version"] == 2
        assert "roles" in z.files
        ens_raw: dict[str, Any] = {k: z[k] for k in z.files}

    ens_reloaded = EnsembleForecaster.load(p_ens, backend="numba" if HAS_NUMBA else "numpy")
    assert dict(ens_reloaded.channel_roles) == dict(ens.channel_roles)
    assert ens_reloaded.state_bytes == ens.state_bytes
    assert ens_reloaded.predict(40) == pytest.approx(ens.predict(40), abs=0.0)

    # Legacy ensemble checkpoint without "roles"
    p_ens_legacy = tmp_path / "ens_legacy.npz"
    with p_ens_legacy.open("wb") as fh:
        np.savez_compressed(fh, **{k: v for k, v in ens_raw.items() if k != "roles"})
    ens_leg = EnsembleForecaster.load(p_ens_legacy)
    assert ens_leg.channel_roles["st"] == "state"
    assert ens_leg.channel_roles["ct"] == "state"
    assert ens_leg.channel_roles["bx"] == "control"

    # --- CoupledForecaster ---
    cpl = CoupledForecaster(capacity=6, backend="numpy")
    cpl.register("room", "real", role="state")
    cpl.register("valve", "real", role="control")
    cpl.register("outdoor", "real", role="exogenous")
    cpl.register("window", "binary", role="exogenous")
    cpl.register("target", "real", role="sink")
    for t in range(140):
        cpl.observe(
            t,
            {
                "room": 69.0 + 0.02 * float(np.sin(t / 20.0)),
                "valve": 50.0 if t % 30 < 15 else 0.0,
                "outdoor": 42.0 + 3.0 * float(np.cos(t / 25.0)),
                "window": float(t % 40 < 10),
                "target": 71.0 if t >= 70 else 67.0,
            },
        )
    p_cpl = tmp_path / "cpl_roles.npz"
    cpl.save(p_cpl)
    with np.load(p_cpl, allow_pickle=False) as z:
        meta_c = json.loads(str(z["metadata"]))
        assert meta_c["format_version"] == 4
        assert "roles" in z.files
        cpl_raw: dict[str, Any] = {k: z[k] for k in z.files}

    cpl_reloaded = CoupledForecaster.load(p_cpl, backend="numba" if HAS_NUMBA else "numpy")
    assert dict(cpl_reloaded.channel_roles) == dict(cpl.channel_roles)
    assert cpl_reloaded.state_bytes == cpl.state_bytes
    for dt in (0, 10, 40, 120):
        assert cpl_reloaded.predict(dt) == pytest.approx(cpl.predict(dt), abs=1e-9)
    _assert_path_close(
        cpl_reloaded.predict_from({"valve": 100.0})["room"],
        cpl.predict_from({"valve": 100.0})["room"],
    )

    # Legacy coupled v3 checkpoint without "roles"
    p_cpl_legacy = tmp_path / "cpl_legacy.npz"
    with p_cpl_legacy.open("wb") as fh:
        np.savez_compressed(fh, **{k: v for k, v in cpl_raw.items() if k != "roles"})
    cpl_leg = CoupledForecaster.load(p_cpl_legacy)
    assert cpl_leg.channel_roles["room"] == "state"
    assert cpl_leg.channel_roles["valve"] == "state"
    assert cpl_leg.channel_roles["window"] == "control"

    # Corrupted roles payload in checkpoint raises ValueError
    p_bad = tmp_path / "cpl_bad_roles.npz"
    bad_raw = dict(cpl_raw)
    bad_raw["roles"] = np.full(6, 99, dtype=np.uint8)
    with p_bad.open("wb") as fh:
        np.savez_compressed(fh, **bad_raw)
    with pytest.raises(ValueError, match="invalid roles"):
        CoupledForecaster.load(p_bad)
