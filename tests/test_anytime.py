"""Tests for ECHO's anytime prediction API: lazy Rollout cursor, horizon-free
predict/error, skill/effective_horizon, and multi-age shadow uncertainty."""

from __future__ import annotations

import itertools
import math
from pathlib import Path

import numpy as np
import pytest

import echo._fast as acceleration
from echo import SHADOW_AGES, CoupledForecaster, EnsembleForecaster, Rollout
from echo.ensemble import fast_horizon_index
from echo.fusion import HoldValue

HAS_NUMBA = acceleration.available()


def _train_thermal_system(
    minutes: int = 420,
    backend: str = "numpy",
    horizons: tuple[int, ...] = (10, 20, 40, 120, 240, 480),
) -> CoupledForecaster:
    """Two-room + outdoor + binary heat + modulating valve + sink setpoint system."""
    m = CoupledForecaster(capacity=8, backend=backend, horizons=horizons)
    m.register("room", "real", role="state")
    m.register("outdoor", "real", role="exogenous")
    m.register("heat", "binary", role="control")
    m.register("valve", "real", role="control")
    m.register("target", "real", role="sink")

    rng = np.random.default_rng(23)
    room = 68.0
    for t in range(minutes):
        outdoor = 42.0 + 10.0 * math.sin(2.0 * math.pi * t / 180.0)
        heat = int((t // 20) % 2)
        valve = 100.0 if ((t // 35) % 2 == 1) else 0.0
        target = 72.0 if ((t // 60) % 2 == 1) else 66.0
        room += (
            0.07 * heat
            + 0.0005 * valve
            + 0.006 * (outdoor - room)
            + float(rng.normal(0.0, 0.004))
        )
        m.observe(
            t,
            {
                "room": round(room, 3),
                "outdoor": round(outdoor, 3),
                "heat": float(heat),
                "valve": valve,
                "target": target,
            },
        )
    return m


def _train_periodic_and_walk(
    minutes: int = 960,
    backend: str = "numpy",
) -> CoupledForecaster:
    """Model with one highly predictable periodic channel and one noisy random walk."""
    m = CoupledForecaster(capacity=6, backend=backend)
    m.register("periodic", "real", role="state")
    m.register("peer", "real", role="exogenous")
    m.register("walk", "real", role="state")

    rng = np.random.default_rng(77)
    walk = 50.0
    for t in range(minutes):
        peer = 10.0 + 6.0 * math.sin(2.0 * math.pi * t / 96.0)
        periodic = 70.0 + 5.0 * math.sin(2.0 * math.pi * t / 96.0) + float(rng.normal(0.0, 0.05))
        walk += float(rng.normal(0.0, 0.25))
        m.observe(
            t,
            {
                "periodic": round(periodic, 3),
                "peer": round(peer, 3),
                "walk": round(walk, 3),
            },
        )
    return m


def test_rollout_lazy_zero_upfront_steps_caching_and_long_horizons() -> None:
    """Rollout construction runs 0 steps, advances lazily to ceil(t), caches
    earlier/repeated queries, interpolates fractional t, and has no 480-step wall."""
    m = _train_thermal_system(360)
    before_xhat = m.fusion.xhat.copy()
    before_ring = m.fusion.ring.copy()

    traj = m.rollout({"heat": 1, "outdoor": 35.0})
    assert isinstance(traj, Rollout)
    assert traj.steps_simulated == 0

    # Tick 0 runs 0 simulation steps
    p0 = traj.at(0)
    assert traj.steps_simulated == 0
    assert p0["room"] == pytest.approx(m.predict(0)["room"], abs=0.0)
    assert p0["heat"] is None  # binary channels return None

    # Advancing to t=12.4 simulates exactly ceil(12.4) = 13 steps
    p12_4 = traj.at(12.4)
    assert traj.steps_simulated == 13
    p12 = traj.at(12)
    p13 = traj.at(13)
    assert traj.steps_simulated == 13  # cached!
    assert p12_4["room"] is not None and p12["room"] is not None and p13["room"] is not None
    expected_interp = p12["room"] + 0.4 * (p13["room"] - p12["room"])
    assert p12_4["room"] == pytest.approx(expected_interp, abs=1e-12)

    # Repeated and earlier queries never re-simulate
    assert traj.at(5)["room"] is not None
    assert traj.at(12.4)["room"] == pytest.approx(p12_4["room"], abs=0.0)
    assert traj.steps_simulated == 13

    # Past old 480-step wall: t = 1000 and t = 1500.5 work seamlessly
    p1000 = traj.at(1000)
    assert traj.steps_simulated == 1000
    assert p1000["room"] is not None and math.isfinite(p1000["room"])

    p1500_5 = traj.at(1500.5)
    assert traj.steps_simulated == 1501
    assert p1500_5["room"] is not None and math.isfinite(p1500_5["room"])
    p1500 = traj.at(1500)["room"]
    p1501 = traj.at(1501)["room"]
    assert p1500 is not None and p1501 is not None
    assert p1500_5["room"] == pytest.approx(0.5 * (p1500 + p1501), abs=1e-12)

    # Invalid times raise ValueError
    with pytest.raises(ValueError, match="unsupported horizon"):
        traj.at(-0.5)
    with pytest.raises(ValueError, match="unsupported horizon"):
        traj.at(float("nan"))

    # Pure read-only: parent model state untouched
    assert np.array_equal(before_xhat, m.fusion.xhat, equal_nan=True)
    assert np.array_equal(before_ring, m.fusion.ring, equal_nan=True)


def test_rollout_sample_single_advance_and_type_preservation() -> None:
    """sample(times) advances once to ceil(max(times)), matches at(t), and preserves int knots."""
    m = _train_thermal_system(360)
    traj = m.rollout({"heat": 1})
    assert traj.steps_simulated == 0

    int_knots = [0, 5, 25, 60]
    sampled = traj.sample(int_knots)
    assert traj.steps_simulated == 60
    room_pts = sampled["room"]
    assert room_pts is not None
    assert [t for t, _ in room_pts] == int_knots
    assert all(isinstance(t, int) for t, _ in room_pts)
    for t, val in room_pts:
        assert val == pytest.approx(traj.at(t)["room"], abs=0.0)
    assert traj.steps_simulated == 60

    float_knots = [0.0, 12.5, 90.25]
    sampled_f = traj.sample(float_knots)
    assert traj.steps_simulated == 91
    room_f = sampled_f["room"]
    assert room_f is not None
    for t, val in room_f:
        assert val == pytest.approx(traj.at(t)["room"], abs=0.0)


def test_rollout_hold_forms_and_causal_roles() -> None:
    """Supports scalar, sequence (holding tail), and 1-indexed callable u(k) holds
    on binary and real control/exogenous channels while respecting causal roles."""
    m = _train_thermal_system(420)

    # 1. Sequence holding last element past its length
    seq = [30.0, 32.0, 35.0]
    t_seq = m.rollout({"outdoor": seq, "heat": 1})
    assert t_seq.at(1)["outdoor"] == pytest.approx(30.0)
    assert t_seq.at(2)["outdoor"] == pytest.approx(32.0)
    assert t_seq.at(3)["outdoor"] == pytest.approx(35.0)
    assert t_seq.at(25)["outdoor"] == pytest.approx(35.0)  # holds last element

    # 2. Callable u(k) receiving 1-indexed integer step k >= 1
    seen_ks: list[int] = []

    def binary_schedule(k: int) -> int:
        seen_ks.append(k)
        return 1 if k <= 15 else 0

    def valve_ramp(k: int) -> float:
        return min(100.0, 5.0 * k)

    t_call = m.rollout({"heat": binary_schedule, "valve": valve_ramp})
    assert t_call.steps_simulated == 0
    assert seen_ks == []  # 0 callable evaluations at construction
    v10 = t_call.at(10)
    assert seen_ks == list(range(1, 11))
    assert v10["valve"] == pytest.approx(50.0)
    v25 = t_call.at(25)
    assert seen_ks == list(range(1, 26))
    assert v25["valve"] == pytest.approx(100.0)

    # Comparing always-on vs always-off binary callable
    r_on = m.rollout({"heat": lambda _k: 1}).at(60)["room"]
    r_off = m.rollout({"heat": lambda _k: 0}).at(60)["room"]
    assert r_on is not None and r_off is not None
    assert r_on > r_off + 0.5

    # Invalid callable outputs raise ValueError cleanly
    bad_bin = m.rollout({"heat": lambda _k: 0.5})
    with pytest.raises(ValueError, match="0/1 on binary"):
        bad_bin.at(1)
    bad_nan = m.rollout({"valve": lambda _k: float("nan")})
    with pytest.raises(ValueError, match="must be finite"):
        bad_nan.at(1)

    # 3. Causal roles respected:
    # - unheld real control (valve) stays strictly fixed
    anchor_valve = m.predict(0)["valve"]
    assert anchor_valve is not None
    t_unheld = m.rollout({"heat": 1, "outdoor": 20.0})
    assert t_unheld.at(60)["valve"] == pytest.approx(anchor_valve, abs=0.0)
    # - sink (target) does not feed back into room or outdoor
    t_sink_hi = m.rollout({"heat": 0, "target": 90.0})
    t_sink_lo = m.rollout({"heat": 0, "target": 50.0})
    assert t_sink_hi.at(60)["room"] == pytest.approx(t_sink_lo.at(60)["room"], abs=0.0)
    assert t_sink_hi.at(60)["outdoor"] == pytest.approx(t_sink_lo.at(60)["outdoor"], abs=0.0)
    # - exogenous (outdoor) isolated from state/control
    t_exo_a = m.rollout({"heat": 1, "valve": 100.0})
    t_exo_b = m.rollout({"heat": 0, "valve": 0.0})
    assert t_exo_a.at(60)["outdoor"] == pytest.approx(t_exo_b.at(60)["outdoor"], abs=0.0)


def test_rollout_time_to_early_exit_exact_crossing_and_steady_state() -> None:
    """time_to exits immediately on first 1-tick crossing, computes exact linear
    interpolation, settles naturally to inf without a 480 cutoff, and honors max_steps."""
    m = _train_thermal_system(420)
    anchor = m.predict(0)["room"]
    assert anchor is not None

    # 1. Already reached at tick 0 -> 0.0 with 0 steps simulated
    t0 = m.rollout({"heat": 1})
    assert t0.time_to("room", anchor, "above") == 0.0
    assert t0.steps_simulated == 0
    assert t0.time_to("heat", 0.5, "above") == math.inf
    assert t0.steps_simulated == 0

    # 2. Early exit at a small crossing -> steps_simulated == ceil(eta) and exact 1-tick interp
    t_early = m.rollout({"heat": 1, "valve": 100.0, "outdoor": 60.0})
    target_lvl = anchor + 0.35
    eta = t_early.time_to("room", target_lvl, "above")
    assert math.isfinite(eta) and 0.0 < eta < 30.0
    assert t_early.steps_simulated == math.ceil(eta)

    k_hi = math.ceil(eta)
    k_lo = k_hi - 1
    y_lo = t_early.at(k_lo)["room"]
    y_hi = t_early.at(k_hi)["room"]
    assert y_lo is not None and y_hi is not None
    expected_eta = k_lo + (target_lvl - y_lo) / (y_hi - y_lo)
    assert eta == pytest.approx(expected_eta, abs=1e-12)
    assert t_early.at(eta)["room"] == pytest.approx(target_lvl, abs=1e-12)

    # 3. Steady-state convergence returns inf naturally (never stuck at 480)
    t_inf = m.rollout({"heat": 0, "valve": 0.0, "outdoor": 40.0})
    eta_inf = t_inf.time_to("room", anchor + 50.0, "above")
    assert math.isinf(eta_inf)
    assert t_inf.steps_simulated > 12

    # 4. max_steps guard stops early on both constant and oscillating callable holds
    t_guard = m.rollout({"heat": 1})
    eta_guard = t_guard.time_to("room", anchor + 50.0, "above", max_steps=25)
    assert math.isinf(eta_guard)
    assert t_guard.steps_simulated == 25

    t_osc = m.rollout({"heat": lambda k: int((k // 5) % 2)})
    eta_osc = t_osc.time_to("room", anchor + 100.0, "above", max_steps=40)
    assert math.isinf(eta_osc)
    assert t_osc.steps_simulated == 40


def test_rollout_stale_cursor_invalidation() -> None:
    """Querying a Rollout cursor after observe(), retire(), or register() raises RuntimeError."""
    m = _train_thermal_system(200)
    traj_obs = m.rollout({"heat": 1})
    assert traj_obs.at(5)["room"] is not None

    # After observe() -> stale
    m.observe(200, {"room": 69.0, "outdoor": 42.0, "heat": 1.0, "valve": 50.0, "target": 70.0})
    with pytest.raises(RuntimeError, match="rollout cursor is stale"):
        traj_obs.at(10)
    with pytest.raises(RuntimeError, match="rollout cursor is stale"):
        traj_obs.sample([0, 5])
    with pytest.raises(RuntimeError, match="rollout cursor is stale"):
        traj_obs.time_to("room", 70.0, "above")
    with pytest.raises(RuntimeError, match="rollout cursor is stale"):
        traj_obs.uncertainty(10)

    # After retire() -> stale
    traj_ret = m.rollout({"heat": 1})
    m.retire("target")
    with pytest.raises(RuntimeError, match="rollout cursor is stale"):
        traj_ret.at(5)

    # After register() -> stale
    traj_reg = m.rollout({"heat": 1})
    m.register("extra_room", "real")
    with pytest.raises(RuntimeError, match="rollout cursor is stale"):
        traj_reg.at(5)


def test_predict_from_at_and_time_to_delegation() -> None:
    """predict_from(hold, at=...) and time_to(...) support arbitrary knots past 480."""
    m = _train_thermal_system(360)

    # Held predict_from with custom at past 480
    knots = [0, 15, 600, 1000]
    pf_held = m.predict_from({"heat": 1}, at=knots)
    traj = m.rollout({"heat": 1})
    assert pf_held["room"] == traj.sample(knots)["room"]
    assert pf_held["heat"] is None

    # Empty hold with response=False and custom at past 480 delegates to predict()
    pf_empty = m.predict_from({}, response=False, at=[0, 40, 480, 900.5])
    assert pf_empty["room"] is not None
    for t, val in pf_empty["room"]:
        assert val == pytest.approx(m.predict(t, arm="coupled")["room"], abs=1e-12)

    # Positional response still works
    pf_resp = m.predict_from({}, True, at=[0, 20, 60])
    assert pf_resp["room"] is not None and len(pf_resp["room"]) == 3

    # time_to delegates to Rollout
    anchor = m.predict(0)["room"]
    assert anchor is not None
    assert m.time_to({"heat": 1}, "room", anchor + 0.3, "above") == pytest.approx(
        m.rollout({"heat": 1}).time_to("room", anchor + 0.3, "above"), abs=1e-12
    )


def test_horizon_free_predict_error_continuity_diurnal_and_custom_horizons() -> None:
    """predict(t) and error(t) extrapolate smoothly past max(horizons) with C0 continuity,
    monotonic uncertainty, diurnal continuation, and custom short horizons without IndexError."""
    m = _train_periodic_and_walk(960)
    h_max = float(m.base.horizons[-1])

    # C0 continuity at h_max for CoupledForecaster (both arms) and EnsembleForecaster
    for arm in ("base", "coupled"):
        p_at = m.predict(h_max, arm)["periodic"]
        p_just_past = m.predict(h_max + 1e-6, arm)["periodic"]
        assert p_at is not None and p_just_past is not None
        assert p_just_past == pytest.approx(p_at, abs=1e-3)

        e_at = m.error(h_max, arm)["periodic"]
        e_just_past = m.error(h_max + 1e-6, arm)["periodic"]
        e_1000 = m.error(1000.0, arm)["periodic"]
        e_5000 = m.error(5000.0, arm)["periodic"]
        assert e_at is not None and e_just_past is not None
        assert e_1000 is not None and e_5000 is not None
        assert e_just_past.uncertainty == pytest.approx(e_at.uncertainty, abs=1e-4)
        assert e_1000.residual is None and e_1000.z_score is None
        assert e_at.uncertainty <= e_1000.uncertainty <= e_5000.uncertainty

    # Diurnal phase continuation: periodic signal (period ~96) keeps oscillating at t = 960..1056
    vals_far = [m.predict(960.0 + k)["periodic"] for k in range(0, 96, 12)]
    assert all(v is not None and math.isfinite(v) for v in vals_far)
    spread = max(v for v in vals_far if v is not None) - min(v for v in vals_far if v is not None)
    assert spread > 4.0  # retains strong diurnal amplitude past h_max=480

    # EnsembleForecaster directly: C0 continuity & binary clamp past max(horizons)
    ens = EnsembleForecaster(capacity=4, horizons=(5, 15, 60))
    ens.register("wave", "real")
    ens.register("flag", "binary")
    for t in range(320):
        ens.observe(
            t,
            {
                "wave": 50.0 + 4.0 * math.sin(2.0 * math.pi * t / 48.0),
                "flag": float((t // 12) % 2),
            },
        )
    p60 = ens.predict(60.0)["wave"]
    p60_eps = ens.predict(60.0001)["wave"]
    assert p60 is not None and p60_eps is not None
    assert p60_eps == pytest.approx(p60, abs=1e-2)
    pfar = ens.predict(1200.5)
    assert pfar["wave"] is not None and math.isfinite(pfar["wave"])
    assert pfar["flag"] is not None and 0.0 <= pfar["flag"] <= 1.0

    # Custom short/non-default horizons work with zero IndexError in both backends
    assert fast_horizon_index((10, 20, 40, 120, 240, 480)) == 2
    assert fast_horizon_index((5, 15, 60)) == 2
    assert fast_horizon_index((5, 15)) == 1
    assert fast_horizon_index((10,)) == 0

    for hs in ((5, 15, 60), (5, 15), (10,)):
        for bk in ("numpy", "numba") if HAS_NUMBA else ("numpy",):
            mc = CoupledForecaster(capacity=4, horizons=hs, lam=0.3, fast_decay=120.0, backend=bk)
            mc.register("x", "real")
            mc.register("u", "binary")
            for t in range(150):
                mc.observe(t, {"x": 70.0 + 0.5 * math.sin(t / 10.0), "u": float((t // 10) % 2)})
            px = mc.predict(hs[-1] + 200.0)["x"]
            ex = mc.error(hs[-1] + 200.0)["x"]
            assert px is not None and math.isfinite(px)
            assert ex is not None and math.isfinite(ex.uncertainty) and ex.residual is None


def test_skill_and_effective_horizon() -> None:
    """Predictable periodic signal has much higher skill & effective_horizon than random walk,
    skill(effective_horizon) matches min_skill, and skill(t) -> 0 as t -> inf."""
    m = _train_periodic_and_walk(960)

    # Fresh at t=0 -> skill 1.0
    sk0 = m.skill(0.0)
    assert sk0["periodic"] == pytest.approx(1.0)
    assert sk0["walk"] == pytest.approx(1.0)

    # Periodic signal has strong skill at h=120 and h=480, while walk has near-zero skill
    sk120 = m.skill(120.0)
    assert sk120["periodic"] is not None and sk120["walk"] is not None
    assert sk120["periodic"] > 0.5
    assert sk120["periodic"] > sk120["walk"] + 0.3

    # Skill decays smoothly toward 0 as t -> inf
    sk_far = m.skill(50_000.0)["periodic"]
    assert sk_far is not None and abs(sk_far) < 1e-4

    # Effective horizon: periodic >> walk, and skill(effective_horizon) == min_skill
    eh = m.effective_horizon(min_skill=0.2)
    eh_per = eh["periodic"]
    eh_wlk = eh["walk"]
    assert eh_per is not None and eh_wlk is not None
    assert eh_per > eh_wlk + 100.0
    assert eh_per > 480.0  # past h_max via closed-form exponential solve!
    sk_at_eh = m.skill(eh_per)["periodic"]
    assert sk_at_eh == pytest.approx(0.2, abs=1e-9)

    # Also test an inside-[0, h_max] effective horizon crossing if min_skill is high
    sk_hmax = m.skill(480.0)["periodic"]
    assert sk_hmax is not None
    if sk_hmax > 0.1:
        eh_tight = m.effective_horizon(min_skill=min(0.99, sk_hmax + 0.02))["periodic"]
        assert eh_tight is not None
        if eh_tight > 0.0:
            assert m.skill(eh_tight)["periodic"] == pytest.approx(
                min(0.99, sk_hmax + 0.02), abs=1e-9
            )

    # Validation checks
    with pytest.raises(ValueError, match="unsupported horizon"):
        m.skill(-1.0)
    with pytest.raises(ValueError, match="min_skill"):
        m.effective_horizon(min_skill=0.0)
    with pytest.raises(ValueError, match="min_skill"):
        m.effective_horizon(min_skill=1.0)

    # Silent tick: skill(0) uses shadow skill for real channel and None for silent binary
    m2 = _train_thermal_system(360)
    m2.observe(360, {"outdoor": 42.0})  # room & heat silent
    sk_sil = m2.skill(0.0)
    assert sk_sil["outdoor"] == pytest.approx(1.0)
    assert sk_sil["heat"] is None
    assert sk_sil["room"] is not None and math.isfinite(sk_sil["room"])


def test_multi_age_shadow_uncertainty_autogrow_and_checkpoint(tmp_path: Path) -> None:
    """Multi-age shadow tracking populates SHADOW_AGES=(5,15,45,135), powers
    monotonic traj.uncertainty(t), survives auto-grow resize_state and save/load."""
    m = CoupledForecaster(capacity=4, backend="numpy")
    m.register("room", "real", role="state")
    m.register("outdoor", "real", role="exogenous")
    m.register("heat", "binary", role="control")

    rng = np.random.default_rng(101)
    room = 68.0
    for t in range(520):
        outdoor = 40.0 + 8.0 * math.sin(2.0 * math.pi * t / 180.0)
        heat = int((t // 20) % 2)
        room += 0.07 * heat + 0.005 * (outdoor - room) + float(rng.normal(0.0, 0.01))
        m.observe(t, {"room": round(room, 3), "outdoor": round(outdoor, 3), "heat": float(heat)})

    jr = m.registry["room"]
    assert SHADOW_AGES == (5, 15, 45, 135)
    assert np.all(m.fusion.shadow_age_count[jr] > 0)
    assert np.all(m.fusion.shadow_age_err[jr] > 0.0)

    # traj.uncertainty(t): 0.0 at t=0 when fresh, 0.0 on held channel, monotonic with t
    traj = m.rollout({"heat": 1, "outdoor": 30.0})
    u0 = traj.uncertainty(0.0)
    assert u0["room"] == pytest.approx(0.0)
    assert u0["heat"] is None
    assert traj.uncertainty(50.0)["outdoor"] == pytest.approx(0.0)  # held real channel

    ts = [0.0, 5.0, 15.0, 45.0, 135.0, 400.0, 1200.0]
    us = [traj.uncertainty(t)["room"] for t in ts]
    assert all(u is not None and math.isfinite(u) for u in us)
    u_vals = [float(u) for u in us if u is not None]
    for a, b in itertools.pairwise(u_vals):
        assert b >= a - 1e-12
    assert u_vals[-1] > u_vals[1]

    # Auto-grow preserves shadow_age_err / shadow_age_count bit-for-bit
    snap_err = m.fusion.shadow_age_err[:3].copy()
    snap_cnt = m.fusion.shadow_age_count[:3].copy()
    snap_u45 = traj.uncertainty(45.0)["room"]
    m.register("ch_a", "real")
    m.register("ch_b", "real")  # triggers 4 -> 8 auto-grow
    assert len(m.fusion.xhat) == 8
    assert np.array_equal(m.fusion.shadow_age_err[:3], snap_err)
    assert np.array_equal(m.fusion.shadow_age_count[:3], snap_cnt)
    assert m.rollout({"heat": 1, "outdoor": 30.0}).uncertainty(45.0)["room"] == pytest.approx(
        snap_u45, abs=0.0
    )

    # Checkpoint save/load round-trip preserves multi-age shadow arrays & uncertainty
    ck = tmp_path / "anytime.npz"
    m.save(ck)
    loaded = CoupledForecaster.load(ck)
    assert np.array_equal(loaded.fusion.shadow_age_err, m.fusion.shadow_age_err)
    assert np.array_equal(loaded.fusion.shadow_age_count, m.fusion.shadow_age_count)
    assert np.array_equal(
        loaded.fusion.shadow_long_xhat, m.fusion.shadow_long_xhat, equal_nan=True
    )
    assert loaded.rollout({"heat": 1}).uncertainty(135.0)["room"] == pytest.approx(
        m.rollout({"heat": 1}).uncertainty(135.0)["room"], abs=0.0
    )


@pytest.mark.skipif(not HAS_NUMBA, reason="numba not installed")
def test_anytime_numpy_numba_parity() -> None:
    """NumPy and Numba backends match across Rollout, at, sample, time_to,
    uncertainty, predict(>480), error(>480), skill, and effective_horizon."""
    m_np = _train_thermal_system(420, backend="numpy")
    m_nb = _train_thermal_system(420, backend="numba")

    # Multi-age shadow state parity
    np.testing.assert_allclose(
        m_np.fusion.shadow_age_err, m_nb.fusion.shadow_age_err, rtol=1e-6, atol=1e-9
    )
    np.testing.assert_array_equal(m_np.fusion.shadow_age_count, m_nb.fusion.shadow_age_count)

    def _heat_fn(k: int) -> int:
        return 1 if k % 10 < 5 else 0

    def _valve_fn(k: int) -> float:
        return min(100.0, 2.0 * k)

    # Rollout parity across scalar, sequence, and callable holds + past 480
    holds: list[dict[str, HoldValue]] = [
        {"heat": 1, "outdoor": 30.0},
        {"outdoor": [40.0 - 0.1 * k for k in range(30)], "heat": 0},
        {"heat": _heat_fn, "valve": _valve_fn},
    ]
    for hold in holds:
        r_np = m_np.rollout(hold)
        r_nb = m_nb.rollout(hold)
        for t in (0.0, 7.5, 40.0, 240.0, 720.25):
            v_np = r_np.at(t)["room"]
            v_nb = r_nb.at(t)["room"]
            assert v_np is not None and v_nb is not None
            assert v_np == pytest.approx(v_nb, rel=1e-6, abs=1e-9)
            u_np = r_np.uncertainty(t)["room"]
            u_nb = r_nb.uncertainty(t)["room"]
            assert u_np is not None and u_nb is not None
            assert u_np == pytest.approx(u_nb, rel=1e-6, abs=1e-9)
        assert r_np.steps_simulated == r_nb.steps_simulated

        s_np = r_np.sample([0, 15, 600])["room"]
        s_nb = r_nb.sample([0, 15, 600])["room"]
        assert s_np is not None and s_nb is not None
        for (ta, va), (tb, vb) in zip(s_np, s_nb, strict=True):
            assert ta == tb
            assert va == pytest.approx(vb, rel=1e-6, abs=1e-9)

    # time_to parity: crossing & steady-state inf
    anchor = m_np.predict(0)["room"]
    assert anchor is not None
    t_np = m_np.rollout({"heat": 1, "valve": 100.0})
    t_nb = m_nb.rollout({"heat": 1, "valve": 100.0})
    eta_np = t_np.time_to("room", anchor + 0.5, "above")
    eta_nb = t_nb.time_to("room", anchor + 0.5, "above")
    assert math.isfinite(eta_np) and math.isfinite(eta_nb)
    assert eta_np == pytest.approx(eta_nb, rel=1e-6, abs=1e-9)
    assert t_np.steps_simulated == t_nb.steps_simulated

    inf_np = m_np.rollout({"heat": 0}).time_to("room", anchor + 50.0, "above")
    inf_nb = m_nb.rollout({"heat": 0}).time_to("room", anchor + 50.0, "above")
    assert math.isinf(inf_np) and math.isinf(inf_nb)

    # Horizon-free predict(>480), error(>480), skill, effective_horizon parity
    p_np = _train_periodic_and_walk(640, backend="numpy")
    p_nb = _train_periodic_and_walk(640, backend="numba")
    for dt in (480.0, 720.0, 1200.5):
        for ch in ("periodic", "walk"):
            assert p_np.predict(dt)[ch] == pytest.approx(p_nb.predict(dt)[ch], rel=1e-6, abs=1e-9)
            e_a = p_np.error(dt)[ch]
            e_b = p_nb.error(dt)[ch]
            assert e_a is not None and e_b is not None
            assert e_a.uncertainty == pytest.approx(e_b.uncertainty, rel=1e-6, abs=1e-9)
            sk_a = p_np.skill(dt)[ch]
            sk_b = p_nb.skill(dt)[ch]
            assert sk_a is not None and sk_b is not None
            assert sk_a == pytest.approx(sk_b, rel=1e-5, abs=1e-7)

    eh_np = p_np.effective_horizon(min_skill=0.2)
    eh_nb = p_nb.effective_horizon(min_skill=0.2)
    for ch in ("periodic", "walk"):
        assert eh_np[ch] is not None and eh_nb[ch] is not None
        assert eh_np[ch] == pytest.approx(eh_nb[ch], rel=1e-5, abs=1e-6)


def test_effective_horizon_outermost_nonmonotonic_skill() -> None:
    """effective_horizon uses the outermost knot with skill >= min_skill rather than
    returning 0.0 when only the shortest horizon hs[0] dips below min_skill."""
    m = _train_periodic_and_walk(640, backend="numpy")
    j = m.registry["periodic"]
    s = m.base.state
    e = m.extra

    # Case A: skill(hs[0]) < 0.1 while skill(hs[2..5]) >= 0.2 -> closed-form > h_max (480)
    # Force hs[0] MAE slightly above persistence while later knots retain strong skill.
    s.risk[:, j, 0] = np.array([0.2, 0.5, 1.0, 1.5, 2.0, 2.5], dtype=np.float64)
    s.risk_count[:, j] = 100
    e.gate_count[:, j] = 100
    e.gate_mae[:, j, 4] = np.array([0.195, 0.45, 0.60, 0.80, 1.10, 1.40], dtype=np.float64)
    s.low[j] = 60.0
    s.high[j] = 80.0  # sigma_inf >= 5.0 > 2.5

    sk10 = m.skill(10.0)["periodic"]
    sk480 = m.skill(480.0)["periodic"]
    assert sk10 is not None and sk10 < 0.1
    assert sk480 is not None and sk480 > 0.4
    eh_a = m.effective_horizon(min_skill=0.1)["periodic"]
    assert eh_a is not None and eh_a > 480.0
    assert m.skill(eh_a)["periodic"] == pytest.approx(0.1, abs=1e-9)

    # Case B: skill(hs[0]) < 0.1, skill(hs[2]=40) >= 0.1, skill(hs[3..5]) < 0.1
    # -> exact crossing inside [40, 120] where skill(eh_b) == 0.1
    e.gate_mae[:, j, 4] = np.array([0.195, 0.46, 0.70, 1.45, 2.10, 2.60], dtype=np.float64)
    sk40 = m.skill(40.0)["periodic"]
    sk120 = m.skill(120.0)["periodic"]
    assert sk40 is not None and sk40 >= 0.1
    assert sk120 is not None and sk120 < 0.1
    eh_b = m.effective_horizon(min_skill=0.1)["periodic"]
    assert eh_b is not None and 40.0 <= eh_b < 120.0
    assert m.skill(eh_b)["periodic"] == pytest.approx(0.1, abs=1e-9)

    # Case C: NO knot reaches min_skill -> returns 0.0
    e.gate_mae[:, j, 4] = np.array([0.22, 0.55, 1.05, 1.60, 2.20, 2.70], dtype=np.float64)
    assert m.effective_horizon(min_skill=0.1)["periodic"] == 0.0
