"""Tests for latent binary disturbance inference, selective learning gating,
control-conditioned epistemic uncertainty, Rollout fork/batching, and analytical linearization."""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

import echo._fast as acceleration
from echo import (
    CoupledForecaster,
    DisturbanceEstimate,
    LinearDynamics,
    rollout_batch,
)
from echo.fusion import (
    _init_rollout_numpy,  # pyright: ignore[reportPrivateUsage] - white-box Jacobian FD check
    _rollout_step_numpy,  # pyright: ignore[reportPrivateUsage] - white-box Jacobian FD check
    disturbance_learning_weight,
)

HAS_NUMBA = acceleration.available()


def _train_controlled_plant(
    minutes: int = 360,
    backend: str = "numpy",
    capacity: int = 8,
) -> tuple[CoupledForecaster, float, int]:
    """Train a clean coupled coupled system (state + exogenous + binary & real control + sink)."""
    m = CoupledForecaster(capacity=capacity, backend=backend)
    m.register("theta", "real", role="state")
    m.register("omega", "real", role="exogenous")
    m.register("kappa", "binary", role="control")
    m.register("iota", "real", role="control")
    m.register("target", "real", role="sink")

    rng = np.random.default_rng(31)
    theta = 68.0
    for t in range(minutes):
        omega = 45.0 + 8.0 * math.sin(2.0 * math.pi * t / 180.0)
        kappa = int((t // 20) % 2)
        iota = 60.0 if ((t // 30) % 2 == 1) else 0.0
        target = 70.0
        theta += (
            0.09 * kappa + 0.0006 * iota + 0.006 * (omega - theta) + float(rng.normal(0.0, 0.003))
        )
        m.observe(
            t,
            {
                "theta": round(theta, 3),
                "omega": round(omega, 3),
                "kappa": float(kappa),
                "iota": iota,
                "target": target,
            },
        )
    return m, theta, minutes


def test_disturbance_detection_false_alarm_resistance_and_recovery() -> None:
    """Sticky 0/1 filter stays calm on clean data and isolated 1-tick spikes,
    rapidly detects sustained unmodeled drift, and recovers smoothly when it ends."""
    m, theta, t = _train_controlled_plant(360, backend="numpy")
    rng = np.random.default_rng(701)

    # 1. Clean baseline: ROLE_STATE returns DisturbanceEstimate with low p; non-states return None
    d0 = m.disturbances()
    assert isinstance(d0["theta"], DisturbanceEstimate)
    assert d0["omega"] is None
    assert d0["kappa"] is None
    assert d0["iota"] is None
    assert d0["target"] is None
    assert d0["theta"].probability < 0.25
    assert not d0["theta"].active
    assert d0["theta"].innovation_scale > 0.0

    # 2. Isolated 1-tick disturbance spike must NOT flip active=True
    omega = 45.0 + 8.0 * math.sin(2.0 * math.pi * t / 180.0)
    theta_spike = theta - 0.14  # isolated single-tick jump
    m.observe(
        t,
        {
            "theta": round(theta_spike, 3),
            "omega": round(omega, 3),
            "kappa": 1.0,
            "iota": 0.0,
            "target": 70.0,
        },
    )
    d_spike = m.disturbances()["theta"]
    assert d_spike is not None
    assert not d_spike.active
    t += 1
    theta = theta_spike
    for _ in range(5):
        omega = 45.0 + 8.0 * math.sin(2.0 * math.pi * t / 180.0)
        kappa = int((t // 20) % 2)
        theta += 0.09 * kappa + 0.006 * (omega - theta) + float(rng.normal(0.0, 0.003))
        m.observe(
            t,
            {
                "theta": round(theta, 3),
                "omega": round(omega, 3),
                "kappa": float(kappa),
                "iota": 0.0,
                "target": 70.0,
            },
        )
        t += 1
    d_post_spike = m.disturbances()["theta"]
    assert d_post_spike is not None and d_post_spike.probability < 0.15

    # 3. Sustained unmodeled drift (-0.18 deg/min, e.g. stuck window open)
    true_drift = -0.18
    detected_in: int | None = None
    for k in range(45):
        omega = 45.0 + 8.0 * math.sin(2.0 * math.pi * t / 180.0)
        kappa = int((t // 20) % 2)
        theta += 0.09 * kappa + 0.006 * (omega - theta) + true_drift + float(rng.normal(0.0, 0.003))
        m.observe(
            t,
            {
                "theta": round(theta, 3),
                "omega": round(omega, 3),
                "kappa": float(kappa),
                "iota": 0.0,
                "target": 70.0,
            },
        )
        d_now = m.disturbances()["theta"]
        assert d_now is not None
        if detected_in is None and d_now.active:
            detected_in = k + 1
        t += 1
    assert detected_in is not None and detected_in <= 10
    d_active = m.disturbances()["theta"]
    assert d_active is not None
    assert d_active.active
    assert d_active.probability > 0.85
    assert d_active.drift < -0.08  # tracks negative sign and magnitude

    # 4. Disturbance ends -> smooth recovery back to p -> 0
    for _ in range(30):
        omega = 45.0 + 8.0 * math.sin(2.0 * math.pi * t / 180.0)
        kappa = int((t // 20) % 2)
        theta += 0.09 * kappa + 0.006 * (omega - theta) + float(rng.normal(0.0, 0.003))
        m.observe(
            t,
            {
                "theta": round(theta, 3),
                "omega": round(omega, 3),
                "kappa": float(kappa),
                "iota": 0.0,
                "target": 70.0,
            },
        )
        t += 1
    d_rec = m.disturbances()["theta"]
    assert d_rec is not None
    assert not d_rec.active
    assert d_rec.probability < 0.10
    assert abs(d_rec.drift) < 0.02


def test_disturbance_selective_learning_gating_protects_weights() -> None:
    """Once disturbance posterior reaches >= 0.85, RLS rate/eq weights freeze completely
    so sustained unmodeled drift cannot poison learned actuator dynamics."""
    m, theta, t = _train_controlled_plant(360, backend="numpy")
    jr = m.registry["theta"]
    jh = m.registry["kappa"]
    pre_kappa_w = float(m.fusion.rate_weights[jr, 1 + jh])
    assert pre_kappa_w > 0.0

    # Inject sustained -0.20 deg/min disturbance for 100 steps
    rng = np.random.default_rng(702)
    frozen_rw: np.ndarray | None = None
    frozen_ew: np.ndarray | None = None
    frozen_cpl: np.ndarray | None = None
    for k in range(100):
        omega = 45.0
        kappa = int((t // 15) % 2)
        theta += 0.09 * kappa + 0.006 * (omega - theta) - 0.20 + float(rng.normal(0.0, 0.003))
        m.observe(
            t,
            {
                "theta": round(theta, 3),
                "omega": omega,
                "kappa": float(kappa),
                "iota": 0.0,
                "target": 70.0,
            },
        )
        t += 1
        if k == 15:
            est = m.disturbances()["theta"]
            assert est is not None and est.probability >= 0.85
            frozen_rw = m.fusion.rate_weights[jr].copy()
            frozen_ew = m.fusion.eq_weights[jr].copy()
            frozen_cpl = m.extra.weights[:, jr, :].copy()

    assert frozen_rw is not None and frozen_ew is not None and frozen_cpl is not None
    # Weights stay bit-identical over the remaining 85 disturbed steps!
    np.testing.assert_array_equal(m.fusion.rate_weights[jr], frozen_rw)
    np.testing.assert_array_equal(m.fusion.eq_weights[jr], frozen_ew)
    np.testing.assert_array_equal(m.extra.weights[:, jr, :], frozen_cpl)
    # Learned kappa_unit sensitivity remained positive and intact
    assert float(m.fusion.rate_weights[jr, 1 + jh]) == pytest.approx(pre_kappa_w, rel=0.25)


def test_observe_learn_gating_bool_and_per_channel_mapping() -> None:
    """observe(..., learn=False) freezes all weight/precision tensors while keeping live state
    tracking exact; per-channel mapping freezes selected channels and scales partial weights."""
    m = CoupledForecaster(capacity=6, backend="numpy")
    m.register("a", "real", role="state")
    m.register("b", "real", role="state")
    m.register("u", "binary", role="control")
    rng = np.random.default_rng(55)
    a, b = 68.0, 64.0
    for t in range(240):
        u = int((t // 15) % 2)
        a += (0.06 if u else -0.03) + 0.01 * (b - a) + float(rng.normal(0.0, 0.005))
        b += (0.04 if u else -0.02) + 0.01 * (a - b) + float(rng.normal(0.0, 0.005))
        m.observe(t, {"a": round(a, 3), "b": round(b, 3), "u": float(u)})

    # Snapshot all learned weights & precision
    snap_rw = m.fusion.rate_weights.copy()
    snap_rp = m.fusion.rate_precision.copy()
    snap_ew = m.fusion.eq_weights.copy()
    snap_ep = m.fusion.eq_precision.copy()
    snap_cw = m.extra.weights.copy()
    snap_cp = m.extra.precision.copy()
    snap_nl = m.base.state.nlinear_weights.copy()
    snap_dl = m.base.state.dlinear_weights.copy()
    snap_el = m.base.state.elf_weights.copy()
    snap_an = m.base.state.analog_weights.copy()
    snap_cu = m.base.state.cumulative_weights.copy()

    # 1. Full freeze: learn=False
    for t in range(240, 270):
        a += 0.08
        b -= 0.04
        m.observe(t, {"a": round(a, 3), "b": round(b, 3), "u": 1.0}, learn=False)
        assert m.predict(0.0)["a"] == pytest.approx(round(a, 3), abs=0.0)
        assert m.predict(0.0)["b"] == pytest.approx(round(b, 3), abs=0.0)

    np.testing.assert_array_equal(m.fusion.rate_weights, snap_rw)
    np.testing.assert_array_equal(m.fusion.rate_precision, snap_rp)
    np.testing.assert_array_equal(m.fusion.eq_weights, snap_ew)
    np.testing.assert_array_equal(m.fusion.eq_precision, snap_ep)
    np.testing.assert_array_equal(m.extra.weights, snap_cw)
    np.testing.assert_array_equal(m.extra.precision, snap_cp)
    np.testing.assert_array_equal(m.base.state.nlinear_weights, snap_nl)
    np.testing.assert_array_equal(m.base.state.dlinear_weights, snap_dl)
    np.testing.assert_array_equal(m.base.state.elf_weights, snap_el)
    np.testing.assert_array_equal(m.base.state.analog_weights, snap_an)
    np.testing.assert_array_equal(m.base.state.cumulative_weights, snap_cu)

    # 2. Per-channel mapping: freeze "a", learn "b" at 0.5 weight
    ja = m.registry["a"]
    jb = m.registry["b"]
    for t in range(270, 300):
        u = int((t // 10) % 2)
        a += 0.05 if u else -0.02
        b += 0.05 if u else -0.02
        m.observe(
            t, {"a": round(a, 3), "b": round(b, 3), "u": float(u)}, learn={"a": False, "b": 0.5}
        )

    np.testing.assert_array_equal(m.fusion.rate_weights[ja], snap_rw[ja])
    np.testing.assert_array_equal(m.fusion.eq_weights[ja], snap_ew[ja])
    np.testing.assert_array_equal(m.extra.weights[:, ja, :], snap_cw[:, ja, :])
    assert not np.array_equal(m.fusion.rate_weights[jb], snap_rw[jb])
    assert not np.array_equal(m.base.state.nlinear_weights[:, jb, :], snap_nl[:, jb, :])

    # 3. Validation errors
    with pytest.raises(KeyError):
        m.observe(300, {"a": a}, learn={"missing": False})
    with pytest.raises(ValueError, match="learn weight"):
        m.observe(300, {"a": a}, learn={"a": -0.1})
    with pytest.raises(ValueError, match="learn weight"):
        m.observe(300, {"a": a}, learn={"a": 1.5})
    with pytest.raises(ValueError, match="learn weight"):
        m.observe(300, {"a": a}, learn={"a": float("nan")})


def test_rollout_disturbance_propagation_autogrow_and_v4_checkpoint(tmp_path: Path) -> None:
    """Active inferred disturbance propagates into Rollout when include_disturbance=True,
    is suppressed when include_disturbance=False, survives auto-grow and v4 save/load."""
    m, theta, t = _train_controlled_plant(360, backend="numpy", capacity=6)
    # Clean model: include_disturbance=True and False are bit-identical
    assert m.rollout({"kappa": 0}, include_disturbance=True).at(30)["theta"] == pytest.approx(
        m.rollout({"kappa": 0}, include_disturbance=False).at(30)["theta"], abs=0.0
    )

    # Inject sustained -0.18 deg/min disturbance
    rng = np.random.default_rng(703)
    for _ in range(30):
        omega = 45.0
        kappa = int((t // 15) % 2)
        theta += 0.09 * kappa + 0.006 * (omega - theta) - 0.18 + float(rng.normal(0.0, 0.003))
        m.observe(
            t,
            {
                "theta": round(theta, 3),
                "omega": omega,
                "kappa": float(kappa),
                "iota": 0.0,
                "target": 70.0,
            },
        )
        t += 1

    est = m.disturbances()["theta"]
    assert est is not None and est.active and est.drift < -0.08

    # Rollout with disturbance predicts significantly lower theta level than without
    r_with = m.rollout({"kappa": 0, "omega": 45.0}, include_disturbance=True).at(30)["theta"]
    r_without = m.rollout({"kappa": 0, "omega": 45.0}, include_disturbance=False).at(30)["theta"]
    assert r_with is not None and r_without is not None
    assert r_with < r_without - 1.5

    # Auto-grow 6 -> 12 preserves disturbance state bit-for-bit
    snap_est = m.disturbances()["theta"]
    m.register("extra1", "real")
    m.register("extra2", "real")
    assert len(m.fusion.dist_prob) == 12
    assert m.disturbances()["theta"] == snap_est

    # v4 checkpoint round-trip preserves disturbance state & rollout bit-for-bit
    p4 = tmp_path / "dist_v4.npz"
    m.save(p4)
    loaded = CoupledForecaster.load(p4, backend="numpy")
    assert loaded.disturbances()["theta"] == snap_est
    assert loaded.rollout({"kappa": 0, "omega": 45.0}, include_disturbance=True).at(30)[
        "theta"
    ] == pytest.approx(r_with, abs=0.0)

    # Retire clears disturbance state on the retired slot
    jr = m.registry["theta"]
    m.retire("theta")
    assert m.fusion.dist_prob[jr] == 0.0
    assert m.fusion.dist_drift[jr] == 0.0
    assert m.fusion.dist_scale[jr] == 0.0
    assert m.fusion.dist_count[jr] == 0


def test_control_conditioned_epistemic_uncertainty_unvisited_gt_visited() -> None:
    """Epistemic uncertainty is strictly larger for unvisited control holds than for
    well-visited holds, combines in quadrature with aleatoric uncertainty, and is 0 on held."""
    m = CoupledForecaster(capacity=6, backend="numpy")
    m.register("theta", "real", role="state")
    m.register("iota", "real", role="control")
    m.register("kappa", "binary", role="control")

    rng = np.random.default_rng(91)
    theta = 68.0
    # Train exclusively with iota in [0, 20] and kappa in {0, 1}
    for t in range(420):
        iota = 10.0 + 8.0 * math.sin(2.0 * math.pi * t / 40.0)
        kappa = int((t // 20) % 2)
        noise = float(rng.normal(0.0, 0.005))
        theta += 0.06 * kappa + 0.002 * iota - 0.008 * (theta - 65.0) + noise
        m.observe(t, {"theta": round(theta, 3), "iota": round(iota, 2), "kappa": float(kappa)})

    traj_visited = m.rollout({"iota": 10.0, "kappa": 0})
    traj_unvisited = m.rollout({"iota": 250.0, "kappa": 1})

    # At t=0: epistemic is 0.0 on real channels, None on binary
    e0 = traj_visited.epistemic_uncertainty(0.0)
    assert e0["theta"] == 0.0
    assert e0["iota"] == 0.0
    assert e0["kappa"] is None
    assert traj_visited.steps_simulated == 0

    # At t=30: held channel is 0.0; unvisited hold has strictly higher epistemic & total uncertainty
    ev = traj_visited.epistemic_uncertainty(30.0)
    eu = traj_unvisited.epistemic_uncertainty(30.0)
    assert ev["iota"] == 0.0 and eu["iota"] == 0.0
    assert ev["theta"] is not None and eu["theta"] is not None
    assert ev["theta"] > 0.0
    assert eu["theta"] > 1.5 * ev["theta"]

    # Quadrature combination check: uncertainty(t, epistemic=True) == hypot(aleatoric, epi)
    u_tot_v = traj_visited.uncertainty(30.0, epistemic=True)["theta"]
    u_ale_v = traj_visited.uncertainty(30.0, epistemic=False)["theta"]
    u_tot_u = traj_unvisited.uncertainty(30.0, epistemic=True)["theta"]
    assert u_tot_v is not None and u_ale_v is not None and u_tot_u is not None
    assert u_tot_v == pytest.approx(math.hypot(u_ale_v, ev["theta"]), abs=1e-12)
    assert u_tot_u > u_tot_v
    assert traj_unvisited.uncertainty(30.0)["iota"] == 0.0


def test_rollout_fork_clone_prefix_sharing_and_new_hold() -> None:
    """Rollout.fork() / clone() copies state in O(D) at cur_k, preserves prefix 0..cur_k
    without re-simulating, applies new hold from cur_k+1 onward, and leaves parent untouched."""
    m, _, t_end = _train_controlled_plant(360, backend="numpy")
    base = m.rollout({"kappa": 0, "iota": 0.0, "omega": 40.0})
    p20 = base.at(20)["theta"]
    assert base.steps_simulated == 20 and p20 is not None

    # Fork with same hold vs switched hold vs sequence vs callable
    b_same = base.clone()
    b_kappa = base.fork({"kappa": 1, "iota": 100.0, "omega": 40.0})
    b_seq = base.fork({"iota": [20.0, 60.0, 100.0], "kappa": 1, "omega": 40.0})
    b_call = base.fork({"kappa": lambda k: 1 if k <= 5 else 0, "iota": 0.0, "omega": 40.0})

    # Prefix queries do 0 additional steps and match base bit-for-bit
    for k in (0, 5, 12.5, 20):
        assert b_kappa.at(k)["theta"] == pytest.approx(base.at(k)["theta"], abs=0.0)
        assert b_kappa.epistemic_uncertainty(k)["theta"] == pytest.approx(
            base.epistemic_uncertainty(k)["theta"], abs=0.0
        )
    assert b_kappa.steps_simulated == 20

    # Advancing forks leaves parent completely unchanged
    r_same_50 = b_same.at(50)["theta"]
    r_kappa_50 = b_kappa.at(50)["theta"]
    assert r_same_50 is not None and r_kappa_50 is not None
    assert r_kappa_50 > r_same_50 + 0.5
    assert base.steps_simulated == 20

    # Forked sequence starts at step cur_k + 1 and holds tail
    assert b_seq.at(21)["iota"] == pytest.approx(20.0)
    assert b_seq.at(22)["iota"] == pytest.approx(60.0)
    assert b_seq.at(23)["iota"] == pytest.approx(100.0)
    assert b_seq.at(30)["iota"] == pytest.approx(100.0)

    # Exact equivalence between fork at k=20 and a single piecewise-callable rollout from k=0
    piecewise = m.rollout(
        {
            "kappa": lambda k: 0 if k <= 20 else 1,
            "iota": lambda k: 0.0 if k <= 20 else 100.0,
            "omega": 40.0,
        }
    )
    for k in (0, 10, 20, 25, 40, 50):
        assert b_kappa.at(k)["theta"] == pytest.approx(piecewise.at(k)["theta"], abs=1e-12)
        assert b_kappa.epistemic_uncertainty(k)["theta"] == pytest.approx(
            piecewise.epistemic_uncertainty(k)["theta"], abs=1e-12
        )

    # Forked callable receives 1-indexed steps relative to fork point
    assert b_call.at(30)["theta"] is not None

    # Stale invalidation propagates to forked cursors after observe()
    m.observe(t_end, {"theta": 68.0, "omega": 45.0, "kappa": 0.0, "iota": 0.0, "target": 70.0})
    with pytest.raises(RuntimeError, match="rollout cursor is stale"):
        b_kappa.at(55)
    with pytest.raises(RuntimeError, match="rollout cursor is stale"):
        b_same.fork({"kappa": 1})


def test_rollout_batch_matches_individual_forks_and_phase_schedules() -> None:
    """rollout_batch evaluates K candidates in one pass matching individual forks
    for both full (K, H, d) trajectories and piecewise-constant phase schedules."""
    m, _, _ = _train_controlled_plant(360, backend="numpy")
    d = len(m.base.binary)
    jr = m.registry["theta"]
    jh = m.registry["kappa"]
    jv = m.registry["iota"]
    jo = m.registry["omega"]

    # Advance base cursor to prefix cur_k = 12
    base = m.rollout({"kappa": 0, "iota": 0.0, "omega": 42.0})
    base.at(12)
    assert base.steps_simulated == 12

    # 3 candidates with 3 piecewise-constant phases of lengths [6, 8, 6] -> H = 20
    phase_steps = [6, 8, 6]
    n_cand = 3
    hold_mask = np.zeros((n_cand, d), dtype=bool)
    hold_mask[:, [jh, jv, jo]] = True
    hold_traj = np.full((n_cand, len(phase_steps), d), np.nan, dtype=np.float64)
    # Candidate 0: all off
    hold_traj[0, :, jh] = [0.0, 0.0, 0.0]
    hold_traj[0, :, jv] = [0.0, 0.0, 0.0]
    hold_traj[0, :, jo] = [42.0, 42.0, 42.0]
    # Candidate 1: kappa on then off
    hold_traj[1, :, jh] = [1.0, 1.0, 0.0]
    hold_traj[1, :, jv] = [80.0, 40.0, 0.0]
    hold_traj[1, :, jo] = [42.0, 42.0, 42.0]
    # Candidate 2: all max
    hold_traj[2, :, jh] = [1.0, 1.0, 1.0]
    hold_traj[2, :, jv] = [100.0, 100.0, 100.0]
    hold_traj[2, :, jo] = [42.0, 42.0, 42.0]

    x_paths, e_paths = rollout_batch(base, hold_mask, hold_traj, phase_steps=phase_steps)
    assert x_paths.shape == (3, 21, d)
    assert e_paths.shape == (3, 21, d)
    assert base.steps_simulated == 12  # read-only on base

    # Compare each candidate step-by-step against individual Rollout.fork()
    for b in range(n_cand):
        h_seq = np.repeat(hold_traj[b, :, jh], phase_steps).tolist()
        v_seq = np.repeat(hold_traj[b, :, jv], phase_steps).tolist()
        o_seq = np.repeat(hold_traj[b, :, jo], phase_steps).tolist()
        forked = base.fork({"kappa": h_seq, "iota": v_seq, "omega": o_seq})
        for s in range(21):
            t_k = 12 + s
            assert x_paths[b, s, jr] == pytest.approx(forked.at(t_k)["theta"], abs=1e-11)
            assert e_paths[b, s, jr] == pytest.approx(
                forked.epistemic_uncertainty(t_k)["theta"], abs=1e-11
            )
    assert x_paths[2, -1, jr] > x_paths[0, -1, jr] + 0.5


def test_linearize_analytical_jacobian_matches_finite_differences() -> None:
    """Analytical A, B, c from linearize() match central finite differences of the 1-step
    fusion rollout dynamics across scale-matched states, different-scale states, and controls."""
    m = CoupledForecaster(capacity=8, backend="numpy")
    m.register("theta_a", "real", role="state")
    m.register("theta_b", "real", role="state")
    m.register("press", "real", role="state")  # far scale from theta_a/theta_b
    m.register("omega", "real", role="exogenous")
    m.register("kappa", "binary", role="control")
    m.register("iota", "real", role="control")
    m.register("target", "real", role="sink")

    rng = np.random.default_rng(143)
    ra, rb, pr = 68.0, 66.0, 1010.0
    for t in range(360):
        outd = 44.0 + 6.0 * math.sin(2.0 * math.pi * t / 180.0)
        kappa = int((t // 18) % 2)
        iota = 50.0 + 40.0 * math.sin(2.0 * math.pi * t / 45.0)
        ra += (
            0.08 * kappa
            + 0.0007 * iota
            + 0.015 * (rb - ra)
            + 0.004 * (outd - ra)
            + float(rng.normal(0.0, 0.004))
        )
        rb += 0.02 * (ra - rb) + 0.005 * (outd - rb) + float(rng.normal(0.0, 0.004))
        pr += 0.003 * iota - 0.02 * (pr - 1010.0) + float(rng.normal(0.0, 0.01))
        m.observe(
            t,
            {
                "theta_a": round(ra, 3),
                "theta_b": round(rb, 3),
                "press": round(pr, 3),
                "omega": round(outd, 3),
                "kappa": float(kappa),
                "iota": round(iota, 2),
                "target": 70.0,
            },
        )

    hold_pt = {"kappa": 1.0, "iota": 60.0}
    lin = m.linearize(hold=hold_pt)
    assert isinstance(lin, LinearDynamics)
    assert lin.state_names == ("theta_a", "theta_b", "press")
    assert lin.control_names == ("kappa", "iota")
    assert lin.A.shape == (3, 3)
    assert lin.B.shape == (3, 2)
    assert lin.c.shape == (3,)

    # Exact 1-step affine match at (x0, u0)
    r1 = m.rollout(hold_pt).at(1)
    pred1 = lin.A @ lin.x0 + lin.B @ lin.u0 + lin.c
    for i, name in enumerate(lin.state_names):
        assert r1[name] is not None
        assert pred1[i] == pytest.approx(r1[name], abs=1e-11)

    # Helper evaluating exact 1-step rollout map at perturbed (x_vec, u_vec)
    d = len(m.base.binary)
    s_slots = [m.registry[n] for n in lin.state_names]
    u_slots = [m.registry[n] for n in lin.control_names]

    def _step_at(x_vec: np.ndarray, u_vec: np.ndarray) -> np.ndarray:
        zero_mask = np.zeros(d, dtype=bool)
        ws = _init_rollout_numpy(
            m.fusion,
            m.base.count - 1,
            m.base.binary,
            m.base.state.last,
            m.base.state.first,
            m.base.state.scale,
            m.base.state.low,
            m.base.state.high,
            zero_mask,
            m.base.roles,
            include_disturbance=True,
        )
        for idx, slot in enumerate(s_slots):
            ws.sim_xhat[slot] = float(x_vec[idx])
        for idx, slot in enumerate(u_slots):
            ws.sim_xhat[slot] = float(u_vec[idx])
        _rollout_step_numpy(
            ws,
            zero_mask,
            np.full((1, d), np.nan, dtype=np.float64),
            np.zeros(d, dtype=np.int64),
            0,
        )
        return np.array([ws.sim_xhat[slot] for slot in s_slots], dtype=np.float64)

    eps = 1e-6
    A_fd = np.zeros_like(lin.A)
    for col in range(len(s_slots)):
        xp = lin.x0.copy()
        xm = lin.x0.copy()
        xp[col] += eps
        xm[col] -= eps
        A_fd[:, col] = (_step_at(xp, lin.u0) - _step_at(xm, lin.u0)) / (2.0 * eps)

    B_fd = np.zeros_like(lin.B)
    for col in range(len(u_slots)):
        up = lin.u0.copy()
        um = lin.u0.copy()
        up[col] += eps
        um[col] -= eps
        B_fd[:, col] = (_step_at(lin.x0, up) - _step_at(lin.x0, um)) / (2.0 * eps)

    np.testing.assert_allclose(lin.A, A_fd, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(lin.B, B_fd, rtol=1e-5, atol=1e-6)

    # Impulse & step response sanity
    ir = lin.impulse_response(8)
    sr = lin.step_response(8)
    assert ir.shape == (8, 3, 2)
    assert sr.shape == (8, 3, 2)
    np.testing.assert_array_equal(ir[0], lin.B)
    np.testing.assert_allclose(ir[2], lin.A @ lin.A @ lin.B, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sr, np.cumsum(ir, axis=0), rtol=1e-12, atol=1e-12)
    # Positive kappa_on sensitivity on theta_a
    assert lin.B[0, 0] > 0.0
    assert sr[-1, 0, 0] > lin.B[0, 0]


@pytest.mark.skipif(not HAS_NUMBA, reason="numba not installed")
def test_disturbance_inference_numpy_numba_parity() -> None:
    """Exact NumPy vs Numba parity across disturbance inference, selective learning gating,
    learn= mapping, epistemic uncertainty, Rollout.fork(), rollout_batch(), and linearize()."""
    m_np, theta_np, t = _train_controlled_plant(300, backend="numpy")
    m_nb, theta_nb, _ = _train_controlled_plant(300, backend="numba")
    assert theta_np == theta_nb
    theta = theta_np
    rng = np.random.default_rng(888)
    first_active: list[int | None] = [None, None]

    # 1. Sustained disturbance + recovery + explicit learn mapping
    for k in range(60):
        omega = 45.0
        kappa = int((t // 15) % 2)
        drift = -0.18 if k < 25 else 0.0
        theta += 0.09 * kappa + 0.006 * (omega - theta) + drift + float(rng.normal(0.0, 0.003))
        obs = {
            "theta": round(theta, 3),
            "omega": omega,
            "kappa": float(kappa),
            "iota": 20.0,
            "target": 70.0,
        }
        learn_arg: bool | dict[str, bool | float]
        if 45 <= k < 52:
            learn_arg = False
        elif k >= 52:
            learn_arg = {"theta": 0.4, "omega": False}
        else:
            learn_arg = True
        m_np.observe(t, obs, learn=learn_arg)
        m_nb.observe(t, obs, learn=learn_arg)
        t += 1
        for bi, mod in enumerate((m_np, m_nb)):
            est_k = mod.disturbances()["theta"]
            if first_active[bi] is None and est_k is not None and est_k.active:
                first_active[bi] = k

        if k == 20:
            # Mid-disturbance parity check
            e_np = m_np.disturbances()["theta"]
            e_nb = m_nb.disturbances()["theta"]
            assert e_np is not None and e_nb is not None
            assert e_np.active and e_nb.active
            assert e_np.probability == pytest.approx(e_nb.probability, rel=1e-6, abs=1e-9)
            assert e_np.drift == pytest.approx(e_nb.drift, rel=1e-6, abs=1e-9)
            assert e_np.innovation_scale == pytest.approx(e_nb.innovation_scale, rel=1e-6, abs=1e-9)

    # The real control parked at a level inside its visited range is not novel: the
    # sustained drift is flagged within a few ticks of its onset.
    assert first_active[0] == first_active[1]
    assert first_active[0] is not None and first_active[0] <= 5, first_active

    for field in ("xhat", "dist_prob", "dist_drift", "dist_scale", "rate_weights", "eq_weights"):
        np.testing.assert_allclose(
            getattr(m_np.fusion, field),
            getattr(m_nb.fusion, field),
            rtol=1e-6,
            atol=1e-9,
            equal_nan=True,
        )
    np.testing.assert_array_equal(m_np.fusion.dist_count, m_nb.fusion.dist_count)

    # 2. Epistemic uncertainty + fork parity
    r_np = m_np.rollout({"kappa": 0, "iota": 0.0, "omega": 40.0})
    r_nb = m_nb.rollout({"kappa": 0, "iota": 0.0, "omega": 40.0})
    r_np.at(15)
    r_nb.at(15)
    f_np = r_np.fork({"kappa": 1, "iota": 180.0, "omega": 40.0})
    f_nb = r_nb.fork({"kappa": 1, "iota": 180.0, "omega": 40.0})
    for tq in (0.0, 10.0, 15.0, 22.5, 45.0):
        assert f_np.at(tq)["theta"] == pytest.approx(f_nb.at(tq)["theta"], rel=1e-6, abs=1e-9)
        assert f_np.epistemic_uncertainty(tq)["theta"] == pytest.approx(
            f_nb.epistemic_uncertainty(tq)["theta"], rel=1e-6, abs=1e-9
        )
        assert f_np.uncertainty(tq)["theta"] == pytest.approx(
            f_nb.uncertainty(tq)["theta"], rel=1e-6, abs=1e-9
        )

    # 3. rollout_batch parity (with phase_steps)
    d = len(m_np.base.binary)
    jh = m_np.registry["kappa"]
    jv = m_np.registry["iota"]
    jo = m_np.registry["omega"]
    hmask = np.zeros((2, d), dtype=bool)
    hmask[:, [jh, jv, jo]] = True
    htraj = np.full((2, 2, d), np.nan, dtype=np.float64)
    htraj[0, :, jh] = [0.0, 1.0]
    htraj[0, :, jv] = [0.0, 50.0]
    htraj[0, :, jo] = [40.0, 40.0]
    htraj[1, :, jh] = [1.0, 1.0]
    htraj[1, :, jv] = [180.0, 180.0]
    htraj[1, :, jo] = [40.0, 40.0]
    xp_np, ep_np = rollout_batch(r_np, hmask, htraj, phase_steps=[8, 12])
    xp_nb, ep_nb = rollout_batch(r_nb, hmask, htraj, phase_steps=[8, 12])
    np.testing.assert_allclose(xp_np, xp_nb, rtol=1e-6, atol=1e-9, equal_nan=True)
    np.testing.assert_allclose(ep_np, ep_nb, rtol=1e-6, atol=1e-9, equal_nan=True)

    # 4. linearize parity
    l_np = m_np.linearize({"kappa": 1, "iota": 80.0})
    l_nb = m_nb.linearize({"kappa": 1, "iota": 80.0})
    np.testing.assert_allclose(l_np.A, l_nb.A, rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(l_np.B, l_nb.B, rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(l_np.c, l_nb.c, rtol=1e-6, atol=1e-9)


def test_disturbance_gradual_onset_no_frog_boiling() -> None:
    """A moderate 3.5-4 sigma sustained drift must NOT boil dist_scale during onset
    and must cleanly trigger active detection (p >= 0.5) and recover afterward."""
    m = CoupledForecaster(capacity=6, backend="numpy")
    m.register("theta", "real", role="state")
    m.register("omega", "real", role="exogenous")

    rng = np.random.default_rng(2027)
    theta = 20.0
    # Warm up on realistic noisy observations so dist_scale calibrates naturally
    for t in range(420):
        omega = 20.0 + 4.0 * math.sin(2.0 * math.pi * t / 180.0)
        theta += 0.02 * (omega - theta) + float(rng.normal(0.0, 0.025))
        m.observe(t, {"theta": round(theta, 4), "omega": round(omega, 4)})

    d_pre = m.disturbances()["theta"]
    assert d_pre is not None and not d_pre.active
    base_scale = d_pre.innovation_scale
    assert base_scale > 0.01

    # Inject a 4.3 * base_scale sustained drift (boiled dist_scale 2.35x under fast alpha=0.05)
    drift = -4.3 * base_scale
    detected_in: int | None = None
    peak_p = 0.0
    t = 420
    for k in range(20):
        omega = 20.0 + 4.0 * math.sin(2.0 * math.pi * t / 180.0)
        theta += 0.02 * (omega - theta) + drift + float(rng.normal(0.0, 0.005))
        m.observe(t, {"theta": round(theta, 4), "omega": round(omega, 4)})
        est = m.disturbances()["theta"]
        assert est is not None
        if est.probability > peak_p:
            peak_p = est.probability
        if detected_in is None and est.active:
            detected_in = k + 1
        t += 1

    d_mid = m.disturbances()["theta"]
    assert d_mid is not None
    assert detected_in is not None and detected_in <= 10
    assert peak_p >= 0.85
    # Baseline innovation_scale must stay bounded near pre-onset scale (no frog-boiling!)
    assert d_mid.innovation_scale < 1.35 * base_scale

    # Clean recovery once drift ceases
    for _ in range(25):
        omega = 20.0 + 4.0 * math.sin(2.0 * math.pi * t / 180.0)
        theta += 0.02 * (omega - theta) + float(rng.normal(0.0, 0.01))
        m.observe(t, {"theta": round(theta, 4), "omega": round(omega, 4)})
        t += 1
    d_rec = m.disturbances()["theta"]
    assert d_rec is not None and not d_rec.active and d_rec.probability < 0.25


def _train_steady_collinear_system(
    *,
    n_steady_controls: int,
    backend: str,
    warmup_ticks: int = 1000,
    include_spare_zero_control: bool = False,
) -> tuple[CoupledForecaster, np.ndarray, int]:
    """Train a coupled system with 5 ROLE_STATE channels, 1 exogenous ambient driver,
    and M binary ROLE_CONTROL channels held at steady 1.0 in standby (collinear with
    the intercept and each other)."""
    n_states = 5
    extra_ctrl = 1 if include_spare_zero_control else 0
    cap = n_states + 1 + n_steady_controls + extra_ctrl
    m = CoupledForecaster(capacity=cap, backend=backend)
    for i in range(n_states):
        m.register(f"s{i}", "real", role="state")
    m.register("ambient", "real", role="exogenous")
    for k in range(n_steady_controls):
        m.register(f"c{k}", "binary", role="control")
    if include_spare_zero_control:
        m.register("c_spare", "binary", role="control")

    rng = np.random.default_rng(4242 + n_steady_controls)
    states = np.array([62.0 + 0.5 * i for i in range(n_states)], dtype=np.float64)
    for t in range(warmup_ticks):
        ambient = 45.0 + 8.0 * math.sin(2.0 * math.pi * t / 180.0)
        noise = rng.normal(0.0, 0.004, size=n_states)
        states = states + 0.10 + 0.006 * (ambient - states) + noise
        obs: dict[str, float] = {f"s{i}": round(float(states[i]), 4) for i in range(n_states)}
        obs["ambient"] = round(ambient, 4)
        for k in range(n_steady_controls):
            obs[f"c{k}"] = 1.0
        if include_spare_zero_control:
            obs["c_spare"] = 0.0
        m.observe(t, obs)
    return m, states, warmup_ticks


@pytest.mark.parametrize("backend", ["numpy", "numba"])
@pytest.mark.parametrize("n_steady_controls", [6, 12])
def test_disturbance_steady_collinear_controls_detection_gating_and_recovery(
    backend: str, n_steady_controls: int
) -> None:
    """Under M >= 5 steady binary ROLE_CONTROL channels held at 1.0 (collinear with the
    intercept and each other), diagonal-only q_ctrl must NOT blind disturbance onset:
    a localized sustained drift on one state must rapidly trigger active=True, protect
    RLS rate_weights from drift, and clear smoothly back to active=False when it ends."""
    if backend == "numba" and not HAS_NUMBA:
        pytest.skip("numba not installed")

    m, states, t = _train_steady_collinear_system(
        n_steady_controls=n_steady_controls, backend=backend, warmup_ticks=1000
    )
    n_states = len(states)
    rng = np.random.default_rng(5151 + n_steady_controls)

    # Clean baseline after 1,000 steady ticks
    d_pre = m.disturbances()
    for i in range(n_states):
        est = d_pre[f"s{i}"]
        assert est is not None
        assert not est.active
        assert est.probability < 0.20

    j0 = m.registry["s0"]
    pre_rw = m.fusion.rate_weights[j0].copy()
    frozen_rw: np.ndarray | None = None

    # 1. Inject localized sustained drift on s0 while all M steady controls remain 1.0
    detected_in: int | None = None
    peak_p = 0.0
    for k in range(40):
        ambient = 45.0 + 8.0 * math.sin(2.0 * math.pi * t / 180.0)
        noise = rng.normal(0.0, 0.004, size=n_states)
        states = states + 0.10 + 0.006 * (ambient - states) + noise
        states[0] -= 0.18
        obs: dict[str, float] = {f"s{i}": round(float(states[i]), 4) for i in range(n_states)}
        obs["ambient"] = round(ambient, 4)
        for c in range(n_steady_controls):
            obs[f"c{c}"] = 1.0
        m.observe(t, obs)
        t += 1

        est0 = m.disturbances()["s0"]
        assert est0 is not None
        if est0.probability > peak_p:
            peak_p = est0.probability
        if detected_in is None and est0.active:
            detected_in = k + 1
        if k == 15 and est0.probability >= 0.85:
            frozen_rw = m.fusion.rate_weights[j0].copy()

    d_active = m.disturbances()["s0"]
    assert d_active is not None
    assert detected_in is not None and detected_in <= 10, (
        f"disturbance blinded under {n_steady_controls} steady controls: "
        f"peak_p={peak_p:.6f}, final_p={d_active.probability:.6f}"
    )
    assert d_active.active
    assert d_active.probability >= 0.85
    assert d_active.drift < -0.08

    # RLS rate_weights protected (tightly bounded L2 drift & frozen once p >= 0.85)
    assert frozen_rw is not None
    np.testing.assert_array_equal(m.fusion.rate_weights[j0], frozen_rw)
    rw_diff = m.fusion.rate_weights[j0] - pre_rw
    rw_drift_l2 = math.sqrt(float(np.dot(rw_diff, rw_diff)))
    assert rw_drift_l2 < 0.05

    # Undisturbed sibling states remain calm
    d_mid = m.disturbances()
    for i in range(1, n_states):
        est_i = d_mid[f"s{i}"]
        assert est_i is not None and not est_i.active

    # 2. Disturbance ends -> smooth recovery back to active=False
    for _ in range(35):
        ambient = 45.0 + 8.0 * math.sin(2.0 * math.pi * t / 180.0)
        noise = rng.normal(0.0, 0.004, size=n_states)
        states = states + 0.10 + 0.006 * (ambient - states) + noise
        obs = {f"s{i}": round(float(states[i]), 4) for i in range(n_states)}
        obs["ambient"] = round(ambient, 4)
        for c in range(n_steady_controls):
            obs[f"c{c}"] = 1.0
        m.observe(t, obs)
        t += 1

    d_rec = m.disturbances()["s0"]
    assert d_rec is not None
    assert not d_rec.active
    assert d_rec.probability < 0.15


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_disturbance_steady_collinear_novel_control_jump_no_false_alarm(backend: str) -> None:
    """A genuine novel control jump (0 -> 1 on an unvisited control, or 1 -> 0 breaking
    collinearity among steady 1.0 controls) must NOT falsely trigger active disturbance
    or freeze RLS; RLS must learn the new control effect."""
    if backend == "numba" and not HAS_NUMBA:
        pytest.skip("numba not installed")

    n_steady = 6
    n_states = 5

    # Case A: Previously-unvisited control flips 0 -> 1 with real actuator effect on s0
    m_up, states_up, t_up = _train_steady_collinear_system(
        n_steady_controls=n_steady,
        backend=backend,
        warmup_ticks=1000,
        include_spare_zero_control=True,
    )
    rng_up = np.random.default_rng(6101)
    j0 = m_up.registry["s0"]
    j_spare = m_up.registry["c_spare"]
    assert float(m_up.fusion.rate_weights[j0, 1 + j_spare]) == 0.0

    for _ in range(30):
        ambient = 45.0 + 8.0 * math.sin(2.0 * math.pi * t_up / 180.0)
        noise = rng_up.normal(0.0, 0.004, size=n_states)
        states_up = states_up + 0.10 + 0.006 * (ambient - states_up) + noise
        states_up[0] += 0.12
        obs: dict[str, float] = {f"s{i}": round(float(states_up[i]), 4) for i in range(n_states)}
        obs["ambient"] = round(ambient, 4)
        for c in range(n_steady):
            obs[f"c{c}"] = 1.0
        obs["c_spare"] = 1.0
        m_up.observe(t_up, obs)
        t_up += 1
        est0 = m_up.disturbances()["s0"]
        assert est0 is not None
        assert not est0.active, f"false disturbance alarm on novel 0->1 jump: p={est0.probability}"

    learned_up = float(
        m_up.fusion.rate_weights[j0, 1 + j_spare]
        + m_up.fusion.rate_weights[j0, 1 + len(m_up.base.binary) + j_spare]
    )
    assert learned_up > 0.015, f"RLS failed to learn novel 0->1 control effect: {learned_up}"
    r_sp_on = m_up.rollout({"c_spare": 1.0}).at(20)["s0"]
    r_sp_off = m_up.rollout({"c_spare": 0.0}).at(20)["s0"]
    assert r_sp_on is not None and r_sp_off is not None
    assert r_sp_on > r_sp_off + 0.25

    # Case B: Steady 1.0 control drops 1 -> 0 (breaking collinearity) with real effect on s0
    m_dn, states_dn, t_dn = _train_steady_collinear_system(
        n_steady_controls=n_steady,
        backend=backend,
        warmup_ticks=1000,
        include_spare_zero_control=False,
    )
    rng_dn = np.random.default_rng(6102)
    j0_dn = m_dn.registry["s0"]
    jc0 = m_dn.registry["c0"]
    d_dn = len(m_dn.base.binary)
    pre_c0_sum = float(
        m_dn.fusion.rate_weights[j0_dn, 1 + jc0] + m_dn.fusion.rate_weights[j0_dn, 1 + d_dn + jc0]
    )

    for _ in range(40):
        ambient = 45.0 + 8.0 * math.sin(2.0 * math.pi * t_dn / 180.0)
        noise = rng_dn.normal(0.0, 0.004, size=n_states)
        states_dn = states_dn + 0.10 + 0.006 * (ambient - states_dn) + noise
        states_dn[0] -= 0.12  # turning c0 off removes +0.12 kappa_on effect
        obs_dn: dict[str, float] = {
            f"s{i}": round(float(states_dn[i]), 4) for i in range(n_states)
        }
        obs_dn["ambient"] = round(ambient, 4)
        obs_dn["c0"] = 0.0
        for c in range(1, n_steady):
            obs_dn[f"c{c}"] = 1.0
        m_dn.observe(t_dn, obs_dn)
        t_dn += 1
        est0_dn = m_dn.disturbances()["s0"]
        assert est0_dn is not None
        assert not est0_dn.active, (
            f"false disturbance alarm on collinear 1->0 drop: p={est0_dn.probability}"
        )

    post_c0_sum = float(
        m_dn.fusion.rate_weights[j0_dn, 1 + jc0] + m_dn.fusion.rate_weights[j0_dn, 1 + d_dn + jc0]
    )
    # Turning c0 from 1 -> 0 produced a negative rate change on s0, so c0's learned weight increases
    assert post_c0_sum > pre_c0_sum + 0.015, (
        f"RLS failed to learn collinear 1->0 control effect: pre={pre_c0_sum}, post={post_c0_sum}"
    )
    r_c0_on = m_dn.rollout({"c0": 1.0}).at(20)["s0"]
    r_c0_off = m_dn.rollout({"c0": 0.0}).at(20)["s0"]
    assert r_c0_on is not None and r_c0_off is not None
    assert r_c0_on > r_c0_off + 0.25


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_disturbance_27ch_cycling_controls_post_cycle_onset_freeze_and_recovery(
    backend: str,
) -> None:
    """In a 27-channel coupled system (5 ROLE_STATE, binary + continuous ROLE_CONTROL
    cycling during warmup, ROLE_EXOGENOUS, ROLE_SINK), a localized -10 sigma disturbance
    hitting one state channel immediately after a control cycle ends must NOT be blinded
    by state/exogenous leverage or residual control lags: it must activate within <= 5
    ticks, freeze RLS (learn_weight -> 0), keep siblings calm, and clear cleanly."""
    if backend == "numba" and not HAS_NUMBA:
        pytest.skip("numba not installed")

    from echo.fusion import disturbance_learning_weight

    n_states = 5
    m = CoupledForecaster(capacity=32, backend=backend)
    for i in range(n_states):
        m.register(f"s{i}", "real", role="state")
    m.register("omega", "real", role="exogenous")
    m.register("drive", "real", role="exogenous")
    for name in ("h1", "h2", "chi", *(f"d{i}" for i in range(n_states))):
        m.register(name, "binary", role="control")
    for name in ("duct_open", *(f"af{i}" for i in range(n_states)), "iota"):
        m.register(name, "real", role="control")
    for i in range(n_states):
        m.register(f"t{i}", "real", role="sink")
    assert len(m.registry) == 27

    rng = np.random.default_rng(2727)
    states = np.array([66.0 + 0.2 * i for i in range(n_states)], dtype=np.float64)

    def _step(
        t: int,
        *,
        h1: int,
        h2: int,
        chi: int,
        open_mask: tuple[int, ...],
        drift0: float = 0.0,
    ) -> dict[str, float]:
        nonlocal states
        omega = 35.0 + 4.0 * math.sin(2.0 * math.pi * t / 240.0)
        drive = max(0.0, math.sin(2.0 * math.pi * t / 360.0))
        n_open = sum(open_mask)
        duct_open = (n_open / n_states) if chi else 0.0
        iota = 65.0 * h1 + 35.0 * h2
        noise = rng.normal(0.0, 0.008, size=n_states)
        next_s = states.copy()
        for i in range(n_states):
            af_i = (open_mask[i] / n_open) if (chi and n_open > 0) else 0.0
            q_plant = (0.14 * h1 + 0.06 * h2) * af_i
            next_s[i] = (
                states[i]
                + 0.004 * (omega - states[i])
                + 0.005 * drive
                + q_plant
                + (drift0 if i == 0 else 0.0)
                + float(noise[i])
            )
        states = next_s
        obs: dict[str, float] = {f"s{i}": round(float(states[i]), 4) for i in range(n_states)}
        obs["omega"] = round(omega, 4)
        obs["drive"] = round(drive, 4)
        obs["h1"] = float(h1)
        obs["h2"] = float(h2)
        obs["chi"] = float(chi)
        obs["duct_open"] = duct_open
        obs["iota"] = iota
        for i in range(n_states):
            obs[f"d{i}"] = float(open_mask[i])
            obs[f"af{i}"] = (open_mask[i] / n_open) if (chi and n_open > 0) else 0.0
            obs[f"t{i}"] = 66.0
        return obs

    # 1. Warm up over 600 ticks with cycling binary + continuous controls.
    #    Cycle period = 20: ticks 0..9 ON, ticks 10..19 OFF -> end at tick 609 (last ON tick)
    #    so tick 610 transitions OFF -> immediately followed by localized disturbance!
    t = 0
    for _ in range(610):
        phase = t % 20
        on = 1 if phase < 10 else 0
        cyc = t // 20
        h2_on = 1 if (on and cyc % 3 == 0) else 0
        if on:
            open_mask = tuple(1 if ((i + cyc) % 2 == 0 or i == 0) else 0 for i in range(n_states))
        else:
            open_mask = (1, 1, 1, 1, 1)
        m.observe(t, _step(t, h1=on, h2=h2_on, chi=on, open_mask=open_mask))
        t += 1

    # Transition OFF at tick 610 (cycle just ended -> residual blag/dz active for next 10-12 ticks)
    m.observe(t, _step(t, h1=0, h2=0, chi=0, open_mask=(1, 1, 1, 1, 1)))
    t += 1

    d_pre = m.disturbances()
    est0_pre = d_pre["s0"]
    assert est0_pre is not None and not est0_pre.active
    base_scale = est0_pre.innovation_scale
    assert base_scale > 0.005

    # 2. Localized -10 sigma disturbance hits s0 right after the control cycle ended
    j0 = m.registry["s0"]
    drift = -10.0 * base_scale
    detected_in: int | None = None
    frozen_rw: np.ndarray | None = None
    for k in range(30):
        m.observe(t, _step(t, h1=0, h2=0, chi=0, open_mask=(1, 1, 1, 1, 1), drift0=drift))
        t += 1
        est0 = m.disturbances()["s0"]
        assert est0 is not None
        if detected_in is None and est0.active:
            detected_in = k + 1
        if k == 10 and est0.probability >= 0.85:
            frozen_rw = m.fusion.rate_weights[j0].copy()

    est0_active = m.disturbances()["s0"]
    assert est0_active is not None
    assert detected_in is not None and detected_in <= 5, (
        f"27ch post-cycle onset too slow or blinded: detected_in={detected_in}, "
        f"p={est0_active.probability:.6f}"
    )
    assert est0_active.active
    assert est0_active.probability >= 0.85
    assert disturbance_learning_weight(est0_active.probability) == 0.0
    assert frozen_rw is not None
    np.testing.assert_array_equal(m.fusion.rate_weights[j0], frozen_rw)

    # Undisturbed sibling states stay calm
    d_mid = m.disturbances()
    for i in range(1, n_states):
        est_i = d_mid[f"s{i}"]
        assert est_i is not None and not est_i.active

    # 3. Disturbance ends -> clears cleanly back to active=False
    for _ in range(30):
        m.observe(t, _step(t, h1=0, h2=0, chi=0, open_mask=(1, 1, 1, 1, 1), drift0=0.0))
        t += 1

    est0_rec = m.disturbances()["s0"]
    assert est0_rec is not None
    assert not est0_rec.active
    assert est0_rec.probability < 0.15


# ---------------------------------------------------------------------------
# signed CUSUM, dither rejection, rate tolerance, post-gap re-anchoring,
# and prior-gain-scaled epistemic uncertainty on rare / unvisited controls.
# ---------------------------------------------------------------------------


def _cusum_plant(
    backend: str, *, seed: int = 31, lsb: float | None = None, minutes: int = 720
) -> tuple[CoupledForecaster, Callable[[int], dict[str, float]]]:
    """Slow state coupled to a fast control-actuated state that swings ~50 units per cycle."""
    m = CoupledForecaster(capacity=8, backend=backend)
    m.register("theta", "real", role="state")
    m.register("beta", "real", role="state")
    m.register("omega", "real", role="exogenous")
    m.register("kappa", "binary", role="control")
    rng = np.random.default_rng(seed)
    st = {"theta": 68.0, "beta": 66.0}

    def quant(x: float) -> float:
        return round(x / lsb) * lsb if lsb else round(x, 3)

    def step(t: int) -> dict[str, float]:
        omega = 45.0 + 8.0 * math.sin(2.0 * math.pi * t / 360.0)
        kappa = 1 if (t // 15) % 3 == 0 else 0
        st["beta"] += (st["theta"] - 2.0 + 50.0 * kappa - st["beta"]) / 4.0 + float(
            rng.normal(0.0, 0.05)
        )
        st["theta"] += (
            0.004 * (st["beta"] - st["theta"])
            + 0.004 * (omega - st["theta"])
            + float(rng.normal(0.0, 0.003))
        )
        return {
            "theta": quant(st["theta"]),
            "beta": round(st["beta"], 2),
            "omega": round(omega, 2),
            "kappa": float(kappa),
        }

    for t in range(minutes):
        m.observe(t, step(t))
    return m, step


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_fast_cycling_channel_rate_tolerance(backend: str) -> None:
    """A fast actuated channel whose rate swings with every control cycle must not look
    disturbed: the predicted-rate-relative tolerance keeps its posterior low (previously
    peaked near 0.3 here)."""
    if backend == "numba" and not HAS_NUMBA:
        pytest.skip("numba not installed")
    m, step = _cusum_plant(backend, seed=2)
    peak = 0.0
    for t in range(720, 720 + 1440):
        m.observe(t, step(t))
        est = m.disturbances()["beta"]
        assert est is not None
        assert not est.active
        peak = max(peak, est.probability)
    assert peak < 0.15


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_quantization_dither_zero_false_alarm(backend: str) -> None:
    """A quiet state straddling a quantization boundary flips by exactly one LSB and back.
    Revisiting a recently held level is resolution dither, not a disturbance: 0% false
    alarms (the earlier filter raised 26 active ticks with p -> 0.99 on this stream)."""
    if backend == "numba" and not HAS_NUMBA:
        pytest.skip("numba not installed")
    lsb = 0.18
    m, step = _cusum_plant(backend, lsb=lsb)
    rng = np.random.default_rng(7)
    level = round(70.0 / lsb) * lsb + lsb / 2.0 + 0.02
    flips = 0
    prev: float | None = None
    peak = 0.0
    for t in range(720, 720 + 1440):
        obs = step(t)
        q = round((level + float(rng.normal(0.0, 0.012))) / lsb) * lsb
        flips += int(prev is not None and q != prev)
        prev = q
        obs["theta"] = q
        m.observe(t, obs)
        est = m.disturbances()["theta"]
        assert est is not None
        assert not est.active
        peak = max(peak, est.probability)
    assert flips > 50  # genuinely dithering
    assert peak < 0.5


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_post_gap_ring_reanchor_and_no_false_alarm(backend: str) -> None:
    """After a 720-tick silence the stale extrapolated ring entries are re-anchored to the
    returning observation (no fake 10-tick velocity) and the flat channel stays calm."""
    if backend == "numba" and not HAS_NUMBA:
        pytest.skip("numba not installed")
    m, step = _cusum_plant(backend, lsb=0.5)
    fus = m.fusion
    assert fus is not None
    j = m.registry["theta"]
    last_seen = int(fus.last_time[j])
    t = 720
    for _ in range(720):
        step(t)
        m.observe(t, {})
        t += 1
    obs = step(t)
    m.observe(t, obs)
    stale = [
        sl
        for sl in range(fus.ring.shape[0])
        if last_seen < int(fus.ring_stamps[sl]) < t
    ]
    assert stale  # the gap really left extrapolated slots behind
    for sl in stale:
        assert fus.ring[sl, j] == obs["theta"]
    assert fus.dist_cusum_pos[j] == 0.0 and fus.dist_cusum_neg[j] == 0.0
    for _ in range(60):
        t += 1
        m.observe(t, step(t))
        est = m.disturbances()["theta"]
        assert est is not None and not est.active


def _epistemic_rollout_plant(
    fire_prob: float, backend: str
) -> dict[str, tuple[float, float]]:
    """Two binary controls: ``u1`` cycles every period, ``u2`` joins on a fraction of cycles.
    Returns {hold: (abs 30-tick error, 30-tick epistemic std)} for u1-only and u1+u2 holds."""
    rng = np.random.default_rng(303)
    m = CoupledForecaster(capacity=8, backend=backend)
    m.register("x", "real", role="state")
    m.register("y", "real", role="state")
    m.register("amb", "real", role="exogenous")
    m.register("u1", "binary", role="control")
    m.register("u2", "binary", role="control")

    def advance(x: float, y: float, amb: float, u1: bool, u2: bool) -> tuple[float, float]:
        y_next = y + (x - 2.0 + 30.0 * u1 + 30.0 * u2 - y) / 5.0
        return x + 0.01 * (y - x) + 0.004 * (amb - x), y_next

    x = y = 68.0
    u1 = u2 = False
    remaining = 0
    for t in range(4320):
        amb = 30.0 + 8.0 * math.sin(2.0 * math.pi * t / 1440.0)
        if not u1 and x < 67.5:
            u1 = True
            if fire_prob > 0.0 and rng.random() < fire_prob:
                u2, remaining = True, 10
        elif u1 and x > 70.5:
            u1 = u2 = False
            remaining = 0
        if remaining > 0:
            remaining -= 1
            if remaining == 0:
                u2 = False
        x, y = advance(x, y, amb, u1, u2)
        x += float(rng.normal(0.0, 0.01))
        y += float(rng.normal(0.0, 0.05))
        m.observe(
            t,
            {
                "x": round(x, 2),
                "y": round(y, 2),
                "amb": round(amb, 2),
                "u1": float(u1),
                "u2": float(u2),
            },
        )
    amb0 = 30.0 + 8.0 * math.sin(2.0 * math.pi * 4320 / 1440.0)
    out: dict[str, tuple[float, float]] = {}
    for label, both in (("u1", False), ("u1+u2", True)):
        traj = m.rollout({"amb": amb0, "u1": 1.0, "u2": float(both)})
        xs, ys = x, y
        for _ in range(30):
            xs, ys = advance(xs, ys, amb0, True, both)
        x30 = traj.at(30.0)["x"]
        e30 = traj.epistemic_uncertainty(30.0)["x"]
        assert x30 is not None and e30 is not None
        out[label] = (abs(x30 - xs), e30)
    return out


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_epistemic_calibrated_on_unvisited_and_rare_controls(backend: str) -> None:
    """Unvisited (0%) and rare (~12% of cycles) control combinations get epistemic std within
    0.5x-2.5x of the real 30-tick error (previously: 21x / 10x under-estimated), the routinely
    visited hold stays tight, and a frequently visited combination adds no inflation."""
    if backend == "numba" and not HAS_NUMBA:
        pytest.skip("numba not installed")
    never = _epistemic_rollout_plant(0.0, backend)
    rare = _epistemic_rollout_plant(0.12, backend)
    often = _epistemic_rollout_plant(1.0, backend)
    for res in (never, rare):
        err, epi = res["u1+u2"]
        assert 0.5 * err <= epi <= 2.5 * err
        assert epi > 10.0 * res["u1"][1]
        # The routinely visited hold stays tight next to its own error
        assert res["u1"][1] < 0.1 * res["u1"][0]
    # A combination visited on every cycle gets no novelty inflation
    assert often["u1"][1] < 0.25
    assert often["u1+u2"][1] < 0.25


@pytest.mark.skipif(not HAS_NUMBA, reason="numba not installed")
def test_numpy_numba_cusum_state_bit_identical() -> None:
    """Signed CUSUM statistics and their reference are bit-identical across backends."""
    m_np, step_np = _cusum_plant("numpy", lsb=0.18, minutes=900)
    m_nb, step_nb = _cusum_plant("numba", lsb=0.18, minutes=900)
    a, b = m_np.fusion, m_nb.fusion
    assert a is not None and b is not None
    for name in ("dist_cusum_pos", "dist_cusum_neg", "dist_bias", "dist_prob", "dist_scale"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
    assert float(np.max(a.dist_cusum_pos + a.dist_cusum_neg)) > 0.0
    assert float(np.max(np.abs(a.dist_bias))) > 0.0
    del step_np, step_nb


def test_pre_cusum_checkpoint_loads_with_zero_defaults(tmp_path: Path) -> None:
    """Checkpoints written before the signed CUSUM fields existed load with zeroed
    statistics and keep forecasting identically."""
    m, step = _cusum_plant("numpy", lsb=0.18, minutes=600)
    full = tmp_path / "full.npz"
    m.save(full)
    with np.load(full, allow_pickle=False) as z:
        new_keys = {"fus_dist_cusum_pos", "fus_dist_cusum_neg", "fus_dist_bias"}
        assert new_keys.issubset(set(z.files))
        old: dict[str, Any] = {k: z[k] for k in z.files if k not in new_keys}
    legacy = tmp_path / "legacy.npz"
    with legacy.open("wb") as fh:
        np.savez_compressed(fh, **old)
    restored = CoupledForecaster.load(legacy)
    fus = restored.fusion
    assert fus is not None
    assert np.all(fus.dist_cusum_pos == 0.0)
    assert np.all(fus.dist_cusum_neg == 0.0)
    assert np.all(fus.dist_bias == 0.0)
    assert restored.predict(30.0) == m.predict(30.0)
    obs = step(600)
    restored.observe(600, obs)
    m.observe(600, obs)
    assert restored.predict(0.0) == m.predict(0.0)


def _novel_control_regime_change(
    backend: str,
    seed: int,
    n1: int = 4000,
    n2: int = 1440,
    fault: float = 0.0,
    fault_delay: int = 0,
) -> tuple[int, int, float, CoupledForecaster, int | None]:
    """Two-state plant with three binary controls: ``a`` (positive gain) and ``b`` (negative
    gain) each always fire together with the shared control ``s``. Regime 1 only ever
    exercises ``a``+``s`` around a low exogenous level; at the switch the exogenous level
    jumps and the never-seen ``b``+``s`` pair starts cycling, so the shared control's learned
    credit has the wrong sign for the new regime. Returns per-state RLS-freeze tick counts
    in regime 2, the learned 30-step effect of engaging ``b``+``s``, the model, and (when
    ``fault`` is non-zero) the delay from the onset of a ``fault``/tick drift on ``x`` that
    starts ``fault_delay`` ticks after the first engagement of ``b``+``s`` to its detection."""
    rng = np.random.default_rng(seed)
    m = CoupledForecaster(capacity=8, backend=backend)
    for ch, kind, role in (
        ("x", "real", "state"),
        ("y", "real", "state"),
        ("e", "real", "exogenous"),
        ("a", "binary", "control"),
        ("b", "binary", "control"),
        ("s", "binary", "control"),
    ):
        m.register(ch, kind, role=role)

    def advance(
        t: int, a: bool, b: bool, x: float, y: float, base: float
    ) -> tuple[float, float, float]:
        s = a or b
        e = base + 3.0 * math.sin(2.0 * math.pi * t / 1440.0)
        target = x + (40.0 * a - 40.0 * b) if s else x
        y += (target - y) / 4.0 + float(rng.normal(0.0, 0.02))
        x += 0.05 * s * (y - x) + 0.004 * (e - x) + float(rng.normal(0.0, 0.005))
        return e, x, y

    fault_start: int | None = None
    fault_detect: int | None = None

    x = y = 20.0
    on = False
    for t in range(n1):
        if not on and x < 19.5:
            on = True
        elif on and x > 21.0:
            on = False
        e, x, y = advance(t, on, False, x, y, 10.0)
        m.observe(t, {"x": x, "y": y, "e": e, "a": float(on), "b": 0.0, "s": float(on)})
    x = y = 30.0
    on = False
    freeze_x = freeze_y = 0
    for k in range(n2):
        t = n1 + k
        if not on and x > 29.5:
            on = True
        elif on and x < 28.0:
            on = False
        if on and fault_start is None:
            fault_start = k + fault_delay
        e, x, y = advance(t, False, on, x, y, 40.0)
        if fault != 0.0 and fault_start is not None and k >= fault_start:
            x += fault
        m.observe(t, {"x": x, "y": y, "e": e, "a": 0.0, "b": float(on), "s": float(on)})
        ds = m.disturbances()
        dx, dy = ds["x"], ds["y"]
        assert dx is not None and dy is not None
        faulted = fault != 0.0 and fault_start is not None and k >= fault_start
        if faulted and dx.active and fault_detect is None:
            assert fault_start is not None
            fault_detect = k - fault_start
        freeze_x += disturbance_learning_weight(dx.probability) < 0.99
        freeze_y += disturbance_learning_weight(dy.probability) < 0.99
    engaged = m.rollout({"e": 40.0, "a": 0.0, "b": 1.0, "s": 1.0}).at(30)["x"]
    idle = m.rollout({"e": 40.0, "a": 0.0, "b": 0.0, "s": 0.0}).at(30)["x"]
    assert engaged is not None and idle is not None
    return freeze_x, freeze_y, engaged - idle, m, fault_detect


_BACKENDS = ["numpy", "numba"]


def _need(backend: str) -> None:
    if backend == "numba" and not acceleration.available():
        pytest.skip("numba unavailable")


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("seed", [7, 8, 9])
def test_novel_control_regime_change_learns_instead_of_freezing(backend: str, seed: int) -> None:
    """While the active control direction's rate-head variance is still near its prior,
    the innovation it produces is model error, not disturbance onset evidence: the RLS head
    keeps learning and the novel control's (negative) effect is learned. The tolerance
    shrinks with that variance, so no tick window or posterior threshold is involved."""
    _need(backend)
    freeze_x, freeze_y, effect, _, _ = _novel_control_regime_change(backend, seed)
    # The freeze count is the discriminating check (without the tolerance: 20-26 + 3-10).
    assert freeze_x + freeze_y <= 4, (freeze_x, freeze_y)
    # Sign check only: the learned effect is ~-13 with or without the tolerance (the plant's
    # true 30-step effect is ~-46), so its magnitude is limited elsewhere, not by gating.
    assert effect < -5.0, effect


@pytest.mark.parametrize("backend", _BACKENDS)
def test_fault_after_novel_regime_is_learned_is_detected(backend: str) -> None:
    """A drift that starts once the new regime has been running for a while (300 ticks after
    the novel control pair first engages) is detected within a bounded delay.

    A drift that starts together with the entry into a never-visited operating region (the
    novel control's first engagement, a jump of the exogenous level and of the state level)
    is not identifiable from that region's own dynamics: there is no learned reference to
    deviate from, so the rate head absorbs it. That case is intentionally not asserted."""
    _need(backend)
    _, _, _, _, delay = _novel_control_regime_change(
        backend, 7, n2=600, fault=-0.1, fault_delay=300
    )
    assert delay is not None and delay <= 15, delay


def _parked_control_fault(backend: str, park: int, fault: float) -> tuple[int | None, int, float]:
    """State ``x`` driven by an exogenous ``e`` and a real control ``u`` that steps 0 -> 60
    once and then stays parked, so its level is collinear with the rate-head intercept. A
    ``fault``/tick drift on ``x`` starts after ``park`` parked ticks and lasts 180 ticks.
    Returns (detection delay, active ticks during the fault, CUSUM reference at onset)."""
    rng = np.random.default_rng(5)
    m = CoupledForecaster(capacity=8, backend=backend)
    m.register("x", "real", role="state")
    m.register("e", "real", role="exogenous")
    m.register("u", "real", role="control")
    jx = m.registry["x"]
    x = 50.0
    fault_at = 30 + park
    first: int | None = None
    active = 0
    bias_at_onset = 0.0
    for t in range(fault_at + 180):
        e = 30.0 + 5.0 * math.sin(2.0 * math.pi * t / 1440.0)
        u = 0.0 if t < 30 else 60.0
        x += 0.01 * (e - x) + 0.002 * u + float(rng.normal(0.0, 0.02))
        if t >= fault_at:
            x += fault
        m.observe(t, {"x": round(x, 3), "e": round(e, 2), "u": u})
        if t == fault_at - 1:
            bias_at_onset = float(m.fusion.dist_bias[jx])
        if t >= fault_at:
            est = m.disturbances()["x"]
            assert est is not None
            if est.active:
                active += 1
                if first is None:
                    first = t - fault_at
    return first, active, bias_at_onset


@pytest.mark.parametrize("backend", _BACKENDS)
def test_parked_control_is_not_novel(backend: str) -> None:
    """A control that has stopped moving is part of the learned operating point: the
    rate-head variance along (intercept, parked level) shrinks every tick, so it must not
    widen the innovation band or hold the CUSUM reference. A fault after 2000 parked ticks
    is detected within a few ticks, and the reference keeps tracking model bias."""
    _need(backend)
    first, active, bias = _parked_control_fault(backend, 2000, 0.12)
    assert first is not None and first <= 5, first
    # 97 of the 180 fault ticks are flagged, exactly as with the novelty tolerance disabled:
    # the remainder is the persistent drift being absorbed as a regime change by design.
    assert active >= 90, active
    assert bias != 0.0


def _rare_control_with_fault(
    backend: str, seed: int, fault: float
) -> tuple[int | None, float]:
    """Plant ``x`` with a routinely cycled control ``a`` and a rarely used control ``r``
    (two 15-tick uses in 3000 ticks). At t=3000 ``r`` switches on for 60 ticks; when
    ``fault`` is non-zero a drift on ``x`` starts on that same tick. Returns the detection
    delay and the learned 30-step effect of ``r``."""
    rng = np.random.default_rng(seed)
    m = CoupledForecaster(capacity=8, backend=backend)
    for ch, kind, role in (
        ("x", "real", "state"),
        ("e", "real", "exogenous"),
        ("a", "binary", "control"),
        ("r", "binary", "control"),
    ):
        m.register(ch, kind, role=role)
    x = 20.0
    on = False
    t0 = 3000
    first: int | None = None
    for t in range(t0 + 200):
        e = 10.0 + 3.0 * math.sin(2.0 * math.pi * t / 1440.0)
        if not on and x < 19.5:
            on = True
        elif on and x > 21.0:
            on = False
        r = 1.0 if (1000 <= t < 1015 or 2000 <= t < 2015 or t0 <= t < t0 + 60) else 0.0
        x += 0.15 * on - 0.12 * r + 0.004 * (e - x) + float(rng.normal(0.0, 0.005))
        if t0 <= t < t0 + 60:
            x += fault
        m.observe(t, {"x": round(x, 3), "e": round(e, 3), "a": float(on), "r": r})
        if t >= t0 and first is None:
            est = m.disturbances()["x"]
            assert est is not None
            if est.active:
                first = t - t0
    on_x = m.rollout({"e": 10.0, "a": 0.0, "r": 1.0}).at(30.0)["x"]
    off_x = m.rollout({"e": 10.0, "a": 0.0, "r": 0.0}).at(30.0)["x"]
    assert on_x is not None and off_x is not None
    return first, on_x - off_x


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("seed", [3, 6])
def test_fault_coinciding_with_rare_control_is_detected_without_poisoning(
    backend: str, seed: int
) -> None:
    """A genuine drift that starts on the same tick a rarely used control switches on must
    still be detected promptly, and while it is suspected the disturbance reference must not
    absorb it, so the control's learned effect matches a fault-free twin run."""
    _need(backend)
    first, eff_fault = _rare_control_with_fault(backend, seed, -0.05)
    _, eff_clean = _rare_control_with_fault(backend, seed, 0.0)
    assert first is not None and first <= 12, first
    assert abs(eff_fault - eff_clean) <= 0.07, (eff_fault, eff_clean)


def test_safe_hypot_matches_plain_form_and_survives_extremes() -> None:
    """Inside the safe range the helper is exactly ``sqrt(a*a + b*b)`` (so ordinary numerics
    are unchanged); outside it neither overflows nor underflows, and the Numba twin agrees
    bit-for-bit."""
    from echo._numeric import safe_hypot

    rng = np.random.default_rng(11)
    for _ in range(2000):
        a, b = (float(v) for v in rng.normal(0.0, 1.0, 2) * 10.0 ** rng.integers(-100, 100))
        assert safe_hypot(a, b) == math.sqrt(a * a + b * b)
    assert safe_hypot(3e200, 4e200) == pytest.approx(5e200, rel=1e-15)
    assert safe_hypot(3e-200, 4e-200) == pytest.approx(5e-200, rel=1e-15)
    assert safe_hypot(0.0, 0.0) == 0.0
    assert math.isinf(safe_hypot(math.inf, 1.0))
    assert math.isnan(safe_hypot(math.nan, 0.0))
    if HAS_NUMBA:
        nb_hypot = cast(
            "Callable[[float, float], float]",
            acceleration._safe_hypot,  # pyright: ignore[reportPrivateUsage, reportUnknownMemberType]
        )

        vals = [0.0, 1e-320, 3e-200, 1.5, 7e149, 2e150, 3e200, 1.7e308, math.inf]
        for a in vals:
            for b in vals:
                for sa in (1.0, -1.0):
                    x, y = sa * a, b
                    assert float(nb_hypot(x, y)) == safe_hypot(x, y)


@pytest.mark.parametrize("backend", _BACKENDS)
def test_huge_magnitude_plant_keeps_finite_disturbance_posterior(backend: str) -> None:
    """Channels near 1e160 must not overflow the squared innovation-band terms: the
    disturbance posterior stays finite (it turned NaN at tick 140 before)."""
    _need(backend)
    k = 1e160
    m, step = _cusum_plant(backend, minutes=0)
    for t in range(400):
        obs = step(t)
        m.observe(t, {n: (v * k if n != "kappa" else v) for n, v in obs.items()})
        for est in m.disturbances().values():
            if est is not None:
                assert math.isfinite(est.probability)


@pytest.mark.parametrize(
    ("name", "bad"),
    [
        ("dist_cusum_pos", -1.0),
        ("dist_cusum_pos", math.nan),
        ("dist_cusum_pos", math.inf),
        ("dist_cusum_pos", 13.0),
        ("dist_cusum_neg", -0.5),
        ("dist_cusum_neg", math.nan),
        ("dist_cusum_neg", 1e6),
        ("dist_bias", math.nan),
        ("dist_bias", math.inf),
        ("dist_bias", -math.inf),
    ],
)
def test_checkpoint_rejects_invalid_cusum_state(tmp_path: Path, name: str, bad: float) -> None:
    """A checkpoint whose CUSUM statistics are negative, non-finite or above the cap, or
    whose reference is non-finite, is refused on load (as the C++20 validator does)."""
    m, _ = _cusum_plant("numpy", lsb=0.18, minutes=200)
    good = tmp_path / "good.npz"
    m.save(good)
    with np.load(good, allow_pickle=False) as z:
        arrays: dict[str, Any] = {k: z[k] for k in z.files}
    tampered = arrays[f"fus_{name}"].copy()
    tampered[0] = bad
    arrays[f"fus_{name}"] = tampered
    path = tmp_path / "bad.npz"
    with path.open("wb") as fh:
        np.savez_compressed(fh, **arrays)
    with pytest.raises(ValueError, match=name):
        CoupledForecaster.load(path)
    CoupledForecaster.load(good)
