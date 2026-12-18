"""Tests for latent binary disturbance inference, selective learning gating,
control-conditioned epistemic uncertainty, Rollout fork/batching, and analytical linearization."""

from __future__ import annotations

import json
import math
from copy import deepcopy
from pathlib import Path
from typing import Any, Protocol, cast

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
_BACKENDS = ["numpy", "numba"]


def test_linear_dynamics_constructor_checks_dimensions() -> None:
    valid: dict[str, Any] = dict(
        A=np.zeros((1, 1), dtype=np.float64),
        B=np.ones((1, 1), dtype=np.float64),
        c=np.zeros(1, dtype=np.float64),
        x0=np.zeros(1, dtype=np.float64),
        u0=np.zeros(1, dtype=np.float64),
        state_names=("x",),
        control_names=("u",),
    )
    assert LinearDynamics(**valid).impulse_response(steps=1).shape == (1, 1, 1)
    with pytest.raises(ValueError, match="B"):
        LinearDynamics(**(valid | {"B": np.ones(1, dtype=np.float64)}))  # pyright: ignore[reportArgumentType] - malformed constructor input
    with pytest.raises(ValueError, match="state_names"):
        LinearDynamics(**(valid | {"state_names": ("x", "x")}))  # pyright: ignore[reportArgumentType] - malformed constructor input
    with pytest.raises(ValueError, match="A"):
        LinearDynamics(**(valid | {"A": np.array([[math.nan]])}))  # pyright: ignore[reportArgumentType] - malformed constructor input
    caller_a = np.array([[0.5]], dtype=np.float64)
    dynamics = LinearDynamics(
        A=caller_a,
        B=np.ones((1, 1), dtype=np.float64),
        c=np.zeros(1, dtype=np.float64),
        x0=np.zeros(1, dtype=np.float64),
        u0=np.zeros(1, dtype=np.float64),
        state_names=("x",),
        control_names=("u",),
    )
    response = dynamics.impulse_response(steps=2).copy()
    caller_a[0, 0] = math.nan
    np.testing.assert_array_equal(dynamics.impulse_response(steps=2), response)
    with pytest.raises(ValueError):
        dynamics.A[0, 0] = math.nan
    with pytest.raises(ValueError):
        dynamics.A.setflags(write=True)


def _need(backend: str) -> None:
    if backend == "numba" and not HAS_NUMBA:
        pytest.skip("numba unavailable")


def _train_controlled_plant(
    minutes: int = 360,
    backend: str = "numpy",
    capacity: int = 8,
) -> tuple[CoupledForecaster, float, int]:
    """Train a clean coupled coupled system (state + exogenous + binary & real control + sink)."""
    m = CoupledForecaster(capacity=capacity, backend=backend)
    m.register(name="theta", kind="real", role="state")
    m.register(name="omega", kind="real", role="exogenous")
    m.register(name="kappa", kind="binary", role="control")
    m.register(name="iota", kind="real", role="control")
    m.register(name="target", kind="real", role="sink")

    rng = np.random.default_rng(seed=31)
    theta = 68.0
    for t in range(minutes):
        omega = 45.0 + 8.0 * math.sin(2.0 * math.pi * t / 180.0)
        kappa = int((t // 20) % 2)
        iota = 60.0 if ((t // 30) % 2 == 1) else 0.0
        target = 70.0
        theta += (
            0.09 * kappa
            + 0.0006 * iota
            + 0.006 * (omega - theta)
            + float(rng.normal(loc=0.0, scale=0.003))
        )
        m.observe(
            timestamp=t,
            observations={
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
    m, theta, t = _train_controlled_plant(minutes=360, backend="numpy")
    rng = np.random.default_rng(seed=701)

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
        timestamp=t,
        observations={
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
        theta += 0.09 * kappa + 0.006 * (omega - theta) + float(rng.normal(loc=0.0, scale=0.003))
        m.observe(
            timestamp=t,
            observations={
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
        theta += (
            0.09 * kappa
            + 0.006 * (omega - theta)
            + true_drift
            + float(rng.normal(loc=0.0, scale=0.003))
        )
        m.observe(
            timestamp=t,
            observations={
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
        theta += 0.09 * kappa + 0.006 * (omega - theta) + float(rng.normal(loc=0.0, scale=0.003))
        m.observe(
            timestamp=t,
            observations={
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
    m, theta, t = _train_controlled_plant(minutes=360, backend="numpy")
    jr = m.registry["theta"]
    jh = m.registry["kappa"]
    pre_kappa_w = float(m.fusion.rate_weights[jr, 1 + jh])
    assert pre_kappa_w > 0.0

    # Inject sustained -0.20 deg/min disturbance for 100 steps
    rng = np.random.default_rng(seed=702)
    frozen_rw: np.ndarray | None = None
    frozen_ew: np.ndarray | None = None
    frozen_cpl: np.ndarray | None = None
    for k in range(100):
        omega = 45.0
        kappa = int((t // 15) % 2)
        theta += (
            0.09 * kappa + 0.006 * (omega - theta) - 0.20 + float(rng.normal(loc=0.0, scale=0.003))
        )
        m.observe(
            timestamp=t,
            observations={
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
    m.register(name="a", kind="real", role="state")
    m.register(name="b", kind="real", role="state")
    m.register(name="u", kind="binary", role="control")
    rng = np.random.default_rng(seed=55)
    a, b = 68.0, 64.0
    for t in range(240):
        u = int((t // 15) % 2)
        a += (0.06 if u else -0.03) + 0.01 * (b - a) + float(rng.normal(loc=0.0, scale=0.005))
        b += (0.04 if u else -0.02) + 0.01 * (a - b) + float(rng.normal(loc=0.0, scale=0.005))
        m.observe(timestamp=t, observations={"a": round(a, 3), "b": round(b, 3), "u": float(u)})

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
        m.observe(
            timestamp=t, observations={"a": round(a, 3), "b": round(b, 3), "u": 1.0}, learn=False
        )
        assert m.predict(delta_t=0.0)["a"] == pytest.approx(round(a, 3), abs=0.0)
        assert m.predict(delta_t=0.0)["b"] == pytest.approx(round(b, 3), abs=0.0)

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
            timestamp=t,
            observations={"a": round(a, 3), "b": round(b, 3), "u": float(u)},
            learn={"a": False, "b": 0.5},
        )

    np.testing.assert_array_equal(m.fusion.rate_weights[ja], snap_rw[ja])
    np.testing.assert_array_equal(m.fusion.eq_weights[ja], snap_ew[ja])
    np.testing.assert_array_equal(m.extra.weights[:, ja, :], snap_cw[:, ja, :])
    assert not np.array_equal(m.fusion.rate_weights[jb], snap_rw[jb])
    assert not np.array_equal(m.base.state.nlinear_weights[:, jb, :], snap_nl[:, jb, :])

    # 3. Validation errors
    with pytest.raises(KeyError):
        m.observe(timestamp=300, observations={"a": a}, learn={"missing": False})
    with pytest.raises(ValueError, match="learn weight"):
        m.observe(timestamp=300, observations={"a": a}, learn={"a": -0.1})
    with pytest.raises(ValueError, match="learn weight"):
        m.observe(timestamp=300, observations={"a": a}, learn={"a": 1.5})
    with pytest.raises(ValueError, match="learn weight"):
        m.observe(timestamp=300, observations={"a": a}, learn={"a": float("nan")})


@pytest.mark.integration
def test_rollout_disturbance_propagation_autogrow_and_checkpoint(tmp_path: Path) -> None:
    """Rollouts can include or suppress an inferred disturbance.

    The disturbance estimate survives capacity growth and a current-format round trip.
    """
    m, theta, t = _train_controlled_plant(minutes=360, backend="numpy", capacity=6)
    # Clean model: include_disturbance=True and False are bit-identical
    assert m.rollout(hold={"kappa": 0}, include_disturbance=True).at(t=30)[
        "theta"
    ] == pytest.approx(
        m.rollout(hold={"kappa": 0}, include_disturbance=False).at(t=30)["theta"], abs=0.0
    )

    # Inject sustained -0.18 deg/min disturbance
    rng = np.random.default_rng(seed=703)
    for _ in range(30):
        omega = 45.0
        kappa = int((t // 15) % 2)
        theta += (
            0.09 * kappa + 0.006 * (omega - theta) - 0.18 + float(rng.normal(loc=0.0, scale=0.003))
        )
        m.observe(
            timestamp=t,
            observations={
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
    r_with = m.rollout(hold={"kappa": 0, "omega": 45.0}, include_disturbance=True).at(t=30)["theta"]
    r_without = m.rollout(hold={"kappa": 0, "omega": 45.0}, include_disturbance=False).at(t=30)[
        "theta"
    ]
    assert r_with is not None and r_without is not None
    assert r_with < r_without - 1.5

    # Auto-grow 6 -> 12 preserves disturbance state bit-for-bit
    snap_est = m.disturbances()["theta"]
    m.register(name="extra1", kind="real")
    m.register(name="extra2", kind="real")
    assert len(m.fusion.dist_prob) == 12
    assert m.disturbances()["theta"] == snap_est

    # The current checkpoint preserves the disturbance estimate and rollout.
    path = tmp_path / "dist_current.npz"
    m.save(path=path)
    loaded = CoupledForecaster.load(path=path, backend="numpy")
    assert loaded.disturbances()["theta"] == snap_est
    assert loaded.rollout(hold={"kappa": 0, "omega": 45.0}, include_disturbance=True).at(t=30)[
        "theta"
    ] == pytest.approx(r_with, abs=0.0)

    # Retire clears disturbance state on the retired slot
    jr = m.registry["theta"]
    m.retire(name="theta")
    assert m.fusion.dist_prob[jr] == 0.0
    assert m.fusion.dist_drift[jr] == 0.0
    assert m.fusion.dist_scale[jr] == 0.0
    assert m.fusion.dist_count[jr] == 0


def test_control_conditioned_epistemic_uncertainty_unvisited_gt_visited() -> None:
    """Epistemic uncertainty is strictly larger for unvisited control holds than for
    well-visited holds, combines in quadrature with aleatoric uncertainty, and is 0 on held."""
    m = CoupledForecaster(capacity=6, backend="numpy")
    m.register(name="theta", kind="real", role="state")
    m.register(name="iota", kind="real", role="control")
    m.register(name="kappa", kind="binary", role="control")

    rng = np.random.default_rng(seed=91)
    theta = 68.0
    # Train exclusively with iota in [0, 20] and kappa in {0, 1}
    for t in range(420):
        iota = 10.0 + 8.0 * math.sin(2.0 * math.pi * t / 40.0)
        kappa = int((t // 20) % 2)
        noise = float(rng.normal(loc=0.0, scale=0.005))
        theta += 0.06 * kappa + 0.002 * iota - 0.008 * (theta - 65.0) + noise
        m.observe(
            timestamp=t,
            observations={"theta": round(theta, 3), "iota": round(iota, 2), "kappa": float(kappa)},
        )

    traj_visited = m.rollout(hold={"iota": 10.0, "kappa": 0})
    traj_unvisited = m.rollout(hold={"iota": 250.0, "kappa": 1})

    # At t=0: epistemic is 0.0 on real channels, None on binary
    e0 = traj_visited.epistemic_uncertainty(t=0.0)
    assert e0["theta"] == 0.0
    assert e0["iota"] == 0.0
    assert e0["kappa"] is None
    assert traj_visited.steps_simulated == 0

    # At t=30: held channel is 0.0; unvisited hold has strictly higher epistemic & total uncertainty
    ev = traj_visited.epistemic_uncertainty(t=30.0)
    eu = traj_unvisited.epistemic_uncertainty(t=30.0)
    assert ev["iota"] == 0.0 and eu["iota"] == 0.0
    assert ev["theta"] is not None and eu["theta"] is not None
    assert ev["theta"] > 0.0
    assert eu["theta"] > 1.5 * ev["theta"]

    # Quadrature combination check: uncertainty(t, epistemic=True) == hypot(aleatoric, epi)
    u_tot_v = traj_visited.uncertainty(t=30.0, epistemic=True)["theta"]
    u_ale_v = traj_visited.uncertainty(t=30.0, epistemic=False)["theta"]
    u_tot_u = traj_unvisited.uncertainty(t=30.0, epistemic=True)["theta"]
    assert u_tot_v is not None and u_ale_v is not None and u_tot_u is not None
    assert u_tot_v == pytest.approx(math.hypot(u_ale_v, ev["theta"]), abs=1e-12)
    assert u_tot_u > u_tot_v
    assert traj_unvisited.uncertainty(t=30.0)["iota"] == 0.0


def test_rollout_fork_clone_prefix_sharing_and_new_hold() -> None:
    """Forks copy the simulated prefix, apply holds on the next tick and leave the parent intact."""
    m, _, t_end = _train_controlled_plant(minutes=360, backend="numpy")
    base = m.rollout(hold={"kappa": 0, "iota": 0.0, "omega": 40.0})
    p20 = base.at(t=20)["theta"]
    assert base.steps_simulated == 20 and p20 is not None

    # Fork with same hold vs switched hold vs sequence vs callable
    b_same = base.clone()
    b_kappa = base.fork(hold={"kappa": 1, "iota": 100.0, "omega": 40.0})
    b_seq = base.fork(hold={"iota": [20.0, 60.0, 100.0], "kappa": 1, "omega": 40.0})
    b_call = base.fork(hold={"kappa": lambda k: 1 if k <= 5 else 0, "iota": 0.0, "omega": 40.0})

    # Prefix queries do 0 additional steps and match base bit-for-bit
    for k in (0, 5, 12.5, 20):
        assert b_kappa.at(t=k)["theta"] == pytest.approx(base.at(t=k)["theta"], abs=0.0)
        assert b_kappa.epistemic_uncertainty(t=k)["theta"] == pytest.approx(
            base.epistemic_uncertainty(t=k)["theta"], abs=0.0
        )
    assert b_kappa.steps_simulated == 20

    # Advancing forks leaves parent completely unchanged
    r_same_50 = b_same.at(t=50)["theta"]
    r_kappa_50 = b_kappa.at(t=50)["theta"]
    assert r_same_50 is not None and r_kappa_50 is not None
    assert r_kappa_50 > r_same_50 + 0.5
    assert base.steps_simulated == 20

    # Forked sequence starts at step cur_k + 1 and holds tail
    assert b_seq.at(t=21)["iota"] == pytest.approx(20.0)
    assert b_seq.at(t=22)["iota"] == pytest.approx(60.0)
    assert b_seq.at(t=23)["iota"] == pytest.approx(100.0)
    assert b_seq.at(t=30)["iota"] == pytest.approx(100.0)

    # Exact equivalence between fork at k=20 and a single piecewise-callable rollout from k=0
    piecewise = m.rollout(
        hold={
            "kappa": lambda k: 0 if k <= 20 else 1,
            "iota": lambda k: 0.0 if k <= 20 else 100.0,
            "omega": 40.0,
        }
    )
    for k in (0, 10, 20, 25, 40, 50):
        assert b_kappa.at(t=k)["theta"] == pytest.approx(piecewise.at(t=k)["theta"], abs=1e-12)
        assert b_kappa.epistemic_uncertainty(t=k)["theta"] == pytest.approx(
            piecewise.epistemic_uncertainty(t=k)["theta"], abs=1e-12
        )

    # Forked callable receives 1-indexed steps relative to fork point
    assert b_call.at(t=30)["theta"] is not None

    # Stale invalidation propagates to forked cursors after observe()
    m.observe(
        timestamp=t_end,
        observations={"theta": 68.0, "omega": 45.0, "kappa": 0.0, "iota": 0.0, "target": 70.0},
    )
    with pytest.raises(RuntimeError, match="rollout cursor is stale"):
        b_kappa.at(t=55)
    with pytest.raises(RuntimeError, match="rollout cursor is stale"):
        b_same.fork(hold={"kappa": 1})


def test_rollout_batch_matches_individual_forks_and_phase_schedules() -> None:
    """rollout_batch evaluates K candidates in one pass matching individual forks
    for both full (K, H, d) trajectories and piecewise-constant phase schedules."""
    m, _, _ = _train_controlled_plant(minutes=360, backend="numpy")
    d = len(m.base.binary)
    jr = m.registry["theta"]
    jh = m.registry["kappa"]
    jv = m.registry["iota"]
    jo = m.registry["omega"]

    # Advance base cursor to prefix cur_k = 12
    base = m.rollout(hold={"kappa": 0, "iota": 0.0, "omega": 42.0})
    base.at(t=12)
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

    x_paths, e_paths = rollout_batch(
        base=base, hold_mask=hold_mask, hold_traj=hold_traj, phase_steps=phase_steps
    )
    assert x_paths.shape == (3, 21, d)
    assert e_paths.shape == (3, 21, d)
    assert base.steps_simulated == 12  # read-only on base

    # Compare each candidate step-by-step against individual Rollout.fork()
    for b in range(n_cand):
        h_seq = np.repeat(hold_traj[b, :, jh], phase_steps).tolist()
        v_seq = np.repeat(hold_traj[b, :, jv], phase_steps).tolist()
        o_seq = np.repeat(hold_traj[b, :, jo], phase_steps).tolist()
        forked = base.fork(hold={"kappa": h_seq, "iota": v_seq, "omega": o_seq})
        for s in range(21):
            t_k = 12 + s
            assert x_paths[b, s, jr] == pytest.approx(forked.at(t=t_k)["theta"], abs=1e-11)
            assert e_paths[b, s, jr] == pytest.approx(
                forked.epistemic_uncertainty(t=t_k)["theta"], abs=1e-11
            )
    assert x_paths[2, -1, jr] > x_paths[0, -1, jr] + 0.5


def test_linearize_analytical_jacobian_matches_finite_differences() -> None:
    """Analytical A, B, c from linearize() match central finite differences of the 1-step
    fusion rollout dynamics across scale-matched states, different-scale states, and controls."""
    m = CoupledForecaster(capacity=8, backend="numpy")
    m.register(name="theta_a", kind="real", role="state")
    m.register(name="theta_b", kind="real", role="state")
    m.register(name="press", kind="real", role="state")  # far scale from theta_a/theta_b
    m.register(name="omega", kind="real", role="exogenous")
    m.register(name="kappa", kind="binary", role="control")
    m.register(name="iota", kind="real", role="control")
    m.register(name="target", kind="real", role="sink")

    rng = np.random.default_rng(seed=143)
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
            + float(rng.normal(loc=0.0, scale=0.004))
        )
        rb += 0.02 * (ra - rb) + 0.005 * (outd - rb) + float(rng.normal(loc=0.0, scale=0.004))
        pr += 0.003 * iota - 0.02 * (pr - 1010.0) + float(rng.normal(loc=0.0, scale=0.01))
        m.observe(
            timestamp=t,
            observations={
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
    r1 = m.rollout(hold=hold_pt).at(t=1)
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
            s=m.fusion,
            t_now=m.base.count - 1,
            binary=m.base.binary,
            last=m.base.state.last,
            first=m.base.state.first,
            scale=m.base.state.scale,
            low=m.base.state.low,
            high=m.base.state.high,
            hold_mask=zero_mask,
            roles=m.base.roles,
            include_disturbance=True,
        )
        for idx, slot in enumerate(s_slots):
            ws.sim_xhat[slot] = float(x_vec[idx])
        for idx, slot in enumerate(u_slots):
            ws.sim_xhat[slot] = float(u_vec[idx])
        _rollout_step_numpy(
            ws=ws,
            hold_mask=zero_mask,
            hold_seq=np.full((1, d), np.nan, dtype=np.float64),
            hold_lens=np.zeros(d, dtype=np.int64),
            rel_idx=0,
        )
        return np.array([ws.sim_xhat[slot] for slot in s_slots], dtype=np.float64)

    eps = 1e-6
    A_fd = np.zeros_like(lin.A)
    for col in range(len(s_slots)):
        xp = lin.x0.copy()
        xm = lin.x0.copy()
        xp[col] += eps
        xm[col] -= eps
        A_fd[:, col] = (_step_at(x_vec=xp, u_vec=lin.u0) - _step_at(x_vec=xm, u_vec=lin.u0)) / (
            2.0 * eps
        )

    B_fd = np.zeros_like(lin.B)
    for col in range(len(u_slots)):
        up = lin.u0.copy()
        um = lin.u0.copy()
        up[col] += eps
        um[col] -= eps
        B_fd[:, col] = (_step_at(x_vec=lin.x0, u_vec=up) - _step_at(x_vec=lin.x0, u_vec=um)) / (
            2.0 * eps
        )

    np.testing.assert_allclose(lin.A, A_fd, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(lin.B, B_fd, rtol=1e-5, atol=1e-6)

    # Impulse & step response sanity
    ir = lin.impulse_response(steps=8)
    sr = lin.step_response(steps=8)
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
    m_np, theta_np, t = _train_controlled_plant(minutes=300, backend="numpy")
    m_nb, theta_nb, _ = _train_controlled_plant(minutes=300, backend="numba")
    assert theta_np == theta_nb
    theta = theta_np
    rng = np.random.default_rng(seed=888)
    first_active: list[int | None] = [None, None]

    # 1. Sustained disturbance + recovery + explicit learn mapping
    for k in range(60):
        omega = 45.0
        kappa = int((t // 15) % 2)
        drift = -0.18 if k < 25 else 0.0
        theta += (
            0.09 * kappa + 0.006 * (omega - theta) + drift + float(rng.normal(loc=0.0, scale=0.003))
        )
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
        m_np.observe(timestamp=t, observations=obs, learn=learn_arg)
        m_nb.observe(timestamp=t, observations=obs, learn=learn_arg)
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
    r_np = m_np.rollout(hold={"kappa": 0, "iota": 0.0, "omega": 40.0})
    r_nb = m_nb.rollout(hold={"kappa": 0, "iota": 0.0, "omega": 40.0})
    r_np.at(t=15)
    r_nb.at(t=15)
    f_np = r_np.fork(hold={"kappa": 1, "iota": 180.0, "omega": 40.0})
    f_nb = r_nb.fork(hold={"kappa": 1, "iota": 180.0, "omega": 40.0})
    for tq in (0.0, 10.0, 15.0, 22.5, 45.0):
        assert f_np.at(t=tq)["theta"] == pytest.approx(f_nb.at(t=tq)["theta"], rel=1e-6, abs=1e-9)
        assert f_np.epistemic_uncertainty(t=tq)["theta"] == pytest.approx(
            f_nb.epistemic_uncertainty(t=tq)["theta"], rel=1e-6, abs=1e-9
        )
        assert f_np.uncertainty(t=tq)["theta"] == pytest.approx(
            f_nb.uncertainty(t=tq)["theta"], rel=1e-6, abs=1e-9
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
    xp_np, ep_np = rollout_batch(base=r_np, hold_mask=hmask, hold_traj=htraj, phase_steps=[8, 12])
    xp_nb, ep_nb = rollout_batch(base=r_nb, hold_mask=hmask, hold_traj=htraj, phase_steps=[8, 12])
    np.testing.assert_allclose(xp_np, xp_nb, rtol=1e-6, atol=1e-9, equal_nan=True)
    np.testing.assert_allclose(ep_np, ep_nb, rtol=1e-6, atol=1e-9, equal_nan=True)

    # 4. linearize parity
    l_np = m_np.linearize(hold={"kappa": 1, "iota": 80.0})
    l_nb = m_nb.linearize(hold={"kappa": 1, "iota": 80.0})
    np.testing.assert_allclose(l_np.A, l_nb.A, rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(l_np.B, l_nb.B, rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(l_np.c, l_nb.c, rtol=1e-6, atol=1e-9)


def test_disturbance_gradual_onset_no_frog_boiling() -> None:
    """A moderate 3.5-4 sigma sustained drift must NOT boil dist_scale during onset
    and must cleanly trigger active detection (p >= 0.5) and recover afterward."""
    m = CoupledForecaster(capacity=6, backend="numpy")
    m.register(name="theta", kind="real", role="state")
    m.register(name="omega", kind="real", role="exogenous")

    rng = np.random.default_rng(seed=2027)
    theta = 20.0
    # Warm up on realistic noisy observations so dist_scale calibrates naturally
    for t in range(420):
        omega = 20.0 + 4.0 * math.sin(2.0 * math.pi * t / 180.0)
        theta += 0.02 * (omega - theta) + float(rng.normal(loc=0.0, scale=0.025))
        m.observe(timestamp=t, observations={"theta": round(theta, 4), "omega": round(omega, 4)})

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
        theta += 0.02 * (omega - theta) + drift + float(rng.normal(loc=0.0, scale=0.005))
        m.observe(timestamp=t, observations={"theta": round(theta, 4), "omega": round(omega, 4)})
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
        theta += 0.02 * (omega - theta) + float(rng.normal(loc=0.0, scale=0.01))
        m.observe(timestamp=t, observations={"theta": round(theta, 4), "omega": round(omega, 4)})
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
        m.register(name=f"s{i}", kind="real", role="state")
    m.register(name="ambient", kind="real", role="exogenous")
    for k in range(n_steady_controls):
        m.register(name=f"c{k}", kind="binary", role="control")
    if include_spare_zero_control:
        m.register(name="c_spare", kind="binary", role="control")

    rng = np.random.default_rng(4242 + n_steady_controls)
    states = np.array([62.0 + 0.5 * i for i in range(n_states)], dtype=np.float64)
    for t in range(warmup_ticks):
        ambient = 45.0 + 8.0 * math.sin(2.0 * math.pi * t / 180.0)
        noise = rng.normal(loc=0.0, scale=0.004, size=n_states)
        states = states + 0.10 + 0.006 * (ambient - states) + noise
        obs: dict[str, float] = {f"s{i}": round(float(states[i]), 4) for i in range(n_states)}
        obs["ambient"] = round(ambient, 4)
        for k in range(n_steady_controls):
            obs[f"c{k}"] = 1.0
        if include_spare_zero_control:
            obs["c_spare"] = 0.0
        m.observe(timestamp=t, observations=obs)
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
        noise = rng.normal(loc=0.0, scale=0.004, size=n_states)
        states = states + 0.10 + 0.006 * (ambient - states) + noise
        states[0] -= 0.18
        obs: dict[str, float] = {f"s{i}": round(float(states[i]), 4) for i in range(n_states)}
        obs["ambient"] = round(ambient, 4)
        for c in range(n_steady_controls):
            obs[f"c{c}"] = 1.0
        m.observe(timestamp=t, observations=obs)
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
        noise = rng.normal(loc=0.0, scale=0.004, size=n_states)
        states = states + 0.10 + 0.006 * (ambient - states) + noise
        obs = {f"s{i}": round(float(states[i]), 4) for i in range(n_states)}
        obs["ambient"] = round(ambient, 4)
        for c in range(n_steady_controls):
            obs[f"c{c}"] = 1.0
        m.observe(timestamp=t, observations=obs)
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
    rng_up = np.random.default_rng(seed=6101)
    j0 = m_up.registry["s0"]
    j_spare = m_up.registry["c_spare"]
    assert float(m_up.fusion.rate_weights[j0, 1 + j_spare]) == 0.0

    for _ in range(30):
        ambient = 45.0 + 8.0 * math.sin(2.0 * math.pi * t_up / 180.0)
        noise = rng_up.normal(loc=0.0, scale=0.004, size=n_states)
        states_up = states_up + 0.10 + 0.006 * (ambient - states_up) + noise
        states_up[0] += 0.12
        obs: dict[str, float] = {f"s{i}": round(float(states_up[i]), 4) for i in range(n_states)}
        obs["ambient"] = round(ambient, 4)
        for c in range(n_steady):
            obs[f"c{c}"] = 1.0
        obs["c_spare"] = 1.0
        m_up.observe(timestamp=t_up, observations=obs)
        t_up += 1
        est0 = m_up.disturbances()["s0"]
        assert est0 is not None
        assert not est0.active, f"false disturbance alarm on novel 0->1 jump: p={est0.probability}"

    learned_up = float(
        m_up.fusion.rate_weights[j0, 1 + j_spare]
        + m_up.fusion.rate_weights[j0, 1 + len(m_up.base.binary) + j_spare]
    )
    assert learned_up > 0.015, f"RLS failed to learn novel 0->1 control effect: {learned_up}"
    r_sp_on = m_up.rollout(hold={"c_spare": 1.0}).at(t=20)["s0"]
    r_sp_off = m_up.rollout(hold={"c_spare": 0.0}).at(t=20)["s0"]
    assert r_sp_on is not None and r_sp_off is not None
    assert r_sp_on > r_sp_off + 0.25

    # Case B: Steady 1.0 control drops 1 -> 0 (breaking collinearity) with real effect on s0
    m_dn, states_dn, t_dn = _train_steady_collinear_system(
        n_steady_controls=n_steady,
        backend=backend,
        warmup_ticks=1000,
        include_spare_zero_control=False,
    )
    rng_dn = np.random.default_rng(seed=6102)
    j0_dn = m_dn.registry["s0"]
    jc0 = m_dn.registry["c0"]
    d_dn = len(m_dn.base.binary)
    pre_c0_sum = float(
        m_dn.fusion.rate_weights[j0_dn, 1 + jc0] + m_dn.fusion.rate_weights[j0_dn, 1 + d_dn + jc0]
    )

    for _ in range(40):
        ambient = 45.0 + 8.0 * math.sin(2.0 * math.pi * t_dn / 180.0)
        noise = rng_dn.normal(loc=0.0, scale=0.004, size=n_states)
        states_dn = states_dn + 0.10 + 0.006 * (ambient - states_dn) + noise
        states_dn[0] -= 0.12  # turning c0 off removes +0.12 kappa_on effect
        obs_dn: dict[str, float] = {f"s{i}": round(float(states_dn[i]), 4) for i in range(n_states)}
        obs_dn["ambient"] = round(ambient, 4)
        obs_dn["c0"] = 0.0
        for c in range(1, n_steady):
            obs_dn[f"c{c}"] = 1.0
        m_dn.observe(timestamp=t_dn, observations=obs_dn)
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
    r_c0_on = m_dn.rollout(hold={"c0": 1.0}).at(t=20)["s0"]
    r_c0_off = m_dn.rollout(hold={"c0": 0.0}).at(t=20)["s0"]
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
        m.register(name=f"s{i}", kind="real", role="state")
    m.register(name="omega", kind="real", role="exogenous")
    m.register(name="drive", kind="real", role="exogenous")
    for name in ("h1", "h2", "chi", *(f"d{i}" for i in range(n_states))):
        m.register(name=name, kind="binary", role="control")
    for name in ("duct_open", *(f"af{i}" for i in range(n_states)), "iota"):
        m.register(name=name, kind="real", role="control")
    for i in range(n_states):
        m.register(name=f"t{i}", kind="real", role="sink")
    assert len(m.registry) == 27

    rng = np.random.default_rng(seed=2727)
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
        noise = rng.normal(loc=0.0, scale=0.008, size=n_states)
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
        m.observe(
            timestamp=t, observations=_step(t=t, h1=on, h2=h2_on, chi=on, open_mask=open_mask)
        )
        t += 1

    # Transition OFF at tick 610 (cycle just ended -> residual blag/dz active for next 10-12 ticks)
    m.observe(timestamp=t, observations=_step(t=t, h1=0, h2=0, chi=0, open_mask=(1, 1, 1, 1, 1)))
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
        m.observe(
            timestamp=t,
            observations=_step(t=t, h1=0, h2=0, chi=0, open_mask=(1, 1, 1, 1, 1), drift0=drift),
        )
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
    assert disturbance_learning_weight(p=est0_active.probability) == 0.0
    assert frozen_rw is not None
    np.testing.assert_array_equal(m.fusion.rate_weights[j0], frozen_rw)

    # Undisturbed sibling states stay calm
    d_mid = m.disturbances()
    for i in range(1, n_states):
        est_i = d_mid[f"s{i}"]
        assert est_i is not None and not est_i.active

    # 3. Disturbance ends -> clears cleanly back to active=False
    for _ in range(30):
        m.observe(
            timestamp=t,
            observations=_step(t=t, h1=0, h2=0, chi=0, open_mask=(1, 1, 1, 1, 1), drift0=0.0),
        )
        t += 1

    est0_rec = m.disturbances()["s0"]
    assert est0_rec is not None
    assert not est0_rec.active
    assert est0_rec.probability < 0.15


# ---------------------------------------------------------------------------
# signed CUSUM, dither rejection, rate tolerance, post-gap re-anchoring,
# and prior-gain-scaled epistemic uncertainty on rare / unvisited controls.
# ---------------------------------------------------------------------------


class _PlantStep(Protocol):
    def __call__(self, *, t: int) -> dict[str, float]: ...


def _cusum_plant(
    backend: str, *, seed: int = 31, lsb: float | None = None, minutes: int = 720
) -> tuple[CoupledForecaster, _PlantStep]:
    """Slow state coupled to a fast control-actuated state that swings ~50 units per cycle."""
    m = CoupledForecaster(capacity=8, backend=backend)
    m.register(name="theta", kind="real", role="state")
    m.register(name="beta", kind="real", role="state")
    m.register(name="omega", kind="real", role="exogenous")
    m.register(name="kappa", kind="binary", role="control")
    rng = np.random.default_rng(seed)
    st = {"theta": 68.0, "beta": 66.0}

    def quant(x: float) -> float:
        return round(x / lsb) * lsb if lsb else round(x, 3)

    def step(t: int) -> dict[str, float]:
        omega = 45.0 + 8.0 * math.sin(2.0 * math.pi * t / 360.0)
        kappa = 1 if (t // 15) % 3 == 0 else 0
        st["beta"] += (st["theta"] - 2.0 + 50.0 * kappa - st["beta"]) / 4.0 + float(
            rng.normal(loc=0.0, scale=0.05)
        )
        st["theta"] += (
            0.004 * (st["beta"] - st["theta"])
            + 0.004 * (omega - st["theta"])
            + float(rng.normal(loc=0.0, scale=0.003))
        )
        return {
            "theta": quant(x=st["theta"]),
            "beta": round(st["beta"], 2),
            "omega": round(omega, 2),
            "kappa": float(kappa),
        }

    for t in range(minutes):
        m.observe(timestamp=t, observations=step(t=t))
    return m, step


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_fast_cycling_channel_rate_tolerance(backend: str) -> None:
    """Rate-relative tolerance keeps ordinary control cycles below 15% disturbance probability."""
    if backend == "numba" and not HAS_NUMBA:
        pytest.skip("numba not installed")
    m, step = _cusum_plant(backend=backend, seed=2)
    peak = 0.0
    for t in range(720, 720 + 1440):
        m.observe(timestamp=t, observations=step(t=t))
        est = m.disturbances()["beta"]
        assert est is not None
        assert not est.active
        peak = max(peak, est.probability)
    assert peak < 0.15


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_quantization_dither_zero_false_alarm(backend: str) -> None:
    """A quiet signal alternating between adjacent quantized levels must stay inactive."""
    if backend == "numba" and not HAS_NUMBA:
        pytest.skip("numba not installed")
    lsb = 0.18
    m, step = _cusum_plant(backend=backend, lsb=lsb)
    rng = np.random.default_rng(seed=7)
    level = round(70.0 / lsb) * lsb + lsb / 2.0 + 0.02
    flips = 0
    prev: float | None = None
    peak = 0.0
    for t in range(720, 720 + 1440):
        obs = step(t=t)
        q = round((level + float(rng.normal(loc=0.0, scale=0.012))) / lsb) * lsb
        flips += int(prev is not None and q != prev)
        prev = q
        obs["theta"] = q
        m.observe(timestamp=t, observations=obs)
        est = m.disturbances()["theta"]
        assert est is not None
        assert not est.active
        peak = max(peak, est.probability)
    assert flips > 50  # genuinely dithering
    assert peak < 0.5


def _warm_drift_channel(*, backend: str) -> CoupledForecaster:
    """Establish a stationary noise scale before applying a one-sided drift."""
    m = CoupledForecaster(capacity=2, backend=backend)
    m.register(name="x", role="state")
    for t in range(200):
        m.observe(timestamp=t, observations={"x": 0.01 if t % 2 == 0 else -0.01})
    return m


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("direction", [-1, 1])
def test_cusum_bias_and_scale_before_alarm(backend: str, direction: int) -> None:
    """A growing CUSUM discounts predictable bias and stops widening the noise scale."""
    _need(backend=backend)
    m = _warm_drift_channel(backend=backend)
    for t in range(200, 207):
        m.observe(timestamp=t, observations={"x": -0.01 + direction * 0.04 * (t - 199)})

    j = m.registry["x"]
    before = m.disturbances()["x"]
    assert before is not None and not before.active and before.innovation_scale > 0.0
    assert direction * m.fusion.dist_bias[j] > 0.0
    # Remove only the learned reference, keeping the innovation and prior evidence identical.
    uncentered = deepcopy(m)
    uncentered.fusion.dist_bias[j] = 0.0
    for model in (m, uncentered):
        model.observe(timestamp=207, observations={"x": -0.01 + direction * 0.04 * 8})
    after = m.disturbances()["x"]
    assert after is not None and not after.active
    assert after.innovation_scale == before.innovation_scale
    if direction > 0:
        assert 0.0 < m.fusion.dist_cusum_pos[j] < uncentered.fusion.dist_cusum_pos[j]
    else:
        assert 0.0 < m.fusion.dist_cusum_neg[j] < uncentered.fusion.dist_cusum_neg[j]


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("direction", [-1, 1])
def test_cusum_clears_at_episode_end(backend: str, direction: int) -> None:
    """The first inactive reading after a sustained drift clears the remaining evidence."""
    _need(backend=backend)
    m = _warm_drift_channel(backend=backend)
    j = m.registry["x"]
    fus = m.fusion
    for t in range(200, 250):
        previous = m.disturbances()["x"]
        evidence = fus.dist_cusum_pos[j] if direction > 0 else fus.dist_cusum_neg[j]
        x = -0.01 + direction * 0.05 * min(20, t - 199)
        m.observe(timestamp=t, observations={"x": x})
        current = m.disturbances()["x"]
        assert previous is not None and current is not None
        if previous.active and not current.active:
            assert evidence > 0.0
            assert fus.dist_cusum_pos[j] == fus.dist_cusum_neg[j] == 0.0
            return
    pytest.fail("Drift never transitioned from active to recovered")


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("direction", [-1, 1])
def test_cusum_clears_nonzero_evidence_after_gap(backend: str, direction: int) -> None:
    """A returning observation starts afresh after silence interrupts a pending drift."""
    _need(backend=backend)
    m = _warm_drift_channel(backend=backend)
    for t in range(200, 208):
        m.observe(timestamp=t, observations={"x": -0.01 + direction * 0.04 * (t - 199)})
    j = m.registry["x"]
    fus = m.fusion
    evidence = fus.dist_cusum_pos if direction > 0 else fus.dist_cusum_neg
    assert evidence[j] > 0.0
    for t in range(208, 280):
        m.observe(timestamp=t, observations={})
    assert evidence[j] > 0.0
    m.observe(timestamp=280, observations={"x": -0.01 + direction * 0.04 * 8})
    assert fus.last_time[j] == 280
    assert fus.dist_cusum_pos[j] == fus.dist_cusum_neg[j] == 0.0


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_post_gap_ring_reanchor_and_no_false_alarm(backend: str) -> None:
    """After a 720-tick silence the stale extrapolated ring entries are re-anchored to the
    returning observation (no fake 10-tick velocity) and the flat channel stays calm."""
    if backend == "numba" and not HAS_NUMBA:
        pytest.skip("numba not installed")
    m, step = _cusum_plant(backend=backend, lsb=0.5)
    fus = m.fusion
    assert fus is not None
    j = m.registry["theta"]
    last_seen = int(fus.last_time[j])
    t = 720
    for _ in range(720):
        step(t=t)
        m.observe(timestamp=t, observations={})
        t += 1
    obs = step(t=t)
    m.observe(timestamp=t, observations=obs)
    stale = [sl for sl in range(fus.ring.shape[0]) if last_seen < int(fus.ring_stamps[sl]) < t]
    assert stale  # the gap really left extrapolated slots behind
    for sl in stale:
        assert fus.ring[sl, j] == obs["theta"]
    assert fus.dist_cusum_pos[j] == 0.0 and fus.dist_cusum_neg[j] == 0.0
    for _ in range(60):
        t += 1
        m.observe(timestamp=t, observations=step(t=t))
        est = m.disturbances()["theta"]
        assert est is not None and not est.active


def _epistemic_rollout_plant(fire_prob: float, backend: str) -> dict[str, tuple[float, float]]:
    """Two binary controls: ``u1`` cycles every period, ``u2`` joins on a fraction of cycles.
    Returns {hold: (abs 30-tick error, 30-tick epistemic std)} for u1-only and u1+u2 holds."""
    rng = np.random.default_rng(seed=303)
    m = CoupledForecaster(capacity=8, backend=backend)
    m.register(name="x", kind="real", role="state")
    m.register(name="y", kind="real", role="state")
    m.register(name="amb", kind="real", role="exogenous")
    m.register(name="u1", kind="binary", role="control")
    m.register(name="u2", kind="binary", role="control")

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
        x, y = advance(x=x, y=y, amb=amb, u1=u1, u2=u2)
        x += float(rng.normal(loc=0.0, scale=0.01))
        y += float(rng.normal(loc=0.0, scale=0.05))
        m.observe(
            timestamp=t,
            observations={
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
        traj = m.rollout(hold={"amb": amb0, "u1": 1.0, "u2": float(both)})
        xs, ys = x, y
        for _ in range(30):
            xs, ys = advance(x=xs, y=ys, amb=amb0, u1=True, u2=both)
        x30 = traj.at(t=30.0)["x"]
        e30 = traj.epistemic_uncertainty(t=30.0)["x"]
        assert x30 is not None and e30 is not None
        out[label] = (abs(x30 - xs), e30)
    return out


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_epistemic_calibrated_on_unvisited_and_rare_controls(backend: str) -> None:
    """For rare and unvisited combinations, epistemic uncertainty must reflect forecast error.

    A band of 0.5 to 2.5 times the 30-tick error allows calibration noise while
    guards on frequent combinations prevent excessive uncertainty on routine holds.
    """
    if backend == "numba" and not HAS_NUMBA:
        pytest.skip("numba not installed")
    never = _epistemic_rollout_plant(fire_prob=0.0, backend=backend)
    rare = _epistemic_rollout_plant(fire_prob=0.12, backend=backend)
    often = _epistemic_rollout_plant(fire_prob=1.0, backend=backend)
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
    m_np, step_np = _cusum_plant(backend="numpy", lsb=0.18, minutes=900)
    m_nb, step_nb = _cusum_plant(backend="numba", lsb=0.18, minutes=900)
    a, b = m_np.fusion, m_nb.fusion
    assert a is not None and b is not None
    for name in ("dist_cusum_pos", "dist_cusum_neg", "dist_bias", "dist_prob", "dist_scale"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
    assert float(np.max(a.dist_cusum_pos + a.dist_cusum_neg)) > 0.0
    assert float(np.max(np.abs(a.dist_bias))) > 0.0
    del step_np, step_nb


@pytest.mark.integration
@pytest.mark.parametrize("backend", _BACKENDS)
def test_pre_cusum_checkpoint_loads_with_zero_defaults(tmp_path: Path, backend: str) -> None:
    """The coupled v4 fixture defaults missing CUSUM and bias fields to zero."""
    _need(backend=backend)
    m, step = _cusum_plant(backend=backend, lsb=0.18, minutes=600)
    full = tmp_path / "full.npz"
    m.save(path=full)
    with np.load(file=full, allow_pickle=False) as z:
        new_keys = {"fus_dist_cusum_pos", "fus_dist_cusum_neg", "fus_dist_bias", "ens_issued_scale"}
        assert new_keys.issubset(set(z.files))
        old: dict[str, Any] = {k: z[k] for k in z.files if k not in new_keys}
        meta = json.loads(str(old["metadata"]))
        meta["format_version"] = 4
        old["metadata"] = np.array(json.dumps(meta))
    legacy = tmp_path / "legacy.npz"
    with legacy.open("wb") as fh:
        np.savez_compressed(file=fh, **old)
    restored = CoupledForecaster.load(path=legacy, backend=backend)
    fus = restored.fusion
    assert np.all(fus.dist_cusum_pos == 0.0)
    assert np.all(fus.dist_cusum_neg == 0.0)
    assert np.all(fus.dist_bias == 0.0)

    # Match the reference's missing history while preserving all other learned state.
    assert np.any(m.fusion.dist_bias != 0.0)
    m.fusion.dist_cusum_pos.fill(0.0)
    m.fusion.dist_cusum_neg.fill(0.0)
    m.fusion.dist_bias.fill(0.0)
    assert restored.predict(delta_t=30.0) == m.predict(delta_t=30.0)
    for t in range(600, 800):
        obs = step(t=t)
        restored.observe(timestamp=t, observations=obs)
        m.observe(timestamp=t, observations=obs)
        assert restored.disturbances() == m.disturbances()
        assert restored.predict(delta_t=30.0) == m.predict(delta_t=30.0)
    np.testing.assert_array_equal(fus.dist_cusum_pos, m.fusion.dist_cusum_pos)
    np.testing.assert_array_equal(fus.dist_cusum_neg, m.fusion.dist_cusum_neg)
    np.testing.assert_array_equal(fus.dist_bias, m.fusion.dist_bias)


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
        m.register(name=ch, kind=kind, role=role)

    def advance(
        t: int, a: bool, b: bool, x: float, y: float, base: float
    ) -> tuple[float, float, float]:
        s = a or b
        e = base + 3.0 * math.sin(2.0 * math.pi * t / 1440.0)
        target = x + (40.0 * a - 40.0 * b) if s else x
        y += (target - y) / 4.0 + float(rng.normal(loc=0.0, scale=0.02))
        x += 0.05 * s * (y - x) + 0.004 * (e - x) + float(rng.normal(loc=0.0, scale=0.005))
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
        e, x, y = advance(t=t, a=on, b=False, x=x, y=y, base=10.0)
        m.observe(
            timestamp=t,
            observations={"x": x, "y": y, "e": e, "a": float(on), "b": 0.0, "s": float(on)},
        )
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
        e, x, y = advance(t=t, a=False, b=on, x=x, y=y, base=40.0)
        if fault != 0.0 and fault_start is not None and k >= fault_start:
            x += fault
        m.observe(
            timestamp=t,
            observations={"x": x, "y": y, "e": e, "a": 0.0, "b": float(on), "s": float(on)},
        )
        ds = m.disturbances()
        dx, dy = ds["x"], ds["y"]
        assert dx is not None and dy is not None
        faulted = fault != 0.0 and fault_start is not None and k >= fault_start
        if faulted and dx.active and fault_detect is None:
            assert fault_start is not None
            fault_detect = k - fault_start
        freeze_x += disturbance_learning_weight(p=dx.probability) < 0.99
        freeze_y += disturbance_learning_weight(p=dy.probability) < 0.99
    engaged = m.rollout(hold={"e": 40.0, "a": 0.0, "b": 1.0, "s": 1.0}).at(t=30)["x"]
    idle = m.rollout(hold={"e": 40.0, "a": 0.0, "b": 0.0, "s": 0.0}).at(t=30)["x"]
    assert engaged is not None and idle is not None
    return freeze_x, freeze_y, engaged - idle, m, fault_detect


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("seed", [7, 8, 9])
def test_novel_control_regime_change_learns_instead_of_freezing(backend: str, seed: int) -> None:
    """While the active control direction's rate-head variance is still near its prior,
    the innovation it produces is model error, not disturbance onset evidence: the RLS head
    keeps learning and the novel control's (negative) effect is learned. The tolerance
    shrinks with that variance, so no tick window or posterior threshold is involved."""
    _need(backend=backend)
    freeze_x, freeze_y, effect, _, _ = _novel_control_regime_change(backend=backend, seed=seed)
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
    _need(backend=backend)
    _, _, _, _, delay = _novel_control_regime_change(
        backend=backend, seed=7, n2=600, fault=-0.1, fault_delay=300
    )
    assert delay is not None and delay <= 15, delay


def _parked_control_fault(backend: str, park: int, fault: float) -> tuple[int | None, int, float]:
    """State ``x`` driven by an exogenous ``e`` and a real control ``u`` that steps 0 -> 60
    once and then stays parked, so its level is collinear with the rate-head intercept. A
    ``fault``/tick drift on ``x`` starts after ``park`` parked ticks and lasts 180 ticks.
    Returns (detection delay, active ticks during the fault, CUSUM reference at onset)."""
    rng = np.random.default_rng(seed=5)
    m = CoupledForecaster(capacity=8, backend=backend)
    m.register(name="x", kind="real", role="state")
    m.register(name="e", kind="real", role="exogenous")
    m.register(name="u", kind="real", role="control")
    jx = m.registry["x"]
    x = 50.0
    fault_at = 30 + park
    first: int | None = None
    active = 0
    bias_at_onset = 0.0
    for t in range(fault_at + 180):
        e = 30.0 + 5.0 * math.sin(2.0 * math.pi * t / 1440.0)
        u = 0.0 if t < 30 else 60.0
        x += 0.01 * (e - x) + 0.002 * u + float(rng.normal(loc=0.0, scale=0.02))
        if t >= fault_at:
            x += fault
        m.observe(timestamp=t, observations={"x": round(x, 3), "e": round(e, 2), "u": u})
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
    _need(backend=backend)
    first, active, bias = _parked_control_fault(backend=backend, park=2000, fault=0.12)
    assert first is not None and first <= 5, first
    # 97 of the 180 fault ticks are flagged, exactly as with the novelty tolerance disabled:
    # the remainder is the persistent drift being absorbed as a regime change by design.
    assert active >= 90, active
    assert bias != 0.0


def _rare_control_with_fault(backend: str, seed: int, fault: float) -> tuple[int | None, float]:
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
        m.register(name=ch, kind=kind, role=role)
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
        x += 0.15 * on - 0.12 * r + 0.004 * (e - x) + float(rng.normal(loc=0.0, scale=0.005))
        if t0 <= t < t0 + 60:
            x += fault
        m.observe(
            timestamp=t, observations={"x": round(x, 3), "e": round(e, 3), "a": float(on), "r": r}
        )
        if t >= t0 and first is None:
            est = m.disturbances()["x"]
            assert est is not None
            if est.active:
                first = t - t0
    on_x = m.rollout(hold={"e": 10.0, "a": 0.0, "r": 1.0}).at(t=30.0)["x"]
    off_x = m.rollout(hold={"e": 10.0, "a": 0.0, "r": 0.0}).at(t=30.0)["x"]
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
    _need(backend=backend)
    first, eff_fault = _rare_control_with_fault(backend=backend, seed=seed, fault=-0.05)
    _, eff_clean = _rare_control_with_fault(backend=backend, seed=seed, fault=0.0)
    assert first is not None and first <= 12, first
    # With directional forgetting, P[r, r] does not inflate during idle stretches, so
    # freezing RLS at detection leaves eff_fault slightly less negative than the 60-tick
    # clean twin rather than overshooting it with absorbed negative fault drift.
    assert eff_clean - 0.07 <= eff_fault <= eff_clean + 0.15, (eff_fault, eff_clean)


class _Hypot(Protocol):
    def __call__(self, *, a: float, b: float) -> float: ...


def test_safe_hypot_matches_plain_form_and_survives_extremes() -> None:
    """Inside the safe range the helper is exactly ``sqrt(a*a + b*b)`` (so ordinary numerics
    are unchanged); outside it neither overflows nor underflows, and the Numba twin agrees
    bit-for-bit."""
    from echo._numeric import safe_hypot

    rng = np.random.default_rng(seed=11)
    for _ in range(2000):
        a, b = (
            float(v)
            for v in rng.normal(loc=0.0, scale=1.0, size=2)
            * 10.0 ** rng.integers(low=-100, high=100)
        )
        assert safe_hypot(a=a, b=b) == math.sqrt(a * a + b * b)
    assert safe_hypot(a=3e200, b=4e200) == pytest.approx(5e200, rel=1e-15)
    assert safe_hypot(a=3e-200, b=4e-200) == pytest.approx(5e-200, rel=1e-15)
    assert safe_hypot(a=0.0, b=0.0) == 0.0
    assert math.isinf(safe_hypot(a=math.inf, b=1.0))
    assert math.isnan(safe_hypot(a=math.nan, b=0.0))
    if HAS_NUMBA:
        nb_hypot = cast(
            _Hypot,
            acceleration._safe_hypot,  # pyright: ignore[reportPrivateUsage, reportUnknownMemberType]
        )

        vals = [0.0, 1e-320, 3e-200, 1.5, 7e149, 2e150, 3e200, 1.7e308, math.inf]
        for a in vals:
            for b in vals:
                for sa in (1.0, -1.0):
                    x, y = sa * a, b
                    assert float(nb_hypot(a=x, b=y)) == safe_hypot(a=x, b=y)


@pytest.mark.parametrize("backend", _BACKENDS)
def test_huge_magnitude_plant_keeps_finite_disturbance_posterior(backend: str) -> None:
    """Channels near 1e160 retain finite disturbance probabilities and forecasts."""
    _need(backend=backend)
    k = 1e160
    m, step = _cusum_plant(backend=backend, minutes=0)
    for t in range(400):
        obs = step(t=t)
        m.observe(
            timestamp=t, observations={n: (v * k if n != "kappa" else v) for n, v in obs.items()}
        )
        for est in m.disturbances().values():
            if est is not None:
                assert math.isfinite(est.probability)
    for horizon in (1, 30):
        for arm in ("coupled", "base"):
            forecast = m.predict(delta_t=horizon, arm=arm)
            for name in ("theta", "beta", "omega"):
                value = forecast[name]
                assert value is not None and math.isfinite(value), (arm, horizon, name, value)


@pytest.mark.integration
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
    m, _ = _cusum_plant(backend="numpy", lsb=0.18, minutes=200)
    good = tmp_path / "good.npz"
    m.save(path=good)
    with np.load(file=good, allow_pickle=False) as z:
        arrays: dict[str, Any] = {k: z[k] for k in z.files}
    tampered = arrays[f"fus_{name}"].copy()
    tampered[0] = bad
    arrays[f"fus_{name}"] = tampered
    path = tmp_path / "bad.npz"
    with path.open("wb") as fh:
        np.savez_compressed(file=fh, **arrays)
    with pytest.raises(ValueError, match=name):
        CoupledForecaster.load(path=path)
    CoupledForecaster.load(path=good)


def _run_sub_threshold_drift_scenario(
    backend: str,
) -> tuple[CoupledForecaster, int | None, int, float, float, float]:
    """Run a sub-2.2*sigma0 sustained drift episode followed by clean recovery.

    Returns ``(model, onset_tick, active_ticks, max_abs_bias_during_drift, peak_prob, rec_prob)``.
    """
    m = CoupledForecaster(capacity=8, backend=backend)
    m.register(name="x", kind="real", role="state")
    m.register(name="e", kind="real", role="exogenous")
    m.register(name="u", kind="binary", role="control")
    rng = np.random.default_rng(seed=911)
    x = 40.0
    for t in range(420):
        e = 40.0 + 1.0 * math.sin(2.0 * math.pi * t / 180.0)
        u = 1.0 if ((t // 20) % 2 == 0) else 0.0
        x += 0.01 * u + 0.008 * (e - x) + float(rng.normal(loc=0.0, scale=0.006))
        m.observe(timestamp=t, observations={"x": round(x, 4), "e": round(e, 3), "u": u})

    jx = m.registry["x"]
    d0 = m.disturbances()["x"]
    assert d0 is not None and not d0.active
    sigma_pre = d0.innovation_scale
    # Sub-2.2*sigma0 drift (~1.7*sigma0): below the single-tick 2.2*sigma0 HMM onset gate.
    drift = -1.7 * sigma_pre
    t = 420
    onset: int | None = None
    active_ticks = 0
    max_abs_bias = 0.0
    peak_prob = 0.0
    for k in range(50):
        e = 40.0 + 1.0 * math.sin(2.0 * math.pi * t / 180.0)
        u = 1.0 if ((t // 20) % 2 == 0) else 0.0
        x += 0.01 * u + 0.008 * (e - x) + drift + float(rng.normal(loc=0.0, scale=0.006))
        m.observe(timestamp=t, observations={"x": round(x, 4), "e": round(e, 3), "u": u})
        est = m.disturbances()["x"]
        assert est is not None
        peak_prob = max(peak_prob, est.probability)
        max_abs_bias = max(max_abs_bias, abs(float(m.fusion.dist_bias[jx])))
        if est.active:
            active_ticks += 1
            if onset is None:
                onset = k + 1
        t += 1

    # Recovery once drift stops
    for _ in range(35):
        e = 40.0 + 1.0 * math.sin(2.0 * math.pi * t / 180.0)
        u = 1.0 if ((t // 20) % 2 == 0) else 0.0
        x += 0.01 * u + 0.008 * (e - x) + float(rng.normal(loc=0.0, scale=0.006))
        m.observe(timestamp=t, observations={"x": round(x, 4), "e": round(e, 3), "u": u})
        t += 1
    d_rec = m.disturbances()["x"]
    assert d_rec is not None
    return m, onset, active_ticks, max_abs_bias, peak_prob, d_rec.probability


@pytest.mark.parametrize("backend", _BACKENDS)
def test_disturbance_sub_threshold_drift_no_bias_frog_boiling(backend: str) -> None:
    """A sustained sub-2.2*sigma0 drift (~1.7*sigma0) must not be absorbed by dist_bias:
    CUSUM triggers active=True, gates RLS, and clears cleanly once the drift stops."""
    _need(backend=backend)
    m, onset, active_ticks, max_abs_bias, peak_prob, rec_prob = _run_sub_threshold_drift_scenario(
        backend=backend
    )
    jx = m.registry["x"]
    assert onset is not None and onset <= 30, onset
    assert active_ticks >= 20, active_ticks
    assert peak_prob >= 0.85, peak_prob
    assert disturbance_learning_weight(p=peak_prob) == 0.0
    # Bias reference must stay bounded while CUSUM builds rather than frog-boiling the drift.
    assert max_abs_bias < 0.5 * float(m.fusion.dist_scale[jx]), max_abs_bias
    assert rec_prob < 0.15, rec_prob


def test_disturbance_sub_threshold_drift_numpy_numba_parity() -> None:
    """Sub-threshold drift detection and bias-freeze gating match bit-exactly across backends."""
    _need(backend="numba")
    m_np, onset_np, act_np, _, _, _ = _run_sub_threshold_drift_scenario(backend="numpy")
    m_nb, onset_nb, act_nb, _, _, _ = _run_sub_threshold_drift_scenario(backend="numba")
    assert onset_np == onset_nb
    assert act_np == act_nb
    for field in (
        "dist_prob",
        "dist_bias",
        "dist_cusum_pos",
        "dist_cusum_neg",
        "dist_scale",
        "rate_weights",
        "eq_weights",
    ):
        np.testing.assert_array_equal(getattr(m_np.fusion, field), getattr(m_nb.fusion, field))


def _run_stuck_flatline_scenario(
    backend: str,
) -> tuple[CoupledForecaster, int, float, float, float, int, int]:
    """Train a strongly coupled 3-state plant, then test:
    1. Quiet quantized flatline while peers are steady -> 0 false alarms.
    2. Stuck flatline while peers and equilibrium move decisively -> active=True,
       RLS weights frozen once gated, and clean recovery on unfreeze.

    Returns ``(model, quiet_fa, frozen_rw_drift, frozen_ew_drift, rec_prob, active_ticks,
    gated_ticks)``.
    """
    m = CoupledForecaster(capacity=8, backend=backend)
    for name, role in (("s0", "state"), ("s1", "state"), ("s2", "state"), ("e", "exogenous")):
        m.register(name=name, kind="real", role=role)
    rng = np.random.default_rng(seed=922)
    s0 = s1 = s2 = 50.0
    t = 0
    for _ in range(520):
        e = 50.0 + 6.0 * math.sin(2.0 * math.pi * t / 180.0)
        s0 += 0.12 * (e - s0) + float(rng.normal(loc=0.0, scale=0.02))
        s1 += 0.12 * (e - s1) + float(rng.normal(loc=0.0, scale=0.02))
        s2 += 0.12 * (e - s2) + float(rng.normal(loc=0.0, scale=0.02))
        m.observe(
            timestamp=t,
            observations={
                "s0": round(s0, 3),
                "s1": round(s1, 3),
                "s2": round(s2, 3),
                "e": round(e, 3),
            },
        )
        t += 1

    # Part A: Quiet flat quantized sensor while peers stay near the same steady level -> 0% FA
    quiet_level = round(s0 / 0.2) * 0.2
    quiet_fa = 0
    for _ in range(35):
        e = quiet_level
        s1 += 0.12 * (e - s1)
        s2 += 0.12 * (e - s2)
        m.observe(
            timestamp=t,
            observations={"s0": quiet_level, "s1": round(s1, 3), "s2": round(s2, 3), "e": e},
        )
        est = m.disturbances()["s0"]
        if est is not None and est.active:
            quiet_fa += 1
        t += 1

    # Part B: Freeze s0 identically while peers/equilibrium move decisively away
    j0 = m.registry["s0"]
    stuck_val = quiet_level
    active_ticks = 0
    gated_ticks = 0
    frozen_rw: np.ndarray | None = None
    frozen_ew: np.ndarray | None = None
    frozen_rw_drift = 0.0
    frozen_ew_drift = 0.0
    for k in range(70):
        e = quiet_level + 0.14 * (k + 1)
        s1 += 0.12 * (e - s1) + float(rng.normal(loc=0.0, scale=0.02))
        s2 += 0.12 * (e - s2) + float(rng.normal(loc=0.0, scale=0.02))
        m.observe(
            timestamp=t,
            observations={
                "s0": stuck_val,
                "s1": round(s1, 3),
                "s2": round(s2, 3),
                "e": round(e, 3),
            },
        )
        est = m.disturbances()["s0"]
        assert est is not None
        if est.active:
            active_ticks += 1
        if est.probability >= 0.85:
            gated_ticks += 1
            if frozen_rw is None:
                frozen_rw = m.fusion.rate_weights[j0].copy()
                frozen_ew = m.fusion.eq_weights[j0].copy()
            else:
                assert frozen_ew is not None
                frozen_rw_drift = max(
                    frozen_rw_drift,
                    float(np.max(np.abs(m.fusion.rate_weights[j0] - frozen_rw))),
                )
                frozen_ew_drift = max(
                    frozen_ew_drift,
                    float(np.max(np.abs(m.fusion.eq_weights[j0] - frozen_ew))),
                )
        t += 1

    assert frozen_rw is not None and frozen_ew is not None
    assert gated_ticks >= 10, gated_ticks

    # Part C: Unfreeze s0 and resume normal coupled evolution -> clean recovery
    s0 = s1
    for _ in range(35):
        e = quiet_level + 0.14 * 70
        s0 += 0.12 * (e - s0) + float(rng.normal(loc=0.0, scale=0.02))
        s1 += 0.12 * (e - s1) + float(rng.normal(loc=0.0, scale=0.02))
        s2 += 0.12 * (e - s2) + float(rng.normal(loc=0.0, scale=0.02))
        m.observe(
            timestamp=t,
            observations={
                "s0": round(s0, 3),
                "s1": round(s1, 3),
                "s2": round(s2, 3),
                "e": round(e, 3),
            },
        )
        t += 1

    d_rec = m.disturbances()["s0"]
    assert d_rec is not None
    return (
        m,
        quiet_fa,
        frozen_rw_drift,
        frozen_ew_drift,
        d_rec.probability,
        active_ticks,
        gated_ticks,
    )


@pytest.mark.parametrize("backend", _BACKENDS)
def test_disturbance_native_stuck_flatline_gating_and_recovery(backend: str) -> None:
    """Default CoupledForecaster detects a frozen sensor disagreeing with coupled peers,
    freezes rate/eq weights while gated, recovers once unfrozen, and stays at 0% FA when
    a flat quantized sensor sits quietly alongside steady peers."""
    _need(backend=backend)
    _, quiet_fa, rw_drift, ew_drift, rec_prob, active_ticks, gated_ticks = (
        _run_stuck_flatline_scenario(backend=backend)
    )
    assert quiet_fa == 0, quiet_fa
    assert active_ticks >= 40, active_ticks
    assert gated_ticks >= 10, gated_ticks
    assert rw_drift == 0.0, rw_drift
    assert ew_drift == 0.0, ew_drift
    assert rec_prob < 0.15, rec_prob


def test_disturbance_native_stuck_flatline_numpy_numba_parity() -> None:
    """Native stuck-flatline detection and recovery match bit-exactly across backends."""
    _need(backend="numba")
    m_np, qfa_np, rw_np, ew_np, _, act_np, gated_np = _run_stuck_flatline_scenario(backend="numpy")
    m_nb, qfa_nb, rw_nb, ew_nb, _, act_nb, gated_nb = _run_stuck_flatline_scenario(backend="numba")
    assert qfa_np == qfa_nb == 0
    assert act_np == act_nb
    assert gated_np == gated_nb >= 10
    assert rw_np == rw_nb == 0.0
    assert ew_np == ew_nb == 0.0
    for field in (
        "dist_prob",
        "dist_bias",
        "dist_cusum_pos",
        "dist_cusum_neg",
        "dist_scale",
        "rate_weights",
        "eq_weights",
    ):
        np.testing.assert_array_equal(getattr(m_np.fusion, field), getattr(m_nb.fusion, field))


def _run_huge_rate_weight_ctrl_floor_scenario(backend: str) -> CoupledForecaster:
    """Warm a controlled state at sc_j = 1e153 (<= LEARNING_LIMIT, so dist_unit == 1.0)
    and inject huge opposite-sign collinear control rate_weights (+/-1e160) to verify
    ctrl_scale_floor stays finite and never poisons dist_prob with NaN."""
    m = CoupledForecaster(capacity=4, backend=backend)
    m.register(name="x", kind="real", role="state")
    m.register(name="u", kind="binary", role="control")
    rng = np.random.default_rng(seed=933)
    scale_target = 1e153
    x = 2e154
    for t in range(180):
        u = float((t // 15) % 2)
        noise = float(rng.normal(loc=0.0, scale=0.002)) * scale_target
        x += (0.04 if u else -0.02) * scale_target + noise
        m.observe(timestamp=t, observations={"x": x, "u": u})

    jx = m.registry["x"]
    ju = m.registry["u"]
    d = len(m.base.binary)
    # Force exact sc_j = 1e153 (dist_unit == 1.0, dist_sc == 1e153) and huge +/-1e160 weights
    m.base.state.scale[jx] = scale_target
    m.fusion.rate_weights[jx, 1 + ju] = 1e160
    m.fusion.rate_weights[jx, 1 + d + ju] = -1e160
    for t in range(180, 210):
        u = float((t // 10) % 2)
        x += (0.04 if u else -0.02) * scale_target
        m.observe(timestamp=t, observations={"x": x, "u": u}, learn=False)
        est = m.disturbances()["x"]
        assert est is not None
        assert math.isfinite(est.probability) and 0.0 <= est.probability <= 1.0
        assert math.isfinite(est.drift)
        assert math.isfinite(est.innovation_scale)
    return m


@pytest.mark.parametrize("backend", _BACKENDS)
def test_disturbance_huge_ctrl_rate_weights_keeps_finite_posterior(backend: str) -> None:
    """Huge control rate_weights (1e160) with sc_j = 1e153 must not overflow ctrl_scale_floor
    or poison dist_prob with NaN."""
    _need(backend=backend)
    m = _run_huge_rate_weight_ctrl_floor_scenario(backend=backend)
    jx = m.registry["x"]
    assert math.isfinite(float(m.fusion.dist_prob[jx]))
    assert math.isfinite(float(m.fusion.dist_scale[jx]))
    assert math.isfinite(float(m.fusion.dist_drift[jx]))
    assert math.isfinite(float(m.fusion.dist_bias[jx]))


def test_disturbance_huge_ctrl_rate_weights_numpy_numba_parity() -> None:
    """Capped ctrl_scale_floor under huge rate_weights matches bit-exactly across backends."""
    _need(backend="numba")
    m_np = _run_huge_rate_weight_ctrl_floor_scenario(backend="numpy")
    m_nb = _run_huge_rate_weight_ctrl_floor_scenario(backend="numba")
    for field in (
        "dist_prob",
        "dist_bias",
        "dist_cusum_pos",
        "dist_cusum_neg",
        "dist_scale",
        "dist_drift",
    ):
        np.testing.assert_array_equal(getattr(m_np.fusion, field), getattr(m_nb.fusion, field))


def _run_extreme_scale_flat_disagree_scenario(
    backend: str,
) -> tuple[CoupledForecaster, int, int]:
    """Train coupled channels spanning opposite-sign [-1e308, +1e308] (where high - low
    overflows to +inf and scale ~ 1e306..1e307), zero s0's rate head so innovation CUSUM
    cannot fire on its own, then freeze s0 near -9e307 while peers ramp to +1e308
    (where abs(vf - z_eq) also overflows to +inf).

    Returns ``(model, active_ticks, gated_ticks)``.
    """
    m = CoupledForecaster(capacity=6, backend=backend)
    for name, role in (("s0", "state"), ("s1", "state"), ("s2", "state"), ("e", "exogenous")):
        m.register(name=name, kind="real", role=role)
    amp = 1.0e308
    s0 = s1 = s2 = 0.0
    t = 0
    for _ in range(420):
        e = amp * math.sin(2.0 * math.pi * t / 180.0)
        s0 = 0.75 * s0 + 0.25 * e
        s1 = 0.75 * s1 + 0.25 * e
        s2 = 0.75 * s2 + 0.25 * e
        m.observe(timestamp=t, observations={"s0": s0, "s1": s1, "s2": s2, "e": e})
        t += 1

    # Settle smoothly near -0.92e308 so freezing s0 introduces no discontinuity
    for _ in range(75):
        e = 0.85 * s0 + 0.15 * (-1.0e308)
        s0 = 0.75 * s0 + 0.25 * e
        s1 = 0.75 * s1 + 0.25 * e
        s2 = 0.75 * s2 + 0.25 * e
        m.observe(timestamp=t, observations={"s0": s0, "s1": s1, "s2": s2, "e": e})
        t += 1

    j0 = m.registry["s0"]
    # Confirm opposite-sign extremes overflow physical high - low and abs(stuck_val - amp)
    stuck_val = s0
    assert stuck_val < -0.85e308
    assert math.isfinite(float(m.base.state.low[j0])) and float(m.base.state.low[j0]) < -0.9e308
    assert math.isfinite(float(m.base.state.high[j0])) and float(m.base.state.high[j0]) > 0.9e308
    assert math.isinf(float(m.base.state.high[j0]) - float(m.base.state.low[j0]))
    assert math.isinf(abs(stuck_val - amp))

    # Hold stuck_val for a full ring window while peers sit near stuck_val
    for _ in range(20):
        e = stuck_val
        s1 = 0.75 * s1 + 0.25 * e
        s2 = 0.75 * s2 + 0.25 * e
        m.observe(timestamp=t, observations={"s0": stuck_val, "s1": s1, "s2": s2, "e": e})
        t += 1

    # Zero s0's rate head & reset disturbance state so only flat_disagree can trigger alarm
    m.fusion.rate_weights[j0, :] = 0.0
    m.fusion.dist_prob[j0] = 0.0
    m.fusion.dist_cusum_pos[j0] = 0.0
    m.fusion.dist_cusum_neg[j0] = 0.0

    active_ticks = 0
    gated_ticks = 0
    for k in range(60):
        e = min(amp, stuck_val + (k + 1) * 3.5e306)
        s1 = 0.75 * s1 + 0.25 * e
        s2 = 0.75 * s2 + 0.25 * e
        m.observe(
            timestamp=t,
            observations={"s0": stuck_val, "s1": s1, "s2": s2, "e": e},
            learn=False,
        )
        est = m.disturbances()["s0"]
        assert est is not None
        assert math.isfinite(est.probability) and 0.0 <= est.probability <= 1.0
        assert math.isfinite(est.drift)
        assert math.isfinite(est.innovation_scale)
        if est.active:
            active_ticks += 1
        if est.probability >= 0.85:
            gated_ticks += 1
        t += 1
    return m, active_ticks, gated_ticks


@pytest.mark.parametrize("backend", _BACKENDS)
def test_disturbance_extreme_scale_flat_disagree_detects_without_overflow(backend: str) -> None:
    """Channel-normalized flat_disagree detects a stuck sensor on ~1e307 / opposite-sign
    [-1e308, +1e308] channels where physical span_j overflows to +inf."""
    _need(backend=backend)
    m, active_ticks, gated_ticks = _run_extreme_scale_flat_disagree_scenario(backend=backend)
    j0 = m.registry["s0"]
    assert active_ticks >= 20, active_ticks
    assert gated_ticks >= 10, gated_ticks
    assert math.isfinite(float(m.fusion.dist_prob[j0]))
    assert math.isfinite(float(m.fusion.dist_scale[j0]))
    assert math.isfinite(float(m.fusion.dist_drift[j0]))
    assert math.isfinite(float(m.fusion.dist_bias[j0]))


def test_disturbance_extreme_scale_flat_disagree_numpy_numba_parity() -> None:
    """Extreme-scale flat_disagree detection matches bit-exactly across backends."""
    _need(backend="numba")
    m_np, act_np, gated_np = _run_extreme_scale_flat_disagree_scenario(backend="numpy")
    m_nb, act_nb, gated_nb = _run_extreme_scale_flat_disagree_scenario(backend="numba")
    assert act_np == act_nb >= 20
    assert gated_np == gated_nb >= 10
    for field in (
        "dist_prob",
        "dist_bias",
        "dist_cusum_pos",
        "dist_cusum_neg",
        "dist_scale",
        "dist_drift",
        "rate_weights",
        "eq_weights",
    ):
        np.testing.assert_array_equal(getattr(m_np.fusion, field), getattr(m_nb.fusion, field))


def _run_expanding_exogenous_range_scenario(
    backend: str,
) -> tuple[CoupledForecaster, int, float, float]:
    m = CoupledForecaster(capacity=4, backend=backend)
    m.register(name="s", kind="real", role="state")
    m.register(name="u", kind="binary", role="control")
    m.register(name="e", kind="real", role="exogenous")

    s = 50.0
    t = 0
    # Warm up with e pinned at 0.0 so its base scale freezes at the minimum floor (0.1).
    for _ in range(360):
        u = 1.0 if (t % 30) < 6 else 0.0
        s = s - 0.04 * (s - 48.0) + 0.25 * u
        m.observe(timestamp=t, observations={"s": s, "u": u, "e": 0.0})
        t += 1

    # First rapid ramp from 0 -> 400 expands e's dynamic range while coupling is unlearned.
    frozen_during_ramp = 0
    for k in range(1, 61):
        e = 400.0 * (k / 60.0) ** 2.5
        s = s - 0.04 * (s - 48.0) + 0.0007 * e
        m.observe(timestamp=t, observations={"s": s, "u": 0.0, "e": e})
        est = m.disturbances()["s"]
        assert est is not None
        if est.probability >= 0.85:
            frozen_during_ramp += 1
        t += 1

    # Plateau and return followed by a second ramp so RLS consolidates exogenous coupling.
    for _ in range(60):
        s = s - 0.04 * (s - 48.0) + 0.0007 * 400.0
        m.observe(timestamp=t, observations={"s": s, "u": 0.0, "e": 400.0})
        t += 1
    for _ in range(60):
        s = s - 0.04 * (s - 48.0)
        m.observe(timestamp=t, observations={"s": s, "u": 0.0, "e": 0.0})
        t += 1
    for k in range(1, 61):
        e = 400.0 * (k / 60.0) ** 2.5
        s = s - 0.04 * (s - 48.0) + 0.0007 * e
        m.observe(timestamp=t, observations={"s": s, "u": 0.0, "e": e})
        t += 1

    v_zero = m.rollout(hold={"u": 0.0, "e": 0.0}).at(t=30.0)["s"]
    v_high = m.rollout(hold={"u": 0.0, "e": 400.0}).at(t=30.0)["s"]
    assert v_zero is not None and v_high is not None
    pred_zero = float(v_zero)
    pred_high = float(v_high)
    return m, frozen_during_ramp, pred_zero, pred_high


@pytest.mark.parametrize("backend", _BACKENDS)
def test_disturbance_expanding_exogenous_range_no_false_rls_freeze(backend: str) -> None:
    """A zero-initialized exogenous channel expanding its dynamic range during warmup must not
    trigger a false CUSUM disturbance freeze on a coupled state channel, and must learn positive
    coupling cleanly."""
    _need(backend=backend)
    m, frozen_during_ramp, pred_zero, pred_high = _run_expanding_exogenous_range_scenario(
        backend=backend
    )
    js = m.registry["s"]
    je = m.registry["e"]
    assert frozen_during_ramp == 0, frozen_during_ramp
    assert float(m.fusion.rate_weights[js, je]) > 0.0
    assert pred_high > pred_zero + 1.0, (pred_zero, pred_high)


def test_disturbance_expanding_exogenous_range_numpy_numba_parity() -> None:
    """Expanding exogenous range innovation handling matches bit-exactly across numpy and numba."""
    _need(backend="numba")
    m_np, fr_np, pz_np, ph_np = _run_expanding_exogenous_range_scenario(backend="numpy")
    m_nb, fr_nb, pz_nb, ph_nb = _run_expanding_exogenous_range_scenario(backend="numba")
    assert fr_np == fr_nb == 0
    assert pz_np == pz_nb
    assert ph_np == ph_nb
    for field in (
        "dist_prob",
        "dist_bias",
        "dist_cusum_pos",
        "dist_cusum_neg",
        "dist_scale",
        "dist_drift",
        "rate_weights",
        "eq_weights",
    ):
        np.testing.assert_array_equal(getattr(m_np.fusion, field), getattr(m_nb.fusion, field))


def _run_binary_control_always_on_first_off_scenario(
    *, backend: str, n_gate: int = 1, n_close: int = 1
) -> tuple[CoupledForecaster, float, int]:
    m = CoupledForecaster(capacity=n_gate + 4, backend=backend)
    m.register(name="s", kind="real", role="state")
    m.register(name="u_main", kind="binary", role="control")
    for idx in range(n_gate):
        m.register(name=f"u_gate_{idx}", kind="binary", role="control")

    s = 50.0
    t = 0
    # Warmup: u_main cycles while all u_gate_* controls stay pinned at 1.0 (collinear w/ intercept).
    for _ in range(400):
        u_main = 1.0 if (t % 24) < 8 else 0.0
        s = s - 0.03 * (s - 48.0) + 0.30 * u_main
        obs = {"s": round(s, 3), "u_main": u_main}
        for idx in range(n_gate):
            obs[f"u_gate_{idx}"] = 1.0
        m.observe(timestamp=t, observations=obs)
        t += 1

    # Drop u_gate_0..u_gate_{n_close-1} to 0.0 for the first time continuously past BIN_LAG_HI.
    max_prob = 0.0
    frozen_ticks = 0
    for k in range(40):
        u_main = 1.0 if (k % 16) < 12 else 0.0
        s = s - 0.03 * (s - 48.0)
        obs = {"s": round(s, 3), "u_main": u_main}
        for idx in range(n_gate):
            obs[f"u_gate_{idx}"] = 0.0 if idx < n_close else 1.0
        m.observe(timestamp=t, observations=obs)
        est = m.disturbances()["s"]
        assert est is not None
        if est.probability > max_prob:
            max_prob = est.probability
        if est.probability >= 0.85:
            frozen_ticks += 1
        t += 1
    return m, max_prob, frozen_ticks


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize(("n_gate", "n_close"), [(1, 1), (5, 3)])
def test_disturbance_binary_control_always_on_first_off_no_false_freeze(
    backend: str, n_gate: int, n_close: int
) -> None:
    """Binary control(s) pinned at 1.0 during warmup dropping to 0.0 for the first time must
    widen innovation tolerance while learning the unseen 0 state instead of tripping CUSUM and
    freezing RLS."""
    _need(backend=backend)
    _m, max_prob, frozen_ticks = _run_binary_control_always_on_first_off_scenario(
        backend=backend, n_gate=n_gate, n_close=n_close
    )
    assert frozen_ticks == 0, (max_prob, frozen_ticks)
    assert max_prob < 0.50, max_prob


def test_disturbance_binary_control_always_on_first_off_numpy_numba_parity() -> None:
    """Inactive binary-control novelty handling matches bit-exactly across numpy and numba."""
    _need(backend="numba")
    m_np, mp_np, fr_np = _run_binary_control_always_on_first_off_scenario(
        backend="numpy", n_gate=5, n_close=3
    )
    m_nb, mp_nb, fr_nb = _run_binary_control_always_on_first_off_scenario(
        backend="numba", n_gate=5, n_close=3
    )
    assert fr_np == fr_nb == 0
    assert mp_np == mp_nb < 0.50
    for field in (
        "dist_prob",
        "dist_bias",
        "dist_cusum_pos",
        "dist_cusum_neg",
        "dist_scale",
        "dist_drift",
        "rate_weights",
        "eq_weights",
    ):
        np.testing.assert_array_equal(getattr(m_np.fusion, field), getattr(m_nb.fusion, field))


def _run_bang_bang_and_mode_shift_scenario(
    backend: str,
) -> tuple[CoupledForecaster, int, int, float, int]:
    """Run a periodically switching bang-bang loop with quiet dwells, followed by an
    operating-mode shift and a genuine sustained unidirectional disturbance."""
    m = CoupledForecaster(capacity=6, backend=backend)
    m.register(name="flow", kind="real", role="state")
    m.register(name="temp", kind="real", role="state")
    m.register(name="pump", kind="binary", role="control")
    rng = np.random.default_rng(seed=2026)

    flow = 100.0
    temp = 50.0
    t = 0
    # Phase 1: Warmup with periodic bang-bang switching + flat quiet dwells + switching jitter.
    for _ in range(420):
        pump = 1.0 if (t % 30) < 12 else 0.0
        if pump > 0.5:
            # Oscillatory/chattering flow while pump is active
            chatter = 18.0 if (t % 2 == 0) else -18.0
            flow = 150.0 + chatter + float(rng.normal(0.0, 1.5))
        else:
            # Flat resting dwell while pump is off
            flow = 100.0
        temp += 0.05 * pump - 0.02 * (temp - 48.0) + float(rng.normal(0.0, 0.01))
        m.observe(timestamp=t, observations={"flow": flow, "temp": round(temp, 3), "pump": pump})
        t += 1

    # Phase 2: Continued healthy bang-bang switching + quiet dwells (should not stay locked on).
    chatter_active = 0
    for _ in range(240):
        pump = 1.0 if (t % 30) < 12 else 0.0
        if pump > 0.5:
            chatter = 18.0 if (t % 2 == 0) else -18.0
            flow = 150.0 + chatter + float(rng.normal(0.0, 1.5))
        else:
            flow = 100.0
        temp += 0.05 * pump - 0.02 * (temp - 48.0) + float(rng.normal(0.0, 0.01))
        m.observe(timestamp=t, observations={"flow": flow, "temp": round(temp, 3), "pump": pump})
        d_f = m.disturbances()["flow"]
        if d_f is not None and d_f.active:
            chatter_active += 1
        t += 1

    # Phase 3: Sustained operating-mode shift to a higher resting/active band, then settle.
    for _ in range(180):
        pump = 1.0 if (t % 30) < 12 else 0.0
        if pump > 0.5:
            chatter = 22.0 if (t % 2 == 0) else -22.0
            flow = 185.0 + chatter + float(rng.normal(0.0, 1.5))
        else:
            flow = 135.0
        temp += 0.05 * pump - 0.02 * (temp - 52.0) + float(rng.normal(0.0, 0.01))
        m.observe(timestamp=t, observations={"flow": flow, "temp": round(temp, 3), "pump": pump})
        t += 1
    d_post_shift = m.disturbances()["flow"]
    assert d_post_shift is not None
    post_shift_prob = d_post_shift.probability

    # Phase 4: Genuine sustained unidirectional disturbance on temp (-0.15/tick for 30 ticks).
    sustained_active = 0
    for _ in range(30):
        pump = 1.0 if (t % 30) < 12 else 0.0
        flow = (185.0 + (22.0 if t % 2 == 0 else -22.0)) if pump > 0.5 else 135.0
        temp += 0.05 * pump - 0.02 * (temp - 52.0) - 0.15 + float(rng.normal(0.0, 0.01))
        m.observe(timestamp=t, observations={"flow": flow, "temp": round(temp, 3), "pump": pump})
        d_t = m.disturbances()["temp"]
        if d_t is not None and d_t.active:
            sustained_active += 1
        t += 1
    return m, chatter_active, 240, post_shift_prob, sustained_active


@pytest.mark.parametrize("backend", _BACKENDS)
def test_disturbance_bang_bang_switching_loop_and_mode_shift_recovery(backend: str) -> None:
    """Opposing-sign oscillations on bang-bang switching loops must not lock disturbance active,
    quiet dwells must preserve calibrated scale, and genuine unidirectional drift stays caught."""
    _need(backend=backend)
    _, chatter_active, total_chatter, post_shift_prob, sustained_active = (
        _run_bang_bang_and_mode_shift_scenario(backend=backend)
    )
    # Bang-bang chatter stays calm rather than locking active continuously.
    assert chatter_active < 0.25 * total_chatter, (chatter_active, total_chatter)
    # After settling into the shifted operating mode, disturbance posterior recovers.
    assert post_shift_prob < 0.50, post_shift_prob
    # Genuine sustained unidirectional disturbance is still rapidly detected and held active.
    assert sustained_active >= 20, sustained_active


def test_disturbance_bang_bang_switching_numpy_numba_parity() -> None:
    """Bang-bang switching reversal handling and quiet-flat scale preservation match bit-exactly."""
    _need(backend="numba")
    m_np, ca_np, _, ps_np, sa_np = _run_bang_bang_and_mode_shift_scenario(backend="numpy")
    m_nb, ca_nb, _, ps_nb, sa_nb = _run_bang_bang_and_mode_shift_scenario(backend="numba")
    assert ca_np == ca_nb
    assert sa_np == sa_nb
    assert ps_np == ps_nb
    for field in (
        "dist_prob",
        "dist_bias",
        "dist_cusum_pos",
        "dist_cusum_neg",
        "dist_scale",
        "dist_drift",
        "rate_weights",
        "eq_weights",
    ):
        np.testing.assert_array_equal(getattr(m_np.fusion, field), getattr(m_nb.fusion, field))
