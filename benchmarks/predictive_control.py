"""Predictive control and disturbance-protection benchmark suite for ECHO.

Evaluates two core control-loop capabilities head-to-head:

1. Closed-loop multi-zone coupled predictive control (``d = 12`` channels):
   Compares ECHO's native receding-horizon optimizer (``CoupledForecaster.plan``)
   against a reactive deadband bang-bang controller on a coupled 5-zone system
   with shared auxiliary drive, exogenous disturbance, actuator inertia/lag,
   minimum dwell/cooldown limits, switching cost, and hard state bounds.
   Reports tracking MAE, actuator switch count, overshoot, hard-bound
   violations, and median/p90 ``plan()`` latency (ms/tick).

2. Sustained unmodeled disturbance protection (normal learning vs resetting
   the disturbance detector before each update):
   Injects a sustained unmodeled drift event into a trained coupled system,
   then measures RLS rate-weight drift (``||W_post - W_pre||_2``), active
   disturbance forecast MAE, and post-disturbance open-loop rollout MAE.
   Both rollouts exclude estimated drift so the scores compare learned dynamics.

Usage:
    uv run python -m benchmarks.predictive_control
    uv run python -m benchmarks.predictive_control --out benchmarks/.cache/predictive_control.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Mapping
from pathlib import Path
from typing import TypedDict

import numpy as np
import numpy.typing as npt

from echo import ActuatorHistory, ControlSpec, CoupledForecaster, StateObjective

_ZONE_COUNT = 5
_PLANT_CHANNELS = 2 * _ZONE_COUNT + 2  # State and actuator per zone, plus auxiliary and exogenous.
_PLAN_HORIZON = 25
_HARD_BOUND_TOLERANCE = 1e-9
_DISTURBANCE_MODELS = 2  # Matched learners with and without gating.
_DISTURBANCE_PROBE_STEP = 20
_DISTURBANCE_HORIZON = 15
_RECOVERY_STEPS = 20
_WEIGHT_NORM_FLOOR = 1e-9


class _Tracking(TypedDict):
    tracking_mae: float
    mean_overshoot: float
    max_overshoot: float
    switches: int
    hard_bound_violations: int
    hard_bound_violation_sum: float


class _PlanTracking(_Tracking):
    latency_median_ms: float
    latency_p90_ms: float


class _ClosedLoop(TypedDict):
    backend: str
    channels: int
    eval_steps: int
    echo_plan: _PlanTracking
    reactive_bang_bang: _Tracking


class _DisturbanceProtection(TypedDict):
    backend: str
    weight_drift_l2_with_gating: float
    weight_drift_l2_without_gating: float
    weight_drift_rel_with_gating: float
    weight_drift_rel_without_gating: float
    during_disturbance_mae_with_gating: float
    during_disturbance_mae_without_gating: float
    post_disturbance_rollout_mae_with_gating: float
    post_disturbance_rollout_mae_without_gating: float


def _step_coupled_plant(
    z: npt.NDArray[np.float64],
    u: npt.NDArray[np.float64],
    u_lag_buf: npt.NDArray[np.float64],
    exo: float,
    rng: np.random.Generator,
    extra_drift: npt.NDArray[np.float64] | None = None,
) -> tuple[npt.NDArray[np.float64], float]:
    """Domain-agnostic coupled 5-zone dynamical plant with actuator lag and shared bus."""
    n_z = len(z)
    u_aux = 1.0 if float(np.sum(u)) > 0.5 else 0.0
    # Blend immediate and lagged actuator effect (models physical thermal/fluid inertia)
    u_eff = 0.45 * u + 0.55 * np.mean(u_lag_buf, axis=0)
    nz = z.copy()
    for i in range(n_z):
        left = z[(i - 1) % n_z]
        right = z[(i + 1) % n_z]
        drive = 0.28 * float(u_eff[i]) + 0.04 * u_aux
        coupling = 0.018 * (left - z[i]) + 0.018 * (right - z[i])
        env = 0.016 * (exo - z[i])
        dist = float(extra_drift[i]) if extra_drift is not None else 0.0
        nz[i] = z[i] + drive + coupling + env + dist + float(rng.normal(loc=0.0, scale=0.008))
    return nz, u_aux


def _train_12ch_plant(
    train_steps: int,
    seed: int = 2026,
) -> tuple[
    CoupledForecaster,
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    int,
]:
    """Train a 12-channel (5 states, 5 controls, 1 derived aux control, 1 exogenous) model."""
    m = CoupledForecaster(capacity=_PLANT_CHANNELS)
    for i in range(_ZONE_COUNT):
        m.register(name=f"z{i}", kind="real", role="state")
    for i in range(_ZONE_COUNT):
        m.register(name=f"u{i}", kind="binary", role="control")
    m.register(name="u_aux", kind="binary", role="control")
    m.register(name="exo", kind="real", role="exogenous")

    rng = np.random.default_rng(seed)
    z = np.full(shape=_ZONE_COUNT, fill_value=20.0, dtype=np.float64)
    u = np.zeros(shape=_ZONE_COUNT, dtype=np.float64)
    u_lag_buf = np.zeros((6, _ZONE_COUNT), dtype=np.float64)

    for t in range(train_steps):
        exo = 12.0 + 5.0 * math.sin(2.0 * math.pi * t / 240.0)
        if t >= train_steps - 6:
            u[:] = 0.0
        else:
            for i in range(_ZONE_COUNT):
                period_i = 18 + 5 * i
                u[i] = 1.0 if ((t + 4 * i) % period_i) < (period_i // 2) else 0.0
        z, u_aux = _step_coupled_plant(z=z, u=u, u_lag_buf=u_lag_buf, exo=exo, rng=rng)
        u_lag_buf = np.roll(u_lag_buf, shift=1, axis=0)
        u_lag_buf[0] = u
        obs: dict[str, float | None] = {"exo": round(exo, ndigits=4), "u_aux": u_aux}
        for i in range(_ZONE_COUNT):
            obs[f"z{i}"] = round(float(z[i]), ndigits=4)
            obs[f"u{i}"] = float(u[i])
        m.observe(timestamp=t, observations=obs)

    return m, z, u, u_lag_buf, train_steps


def run_closed_loop_control_eval(
    train_steps: int = 420,
    eval_steps: int = 120,
) -> _ClosedLoop:
    """Experiment 1: Closed-loop multi-zone predictive control (ECHO plan() vs bang-bang)."""
    m_mpc, z_init, u_init, lag_init, t0 = _train_12ch_plant(train_steps=train_steps, seed=2026)

    # Scheduled target ramps per zone and shared upper hard bound
    def _targets_at(step: int) -> npt.NDArray[np.float64]:
        base = np.array([21.5, 22.0, 21.0, 22.5, 21.5], dtype=np.float64)
        if 30 <= step < 80:
            base += np.array([1.2, 0.8, 1.5, 0.6, 1.0], dtype=np.float64)
        elif step >= 80:
            base -= np.array([0.4, 0.5, 0.3, 0.6, 0.4], dtype=np.float64)
        return base

    hard_max_offset = 1.0
    min_dwell = 3
    min_cool = 3
    max_active = 3

    controls_spec = {
        f"u{i}": ControlSpec(
            effort_cost=0.04,
            switch_cost=4.0,
            min_active_dwell=min_dwell,
            min_inactive_cooldown=min_cool,
        )
        for i in range(_ZONE_COUNT)
    }

    def _derived(u_map: Mapping[str, float]) -> dict[str, float]:
        active_any = any(float(u_map[f"u{i}"]) > 0.5 for i in range(_ZONE_COUNT))
        return {"u_aux": 1.0 if active_any else 0.0}

    # --- 1A: ECHO plan() closed loop ---
    rng_mpc = np.random.default_rng(seed=7001)
    z_m = z_init.copy()
    u_m = u_init.copy()
    lag_m = lag_init.copy()
    dwell_m = np.full(shape=_ZONE_COUNT, fill_value=10, dtype=np.int64)

    # Warm up JIT once before timing
    warm_targets = _targets_at(step=0)
    _ = m_mpc.plan(
        states={
            f"z{i}": StateObjective(
                target=float(warm_targets[i]),
                hard_max=float(warm_targets[i] + hard_max_offset),
            )
            for i in range(_ZONE_COUNT)
        },
        controls=controls_spec,
        actuator_state=ActuatorHistory(
            current={f"u{i}": float(u_m[i]) for i in range(_ZONE_COUNT)},
            dwell_steps={f"u{i}": int(dwell_m[i]) for i in range(_ZONE_COUNT)},
        ),
        derived_controls=_derived,
        max_active=max_active,
        horizon=_PLAN_HORIZON,
    )

    mpc_abs_err: list[float] = []
    mpc_overshoot: list[float] = []
    mpc_viol_count = 0
    mpc_viol_sum = 0.0
    mpc_switches = 0
    latencies_ms: list[float] = []

    for k in range(eval_steps):
        t = t0 + k
        # The last observation was t - 1. The first planned action advances
        # the plant to t and is scored against the target at k.
        exo_future = [
            12.0 + 5.0 * math.sin(2.0 * math.pi * (t + s) / 240.0) for s in range(_PLAN_HORIZON)
        ]
        exo_now = exo_future[0]
        tgt_now = _targets_at(step=k)
        # Provide lookahead target trajectory over horizon
        state_objs = {
            f"z{i}": StateObjective(
                target=[float(_targets_at(step=k + s)[i]) for s in range(_PLAN_HORIZON)],
                hard_max=float(tgt_now[i] + hard_max_offset),
            )
            for i in range(_ZONE_COUNT)
        }
        hist = ActuatorHistory(
            current={f"u{i}": float(u_m[i]) for i in range(_ZONE_COUNT)},
            dwell_steps={f"u{i}": int(dwell_m[i]) for i in range(_ZONE_COUNT)},
        )

        t_start = time.perf_counter()
        plan = m_mpc.plan(
            states=state_objs,
            controls=controls_spec,
            actuator_state=hist,
            exogenous={"exo": exo_future},
            derived_controls=_derived,
            max_active=max_active,
            horizon=_PLAN_HORIZON,
        )
        latencies_ms.append((time.perf_counter() - t_start) * 1000.0)

        u_next = np.array([plan.action[f"u{i}"] for i in range(_ZONE_COUNT)], dtype=np.float64)
        for i in range(_ZONE_COUNT):
            if u_next[i] != u_m[i]:
                mpc_switches += 1
                dwell_m[i] = 1
            else:
                dwell_m[i] += 1
        u_m = u_next

        z_m, u_aux = _step_coupled_plant(z=z_m, u=u_m, u_lag_buf=lag_m, exo=exo_now, rng=rng_mpc)
        lag_m = np.roll(lag_m, shift=1, axis=0)
        lag_m[0] = u_m

        obs_m: dict[str, float | None] = {"exo": round(exo_now, ndigits=4), "u_aux": u_aux}
        for i in range(_ZONE_COUNT):
            obs_m[f"z{i}"] = round(float(z_m[i]), ndigits=4)
            obs_m[f"u{i}"] = float(u_m[i])
        m_mpc.observe(timestamp=t, observations=obs_m)

        err = z_m - tgt_now
        mpc_abs_err.append(float(np.mean(np.abs(err))))
        mpc_overshoot.append(float(np.mean(np.maximum(0.0, err))))
        hard_cap = tgt_now + hard_max_offset
        viol = np.maximum(0.0, z_m - hard_cap)
        mpc_viol_count += int(np.sum(viol > _HARD_BOUND_TOLERANCE))
        mpc_viol_sum += float(np.sum(viol))

    # --- 1B: Reactive bang-bang baseline (same plant, noise seed, and actuator constraints) ---
    rng_bb = np.random.default_rng(seed=7001)
    z_b = z_init.copy()
    u_b = u_init.copy()
    lag_b = lag_init.copy()
    dwell_b = np.full(shape=_ZONE_COUNT, fill_value=10, dtype=np.int64)

    bb_abs_err: list[float] = []
    bb_overshoot: list[float] = []
    bb_viol_count = 0
    bb_viol_sum = 0.0
    bb_switches = 0
    deadband = 0.15

    for k in range(eval_steps):
        t = t0 + k
        exo_now = 12.0 + 5.0 * math.sin(2.0 * math.pi * t / 240.0)
        tgt_now = _targets_at(step=k)
        desired = u_b.copy()
        for i in range(_ZONE_COUNT):
            if u_b[i] > 0.5:
                if dwell_b[i] >= min_dwell and z_b[i] >= tgt_now[i] + deadband:
                    desired[i] = 0.0
            elif dwell_b[i] >= min_cool and z_b[i] <= tgt_now[i] - deadband:
                desired[i] = 1.0
        # Enforce max_active=3 by prioritizing largest under-shoot
        if int(np.sum(desired > 0.5)) > max_active:
            act_idx = [i for i in range(_ZONE_COUNT) if desired[i] > 0.5]
            act_idx.sort(
                key=lambda i: (
                    0 if (u_b[i] > 0.5 and dwell_b[i] < min_dwell) else 1,
                    -(tgt_now[i] - z_b[i]),
                )
            )
            for drop_i in act_idx[max_active:]:
                desired[drop_i] = 0.0

        for i in range(_ZONE_COUNT):
            if desired[i] != u_b[i]:
                bb_switches += 1
                dwell_b[i] = 1
            else:
                dwell_b[i] += 1
        u_b = desired

        z_b, _ = _step_coupled_plant(z=z_b, u=u_b, u_lag_buf=lag_b, exo=exo_now, rng=rng_bb)
        lag_b = np.roll(lag_b, shift=1, axis=0)
        lag_b[0] = u_b

        err = z_b - tgt_now
        bb_abs_err.append(float(np.mean(np.abs(err))))
        bb_overshoot.append(float(np.mean(np.maximum(0.0, err))))
        hard_cap = tgt_now + hard_max_offset
        viol = np.maximum(0.0, z_b - hard_cap)
        bb_viol_count += int(np.sum(viol > _HARD_BOUND_TOLERANCE))
        bb_viol_sum += float(np.sum(viol))

    return {
        "backend": m_mpc.backend,
        "channels": _PLANT_CHANNELS,
        "eval_steps": eval_steps,
        "echo_plan": {
            "tracking_mae": float(np.mean(mpc_abs_err)),
            "mean_overshoot": float(np.mean(mpc_overshoot)),
            "max_overshoot": float(np.max(mpc_overshoot)),
            "switches": mpc_switches,
            "hard_bound_violations": mpc_viol_count,
            "hard_bound_violation_sum": mpc_viol_sum,
            "latency_median_ms": float(np.median(latencies_ms)),
            "latency_p90_ms": float(np.percentile(a=latencies_ms, q=90)),
        },
        "reactive_bang_bang": {
            "tracking_mae": float(np.mean(bb_abs_err)),
            "mean_overshoot": float(np.mean(bb_overshoot)),
            "max_overshoot": float(np.max(bb_overshoot)),
            "switches": bb_switches,
            "hard_bound_violations": bb_viol_count,
            "hard_bound_violation_sum": bb_viol_sum,
        },
    }


def run_disturbance_protection_eval(
    train_steps: int = 360,
    disturb_steps: int = 45,
    post_steps: int = 30,
) -> _DisturbanceProtection:
    """Experiment 2: Sustained unmodeled disturbance protection (WITH vs WITHOUT gating)."""

    def _build_pair() -> tuple[CoupledForecaster, CoupledForecaster, float, int]:
        models: list[CoupledForecaster] = []
        room_end = 0.0
        for _ in range(_DISTURBANCE_MODELS):
            m = CoupledForecaster(capacity=6)
            m.register(name="x", kind="real", role="state")
            m.register(name="exo", kind="real", role="exogenous")
            m.register(name="u", kind="binary", role="control")
            rng = np.random.default_rng(seed=404)
            x = 50.0
            for t in range(train_steps):
                exo = 40.0 + 6.0 * math.sin(2.0 * math.pi * t / 180.0)
                u = 0.0 if t >= train_steps - 5 else float((t // 15) % 2)
                x += 0.16 * u + 0.012 * (exo - x) + float(rng.normal(loc=0.0, scale=0.004))
                m.observe(
                    timestamp=t,
                    observations={"x": round(x, ndigits=4), "exo": round(exo, ndigits=4), "u": u},
                )
            models.append(m)
            room_end = x
        return models[0], models[1], room_end, train_steps

    m_gated, m_ungated, x0, t_cur = _build_pair()
    slot_x = m_gated.registry["x"]
    w_pre: npt.NDArray[np.float64] = m_gated.fusion.rate_weights[slot_x].copy()

    # Inject sustained unmodeled negative drift (-0.22 / tick)
    rng_d = np.random.default_rng(seed=909)
    x = x0
    true_drift = -0.22
    during_err_gated: list[float] = []
    during_err_nogate: list[float] = []
    for k in range(disturb_steps):
        t = t_cur + k
        exo = 40.0 + 6.0 * math.sin(2.0 * math.pi * t / 180.0)
        u = float((k // 10) % 2)
        x += 0.16 * u + 0.012 * (exo - x) + true_drift + float(rng_d.normal(loc=0.0, scale=0.004))
        obs = {"x": round(x, ndigits=4), "exo": round(exo, ndigits=4), "u": u}

        # Gated model runs standard ECHO (automatic disturbance inference + learning gating)
        m_gated.observe(timestamp=t, observations=obs)

        # Ungated baseline ablates disturbance filter so RLS trains blindly on disturbed data
        m_ungated.fusion.dist_count[:] = 0
        m_ungated.fusion.dist_prob[:] = 0.0
        m_ungated.fusion.dist_drift[:] = 0.0
        m_ungated.observe(timestamp=t, observations=obs)

        if k == _DISTURBANCE_PROBE_STEP:
            # Evaluate 15-step forecast accuracy DURING active disturbance
            x_sim = x
            preds_g = m_gated.rollout(hold={"u": 1.0, "exo": exo}, include_disturbance=False)
            preds_u = m_ungated.rollout(hold={"u": 1.0, "exo": exo}, include_disturbance=False)
            for h in range(1, _DISTURBANCE_HORIZON + 1):
                x_sim += 0.16 * 1.0 + 0.012 * (exo - x_sim) + true_drift
                pg = preds_g.at(t=h)["x"]
                pu = preds_u.at(t=h)["x"]
                assert pg is not None and pu is not None
                during_err_gated.append(abs(pg - x_sim))
                during_err_nogate.append(abs(pu - x_sim))

    w_post_gated: npt.NDArray[np.float64] = m_gated.fusion.rate_weights[slot_x].copy()
    w_post_ungated: npt.NDArray[np.float64] = m_ungated.fusion.rate_weights[slot_x].copy()
    w_norm = max(float(np.linalg.norm(w_pre)), _WEIGHT_NORM_FLOOR)
    drift_gated_l2 = float(np.linalg.norm(w_post_gated - w_pre))
    drift_ungated_l2 = float(np.linalg.norm(w_post_ungated - w_pre))

    # Recovery: disturbance ends; observe clean recovery ticks then score open-loop rollout MAE
    for k in range(_RECOVERY_STEPS):
        t = t_cur + disturb_steps + k
        exo = 40.0 + 6.0 * math.sin(2.0 * math.pi * t / 180.0)
        u = float((k // 10) % 2)
        x += 0.16 * u + 0.012 * (exo - x) + float(rng_d.normal(loc=0.0, scale=0.004))
        obs = {"x": round(x, ndigits=4), "exo": round(exo, ndigits=4), "u": u}
        m_gated.observe(timestamp=t, observations=obs)
        m_ungated.fusion.dist_count[:] = 0
        m_ungated.fusion.dist_prob[:] = 0.0
        m_ungated.fusion.dist_drift[:] = 0.0
        m_ungated.observe(timestamp=t, observations=obs)

    # Post-disturbance counterfactual rollout MAE over `post_steps` under u=1.0 and u=0.0
    post_err_gated: list[float] = []
    post_err_ungated: list[float] = []
    exo_hold = 40.0
    for u_val in (0.0, 1.0):
        r_g = m_gated.rollout(hold={"u": u_val, "exo": exo_hold}, include_disturbance=False)
        r_u = m_ungated.rollout(hold={"u": u_val, "exo": exo_hold}, include_disturbance=False)
        x_true = x
        for h in range(1, post_steps + 1):
            x_true += 0.16 * u_val + 0.012 * (exo_hold - x_true)
            pg = r_g.at(t=h)["x"]
            pu = r_u.at(t=h)["x"]
            assert pg is not None and pu is not None
            post_err_gated.append(abs(pg - x_true))
            post_err_ungated.append(abs(pu - x_true))

    return {
        "backend": m_gated.backend,
        "weight_drift_l2_with_gating": drift_gated_l2,
        "weight_drift_l2_without_gating": drift_ungated_l2,
        "weight_drift_rel_with_gating": drift_gated_l2 / w_norm,
        "weight_drift_rel_without_gating": drift_ungated_l2 / w_norm,
        "during_disturbance_mae_with_gating": float(np.mean(during_err_gated)),
        "during_disturbance_mae_without_gating": float(np.mean(during_err_nogate)),
        "post_disturbance_rollout_mae_with_gating": float(np.mean(post_err_gated)),
        "post_disturbance_rollout_mae_without_gating": float(np.mean(post_err_ungated)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="ECHO predictive control benchmark suite")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    exp1 = run_closed_loop_control_eval()
    exp2 = run_disturbance_protection_eval()
    report = {
        "experiment_1_closed_loop_control": exp1,
        "experiment_2_disturbance_protection": exp2,
    }

    ep = exp1["echo_plan"]
    bb = exp1["reactive_bang_bang"]
    print("=== Experiment 1: Closed-Loop Multi-Zone Predictive Control (d=12) ===")
    print(f"Backend: {exp1['backend']} | Eval steps: {exp1['eval_steps']}")
    print(
        f"  ECHO plan()        : MAE={ep['tracking_mae']:.4f} | "
        f"Overshoot(mean/max)={ep['mean_overshoot']:.4f}/{ep['max_overshoot']:.4f} | "
        f"Switches={ep['switches']} | HardViol={ep['hard_bound_violations']} "
        f"(sum={ep['hard_bound_violation_sum']:.4f}) | "
        f"Latency(med/p90)={ep['latency_median_ms']:.2f}/{ep['latency_p90_ms']:.2f} ms"
    )
    print(
        f"  Reactive Bang-Bang : MAE={bb['tracking_mae']:.4f} | "
        f"Overshoot(mean/max)={bb['mean_overshoot']:.4f}/{bb['max_overshoot']:.4f} | "
        f"Switches={bb['switches']} | HardViol={bb['hard_bound_violations']} "
        f"(sum={bb['hard_bound_violation_sum']:.4f})"
    )
    print()
    print("=== Experiment 2: Sustained Unmodeled Disturbance Protection ===")
    print("  Both forecasts exclude estimated drift. The baseline resets the detector each tick.")
    print(
        f"  RLS Weight Drift L2     : WITH gating={exp2['weight_drift_l2_with_gating']:.4f} "
        f"({100.0 * exp2['weight_drift_rel_with_gating']:.1f}%) vs "
        f"WITHOUT gating={exp2['weight_drift_l2_without_gating']:.4f} "
        f"({100.0 * exp2['weight_drift_rel_without_gating']:.1f}%)"
    )
    print(
        f"  During-Disturbance MAE  : WITH gating={exp2['during_disturbance_mae_with_gating']:.4f} "
        f"vs WITHOUT gating={exp2['during_disturbance_mae_without_gating']:.4f}"
    )
    post_g = exp2["post_disturbance_rollout_mae_with_gating"]
    post_u = exp2["post_disturbance_rollout_mae_without_gating"]
    print(f"  Post-Disturbance MAE    : WITH gating={post_g:.4f} vs WITHOUT gating={post_u:.4f}")

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
