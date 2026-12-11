"""Predictive control and disturbance-protection benchmark suite for ECHO.

Evaluates two core control-loop capabilities head-to-head:

1. Closed-loop multi-zone coupled predictive control (``d = 12`` channels):
   Compares ECHO's native receding-horizon optimizer (``CoupledForecaster.plan``)
   against a reactive deadband bang-bang controller on a coupled 5-zone system
   with shared auxiliary drive, exogenous disturbance, actuator inertia/lag,
   minimum dwell/cooldown limits, switching cost, and hard state bounds.
   Reports tracking MAE, actuator switch count, overshoot, hard-bound
   violations, and median/p90 ``plan()`` latency (ms/tick).

2. Sustained unmodeled disturbance protection (ablation WITH vs WITHOUT latent
   disturbance learning gating):
   Injects a sustained unmodeled drift event into a trained coupled system,
   then measures RLS rate-weight drift (``||W_post - W_pre||_2``), active
   disturbance forecast MAE, and post-disturbance open-loop rollout MAE.

Usage:
    uv run python -m benchmarks.predictive_control
    uv run python -m benchmarks.predictive_control --out benchmarks/.cache/predictive_control.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

import echo._fast as acceleration
from echo import ActuatorHistory, ControlSpec, CoupledForecaster, StateObjective


def _step_coupled_plant(
    z: np.ndarray,
    u: np.ndarray,
    u_lag_buf: np.ndarray,
    exo: float,
    rng: np.random.Generator,
    extra_drift: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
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
        nz[i] = z[i] + drive + coupling + env + dist + float(rng.normal(0.0, 0.008))
    return nz, u_aux


def _train_12ch_plant(
    train_steps: int,
    backend: str,
    seed: int = 2026,
) -> tuple[CoupledForecaster, np.ndarray, np.ndarray, np.ndarray, int]:
    """Train a 12-channel (5 states, 5 controls, 1 derived aux control, 1 exogenous) model."""
    m = CoupledForecaster(capacity=12, backend=backend)
    for i in range(5):
        m.register(f"z{i}", "real", role="state")
    for i in range(5):
        m.register(f"u{i}", "binary", role="control")
    m.register("u_aux", "binary", role="control")
    m.register("exo", "real", role="exogenous")

    rng = np.random.default_rng(seed)
    z = np.full(5, 20.0, dtype=np.float64)
    u = np.zeros(5, dtype=np.float64)
    u_lag_buf = np.zeros((6, 5), dtype=np.float64)

    for t in range(train_steps):
        exo = 12.0 + 5.0 * math.sin(2.0 * math.pi * t / 240.0)
        if t >= train_steps - 6:
            u[:] = 0.0
        else:
            for i in range(5):
                period_i = 18 + 5 * i
                u[i] = 1.0 if ((t + 4 * i) % period_i) < (period_i // 2) else 0.0
        z, u_aux = _step_coupled_plant(z, u, u_lag_buf, exo, rng)
        u_lag_buf = np.roll(u_lag_buf, shift=1, axis=0)
        u_lag_buf[0] = u
        obs: dict[str, float | None] = {"exo": round(exo, 4), "u_aux": u_aux}
        for i in range(5):
            obs[f"z{i}"] = round(float(z[i]), 4)
            obs[f"u{i}"] = float(u[i])
        m.observe(t, obs)

    return m, z, u, u_lag_buf, train_steps


def run_closed_loop_control_eval(
    train_steps: int = 420,
    eval_steps: int = 120,
) -> dict[str, Any]:
    """Experiment 1: Closed-loop multi-zone predictive control (ECHO plan() vs bang-bang)."""
    backend = "numba" if acceleration.available() else "numpy"
    m_mpc, z_init, u_init, lag_init, t0 = _train_12ch_plant(train_steps, backend=backend, seed=2026)

    # Scheduled target ramps per zone and shared upper hard bound
    def _targets_at(step: int) -> np.ndarray:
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
        for i in range(5)
    }

    def _derived(u_map: dict[str, float] | Any) -> dict[str, float]:
        active_any = any(float(u_map[f"u{i}"]) > 0.5 for i in range(5))
        return {"u_aux": 1.0 if active_any else 0.0}

    # --- 1A: ECHO plan() closed loop ---
    rng_mpc = np.random.default_rng(7001)
    z_m = z_init.copy()
    u_m = u_init.copy()
    lag_m = lag_init.copy()
    dwell_m = np.full(5, 10, dtype=np.int64)

    # Warm up JIT once before timing
    warm_targets = _targets_at(0)
    _ = m_mpc.plan(
        states={
            f"z{i}": StateObjective(
                target=float(warm_targets[i]),
                hard_max=float(warm_targets[i] + hard_max_offset),
            )
            for i in range(5)
        },
        controls=controls_spec,
        actuator_state=ActuatorHistory(
            current={f"u{i}": float(u_m[i]) for i in range(5)},
            dwell_steps={f"u{i}": int(dwell_m[i]) for i in range(5)},
        ),
        derived_controls=_derived,
        max_active=max_active,
        horizon=25,
    )

    mpc_abs_err: list[float] = []
    mpc_overshoot: list[float] = []
    mpc_viol_count = 0
    mpc_viol_sum = 0.0
    mpc_switches = 0
    latencies_ms: list[float] = []

    for k in range(eval_steps):
        t = t0 + k
        exo_now = 12.0 + 5.0 * math.sin(2.0 * math.pi * t / 240.0)
        exo_future = [
            12.0 + 5.0 * math.sin(2.0 * math.pi * (t + s) / 240.0) for s in range(1, 26)
        ]
        tgt_now = _targets_at(k)
        # Provide lookahead target trajectory over horizon
        state_objs = {
            f"z{i}": StateObjective(
                target=[float(_targets_at(k + s)[i]) for s in range(1, 26)],
                hard_max=float(tgt_now[i] + hard_max_offset),
            )
            for i in range(5)
        }
        hist = ActuatorHistory(
            current={f"u{i}": float(u_m[i]) for i in range(5)},
            dwell_steps={f"u{i}": int(dwell_m[i]) for i in range(5)},
        )

        t_start = time.perf_counter()
        plan = m_mpc.plan(
            states=state_objs,
            controls=controls_spec,
            actuator_state=hist,
            exogenous={"exo": exo_future},
            derived_controls=_derived,
            max_active=max_active,
            horizon=25,
        )
        latencies_ms.append((time.perf_counter() - t_start) * 1000.0)

        u_next = np.array([plan.action[f"u{i}"] for i in range(5)], dtype=np.float64)
        for i in range(5):
            if u_next[i] != u_m[i]:
                mpc_switches += 1
                dwell_m[i] = 1
            else:
                dwell_m[i] += 1
        u_m = u_next

        z_m, u_aux = _step_coupled_plant(z_m, u_m, lag_m, exo_now, rng_mpc)
        lag_m = np.roll(lag_m, shift=1, axis=0)
        lag_m[0] = u_m

        obs_m: dict[str, float | None] = {"exo": round(exo_now, 4), "u_aux": u_aux}
        for i in range(5):
            obs_m[f"z{i}"] = round(float(z_m[i]), 4)
            obs_m[f"u{i}"] = float(u_m[i])
        m_mpc.observe(t, obs_m)

        err = z_m - tgt_now
        mpc_abs_err.append(float(np.mean(np.abs(err))))
        mpc_overshoot.append(float(np.mean(np.maximum(0.0, err))))
        hard_cap = tgt_now + hard_max_offset
        viol = np.maximum(0.0, z_m - hard_cap)
        mpc_viol_count += int(np.sum(viol > 1e-9))
        mpc_viol_sum += float(np.sum(viol))

    # --- 1B: Reactive bang-bang baseline (same plant, noise seed, and actuator constraints) ---
    rng_bb = np.random.default_rng(7001)
    z_b = z_init.copy()
    u_b = u_init.copy()
    lag_b = lag_init.copy()
    dwell_b = np.full(5, 10, dtype=np.int64)

    bb_abs_err: list[float] = []
    bb_overshoot: list[float] = []
    bb_viol_count = 0
    bb_viol_sum = 0.0
    bb_switches = 0
    deadband = 0.15

    for k in range(eval_steps):
        t = t0 + k
        exo_now = 12.0 + 5.0 * math.sin(2.0 * math.pi * t / 240.0)
        tgt_now = _targets_at(k)
        desired = u_b.copy()
        for i in range(5):
            if u_b[i] > 0.5:
                if dwell_b[i] >= min_dwell and z_b[i] >= tgt_now[i] + deadband:
                    desired[i] = 0.0
            elif dwell_b[i] >= min_cool and z_b[i] <= tgt_now[i] - deadband:
                desired[i] = 1.0
        # Enforce max_active=3 by prioritizing largest under-shoot
        if int(np.sum(desired > 0.5)) > max_active:
            act_idx = [i for i in range(5) if desired[i] > 0.5]
            act_idx.sort(
                key=lambda i: (
                    0 if (u_b[i] > 0.5 and dwell_b[i] < min_dwell) else 1,
                    -(tgt_now[i] - z_b[i]),
                )
            )
            for drop_i in act_idx[max_active:]:
                desired[drop_i] = 0.0

        for i in range(5):
            if desired[i] != u_b[i]:
                bb_switches += 1
                dwell_b[i] = 1
            else:
                dwell_b[i] += 1
        u_b = desired

        z_b, _ = _step_coupled_plant(z_b, u_b, lag_b, exo_now, rng_bb)
        lag_b = np.roll(lag_b, shift=1, axis=0)
        lag_b[0] = u_b

        err = z_b - tgt_now
        bb_abs_err.append(float(np.mean(np.abs(err))))
        bb_overshoot.append(float(np.mean(np.maximum(0.0, err))))
        hard_cap = tgt_now + hard_max_offset
        viol = np.maximum(0.0, z_b - hard_cap)
        bb_viol_count += int(np.sum(viol > 1e-9))
        bb_viol_sum += float(np.sum(viol))

    return {
        "backend": backend,
        "channels": 12,
        "eval_steps": eval_steps,
        "echo_plan": {
            "tracking_mae": float(np.mean(mpc_abs_err)),
            "mean_overshoot": float(np.mean(mpc_overshoot)),
            "max_overshoot": float(np.max(mpc_overshoot)),
            "switches": mpc_switches,
            "hard_bound_violations": mpc_viol_count,
            "hard_bound_violation_sum": mpc_viol_sum,
            "latency_median_ms": float(np.median(latencies_ms)),
            "latency_p90_ms": float(np.percentile(latencies_ms, 90)),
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
) -> dict[str, Any]:
    """Experiment 2: Sustained unmodeled disturbance protection (WITH vs WITHOUT gating)."""
    backend = "numba" if acceleration.available() else "numpy"

    def _build_pair() -> tuple[CoupledForecaster, CoupledForecaster, float, int]:
        models: list[CoupledForecaster] = []
        room_end = 0.0
        for _ in range(2):
            m = CoupledForecaster(capacity=6, backend=backend)
            m.register("x", "real", role="state")
            m.register("exo", "real", role="exogenous")
            m.register("u", "binary", role="control")
            rng = np.random.default_rng(404)
            x = 50.0
            for t in range(train_steps):
                exo = 40.0 + 6.0 * math.sin(2.0 * math.pi * t / 180.0)
                u = 0.0 if t >= train_steps - 5 else float((t // 15) % 2)
                x += 0.16 * u + 0.012 * (exo - x) + float(rng.normal(0.0, 0.004))
                m.observe(t, {"x": round(x, 4), "exo": round(exo, 4), "u": u})
            models.append(m)
            room_end = x
        return models[0], models[1], room_end, train_steps

    m_gated, m_ungated, x0, t_cur = _build_pair()
    slot_x = m_gated.registry["x"]
    w_pre = m_gated.fusion.rate_weights[slot_x].copy()

    # Inject sustained unmodeled negative drift (-0.22 / tick)
    rng_d = np.random.default_rng(909)
    x = x0
    true_drift = -0.22
    during_err_gated: list[float] = []
    during_err_nogate: list[float] = []
    for k in range(disturb_steps):
        t = t_cur + k
        exo = 40.0 + 6.0 * math.sin(2.0 * math.pi * t / 180.0)
        u = float((k // 10) % 2)
        x += 0.16 * u + 0.012 * (exo - x) + true_drift + float(rng_d.normal(0.0, 0.004))
        obs = {"x": round(x, 4), "exo": round(exo, 4), "u": u}

        # Gated model runs standard ECHO (automatic disturbance inference + learning gating)
        m_gated.observe(t, obs)

        # Ungated baseline ablates disturbance filter so RLS trains blindly on disturbed data
        m_ungated.fusion.dist_count[:] = 0
        m_ungated.fusion.dist_prob[:] = 0.0
        m_ungated.fusion.dist_drift[:] = 0.0
        m_ungated.observe(t, obs)

        if k == 20:
            # Evaluate 15-step forecast accuracy DURING active disturbance
            x_sim = x
            preds_g = m_gated.rollout({"u": 1.0, "exo": exo}, include_disturbance=True)
            preds_u = m_ungated.rollout({"u": 1.0, "exo": exo}, include_disturbance=False)
            for h in range(1, 16):
                x_sim += 0.16 * 1.0 + 0.012 * (exo - x_sim) + true_drift
                pg = preds_g.at(h)["x"]
                pu = preds_u.at(h)["x"]
                assert pg is not None and pu is not None
                during_err_gated.append(abs(pg - x_sim))
                during_err_nogate.append(abs(pu - x_sim))

    w_post_gated = m_gated.fusion.rate_weights[slot_x].copy()
    w_post_ungated = m_ungated.fusion.rate_weights[slot_x].copy()
    w_norm = max(float(np.linalg.norm(w_pre)), 1e-9)
    drift_gated_l2 = float(np.linalg.norm(w_post_gated - w_pre))
    drift_ungated_l2 = float(np.linalg.norm(w_post_ungated - w_pre))

    # Recovery: disturbance ends; observe clean recovery ticks then score open-loop rollout MAE
    for k in range(20):
        t = t_cur + disturb_steps + k
        exo = 40.0 + 6.0 * math.sin(2.0 * math.pi * t / 180.0)
        u = float((k // 10) % 2)
        x += 0.16 * u + 0.012 * (exo - x) + float(rng_d.normal(0.0, 0.004))
        obs = {"x": round(x, 4), "exo": round(exo, 4), "u": u}
        m_gated.observe(t, obs)
        m_ungated.fusion.dist_count[:] = 0
        m_ungated.fusion.dist_prob[:] = 0.0
        m_ungated.fusion.dist_drift[:] = 0.0
        m_ungated.observe(t, obs)

    # Post-disturbance counterfactual rollout MAE over `post_steps` under u=1.0 and u=0.0
    post_err_gated: list[float] = []
    post_err_ungated: list[float] = []
    exo_hold = 40.0
    for u_val in (0.0, 1.0):
        r_g = m_gated.rollout({"u": u_val, "exo": exo_hold})
        r_u = m_ungated.rollout({"u": u_val, "exo": exo_hold})
        x_true = x
        for h in range(1, post_steps + 1):
            x_true += 0.16 * u_val + 0.012 * (exo_hold - x_true)
            pg = r_g.at(h)["x"]
            pu = r_u.at(h)["x"]
            assert pg is not None and pu is not None
            post_err_gated.append(abs(pg - x_true))
            post_err_ungated.append(abs(pu - x_true))

    return {
        "backend": backend,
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
