"""Causal channel roles evaluation suite for ECHO.

Evaluates all four explicit causal-role capabilities head-to-head against
naive default registration (no explicit roles):

1. Setpoint causal leakage (role="sink" vs naive default "state"):
   - Zero causal leak from setpoint into room_temp counterfactuals & forecasts
   - Diurnal morning-bump setpoint forecasting MAE
   - Zero-lag step-jump admission (66->70F, 55->72F) + 1e6 sentinel rejection
2. Exogenous weather isolation (role="exogenous" vs naive default "state"):
   - Zero reverse feedback from indoor HVAC/room into outdoor temperature
   - Online forecast invariance across differing indoor HVAC schedules
   - Weather-forecast-conditioned rollout accuracy
3. Modulating 0-100% inverter HVAC actuator (kind="real", role="control" vs naive):
   - Zero-lag 0->100% step admission and zero clipping
   - Counterfactual ODE accuracy at 0% / 50% / 100% and proportionality ratio
   - Closed-loop proportional control during 360-minute room sensor blackout
4. Binary disturbance (kind="binary", role="exogenous" vs naive role="control"):
   - Open-window cooling counterfactual
   - Unthrottled blackout equilibrium tracking (no false _ACT_GUARD trip)
   - Zero reverse feedback from indoor state into window forecast

Usage:
    uv run python -m benchmarks.causal_roles
    uv run python -m benchmarks.causal_roles --out benchmarks/.cache/causal_roles.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from echo import CoupledForecaster


def _pt(d: dict[str, float | None], k: str) -> float:
    v = d[k]
    assert v is not None
    return v


def _path_at(path: list[tuple[int, float]] | None, lag: int) -> float:
    assert path is not None
    return dict(path)[lag]


def run_setpoint_sink_eval() -> dict[str, Any]:
    """Experiment 1: Thermostat setpoint as role='sink' vs naive default 'state'."""
    m_sink = CoupledForecaster(6)
    m_sink.register("room_temp", "real", role="state")
    m_sink.register("outdoor", "real", role="exogenous")
    m_sink.register("heat_1", "binary", role="control")
    m_sink.register("target", "real", role="sink")

    m_naive = CoupledForecaster(6)
    m_naive.register("room_temp", "real")
    m_naive.register("outdoor", "real")
    m_naive.register("heat_1", "binary")
    m_naive.register("target", "real")

    rng = np.random.default_rng(101)
    n_days = 5
    n_steps = n_days * 1440
    rooms = np.empty(n_steps)
    outdoors = np.empty(n_steps)
    targets = np.empty(n_steps)
    heats = np.empty(n_steps)

    room, heat = 66.0, 0
    for t in range(n_steps):
        tod = t % 1440
        outdoor = 35.0 + 12.0 * math.sin(2.0 * math.pi * (tod - 480) / 1440.0)
        if 420 <= tod < 1080:
            target = 70.0
        elif 1080 <= tod < 1260:
            target = 72.0
        else:
            target = 66.0
        if room < target - 0.5:
            heat = 1
        elif room > target + 0.5:
            heat = 0
        room += (0.09 if heat else 0.0) + 0.0012 * (outdoor - room) + float(rng.normal(0.0, 0.008))
        rooms[t] = round(room, 3)
        outdoors[t] = round(outdoor, 2)
        targets[t] = target
        heats[t] = float(heat)

    sink_leak_60: list[float] = []
    naive_leak_60: list[float] = []
    sink_leak_120: list[float] = []
    naive_leak_120: list[float] = []
    sink_cf_err_60: list[float] = []
    naive_cf_err_60: list[float] = []
    sink_tgt_err_40: list[float] = []
    naive_tgt_err_40: list[float] = []
    sink_tgt_bump_err: list[float] = []
    naive_tgt_bump_err: list[float] = []
    sink_step_lags: list[int] = []
    naive_step_lags: list[int] = []

    pending_jump_t: int | None = None
    pending_jump_val = 0.0
    sink_caught = True
    naive_caught = True

    for t in range(n_steps):
        obs: dict[str, float | None] = {
            "room_temp": float(rooms[t]),
            "outdoor": float(outdoors[t]),
            "heat_1": float(heats[t]),
            "target": float(targets[t]),
        }
        m_sink.observe(t, obs)
        m_naive.observe(t, obs)

        # Measure step-jump admission lag on days >= 2
        if t >= 2 * 1440 and targets[t] != targets[t - 1]:
            pending_jump_t = t
            pending_jump_val = float(targets[t])
            sink_caught = False
            naive_caught = False
        if pending_jump_t is not None:
            if not sink_caught and abs(_pt(m_sink.predict(0), "target") - pending_jump_val) <= 0.1:
                sink_step_lags.append(t - pending_jump_t)
                sink_caught = True
            if (
                not naive_caught
                and abs(_pt(m_naive.predict(0), "target") - pending_jump_val) <= 0.1
            ):
                naive_step_lags.append(t - pending_jump_t)
                naive_caught = True
            if sink_caught and naive_caught:
                pending_jump_t = None

        # Evaluate forecasts & causal counterfactuals on days 3..5
        if 2 * 1440 <= t < n_steps - 120:
            tod = t % 1440
            if t % 30 == 0:
                s40 = _pt(m_sink.predict(40), "target")
                n40 = _pt(m_naive.predict(40), "target")
                true40 = float(targets[t + 40])
                sink_tgt_err_40.append(abs(s40 - true40))
                naive_tgt_err_40.append(abs(n40 - true40))
                if 360 <= tod <= 420:  # 06:00-07:00 pre-morning-bump window
                    sink_tgt_bump_err.append(abs(s40 - true40))
                    naive_tgt_bump_err.append(abs(n40 - true40))

            if t % 120 == 0:
                o_now = float(outdoors[t])
                # True plant ODE over 60 min with heat_1=0, outdoor=o_now
                r_true = float(rooms[t])
                for _ in range(60):
                    r_true += 0.0012 * (o_now - r_true)

                s_hi = m_sink.predict_from({"heat_1": 0, "target": 72.0, "outdoor": o_now})[
                    "room_temp"
                ]
                s_lo = m_sink.predict_from({"heat_1": 0, "target": 65.0, "outdoor": o_now})[
                    "room_temp"
                ]
                n_hi = m_naive.predict_from({"heat_1": 0, "target": 72.0, "outdoor": o_now})[
                    "room_temp"
                ]
                n_lo = m_naive.predict_from({"heat_1": 0, "target": 65.0, "outdoor": o_now})[
                    "room_temp"
                ]
                sink_leak_60.append(abs(_path_at(s_hi, 60) - _path_at(s_lo, 60)))
                naive_leak_60.append(abs(_path_at(n_hi, 60) - _path_at(n_lo, 60)))
                sink_leak_120.append(abs(_path_at(s_hi, 120) - _path_at(s_lo, 120)))
                naive_leak_120.append(abs(_path_at(n_hi, 120) - _path_at(n_lo, 120)))
                sink_cf_err_60.append(abs(_path_at(s_hi, 60) - r_true))
                naive_cf_err_60.append(abs(_path_at(n_hi, 60) - r_true))

    # Verify 1e6 sentinel rejection on sink
    last_tgt = _pt(m_sink.predict(0), "target")
    rej_before = int(m_sink.extra.rejected_extreme[m_sink.registry["target"]])
    m_sink.observe(
        n_steps,
        {
            "room_temp": float(rooms[-1]),
            "outdoor": float(outdoors[-1]),
            "heat_1": 0.0,
            "target": 1e6,
        },
    )
    sentinel_rejected = (
        int(m_sink.extra.rejected_extreme[m_sink.registry["target"]]) == rej_before + 1
        and abs(_pt(m_sink.predict(0), "target") - last_tgt) < 1e-9
    )

    return {
        "sink_leak_60m_max": round(float(np.max(sink_leak_60)), 6),
        "naive_leak_60m_max": round(float(np.max(naive_leak_60)), 4),
        "sink_leak_120m_max": round(float(np.max(sink_leak_120)), 6),
        "naive_leak_120m_max": round(float(np.max(naive_leak_120)), 4),
        "sink_cf_ode_mae_60m": round(float(np.mean(sink_cf_err_60)), 4),
        "naive_cf_ode_mae_60m": round(float(np.mean(naive_cf_err_60)), 4),
        "sink_target_mae_40m": round(float(np.mean(sink_tgt_err_40)), 4),
        "naive_target_mae_40m": round(float(np.mean(naive_tgt_err_40)), 4),
        "sink_morning_bump_mae_40m": round(float(np.mean(sink_tgt_bump_err)), 4),
        "naive_morning_bump_mae_40m": round(float(np.mean(naive_tgt_bump_err)), 4),
        "sink_step_lag_mean_ticks": round(float(np.mean(sink_step_lags)), 2),
        "naive_step_lag_mean_ticks": round(float(np.mean(naive_step_lags)), 2),
        "sink_clipped_packets": int(m_sink.extra.clipped[m_sink.registry["target"]]) - 1,
        "naive_clipped_packets": int(m_naive.extra.clipped[m_naive.registry["target"]]),
        "sink_sentinel_1e6_rejected": bool(sentinel_rejected),
    }


def run_exogenous_weather_eval() -> dict[str, Any]:
    """Experiment 2: Outdoor weather as role='exogenous' vs naive default 'state'."""
    m_exo = CoupledForecaster(6)
    m_exo.register("room_temp", "real", role="state")
    m_exo.register("heat_1", "binary", role="control")
    m_exo.register("outside.temperature", "real", role="exogenous")
    m_exo.register("outside.solar", "real", role="exogenous")

    m_exo_alt = CoupledForecaster(6)
    m_exo_alt.register("room_temp", "real", role="state")
    m_exo_alt.register("heat_1", "binary", role="control")
    m_exo_alt.register("outside.temperature", "real", role="exogenous")
    m_exo_alt.register("outside.solar", "real", role="exogenous")

    m_naive = CoupledForecaster(6)
    m_naive.register("room_temp", "real")
    m_naive.register("heat_1", "binary")
    m_naive.register("outside.temperature", "real")
    m_naive.register("outside.solar", "real")

    m_naive_alt = CoupledForecaster(6)
    m_naive_alt.register("room_temp", "real")
    m_naive_alt.register("heat_1", "binary")
    m_naive_alt.register("outside.temperature", "real")
    m_naive_alt.register("outside.solar", "real")

    rng = np.random.default_rng(202)
    n_steps = 4 * 1440
    room_a, room_b = 69.0, 64.0
    out_temp = 42.0
    rooms_a = np.empty(n_steps)
    outs = np.empty(n_steps)
    solars = np.empty(n_steps)

    exo_pred_drift: list[float] = []
    naive_pred_drift: list[float] = []
    exo_rev_leak_120: list[float] = []
    naive_rev_leak_120: list[float] = []
    exo_rollout_err_120: list[float] = []
    naive_rollout_err_120: list[float] = []

    for t in range(n_steps):
        tod = t % 1440
        day = t // 1440
        cloud = 0.65 if day % 2 == 1 else 1.0
        solar = max(0.0, 750.0 * cloud * math.sin(2.0 * math.pi * (tod - 360) / 1440.0))
        out_temp += 0.00008 * solar - 0.004 * (out_temp - 38.0) + float(rng.normal(0.0, 0.005))
        heat_a = 1 if (t // 25) % 2 == 0 else 0
        heat_b = 1 - heat_a
        room_a += 0.08 * heat_a + 0.003 * (out_temp - room_a) + float(rng.normal(0.0, 0.005))
        room_b += 0.05 * heat_b + 0.002 * (out_temp - room_b) + float(rng.normal(0.0, 0.005))

        rooms_a[t] = round(room_a, 3)
        outs[t] = round(out_temp, 3)
        solars[t] = round(solar, 2)

        obs_a: dict[str, float | None] = {
            "room_temp": float(rooms_a[t]),
            "heat_1": float(heat_a),
            "outside.temperature": float(outs[t]),
            "outside.solar": float(solars[t]),
        }
        obs_b: dict[str, float | None] = {
            "room_temp": round(room_b, 3),
            "heat_1": float(heat_b),
            "outside.temperature": float(outs[t]),
            "outside.solar": float(solars[t]),
        }
        m_exo.observe(t, obs_a)
        m_exo_alt.observe(t, obs_b)
        m_naive.observe(t, obs_a)
        m_naive_alt.observe(t, obs_b)

        if t >= 2 * 1440 and t % 120 == 0:
            exo_pred_drift.append(
                abs(
                    _pt(m_exo.predict(120), "outside.temperature")
                    - _pt(m_exo_alt.predict(120), "outside.temperature")
                )
            )
            naive_pred_drift.append(
                abs(
                    _pt(m_naive.predict(120), "outside.temperature")
                    - _pt(m_naive_alt.predict(120), "outside.temperature")
                )
            )
            # Counterfactual reverse feedback: holding heat_1=1 vs heat_1=0 on outside.temperature
            e1 = m_exo.predict_from({"heat_1": 1})["outside.temperature"]
            e0 = m_exo.predict_from({"heat_1": 0})["outside.temperature"]
            n1 = m_naive.predict_from({"heat_1": 1})["outside.temperature"]
            n0 = m_naive.predict_from({"heat_1": 0})["outside.temperature"]
            exo_rev_leak_120.append(abs(_path_at(e1, 120) - _path_at(e0, 120)))
            naive_rev_leak_120.append(abs(_path_at(n1, 120) - _path_at(n0, 120)))

            # Weather-forecast-conditioned rollout (cold front trajectory + heat_1=0)
            cold_front = [float(outs[t]) - 0.10 * k for k in range(1, 121)]
            r_true = float(rooms_a[t])
            for o_k in cold_front:
                r_true += 0.003 * (o_k - r_true)
            pe = m_exo.predict_from(
                {"outside.temperature": cold_front, "outside.solar": 0.0, "heat_1": 0}
            )["room_temp"]
            pn = m_naive.predict_from(
                {"outside.temperature": cold_front, "outside.solar": 0.0, "heat_1": 0}
            )["room_temp"]
            exo_rollout_err_120.append(abs(_path_at(pe, 120) - r_true))
            naive_rollout_err_120.append(abs(_path_at(pn, 120) - r_true))

    return {
        "exo_reverse_feedback_120m_max": round(float(np.max(exo_rev_leak_120)), 6),
        "naive_reverse_feedback_120m_max": round(float(np.max(naive_rev_leak_120)), 4),
        "exo_online_forecast_drift_120m_max": round(float(np.max(exo_pred_drift)), 6),
        "naive_online_forecast_drift_120m_max": round(float(np.max(naive_pred_drift)), 4),
        "exo_weather_conditioned_mae_120m": round(float(np.mean(exo_rollout_err_120)), 4),
        "naive_weather_conditioned_mae_120m": round(float(np.mean(naive_rollout_err_120)), 4),
    }


def run_modulating_control_eval() -> dict[str, Any]:
    """Experiment 3: Modulating 0-100% inverter HVAC (kind='real', role='control')
    vs naive default role='state'."""
    m_ctrl = CoupledForecaster(6)
    m_ctrl.register("room_temp", "real", role="state")
    m_ctrl.register("hallway", "real", role="state")
    m_ctrl.register("outdoor", "real", role="exogenous")
    m_ctrl.register("furnace_pct", "real", role="control")

    m_naive = CoupledForecaster(6)
    m_naive.register("room_temp", "real")
    m_naive.register("hallway", "real")
    m_naive.register("outdoor", "real")
    m_naive.register("furnace_pct", "real")

    rng = np.random.default_rng(303)
    room, hall = 68.0, 67.5
    levels = (0.0, 25.0, 50.0, 75.0, 100.0, 0.0, 100.0, 50.0, 25.0, 75.0)
    n_train = 2000
    step_t = 30
    ctrl_step_admitted = False
    naive_step_admitted = False

    for t in range(n_train):
        outdoor = 36.0 + 8.0 * math.sin(2.0 * math.pi * t / 1440.0)
        # Boot at 0% for 30 min, then step directly to 100% at t=30!
        if t < step_t:
            pct = 0.0
        elif t < step_t + 20:
            pct = 100.0
        else:
            pct = levels[((t - step_t - 20) // 20) % len(levels)]
        room += 0.0014 * pct + 0.002 * (outdoor - room) + float(rng.normal(0.0, 0.004))
        hall += 0.0005 * pct + 0.002 * (outdoor - hall) + 0.015 * (room - hall)
        obs: dict[str, float | None] = {
            "room_temp": round(room, 3),
            "hallway": round(hall, 3),
            "outdoor": round(outdoor, 2),
            "furnace_pct": pct,
        }
        m_ctrl.observe(t, obs)
        m_naive.observe(t, obs)
        if t == step_t:
            ctrl_step_admitted = abs(_pt(m_ctrl.predict(0), "furnace_pct") - 100.0) < 1e-9
            p_n = m_naive.predict(0)["furnace_pct"]
            naive_step_admitted = p_n is not None and abs(p_n - 100.0) < 1e-9

    # Counterfactual ODE accuracy at 0%, 50%, 100% over 40m and 120m
    o_eval = 36.0
    r0 = _pt(m_ctrl.predict(0), "room_temp")
    ode_40: dict[float, float] = {}
    ode_120: dict[float, float] = {}
    ctrl_40: dict[float, float] = {}
    ctrl_120: dict[float, float] = {}
    naive_40: dict[float, float] = {}
    naive_120: dict[float, float] = {}
    for pct in (0.0, 50.0, 100.0):
        rt = r0
        for step_i in range(1, 121):
            rt += 0.0014 * pct + 0.002 * (o_eval - rt)
            if step_i == 40:
                ode_40[pct] = rt
            if step_i == 120:
                ode_120[pct] = rt
        pc = m_ctrl.predict_from({"furnace_pct": pct, "outdoor": o_eval})["room_temp"]
        pn = m_naive.predict_from({"furnace_pct": pct, "outdoor": o_eval})["room_temp"]
        ctrl_40[pct] = _path_at(pc, 40)
        ctrl_120[pct] = _path_at(pc, 120)
        naive_40[pct] = _path_at(pn, 40)
        naive_120[pct] = _path_at(pn, 120)

    ctrl_ode_mae_40 = float(np.mean([abs(ctrl_40[p] - ode_40[p]) for p in (0.0, 50.0, 100.0)]))
    naive_ode_mae_40 = float(np.mean([abs(naive_40[p] - ode_40[p]) for p in (0.0, 50.0, 100.0)]))
    ctrl_ode_mae_120 = float(np.mean([abs(ctrl_120[p] - ode_120[p]) for p in (0.0, 50.0, 100.0)]))
    naive_ode_mae_120 = float(np.mean([abs(naive_120[p] - ode_120[p]) for p in (0.0, 50.0, 100.0)]))
    ctrl_prop_ratio = (ctrl_40[50.0] - ctrl_40[0.0]) / max(1e-9, ctrl_40[100.0] - ctrl_40[0.0])
    naive_prop_ratio = (naive_40[50.0] - naive_40[0.0]) / max(1e-9, naive_40[100.0] - naive_40[0.0])

    # Closed-loop proportional blackout control (360-min blackout on room_temp)
    # Four parallel identical plants starting from the trained state:
    # Oracle (uses true room_temp), ECHO(role=control), ECHO(naive), Frozen
    def _sim_closed_loop(mode: str) -> float:
        r_sim, h_sim = room, hall
        frz_val = room
        model = m_ctrl if mode == "role_control" else (m_naive if mode == "naive" else None)
        errs: list[float] = []
        for k in range(360):
            t_cur = n_train + k
            outdoor = 36.0 + 8.0 * math.sin(2.0 * math.pi * t_cur / 1440.0)
            setpoint = 66.0 if k < 120 else (72.0 if k < 240 else 68.0)
            if mode == "oracle":
                est = r_sim
            elif mode == "frozen":
                est = frz_val
            else:
                assert model is not None
                est = _pt(model.predict(0), "room_temp")
            # Proportional controller: 0..100%
            cmd = max(0.0, min(100.0, 45.0 + 35.0 * (setpoint - est)))
            r_sim += 0.0014 * cmd + 0.002 * (outdoor - r_sim)
            h_sim += 0.0005 * cmd + 0.002 * (outdoor - h_sim) + 0.015 * (r_sim - h_sim)
            if model is not None:
                # room_temp is BLACKED OUT! Only hallway, outdoor, furnace_pct are observed.
                model.observe(
                    t_cur,
                    {"hallway": round(h_sim, 3), "outdoor": round(outdoor, 2), "furnace_pct": cmd},
                )
            errs.append(abs(r_sim - setpoint))
        return float(np.mean(errs))

    oracle_mae = _sim_closed_loop("oracle")
    frozen_mae = _sim_closed_loop("frozen")
    ctrl_cl_mae = _sim_closed_loop("role_control")
    naive_cl_mae = _sim_closed_loop("naive")

    return {
        "ctrl_step_0_to_100_immediate": bool(ctrl_step_admitted),
        "naive_step_0_to_100_immediate": bool(naive_step_admitted),
        "ctrl_clipped_commands": int(m_ctrl.extra.clipped[m_ctrl.registry["furnace_pct"]]),
        "naive_clipped_commands": int(m_naive.extra.clipped[m_naive.registry["furnace_pct"]]),
        "ctrl_ode_mae_40m": round(ctrl_ode_mae_40, 4),
        "naive_ode_mae_40m": round(naive_ode_mae_40, 4),
        "ctrl_ode_mae_120m": round(ctrl_ode_mae_120, 4),
        "naive_ode_mae_120m": round(naive_ode_mae_120, 4),
        "ctrl_proportionality_50_over_100": round(ctrl_prop_ratio, 4),
        "naive_proportionality_50_over_100": round(naive_prop_ratio, 4),
        "blackout_cl_mae_oracle": round(oracle_mae, 4),
        "blackout_cl_mae_role_control": round(ctrl_cl_mae, 4),
        "blackout_cl_mae_naive": round(naive_cl_mae, 4),
        "blackout_cl_mae_frozen": round(frozen_mae, 4),
    }


def run_binary_disturbance_eval() -> dict[str, Any]:
    """Experiment 4: Open-window sensor (kind='binary', role='exogenous') vs naive
    kind='binary', role='control'."""
    m_exo = CoupledForecaster(6)
    m_exo.register("room_temp", "real", role="state")
    m_exo.register("peer_temp", "real", role="state")
    m_exo.register("window_open", "binary", role="exogenous")

    m_ctrl = CoupledForecaster(6)
    m_ctrl.register("room_temp", "real")
    m_ctrl.register("peer_temp", "real")
    m_ctrl.register("window_open", "binary")

    m_iso = CoupledForecaster(6)
    m_iso.register("window_open", "binary", role="exogenous")

    rng = np.random.default_rng(404)
    n_train = 1200
    for t in range(n_train):
        window = 1 if (t % 90) < 20 else 0
        peer = 65.0 + 7.0 * math.sin(2.0 * math.pi * t / 36.0) + float(rng.normal(0.0, 0.05))
        room = 1.2 * peer - 10.0 - 1.8 * window + float(rng.normal(0.0, 0.08))
        obs: dict[str, float | None] = {
            "room_temp": round(room, 3),
            "peer_temp": round(peer, 3),
            "window_open": float(window),
        }
        m_exo.observe(t, obs)
        m_ctrl.observe(t, obs)
        m_iso.observe(t, {"window_open": float(window)})

    exo_cool_delta = _path_at(m_exo.predict_from({"window_open": 1})["room_temp"], 30) - _path_at(
        m_exo.predict_from({"window_open": 0})["room_temp"], 30
    )
    ctrl_cool_delta = _path_at(
        m_ctrl.predict_from({"window_open": 1})["room_temp"], 30
    ) - _path_at(m_ctrl.predict_from({"window_open": 0})["room_temp"], 30)

    exo_win_drift = abs(
        _pt(m_exo.predict(40), "window_open") - _pt(m_iso.predict(40), "window_open")
    )
    ctrl_win_drift = abs(
        _pt(m_ctrl.predict(40), "window_open") - _pt(m_iso.predict(40), "window_open")
    )

    errs_exo: list[float] = []
    errs_ctrl: list[float] = []
    errs_frz: list[float] = []
    frz_anchor = _pt(m_exo.predict(0), "room_temp")
    for k in range(120):
        t = n_train + k
        peer = 65.0 + 7.0 * math.sin(2.0 * math.pi * t / 36.0)
        true_room = 1.2 * peer - 10.0
        obs_b: dict[str, float | None] = {"peer_temp": round(peer, 3), "window_open": 0.0}
        m_exo.observe(t, obs_b)
        m_ctrl.observe(t, obs_b)
        errs_exo.append(abs(_pt(m_exo.predict(0), "room_temp") - true_room))
        errs_ctrl.append(abs(_pt(m_ctrl.predict(0), "room_temp") - true_room))
        errs_frz.append(abs(frz_anchor - true_room))

    return {
        "exo_open_window_cooling_delta_30m": round(exo_cool_delta, 4),
        "naive_open_window_cooling_delta_30m": round(ctrl_cool_delta, 4),
        "exo_window_forecast_drift_40m": round(exo_win_drift, 6),
        "naive_window_forecast_drift_40m": round(ctrl_win_drift, 4),
        "blackout_mae_role_exogenous": round(float(np.mean(errs_exo)), 4),
        "blackout_mae_naive_control": round(float(np.mean(errs_ctrl)), 4),
        "blackout_mae_frozen": round(float(np.mean(errs_frz)), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="ECHO causal channel roles evaluation suite")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    results = {
        "setpoint_sink": run_setpoint_sink_eval(),
        "exogenous_weather": run_exogenous_weather_eval(),
        "modulating_control": run_modulating_control_eval(),
        "binary_disturbance": run_binary_disturbance_eval(),
    }

    print("=== 1. Setpoint Causal Leakage (role='sink' vs naive default) ===")
    s = results["setpoint_sink"]
    print(
        f"  Max leak @60m:   sink={s['sink_leak_60m_max']:.6f}  "
        f"naive={s['naive_leak_60m_max']:.4f}"
    )
    print(
        f"  Max leak @120m:  sink={s['sink_leak_120m_max']:.6f}  "
        f"naive={s['naive_leak_120m_max']:.4f}"
    )
    print(
        f"  ODE CF MAE @60m: sink={s['sink_cf_ode_mae_60m']:.4f}  "
        f"naive={s['naive_cf_ode_mae_60m']:.4f}"
    )
    print(
        f"  Target MAE @40m: sink={s['sink_target_mae_40m']:.4f}  "
        f"naive={s['naive_target_mae_40m']:.4f}  "
        f"(morning bump: sink={s['sink_morning_bump_mae_40m']:.4f}, "
        f"naive={s['naive_morning_bump_mae_40m']:.4f})"
    )
    print(
        f"  Step-jump lag:   sink={s['sink_step_lag_mean_ticks']:.2f} ticks "
        f"(clips={s['sink_clipped_packets']}, 1e6_rejected={s['sink_sentinel_1e6_rejected']})  "
        f"naive={s['naive_step_lag_mean_ticks']:.2f} ticks (clips={s['naive_clipped_packets']})"
    )

    print("\n=== 2. Exogenous Weather Isolation (role='exogenous' vs naive default) ===")
    e = results["exogenous_weather"]
    print(
        f"  Reverse feedback @120m:    exo={e['exo_reverse_feedback_120m_max']:.6f}  "
        f"naive={e['naive_reverse_feedback_120m_max']:.4f}"
    )
    print(
        f"  Online forecast drift @120m: exo={e['exo_online_forecast_drift_120m_max']:.6f}  "
        f"naive={e['naive_online_forecast_drift_120m_max']:.4f}"
    )
    print(
        f"  Weather-cond rollout MAE:  exo={e['exo_weather_conditioned_mae_120m']:.4f}  "
        f"naive={e['naive_weather_conditioned_mae_120m']:.4f}"
    )

    print("\n=== 3. Modulating 0-100% Inverter Actuator (kind='real', role='control' vs naive) ===")
    c = results["modulating_control"]
    print(
        f"  0->100% immediate admit:   ctrl={c['ctrl_step_0_to_100_immediate']} "
        f"(clips={c['ctrl_clipped_commands']})  "
        f"naive={c['naive_step_0_to_100_immediate']} (clips={c['naive_clipped_commands']})"
    )
    print(
        f"  ODE CF MAE @40m / @120m:   "
        f"ctrl={c['ctrl_ode_mae_40m']:.4f} / {c['ctrl_ode_mae_120m']:.4f}  "
        f"naive={c['naive_ode_mae_40m']:.4f} / {c['naive_ode_mae_120m']:.4f}"
    )
    print(
        f"  Proportionality (50/100):  ctrl={c['ctrl_proportionality_50_over_100']:.4f}  "
        f"naive={c['naive_proportionality_50_over_100']:.4f}  (ideal=0.5000)"
    )
    print(
        f"  Blackout CL MAE (360m):    oracle={c['blackout_cl_mae_oracle']:.4f}  "
        f"ctrl={c['blackout_cl_mae_role_control']:.4f}  "
        f"naive={c['blackout_cl_mae_naive']:.4f}  "
        f"frozen={c['blackout_cl_mae_frozen']:.4f}"
    )

    print("\n=== 4. Binary Disturbance (kind='binary', role='exogenous' vs naive control) ===")
    b = results["binary_disturbance"]
    print(
        f"  Open-window delta @30m:    exo={b['exo_open_window_cooling_delta_30m']:+.4f}  "
        f"naive={b['naive_open_window_cooling_delta_30m']:+.4f}"
    )
    print(
        f"  Window forecast drift @40m: exo={b['exo_window_forecast_drift_40m']:.6f}  "
        f"naive={b['naive_window_forecast_drift_40m']:.4f}"
    )
    print(
        f"  Blackout tracking MAE:     exo={b['blackout_mae_role_exogenous']:.4f}  "
        f"naive_ctrl={b['blackout_mae_naive_control']:.4f}  "
        f"frozen={b['blackout_mae_frozen']:.4f}"
    )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2) + "\n")
        print(f"\nSaved JSON to {args.out}")


if __name__ == "__main__":
    main()
