"""Multi-domain synthetic sensor fusion generalization benchmark for ECHO.

Evaluates ``echo.CoupledForecaster`` out of the box (zero domain hints, zero
per-domain tuning) across 9 synthetic physical systems during sensor blackouts,
comparing ``predict(0.0, arm="coupled")`` (ECHO Fused) against
``predict(0.0, arm="base")`` (Frozen last-value hold):

1. Li-ion Battery Pack (6 thermally coupled cells + pulsed load + fan; 1 & 3 cells dead)
2. Industrial 3-Tank Fluid Cascade (integrator dynamics + binary pump & drain valve)
3. Data-Center Server Rack Cluster (4 racks + bursty GPU jobs + CRAC cooling)
4. Anti-Correlated Climate Chamber (Temp vs RH with heater & dehumidifier)
5. Long-Lag Hydronic Radiant Slab (25-step pure actuator dead time)
6. 1D Quadrotor Altitude (2nd-order double integrator: Lidar dead; Lidar+Baro dead)
7. Uncoupled Null Safety Check (independent random walk; verifies zero false coupling)

Usage:
    uv run python benchmarks/synthetic_domains.py
    uv run python benchmarks/synthetic_domains.py --out benchmarks/.cache/synthetic.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from benchmarks.public_datasets import _fit_batch_ridge, _OnlineRLSBaseline
from echo import CoupledForecaster

FloatArray = npt.NDArray[np.float64]


def eval_stream(
    name: str,
    domain: str,
    y_mat: FloatArray,
    t_out_start: int,
    t_out_end: int,
    dead_cols: list[int],
    eval_col: int,
    unit: str,
    *,
    binary_cols: list[int] | None = None,
    dt_label: str = "step",
) -> dict[str, Any]:
    """Stream ``y_mat[0..t_out_end]`` through ``CoupledForecaster``, Online RLS, and Batch Ridge."""
    t0 = time.perf_counter()
    _, d = y_mat.shape
    bin_set = set(binary_cols or [])
    dead_set = set(dead_cols)
    fc = CoupledForecaster(capacity=max(32, d))
    ch_names = [f"c{i}" for i in range(d)]
    for i, cname in enumerate(ch_names):
        fc.register(cname, "binary" if i in bin_set else "real")
    rls = _OnlineRLSBaseline(d, target=eval_col)
    bw, bmu, bsd, bcols = _fit_batch_ridge(y_mat[:t_out_start], eval_col, dead_cols)
    b_last = bmu.copy()

    for t in range(t_out_start):
        row = y_mat[t]
        obs: dict[str, float | None] = {}
        for i, cname in enumerate(ch_names):
            v = row[i]
            if np.isfinite(v):
                obs[cname] = (1.0 if v > 0.5 else 0.0) if i in bin_set else float(v)
        fc.observe(t, obs)
        rls.update(row)

    eval_name = ch_names[eval_col]
    true_vals: list[float] = []
    fused_vals: list[float] = []
    frozen_vals: list[float] = []
    rls_vals: list[float] = []
    brg_vals: list[float] = []

    for t in range(t_out_start, t_out_end):
        row = y_mat[t]
        obs = {}
        for i, cname in enumerate(ch_names):
            if i in dead_set:
                continue
            v = row[i]
            if np.isfinite(v):
                obs[cname] = (1.0 if v > 0.5 else 0.0) if i in bin_set else float(v)
        fc.observe(t, obs)
        masked = row.copy()
        for dc in dead_cols:
            masked[dc] = np.nan
        r_pred = rls.predict(masked)
        if bcols:
            x_cur = np.empty(len(bcols), dtype=np.float64)
            for pos, cj in enumerate(bcols):
                if np.isfinite(row[cj]):
                    b_last[pos] = float(row[cj])
                x_cur[pos] = (b_last[pos] - bmu[pos]) / bsd[pos]
            b_pred = float(bw[0] + float(bw[1:] @ x_cur))
        else:
            b_pred = float(bw[0])

        if np.isfinite(row[eval_col]):
            pf = fc.predict(0.0, arm="coupled")[eval_name]
            pb = fc.predict(0.0, arm="base")[eval_name]
            if pf is None or pb is None:
                continue
            true_vals.append(float(row[eval_col]))
            fused_vals.append(float(pf))
            frozen_vals.append(float(pb))
            rls_vals.append(r_pred)
            brg_vals.append(b_pred)

    arr_t = np.array(true_vals)
    arr_f = np.array(fused_vals)
    arr_z = np.array(frozen_vals)
    arr_r = np.array(rls_vals)
    arr_b = np.array(brg_vals)
    mae_f = float(np.mean(np.abs(arr_f - arr_t)))
    mae_z = float(np.mean(np.abs(arr_z - arr_t)))
    mae_r = float(np.mean(np.abs(arr_r - arr_t)))
    mae_b = float(np.mean(np.abs(arr_b - arr_t)))
    rmse_f = float(np.sqrt(np.mean((arr_f - arr_t) ** 2)))
    rmse_z = float(np.sqrt(np.mean((arr_z - arr_t) ** 2)))
    gain_pct = 100.0 * (1.0 - mae_f / max(mae_z, 1e-9))
    gain_rls = 100.0 * (1.0 - mae_r / max(mae_z, 1e-9))
    gain_brg = 100.0 * (1.0 - mae_b / max(mae_z, 1e-9))
    span = float(np.max(arr_t) - np.min(arr_t))
    corr = (
        float(np.corrcoef(arr_t, arr_f)[0, 1])
        if np.std(arr_f) > 1e-9 and np.std(arr_t) > 1e-9
        else 0.0
    )
    wall_s = time.perf_counter() - t0

    n = len(true_vals)
    idx = np.linspace(0, n - 1, min(80, n)).astype(int)
    res: dict[str, Any] = {
        "name": name,
        "domain": domain,
        "unit": unit,
        "dt_label": dt_label,
        "n_steps": t_out_end - t_out_start,
        "n_dead": len(dead_cols),
        "d_total": d,
        "mae_frozen": round(mae_z, 4),
        "mae_rls": round(mae_r, 4),
        "mae_batch_ridge": round(mae_b, 4),
        "mae_fused": round(mae_f, 4),
        "rmse_frozen": round(rmse_z, 4),
        "rmse_fused": round(rmse_f, 4),
        "gain_pct": round(gain_pct, 1),
        "gain_rls_pct": round(gain_rls, 1),
        "gain_batch_ridge_pct": round(gain_brg, 1),
        "corr": round(corr, 3),
        "span": round(span, 3),
        "wall_s": round(wall_s, 3),
        "trace": {
            "x": [int(i) for i in idx],
            "true": [round(float(arr_t[i]), 3) for i in idx],
            "fused": [round(float(arr_f[i]), 3) for i in idx],
            "frozen": [round(float(arr_z[i]), 3) for i in idx],
            "rls": [round(float(arr_r[i]), 3) for i in idx],
        },
    }
    print(
        f"[{domain:12s}] {name:35s} | Frz={mae_z:5.2f} RLS={mae_r:5.2f} Brg={mae_b:5.2f} "
        f"ECHO={mae_f:5.2f}{unit:3s} ({gain_pct:+5.1f}%) | r={corr:+.2f}",
        flush=True,
    )
    return res


def sim_battery_pack(n_steps: int = 3600, seed: int = 1) -> FloatArray:
    """6 thermally coupled Li-ion cells + ambient + binary load & fan + pack voltage."""
    rng = np.random.default_rng(seed)
    y = np.zeros((n_steps, 10), dtype=np.float64)
    temps = np.full(6, 25.0)
    load = 0.0
    fan = 0.0
    soc = 0.85
    r_scale = np.array([0.85, 0.95, 1.25, 1.10, 0.95, 0.85])
    for t in range(n_steps):
        if t % 180 == 0:
            load = 1.0 if rng.random() < 0.6 else 0.0
        if t % 90 == 45 and rng.random() < 0.4:
            load = 1.0 - load
        if temps.max() > 34.0:
            fan = 1.0
        elif temps.max() < 29.0:
            fan = 0.0
        amb = 23.0 + 2.5 * np.sin(2 * np.pi * t / 2400.0)
        dt = np.zeros(6)
        for i in range(6):
            nbr = [temps[k] for k in (i - 1, i + 1) if 0 <= k < 6]
            dt[i] = (
                0.045 * r_scale[i] * load
                - 0.028 * fan * max(0.0, temps[i] - amb) / 10.0
                + 0.015 * (float(np.mean(nbr)) - temps[i])
                + 0.004 * (amb - temps[i])
                + rng.normal(0.0, 0.015)
            )
        temps = temps + dt
        soc = float(np.clip(soc - 0.0004 * load + 0.0002 * (1.0 - load), 0.15, 0.95))
        pack_v = 3.2 + 0.9 * soc - 0.18 * load + rng.normal(0.0, 0.003)
        y[t, :6] = temps + rng.normal(0.0, 0.04, size=6)
        y[t, 6] = amb
        y[t, 7] = load
        y[t, 8] = fan
        y[t, 9] = pack_v
    return y


def sim_tank_cascade(n_steps: int = 3600, seed: int = 2) -> FloatArray:
    """3 coupled fluid tanks + binary inlet pump + binary drain valve + inter-tank flow."""
    rng = np.random.default_rng(seed)
    y = np.zeros((n_steps, 6), dtype=np.float64)
    h = np.array([4.0, 3.5, 3.0])
    p_in = 0.0
    v_out = 0.0
    for t in range(n_steps):
        if h[0] < 2.2:
            p_in = 1.0
        elif h[0] > 7.5:
            p_in = 0.0
        elif t % 120 == 0:
            p_in = float(rng.random() < 0.45)

        if h[2] > 6.2:
            v_out = 1.0
        elif h[2] < 2.0:
            v_out = 0.0
        elif t % 95 == 0:
            v_out = float(rng.random() < 0.45)

        q12 = 0.012 * (h[0] - h[1])
        q23 = 0.014 * (h[1] - h[2])
        h[0] = float(np.clip(h[0] + 0.045 * p_in - q12 + rng.normal(0.0, 0.004), 0.2, 9.8))
        h[1] = float(
            np.clip(
                h[1] + q12 - q23 + 0.018 * p_in - 0.010 * v_out + rng.normal(0.0, 0.004),
                0.2,
                9.8,
            )
        )
        h[2] = float(np.clip(h[2] + q23 - 0.042 * v_out + rng.normal(0.0, 0.004), 0.2, 9.8))
        y[t] = [h[0], h[1], h[2], p_in, v_out, q12 * 100.0 + rng.normal(0.0, 0.05)]
    return y


def sim_datacenter_racks(n_steps: int = 3600, seed: int = 3) -> FloatArray:
    """4 server rack exhaust temps + cold aisle + 4 binary GPU job flags + CRAC boost."""
    rng = np.random.default_rng(seed)
    y = np.zeros((n_steps, 10), dtype=np.float64)
    tr = np.full(4, 30.0)
    jobs = np.zeros(4)
    crac = 0.0
    for t in range(n_steps):
        if t % 150 == 0:
            jobs = np.full(4, float(rng.random() < 0.55))
        if t % 50 == 25:
            j = int(rng.integers(0, 4))
            jobs[j] = 1.0 - jobs[j]
        crac = 1.0 if tr.mean() > 38.0 else (0.0 if tr.mean() < 32.0 else crac)
        tcold = 19.0 - 2.5 * crac + 0.8 * np.sin(2 * np.pi * t / 1800.0)
        for i in range(4):
            nbr = float(np.mean([tr[j] for j in range(4) if j != i]))
            tr[i] += (
                0.085 * jobs[i]
                - 0.035 * crac
                + 0.018 * (tcold - tr[i]) * 0.4
                + 0.012 * (nbr - tr[i])
                + rng.normal(0.0, 0.03)
            )
        y[t, :4] = tr + rng.normal(0.0, 0.05, size=4)
        y[t, 4] = tcold
        y[t, 5:9] = jobs
        y[t, 9] = crac
    return y


def sim_anticorrelated(n_steps: int = 3600, seed: int = 4) -> FloatArray:
    """Closed chamber: Temp rises when heater is ON while RH drops (negative correlation)."""
    rng = np.random.default_rng(seed)
    y = np.zeros((n_steps, 5), dtype=np.float64)
    temp, rh = 20.0, 52.0
    heater, dehum = 0.0, 0.0
    for t in range(n_steps):
        if t % 140 == 0:
            heater = float(rng.random() < 0.5)
        if t % 200 == 70:
            dehum = float(rng.random() < 0.4)
        amb_t = 15.0 + 3.0 * np.sin(2 * np.pi * t / 1800.0)
        temp += 0.06 * heater + 0.01 * (amb_t - temp) + rng.normal(0.0, 0.015)
        target_rh = float(np.clip(52.0 - 2.2 * (temp - 20.0) - 8.0 * dehum, 18.0, 85.0))
        rh += 0.08 * (target_rh - rh) + rng.normal(0.0, 0.08)
        dew = temp - (100.0 - rh) / 5.0
        y[t] = [temp, rh, dew, heater, dehum]
    return y


def sim_long_lag_hydronic(n_steps: int = 4200, seed: int = 5) -> FloatArray:
    """Radiant slab floor heating with a 25-step pure thermal delay."""
    rng = np.random.default_rng(seed)
    y = np.zeros((n_steps, 5), dtype=np.float64)
    ta, tb, tslab = 66.0, 67.0, 80.0
    boiler_hist = np.zeros(n_steps + 30)
    boiler = 0.0
    for t in range(n_steps):
        if ta < 65.5:
            boiler = 1.0
        elif ta > 69.5:
            boiler = 0.0
        elif t % 180 == 0:
            boiler = float(rng.random() < 0.5)
        boiler_hist[t + 25] = boiler
        b_lag = boiler_hist[t]
        tout = 32.0 + 8.0 * np.sin(2 * np.pi * t / 2400.0)
        tslab += 0.35 * boiler - 0.03 * (tslab - 68.0) + rng.normal(0.0, 0.05)
        ta += 0.045 * b_lag + 0.008 * (tb - ta) + 0.0005 * (tout - ta) + rng.normal(0.0, 0.01)
        tb += 0.035 * b_lag + 0.008 * (ta - tb) + 0.0004 * (tout - tb) + rng.normal(0.0, 0.01)
        y[t] = [ta, tb, tslab, boiler, tout]
    return y


def sim_drone_altitude(n_steps: int = 3600, seed: int = 6) -> FloatArray:
    """1D quadrotor altitude (2nd-order double integrator) with barometer and vertical velocity."""
    rng = np.random.default_rng(seed)
    y = np.zeros((n_steps, 5), dtype=np.float64)
    z, vz, sp = 10.0, 0.0, 10.0
    for t in range(n_steps):
        if t % 160 == 0:
            sp = float(rng.uniform(4.0, 22.0))
        u = float(np.clip(0.08 * (sp - z) - 0.35 * vz, -0.5, 0.5))
        boost = 1.0 if u > 0.08 else 0.0
        vz = 0.92 * vz + 0.15 * u + rng.normal(0.0, 0.01)
        z = float(np.clip(z + 0.25 * vz, 0.5, 30.0))
        baro_drift = 0.6 * np.sin(2 * np.pi * t / 1800.0)
        y[t] = [
            z + rng.normal(0.0, 0.02),
            z + baro_drift + rng.normal(0.0, 0.12),
            vz + rng.normal(0.0, 0.02),
            boost,
            sp,
        ]
    return y


def sim_uncoupled_null(n_steps: int = 3600, seed: int = 7) -> FloatArray:
    """Null safety check: target channel 0 is completely independent of channels 1..5."""
    rng = np.random.default_rng(seed)
    y = np.zeros((n_steps, 6), dtype=np.float64)
    x0 = 50.0
    others = np.full(4, 20.0)
    act = 0.0
    for t in range(n_steps):
        if t % 100 == 0:
            act = 1.0 - act
        x0 += 0.005 * (50.0 - x0) + rng.normal(0.0, 0.08)
        others += 0.06 * act - 0.02 * (others - 20.0) + rng.normal(0.0, 0.03, size=4)
        y[t, 0] = x0
        y[t, 1:5] = others
        y[t, 5] = act
    return y


def run_all() -> list[dict[str, Any]]:
    """Run all 9 synthetic domain benchmarks and return structured metrics."""
    results: list[dict[str, Any]] = []
    y_bat = sim_battery_pack()
    results.append(
        eval_stream(
            "Li-ion Pack: Cell-3 temp dead",
            "Battery",
            y_bat,
            3000,
            3600,
            dead_cols=[2],
            eval_col=2,
            unit="°C",
            binary_cols=[7, 8],
            dt_label="sec",
        )
    )
    results.append(
        eval_stream(
            "Li-ion Pack: 3 cells (2,3,4) dead",
            "Battery",
            y_bat,
            3000,
            3600,
            dead_cols=[1, 2, 3],
            eval_col=2,
            unit="°C",
            binary_cols=[7, 8],
            dt_label="sec",
        )
    )
    results.append(
        eval_stream(
            "3-Tank Cascade: Mid Tank-2 dead",
            "Fluid Tanks",
            sim_tank_cascade(),
            3000,
            3600,
            dead_cols=[1],
            eval_col=1,
            unit="m",
            binary_cols=[3, 4],
        )
    )
    results.append(
        eval_stream(
            "Data Center: Rack-2 exhaust dead",
            "Data Center",
            sim_datacenter_racks(),
            3000,
            3600,
            dead_cols=[1],
            eval_col=1,
            unit="°C",
            binary_cols=[5, 6, 7, 8, 9],
            dt_label="sec",
        )
    )
    results.append(
        eval_stream(
            "Chamber: RH dead (-corr w/ Temp)",
            "Inverse Corr",
            sim_anticorrelated(),
            3000,
            3600,
            dead_cols=[1, 2],
            eval_col=1,
            unit="%RH",
            binary_cols=[3, 4],
        )
    )
    results.append(
        eval_stream(
            "Hydronic Slab: 25-step lag Room A",
            "Long Lag",
            sim_long_lag_hydronic(),
            3600,
            4200,
            dead_cols=[0],
            eval_col=0,
            unit="°F",
            binary_cols=[3],
            dt_label="min",
        )
    )
    y_dr = sim_drone_altitude()
    results.append(
        eval_stream(
            "Drone: Lidar dead (Baro+Vz live)",
            "Robotics",
            y_dr,
            3000,
            3600,
            dead_cols=[0],
            eval_col=0,
            unit="m",
            binary_cols=[3],
        )
    )
    results.append(
        eval_stream(
            "Drone: Lidar+Baro dead (Vz+Thrust)",
            "Robotics",
            y_dr,
            3000,
            3600,
            dead_cols=[0, 1],
            eval_col=0,
            unit="m",
            binary_cols=[3],
        )
    )
    results.append(
        eval_stream(
            "Null Safety: Uncoupled random walk",
            "Null Safety",
            sim_uncoupled_null(),
            3000,
            3600,
            dead_cols=[0],
            eval_col=0,
            unit="u",
            binary_cols=[5],
        )
    )
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional path to write JSON benchmark results.",
    )
    args = ap.parse_args()
    results = run_all()
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2))
        print(f"\nSaved {args.out} ({len(results)} synthetic domain benchmarks)")


if __name__ == "__main__":
    main()
