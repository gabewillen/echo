"""Exhaustive live multi-horizon forecasting benchmark for ECHO across 7 public datasets.

Sweeps BOTH forecast horizon length ``h in (10, 20, 40, 120, 240, 480)`` steps
AND cumulative online history length (cold -> multi-day -> steady-state),
evaluating live (unmasked) forecasting accuracy across all 7 public datasets:

1. ETTm1 (Power Grid, 15m)
2. UCI Appliances Energy (Belgian Building, 10m)
3. Max Planck Jena Weather (Meteorology, 10m, 5 physical instruments)
4. UCI Air Quality (Roadside Gas Array, 1h)
5. eBay PSM (Production Server Telemetry, 1m)
6. UCI Room Occupancy (Office Temp & CO2 + binary Occupancy, 1m)
7. Hugging Face Wind Turbine SCADA (10m)

Compares 5 strictly causal online forecasters at every horizon (MAE & RMSE):
1. Persistence      — last observed value at origin ``t``
2. Seasonal Naive   — observed value one physical diurnal cycle earlier
3. Online AR-RLS    — per-channel online RLS autoregressive forecaster over
                      multi-lag deltas ``(1, 2, 5, 10, 20, 40)``
4. ECHO Base        — ``CoupledForecaster.predict(h, arm="base")``
5. ECHO Coupled     — ``CoupledForecaster.predict(h, arm="coupled")``

Usage:
    uv run python -m benchmarks.forecasting_horizons --data-dir /path/to/datasets
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from benchmarks.public_datasets import DEFAULT_DATA_DIR, download_datasets, load_csv_numeric
from echo import CoupledForecaster

FloatArray = npt.NDArray[np.float64]
HORIZONS = (10, 20, 40, 120, 240, 480)
_AR_LAGS = (1, 2, 5, 10, 20, 40)


class _OnlineARRLS:
    """Strictly causal per-channel multi-horizon online AR-RLS baseline."""

    def __init__(self, horizons: tuple[int, ...] = HORIZONS, ridge: float = 20.0):
        self.horizons = horizons
        self.n_feat = 1 + len(_AR_LAGS)
        self.forget = float(np.exp(-np.log(2.0) / 4320.0))
        self.w = {h: np.zeros(self.n_feat, dtype=np.float64) for h in horizons}
        self.p = {h: np.eye(self.n_feat, dtype=np.float64) / ridge for h in horizons}
        self.hist: list[float] = []
        self.scale = 1.0
        self.pending: dict[int, dict[int, tuple[FloatArray, float]]] = {h: {} for h in horizons}

    def _feat(self, t: int, anchor: float) -> FloatArray:
        phi = np.zeros(self.n_feat, dtype=np.float64)
        phi[0] = 1.0
        for idx, lag in enumerate(_AR_LAGS):
            past = (
                self.hist[t - lag] if (t - lag >= 0 and np.isfinite(self.hist[t - lag])) else anchor
            )
            phi[1 + idx] = float(np.clip((anchor - past) / self.scale, -15.0, 15.0))
        return phi

    def step(self, t: int, val: float) -> dict[int, float]:
        self.hist.append(val)
        if t == 40:
            fin = [v for v in self.hist if np.isfinite(v)]
            if len(fin) >= 10:
                sd = float(np.std(fin))
                self.scale = max(sd, 0.05 * abs(float(np.median(fin))), 0.1)

        # Update matured horizon labels
        if np.isfinite(val):
            for h in self.horizons:
                matured = self.pending[h].pop(t, None)
                if matured is not None:
                    phi_o, anchor_o = matured
                    tgt = float(np.clip((val - anchor_o) / self.scale, -15.0, 15.0))
                    p_mat = self.p[h]
                    p_phi = p_mat @ phi_o
                    denom = self.forget + float(phi_o @ p_phi)
                    if denom > 1e-12:
                        k_g = p_phi / denom
                        err = tgt - float(self.w[h] @ phi_o)
                        self.w[h] += k_g * err
                        self.p[h] = (p_mat - np.outer(k_g, p_phi)) / self.forget

        # Issue forecasts at time t
        anchor = val
        if not np.isfinite(anchor):
            for prev in reversed(self.hist[:-1]):
                if np.isfinite(prev):
                    anchor = prev
                    break
        if not np.isfinite(anchor):
            return {h: np.nan for h in self.horizons}
        phi = self._feat(t, anchor)
        preds: dict[int, float] = {}
        for h in self.horizons:
            delta_n = float(np.clip(float(self.w[h] @ phi), -15.0, 15.0))
            preds[h] = anchor + delta_n * self.scale
            self.pending[h][t + h] = (phi, anchor)
        return preds


def eval_live_horizons(
    name: str,
    domain: str,
    y_mat: FloatArray,
    col_names: list[str],
    eval_cols: list[int],
    *,
    t_warm: int,
    t_end: int,
    diurnal_period: int,
    dt_label: str,
    unit: str,
    binary_cols: list[int] | None = None,
    eval_stride: int = 8,
    history_bins: list[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Stream live multi-sensor telemetry and score multi-horizon forecasts."""
    t0 = time.perf_counter()
    _, d = y_mat.shape
    bin_set = set(binary_cols or [])
    fc = CoupledForecaster(capacity=max(32, d))
    for i, cname in enumerate(col_names):
        fc.register(cname, "binary" if i in bin_set else "real")
    ar_models = {j: _OnlineARRLS(HORIZONS) for j in eval_cols}

    methods = ("persist", "seasonal", "ar_rls", "base", "coupled")
    abs_err: dict[str, dict[int, list[float]]] = {m: {h: [] for h in HORIZONS} for m in methods}
    sq_err: dict[str, dict[int, list[float]]] = {m: {h: [] for h in HORIZONS} for m in methods}
    bin_abs: dict[str, dict[str, dict[int, list[float]]]] = {}
    if history_bins:
        for lo_b, hi_b in history_bins:
            key = f"{lo_b}-{hi_b}"
            bin_abs[key] = {m: {h: [] for h in HORIZONS} for m in ("persist", "base", "coupled")}

    live_p0_max_err = 0.0
    start_eval = min(t_warm, history_bins[0][0]) if history_bins else t_warm

    for t in range(t_end):
        row = y_mat[t]
        obs: dict[str, float | None] = {}
        for j in range(d):
            if np.isfinite(row[j]):
                obs[col_names[j]] = (
                    (1.0 if row[j] > 0.5 else 0.0) if j in bin_set else float(row[j])
                )
        fc.observe(t, obs)
        ar_preds = {j: ar_models[j].step(t, float(row[j])) for j in eval_cols}

        if t < start_eval or (t - start_eval) % eval_stride != 0:
            continue

        if t >= t_warm:
            p0 = fc.predict(0.0, arm="coupled")
            for j in eval_cols:
                if np.isfinite(row[j]) and p0[col_names[j]] is not None:
                    admitted = float(fc.base.state.last[j])
                    if np.isfinite(admitted):
                        live_p0_max_err = max(
                            live_p0_max_err, abs(float(p0[col_names[j]]) - admitted)
                        )

        active_bin: str | None = None
        if history_bins:
            for lo_b, hi_b in history_bins:
                if lo_b <= t < hi_b:
                    active_bin = f"{lo_b}-{hi_b}"
                    break

        for h in HORIZONS:
            if t + h >= len(y_mat):
                continue
            pred_c = fc.predict(float(h), arm="coupled")
            pred_b = fc.predict(float(h), arm="base")
            for j in eval_cols:
                yt = y_mat[t + h, j]
                if not np.isfinite(yt):
                    continue
                last_v = float(row[j]) if np.isfinite(row[j]) else float(fc.base.state.last[j])
                pc = pred_c[col_names[j]]
                pb = pred_b[col_names[j]]
                pa = ar_preds[j][h]
                if not (np.isfinite(last_v) and np.isfinite(pa)) or pc is None or pb is None:
                    continue
                t_sea = t + h - diurnal_period
                sea_v = (
                    float(y_mat[t_sea, j])
                    if (t_sea >= 0 and np.isfinite(y_mat[t_sea, j]))
                    else last_v
                )
                vals = {
                    "persist": last_v,
                    "seasonal": sea_v,
                    "ar_rls": pa,
                    "base": float(pb),
                    "coupled": float(pc),
                }
                if t >= t_warm:
                    for m, pv in vals.items():
                        diff = abs(pv - float(yt))
                        abs_err[m][h].append(diff)
                        sq_err[m][h].append(diff * diff)
                if active_bin is not None:
                    for m in ("persist", "base", "coupled"):
                        bin_abs[active_bin][m][h].append(abs(vals[m] - float(yt)))

    wall_s = time.perf_counter() - t0
    horizon_stats: dict[str, dict[str, float]] = {}
    gains: dict[str, list[float]] = {m: [] for m in ("seasonal", "ar_rls", "base", "coupled")}
    for h in HORIZONS:
        mp = float(np.mean(abs_err["persist"][h]))
        entry: dict[str, float] = {
            "mae_persist": round(mp, 4),
            "rmse_persist": round(float(np.sqrt(np.mean(sq_err["persist"][h]))), 4),
        }
        for m in ("seasonal", "ar_rls", "base", "coupled"):
            mm = float(np.mean(abs_err[m][h]))
            rm = float(np.sqrt(np.mean(sq_err[m][h])))
            gm = 100.0 * (1.0 - mm / max(mp, 1e-9))
            gains[m].append(gm)
            entry[f"mae_{m}"] = round(mm, 4)
            entry[f"rmse_{m}"] = round(rm, 4)
            entry[f"gain_{m}_pct"] = round(gm, 1)
        horizon_stats[str(h)] = entry

    history_sweep: list[dict[str, Any]] = []
    if history_bins:
        for lo_b, hi_b in history_bins:
            key = f"{lo_b}-{hi_b}"
            g_b_list: list[float] = []
            g_c_list: list[float] = []
            per_h: dict[str, float] = {}
            for h in HORIZONS:
                mp = float(np.mean(bin_abs[key]["persist"][h]))
                mb = float(np.mean(bin_abs[key]["base"][h]))
                mc = float(np.mean(bin_abs[key]["coupled"][h]))
                gb = 100.0 * (1.0 - mb / max(mp, 1e-9))
                gc = 100.0 * (1.0 - mc / max(mp, 1e-9))
                g_b_list.append(gb)
                g_c_list.append(gc)
                per_h[str(h)] = round(gc, 1)
            history_sweep.append(
                {
                    "range": key,
                    "midpoint_steps": (lo_b + hi_b) // 2,
                    "mean_gain_base_pct": round(float(np.mean(g_b_list)), 1),
                    "mean_gain_coupled_pct": round(float(np.mean(g_c_list)), 1),
                    "per_horizon_coupled_pct": per_h,
                }
            )

    mean_g = {m: round(float(np.mean(gains[m])), 1) for m in gains}
    print(
        f"[{domain:12s}] {name:28s} ({dt_label}) | "
        f"Mean vs Persist: Sea={mean_g['seasonal']:+5.1f}% AR={mean_g['ar_rls']:+5.1f}% "
        f"Base={mean_g['base']:+5.1f}% Coupled={mean_g['coupled']:+5.1f}% | "
        f"h10={horizon_stats['10']['gain_coupled_pct']:+5.1f}% "
        f"h40={horizon_stats['40']['gain_coupled_pct']:+5.1f}% "
        f"h120={horizon_stats['120']['gain_coupled_pct']:+5.1f}% "
        f"h480={horizon_stats['480']['gain_coupled_pct']:+5.1f}% | {wall_s:.1f}s",
        flush=True,
    )
    return {
        "name": name,
        "domain": domain,
        "dt_label": dt_label,
        "unit": unit,
        "eval_targets": [col_names[j] for j in eval_cols],
        "mean_gain_seasonal_pct": mean_g["seasonal"],
        "mean_gain_ar_rls_pct": mean_g["ar_rls"],
        "mean_gain_base_pct": mean_g["base"],
        "mean_gain_coupled_pct": mean_g["coupled"],
        "live_p0_max_err": live_p0_max_err,
        "horizons": horizon_stats,
        "history_sweep": history_sweep,
        "wall_s": round(wall_s, 2),
    }


def run_all(data_dir: Path) -> list[dict[str, Any]]:
    """Run live multi-horizon forecasting + history-length sweeps across 7 public datasets."""
    out: list[dict[str, Any]] = []

    # 1. ETTm1 (15m, diurnal=96) — includes history-length sweep across 500..11500 steps
    names, y_ett = load_csv_numeric(data_dir / "ETTm1.csv", skip_cols={0}, max_rows=12500)
    out.append(
        eval_live_horizons(
            "ETTm1 (OT + HUFL)",
            "Power Grid",
            y_ett,
            names,
            [names.index("OT"), names.index("HUFL")],
            t_warm=5000,
            t_end=11500,
            diurnal_period=96,
            dt_label="15m",
            unit="mix",
            history_bins=[(500, 1500), (1500, 3000), (3000, 5000), (5000, 8000), (8000, 11500)],
        )
    )

    # 2. Belgian House (10m, diurnal=144) — includes history-length sweep across 500..11000 steps
    names, y_app = load_csv_numeric(
        data_dir / "appliances.csv", skip_cols={0, 27, 28}, max_rows=12000
    )
    out.append(
        eval_live_horizons(
            "Belgian House (T1, T2, T3)",
            "Building",
            y_app,
            names,
            [names.index("T1"), names.index("T2"), names.index("T3")],
            t_warm=4500,
            t_end=11000,
            diurnal_period=144,
            dt_label="10m",
            unit="°C",
            history_bins=[(500, 1500), (1500, 3000), (3000, 5000), (5000, 8000), (8000, 11000)],
        )
    )

    # 3. Jena Weather (10m, 5 physical instruments, diurnal=144)
    with (data_dir / "jena_climate_2009_2016.csv").open("r", encoding="utf-8") as f:
        rdr = csv.reader(f)
        hdr = next(rdr)
        keep_j = [1, 2, 4, 5, 12]
        j_names = [hdr[i] for i in keep_j]
        j_rows: list[list[float]] = []
        for idx_r, r in enumerate(rdr):
            if idx_r < 15000:
                continue
            if len(j_rows) >= 12000:
                break
            j_rows.append([float(r[i]) for i in keep_j])
    out.append(
        eval_live_horizons(
            "Jena Weather (T + RH)",
            "Meteorology",
            np.array(j_rows, dtype=np.float64),
            j_names,
            [1, 3],
            t_warm=5000,
            t_end=11000,
            diurnal_period=144,
            dt_label="10m",
            unit="mix",
            history_bins=[(500, 1500), (1500, 3000), (3000, 5000), (5000, 8000), (8000, 11000)],
        )
    )

    # 4. UCI Air Quality (1h, diurnal=24)
    names, y_aq = load_csv_numeric(
        data_dir / "AirQualityUCI.csv",
        skip_cols={0, 1, 4, 15, 16},
        max_rows=8500,
        delimiter=";",
        decimal=",",
        missing_val=-200.0,
    )
    out.append(
        eval_live_horizons(
            "UCI AirQ (C6H6 + NOx)",
            "Air Quality",
            y_aq,
            names,
            [names.index("C6H6(GT)"), names.index("NOx(GT)")],
            t_warm=3600,
            t_end=7800,
            diurnal_period=24,
            dt_label="1h",
            unit="mix",
        )
    )

    # 5. eBay PSM (1m, diurnal=1440)
    names, y_psm = load_csv_numeric(data_dir / "psm_train.csv", skip_cols={0}, max_rows=12000)
    out.append(
        eval_live_horizons(
            "eBay PSM (metric_4, metric_12)",
            "Server Ops",
            y_psm,
            names,
            [4, 12],
            t_warm=5000,
            t_end=11000,
            diurnal_period=1440,
            dt_label="1m",
            unit="u",
            history_bins=[(500, 1500), (1500, 3000), (3000, 5000), (5000, 8000), (8000, 11000)],
        )
    )

    # 6. UCI Room Occupancy (1m, diurnal=1440, binary Occupancy)
    occ_names = ["Temp", "Humidity", "Light", "CO2", "Occupancy"]
    occ_rows: list[list[float]] = []
    with (data_dir / "occ" / "datatraining.txt").open("r", encoding="utf-8") as f:
        rdr = csv.reader(f)
        next(rdr)
        for r in rdr:
            occ_rows.append([float(r[2]), float(r[3]), float(r[4]), float(r[5]), float(r[7])])
    out.append(
        eval_live_horizons(
            "UCI Office (Temp + CO2)",
            "Indoor CO2",
            np.array(occ_rows, dtype=np.float64),
            occ_names,
            [0, 3],
            t_warm=3000,
            t_end=7500,
            diurnal_period=1440,
            dt_label="1m",
            unit="mix",
            binary_cols=[4],
        )
    )

    # 7. HF Wind Turbine SCADA (10m, diurnal=144)
    with (data_dir / "wind_scada.csv").open("r", encoding="utf-8", errors="replace") as f:
        rdr = csv.reader(f, delimiter=";")
        whdr = [h.strip() for h in next(rdr)]
        want = [
            "Active power HV grid (avg)",
            "Ambient temperature (avg)",
            "Generator angle speed (avg)",
            "Board temperature (avg)",
            "Generator cooling air temperature A (avg)",
            "Generator cooling air temperature B (avg)",
            "Nacelle outside temperature (avg)",
            "Hub temperature (avg)",
            "Water temperature flow TT1 (avg)",
            "Gearbox oil pressure input 1 (avg)",
            "Hydraulic pressure Aggregate System pressure (avg)",
            "Nacelle air pressure (avg)",
        ]
        w_idx = [whdr.index(c) for c in want if c in whdr]
        w_names = [whdr[i].replace(" (avg)", "") for i in w_idx]
        w_rows: list[list[float]] = []
        for r in rdr:
            if len(w_rows) >= 12000:
                break
            if len(r) <= max(w_idx):
                continue
            vals: list[float] = []
            for i in w_idx:
                try:
                    vals.append(float(r[i]))
                except ValueError:
                    vals.append(np.nan)
            w_rows.append(vals)
    out.append(
        eval_live_horizons(
            "HF Wind SCADA (GenA + Hub)",
            "Wind Turbine",
            np.array(w_rows, dtype=np.float64),
            w_names,
            [4, 7],
            t_warm=5000,
            t_end=11000,
            diurnal_period=144,
            dt_label="10m",
            unit="°C",
        )
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    if args.download:
        download_datasets(args.data_dir)
    results = run_all(args.data_dir)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2))
        print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
