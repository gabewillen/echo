"""Rolling-origin multi-baseline public dataset blackout benchmark for ECHO.

Evaluates ``echo.CoupledForecaster`` out of the box (zero domain hints, zero
per-dataset tuning) across 7 real-world public telemetry datasets (16 targets x
5 non-overlapping rolling-origin windows = 80 real-world sensor blackouts
spanning 1-min, 10-min, 15-min, and 1-hour cadences).

Compares 5 methods identically on every blackout window:
1. ECHO Fused        — ``CoupledForecaster.predict(0.0, arm="coupled")``
2. Frozen (LOCF)     — ``CoupledForecaster.predict(0.0, arm="base")``
3. Seasonal Naive    — last observed value shifted by one physical diurnal cycle
4. Online RLS        — standard online recursive least-squares linear regression
                       on live channels (static cross-channel baseline, no dynamics
                       or asymmetric bounds)
5. Batch Ridge (ref) — offline L2-regularized linear regression fit on the full
                       warmup window using only the channels live during blackout
                       (static linear upper-bound reference)

Usage:
    uv run python benchmarks/public_datasets.py --download
    uv run python benchmarks/public_datasets.py --data-dir /path/to/data --windows 5
"""

from __future__ import annotations

import argparse
import copy
import csv
import io
import json
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from echo import CoupledForecaster

FloatArray = npt.NDArray[np.float64]

DEFAULT_DATA_DIR = Path(__file__).resolve().parent / ".cache" / "public_datasets"

DATASET_URLS: dict[str, tuple[str, str]] = {
    "ETTm1.csv": (
        "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTm1.csv",
        "raw",
    ),
    "appliances.csv": (
        "https://raw.githubusercontent.com/LuisM78/Appliances-energy-prediction-data/master/energydata_complete.csv",
        "raw",
    ),
    "jena_climate_2009_2016.csv": (
        "https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip",
        "zip:jena_climate_2009_2016.csv",
    ),
    "AirQualityUCI.csv": (
        "https://archive.ics.uci.edu/static/public/360/air+quality.zip",
        "zip:AirQualityUCI.csv",
    ),
    "psm_train.csv": (
        "https://raw.githubusercontent.com/eBay/RANSynCoders/main/data/train.csv",
        "raw",
    ),
    "occ/datatraining.txt": (
        "https://archive.ics.uci.edu/static/public/357/occupancy+detection.zip",
        "zip:datatraining.txt",
    ),
    "wind_scada.csv": (
        "https://huggingface.co/datasets/Tejas-Anvekar/wind-turbine-scada-data/resolve/main/wind_turbine_snippet_A.csv",
        "raw",
    ),
}


def download_datasets(data_dir: Path) -> None:
    """Download any missing public datasets into ``data_dir``."""
    data_dir.mkdir(parents=True, exist_ok=True)
    for rel_path, (url, mode) in DATASET_URLS.items():
        dst = data_dir / rel_path
        if dst.exists() and dst.stat().st_size > 1024:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {rel_path} from {url} ...", flush=True)
        req = urllib.request.Request(url, headers={"User-Agent": "echo-bench/1.0"})
        with urllib.request.urlopen(req, timeout=120) as resp:  # noqa: S310
            blob = resp.read()
        if mode == "raw":
            dst.write_bytes(blob)
        elif mode.startswith("zip:"):
            member_name = mode.split(":", 1)[1]
            with zipfile.ZipFile(io.BytesIO(blob)) as zf:
                match = next(n for n in zf.namelist() if n.endswith(member_name))
                dst.write_bytes(zf.read(match))


class _OnlineRLSBaseline:
    """Standard online RLS static cross-channel regressor with forgetting & L2 ridge."""

    def __init__(self, d: int, target: int, ridge: float = 10.0, half_life: float = 10080.0):
        self.d = d
        self.target = target
        self.n_feat = d  # bias + (d - 1) other channels
        self.forget = float(np.exp(-np.log(2.0) / half_life))
        self.w = np.zeros(self.n_feat, dtype=np.float64)
        self.p = np.eye(self.n_feat, dtype=np.float64) / ridge
        self.mean = np.zeros(d, dtype=np.float64)
        self.m2 = np.ones(d, dtype=np.float64)
        self.cnt = np.zeros(d, dtype=np.int64)
        self.last = np.zeros(d, dtype=np.float64)
        self.other_idx = [i for i in range(d) if i != target]

    def _feat(self, row: FloatArray) -> FloatArray:
        phi = np.empty(self.n_feat, dtype=np.float64)
        phi[0] = 1.0
        for pos, j in enumerate(self.other_idx):
            v = row[j] if np.isfinite(row[j]) else self.last[j]
            sd = float(np.sqrt(self.m2[j] / max(int(self.cnt[j]), 1)))
            if sd < 1e-6:
                sd = 1.0
            phi[1 + pos] = float(np.clip((v - self.mean[j]) / sd, -15.0, 15.0))
        return phi

    def update(self, row: FloatArray) -> None:
        for j in range(self.d):
            v = row[j]
            if np.isfinite(v):
                self.last[j] = v
                c = int(self.cnt[j]) + 1
                self.cnt[j] = c
                delta = v - self.mean[j]
                self.mean[j] += delta / c
                self.m2[j] += delta * (v - self.mean[j])
        y = row[self.target]
        if not np.isfinite(y) or int(self.cnt[self.target]) < 20:
            return
        phi = self._feat(row)
        p_phi = self.p @ phi
        denom = self.forget + float(phi @ p_phi)
        if denom <= 1e-12:
            return
        k_gain = p_phi / denom
        err = float(y - float(self.w @ phi))
        self.w += k_gain * err
        self.p = (self.p - np.outer(k_gain, p_phi)) / self.forget

    def predict(self, row: FloatArray) -> float:
        for j in range(self.d):
            if j != self.target and np.isfinite(row[j]):
                self.last[j] = float(row[j])
        return float(self.w @ self._feat(row))


def _fit_batch_ridge(
    y_warm: FloatArray,
    eval_col: int,
    dead_cols: list[int],
    ridge: float = 10.0,
) -> tuple[FloatArray, FloatArray, FloatArray, list[int]]:
    """Offline L2-regularized linear regression trained on the full warmup window
    using ONLY the channels that remain live during the blackout."""
    dead_set = set(dead_cols) | {eval_col}
    feat_cols = [j for j in range(y_warm.shape[1]) if j not in dead_set]
    valid = np.isfinite(y_warm[:, eval_col])
    for j in feat_cols:
        valid &= np.isfinite(y_warm[:, j])
    if int(valid.sum()) < 25 or not feat_cols:
        y_fin = y_warm[np.isfinite(y_warm[:, eval_col]), eval_col]
        w = np.zeros(1 + len(feat_cols), dtype=np.float64)
        w[0] = float(np.mean(y_fin)) if len(y_fin) else 0.0
        return w, np.zeros(len(feat_cols)), np.ones(len(feat_cols)), feat_cols

    x_raw = y_warm[valid][:, feat_cols]
    y_vec = y_warm[valid, eval_col]
    mu = np.mean(x_raw, axis=0)
    sd = np.std(x_raw, axis=0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    x_std = (x_raw - mu) / sd
    design = np.column_stack([np.ones(len(y_vec), dtype=np.float64), x_std])
    reg = np.eye(design.shape[1], dtype=np.float64) * ridge
    reg[0, 0] = 0.0
    w = np.linalg.solve(design.T @ design + reg, design.T @ y_vec)
    return w, mu, sd, feat_cols


def load_csv_numeric(
    path: Path,
    skip_cols: set[int],
    max_rows: int,
    delimiter: str = ",",
    decimal: str = ".",
    missing_val: float | None = None,
) -> tuple[list[str], FloatArray]:
    """Load numeric CSV columns into a float64 matrix with NaN for missing values."""
    with path.open("r", encoding="utf-8", errors="replace") as f:
        rdr = csv.reader(f, delimiter=delimiter)
        header = [h.strip().strip('"') for h in next(rdr)]
        keep = [i for i, h in enumerate(header) if i not in skip_cols and h != ""]
        names = [header[i] for i in keep]
        rows: list[list[float]] = []
        for r in rdr:
            if len(rows) >= max_rows:
                break
            if len(r) < len(keep):
                continue
            vals: list[float] = []
            any_fin = False
            for i in keep:
                s = r[i].strip().strip('"')
                if decimal != ".":
                    s = s.replace(decimal, ".")
                try:
                    v = float(s)
                    if missing_val is not None and abs(v - missing_val) < 1e-6:
                        v = np.nan
                    else:
                        any_fin = True
                except ValueError:
                    v = np.nan
                vals.append(v)
            if any_fin:
                rows.append(vals)
    return names, np.array(rows, dtype=np.float64)


def _format_obs(
    row: FloatArray, col_names: list[str], bin_set: set[int], dead_set: set[int]
) -> dict[str, float | None]:
    obs: dict[str, float | None] = {}
    for i, cname in enumerate(col_names):
        if i in dead_set:
            continue
        v = row[i]
        if np.isfinite(v):
            obs[cname] = (1.0 if v > 0.5 else 0.0) if i in bin_set else float(v)
    return obs


def eval_dataset_targets(
    y_mat: FloatArray,
    col_names: list[str],
    targets: list[dict[str, Any]],
    *,
    origins: list[int],
    blackout_len: int,
    diurnal_period: int,
    binary_cols: list[int] | None = None,
) -> list[dict[str, Any]]:
    """Stream one dataset once, evaluating all targets across rolling blackout origins.

    At each rolling origin ``t0`` in ``origins``, the live ``CoupledForecaster``
    and per-target ``OnlineRLS`` baselines are deep-copied (strictly causal, zero
    lookahead), masked over ``[t0, t0 + blackout_len)``, and scored identically.
    """
    t_wall0 = time.perf_counter()
    _, d = y_mat.shape
    bin_set = set(binary_cols or [])
    empty_set: set[int] = set()

    fc_main = CoupledForecaster(capacity=max(32, d))
    for i, cname in enumerate(col_names):
        fc_main.register(cname, "binary" if i in bin_set else "real")

    rls_main = {
        idx: _OnlineRLSBaseline(d, int(spec["eval_col"])) for idx, spec in enumerate(targets)
    }
    per_target_windows: dict[int, list[dict[str, Any]]] = {idx: [] for idx in range(len(targets))}
    first_trace: dict[int, dict[str, Any]] = {}

    cur_t = 0
    for w_idx, t0 in enumerate(origins):
        t1 = min(len(y_mat), t0 + blackout_len)
        # Advance the live causal stream from cur_t -> t0
        for t in range(cur_t, t0):
            row = y_mat[t]
            fc_main.observe(t, _format_obs(row, col_names, bin_set, empty_set))
            for rls in rls_main.values():
                rls.update(row)
        cur_t = t0

        for idx, spec in enumerate(targets):
            dead_cols: list[int] = spec["dead_cols"]
            dead_set = set(dead_cols)
            eval_col: int = spec["eval_col"]
            eval_name = col_names[eval_col]

            fc = copy.deepcopy(fc_main)
            rls = copy.deepcopy(rls_main[idx])
            bw, bmu, bsd, bcols = _fit_batch_ridge(y_mat[:t0], eval_col, dead_cols)
            b_last = bmu.copy()

            y_true: list[float] = []
            y_fus: list[float] = []
            y_frz: list[float] = []
            y_sea: list[float] = []
            y_rls: list[float] = []
            y_brg: list[float] = []
            steps_x: list[int] = []

            for t in range(t0, t1):
                row = y_mat[t]
                fc.observe(t, _format_obs(row, col_names, bin_set, dead_set))
                masked_row = row.copy()
                for dc in dead_cols:
                    masked_row[dc] = np.nan
                rls_pred = rls.predict(masked_row)
                if bcols:
                    x_cur = np.empty(len(bcols), dtype=np.float64)
                    for pos, cj in enumerate(bcols):
                        if np.isfinite(row[cj]):
                            b_last[pos] = float(row[cj])
                        x_cur[pos] = (b_last[pos] - bmu[pos]) / bsd[pos]
                    brg_pred = float(bw[0] + float(bw[1:] @ x_cur))
                else:
                    brg_pred = float(bw[0])

                if np.isfinite(row[eval_col]):
                    pf = fc.predict(0.0, arm="coupled")[eval_name]
                    pb = fc.predict(0.0, arm="base")[eval_name]
                    if pf is None or pb is None:
                        continue
                    # Seasonal naive: most recent value at same phase before t0
                    k_back = ((t - t0) // diurnal_period) + 1
                    t_sea = t - k_back * diurnal_period
                    sea_val = (
                        float(y_mat[t_sea, eval_col])
                        if (t_sea >= 0 and np.isfinite(y_mat[t_sea, eval_col]))
                        else float(pb)
                    )
                    y_true.append(float(row[eval_col]))
                    y_fus.append(float(pf))
                    y_frz.append(float(pb))
                    y_sea.append(sea_val)
                    y_rls.append(rls_pred)
                    y_brg.append(brg_pred)
                    steps_x.append(t - t0)

            if len(y_true) < 10:
                continue
            at = np.array(y_true)
            af = np.array(y_fus)
            az = np.array(y_frz)
            as_ = np.array(y_sea)
            ar = np.array(y_rls)
            ab = np.array(y_brg)

            def _mae(a: FloatArray, b: FloatArray = at) -> float:
                return float(np.mean(np.abs(a - b)))

            def _rmse(a: FloatArray, b: FloatArray = at) -> float:
                return float(np.sqrt(np.mean((a - b) ** 2)))

            corr = (
                float(np.corrcoef(at, af)[0, 1]) if np.std(af) > 1e-9 and np.std(at) > 1e-9 else 0.0
            )
            mf, mz, ms, mr, mb = _mae(af), _mae(az), _mae(as_), _mae(ar), _mae(ab)
            per_target_windows[idx].append(
                {
                    "origin": t0,
                    "mae_fused": mf,
                    "mae_frozen": mz,
                    "mae_seasonal": ms,
                    "mae_rls": mr,
                    "mae_batch_ridge": mb,
                    "rmse_fused": _rmse(af),
                    "rmse_frozen": _rmse(az),
                    "rmse_rls": _rmse(ar),
                    "rmse_batch_ridge": _rmse(ab),
                    "gain_vs_frozen": 100.0 * (1.0 - mf / max(mz, 1e-9)),
                    "corr": corr,
                    "span": float(np.max(at) - np.min(at)),
                }
            )
            if w_idx == 0:
                n_pts = len(y_true)
                sample_i = np.linspace(0, n_pts - 1, min(80, n_pts)).astype(int)
                first_trace[idx] = {
                    "x": [int(steps_x[i]) for i in sample_i],
                    "true": [round(float(at[i]), 3) for i in sample_i],
                    "fused": [round(float(af[i]), 3) for i in sample_i],
                    "frozen": [round(float(az[i]), 3) for i in sample_i],
                    "rls": [round(float(ar[i]), 3) for i in sample_i],
                }

    wall_s = time.perf_counter() - t_wall0
    out: list[dict[str, Any]] = []
    for idx, spec in enumerate(targets):
        wins = per_target_windows[idx]
        n_w = len(wins)
        mae_f = float(np.mean([w["mae_fused"] for w in wins]))
        mae_f_std = float(np.std([w["mae_fused"] for w in wins]))
        mae_z = float(np.mean([w["mae_frozen"] for w in wins]))
        mae_s = float(np.mean([w["mae_seasonal"] for w in wins]))
        mae_r = float(np.mean([w["mae_rls"] for w in wins]))
        mae_b = float(np.mean([w["mae_batch_ridge"] for w in wins]))
        rmse_f = float(np.mean([w["rmse_fused"] for w in wins]))
        rmse_z = float(np.mean([w["rmse_frozen"] for w in wins]))
        rmse_r = float(np.mean([w["rmse_rls"] for w in wins]))
        corr_m = float(np.mean([w["corr"] for w in wins]))
        gain_mean = 100.0 * (1.0 - mae_f / max(mae_z, 1e-9))
        gain_rls = 100.0 * (1.0 - mae_r / max(mae_z, 1e-9))
        gain_sea = 100.0 * (1.0 - mae_s / max(mae_z, 1e-9))
        gain_brg = 100.0 * (1.0 - mae_b / max(mae_z, 1e-9))
        wins_vs_frz = sum(1 for w in wins if w["mae_fused"] < w["mae_frozen"])
        wins_vs_rls = sum(1 for w in wins if w["mae_fused"] < w["mae_rls"])

        rec: dict[str, Any] = {
            "name": spec["name"],
            "domain": spec["domain"],
            "source": spec["source"],
            "target": col_names[int(spec["eval_col"])],
            "unit": spec["unit"],
            "dt_label": spec["dt_label"],
            "n_windows": n_w,
            "blackout_steps": blackout_len,
            "n_dead": len(spec["dead_cols"]),
            "d_total": d,
            "mae_frozen": round(mae_z, 4),
            "mae_seasonal": round(mae_s, 4),
            "mae_rls": round(mae_r, 4),
            "mae_batch_ridge": round(mae_b, 4),
            "mae_fused": round(mae_f, 4),
            "mae_fused_std": round(mae_f_std, 4),
            "rmse_frozen": round(rmse_z, 4),
            "rmse_rls": round(rmse_r, 4),
            "rmse_fused": round(rmse_f, 4),
            "gain_pct": round(gain_mean, 1),
            "gain_seasonal_pct": round(gain_sea, 1),
            "gain_rls_pct": round(gain_rls, 1),
            "gain_batch_ridge_pct": round(gain_brg, 1),
            "wins_vs_frozen": wins_vs_frz,
            "wins_vs_rls": wins_vs_rls,
            "corr": round(corr_m, 3),
            "wall_s": round(wall_s / len(targets), 2),
            "windows": [
                {k: round(float(v), 4) if isinstance(v, float) else v for k, v in w.items()}
                for w in wins
            ],
            "trace": first_trace.get(idx, {}),
        }
        out.append(rec)
        print(
            f"[{spec['domain']:12s}] {spec['name']:38s} ({n_w}w) | "
            f"Frz={mae_z:6.2f} Sea={mae_s:6.2f} RLS={mae_r:6.2f} Brg={mae_b:6.2f} "
            f"ECHO={mae_f:6.2f}±{mae_f_std:4.2f} ({gain_mean:+5.1f}%) | "
            f"W:{wins_vs_frz}/{n_w} r={corr_m:+.2f}",
            flush=True,
        )
    return out


def _origins(start: int, stride: int, n_windows: int, max_len: int, blen: int) -> list[int]:
    return [start + k * stride for k in range(n_windows) if start + k * stride + blen <= max_len]


def run_all(data_dir: Path, n_windows: int = 5) -> list[dict[str, Any]]:
    """Run all 7 public datasets (16 targets x ``n_windows`` rolling origins)."""
    results: list[dict[str, Any]] = []

    # 1. ETTm1 (15-min, diurnal=96, blackout=480 steps = 5 days)
    names, y_ett = load_csv_numeric(data_dir / "ETTm1.csv", skip_cols={0}, max_rows=13000)
    results.extend(
        eval_dataset_targets(
            y_ett,
            names,
            [
                {
                    "name": "ETTm1: Oil Temp (OT) dead 5d",
                    "domain": "Power Grid",
                    "source": "zhouhaoyi/ETDataset (ETTm1)",
                    "dead_cols": [names.index("OT")],
                    "eval_col": names.index("OT"),
                    "unit": "°C",
                    "dt_label": "15m",
                },
                {
                    "name": "ETTm1: High Load (HUFL) dead 5d",
                    "domain": "Power Grid",
                    "source": "zhouhaoyi/ETDataset (ETTm1)",
                    "dead_cols": [names.index("HUFL")],
                    "eval_col": names.index("HUFL"),
                    "unit": "MW",
                    "dt_label": "15m",
                },
            ],
            origins=_origins(4800, 1500, n_windows, len(y_ett), 480),
            blackout_len=480,
            diurnal_period=96,
        )
    )

    # 2. UCI Appliances Energy (10-min, diurnal=144, blackout=360 steps = 60h)
    names, y_app = load_csv_numeric(
        data_dir / "appliances.csv", skip_cols={0, 27, 28}, max_rows=13500
    )
    results.extend(
        eval_dataset_targets(
            y_app,
            names,
            [
                {
                    "name": "Belgian House: Living T2 dead 60h",
                    "domain": "Building",
                    "source": "UCI Appliances Energy",
                    "dead_cols": [names.index("T2")],
                    "eval_col": names.index("T2"),
                    "unit": "°C",
                    "dt_label": "10m",
                },
                {
                    "name": "Belgian House: 3 rooms (T1-T3) dead",
                    "domain": "Building",
                    "source": "UCI Appliances Energy",
                    "dead_cols": [names.index("T1"), names.index("T2"), names.index("T3")],
                    "eval_col": names.index("T2"),
                    "unit": "°C",
                    "dt_label": "10m",
                },
                {
                    "name": "Belgian House: Kitchen RH_1 dead 60h",
                    "domain": "Building RH",
                    "source": "UCI Appliances Energy",
                    "dead_cols": [names.index("RH_1")],
                    "eval_col": names.index("RH_1"),
                    "unit": "%RH",
                    "dt_label": "10m",
                },
            ],
            origins=_origins(4500, 1600, n_windows, len(y_app), 360),
            blackout_len=360,
            diurnal_period=144,
        )
    )

    # 3. Jena Weather (10-min, 5 physical instruments: p, T, Tdew, rh, wv, blackout=360=60h)
    with (data_dir / "jena_climate_2009_2016.csv").open("r", encoding="utf-8") as f:
        rdr = csv.reader(f)
        hdr = next(rdr)
        keep_j = [1, 2, 4, 5, 12]
        j_names = [hdr[i] for i in keep_j]
        j_rows: list[list[float]] = []
        for idx_r, r in enumerate(rdr):
            if idx_r < 15000:
                continue
            if len(j_rows) >= 13500:
                break
            j_rows.append([float(r[i]) for i in keep_j])
    y_j = np.array(j_rows, dtype=np.float64)
    results.extend(
        eval_dataset_targets(
            y_j,
            j_names,
            [
                {
                    "name": "Jena Met: Temp dead 60h (5 inst)",
                    "domain": "Meteorology",
                    "source": "Max Planck Jena Weather",
                    "dead_cols": [1],
                    "eval_col": 1,
                    "unit": "°C",
                    "dt_label": "10m",
                },
                {
                    "name": "Jena Met: RH dead 60h (5 inst)",
                    "domain": "Meteorology",
                    "source": "Max Planck Jena Weather",
                    "dead_cols": [3],
                    "eval_col": 3,
                    "unit": "%RH",
                    "dt_label": "10m",
                },
            ],
            origins=_origins(4500, 1800, n_windows, len(y_j), 360),
            blackout_len=360,
            diurnal_period=144,
        )
    )

    # 4. UCI Air Quality (1-hour, diurnal=24, blackout=240 steps = 10d)
    names, y_aq = load_csv_numeric(
        data_dir / "AirQualityUCI.csv",
        skip_cols={0, 1, 4, 15, 16},
        max_rows=8500,
        delimiter=";",
        decimal=",",
        missing_val=-200.0,
    )
    results.extend(
        eval_dataset_targets(
            y_aq,
            names,
            [
                {
                    "name": "UCI AirQ: Benzene (C6H6) dead 10d",
                    "domain": "Air Quality",
                    "source": "UCI Air Quality (Italy)",
                    "dead_cols": [names.index("C6H6(GT)")],
                    "eval_col": names.index("C6H6(GT)"),
                    "unit": "ug",
                    "dt_label": "1h",
                },
                {
                    "name": "UCI AirQ: NOx dead 10d",
                    "domain": "Air Quality",
                    "source": "UCI Air Quality (Italy)",
                    "dead_cols": [names.index("NOx(GT)")],
                    "eval_col": names.index("NOx(GT)"),
                    "unit": "ppb",
                    "dt_label": "1h",
                },
            ],
            origins=_origins(3600, 750, n_windows, len(y_aq), 240),
            blackout_len=240,
            diurnal_period=24,
        )
    )

    # 5. eBay PSM (1-min, diurnal=1440, blackout=600 steps = 10h)
    names, y_psm = load_csv_numeric(data_dir / "psm_train.csv", skip_cols={0}, max_rows=14500)
    results.extend(
        eval_dataset_targets(
            y_psm,
            names,
            [
                {
                    "name": "eBay PSM: metric_4 dead 10h",
                    "domain": "Server Ops",
                    "source": "eBay PSM Production Cluster",
                    "dead_cols": [4],
                    "eval_col": 4,
                    "unit": "u",
                    "dt_label": "1m",
                },
                {
                    "name": "eBay PSM: metric_12 dead 10h",
                    "domain": "Server Ops",
                    "source": "eBay PSM Production Cluster",
                    "dead_cols": [12],
                    "eval_col": 12,
                    "unit": "u",
                    "dt_label": "1m",
                },
            ],
            origins=_origins(5000, 2000, n_windows, len(y_psm), 600),
            blackout_len=600,
            diurnal_period=1440,
        )
    )

    # 6. UCI Room Occupancy (1-min, diurnal=1440, blackout=480 steps = 8h across workdays+weekends)
    occ_names = ["Temp", "Humidity", "Light", "CO2", "Occupancy"]
    occ_rows: list[list[float]] = []
    with (data_dir / "occ" / "datatraining.txt").open("r", encoding="utf-8") as f:
        rdr = csv.reader(f)
        next(rdr)
        for r in rdr:
            occ_rows.append([float(r[2]), float(r[3]), float(r[4]), float(r[5]), float(r[7])])
    y_occ = np.array(occ_rows, dtype=np.float64)
    results.extend(
        eval_dataset_targets(
            y_occ,
            occ_names,
            [
                {
                    "name": "UCI Office: CO2 dead 8h (Occ+T+RH+Lt)",
                    "domain": "Indoor CO2",
                    "source": "UCI Occupancy Detection",
                    "dead_cols": [3],
                    "eval_col": 3,
                    "unit": "ppm",
                    "dt_label": "1m",
                },
                {
                    "name": "UCI Office: Temp dead 8h (Occ+CO2+Lt)",
                    "domain": "Indoor CO2",
                    "source": "UCI Occupancy Detection",
                    "dead_cols": [0],
                    "eval_col": 0,
                    "unit": "°C",
                    "dt_label": "1m",
                },
            ],
            origins=_origins(2500, 1100, n_windows, len(y_occ), 480),
            blackout_len=480,
            diurnal_period=1440,
            binary_cols=[4],
        )
    )

    # 7. Hugging Face Wind Turbine SCADA (10-min, diurnal=144, blackout=360 steps = 60h)
    wind_p = data_dir / "wind_scada.csv"
    with wind_p.open("r", encoding="utf-8", errors="replace") as f:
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
            if len(w_rows) >= 13500:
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
    y_w = np.array(w_rows, dtype=np.float64)
    results.extend(
        eval_dataset_targets(
            y_w,
            w_names,
            [
                {
                    "name": "HF Wind SCADA: Gen Air A dead 60h",
                    "domain": "Wind Turbine",
                    "source": "HF Tejas-Anvekar/wind-turbine-scada",
                    "dead_cols": [4],
                    "eval_col": 4,
                    "unit": "°C",
                    "dt_label": "10m",
                },
                {
                    "name": "HF Wind SCADA: Both Gen A+B dead 60h",
                    "domain": "Wind Turbine",
                    "source": "HF Tejas-Anvekar/wind-turbine-scada",
                    "dead_cols": [4, 5],
                    "eval_col": 4,
                    "unit": "°C",
                    "dt_label": "10m",
                },
                {
                    "name": "HF Wind SCADA: Hub Temp dead 60h",
                    "domain": "Wind Turbine",
                    "source": "HF Tejas-Anvekar/wind-turbine-scada",
                    "dead_cols": [7],
                    "eval_col": 7,
                    "unit": "°C",
                    "dt_label": "10m",
                },
            ],
            origins=_origins(4500, 1800, n_windows, len(y_w), 360),
            blackout_len=360,
            diurnal_period=144,
        )
    )

    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--windows", type=int, default=5, help="Rolling origins per target.")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    if args.download:
        download_datasets(args.data_dir)
    results = run_all(args.data_dir, n_windows=args.windows)
    total_w = sum(r["n_windows"] for r in results)
    wins_f = sum(r["wins_vs_frozen"] for r in results)
    wins_r = sum(r["wins_vs_rls"] for r in results)
    print(
        f"\nSUMMARY ({len(results)} targets, {total_w} rolling blackout windows): "
        f"ECHO beats Frozen in {wins_f}/{total_w} ({100.0 * wins_f / total_w:.1f}%) windows; "
        f"beats Online RLS in {wins_r}/{total_w} ({100.0 * wins_r / total_w:.1f}%) windows.",
        flush=True,
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2))
        print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
