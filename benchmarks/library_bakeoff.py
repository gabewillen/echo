"""Head-to-head multi-horizon forecasting bakeoff: ECHO vs. major libraries & algorithms.

Compares ECHO (strictly online, single-pass, zero batch retraining) against
widely-used forecasting libraries and algorithms on identical test origins across
5 real public multi-sensor datasets and all 6 horizons ``h in (10, 20, 40, 120, 240, 480)``:

Online / Streaming libraries:
- **ECHO Coupled**       (``echo.CoupledForecaster``, arm="coupled")
- **ECHO Base**          (``echo.CoupledForecaster``, arm="base")
- **River HoltWinters**  (``river.time_series.HoltWinters`` additive seasonal ES)

Statistical SOTA (rolling-origin refit):
- **Nixtla StatsForecast** (``DynamicOptimizedTheta`` / ``AutoETS``)

Batch Direct Multi-Horizon ML (trained on full warmup window ``[0..t_warm)``):
- **LightGBM**           (``lightgbm.LGBMRegressor`` direct residual GBDT w/ multivariate lags)
- **scikit-learn Ridge** (``sklearn.linear_model.RidgeCV`` multivariate lag + Fourier direct head)
- **DLinear**            (Zeng et al., AAAI 2023 moving-average trend/seasonal linear decomposition)

Classical Baselines:
- **Persistence**        (raw last value ``y[t]``)
- **Seasonal Naive**     (raw value one diurnal cycle earlier ``y[t + h - P]``)

Usage (keeps echo's core dependencies numpy-only via uv --with):
    uv run --with scikit-learn --with lightgbm --with river --with statsforecast \\
        python -m benchmarks.library_bakeoff --download --out benchmarks/.cache/bakeoff.json
"""

from __future__ import annotations

import argparse
import csv
import json
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from benchmarks.public_datasets import DEFAULT_DATA_DIR, download_datasets, load_csv_numeric
from echo import CoupledForecaster

FloatArray = npt.NDArray[np.float64]
HORIZONS = (10, 20, 40, 120, 240, 480)
_LAG_OFFSETS = (0, 1, 2, 5, 10, 20, 40, 80)


def _ffill_matrix(y: FloatArray) -> FloatArray:
    """Causal forward-fill for batch/statistical library inputs that require finite values."""
    out = y.copy()
    for j in range(out.shape[1]):
        fin = np.where(np.isfinite(out[:, j]))[0]
        if len(fin) == 0:
            out[:, j] = 0.0
            continue
        out[: fin[0], j] = out[fin[0], j]
        last = out[fin[0], j]
        for t in range(fin[0] + 1, len(out)):
            if np.isfinite(out[t, j]):
                last = out[t, j]
            else:
                out[t, j] = last
    return out


def _build_tabular_features(
    y_filled: FloatArray,
    target_col: int,
    diurnal_period: int,
    indices: list[int],
) -> FloatArray:
    """Shift-invariant causal multivariate lag + rolling stats + diurnal Fourier features.

    Uses anchored deltas rather than raw non-stationary levels so batch ML
    contenders (LightGBM, scikit-learn RidgeCV) generalize cleanly across level
    drift without extrapolating raw offsets.
    """
    n = len(indices)
    d = y_filled.shape[1]
    other_cols = [j for j in range(d) if j != target_col]
    n_feat = (len(_LAG_OFFSETS) - 1) + 3 + 4 + 2 * len(other_cols)
    x = np.empty((n, n_feat), dtype=np.float64)
    p = float(max(diurnal_period, 1))
    for row_i, t in enumerate(indices):
        cur = float(y_filled[t, target_col])
        c = 0
        # Target multi-lag deltas (shift-invariant)
        for lag in _LAG_OFFSETS[1:]:
            past = float(y_filled[max(0, t - lag), target_col])
            x[row_i, c] = cur - past
            c += 1
        # Diurnal lag delta + local rolling mean delta & std (last 24 steps)
        x[row_i, c] = cur - float(y_filled[max(0, t - diurnal_period), target_col])
        win = y_filled[max(0, t - 24) : t + 1, target_col]
        x[row_i, c + 1] = float(np.mean(win)) - cur
        x[row_i, c + 2] = float(np.std(win))
        c += 3
        # Diurnal Fourier harmonics (1st and 2nd)
        ang1 = 2.0 * np.pi * (t % diurnal_period) / p
        x[row_i, c] = np.sin(ang1)
        x[row_i, c + 1] = np.cos(ang1)
        x[row_i, c + 2] = np.sin(2.0 * ang1)
        x[row_i, c + 3] = np.cos(2.0 * ang1)
        c += 4
        # Cross-channel 10-step and 40-step deltas (shift-invariant)
        for oj in other_cols:
            ov = float(y_filled[t, oj])
            x[row_i, c] = ov - float(y_filled[max(0, t - 10), oj])
            x[row_i, c + 1] = ov - float(y_filled[max(0, t - 40), oj])
            c += 2
    return x


def _run_dlinear(
    y_filled: FloatArray,
    target_col: int,
    t_warm: int,
    eval_origins: list[int],
    lookback: int = 96,
    kernel: int = 25,
) -> tuple[dict[int, dict[int, float]], float]:
    """DLinear (Zeng et al., AAAI 2023): moving-average trend + seasonal linear heads."""
    t0 = time.perf_counter()
    series = y_filled[:, target_col]
    # Causal moving average trend decomposition
    csum = np.concatenate([[0.0], np.cumsum(series)])
    trend = np.empty_like(series)
    for t in range(len(series)):
        lo = max(0, t - kernel + 1)
        trend[t] = (csum[t + 1] - csum[lo]) / (t - lo + 1)
    seasonal = series - trend

    max_h = max(HORIZONS)
    tr_idx = list(range(lookback, t_warm - max_h, 2))
    n_tr = len(tr_idx)
    x_tr = np.empty((n_tr, 2 * lookback + 1), dtype=np.float64)
    x_tr[:, 0] = 1.0
    for i, t in enumerate(tr_idx):
        anchor = series[t]
        x_tr[i, 1 : 1 + lookback] = trend[t - lookback + 1 : t + 1] - anchor
        x_tr[i, 1 + lookback :] = seasonal[t - lookback + 1 : t + 1]

    x_te = np.empty((len(eval_origins), 2 * lookback + 1), dtype=np.float64)
    x_te[:, 0] = 1.0
    for i, t in enumerate(eval_origins):
        anchor = series[t]
        x_te[i, 1 : 1 + lookback] = trend[t - lookback + 1 : t + 1] - anchor
        x_te[i, 1 + lookback :] = seasonal[t - lookback + 1 : t + 1]

    # Solve shared Gram matrix once across all 6 horizons
    gram = x_tr.T @ x_tr + 50.0 * np.eye(x_tr.shape[1], dtype=np.float64)
    gram[0, 0] -= 50.0
    preds: dict[int, dict[int, float]] = {h: {} for h in HORIZONS}
    for h in HORIZONS:
        y_tr = np.array([series[t + h] - series[t] for t in tr_idx], dtype=np.float64)
        w = np.linalg.solve(gram, x_tr.T @ y_tr)
        delta = x_te @ w
        for i, t in enumerate(eval_origins):
            preds[h][t] = float(series[t] + delta[i])
    return preds, time.perf_counter() - t0


def _run_sklearn_ridge(
    y_filled: FloatArray,
    target_col: int,
    diurnal_period: int,
    t_warm: int,
    eval_origins: list[int],
) -> tuple[dict[int, dict[int, float]], float]:
    """scikit-learn multivariate direct RidgeCV forecaster."""
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    t0 = time.perf_counter()
    max_h = max(HORIZONS)
    start = max(diurnal_period, 80)
    tr_idx = list(range(start, t_warm - max_h))
    x_tr = _build_tabular_features(y_filled, target_col, diurnal_period, tr_idx)
    x_te = _build_tabular_features(y_filled, target_col, diurnal_period, eval_origins)
    series = y_filled[:, target_col]

    preds: dict[int, dict[int, float]] = {h: {} for h in HORIZONS}
    for h in HORIZONS:
        y_tr = np.array([series[t + h] - series[t] for t in tr_idx], dtype=np.float64)
        pipe = make_pipeline(StandardScaler(), RidgeCV(alphas=(1.0, 10.0, 100.0, 1000.0)))
        pipe.fit(x_tr, y_tr)
        delta = pipe.predict(x_te)
        for i, t in enumerate(eval_origins):
            preds[h][t] = float(series[t] + float(delta[i]))
    return preds, time.perf_counter() - t0


def _run_lightgbm(
    y_filled: FloatArray,
    target_col: int,
    diurnal_period: int,
    t_warm: int,
    eval_origins: list[int],
) -> tuple[dict[int, dict[int, float]], float]:
    """LightGBM direct multi-horizon residual GBDT forecaster."""
    import lightgbm as lgb

    t0 = time.perf_counter()
    max_h = max(HORIZONS)
    start = max(diurnal_period, 80)
    tr_idx = list(range(start, t_warm - max_h))
    x_tr = _build_tabular_features(y_filled, target_col, diurnal_period, tr_idx)
    x_te = _build_tabular_features(y_filled, target_col, diurnal_period, eval_origins)
    series = y_filled[:, target_col]

    preds: dict[int, dict[int, float]] = {h: {} for h in HORIZONS}
    for h in HORIZONS:
        y_tr = np.array([series[t + h] - series[t] for t in tr_idx], dtype=np.float64)
        model = lgb.LGBMRegressor(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=20,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=4,
            verbosity=-1,
        )
        model.fit(x_tr, y_tr)
        delta = model.predict(x_te)
        for i, t in enumerate(eval_origins):
            preds[h][t] = float(series[t] + float(delta[i]))
    return preds, time.perf_counter() - t0


def _run_river_holtwinters(
    y_filled: FloatArray,
    target_col: int,
    diurnal_period: int,
    eval_origins: list[int],
) -> tuple[dict[int, dict[int, float]], float]:
    """River HoltWinters (streaming additive seasonal exponential smoothing, beta=None)."""
    from river import time_series

    t0 = time.perf_counter()
    series = y_filled[:, target_col]
    # Zero linear trend (beta=None) avoids linear extrapolation blowup over 480 steps;
    # additive seasonality matches the true physical diurnal cycle.
    model = time_series.HoltWinters(
        alpha=0.2,
        beta=1e-6,
        gamma=0.1,
        seasonality=diurnal_period,
        multiplicative=False,
    )
    eval_set = set(eval_origins)
    max_h = max(HORIZONS)
    preds: dict[int, dict[int, float]] = {h: {} for h in HORIZONS}
    t_last = max(eval_origins)
    for t in range(t_last + 1):
        model.learn_one(float(series[t]))
        if t in eval_set:
            fc = model.forecast(horizon=max_h)
            for h in HORIZONS:
                v = float(fc[h - 1])
                preds[h][t] = v if np.isfinite(v) else float(series[t])
    return preds, time.perf_counter() - t0


def _run_statsforecast_theta(
    y_filled: FloatArray,
    target_col: int,
    diurnal_period: int,
    eval_origins: list[int],
) -> tuple[dict[int, dict[int, float]], float]:
    """Nixtla StatsForecast DynamicOptimizedTheta (rolling-origin refit)."""
    from statsforecast.models import DynamicOptimizedTheta

    t0 = time.perf_counter()
    series = y_filled[:, target_col]
    max_h = max(HORIZONS)
    # StatsForecast seasonal period capped for tractability on 1-min P=1440 (use 24/96/144)
    season_len = diurnal_period if diurnal_period <= 144 else 60
    preds: dict[int, dict[int, float]] = {h: {} for h in HORIZONS}
    for t in eval_origins:
        win = series[max(0, t - 1500) : t + 1].astype(np.float64)
        model = DynamicOptimizedTheta(season_length=season_len)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fc = model.fit(win).predict(h=max_h)["mean"]
        for h in HORIZONS:
            v = float(fc[h - 1])
            preds[h][t] = v if np.isfinite(v) else float(series[t])
    return preds, time.perf_counter() - t0


def run_dataset_bakeoff(
    name: str,
    domain: str,
    y_raw: FloatArray,
    col_names: list[str],
    target_col: int,
    *,
    t_warm: int,
    t_end: int,
    diurnal_period: int,
    dt_label: str,
    unit: str,
    n_eval_origins: int = 40,
) -> dict[str, Any]:
    """Evaluate all 8 forecasters on identical ``eval_origins`` across ``h = 10..480``."""
    max_h = max(HORIZONS)
    usable_end = min(t_end, len(y_raw) - max_h - 1)
    eval_origins = np.linspace(t_warm, usable_end, n_eval_origins).astype(int).tolist()
    eval_origins = sorted(set(eval_origins))
    y_filled = _ffill_matrix(y_raw)
    target_name = col_names[target_col]

    # 1. ECHO (strictly online single-pass)
    t0 = time.perf_counter()
    d = y_raw.shape[1]
    fc = CoupledForecaster(capacity=max(32, d))
    for cname in col_names:
        fc.register(cname, "real")
    echo_c: dict[int, dict[int, float]] = {h: {} for h in HORIZONS}
    echo_b: dict[int, dict[int, float]] = {h: {} for h in HORIZONS}
    eval_set = set(eval_origins)
    for t in range(max(eval_origins) + 1):
        row = y_raw[t]
        obs = {col_names[j]: float(row[j]) for j in range(d) if np.isfinite(row[j])}
        fc.observe(t, obs)
        if t in eval_set:
            for h in HORIZONS:
                pc = fc.predict(float(h), arm="coupled")[target_name]
                pb = fc.predict(float(h), arm="base")[target_name]
                echo_c[h][t] = float(pc) if pc is not None else float(y_filled[t, target_col])
                echo_b[h][t] = float(pb) if pb is not None else float(y_filled[t, target_col])
    echo_s = time.perf_counter() - t0

    # 2. Persistence & Seasonal Naive
    persist: dict[int, dict[int, float]] = {h: {} for h in HORIZONS}
    seasonal: dict[int, dict[int, float]] = {h: {} for h in HORIZONS}
    for t in eval_origins:
        v0 = float(y_filled[t, target_col])
        for h in HORIZONS:
            persist[h][t] = v0
            ts = t + h - diurnal_period
            seasonal[h][t] = float(y_filled[ts, target_col]) if ts >= 0 else v0

    # 3. Rival libraries & algorithms
    dlin_preds, dlin_s = _run_dlinear(y_filled, target_col, t_warm, eval_origins)
    ridge_preds, ridge_s = _run_sklearn_ridge(
        y_filled, target_col, diurnal_period, t_warm, eval_origins
    )
    lgb_preds, lgb_s = _run_lightgbm(y_filled, target_col, diurnal_period, t_warm, eval_origins)
    river_preds, river_s = _run_river_holtwinters(
        y_filled, target_col, diurnal_period, eval_origins
    )
    theta_preds, theta_s = _run_statsforecast_theta(
        y_filled, target_col, diurnal_period, eval_origins
    )

    all_models: dict[str, tuple[dict[int, dict[int, float]], float, str]] = {
        "echo_coupled": (echo_c, echo_s, "online"),
        "echo_base": (echo_b, echo_s, "online"),
        "river_holtwinters": (river_preds, river_s, "online"),
        "statsforecast_theta": (theta_preds, theta_s, "rolling-stat"),
        "dlinear": (dlin_preds, dlin_s, "batch-linear"),
        "sklearn_ridge": (ridge_preds, ridge_s, "batch-ml"),
        "lightgbm": (lgb_preds, lgb_s, "batch-gbdt"),
        "seasonal_naive": (seasonal, 0.0, "baseline"),
        "persistence": (persist, 0.0, "baseline"),
    }

    # Score every model across all 6 horizons
    metrics: dict[str, Any] = {}
    persist_mae_h: dict[int, float] = {}
    for h in HORIZONS:
        errs = [
            abs(persist[h][t] - float(y_raw[t + h, target_col]))
            for t in eval_origins
            if np.isfinite(y_raw[t + h, target_col])
        ]
        persist_mae_h[h] = float(np.mean(errs))

    for mname, (mpreds, wall_s, paradigm) in all_models.items():
        per_h: dict[str, dict[str, float]] = {}
        gains: list[float] = []
        maes: list[float] = []
        rmses: list[float] = []
        for h in HORIZONS:
            abs_e = []
            sq_e = []
            for t in eval_origins:
                yt = y_raw[t + h, target_col]
                if not np.isfinite(yt):
                    continue
                diff = abs(mpreds[h][t] - float(yt))
                abs_e.append(diff)
                sq_e.append(diff * diff)
            mae = float(np.mean(abs_e))
            rmse = float(np.sqrt(np.mean(sq_e)))
            gain = 100.0 * (1.0 - mae / max(persist_mae_h[h], 1e-9))
            maes.append(mae)
            rmses.append(rmse)
            gains.append(gain)
            per_h[str(h)] = {
                "mae": round(mae, 4),
                "rmse": round(rmse, 4),
                "gain_pct": round(gain, 1),
            }
        metrics[mname] = {
            "paradigm": paradigm,
            "wall_s": round(wall_s, 2),
            "mean_mae": round(float(np.mean(maes)), 4),
            "mean_rmse": round(float(np.mean(rmses)), 4),
            "mean_gain_pct": round(float(np.mean(gains)), 1),
            "horizons": per_h,
        }

    # Export a clean h=40 live forecast trajectory across all eval_origins for plotting!
    h_plot = 40
    trace_pts = [t for t in eval_origins if np.isfinite(y_raw[t + h_plot, target_col])]
    trace = {
        "horizon": h_plot,
        "x": [int(t - eval_origins[0]) for t in trace_pts],
        "true": [round(float(y_raw[t + h_plot, target_col]), 3) for t in trace_pts],
        "echo_coupled": [round(float(echo_c[h_plot][t]), 3) for t in trace_pts],
        "lightgbm": [round(float(lgb_preds[h_plot][t]), 3) for t in trace_pts],
        "sklearn_ridge": [round(float(ridge_preds[h_plot][t]), 3) for t in trace_pts],
        "statsforecast_theta": [round(float(theta_preds[h_plot][t]), 3) for t in trace_pts],
        "river_holtwinters": [round(float(river_preds[h_plot][t]), 3) for t in trace_pts],
        "persistence": [round(float(persist[h_plot][t]), 3) for t in trace_pts],
    }

    print(
        f"[{domain:11s}] {name:24s} ({dt_label}) | "
        f"ECHO={metrics['echo_coupled']['mean_gain_pct']:+5.1f}% ({echo_s:.1f}s) | "
        f"LGB={metrics['lightgbm']['mean_gain_pct']:+5.1f}% ({lgb_s:.1f}s) | "
        f"Ridge={metrics['sklearn_ridge']['mean_gain_pct']:+5.1f}% ({ridge_s:.1f}s) | "
        f"DLin={metrics['dlinear']['mean_gain_pct']:+5.1f}% ({dlin_s:.1f}s) | "
        f"Theta={metrics['statsforecast_theta']['mean_gain_pct']:+5.1f}% ({theta_s:.1f}s) | "
        f"River={metrics['river_holtwinters']['mean_gain_pct']:+5.1f}% ({river_s:.1f}s) | "
        f"Sea={metrics['seasonal_naive']['mean_gain_pct']:+5.1f}%",
        flush=True,
    )
    return {
        "name": name,
        "domain": domain,
        "target": target_name,
        "dt_label": dt_label,
        "unit": unit,
        "t_warm": t_warm,
        "t_end": usable_end,
        "n_origins": len(eval_origins),
        "models": metrics,
        "trace_h40": trace,
    }


def run_all(data_dir: Path) -> list[dict[str, Any]]:
    """Run the 9-contender library bakeoff across 5 diverse real public datasets."""
    out: list[dict[str, Any]] = []

    # 1. ETTm1 — High Load (HUFL) & Oil Temp (OT), 15m
    names, y_ett = load_csv_numeric(data_dir / "ETTm1.csv", skip_cols={0}, max_rows=11000)
    out.append(
        run_dataset_bakeoff(
            "ETTm1: High Load (HUFL)",
            "Power Grid",
            y_ett,
            names,
            names.index("HUFL"),
            t_warm=5000,
            t_end=10000,
            diurnal_period=96,
            dt_label="15m",
            unit="MW",
        )
    )
    out.append(
        run_dataset_bakeoff(
            "ETTm1: Oil Temp (OT)",
            "Power Grid",
            y_ett,
            names,
            names.index("OT"),
            t_warm=5000,
            t_end=10000,
            diurnal_period=96,
            dt_label="15m",
            unit="°C",
        )
    )

    # 2. Belgian House — Living Room Temp T2, 10m
    names, y_app = load_csv_numeric(
        data_dir / "appliances.csv", skip_cols={0, 27, 28}, max_rows=10500
    )
    out.append(
        run_dataset_bakeoff(
            "Belgian House: Temp T2",
            "Building",
            y_app,
            names,
            names.index("T2"),
            t_warm=4500,
            t_end=9500,
            diurnal_period=144,
            dt_label="10m",
            unit="°C",
        )
    )

    # 3. Jena Weather — Temp & RH (5 physical instruments only), 10m
    with (data_dir / "jena_climate_2009_2016.csv").open("r", encoding="utf-8") as f:
        rdr = csv.reader(f)
        hdr = next(rdr)
        keep_j = [1, 2, 4, 5, 12]
        j_names = [hdr[i] for i in keep_j]
        j_rows: list[list[float]] = []
        for idx_r, r in enumerate(rdr):
            if idx_r < 15000:
                continue
            if len(j_rows) >= 11000:
                break
            j_rows.append([float(r[i]) for i in keep_j])
    y_j = np.array(j_rows, dtype=np.float64)
    out.append(
        run_dataset_bakeoff(
            "Jena Weather: Temp (T)",
            "Meteorology",
            y_j,
            j_names,
            1,
            t_warm=5000,
            t_end=10000,
            diurnal_period=144,
            dt_label="10m",
            unit="°C",
        )
    )
    out.append(
        run_dataset_bakeoff(
            "Jena Weather: RH",
            "Meteorology",
            y_j,
            j_names,
            3,
            t_warm=5000,
            t_end=10000,
            diurnal_period=144,
            dt_label="10m",
            unit="%RH",
        )
    )

    # 4. UCI Air Quality — Benzene (C6H6), 1h
    names, y_aq = load_csv_numeric(
        data_dir / "AirQualityUCI.csv",
        skip_cols={0, 1, 4, 15, 16},
        max_rows=8500,
        delimiter=";",
        decimal=",",
        missing_val=-200.0,
    )
    out.append(
        run_dataset_bakeoff(
            "UCI AirQ: Benzene C6H6",
            "Air Quality",
            y_aq,
            names,
            names.index("C6H6(GT)"),
            t_warm=3600,
            t_end=7600,
            diurnal_period=24,
            dt_label="1h",
            unit="ug",
        )
    )

    # 5. eBay PSM — Production Server metric_4, 1m
    names, y_psm = load_csv_numeric(data_dir / "psm_train.csv", skip_cols={0}, max_rows=11000)
    out.append(
        run_dataset_bakeoff(
            "eBay PSM: metric_4",
            "Server Ops",
            y_psm,
            names,
            4,
            t_warm=5000,
            t_end=10000,
            diurnal_period=1440,
            dt_label="1m",
            unit="u",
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

    print("\n=== GRAND AVERAGE ACROSS ALL 7 LIVE FORECASTING BENCHMARKS (h=10..480) ===")
    for m in (
        "echo_coupled",
        "echo_base",
        "lightgbm",
        "sklearn_ridge",
        "dlinear",
        "statsforecast_theta",
        "river_holtwinters",
        "seasonal_naive",
    ):
        avg_g = float(np.mean([r["models"][m]["mean_gain_pct"] for r in results]))
        tot_s = float(np.sum([r["models"][m]["wall_s"] for r in results]))
        paradigm = results[0]["models"][m]["paradigm"]
        print(
            f"  {m:22s} ({paradigm:12s}): mean gain = {avg_g:+5.1f}% | total time = {tot_s:5.1f}s"
        )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2))
        print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
