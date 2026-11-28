"""Public multi-sensor dataset blackout benchmark for ECHO.

Evaluates ``echo.CoupledForecaster`` out of the box (zero domain hints, zero
per-dataset tuning) across 7 real-world public telemetry datasets (16 masked
blackout tests spanning 1-min, 10-min, 15-min, and 1-hour cadences):

1. ETTm1 (Power Grid Transformer — Oil Temp & High Load, 15-min)
2. UCI Appliances Energy (Belgian Building — Room Temps & RH, 10-min)
3. Max Planck Jena Weather (5 physical instruments only — Temp & RH, 10-min)
4. UCI Air Quality (Italian Roadside Gas Sensor Array — Benzene & NOx, 1-hour)
5. eBay PSM (Production Server Telemetry — 25 metrics, 1-min)
6. UCI Room Occupancy (Office Temp & CO2 with binary Occupancy, 1-min)
7. Hugging Face Wind Turbine SCADA (Gen Air Temp A, A+B, Hub Temp, 10-min)

Usage:
    uv run python benchmarks/public_datasets.py --download
    uv run python benchmarks/public_datasets.py --data-dir /path/to/datasets --out results.json
"""

from __future__ import annotations

import argparse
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
        with urllib.request.urlopen(url, timeout=120) as resp:  # noqa: S310
            blob = resp.read()
        if mode == "raw":
            dst.write_bytes(blob)
        elif mode.startswith("zip:"):
            member_name = mode.split(":", 1)[1]
            with zipfile.ZipFile(io.BytesIO(blob)) as zf:
                match = next(n for n in zf.namelist() if n.endswith(member_name))
                dst.write_bytes(zf.read(match))


def eval_real_blackout(
    name: str,
    domain: str,
    dataset_src: str,
    y_mat: FloatArray,
    col_names: list[str],
    t_warm: int,
    t_end: int,
    dead_cols: list[int],
    eval_col: int,
    unit: str,
    dt_label: str,
    binary_cols: list[int] | None = None,
) -> dict[str, Any]:
    """Stream ``y_mat[0..t_end]`` through ``CoupledForecaster``; mask ``dead_cols``."""
    t0 = time.perf_counter()
    _, d = y_mat.shape
    bin_set = set(binary_cols or [])
    dead_set = set(dead_cols)

    fc = CoupledForecaster(capacity=max(32, d))
    for i, cname in enumerate(col_names):
        fc.register(cname, "binary" if i in bin_set else "real")

    for t in range(t_warm):
        row = y_mat[t]
        obs: dict[str, float | None] = {}
        for i, cname in enumerate(col_names):
            v = row[i]
            if np.isfinite(v):
                obs[cname] = (1.0 if v > 0.5 else 0.0) if i in bin_set else float(v)
        fc.observe(t, obs)

    eval_name = col_names[eval_col]
    true_vals: list[float] = []
    fused_vals: list[float] = []
    frozen_vals: list[float] = []
    steps_x: list[int] = []

    for t in range(t_warm, t_end):
        row = y_mat[t]
        obs = {}
        for i, cname in enumerate(col_names):
            if i in dead_set:
                continue
            v = row[i]
            if np.isfinite(v):
                obs[cname] = (1.0 if v > 0.5 else 0.0) if i in bin_set else float(v)
        fc.observe(t, obs)
        if np.isfinite(row[eval_col]):
            pf = fc.predict(0.0, arm="coupled")[eval_name]
            pb = fc.predict(0.0, arm="base")[eval_name]
            if pf is None or pb is None:
                continue
            true_vals.append(float(row[eval_col]))
            fused_vals.append(float(pf))
            frozen_vals.append(float(pb))
            steps_x.append(t - t_warm)

    arr_t = np.array(true_vals)
    arr_f = np.array(fused_vals)
    arr_z = np.array(frozen_vals)
    mae_f = float(np.mean(np.abs(arr_f - arr_t)))
    mae_z = float(np.mean(np.abs(arr_z - arr_t)))
    rmse_f = float(np.sqrt(np.mean((arr_f - arr_t) ** 2)))
    rmse_z = float(np.sqrt(np.mean((arr_z - arr_t) ** 2)))
    gain = 100.0 * (1.0 - mae_f / max(mae_z, 1e-9))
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
        "source": dataset_src,
        "target": eval_name,
        "unit": unit,
        "dt_label": dt_label,
        "warm_steps": t_warm,
        "blackout_steps": t_end - t_warm,
        "n_dead": len(dead_cols),
        "d_total": d,
        "mae_frozen": round(mae_z, 4),
        "mae_fused": round(mae_f, 4),
        "rmse_frozen": round(rmse_z, 4),
        "rmse_fused": round(rmse_f, 4),
        "gain_pct": round(gain, 1),
        "corr": round(corr, 3),
        "span": round(span, 3),
        "wall_s": round(wall_s, 2),
        "trace": {
            "x": [int(steps_x[i]) for i in idx],
            "true": [round(float(arr_t[i]), 3) for i in idx],
            "fused": [round(float(arr_f[i]), 3) for i in idx],
            "frozen": [round(float(arr_z[i]), 3) for i in idx],
        },
    }
    print(
        f"[{domain:13s}] {name:40s} | Frz={mae_z:7.3f} -> Fus={mae_f:7.3f} {unit:4s} "
        f"({gain:+6.1f}%) | r={corr:+.2f} | {wall_s:.2f}s",
        flush=True,
    )
    return res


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


def run_all(data_dir: Path) -> list[dict[str, Any]]:
    """Run all 16 public dataset blackout evaluations."""
    results: list[dict[str, Any]] = []

    # 1. ETTm1 (15-min)
    names, y_ett = load_csv_numeric(data_dir / "ETTm1.csv", skip_cols={0}, max_rows=5500)
    results.append(
        eval_real_blackout(
            "ETTm1: Oil Temp (OT) dead 5 days",
            "Power Grid",
            "zhouhaoyi/ETDataset (ETTm1)",
            y_ett,
            names,
            t_warm=4800,
            t_end=5280,
            dead_cols=[names.index("OT")],
            eval_col=names.index("OT"),
            unit="°C",
            dt_label="15m",
        )
    )
    results.append(
        eval_real_blackout(
            "ETTm1: High Load (HUFL) dead 5 days",
            "Power Grid",
            "zhouhaoyi/ETDataset (ETTm1)",
            y_ett,
            names,
            t_warm=4800,
            t_end=5280,
            dead_cols=[names.index("HUFL")],
            eval_col=names.index("HUFL"),
            unit="MW",
            dt_label="15m",
        )
    )

    # 2. UCI Appliances Energy (10-min, drop synthetic rv1/rv2)
    names, y_app = load_csv_numeric(
        data_dir / "appliances.csv", skip_cols={0, 27, 28}, max_rows=5500
    )
    results.append(
        eval_real_blackout(
            "Belgian House: Living T2 dead 60h",
            "Building",
            "UCI Appliances Energy",
            y_app,
            names,
            t_warm=4500,
            t_end=4860,
            dead_cols=[names.index("T2")],
            eval_col=names.index("T2"),
            unit="°C",
            dt_label="10m",
        )
    )
    results.append(
        eval_real_blackout(
            "Belgian House: 3 rooms (T1,T2,T3) dead",
            "Building",
            "UCI Appliances Energy",
            y_app,
            names,
            t_warm=4500,
            t_end=4860,
            dead_cols=[names.index("T1"), names.index("T2"), names.index("T3")],
            eval_col=names.index("T2"),
            unit="°C",
            dt_label="10m",
        )
    )
    results.append(
        eval_real_blackout(
            "Belgian House: Kitchen RH_1 dead 60h",
            "Building RH",
            "UCI Appliances Energy",
            y_app,
            names,
            t_warm=4500,
            t_end=4860,
            dead_cols=[names.index("RH_1")],
            eval_col=names.index("RH_1"),
            unit="%RH",
            dt_label="10m",
        )
    )

    # 3. Jena Weather Station (5 physically distinct instruments only: p, T, Tdew, rh, wv)
    with (data_dir / "jena_climate_2009_2016.csv").open("r", encoding="utf-8") as f:
        rdr = csv.reader(f)
        hdr = next(rdr)
        keep_j = [1, 2, 4, 5, 12]
        j_names = [hdr[i] for i in keep_j]
        j_rows: list[list[float]] = []
        for idx_r, r in enumerate(rdr):
            if idx_r < 15000:
                continue
            if len(j_rows) >= 5200:
                break
            j_rows.append([float(r[i]) for i in keep_j])
    y_j = np.array(j_rows, dtype=np.float64)
    results.append(
        eval_real_blackout(
            "Jena Met: Temp dead 60h (p,Tdew,RH,wv)",
            "Meteorology",
            "Max Planck Jena Weather",
            y_j,
            j_names,
            t_warm=4500,
            t_end=4860,
            dead_cols=[1],
            eval_col=1,
            unit="°C",
            dt_label="10m",
        )
    )
    results.append(
        eval_real_blackout(
            "Jena Met: RH dead 60h (p,T,Tdew,wv)",
            "Meteorology",
            "Max Planck Jena Weather",
            y_j,
            j_names,
            t_warm=4500,
            t_end=4860,
            dead_cols=[3],
            eval_col=3,
            unit="%RH",
            dt_label="10m",
        )
    )

    # 4. UCI Air Quality (1-hour, -200 missing sentinel)
    names, y_aq = load_csv_numeric(
        data_dir / "AirQualityUCI.csv",
        skip_cols={0, 1, 4, 15, 16},
        max_rows=4500,
        delimiter=";",
        decimal=",",
        missing_val=-200.0,
    )
    results.append(
        eval_real_blackout(
            "UCI AirQ: Benzene (C6H6) dead 10d",
            "Air Quality",
            "UCI Air Quality (Italy)",
            y_aq,
            names,
            t_warm=3600,
            t_end=3840,
            dead_cols=[names.index("C6H6(GT)")],
            eval_col=names.index("C6H6(GT)"),
            unit="ug",
            dt_label="1h",
        )
    )
    results.append(
        eval_real_blackout(
            "UCI AirQ: NOx sensor dead 10d",
            "Air Quality",
            "UCI Air Quality (Italy)",
            y_aq,
            names,
            t_warm=3600,
            t_end=3840,
            dead_cols=[names.index("NOx(GT)")],
            eval_col=names.index("NOx(GT)"),
            unit="ppb",
            dt_label="1h",
        )
    )

    # 5. eBay PSM (1-min, 25 production server metrics)
    names, y_psm = load_csv_numeric(data_dir / "psm_train.csv", skip_cols={0}, max_rows=6000)
    results.append(
        eval_real_blackout(
            "eBay PSM: Server metric_4 dead 10h",
            "Server Ops",
            "eBay PSM Production Cluster",
            y_psm,
            names,
            t_warm=5000,
            t_end=5600,
            dead_cols=[4],
            eval_col=4,
            unit="u",
            dt_label="1m",
        )
    )
    results.append(
        eval_real_blackout(
            "eBay PSM: Server metric_12 dead 10h",
            "Server Ops",
            "eBay PSM Production Cluster",
            y_psm,
            names,
            t_warm=5000,
            t_end=5600,
            dead_cols=[12],
            eval_col=12,
            unit="u",
            dt_label="1m",
        )
    )

    # 6. UCI Room Occupancy (1-min; drop derived HumidityRatio)
    occ_names = ["Temp", "Humidity", "Light", "CO2", "Occupancy"]
    occ_rows: list[list[float]] = []
    with (data_dir / "occ" / "datatraining.txt").open("r", encoding="utf-8") as f:
        rdr = csv.reader(f)
        next(rdr)
        for r in rdr:
            occ_rows.append([float(r[2]), float(r[3]), float(r[4]), float(r[5]), float(r[7])])
    y_occ = np.array(occ_rows, dtype=np.float64)
    results.append(
        eval_real_blackout(
            "UCI Office: CO2 dead 16h (Occ+T+RH+Lt)",
            "Indoor CO2",
            "UCI Occupancy Detection",
            y_occ,
            occ_names,
            t_warm=5500,
            t_end=6460,
            dead_cols=[3],
            eval_col=3,
            unit="ppm",
            dt_label="1m",
            binary_cols=[4],
        )
    )
    results.append(
        eval_real_blackout(
            "UCI Office: Temp dead 16h (Occ+CO2+Lt)",
            "Indoor CO2",
            "UCI Occupancy Detection",
            y_occ,
            occ_names,
            t_warm=5500,
            t_end=6460,
            dead_cols=[0],
            eval_col=0,
            unit="°C",
            dt_label="1m",
            binary_cols=[4],
        )
    )

    # 7. Hugging Face Wind Turbine SCADA (10-min, semicolon-delimited)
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
            if len(w_rows) >= 5200:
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
    results.append(
        eval_real_blackout(
            "HF Wind SCADA: Gen Air Temp A dead 60h",
            "Wind Turbine",
            "HF Tejas-Anvekar/wind-turbine-scada",
            y_w,
            w_names,
            t_warm=4500,
            t_end=4860,
            dead_cols=[4],
            eval_col=4,
            unit="°C",
            dt_label="10m",
        )
    )
    results.append(
        eval_real_blackout(
            "HF Wind SCADA: Both Gen Temps dead 60h",
            "Wind Turbine",
            "HF Tejas-Anvekar/wind-turbine-scada",
            y_w,
            w_names,
            t_warm=4500,
            t_end=4860,
            dead_cols=[4, 5],
            eval_col=4,
            unit="°C",
            dt_label="10m",
        )
    )
    results.append(
        eval_real_blackout(
            "HF Wind SCADA: Hub Temp dead 60h",
            "Wind Turbine",
            "HF Tejas-Anvekar/wind-turbine-scada",
            y_w,
            w_names,
            t_warm=4500,
            t_end=4860,
            dead_cols=[7],
            eval_col=7,
            unit="°C",
            dt_label="10m",
        )
    )

    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directory holding the public dataset CSVs.",
    )
    ap.add_argument(
        "--download",
        action="store_true",
        help="Download any missing public datasets into --data-dir before running.",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional path to write JSON benchmark results.",
    )
    args = ap.parse_args()
    if args.download:
        download_datasets(args.data_dir)
    results = run_all(args.data_dir)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2))
        print(f"\nSaved {args.out} ({len(results)} public dataset blackout benchmarks)")


if __name__ == "__main__":
    main()
