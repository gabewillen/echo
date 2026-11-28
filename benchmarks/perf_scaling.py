"""Latency, throughput, memory, and checkpoint scaling benchmark for ECHO.

Measures exact per-step ``observe()`` latency (median & p95), ``predict()`` /
``predict_from()`` query latency, held RAM (``state_bytes``), and compressed
``.npz`` checkpoint size across slot capacities ``d in (8, 16, 32, 64)`` for
both ``backend="numba"`` and ``backend="numpy"``.

Usage:
    uv run python -m benchmarks.perf_scaling --out benchmarks/.cache/perf.json
"""

from __future__ import annotations

import argparse
import json
import platform
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

import echo._fast as fast
from echo import CoupledForecaster


def bench_one(capacity: int, backend: str, n_warm: int = 80, n_bench: int = 200) -> dict[str, Any]:
    """Benchmark one (capacity, backend) pair after JIT/buffer warmup."""
    n_bin = max(2, capacity // 4)
    n_real = capacity - n_bin
    fc = CoupledForecaster(capacity=capacity, backend=backend)
    names: list[str] = []
    for i in range(n_real):
        nm = f"r{i}"
        fc.register(nm, "real")
        names.append(nm)
    for i in range(n_bin):
        nm = f"b{i}"
        fc.register(nm, "binary")
        names.append(nm)

    rng = np.random.default_rng(1234)
    rows: list[dict[str, float | None]] = []
    for t in range(n_warm + n_bench):
        obs: dict[str, float | None] = {}
        for i in range(n_real):
            obs[f"r{i}"] = round(
                70.0 + 3.0 * np.sin((t + i) / 30.0) + float(rng.normal(0, 0.05)), 3
            )
        for i in range(n_bin):
            obs[f"b{i}"] = 1.0 if ((t + 5 * i) % 40) < 20 else 0.0
        rows.append(obs)

    # Warmup (triggers numba compile & exits 20-step quarantine + populates fusion)
    for t in range(n_warm):
        fc.observe(t, rows[t])

    obs_ms: list[float] = []
    for k in range(n_bench):
        t0 = time.perf_counter()
        fc.observe(n_warm + k, rows[n_warm + k])
        obs_ms.append((time.perf_counter() - t0) * 1000.0)

    # Query latencies
    p0_us: list[float] = []
    p40_us: list[float] = []
    pf_us: list[float] = []
    for _ in range(100):
        t0 = time.perf_counter()
        fc.predict(0.0)
        p0_us.append((time.perf_counter() - t0) * 1e6)

        t0 = time.perf_counter()
        fc.predict(40.0)
        p40_us.append((time.perf_counter() - t0) * 1e6)

        t0 = time.perf_counter()
        fc.predict_from({"b0": 1})
        pf_us.append((time.perf_counter() - t0) * 1e6)

    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "state.npz"
        t0 = time.perf_counter()
        fc.save(ckpt)
        save_ms = (time.perf_counter() - t0) * 1000.0
        ckpt_kb = ckpt.stat().st_size / 1024.0
        t0 = time.perf_counter()
        CoupledForecaster.load(ckpt, backend=backend)
        load_ms = (time.perf_counter() - t0) * 1000.0

    med_ms = float(np.median(obs_ms))
    p95_ms = float(np.percentile(obs_ms, 95))
    steps_per_sec = 1000.0 / max(med_ms, 1e-6)
    rec = {
        "capacity": capacity,
        "backend": backend,
        "observe_p50_ms": round(med_ms, 3),
        "observe_p95_ms": round(p95_ms, 3),
        "steps_per_sec": round(steps_per_sec, 1),
        "predict0_p50_us": round(float(np.median(p0_us)), 1),
        "predict40_p50_us": round(float(np.median(p40_us)), 1),
        "predict_from_p50_us": round(float(np.median(pf_us)), 1),
        "state_bytes": int(fc.state_bytes),
        "state_mb": round(fc.state_bytes / (1024.0 * 1024.0), 3),
        "checkpoint_kb": round(ckpt_kb, 1),
        "save_ms": round(save_ms, 1),
        "load_ms": round(load_ms, 1),
    }
    print(
        f"[{backend:5s} d={capacity:2d}] observe p50={med_ms:6.3f}ms (p95={p95_ms:6.3f}ms, "
        f"{steps_per_sec:6.1f} step/s) | p0={rec['predict0_p50_us']:5.1f}us "
        f"pFrom={rec['predict_from_p50_us']:6.1f}us | "
        f"RAM={rec['state_mb']:5.2f} MB | ckpt={rec['checkpoint_kb']:6.1f} KB",
        flush=True,
    )
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    backends = ["numba", "numpy"] if fast.available() else ["numpy"]
    caps = (8, 16, 32, 64)
    rows: list[dict[str, Any]] = []
    for backend in backends:
        for cap in caps:
            # Keep numpy d=64 fast by running fewer timed steps
            n_bench = 40 if (backend == "numpy" and cap >= 64) else 150
            rows.append(bench_one(cap, backend, n_warm=60, n_bench=n_bench))

    payload = {
        "env": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "numpy": np.__version__,
            "numba_available": fast.available(),
        },
        "results": rows,
    }
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2))
        print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
