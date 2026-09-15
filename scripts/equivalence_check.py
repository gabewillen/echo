"""Differential equivalence check: echo (pure numpy) vs the numba reference.

Not a pytest unit test (needs the cozy checkout's numba venv; unit tests must
stay hermetic). Run from the echo repo:

    PYTHONPATH=src ~/VSCode/cozy/.venv/bin/python scripts/equivalence_check.py

Each implementation trains in its OWN subprocess and writes its query surfaces
to a JSON file; the driver then compares the reports. Cross-process isolation
matters: the lab's numba kernels lower `np.dot` inside `@njit` via BLAS, whose
reduction order depends on thread scheduling - interleaving numba with the
numpy port in one process can shake one-ulp differences loose. echo itself is
pure-function deterministic (training twice in one process is bit-identical,
and isolated processes agree bit-for-bit).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

SCENARIOS: tuple[tuple[str, int, bool], ...] = (
    ("default", 620, False),
    ("labels-adjusted", 900, True),
)

_WORKER = r"""
import json, math, os, sys
import numpy as np
kind, impl, labels = sys.argv[1], sys.argv[2], sys.argv[3] == "labels"
impl = impl.replace("-numba", "")
if "echo" in sys.argv[2]:
    from echo import EnsembleForecaster, CoupledForecaster
else:
    from cozy.lab.base092b import OnlineSuite as EnsembleForecaster
    from cozy.lab.coupled4g import CoupledForecaster

_bk = os.environ.get("ECHO_BACKEND", "auto")
if kind == "ensemble":
    model = EnsembleForecaster(capacity=4, backend=_bk)
    horizons = (0, 17, 40, 240, 480)
    arms = ("candidate", "nlinear_online", "seasonal_day")
else:
    kwargs = dict(budget=0.5, lam=0.3, fast_decay=960.0, gate_alpha=0.1) if labels else {}
    if impl == "cozy":
        model = CoupledForecaster(4, **kwargs)  # the reference has no backend flag
    else:
        model = CoupledForecaster(4, backend=_bk, **kwargs)
    horizons = (0, 13, 40, 300)
    arms = ("base", "coupled")

model.register("x", "real")
model.register("y", "real")
model.register("u", "binary")
rng = np.random.default_rng(777)
level, drift = 70.0, 0.0
for t in range(900):
    if t % 6 == 0:
        drift = -0.05 if (t // 6) % 2 == 0 else 0.07
    level += drift + rng.normal(0, 0.01)
    second = 200.0 + 0.5 * np.sin(t / 90.0) + rng.normal(0, 0.02)
    model.observe(
        t,
        {
            "x": round(float(level), 3),
            "y": round(float(second + 0.02 * float(level)), 3),
            "u": int((t // 6) % 2),
        },
    )
    if t >= 620 and kind == "ensemble":
        break

def put(key, value):
    if isinstance(value, tuple):
        report[key] = float(value[1])
    elif value is None or (isinstance(value, float) and not math.isfinite(value)):
        report[key] = None
    else:
        report[key] = float(value)

report = {}
for arm in arms:
    for dt in horizons:
        out = model.predict(dt, arm)
        for name, value in out.items():
            put(f"{kind}|{arm}|{dt}|{name}", value)
if kind == "coupled":
    anchor = next(v for v in model.predict(0, "coupled").values() if v is not None)
    for hold_u in (0, 1):
        path = model.predict_from({"u": hold_u}).get("x")
        if path:
            for lag, value in path:
                put(f"path|{hold_u}|{lag}", value)
        eta = model.time_to({"u": hold_u}, "x", anchor - 0.25)
        put(f"time_to|{hold_u}", eta)
with open(sys.argv[-1], "w") as fh:
    json.dump(report, fh)
"""


def run() -> int:
    tmp = Path("/tmp")
    # the differential check needs the numba reference; either pass its python
    # interpreter as argv[1] or point ECHO_COZY_PYTHON at it (dev-only tool)
    venv_bin = (
        sys.argv[1]
        if len(sys.argv) > 1
        else os.environ.get("ECHO_COZY_PYTHON", str(Path.home() / "VSCode/cozy/.venv/bin/python"))
    )
    failures = 0
    for kind in ("ensemble", "coupled"):
        for name, _minutes, labels in SCENARIOS:
            if kind == "ensemble" and name == "labels-adjusted":
                continue  # the ensemble layer carries no per-scenario config
            reports: dict[str, dict[str, float | None]] = {}
            for impl in ("echo", "echo-numba", "cozy"):
                out = tmp / f"eq_{kind}_{name}_{impl}.json"
                env = dict(os.environ, ECHO_BACKEND="numba" if impl == "echo-numba" else "numpy")
                proc = subprocess.run(
                    [
                        venv_bin,
                        "-c",
                        _WORKER,
                        kind,
                        impl,
                        "labels" if labels else "plain",
                        str(out),
                    ],
                    capture_output=True,
                    text=True,
                    env=env,
                )
                if proc.returncode != 0:
                    stderr = proc.stderr
                    if "numba backend requested" in stderr and impl == "echo-numba":
                        print(f"[{kind}|{name}|{impl}] skipped: numba not installed in worker")
                        continue
                    print(f"[{kind}|{name}|{impl}] worker failed:\n{stderr[-800:]}")
                    failures += 1
                    continue
                reports[impl] = json.loads(out.read_text())
            for left_impl, right_impl in (
                ("echo", "cozy"),
                ("echo-numba", "cozy"),
                ("echo", "echo-numba"),
            ):
                if left_impl not in reports or right_impl not in reports:
                    continue
                keys = sorted(set(reports[left_impl]) & set(reports[right_impl]))
                worst, worst_key = 0.0, ""
                for k in keys:
                    a, b = reports[left_impl][k], reports[right_impl][k]
                    if a is None or b is None:
                        if a is not b:
                            worst, worst_key = float("inf"), k
                        continue
                    diff = abs(float(a) - float(b))
                    if diff > worst:
                        worst, worst_key = diff, k
                verdict = "PASS" if worst < 1e-6 else "FAIL"
                print(
                    f"[{kind}|{name}] {left_impl} vs {right_impl} {verdict} "
                    f"worst={worst:.3e} at {worst_key} ({len(keys)} surfaces)"
                )
                if verdict == "FAIL":
                    failures += 1
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(run())
