"""Run the planner latency and lazy-rollout speed checks on an idle runner.

Use Python 3.13 on an Apple Silicon macOS runner with single-threaded BLAS.
Use `python -m benchmarks.control_latency --backend numba` for the warmed
fast path and `--backend numpy` for the fallback. Each run reports its host,
timing medians and pass limits as JSON and exits nonzero on a missed limit.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import time

import numpy as np

from echo import ControlSpec, CoupledForecaster, StateObjective

_PLAN_STATES = 6
_PLAN_CONTROLS = 5
_PLAN_TRAINING_STEPS = 300
_FIRST_EXOGENOUS_SLOT = 2
_FIRST_STATE_SLOT = 4

_PLAN_SAMPLES = 15
_ROLLOUT_SAMPLES = 5
_FIRST_SINK_SLOT = 8
_MIN_SPEEDUP = 4.0
_FAILURE_EXIT_CODE = 1


def _plan_latency_ms(backend: str) -> float:
    m = CoupledForecaster(capacity=_PLAN_STATES + _PLAN_CONTROLS + 1, backend=backend)
    for i in range(_PLAN_STATES):
        m.register(name=f"z{i}", kind="real", role="state")
    for i in range(_PLAN_CONTROLS):
        m.register(name=f"c{i}", kind="binary", role="control")
    m.register(name="exo", kind="real", role="exogenous")

    rng = np.random.default_rng(seed=2026)
    z = np.full(shape=_PLAN_STATES, fill_value=20.0, dtype=np.float64)
    for t in range(_PLAN_TRAINING_STEPS):
        exo = 10.0 + 5.0 * math.sin(2.0 * math.pi * t / 180.0)
        c = np.array(
            [float((t // (11 + 3 * i)) % 2) for i in range(_PLAN_CONTROLS)], dtype=np.float64
        )
        for i in range(_PLAN_STATES):
            drive = 0.25 * c[i] if i < _PLAN_CONTROLS else 0.15 * c[0]
            neigh = 0.01 * (z[(i + 1) % _PLAN_STATES] - z[i])
            z[i] += drive + neigh + 0.01 * (exo - z[i]) + float(rng.normal(loc=0.0, scale=0.005))
        obs: dict[str, float | None] = {"exo": round(exo, ndigits=4)}
        for i in range(_PLAN_STATES):
            obs[f"z{i}"] = round(float(z[i]), ndigits=4)
        for i in range(_PLAN_CONTROLS):
            obs[f"c{i}"] = float(c[i])
        m.observe(timestamp=t, observations=obs)

    states = {
        f"z{i}": StateObjective(target=float(z[i]) + (2.0 if i % 2 == 0 else -1.0))
        for i in range(_PLAN_STATES)
    }
    controls = {
        f"c{i}": ControlSpec(effort_cost=0.05, switch_cost=0.5) for i in range(_PLAN_CONTROLS)
    }
    u_cur = {f"c{i}": 0.0 for i in range(_PLAN_CONTROLS)}

    def plan() -> None:
        m.plan(states=states, controls=controls, u_current=u_cur, horizon=30)

    plan()
    samples: list[float] = []
    for _ in range(_PLAN_SAMPLES):
        started = time.perf_counter()
        plan()
        samples.append((time.perf_counter() - started) * 1000.0)
    return statistics.median(samples)


def _rollout_model(backend: str, d: int, steps: int) -> CoupledForecaster:
    rng = np.random.default_rng(seed=91)
    m = CoupledForecaster(capacity=d, backend=backend)
    for i in range(d):
        if i < _FIRST_EXOGENOUS_SLOT:
            m.register(name=f"c{i}", kind="binary" if i == 0 else "real", role="control")
        elif i < _FIRST_STATE_SLOT:
            m.register(name=f"c{i}", kind="real", role="exogenous")
        elif i < _FIRST_SINK_SLOT:
            m.register(name=f"c{i}", kind="real", role="state")
        else:
            m.register(name=f"c{i}", kind="real", role="sink")
    for t in range(steps):
        obs: dict[str, float] = {
            "c0": float((t // 10) % 2),
            "c1": 80.0 if (t // 14) % 2 else 15.0,
        }
        for i in range(_FIRST_EXOGENOUS_SLOT, d):
            obs[f"c{i}"] = float(
                20.0 + 0.25 * i + 0.8 * math.sin(0.06 * t + i) + 0.04 * float(rng.normal())
            )
        m.observe(timestamp=t, observations=obs)
    return m


def _rollout_speedup() -> float:
    model = _rollout_model(backend="numba", d=48, steps=110)
    horizon = 120
    model.rollout(hold={"c0": 1.0}).at(t=horizon)
    model.rollout(hold={"c0": 1.0}).uncertainty(t=horizon)
    lazy: list[float] = []
    eager: list[float] = []
    for sample in range(_ROLLOUT_SAMPLES):
        hold = {"c0": float(sample % 2)}
        started = time.perf_counter()
        model.rollout(hold=hold).at(t=horizon)
        lazy.append(time.perf_counter() - started)
        started = time.perf_counter()
        model.rollout(hold=hold).uncertainty(t=horizon)
        eager.append(time.perf_counter() - started)
    return statistics.median(eager) / statistics.median(lazy)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("numpy", "numba"), required=True)
    backend = parser.parse_args().backend
    budget_ms = 50.0 if backend == "numba" else 5000.0
    latency_ms = _plan_latency_ms(backend=backend)
    speedup = _rollout_speedup() if backend == "numba" else None
    passed = latency_ms < budget_ms and (speedup is None or speedup >= _MIN_SPEEDUP)
    print(
        json.dumps(
            {
                "platform": platform.platform(),
                "python": platform.python_version(),
                "numpy": np.__version__,
                "backend": backend,
                "planner_samples": _PLAN_SAMPLES,
                "planner_median_ms": latency_ms,
                "planner_limit_ms": budget_ms,
                "rollout_samples": _ROLLOUT_SAMPLES if speedup is not None else 0,
                "rollout_speedup": speedup,
                "minimum_speedup": _MIN_SPEEDUP if speedup is not None else None,
                "passed": passed,
            }
        )
    )
    if not passed:
        raise SystemExit(_FAILURE_EXIT_CODE)


if __name__ == "__main__":
    main()
