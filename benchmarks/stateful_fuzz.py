"""Seeded stateful Python checks for ECHO.

Run from an installed checkout with `python -m benchmarks.stateful_fuzz --cases 256`.
Replay a failure with `--seed N --cases 1`. Both backends are required by default,
or use `--backend numpy` or `--backend numba` for a single implementation.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import tempfile
import traceback
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import astuple
from pathlib import Path
from typing import cast

import numpy as np

from echo import (
    ActuatorHistory,
    ControlProducts,
    ControlSpec,
    CoupledForecaster,
    Plan,
    StateObjective,
)

_FAMILIES = ("ordinary", "dropout", "products", "continuous", "large", "tiny", "late", "sparse")

_TARGET_PATH_STEPS = 2
_MAX_FORECAST_HORIZON = 14


def _expect(error: type[Exception], operation: Callable[[], object]) -> None:
    try:
        operation()
    except error:
        return
    raise AssertionError(f"expected {error.__name__}")


def _compare(a: object, b: object, path: str = "") -> None:
    """Compare the entire structure, including missing values and non-finite results."""
    if isinstance(a, dict):
        assert isinstance(b, dict) and a.keys() == b.keys(), (path, a, b)
        left_map = cast("Mapping[object, object]", a)
        right_map = cast("Mapping[object, object]", b)
        for key in left_map:
            _compare(a=left_map[key], b=right_map[key], path=f"{path}.{key}")
    elif isinstance(a, (tuple, list)):
        left = cast("Sequence[object]", a)
        assert type(left) is type(b), (path, a, b)
        right = cast("Sequence[object]", b)
        assert len(left) == len(right), (path, a, b)
        for i, (x, y) in enumerate(zip(left, right, strict=True)):
            _compare(a=x, b=y, path=f"{path}[{i}]")
    elif isinstance(a, float):
        assert isinstance(b, float) and math.isfinite(a) and math.isfinite(b), (path, a, b)
        assert math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-9), (path, a, b)
    else:
        assert type(a) is type(b) and a == b, (path, a, b)


def _plan(
    model: CoupledForecaster,
    rng: random.Random,
    products: ControlProducts,
    continuous: bool,
    scale: float,
) -> dict[str, object]:
    horizon = rng.randint(a=3, b=12)
    cap = rng.choice((1, 3, 8, 16))
    allowed = rng.randint(a=1, b=2)
    dwell = rng.randint(a=1, b=3)
    cooling = rng.randint(a=1, b=3)
    duration = rng.randint(a=3, b=6)
    current = rng.randint(a=0, b=1)
    step = rng.randint(a=1, b=3)
    limit = rng.choice((None, 8.0 * scale, 1.0 * scale))
    spec = ControlSpec(
        min_active_dwell=dwell,
        min_inactive_cooldown=cooling,
        max_active_duration=duration,
        switch_cost=rng.choice((0.0, 0.1)),
    )
    plan = model.plan(
        states={
            "x": StateObjective(
                target=[scale * rng.uniform(a=1, b=8) for _ in range(_TARGET_PATH_STEPS)],
                hard_max=limit,
                power=1.0 if scale > 1e100 else 2.0,
            )
        },
        controls={"a": spec, "b": ControlSpec(bounds=(0, 1)) if continuous else ControlSpec()},
        actuator_state=ActuatorHistory(
            current={"a": float(current), "b": 0.0}, dwell_steps={"a": step, "b": 4}
        ),
        max_active=allowed,
        derived_controls=products.derive,
        horizon=horizon,
        max_candidates=cap,
        multi_phase=rng.choice((True, False)),
    )
    assert 1 <= plan.candidates_evaluated <= cap, plan.candidates_evaluated
    assert plan.horizon == horizon and plan.action == plan.schedule[0].controls
    assert all(phase.duration > 0 for phase in plan.schedule)
    ticks = [phase.controls for phase in plan.schedule for _ in range(phase.duration)]
    assert len(ticks) == horizon
    inputs = {name: [u[name] for u in ticks] for name in ("a", "b")}
    replay = model.rollout(products.hold(inputs))
    trajectory: list[float] = []
    for k, u in enumerate(ticks, start=1):
        a, b = u["a"], u["b"]
        assert a in (0, 1) and 0 <= b <= 1 and (continuous or b in (0, 1)), u
        assert u == {"a": a, "b": b, **products.derive({"a": a, "b": b})}
        value = plan.rollout.at(t=k)["x"]
        assert value is not None and math.isfinite(value)
        _compare(a=value, b=replay.at(t=k)["x"], path="schedule replay")
        trajectory.append(value)
        if plan.feasible:
            assert a + int(b >= 0.5) <= allowed, (u, allowed)
            if limit is not None:
                assert value <= limit + 1e-8 * max(1, abs(limit)), (value, limit)
            if a != current:
                assert step >= (dwell if current else cooling), (current, step, dwell, cooling)
                current, step = int(a), 0
            step += 1
            assert not current or step <= duration, (step, duration)
    return dict(
        action=plan.action,
        schedule=[(phase.duration, phase.controls) for phase in plan.schedule],
        candidates=plan.candidates_evaluated,
        feasible=plan.feasible,
        binding=plan.binding_constraints,
        path=trajectory,
        cost=astuple(plan.cost),
    )


def _check_plan_inputs(model: CoupledForecaster, seed: int) -> None:
    """Vary adversarial inputs independently of scale, model and dropout family."""

    def fixed(
        objective: StateObjective | None = None,
        *,
        derived_controls: Callable[[Mapping[str, float]], Mapping[str, float]] | None = None,
        exogenous: Mapping[str, float | list[float]] | None = None,
        feasible_fn: Callable[[Mapping[str, float]], bool] | None = None,
        mode_fn: Callable[[Mapping[str, float]], bool] | None = None,
        min_mode_dwell: int = 0,
    ) -> Plan:
        return model.plan(
            states={"x": objective or StateObjective(target=3, power=1)},
            controls={"a": ControlSpec(values=(0.0,))},
            u_current={"a": 0.0},
            horizon=3,
            max_candidates=2,
            derived_controls=derived_controls,
            exogenous=exogenous,
            feasible_fn=feasible_fn,
            mode_fn=mode_fn,
            min_mode_dwell=min_mode_dwell,
        )

    i = (seed // len(_FAMILIES)) % 12
    if i < 3:
        name = ("x", "a", "e")[i]
        _expect(error=ValueError, operation=lambda: fixed(derived_controls=lambda _: {name: 1.0}))
    elif i < 5:
        name = ("x", "a")[i - 3]
        _expect(error=ValueError, operation=lambda: fixed(exogenous={name: 1.0}))
    elif i == 5:
        _expect(
            error=ValueError,
            operation=lambda: fixed(exogenous={"b": 1.0}, derived_controls=lambda _: {"b": 0.0}),
        )
    elif i == 6:
        _expect(error=KeyError, operation=lambda: fixed(exogenous={"z": 1.0}))
        _expect(
            error=KeyError, operation=lambda: fixed(derived_controls=lambda _: {"replacement": 1.0})
        )
    elif i == 7:
        _expect(error=ValueError, operation=lambda: fixed(exogenous={"e": [0.0, math.nan]}))
        _expect(
            error=ValueError, operation=lambda: fixed(derived_controls=lambda _: {"b": math.inf})
        )
    elif i < 10:

        def mutate(u: Mapping[str, float]) -> bool:
            cast("dict[str, float]", u).update(x=3.0, a=1.0)
            return True

        result = fixed(feasible_fn=mutate) if i == 8 else fixed(mode_fn=mutate, min_mode_dwell=2)
        assert result.action == {"a": 0.0} and result.cost == fixed().cost
    elif i == 10:
        path = [0.0, 1.0]
        ref = fixed(objective=StateObjective(reference_channel="e", power=1), exogenous={"e": path})
        target = fixed(objective=StateObjective(target=path, power=1), exogenous={"e": path})
        assert ref.cost == target.cost
    else:
        bad = fixed(StateObjective(target=-1e160))
        assert not bad.feasible and "cost:nonfinite" in bad.binding_constraints


def _case(seed: int, backend: str, path: Path) -> dict[str, object]:
    rng = random.Random(seed)
    family = _FAMILIES[seed % len(_FAMILIES)]
    scale = rng.choice((1e-3, 0.5, 1.0, 300.0))
    if family == "large":
        scale = rng.choice((1e38, 1e45, 1e80, 1e160))
    if family == "tiny":
        scale = rng.choice((1e-9, 1e-40, 1e-160))
    continuous = family == "continuous" or rng.random() < 0.35
    pairs = family == "products" or rng.random() < 0.5
    products = ControlProducts({"ab": ("a", "b")} if pairs else {})
    horizons = tuple(
        sorted(rng.sample(population=range(1, _MAX_FORECAST_HORIZON + 1), k=rng.randint(a=1, b=4)))
    )
    model = CoupledForecaster(
        capacity=rng.choice((1, 2, 4)),
        max_capacity=6,
        backend=backend,
        horizons=horizons,
        observation_guard=rng.choice((False, True)),
        budget=rng.choice((0.0, 1.0)),
        gate_alpha=rng.choice((0.0, 0.1)),
    )
    assert model.backend == backend
    model.register(name="x")
    model.register(name="a", kind="binary")
    model.register(name="b", kind="real" if continuous else "binary", role="control")
    products.register(model)
    if family != "late":
        model.register(name="e", kind="real", role="exogenous")
    n = rng.randint(a=25, b=62)
    offset = rng.choice((0, 10_000, -10))
    x = rng.uniform(a=2, b=5)
    for k in range(n):
        if k == n // 2 and family == "late":
            before = model.predict(delta_t=1)
            model.register(name="e", kind="real", role="exogenous")
            assert all(model.predict(delta_t=1)[name] == value for name, value in before.items())
        a = float(rng.randrange(start=2))
        b = rng.random() if continuous else float(rng.randrange(start=2))
        x += 0.15 * a * b + 0.08 * (3.5 - x) + rng.uniform(a=-0.005, b=0.005)
        row: dict[str, float | None] = {"x": x * scale, "a": a, "b": b}
        if "e" in model.registry:
            row["e"] = 1 + math.sin(k / 5)
        if k > 21 and (family == "dropout" or rng.random() < 0.15):
            row["x"] = None
        if family == "sparse" and rng.random() < 0.45:
            row.pop(rng.choice(("a", "b")))
        learn = rng.choice((True, True, {"x": 0.25}, {"x": False}))
        model.observe(timestamp=offset + k, observations=products.observations(row), learn=learn)
    t = offset + n
    snapshot = model.predict(delta_t=1)
    stale = model.rollout()
    model.register(name="z", role="sink")
    _expect(error=RuntimeError, operation=lambda: stale.at(t=0))
    if len(model.registry) == 6:
        _expect(error=ValueError, operation=lambda: model.register(name="excess"))
    model.retire(name="z")
    model.register(name="replacement", role="sink")
    assert model.predict(delta_t=1)["replacement"] is None
    model.retire(name="replacement")
    assert model.predict(delta_t=1) == snapshot
    _expect(error=ValueError, operation=lambda: model.observe(timestamp=t, observations={"a": 1.5}))
    _expect(
        error=ValueError, operation=lambda: model.observe(timestamp=t, observations={"x": math.nan})
    )
    _expect(error=KeyError, operation=lambda: model.observe(timestamp=t, observations={"bad": 0.0}))
    _expect(error=ValueError, operation=lambda: model.observe(timestamp=t + 1, observations={}))
    assert model.base.count == n and model.predict(delta_t=1) == snapshot
    model.save(path)
    restored = CoupledForecaster.load(path=path, backend=backend)
    assert restored.registry == model.registry and restored.channel_roles == model.channel_roles
    assert restored.predict(delta_t=1) == snapshot
    for m in (model, restored):
        frozen = (m.base.state.labels, m.base.state.risk, m.extra.weights, m.fusion.rate_weights)
        saved = tuple(x.copy() for x in frozen)
        m.observe(
            timestamp=t,
            observations=products.observations({"a": 1, "b": 1, "x": x * scale}),
            learn=False,
        )
        for actual, old in zip(frozen, saved, strict=True):
            np.testing.assert_array_equal(actual, old)
    out: dict[str, object] = {}
    for h in (0.0, 0.5, float(horizons[0]), float(horizons[-1] + 5)):
        for arm in ("coupled", "base"):
            pred = model.predict(delta_t=h, arm=arm)
            assert pred["x"] is not None and restored.predict(delta_t=h, arm=arm) == pred
            err = model.error(delta_t=h, arm=arm)
            out[f"{arm}@{h}"] = (
                pred,
                model.skill(delta_t=h, arm=arm),
                {k: astuple(v) if v is not None else None for k, v in err.items()},
            )
    out["effective"] = model.effective_horizon()
    out["disturbance"] = {k: astuple(v) if v else None for k, v in model.disturbances().items()}
    out["faults"] = model.observation_faults()
    holds = products.hold({"a": [0, 1, 0], "b": lambda k: float((k // 2) % 2)})
    r = model.rollout(holds)
    times = [0, 1, 4.5, 7]
    out["held"] = r.sample(times)
    assert out["held"] == model.predict_from(hold=holds, at=times)
    assert r.clone().at(t=8) == r.at(t=8)
    out["uncertainty"] = r.uncertainty(t=8)
    out["plan"] = _plan(model=model, rng=rng, products=products, continuous=continuous, scale=scale)
    _check_plan_inputs(model=model, seed=seed)
    assert model.base.count == n + 1 and model.predict(delta_t=1) == restored.predict(delta_t=1)
    return out


def run(seed: int, cases: int, backend: str) -> int:
    if not __debug__:
        raise RuntimeError("stateful checks require assertions enabled")
    if seed < 0 or cases < 1:
        raise ValueError("seed must be nonnegative and cases positive")
    backends = ("numpy", "numba") if backend == "both" else (backend,)
    failures = 0
    comparisons = 0
    counts: Counter[str] = Counter()
    with (
        tempfile.TemporaryDirectory() as directory,
        np.errstate(over="raise", invalid="raise", divide="raise"),
    ):
        for case_seed in range(seed, seed + cases):
            family = _FAMILIES[case_seed % len(_FAMILIES)]
            counts[family] += 1
            results: dict[str, dict[str, object]] = {}
            for selected in backends:
                try:
                    result = _case(
                        seed=case_seed, backend=selected, path=Path(directory) / "checkpoint.npz"
                    )
                    _compare(a=result, b=result)
                    results[selected] = result
                except Exception:
                    failures += 1
                    print(
                        json.dumps(
                            dict(
                                seed=case_seed,
                                family=family,
                                backend=selected,
                                error=traceback.format_exc(limit=5),
                            )
                        ),
                        file=sys.stderr,
                        flush=True,
                    )
            if len(results) == 2:
                comparisons += 1
                try:
                    _compare(a=results["numpy"], b=results["numba"])
                except AssertionError:
                    failures += 1
                    print(
                        json.dumps(
                            dict(
                                seed=case_seed,
                                family=family,
                                backend="parity",
                                error=traceback.format_exc(limit=5),
                            )
                        ),
                        file=sys.stderr,
                        flush=True,
                    )
    print(
        json.dumps(
            dict(
                seed=seed,
                cases=cases,
                backends=backends,
                counts=counts,
                comparisons=comparisons,
                failures=failures,
            )
        ),
        flush=True,
    )
    return int(failures > 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=4100)
    parser.add_argument("--cases", type=int, default=256)
    parser.add_argument("--backend", choices=("numpy", "numba", "both"), default="both")
    options = parser.parse_args()
    raise SystemExit(run(seed=options.seed, cases=options.cases, backend=options.backend))
