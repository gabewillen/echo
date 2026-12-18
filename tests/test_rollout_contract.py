"""Public rollout contracts for the NumPy and Numba backends."""

from __future__ import annotations

import sys
from dataclasses import fields
from typing import cast

import numpy as np
import pytest

import echo
import echo._fast as acceleration
import echo.coupled as coupled
import echo.ensemble as ensemble
import echo.fusion as fusion
from echo import CoupledForecaster, Rollout


@pytest.fixture(params=["numpy", "numba"])
def model(request: pytest.FixtureRequest) -> CoupledForecaster:
    backend = str(request.param)
    if backend == "numba" and not acceleration.available():
        pytest.skip("numba unavailable")
    m = CoupledForecaster(capacity=4, width=25, horizons=(1, 5), backend=backend)
    m.register(name="x")
    m.register(name="u", kind="binary")
    m.register(name="c")
    for t in range(90):
        m.observe(timestamp=t, observations={"x": 20.0 + 0.1 * (t % 7), "u": float(t % 2)})
    return m


def _view(cursor: Rollout, t: float) -> tuple[dict[str, float | None], ...]:
    return (
        cursor.at(t=t),
        cursor.epistemic_uncertainty(t=t),
        cursor.uncertainty(t=t),
        cursor.uncertainty(t=t, epistemic=False),
    )


@pytest.mark.parametrize("replace", [False, True])
def test_deep_zero_length_forks_preserve_history(model: CoupledForecaster, replace: bool) -> None:
    ref = model.rollout(hold={"u": 1.0})
    cursor = model.rollout(hold={"u": 1.0})
    cursor.at(t=2)
    for i in range(sys.getrecursionlimit() + 10):
        cursor = cursor.fork(hold=({"x": 22.0} if i % 2 else {"u": 1.0}) if replace else None)
    if replace:
        cursor = cursor.fork(hold={"u": 1.0})
    for t in (2, 1, 3):
        assert _view(cursor=cursor, t=t) == _view(cursor=ref, t=t)


@pytest.mark.parametrize("eager", [False, True])
@pytest.mark.parametrize("query_child_first", [False, True])
def test_nested_holds_preserve_every_prefix(
    model: CoupledForecaster, eager: bool, query_child_first: bool
) -> None:
    root = model.rollout(hold={"c": [7.0, 8.0, 9.0], "u": 1.0})
    if eager:
        root.epistemic_uncertainty(t=0)
    root.at(t=3)
    child = root.fork(hold={"x": 23.0, "u": 0.0})
    child.at(t=6)
    leaf = child.fork(hold={"c": 42.0, "u": 1.0})
    if query_child_first:
        leaf.uncertainty(t=8)
    else:
        root.uncertainty(t=7)
        child.uncertainty(t=7)
    for t in (0, 2, 2.75, 3):
        assert _view(cursor=child, t=t) == _view(cursor=root, t=t) == _view(cursor=leaf, t=t)
        assert child.sample(times=[t]) == root.sample(times=[t]) == leaf.sample(times=[t])
    for t in (3.5, 4, 5.5, 6):
        assert _view(cursor=leaf, t=t) == _view(cursor=child, t=t)
        assert child.sample(times=[t]) == leaf.sample(times=[t])
    assert leaf.sample(times=[2, 3, 4, 6, 7])["c"] == [
        (2, 8.0),
        (3, 9.0),
        (4, None),
        (6, None),
        (7, 42.0),
    ]
    assert leaf.at(t=4)["c"] is None
    assert leaf.epistemic_uncertainty(t=4)["c"] is None
    assert leaf.uncertainty(t=4)["c"] is None
    assert leaf.uncertainty(t=7)["c"] == 0.0
    assert leaf.uncertainty(t=6)["x"] == 0.0
    at_three = root.epistemic_uncertainty(t=3)["x"]
    assert at_three is not None and at_three > 0.0
    assert leaf.epistemic_uncertainty(t=3.5)["x"] == at_three / 2
    assert leaf.uncertainty(t=3.5)["x"] == pytest.approx(
        float(root.uncertainty(t=3)["x"] or 0.0) / 2
    )
    assert leaf.at(t=7)["x"] is not None


def test_batch_starts_at_actual_branch_point(model: CoupledForecaster) -> None:
    parent = model.rollout(hold={"c": 7.0, "u": 1.0})
    parent.at(t=4)
    candidate = parent.fork(hold={"x": 24.0})
    d = len(model.base.binary)
    mask = np.zeros(d, dtype=np.bool_)
    mask[0] = True
    traj = np.full(shape=(1, 1, d), fill_value=24.0)
    paths, errors = parent.batch(hold_mask=mask, hold_traj=traj, phase_steps=[3])
    for k in range(4):
        assert paths[0, k, 0] == candidate.at(t=4 + k)["x"]
        assert errors[0, k, 0] == candidate.epistemic_uncertainty(t=4 + k)["x"]
    assert paths[0, 0, 2] == 7.0 and np.isnan(paths[0, 1:, 2]).all()


def test_batch_checks_broadcast_mask_shape_before_reading_values(model: CoupledForecaster) -> None:
    cursor = model.rollout()
    d = len(model.base.binary)
    traj = np.zeros(shape=(1, 1, d))
    traj[0, 0, 0] = 27.0
    # This one-byte backing store has both a wrong shape and a nonbinary
    # value. No elementwise comparison is needed to reject its dimensions.
    nonbinary = np.array(2, dtype=np.int8)
    for shape in ((1_000_000,), (1_000_000, d), (1, d, 1_000_000)):
        wrong = cast(fusion.BoolArray, np.broadcast_to(nonbinary, shape))
        with pytest.raises(ValueError, match="hold_mask must have shape"):
            cursor.batch(hold_mask=wrong, hold_traj=traj)
        with pytest.raises(ValueError, match="hold_mask must have shape"):
            echo.rollout_batch(base=cursor, hold_mask=wrong, hold_traj=traj)
    for mask in (np.ones(d, dtype=bool), np.ones((1, d), dtype=bool)):
        own, _ = cursor.batch(hold_mask=mask, hold_traj=traj)
        public, _ = echo.rollout_batch(base=cursor, hold_mask=mask, hold_traj=traj)
        assert own[0, 1, 0] == public[0, 1, 0] == 27.0
    assert cursor.steps_simulated == 0


def test_phase_lengths_are_positive_integers_and_validated_before_simulation(
    model: CoupledForecaster,
) -> None:
    r = model.rollout()
    before = r.at(t=1)
    d = len(model.base.binary)
    mask = np.zeros(d, dtype=np.bool_)
    traj = np.zeros((1, 1, d))
    boolean_length = True
    for bad in (
        [1.5],
        [boolean_length],
        ["3"],
        [np.bool_(boolean_length)],
        [1.0],
        [0],
        [-1],
        [2**90],
        np.ones((1, 1), dtype=np.int64),
    ):
        with pytest.raises(ValueError, match="phase_steps"):
            r.batch(hold_mask=mask, hold_traj=traj, phase_steps=bad)  # pyright: ignore[reportArgumentType] - invalid public input
        assert r.steps_simulated == 1 and r.at(t=1) == before
    for good in ([3], np.array([3], dtype=np.int64), np.array([3], dtype=np.uint32)):
        x, _ = r.batch(hold_mask=mask, hold_traj=traj, phase_steps=good)
        assert x.shape == (1, 4, d)


def test_registration_and_immutable_default_schedule(model: CoupledForecaster) -> None:
    cursor = model.rollout()
    original = model.predict_from(hold={})["x"]
    model.register(name="x")
    assert cursor.at(t=1)["x"] is not None
    with pytest.raises(ValueError):
        echo.LAGS[0] = 12
    with pytest.raises(ValueError):
        echo.LAGS.setflags(write=True)
    assert model.predict_from(hold={})["x"] == original
    model.register(name="additional")
    with pytest.raises(RuntimeError, match="stale"):
        cursor.fork()


def test_state_packing_uses_canonical_order(model: CoupledForecaster) -> None:
    assert tuple(f.name for f in fields(model.base.state)) == ensemble.STATE_FIELDS
    assert tuple(f.name for f in fields(model.extra)) == coupled.STATE_FIELDS
    assert tuple(f.name for f in fields(model.fusion)) == fusion.STATE_FIELDS


def test_stepped_forks_replay_binary_values_once(model: CoupledForecaster) -> None:
    calls: list[int] = []

    def schedule(k: int) -> int:
        calls.append(k)
        return k % 2

    n = sys.getrecursionlimit() + 10
    reference = model.rollout(hold={"u": schedule})
    cursor = model.rollout()
    for step in range(1, n + 1):
        cursor = cursor.fork(hold={"u": step % 2})
        cursor.at(t=step)
    for t in (n, 1, n / 2):
        assert _view(cursor=cursor, t=t) == _view(cursor=reference, t=t)
    assert calls == list(range(1, n + 1))
    branch = cursor.fork(hold={"u": schedule})
    branch.at(t=n + 3)
    branch.epistemic_uncertainty(t=n + 1)
    assert calls[n:] == [1, 2, 3]


def test_rollout_budget_precedes_allocation_and_callbacks(
    model: CoupledForecaster, monkeypatch: pytest.MonkeyPatch
) -> None:
    d = len(model.base.binary)
    limit = 65
    monkeypatch.setattr(fusion, "_ROLLOUT_BYTES", 17 * d * (limit + 1))
    calls: list[int] = []

    def schedule(k: int) -> int:
        calls.append(k)
        return 1

    r = model.rollout(hold={"u": schedule})
    assert r.max_steps == limit
    origin = r.at(t=0)
    for t in (limit + 0.1, 2**90, 2**2000):
        with pytest.raises(ValueError, match="unsupported horizon"):
            r.at(t=t)
        with pytest.raises(ValueError, match="unsupported horizon"):
            r.sample(times=[1, t])
        with pytest.raises(ValueError, match="unsupported horizon"):
            r.uncertainty(t=t)
        with pytest.raises(ValueError, match="unsupported horizon"):
            r.uncertainty(t=t, epistemic=False)
        with pytest.raises(ValueError, match="unsupported horizon"):
            r.epistemic_uncertainty(t=t)
    with pytest.raises(ValueError, match="max_steps"):
        r.time_to(name="x", level=30.0, direction="above", max_steps=limit + 1)
    with pytest.raises(ValueError, match="phase_steps"):
        r.batch(
            hold_mask=np.zeros(d, dtype=np.bool_),
            hold_traj=np.zeros((2, 2, d)),
            phase_steps=[20, 20],
        )
    with pytest.raises(ValueError, match="batch limit"):
        r.batch(hold_mask=np.zeros(d, dtype=np.bool_), hold_traj=np.zeros((2, 40, d)))
    with pytest.raises(ValueError, match="hold sequence"):
        r.fork(hold={"u": [1.0] * (limit + 1)})
    assert not calls and r.steps_simulated == 0 and r.at(t=0) == origin
    point = r.at(t=limit)
    assert r.fork().at(t=limit) == point
    assert calls == list(range(1, limit + 1))
    assert model.rollout(hold={"u": 1.0}).max_steps == limit
    model.observe(timestamp=90, observations={"x": 20.1, "u": 1.0})
    with pytest.raises(RuntimeError, match="stale"):
        r.at(t=limit + 1)


def test_unobserved_path_follows_the_hold_on_each_tick(model: CoupledForecaster) -> None:
    r = model.rollout()
    r.at(t=3)
    held = r.fork(hold={"c": 8.0})
    held.at(t=5)
    release = held.fork(hold={})
    assert release.sample(times=[0, 2, 3])["c"] is None
    assert release.sample(times=[4, 5])["c"] == [(4, 8.0), (5, 8.0)]
    assert release.sample(times=[6])["c"] is None
    for t in (0, 2, 3, 3.5, 5.5, 6):
        assert all(view["c"] is None for view in _view(cursor=release, t=t))
    for t in (4, 4.5, 5):
        assert _view(cursor=release, t=t) == _view(cursor=held, t=t)
