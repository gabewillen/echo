"""Crossing and option contracts shared by streaming and cached rollouts."""

from __future__ import annotations

import math
import sys
from collections.abc import Iterator, Mapping, Sequence
from fractions import Fraction
from typing import cast

import numpy as np
import numpy.typing as npt
import pytest

from echo import CoupledForecaster, Rollout, first_passage, rollout_batch
from echo import _fast as acceleration
from echo.fusion import DEFAULT_KNOTS, HoldValue

_BACKENDS = ("numpy", "numba") if acceleration.available() else ("numpy",)


@pytest.fixture(scope="module", params=_BACKENDS)
def model(request: pytest.FixtureRequest) -> CoupledForecaster:
    model = CoupledForecaster(capacity=2, backend=request.param, width=25, horizons=(1,))
    model.register(name="x")
    model.register(name="cold")
    warmup = 32
    for t in range(warmup):
        model.observe(timestamp=t, observations={"x": 4.0})
    return model


def test_hold_requires_a_mapping_before_reading_items(model: CoupledForecaster) -> None:
    class NotAMapping:
        def items(self) -> None:
            pytest.fail("invalid holds must be rejected before reading items")

    # Simulate a caller bypassing the mapping annotation.
    invalid = cast(Mapping[str, float], NotAMapping())
    cursor = model.rollout(hold={"x": 3.0})
    with pytest.raises(TypeError, match="hold must be a mapping"):
        model.rollout(hold=invalid)
    with pytest.raises(TypeError, match="hold must be a mapping"):
        cursor.fork(hold=invalid)
    with pytest.raises(TypeError, match="hold must be a mapping"):
        model.linearize(hold=invalid)
    assert cursor.steps_simulated == 0
    assert cursor.fork(hold=None).at(t=1)["x"] == 3.0


@pytest.mark.parametrize("backend", _BACKENDS)
def test_future_holds_preserve_stale_origin_uncertainty(backend: str) -> None:
    m = CoupledForecaster(capacity=3, width=25, horizons=(1, 3), backend=backend)
    for name in ("x", "recent", "missing"):
        m.register(name=name)
    history = 160
    for t in range(history):
        obs = {"x": 1.0 + 0.01 * t}
        if t >= history - 10:
            obs["recent"] = 5.0
        m.observe(timestamp=t, observations=obs)
    m.observe(timestamp=history, observations={})

    base = m.rollout()
    origin = base.uncertainty(t=0)
    error = origin["x"]
    assert error is not None and error > 0.0
    assert base.at(t=0)["recent"] == 5.0 and origin["recent"] is None
    assert base.at(t=0)["missing"] is None and origin["missing"] is None
    schedules: tuple[HoldValue, ...] = (4.0, (4.0, 3.0), lambda k: 5.0 - k)
    for schedule in schedules:
        hold = dict.fromkeys(m.registry, schedule)
        for cursor in (m.rollout(hold=hold), base.fork(hold=hold)):
            for epistemic in (False, True):
                assert cursor.uncertainty(t=0, epistemic=epistemic) == origin
                for t in (0.25, 0.5, 0.75):
                    std = cursor.uncertainty(t=t, epistemic=epistemic)
                    assert std["x"] == pytest.approx(error * (1.0 - t))
                    assert std["recent"] is None and std["missing"] is None
                assert cursor.uncertainty(t=1, epistemic=epistemic) == dict.fromkeys(
                    m.registry, 0.0
                )
            assert cursor.at(t=0) == base.at(t=0)
            assert cursor.at(t=1) == dict.fromkeys(m.registry, 4.0)
            released = cursor.fork(hold={})
            assert released.uncertainty(t=0) == origin
            assert released.uncertainty(t=0.5)["x"] == pytest.approx(error / 2)
            assert released.uncertainty(t=1.5)["missing"] is None


@pytest.mark.parametrize("backend", _BACKENDS)
def test_holding_an_unobserved_replacement_cannot_restore_a_retired_peer(backend: str) -> None:
    m = CoupledForecaster(capacity=2, width=25, horizons=(1, 3), backend=backend)
    m.register(name="x")
    m.register(name="peer")
    history = 500
    for t in range(history):
        m.observe(timestamp=t, observations={"x": 1.0 + 0.01 * t, "peer": 1.0 + 0.02 * t})
    hold = {"peer": 4.0}
    assert m.rollout(hold=hold).at(t=1)["x"] != m.rollout().at(t=1)["x"]
    m.retire(name="peer")
    m.register(name="peer")

    base = m.rollout()
    direct = m.rollout(hold=hold)
    fork = base.fork(hold=hold)
    mask = np.array([False, True])
    traj = np.full(shape=(1, 3, 2), fill_value=hold["peer"])
    paths, errors = base.batch(hold_mask=mask, hold_traj=traj)
    assert np.isnan(paths[0, 0, 1])
    for t in (1, 2, 3):
        expected = base.at(t=t)["x"]
        assert expected is not None and paths[0, t, 0] == pytest.approx(expected)
        assert direct.at(t=t) == fork.at(t=t) == {"x": expected, "peer": hold["peer"]}
        assert direct.epistemic_uncertainty(t=t)["x"] == pytest.approx(errors[0, t, 0])

    released = direct.fork(hold={})
    paths, _ = direct.batch(hold_mask=np.zeros_like(mask), hold_traj=traj)
    for t in (4, 5, 6):
        assert released.at(t=t) == base.at(t=t)
        assert paths[0, t - 3, 0] == pytest.approx(base.at(t=t)["x"])
        assert np.isnan(paths[0, t - 3, 1])


def test_sequence_length_checked_before_iteration_or_advancement(model: CoupledForecaster) -> None:
    class Oversized(list[int]):
        count_hint: int

        def __len__(self) -> int:
            return self.count_hint

        def __iter__(self) -> Iterator[int]:
            raise AssertionError("Oversized input must be rejected before iteration")

    calls: list[int] = []

    def callback(step: int) -> float:
        calls.append(step)
        return 1.0

    cursor = model.rollout(hold={"cold": callback})
    traj = np.ones((1, 1, 2))
    mask = np.ones(shape=2, dtype=bool)
    for count in (cursor.max_steps + 2, sys.maxsize, sys.maxsize + 1):
        values = Oversized()
        values.count_hint = count
        with pytest.raises(ValueError, match="hold sequence"):
            model.rollout(hold={"cold": values})
        with pytest.raises(ValueError, match="hold sequence"):
            cursor.fork(hold={"cold": values})
        with pytest.raises(ValueError, match="phase_steps"):
            cursor.batch(hold_traj=traj, hold_mask=mask, phase_steps=values)
        with pytest.raises(ValueError, match="times"):
            cursor.sample(times=values)
        for response in (False, True):
            with pytest.raises(ValueError, match="times"):
                model.predict_from(hold={}, at=values, response=response)
    assert not calls and cursor.steps_simulated == 0
    times = cast(Sequence[float], iter((0, 1)))
    assert cursor.sample(times=times)["cold"] == [(0, None), (1, 1.0)]
    assert calls == [1]


def test_misreported_sequence_length_never_leaves_uninitialized_holds(
    model: CoupledForecaster,
) -> None:
    class WrongLength(list[int]):
        def __len__(self) -> int:
            return 1

    cursor = model.rollout()
    for seq in (WrongLength(), WrongLength([1, 2])):
        with pytest.raises(ValueError, match="length"):
            model.rollout(hold={"cold": seq})
        with pytest.raises(ValueError, match="length"):
            cursor.sample(times=seq)
        with pytest.raises(ValueError, match="length"):
            cursor.batch(
                hold_traj=np.ones((1, 1, 2)),
                hold_mask=np.ones(shape=2, dtype=bool),
                phase_steps=seq,
            )
    assert cursor.steps_simulated == 0


@pytest.mark.parametrize(("direction", "sign"), [("above", 1.0), ("below", -1.0)])
@pytest.mark.parametrize("schedule", ["sequence", "callable"])
@pytest.mark.parametrize("release", [False, True])
def test_time_to_requires_a_witnessed_bracket_after_missing_values(
    model: CoupledForecaster, direction: str, sign: float, schedule: str, release: bool
) -> None:
    # The first two samples already exceed the threshold. Neither supplies
    # the missing predecessor needed to claim a crossing.
    levels = [2 * sign, 3 * sign, -sign, 3 * sign]
    hold: HoldValue = levels if schedule == "sequence" else lambda k: levels[k - 1]
    start = 2 if release else 0
    end = start + len(levels)

    def cursor() -> Rollout:
        if not release:
            return model.rollout(hold={"cold": hold})
        initial = model.rollout(hold={"cold": -sign})
        initial.at(t=1)
        gap = initial.fork(hold={})
        assert gap.at(t=start)["cold"] is None
        return gap.fork(hold={"cold": hold})

    cached = cursor()
    assert cached.at(t=0)["cold"] is None
    points = [cached.at(t=k)["cold"] for k in range(end + 1)]
    expected = first_passage(
        knots_t=np.arange(len(points), dtype=float),
        knots_y=np.asarray(points, dtype=float),
        level=0.0,
        direction=direction,
    )
    assert expected == start + 3.25
    for candidate in (cursor(), cached):
        assert (
            candidate.time_to(name="cold", level=0.0, direction=direction, max_steps=start + 2)
            == math.inf
        )
        for _ in ("first", "repeat"):
            assert (
                candidate.time_to(name="cold", level=0.0, direction=direction, max_steps=end)
                == expected
            )
    if not release:
        assert (
            model.time_to(
                hold={"cold": hold}, name="cold", level=0.0, direction=direction, max_steps=end
            )
            == expected
        )


def test_time_to_callback_failure_keeps_completed_chunk_for_retry(model: CoupledForecaster) -> None:
    failure = RuntimeError("hold failed at step 65")
    failing = True
    calls: list[int] = []

    def hold(step: int) -> float:
        calls.append(step)
        if failing and step == 65:
            raise failure
        return -1.0 if step <= 64 else 1.0

    cursor = model.rollout(hold={"cold": hold})
    with pytest.raises(RuntimeError, match="hold failed at step 65") as raised:
        cursor.time_to(name="cold", level=0.0, direction="above", max_steps=128)
    assert raised.value is failure
    assert cursor.steps_simulated == 64
    assert calls == list(range(1, 66))
    assert cursor.at(t=64)["cold"] == -1.0
    assert calls == list(range(1, 66))

    failing = False
    assert cursor.time_to(name="cold", level=0.0, direction="above", max_steps=128) == 64.5
    assert cursor.steps_simulated == 65
    assert calls[65] == 65
    assert all(step >= 65 for step in calls[65:])


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf, -1.0, 0.25, 2.0])
def test_hold_mask_rejects_unknown_or_nonbinary_entries(
    model: CoupledForecaster, value: float
) -> None:
    cursor = model.rollout()
    traj = np.array([[[23.0, math.nan]]])
    for mask in (np.array([value, 0.0]), np.array([[value, 0.0]])):
        # Exercise the numeric extension to the annotated Boolean mask.
        flags = cast("npt.NDArray[np.bool_]", mask)
        with pytest.raises(ValueError, match="hold_mask"):
            cursor.batch(hold_mask=flags, hold_traj=traj)
        with pytest.raises(ValueError, match="hold_mask"):
            rollout_batch(base=cursor, hold_mask=flags, hold_traj=traj)
    assert cursor.steps_simulated == 0


def test_missing_hold_inputs_cannot_reveal_underlying_payloads(model: CoupledForecaster) -> None:
    cursor = model.rollout()
    traj = np.array([[[23.0, math.nan]]])
    flags = np.array([True, False])
    with pytest.raises(ValueError):
        cursor.batch(hold_mask=np.ma.array(flags, mask=flags), hold_traj=traj)
    with pytest.raises(ValueError):
        rollout_batch(base=cursor, hold_mask=flags, hold_traj=np.ma.array(traj, mask=traj == 23))
    with pytest.raises(ValueError):
        cursor.batch(hold_mask=flags, hold_traj=traj, phase_steps=np.ma.array([1], mask=[True]))
    with pytest.raises(ValueError):
        model.rollout(hold={"x": np.ma.array([23.0], mask=[True])})
    for numeric_mask in (np.array([1, 0]), np.array([[1.0, 0.0]])):
        mask = cast("npt.NDArray[np.bool_]", numeric_mask)
        paths, _ = cursor.batch(hold_mask=mask, hold_traj=traj)
        assert paths[0, 1, 0] == 23.0 and np.isnan(paths[0, 1, 1])
    assert cursor.steps_simulated == 0


@pytest.mark.parametrize(("direction", "sign"), [("above", 1.0), ("below", -1.0)])
def test_first_passage_times_survive_underflow_of_the_fraction(direction: str, sign: float) -> None:
    end = 2.0**1023
    for tiny in (math.ulp(0.0), 2.0**-1022, 2.0**-500):
        with np.errstate(all="raise"):
            crossing = first_passage(
                knots_t=np.array([0.0, end]),
                knots_y=np.array([0.0, sign * end]),
                level=sign * tiny,
                direction=direction,
            )
            shifted = first_passage(
                knots_t=np.array([tiny, end]),
                knots_y=np.array([-sign * tiny, sign * end]),
                level=sign * tiny,
                direction=direction,
            )
        assert crossing == tiny
        assert shifted == 3 * tiny


@pytest.mark.parametrize(("direction", "sign"), [("above", 1), ("below", -1)])
@pytest.mark.parametrize(
    ("dtype", "center"),
    [(np.int64, 2**53), (np.int64, -(2**53)), (np.uint64, 2**53), (np.uint64, 2**64 - 8)],
)
def test_first_passage_preserves_integer_order_and_position(
    direction: str, sign: int, dtype: type[np.int64] | type[np.uint64], center: int
) -> None:
    for level in (center, center + 1, center - 1):
        before = level - sign
        after = level + sign
        for start in (0, 2**53):
            times = np.array([start, start + 1, start + 4], dtype=dtype)
            for samples, expected in (
                ([before, before, before], math.inf),
                ([before, after, after], start + 0.5),
                ([before, before, level + 2 * sign], float(start + 2)),
                ([after, after, after], float(start)),
            ):
                values = np.array(samples, dtype=dtype)
                with np.errstate(all="raise"):
                    assert (
                        first_passage(
                            knots_t=times, knots_y=values, level=level, direction=direction
                        )
                        == expected
                    )
        if level == center and float(center) == center:
            times = np.array([0.0, 1.0])
            values = np.array([before, after], dtype=dtype)
            assert (
                first_passage(
                    knots_t=times, knots_y=values, level=float(center), direction=direction
                )
                == 0.5
            )


@pytest.mark.parametrize(("direction", "sign"), [("above", 1), ("below", -1)])
@pytest.mark.parametrize("backend", _BACKENDS)
def test_unheld_time_to_preserves_the_final_integer_tick(
    backend: str, direction: str, sign: int
) -> None:
    last = DEFAULT_KNOTS[-1]
    m = CoupledForecaster(capacity=1, width=25, horizons=(last,), backend=backend)
    m.register(name="x", role="control")
    # All ordinary knots predict zero. Far beyond them the forecast tends
    # to the midpoint, so the crossing is one third along the final interval.
    for tick, value in enumerate((6.0 * sign, 0.0, 0.0)):
        m.observe(timestamp=tick, observations={"x": value}, learn=tick == 0)
    for end in (2**53 + 1, 2**63 + 1025, 2**64 - 1, 2**64, 2**64 + 2049, int(sys.float_info.max)):
        path = m.predict_from(hold={}, at=[last, end])["x"]
        assert path == [(last, 0.0), (end, 3.0 * sign)]
        expected = float(last + Fraction(end - last, 3))
        assert (
            m.time_to(hold={}, name="x", direction=direction, level=sign, max_steps=end) == expected
        )
        assert m.time_to(hold={}, name="x", direction=direction, level=0, max_steps=end) == 0.0
        assert (
            m.time_to(hold={}, name="x", direction=direction, level=4 * sign, max_steps=end)
            == math.inf
        )
    for hold, response in (({"x": 1.0}, False), ({}, True)):
        with pytest.raises(ValueError, match="max_steps"):
            m.time_to(hold=hold, response=response, name="x", level=0.0, max_steps=2**64)
    with pytest.raises(ValueError, match="horizon"):
        m.time_to(hold={}, name="x", level=0.0, max_steps=10**309)


def test_unheld_time_to_requires_adjacent_samples_across_gaps(
    model: CoupledForecaster, monkeypatch: pytest.MonkeyPatch
) -> None:
    def predict(*, delta_t: float, arm: str) -> dict[str, float]:
        assert arm == "coupled"
        samples = {0.0: -1.0, 5.0: math.nan, 10.0: 1.0, 15.0: -1.0, 20.0: 1.0}
        return {"x": samples[delta_t], "cold": math.nan}

    monkeypatch.setattr(model, "predict", predict)
    assert model.time_to(hold={}, name="x", direction="above", level=0.0, max_steps=10) == math.inf
    assert model.time_to(hold={}, name="x", direction="above", level=0.0, max_steps=20) == 17.5


def test_first_passage_rejects_object_times_even_when_all_items_are_integers() -> None:
    times = np.array([0, 2**64], dtype=object)
    with pytest.raises(ValueError, match="real knot arrays"):
        first_passage(knots_t=times, knots_y=np.array([0.0, 1.0]), level=0.0, direction="above")


@pytest.mark.parametrize(("direction", "sign"), [("above", 1), ("below", -1)])
def test_integer_threshold_between_floats_on_fresh_and_cached_paths(
    model: CoupledForecaster, direction: str, sign: int
) -> None:
    center = 2**53
    start, end = float(sign * center), float(sign * (center + 2))
    level = sign * (center + 1)
    hold = {"x": [start, end]}
    cached = model.rollout(hold=hold)
    cached.at(t=2)
    for cursor in (model.rollout(hold=hold), cached):
        assert cursor.time_to(name="x", level=level, direction=direction, max_steps=2) == 1.5
    assert model.time_to(hold=hold, name="x", level=level, direction=direction, max_steps=2) == 1.5
    # The same scalar boundary accepts NumPy integers and zero-dimensional arrays.
    for raw in (level, np.int64(level), np.asarray(level)):
        assert (
            first_passage(
                knots_t=np.array([1.0, 2.0]),
                knots_y=np.array([start, end]),
                level=cast(float, raw),
                direction=direction,
            )
            == 1.5
        )


@pytest.mark.parametrize("direction", ["above", "below"])
@pytest.mark.parametrize("hidden", [[True, False, False], [False, True, False]])
def test_first_passage_rejects_masked_anchors_and_knots(direction: str, hidden: list[bool]) -> None:
    times = np.array([0.0, 1.0, 2.0])
    samples = np.array([-1.0, 1.0, -1.0])
    with pytest.raises(ValueError, match="masked"):
        first_passage(
            knots_t=np.ma.array(times, mask=hidden),
            knots_y=samples,
            level=0.0,
            direction=direction,
        )
    with pytest.raises(ValueError, match="masked"):
        first_passage(
            knots_t=times,
            knots_y=np.ma.array(samples, mask=hidden),
            level=0.0,
            direction=direction,
        )


@pytest.mark.parametrize(
    "invalid", ["false", math.nan, 0, 1, None, np.array([False]), np.ma.masked]
)
def test_boolean_options_are_validated_before_advancing(
    model: CoupledForecaster, invalid: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Simulate a caller that bypasses the annotations.
    flag = cast(bool, invalid)
    calls: list[int] = []

    def hold(step: int) -> float:
        calls.append(step)
        return 1.0

    def unexpected_callback() -> bool:
        pytest.fail("invalid options must precede even the freshness callback")

    with pytest.raises(ValueError, match="include_disturbance"):
        model.rollout(include_disturbance=flag)
    with pytest.raises(ValueError, match="include_disturbance"):
        model.linearize(include_disturbance=flag)
    cursor = model.rollout(hold={"cold": hold})
    monkeypatch.setattr(cursor, "_fresh_check", unexpected_callback)
    with pytest.raises(ValueError, match="epistemic"):
        cursor.uncertainty(t=2, epistemic=flag)
    traj = np.zeros(shape=(1, 1, 2))
    mask = np.array([False, True])
    with pytest.raises(ValueError, match="compute_epistemic"):
        cursor.batch(hold_mask=mask, hold_traj=traj, compute_epistemic=flag)
    with pytest.raises(ValueError, match="include_sinks"):
        rollout_batch(base=cursor, hold_mask=mask, hold_traj=traj, include_sinks=flag)
    assert not calls and cursor.steps_simulated == 0
