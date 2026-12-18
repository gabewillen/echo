"""Real scalar, elapsed step and witnessed threshold contracts."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import cast

import numpy as np
import pytest

from echo import CoupledForecaster, first_passage
from echo import _fast as acceleration

pytestmark = [
    pytest.mark.filterwarnings("error::numpy.exceptions.ComplexWarning"),
    pytest.mark.filterwarnings("error::RuntimeWarning"),
]
_BACKENDS = ("numpy", "numba") if acceleration.available() else ("numpy",)
_ONE = 1
_FLAG = True
_UNIT = "ns"
_DURATION = np.timedelta64(_ONE, _UNIT)
_COMPLEX = np.complex128(complex(real=1.0, imag=math.nan))


@pytest.mark.parametrize(("direction", "sign"), [("above", 1.0), ("below", -1.0)])
def test_first_passage_requires_an_adjacent_directional_bracket(
    direction: str, sign: float
) -> None:
    def crossing(*, samples: list[float]) -> float:
        return first_passage(
            knots_t=np.arange(len(samples), dtype=np.float64),
            knots_y=sign * np.asarray(samples),
            level=0.0,
            direction=direction,
        )

    assert crossing(samples=[0.0]) == 0.0
    assert crossing(samples=[-1.0, math.nan, 1.0, 1.0]) == math.inf
    assert crossing(samples=[math.nan, 2.0, 1.0]) == math.inf
    assert crossing(samples=[math.inf, -1.0, 1.0]) == 1.5
    assert crossing(samples=[-1.0, math.nan, 3.0, 2.0, -1.0, 3.0]) == 4.25
    assert crossing(samples=[-1.0, 0.0, -1.0]) == 1.0


@pytest.mark.parametrize(
    ("times", "samples"),
    [
        ([], []),
        ([0, 1], [0]),
        ([[0, 1]], [[0, 1]]),
        ([-1, 0], [0, 1]),
        ([0, 0], [0, 1]),
        ([0, 2, 1], [0, 1, 2]),
        ([0, math.nan], [0, 1]),
        ([0, math.inf], [0, 1]),
        ([0, _DURATION], [0, 1]),
        ([0, 1], [0, _COMPLEX]),
    ],
)
def test_first_passage_validates_the_entire_path_before_returning_an_anchor(
    times: list[float], samples: list[float]
) -> None:
    with pytest.raises(ValueError):
        first_passage(
            knots_t=np.asarray(times), knots_y=np.asarray(samples), level=0.0, direction="above"
        )


def test_first_passage_rejects_unknown_direction_and_invalid_thresholds() -> None:
    path = np.array([0.0, 1.0])
    with pytest.raises(ValueError):
        first_passage(knots_t=path, knots_y=path, level=0.5, direction="abvoe")
    for invalid in (math.nan, math.inf, _COMPLEX, _DURATION):
        # Supply a caller's unchecked runtime data to the public function.
        with pytest.raises(ValueError):
            first_passage(knots_t=path, knots_y=path, level=cast(float, invalid), direction="above")


@pytest.fixture(scope="module", params=_BACKENDS)
def model(request: pytest.FixtureRequest) -> CoupledForecaster:
    m = CoupledForecaster(capacity=2, backend=request.param, width=25, horizons=(1,))
    m.register(name="x")
    m.register(name="u", kind="binary")
    warmup = 32
    for t in range(warmup):
        m.observe(timestamp=t, observations={"x": 2.0, "u": 0.0})
    return m


@pytest.mark.parametrize("backend", _BACKENDS)
def test_array_selectors_do_not_change_registration_or_predictions(backend: str) -> None:
    m = CoupledForecaster(capacity=1, backend=backend, width=25, horizons=(1,))
    m.register(name="x", kind=np.str_("real"), role=np.str_("control"))
    m.observe(timestamp=0, observations={"x": 2.0})
    cursor = m.rollout()
    for vector in (False, True):

        def invalid(text: str, *, as_vector: bool = vector) -> str:
            return cast(str, np.asarray([text] if as_vector else text))

        for channel in ("x", "new"):
            for forecaster in (m, m.base):
                with pytest.raises(ValueError):
                    forecaster.register(name=channel, kind=invalid("real"))
                with pytest.raises(ValueError):
                    forecaster.register(name=channel, role=invalid("control"))
        for query in (m.predict, m.error, m.skill):
            with pytest.raises(KeyError):
                query(delta_t=1, arm=invalid("coupled"))
        with pytest.raises(KeyError):
            m.effective_horizon(arm=invalid("base"))
        with pytest.raises(ValueError):
            m.base.predict(delta_t=1, arm=invalid("candidate"))
        with pytest.raises(ValueError):
            m.base.time_to_threshold(name="x", value=2, arm=invalid("candidate"))
        direction = invalid("below")
        with pytest.raises(ValueError):
            m.base.time_to_threshold(name="x", value=2, direction=direction)
        with pytest.raises(ValueError):
            m.time_to(hold={}, name="x", level=2, direction=direction)
        with pytest.raises(ValueError):
            cursor.time_to(name="x", level=2, direction=direction)
        with pytest.raises(ValueError):
            first_passage(
                knots_t=np.array([0.0]), knots_y=np.array([2.0]), level=2, direction=direction
            )
        assert dict(m.registry) == {"x": 0} and len(m.base.binary) == 1
        assert cursor.at(t=0)["x"] == 2.0
    assert m.predict(delta_t=0, arm=np.str_("base"))["x"] == 2.0
    assert cursor.time_to(name="x", level=2, direction=np.str_("below")) == 0.0


@pytest.mark.parametrize("invalid", [None, [], (), "", 0, False, ["x"], np.array([1, 2])])
def test_scenario_queries_require_a_mapping_before_dispatch(
    model: CoupledForecaster, invalid: object
) -> None:
    # Deliberately bypass the static contract to check both dispatch branches.
    hold = cast("Mapping[str, float]", invalid)
    for response in (False, True):
        with pytest.raises(TypeError, match="hold"):
            model.predict_from(hold=hold, at=[1], response=response)
        with pytest.raises(TypeError, match="hold"):
            model.time_to(hold=hold, name="x", level=2.0, response=response)


def test_boolean_offsets_never_run_hold_callbacks(model: CoupledForecaster) -> None:
    calls: list[int] = []

    def hold(step: int) -> bool:
        calls.append(step)
        return True

    cursor = model.rollout(hold={"u": hold})
    for raw in (True, np.True_, np.array(_FLAG), np.array([_FLAG]), np.array([_ONE])):
        offset = cast(float, raw)
        for query in (model.predict, model.base.predict, model.error, model.skill):
            with pytest.raises(ValueError):
                query(delta_t=offset)
        for view in (cursor.at, cursor.uncertainty, cursor.epistemic_uncertainty):
            with pytest.raises(ValueError):
                view(t=offset)
        with pytest.raises(ValueError):
            cursor.sample(times=[2, offset])
        with pytest.raises(ValueError):
            model.predict_from(hold={"u": hold}, response=True, at=[2, offset])
        assert calls == [] and cursor.steps_simulated == 0
    assert cursor.at(t=cast(float, np.array(_ONE))) == cursor.at(t=1)
    assert calls == [1]


@pytest.mark.parametrize("invalid", [_DURATION, _COMPLEX, np.datetime64(_ONE, _UNIT)])
def test_invalid_real_arguments_never_advance_the_cursor(
    model: CoupledForecaster, invalid: object
) -> None:
    # Model an untyped caller passing these objects without any prior conversion.
    value = cast(float, invalid)
    for hold in (value, [value], np.array(value), np.array([value])):
        with pytest.raises(ValueError):
            model.rollout(hold={"u": hold})
    cursor = model.rollout(hold={"u": lambda _: value})
    with pytest.raises(ValueError):
        cursor.at(t=1)
    assert cursor.steps_simulated == 0
    cursor = model.rollout()
    with pytest.raises(ValueError):
        cursor.sample(times=[1, value])
    with pytest.raises(ValueError):
        cursor.at(t=value)
    with pytest.raises(ValueError):
        cursor.batch(hold_mask=np.array([True, True]), hold_traj=np.array([[[value, value]]]))
    with pytest.raises(ValueError):
        model.linearize(hold={"u": value})
    with pytest.raises(ValueError):
        cursor.time_to(name="x", level=value)
    with pytest.raises(ValueError):
        cursor.time_to(name="x", level=1.0, settle_eps=value)
    with pytest.raises(ValueError):
        model.time_to(hold={}, name="x", level=value)
    assert cursor.steps_simulated == 0


@pytest.mark.parametrize("invalid", [_DURATION, np.bool_(_FLAG), True, 1.0])
def test_invalid_counts_precede_rollout_callbacks(
    model: CoupledForecaster, invalid: object
) -> None:
    # Deliberately bypass static typing to check built-in and NumPy scalars at runtime.
    count = cast(int, invalid)
    calls: list[int] = []

    def schedule(step: int) -> int:
        calls.append(step)
        return 1

    cursor = model.rollout(hold={"u": schedule})
    with pytest.raises(ValueError):
        cursor.time_to(name="x", level=1.0, max_steps=count)
    with pytest.raises(ValueError):
        cursor.batch(
            hold_mask=np.array([True, True]),
            hold_traj=np.zeros(shape=(1, 1, 2)),
            phase_steps=[count],
        )
    with pytest.raises(ValueError):
        model.linearize().impulse_response(steps=count)
    assert not calls and cursor.steps_simulated == 0


def test_supported_real_arrays_and_binary_flags_remain_valid(model: CoupledForecaster) -> None:
    target = 3.0
    cursor = model.rollout(hold={"u": np.asarray(_FLAG), "x": np.asarray(target)})
    assert cursor.at(t=1) == {"x": target, "u": None}
    values, _ = cursor.batch(
        hold_mask=np.array([True, True]),
        hold_traj=np.array([[[4, 0]]]),
        phase_steps=np.array([1], dtype=np.uint32),
    )
    np.testing.assert_array_equal(actual=values[0, 1], desired=[4.0, 0.0])
