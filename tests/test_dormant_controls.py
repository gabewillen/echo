"""Learning the first response of a previously unused control."""

from __future__ import annotations

import math

import numpy as np
import pytest

import echo._fast as acceleration
from echo import CoupledForecaster
from echo._fusion_config import RATE_HALF_LIFE
from echo.fusion import disturbance_learning_weight


def _advance(*, x: float, y: float, external: float, a: bool, b: bool) -> tuple[float, float]:
    """Two opposing inputs share a switch that couples a fast state to a slow one."""
    active = a or b
    y += (x + 30.0 * a - 25.0 * b - y) * (0.4 if active else 0.1)
    x += 0.01 * active * (y - x) + 0.002 * (external - x)
    return x, y


@pytest.mark.parametrize("backend", ["numpy", "numba"])
@pytest.mark.parametrize("switch", [2880, 5760])
def test_first_use_after_long_idle_learns_opposite_gain(backend: str, switch: int) -> None:
    """A long run of a + s must not prevent learning the reversed effect of b + s."""
    if backend == "numba" and not acceleration.available():
        pytest.skip("numba unavailable")
    model = CoupledForecaster(capacity=6, backend=backend, width=25, horizons=(1,))
    names = ("x", "y", "e", "a", "b", "s")
    roles = ("state", "state", "exogenous", "control", "control", "control")
    for name, role in zip(names, roles, strict=True):
        kind = "binary" if role == "control" else "real"
        model.register(name=name, kind=kind, role=role)

    x = y = 20.0
    a = b = False
    external = 0.0
    for t in range(switch + 720):
        external = (10.0 if t < switch else 45.0) + 7.0 * math.sin(2.0 * math.pi * t / 360)
        if t < switch:
            if x < 19.5:
                a = True
            elif x > 22.0:
                a = False
        else:
            if t == switch:
                x = y = 30.0
                a = False
            if x > 29.5:
                b = True
            elif x < 28.0:
                b = False
        x, y = _advance(x=x, y=y, external=external, a=a, b=b)
        row = [x, y, external, float(a), float(b), float(a or b)]
        model.observe(timestamp=t, observations=dict(zip(names, row, strict=True)))

    actual: list[float] = []
    predicted: list[float] = []
    for active in (False, True):
        xx, yy = x, y
        for _ in range(30):
            xx, yy = _advance(x=xx, y=yy, external=external, a=False, b=active)
        actual.append(xx)
        u = float(active)
        hold = {"e": external, "a": 0.0, "b": u, "s": u}
        forecast = model.rollout(hold=hold).at(t=30)["x"]
        assert forecast is not None
        predicted.append(forecast)
    # Require the right direction and at least half the simulated effect.
    effect = actual[1] - actual[0]
    assert effect < 0.0
    assert abs(predicted[1] - predicted[0] - effect) <= 0.5 * abs(effect)


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_joint_first_use_bounds_unidentified_directions_only_when_learning(backend: str) -> None:
    """An unused control and an unobserved contrast can both inflate through forgetting."""
    if backend == "numba" and not acceleration.available():
        pytest.skip("numba unavailable")
    model = CoupledForecaster(capacity=4, backend=backend, width=25, horizons=(1,))
    model.register("x")
    for name in ("a", "b", "s"):
        model.register(name=name, kind="binary")
    j = model.registry["x"]
    p = model.fusion.rate_precision[j]
    prior = float(p[1 + j, 1 + j])
    x = 1.0
    for t in range(240):
        on = float(t % 30 < 10)
        x += 0.02 * on - 0.01 * (x - 1.0)
        model.observe(timestamp=t, observations={"x": x, "a": on, "b": 0.0, "s": on})

    # Fast-forward forgetting only in directions with exactly zero past excitation.
    # The contrast a - s has always been zero, even though both inputs have cycled.
    dormant = np.zeros(len(p))
    contrast = np.zeros(len(p))
    dormant[1 + model.registry["b"]] = 1.0
    contrast[1 + model.registry["a"]] = 1.0
    contrast[1 + model.registry["s"]] = -1.0
    p += 4.0 * np.outer(dormant, dormant) + 2.0 * np.outer(contrast, contrast)
    p[1 + j, 1 + j] += 4.0

    before = p.copy()
    weights = model.fusion.rate_weights[j].copy()
    labels = int(model.fusion.rate_labels[j])
    row = {"x": x, "a": 0.0, "b": 1.0, "s": 1.0}
    model.observe(timestamp=240, observations=row, learn=False)
    np.testing.assert_array_equal(p, before)
    np.testing.assert_array_equal(model.fusion.rate_weights[j], weights)
    assert model.fusion.rate_labels[j] == labels
    model.observe(timestamp=241, observations=row)
    assert model.fusion.rate_labels[j] == labels + 1
    # A level and lag contribute two priors. The unnormalized contrast can have
    # four times that variance. Allow one additional prior for subsequent forgetting.
    assert float(dormant @ p @ dormant) < 3.0 * prior
    assert float(contrast @ p @ contrast) < 9.0 * prior
    np.testing.assert_array_equal(p, p.T)
    assert np.min(np.linalg.eigvalsh(p)) >= -1e-12


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_constrained_damping_respects_intercept_correlation(backend: str) -> None:
    """A forced damping correction must preserve the fit along its correlated intercept."""
    if backend == "numba" and not acceleration.available():
        pytest.skip("numba unavailable")
    model = CoupledForecaster(capacity=2, backend=backend, width=25, horizons=(1,))
    model.register("x")
    model.register(name="a", kind="binary")
    for t in range(10):
        model.observe(timestamp=t, observations={"x": 10.0, "a": 0.0})
    j = model.registry["x"]
    p = model.fusion.rate_precision[j]
    weights = model.fusion.rate_weights[j]
    damping = float(weights[-1])
    # Long, nearly constant regimes can leave these two directions almost aliased.
    # With damping fixed at its boundary the available intercept variance is the
    # Schur complement. The new label has a unit intercept and zero other features.
    p[0, 0] = p[-1, -1] = 1.0
    p[0, -1] = p[-1, 0] = -0.99
    conditional = 1.0 - 0.99**2
    model.observe(timestamp=10, observations={"x": 9.99, "a": 0.0})
    target = (9.99 - 10.0) / float(model.base.state.scale[j])
    forget_r = math.exp(-math.log(2.0) / RATE_HALF_LIFE)
    assert weights[-1] == damping
    assert weights[0] == pytest.approx(
        target * conditional / (1.0 + forget_r * conditional), abs=1e-14
    )


def test_long_periodic_training_does_not_disable_an_identifiable_control() -> None:
    """Noise and a repeated schedule must not poison the fit before a control switch."""
    if not acceleration.available():
        pytest.skip("long replay requires numba")
    m = CoupledForecaster(capacity=7, backend="numba", width=25, horizons=(1,))
    for name in ("x", "z", "e", "u", "v", "s", "y"):
        if name in ("u", "v", "s"):
            m.register(name=name, kind="binary")
        else:
            m.register(name=name, role="exogenous" if name == "e" else "state")

    def step(
        x: float, z: float, y: float, e: float, u: bool, v: bool
    ) -> tuple[float, float, float]:
        on = u or v
        z += (0.55 * x + 0.45 * y + 30.0 * u - 25.0 * v - z) * (0.4 if on else 0.1)
        x += 0.01 * on * (z - x) + 0.002 * (e - x)
        y += 0.009 * on * (z - y) + 0.003 * (e - y) + 0.002 * (x - y)
        x += 0.002 * (y - x)
        return x, z, y

    reduced = 0
    timestamp = 0
    x = z = y = e = 0.0
    for second, length in ((False, 35 * 1440), (True, 1440)):
        rng = np.random.default_rng(41 + int(second) * 65537)
        noise = rng.standard_normal((length, 3)) * np.array([0.003, 0.012, 0.003])
        x = y = z = 30.0 if second else 20.0
        for t in range(length):
            e = (45.0 if second else 10.0) + 7.0 * math.sin(t * (2.0 * math.pi / 360.0))
            # Both regimes include 47-step holds, longer than the scored intervention.
            phase = t % 240
            on = phase < 8 or 32 <= phase < 50 or 89 <= phase < 136 or 174 <= phase < 181
            u, v = on and not second, on and second
            x, z, y = step(x=x, z=z, y=y, e=e, u=u, v=v)
            x += float(noise[t, 0])
            z += float(noise[t, 1])
            y += float(noise[t, 2])
            row = {"x": x, "z": z, "e": e, "u": float(u), "v": float(v), "s": float(on), "y": y}
            m.observe(timestamp=timestamp, observations=row)
            timestamp += 1
            if second:
                reduced += disturbance_learning_weight(p=float(m.fusion.dist_prob[0])) < 0.99

    expected: list[float] = []
    actual: list[float] = []
    for active in (False, True):
        xx, zz, yy = x, z, y
        for _ in range(30):
            xx, zz, yy = step(x=xx, z=zz, y=yy, e=e, u=False, v=active)
        expected.append(xx)
        hold = {"e": e, "u": 0.0, "v": float(active), "s": float(active)}
        forecast = m.rollout(hold).at(t=30)["x"]
        assert forecast is not None
        actual.append(forecast)
    assert actual[1] - actual[0] == pytest.approx(expected[1] - expected[0], rel=0.2)
    assert reduced < 0.1 * 1440
