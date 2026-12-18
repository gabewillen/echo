"""Public contracts for real inputs, finite updates and recoverable checkpoints."""

from __future__ import annotations

import math
from pathlib import Path
from typing import cast

import numpy as np
import pytest

from echo import CoupledForecaster, EnsembleForecaster
from echo import _fast as acceleration
from echo._numeric import mixed_risk
from echo.ensemble import ARMS, detect_period

pytestmark = [
    pytest.mark.filterwarnings("error::RuntimeWarning"),
    pytest.mark.filterwarnings("error::numpy.exceptions.ComplexWarning"),
]
_BACKENDS = ("numpy", "numba") if acceleration.available() else ("numpy",)
_MAX = float(np.finfo(np.float64).max)
_ONE_NS = 1
_INVALID_SCALARS = (
    1j,
    np.complex128(complex(real=1.0, imag=math.nan)),
    np.timedelta64(_ONE_NS, "ns"),
    np.datetime64(_ONE_NS, "ns"),
    np.array(np.timedelta64(_ONE_NS, "ns")),
    np.array([1.0]),
    "1",
    1 << 2000,
)


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("cls", [EnsembleForecaster, CoupledForecaster])
def test_invalid_real_scalars_are_atomic(
    cls: type[EnsembleForecaster] | type[CoupledForecaster], backend: str
) -> None:
    model = cls(capacity=2, horizons=(1,), backend=backend)
    model.register(name="x")
    model.register(name="flag", kind="binary")
    model.observe(timestamp=0, observations={"x": 5.0, "flag": False})
    base = model.base if isinstance(model, CoupledForecaster) else model
    packets = base.state.packets.copy()
    before = model.predict(delta_t=1)
    for bad in _INVALID_SCALARS:
        # Deliberately bypass static input types to exercise runtime rejection.
        value = cast(float, bad)
        for key in ("flag", "x"):
            with pytest.raises(ValueError):
                model.observe(timestamp=1, observations={"x": 6.0, key: value})
        if isinstance(model, CoupledForecaster):
            with pytest.raises(ValueError):
                model.observe(timestamp=1, observations={"x": 6.0}, learn={"x": value})
        else:
            with pytest.raises(ValueError):
                model.predict(delta_t=value)
            with pytest.raises(ValueError):
                model.time_to_threshold(name="x", value=value)
        assert base.timestamp == 0 and base.count == 1
        np.testing.assert_array_equal(base.state.packets, packets)
        assert model.predict(delta_t=1) == before
    if isinstance(model, CoupledForecaster):
        model.observe(timestamp=1, observations={"flag": True}, learn={"x": np.True_})
    else:
        model.observe(timestamp=1, observations={"flag": True})
    assert model.predict(delta_t=0)["flag"] == 1.0


@pytest.mark.integration
@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("cls", [EnsembleForecaster, CoupledForecaster])
@pytest.mark.parametrize(("rate", "scale"), [(5e-324, 1.0), (1e-310, 1.0), (0.2, 1e-160)])
def test_tiny_updates_respect_caller_error_policy(
    cls: type[EnsembleForecaster] | type[CoupledForecaster],
    backend: str,
    rate: float,
    scale: float,
    tmp_path: Path,
) -> None:
    """Tiny steps can round to zero. Reports and clocks must still advance together."""
    path = tmp_path / "tiny.npz"
    original = np.geterr()
    reference: list[dict[str, float | None]] = []
    for strict in (False, True):
        model = (
            EnsembleForecaster(capacity=1, horizons=(1, 3), backend=backend, learning_rate=rate)
            if cls is EnsembleForecaster
            else CoupledForecaster(capacity=1, horizons=(1, 3), backend=backend)
        )
        model.register(name="x", role="control")
        with np.errstate(all="raise", under="raise" if strict else "ignore"):
            policy = np.geterr()
            packets = 0
            for tick, value in enumerate((scale, 2 * scale, None, 3 * scale)):
                if isinstance(model, CoupledForecaster):
                    model.observe(timestamp=tick, observations={"x": value}, learn={"x": rate})
                    base = model.base
                else:
                    model.observe(timestamp=tick, observations={"x": value})
                    base = model
                assert np.geterr() == policy
                packets += int(value is not None)
                assert base.count == tick + 1 and base.state.packets[0] == packets
                prediction = model.predict(delta_t=1)
                if strict:
                    assert prediction == reference[tick]
                else:
                    reference.append(prediction)
                if tick in (1, 3):
                    model.save(path=path)
                    model = cls.load(path=path, backend=backend)
                    assert model.predict(delta_t=1) == prediction
        assert np.geterr() == original


@pytest.mark.parametrize("backend", _BACKENDS)
def test_large_loss_gap_does_not_overflow_softmin(backend: str) -> None:
    model = CoupledForecaster(
        capacity=3, width=25, stride=1, horizons=(1, 2, 3, 7), backend=backend
    )
    for name in "xyz":
        model.register(name=name)
    cycle = (_MAX, -_MAX, 1e308, -1e308, 0.0, 1e-300, -1e-300)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for tick in range(32):
            row = {name: cycle[(tick + j) % len(cycle)] for j, name in enumerate("xyz")}
            model.observe(timestamp=tick, observations=row)
    assert np.isfinite(model.base.state.risk).all()
    assert all(v is not None and math.isfinite(v) for v in model.predict(delta_t=1).values())


@pytest.mark.integration
@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize(
    ("lam", "decay", "gate", "budget"),
    [
        (0.0, 0.0, 0.0, 1.0),
        (0.5, 1.0, 0.1, 1.0),
        (1.0, _MAX, _MAX, _MAX),
        (0.25, 5e-324, 5e-324, 5e-324),
    ],
)
def test_mixed_risk_and_extrapolation_survive_reload(
    tmp_path: Path, backend: str, lam: float, decay: float, gate: float, budget: float
) -> None:
    model = CoupledForecaster(
        capacity=1,
        horizons=(40, 41),
        width=25,
        stride=1,
        lam=lam,
        budget=budget,
        fast_decay=decay,
        gate_alpha=gate,
        backend=backend,
    )
    model.register(name="x", role="control")
    path = tmp_path / "mixed.npz"
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for t in range(64):
            model.observe(timestamp=t, observations={"x": 1.7e308 if t % 2 else -1.7e308})
            if t == 40:
                model.save(path=path)
                model = CoupledForecaster.load(path=path, backend=backend)
        assert np.all(model.base.state.risk_count > 0)
        model.save(path=path)
        restored = CoupledForecaster.load(path=path, backend=backend)
        assert restored.lam == lam
        for arm in ("coupled", "base"):
            for h in (40.5, 41.0, 42.0, _MAX):
                value = model.predict(delta_t=h, arm=arm)["x"]
                assert value is not None and math.isfinite(value)
                assert restored.predict(delta_t=h, arm=arm)["x"] == value
                error = model.error(delta_t=h, arm=arm)["x"]
                assert error is not None and 0.0 <= error.uncertainty <= _MAX
                assert restored.error(delta_t=h, arm=arm)["x"] == error
                skill = restored.skill(delta_t=h, arm=arm)["x"]
                assert skill is not None and -_MAX <= skill <= 1.0
            horizon = restored.effective_horizon(arm=arm)["x"]
            assert horizon is not None and 0.0 <= horizon <= _MAX


def test_mixed_risk_preserves_relative_losses_above_float64_range() -> None:
    """The high-temperature softmin distinguishes even the largest two scores."""
    fast = np.array([1.0, 1.5, 2.0])
    profile = np.full_like(fast, fill_value=_MAX)
    factor = mixed_risk(profile=profile, fast=fast, lam=1.0)
    np.testing.assert_allclose(profile / (_MAX * factor), fast)
    # A ratio can overflow even when the resulting loss is representable.
    hot = np.array([0.0, _MAX, 0.0])
    fast = np.array([0.0, 0.0, _MAX])
    factor = mixed_risk(profile=hot, fast=fast, lam=0.5)
    np.testing.assert_allclose(hot / factor, [0.0, _MAX * 0.5, _MAX * 0.5])


@pytest.mark.parametrize("backend", _BACKENDS)
def test_subnormal_skill_threshold_has_a_finite_crossing(backend: str) -> None:
    model = CoupledForecaster(
        capacity=1, width=25, stride=1, horizons=(1,), gate_alpha=0.0, backend=backend
    )
    model.register(name="x", role="control")
    for t in range(6):
        model.observe(timestamp=t, observations={"x": math.sin(t / 8.0)})
    small = model.effective_horizon(min_skill=1e-300)["x"]
    tiny = model.effective_horizon(min_skill=5e-324)["x"]
    assert small is not None and tiny is not None and 1.0 < small < tiny < math.inf


@pytest.mark.parametrize("backend", _BACKENDS)
def test_response_flag_is_checked_before_any_hold_work(backend: str) -> None:
    model = CoupledForecaster(capacity=1, backend=backend)
    model.register(name="x", role="control")
    model.observe(timestamp=0, observations={"x": 0.0})

    def unexpected_call(step: int) -> float:
        pytest.fail(f"unexpected hold callback at step {step}")

    hold = {"x": unexpected_call}
    for invalid in (0, 1, "false", None, np.nan, np.array([True])):
        flag = cast(bool, invalid)
        with pytest.raises(ValueError, match="response"):
            model.predict_from(hold=hold, response=flag, at=[1.0])
        with pytest.raises(ValueError, match="response"):
            model.time_to(hold=hold, response=flag, name="x", level=1.0, direction="above")
    for valid in (False, True):
        scalar = cast(bool, np.bool_(valid))
        expected = model.predict_from(hold={}, response=valid)
        assert model.predict_from(hold={}, response=scalar) == expected
        assert model.time_to(hold={}, response=scalar, name="x", level=1.0) == 0.0


@pytest.mark.integration
@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize(
    ("rate", "ridge", "stream"),
    [
        (0.05, 0.1, (0.0, 1e307, -1e307, 0.0)),
        (0.05, 0.1, (0.0, -1e307, 1e307, 0.0)),
        (1e308, 0.1, (0.0, 20.0, 21.0, 19.0)),
        (_MAX, 1e-300, (0.0, _MAX, -_MAX, 0.0)),
    ],
)
def test_large_learning_updates_resume(
    tmp_path: Path, backend: str, rate: float, ridge: float, stream: tuple[float, ...]
) -> None:
    model = EnsembleForecaster(
        capacity=1, horizons=(1,), stride=1, learning_rate=rate, ridge=ridge, backend=backend
    )
    model.register(name="x")
    path = tmp_path / "learner.npz"
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for tick, value in enumerate(stream + stream):
            model.observe(timestamp=tick, observations={"x": value})
            assert np.isfinite(model.state.elf_weights).all()
            assert np.isfinite(model.state.dlinear_weights).all()
            assert np.isfinite(model.state.elf_precision).all()
            model.save(path=path)
            restored = EnsembleForecaster.load(path=path, backend=backend)
            for arm in ARMS:
                result = model.predict(delta_t=1, arm=arm)["x"]
                assert result is not None and math.isfinite(result)
                assert restored.predict(delta_t=1, arm=arm)["x"] == result
            model = restored
    assert model.state.labels[0, 0] > 0


@pytest.mark.integration
@pytest.mark.parametrize("cls", [EnsembleForecaster, CoupledForecaster])
@pytest.mark.parametrize("backend", _BACKENDS)
def test_invalid_tensor_cannot_replace_checkpoint(
    cls: type[EnsembleForecaster] | type[CoupledForecaster], backend: str, tmp_path: Path
) -> None:
    model = cls(capacity=1, horizons=(1,), backend=backend)
    model.register(name="x")
    for tick in range(32):
        model.observe(timestamp=tick, observations={"x": 2.5})
    path = tmp_path / "safe.npz"
    model.save(path=path)
    original = path.read_bytes()
    expected = model.predict(delta_t=1)
    if isinstance(model, CoupledForecaster):
        arrays = (model.extra.current, model.extra.issued, model.fusion.xhat)
    else:
        arrays = (model.state.current, model.state.elf_weights, model.state.dlinear_weights)
    for tensor in arrays:
        previous = tensor.flat[0]
        tensor.flat[0] = np.inf
        with pytest.raises(ValueError):
            model.save(path=path)
        tensor.flat[0] = previous
        assert path.read_bytes() == original
        assert list(tmp_path.iterdir()) == [path]
        assert cls.load(path=path, backend=backend).predict(delta_t=1) == expected
    blocked = tmp_path / "directory"
    blocked.mkdir()
    with pytest.raises(OSError):
        model.save(path=blocked)
    assert set(tmp_path.iterdir()) == {path, blocked}


@pytest.mark.integration
@pytest.mark.parametrize("cls", [EnsembleForecaster, CoupledForecaster])
def test_finite_but_unsafe_learner_cannot_replace_checkpoint(
    cls: type[EnsembleForecaster] | type[CoupledForecaster], tmp_path: Path
) -> None:
    model = cls(capacity=1, horizons=(1,), backend="numpy", width=25, stride=1)
    model.register(name="x")
    for tick, value in enumerate((0.0, 20.0, -1.0)):
        model.observe(timestamp=tick, observations={"x": value})
    path = tmp_path / "learner.npz"
    model.save(path=path)
    original = path.read_bytes()
    if isinstance(model, CoupledForecaster):
        arrays = (
            model.extra.precision,
            model.extra.weights,
            model.extra.contexts,
            model.fusion.rate_weights,
            model.fusion.rate_precision,
            model.fusion.eq_weights,
            model.fusion.eq_precision,
            model.fusion.phi_acc,
        )
    else:
        arrays = (model.state.elf_precision, model.state.elf_weights, model.state.dlinear_weights)
    for tensor in arrays:
        previous = tensor.flat[0]
        tensor.flat[0] = _MAX
        with pytest.raises(ValueError, match="invalid tensor"):
            model.save(path=path)
        tensor.flat[0] = previous
        assert path.read_bytes() == original
    restored = cls.load(path=path, backend="numpy")
    restored.observe(timestamp=3, observations={"x": 1.0})
    base = restored.base if isinstance(restored, CoupledForecaster) else restored
    assert np.isfinite(base.state.elf_weights).all()


def test_period_detection_is_stable_at_a_large_offset() -> None:
    ticks = 720
    phase = np.arange(ticks) // 4 % 40
    ordinary = 10.0 + 0.5 * np.minimum(phase, 40 - phase)
    expected = detect_period(x=ordinary)
    assert expected[0] == 160
    shifted = 2.0**1017 + ordinary * 2.0**1000
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        assert detect_period(x=shifted) == pytest.approx(expected)


@pytest.mark.integration
def test_cold_reciprocal_ridge_prior_can_resume(tmp_path: Path) -> None:
    model = EnsembleForecaster(capacity=1, horizons=(1,), ridge=1e-300, backend="numpy")
    model.register(name="x")
    initial = model.state.elf_precision.copy()
    np.fill_diagonal(model.state.elf_precision[0, 0], 1.0 / model.config["ridge"])
    path = tmp_path / "cold.npz"
    model.save(path=path)
    resumed = EnsembleForecaster.load(path=path, backend="numpy")
    np.testing.assert_array_equal(resumed.state.elf_precision, initial)
    resumed.observe(timestamp=0, observations={"x": 0.0})
    resumed.observe(timestamp=1, observations={"x": 1.0})
    assert np.isfinite(resumed.state.elf_precision).all()


@pytest.mark.integration
def test_correlated_equilibrium_remains_finite_after_reload(tmp_path: Path) -> None:
    reference: list[dict[str, float | None]] = []
    for backend in _BACKENDS:
        model = CoupledForecaster(capacity=3, width=25, horizons=(1,), backend=backend)
        for name in "xyz":
            model.register(name=name)
        path = tmp_path / "coupled.npz"
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            for tick in range(520):
                value = (-1e308, -1e308, 1e308, 1e308)[tick % 4]
                model.observe(timestamp=tick, observations=dict.fromkeys("xyz", value))
                if tick in (300, 411):
                    model.save(path=path)
                    model = CoupledForecaster.load(path=path, backend=backend)
                assert np.isfinite(model.fusion.dist_prob).all()
                result = model.predict(delta_t=1)
                if tick >= 21:
                    assert all(v is not None and math.isfinite(v) for v in result.values())
                if backend == "numpy":
                    reference.append(result)
                else:
                    assert result == pytest.approx(reference[tick])
        assert np.all(model.fusion.eq_labels >= 60)
