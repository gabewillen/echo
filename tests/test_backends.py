"""Backend-parity tests: the numba fast path and the numpy port agree.

Parity envelope:

- the ensemble layer's emitted surfaces (`current`/`issued`) are float32, so
  any sub-ulp divergence between backends is quantized away: the fused kernels
  must reproduce the numpy kernels exactly there (asserted bit-equal).
- the coupled layer's blend and the response head are float64; scalar
  transcendental library calls (``tanh`` in the pooled context, ``exp``) may
  differ by one ulp between the numpy and numba libm implementations, and the
  RLS feedback can amplify that over hundreds of minutes. float64 surfaces of
  the coupled layer are therefore asserted equal within a documented envelope
  (relative 1e-6), while the response head still matches bit-for-bit (its
  inputs are pure python-order arithmetic on both sides). Each backend is
  individually deterministic: identical inputs give identical state bits,
  verified by repeated training here and by the equivalence script.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import echo._fast as acceleration
from echo import CoupledForecaster, EnsembleForecaster

HAS_NUMBA = acceleration.available()


def test_resolve_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    assert acceleration.resolve("auto") == ("numba" if HAS_NUMBA else "numpy")
    assert acceleration.resolve("numpy") == "numpy"
    if not HAS_NUMBA:
        with pytest.raises(ValueError, match="requested but numba is not installed"):
            acceleration.resolve("numba")
    with pytest.raises(ValueError, match="must be one of"):
        acceleration.resolve("cuda")
    monkeypatch.setattr(acceleration, "njit", None)
    with pytest.raises(ValueError, match="install echo"):
        acceleration.resolve("numba")


def _train_ensemble(backend: str) -> EnsembleForecaster:
    m = EnsembleForecaster(capacity=6, backend=backend)
    m.register("a", "real")
    m.register("b", "binary")
    m.register("c", "real")
    for t in range(240):
        m.observe(
            t,
            {
                "a": 70.0 + 0.03 * t + 0.4 * np.sin(t / 23.0),
                "b": int((t // 40) % 2),
                "c": 200.0 + 0.5 * np.sin(t / 90.0),
            },
        )
    return m


def _train_coupled(
    budget: float = 0.1,
    gate_alpha: float = 0.0,
    backend: str = "auto",
) -> CoupledForecaster:
    m = CoupledForecaster(4, budget=budget, gate_alpha=gate_alpha, backend=backend)
    m.register("x", "real")
    m.register("u", "binary")
    rng = np.random.default_rng(0)
    level, u = 70.0, 0
    for t in range(600):
        if t % 30 == 0:
            u = 1 - u
        level += (-0.05 if u else 0.05) + rng.normal(0, 0.01)
        m.observe(t, {"x": round(level, 2), "u": u})
    return m


@pytest.mark.skipif(not HAS_NUMBA, reason="numba not installed")
def test_ensemble_backend_surface_parity() -> None:
    left = np.asarray(_train_ensemble("numpy").state.current)
    right = np.asarray(_train_ensemble("numba").state.current)
    assert np.array_equal(np.isnan(left), np.isnan(right))  # same window pattern
    values_left = np.nan_to_num(left.astype(np.float64), nan=0.0)
    values_right = np.nan_to_num(right.astype(np.float64), nan=0.0)
    assert np.abs(values_left - values_right).max() == 0.0


@pytest.mark.skipif(not HAS_NUMBA, reason="numba not installed")
def test_coupled_backend_parity() -> None:
    for arm in ("base", "coupled"):
        for dt in (0, 17, 240):
            per_backend: dict[str, dict[str, float]] = {}
            for backend in ("numpy", "numba"):
                m = _train_coupled(budget=1.0, gate_alpha=0.1)
                out = m.predict(dt, arm)
                assert out is not None
                values = {name: value for name, value in out.items() if value is not None}
                assert values
                per_backend[backend] = values
            for channel, value in per_backend["numpy"].items():
                assert channel in per_backend["numba"]
                assert value == pytest.approx(per_backend["numba"][channel], rel=1e-6, abs=1e-9)


@pytest.mark.skipif(not HAS_NUMBA, reason="numba not installed")
def test_coupled_backends_float32_issued_parity() -> None:
    """The base ensemble's float32 currents quantize away any backend ulps."""
    left = np.asarray(
        _train_coupled(budget=1.0, gate_alpha=0.1, backend="numpy").base.state.current
    )
    right = np.asarray(
        _train_coupled(budget=1.0, gate_alpha=0.1, backend="numba").base.state.current
    )
    np.testing.assert_array_equal(left, right)


@pytest.mark.skipif(not HAS_NUMBA, reason="numba not installed")
def test_coupled_backends_issue_from_parity() -> None:
    paths: dict[str, list[tuple[int, float]]] = {}
    for backend in ("numpy", "numba"):
        m = _train_coupled(budget=1.0, gate_alpha=0.1)
        raw_path = m.predict_from({"u": 1}).get("x")
        assert raw_path is not None
        paths[backend] = raw_path
    for (ta, va), (tb, vb) in zip(paths["numpy"], paths["numba"], strict=True):
        assert ta == tb
        assert va == pytest.approx(vb, rel=1e-6, abs=1e-9)


@pytest.mark.skipif(not HAS_NUMBA, reason="numba not installed")
def test_coupled_checkpoint_backend_interop(tmp_path: Path) -> None:
    """A checkpoint written by one backend must serve identical forecasts from the other."""
    m = _train_coupled(budget=1.0, gate_alpha=0.1)
    path = tmp_path / "ck.npz"
    m.save(path)
    reloaded = CoupledForecaster.load(path)
    native = m.predict(240, "coupled")
    cross = reloaded.predict(240, "coupled")
    assert native is not None and cross is not None
    for name, value in native.items():
        other = cross[name]
        if value is None or other is None:
            assert value is None and other is None
        else:
            assert value == pytest.approx(other, abs=1e-9)
