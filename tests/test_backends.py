"""Backend-parity tests: the numba fast path and the numpy port agree.

Parity envelope:

- the ensemble layer's emitted surfaces (`current`/`issued`) are float32, so
  any sub-ulp divergence between backends is quantized away: the fused kernels
  must reproduce the numpy kernels exactly there (asserted bit-equal).
- the coupled layer's blend and the response head are float64; scalar
  transcendental library calls (``arcsinh``/``tanh``/``exp``) may differ by
  one ulp between the numpy and numba libm implementations, and the RLS
  feedback can amplify that over hundreds of minutes. float64 surfaces of the
  coupled layer are therefore asserted equal within a documented envelope
  (relative 1e-6). Each backend is individually deterministic: identical inputs
  give identical state bits.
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
    budget: float = 1.0,
    gate_alpha: float = 0.1,
    adjust_labels: bool = False,
    backend: str = "auto",
    minutes: int = 360,
) -> CoupledForecaster:
    m = CoupledForecaster(
        4,
        budget=budget,
        gate_alpha=gate_alpha,
        adjust_labels=adjust_labels,
        backend=backend,
    )
    m.register("x", "real")
    m.register("u", "binary")
    rng = np.random.default_rng(0)
    level, u = 70.0, 0
    for t in range(minutes):
        if t % 12 == 0:
            u = 1 - u
        level += (-0.05 if u else 0.05) + rng.normal(0, 0.01)
        m.observe(t, {"x": round(level, 2), "u": u})
    return m


@pytest.mark.skipif(not HAS_NUMBA, reason="numba not installed")
def test_ensemble_backend_surface_parity() -> None:
    ens_np = _train_ensemble("numpy")
    ens_nb = _train_ensemble("numba")
    assert ens_np.backend == "numpy" and ens_nb.backend == "numba"
    left = np.asarray(ens_np.state.current)
    right = np.asarray(ens_nb.state.current)
    assert np.array_equal(np.isnan(left), np.isnan(right))  # same window pattern
    values_left = np.nan_to_num(left.astype(np.float64), nan=0.0)
    values_right = np.nan_to_num(right.astype(np.float64), nan=0.0)
    assert np.abs(values_left - values_right).max() == 0.0


@pytest.mark.skipif(not HAS_NUMBA, reason="numba not installed")
def test_coupled_backend_parity() -> None:
    models = {
        bk: _train_coupled(budget=1.0, gate_alpha=0.1, backend=bk) for bk in ("numpy", "numba")
    }
    assert models["numpy"].backend == "numpy" and models["numba"].backend == "numba"
    for arm in ("base", "coupled"):
        for dt in (0, 17, 240):
            out_np = models["numpy"].predict(dt, arm)
            out_nb = models["numba"].predict(dt, arm)
            for channel, val_np in out_np.items():
                val_nb = out_nb[channel]
                if val_np is None or val_nb is None:
                    assert val_np is None and val_nb is None
                else:
                    assert val_np == pytest.approx(val_nb, rel=1e-6, abs=1e-9)


@pytest.mark.skipif(not HAS_NUMBA, reason="numba not installed")
def test_coupled_adjust_labels_backend_parity() -> None:
    """Verify whatif label surgery (_rp_adjust / _rp_effect) matches across backends."""
    # Needs >50 switch labels for _LABEL_TRUST=50 to activate label surgery
    models = {
        bk: _train_coupled(budget=1.0, gate_alpha=0.1, adjust_labels=True, backend=bk, minutes=700)
        for bk in ("numpy", "numba")
    }
    resp_np = models["numpy"].resp
    assert resp_np is not None
    assert int(resp_np.counts[0, 1]) >= 50
    for dt in (10, 40, 240):
        out_np = models["numpy"].predict(dt, "coupled")
        out_nb = models["numba"].predict(dt, "coupled")
        for ch, val_np in out_np.items():
            val_nb = out_nb[ch]
            if val_np is None or val_nb is None:
                assert val_np is None and val_nb is None
            else:
                assert val_np == pytest.approx(val_nb, rel=1e-6, abs=1e-9)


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
        m = _train_coupled(budget=1.0, gate_alpha=0.1, backend=backend)
        raw_path = m.predict_from({"u": 1}).get("x")
        assert raw_path is not None
        paths[backend] = raw_path
    for (ta, va), (tb, vb) in zip(paths["numpy"], paths["numba"], strict=True):
        assert ta == tb
        assert va == pytest.approx(vb, rel=1e-6, abs=1e-9)


@pytest.mark.skipif(not HAS_NUMBA, reason="numba not installed")
def test_coupled_checkpoint_backend_interop(tmp_path: Path) -> None:
    """A checkpoint written by numpy must serve and continue identically on numba."""
    m = _train_coupled(budget=1.0, gate_alpha=0.1, backend="numpy", minutes=180)
    path = tmp_path / "ck.npz"
    m.save(path)
    reloaded = CoupledForecaster.load(path, backend="numba")
    assert reloaded.backend == "numba"
    for dt in (10, 40, 240):
        native = m.predict(dt, "coupled")
        cross = reloaded.predict(dt, "coupled")
        for name, value in native.items():
            other = cross[name]
            if value is None or other is None:
                assert value is None and other is None
            else:
                assert value == pytest.approx(other, abs=1e-9)
    # Continued training across backends stays within FP envelope
    for t in range(180, 200):
        obs = {"x": 70.1 + 0.02 * (t - 180), "u": int((t // 10) % 2)}
        m.observe(t, obs)
        reloaded.observe(t, obs)
    for name, value in m.predict(40, "coupled").items():
        other = reloaded.predict(40, "coupled")[name]
        if value is None or other is None:
            assert value is None and other is None
        else:
            assert value == pytest.approx(other, rel=1e-6, abs=1e-9)


@pytest.mark.skipif(not HAS_NUMBA, reason="numba not installed")
def test_coupled_outage_and_recovery_backend_parity() -> None:
    """Multi-hour sensor outage, post-outage extreme spike, and clean recovery
    stay within parity across numpy and numba backends."""
    models: dict[str, CoupledForecaster] = {}
    for bk in ("numpy", "numba"):
        m = CoupledForecaster(6, backend=bk)
        m.register("x", "real")
        m.register("y", "real")
        m.register("u", "binary")
        rng = np.random.default_rng(7)
        x, y, u = 70.0, 68.0, 0
        for t in range(460):
            if t % 20 == 0:
                u = 1 - u
            x += (0.06 if u else -0.04) + 0.01 * (y - x) + rng.normal(0, 0.005)
            y += 0.02 * np.sin(t / 40.0) + rng.normal(0, 0.005)
            if 260 <= t < 440:
                m.observe(t, {"y": round(y, 3), "u": u})
            elif t == 440:
                m.observe(t, {"x": 1e6, "y": round(y, 3), "u": u})
            else:
                m.observe(t, {"x": round(x, 3), "y": round(y, 3), "u": u})
        models[bk] = m

    m_np, m_nb = models["numpy"], models["numba"]
    assert int(m_np.extra.rejected_extreme[0]) == int(m_nb.extra.rejected_extreme[0]) >= 1
    np.testing.assert_allclose(m_np.fusion.xhat[:2], m_nb.fusion.xhat[:2], rtol=1e-6, atol=1e-9)
    for dt in (0, 10, 40, 240):
        out_np = m_np.predict(dt, "coupled")
        out_nb = m_nb.predict(dt, "coupled")
        for ch in ("x", "y"):
            val_np, val_nb = out_np[ch], out_nb[ch]
            assert val_np is not None and val_nb is not None
            assert val_np == pytest.approx(val_nb, rel=1e-6, abs=1e-9)


@pytest.mark.skipif(not HAS_NUMBA, reason="numba not installed")
def test_coupled_error_backend_parity() -> None:
    """model.error(delta_t) matches across numpy and numba backends."""
    models = {
        bk: _train_coupled(budget=1.0, gate_alpha=0.1, backend=bk, minutes=200)
        for bk in ("numpy", "numba")
    }
    for arm in ("base", "coupled"):
        for dt in (0, 15, 20, 120):
            e_np = models["numpy"].error(dt, arm)["x"]
            e_nb = models["numba"].error(dt, arm)["x"]
            assert e_np is not None and e_nb is not None
            assert e_np.uncertainty == pytest.approx(e_nb.uncertainty, rel=1e-6, abs=1e-9)
            if e_np.residual is None or e_nb.residual is None:
                assert e_np.residual is None and e_nb.residual is None
                assert e_np.z_score is None and e_nb.z_score is None
            else:
                assert e_np.residual == pytest.approx(e_nb.residual, rel=1e-6, abs=1e-9)
                assert e_np.z_score is not None and e_nb.z_score is not None
                assert e_np.z_score == pytest.approx(e_nb.z_score, rel=1e-5, abs=1e-8)


@pytest.mark.skipif(not HAS_NUMBA, reason="numba not installed")
def test_coupled_real_predict_from_backend_parity() -> None:
    """Real, mixed, and trajectory predict_from() rollouts match across backends."""
    models = {bk: CoupledForecaster(6, backend=bk) for bk in ("numpy", "numba")}
    for m in models.values():
        m.register("room", "real")
        m.register("outdoor", "real")
        m.register("heat", "binary")
    rng = np.random.default_rng(31)
    room = 70.0
    for t in range(260):
        outdoor = 42.0 + 12.0 * np.sin(2.0 * np.pi * t / 180.0)
        heat = int((t // 20) % 2)
        room += 0.06 * heat + 0.004 * (outdoor - room) + float(rng.normal(0.0, 0.005))
        obs = {"room": round(room, 3), "outdoor": round(outdoor, 2), "heat": float(heat)}
        for m in models.values():
            m.observe(t, obs)

    holds: list[dict[str, float | list[float]]] = [
        {"outdoor": 20.0},
        {"outdoor": [40.0 - 0.1 * k for k in range(120)], "heat": 0.0},
    ]
    for hold in holds:
        p_np = models["numpy"].predict_from(hold)["room"]
        p_nb = models["numba"].predict_from(hold)["room"]
        assert p_np is not None and p_nb is not None
        for (ta, va), (tb, vb) in zip(p_np, p_nb, strict=True):
            assert ta == tb
            assert va == pytest.approx(vb, rel=1e-6, abs=1e-9)
