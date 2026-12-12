"""Regression tests for fusion audit findings (backend parity, rollout API edges)."""

from __future__ import annotations

import copy
import math

import numpy as np
import pytest

import echo._fast as acceleration
from echo import CoupledForecaster
from echo import fusion as fs
from echo._numeric import rls_step

HAS_NUMBA = acceleration.available()


def _train_gapped(backend: str, gap: int) -> CoupledForecaster:
    """Train a controlled system whose ``theta`` channel has observation gaps of ``gap`` ticks."""
    m = CoupledForecaster(capacity=8, backend=backend)
    m.register("theta", "real", role="state")
    m.register("omega", "real", role="exogenous")
    m.register("kappa", "binary", role="control")
    m.register("iota", "real", role="control")
    m.register("target", "real", role="sink")
    rng = np.random.default_rng(31)
    theta = 68.0
    for t in range(900):
        omega = 45 + 8 * math.sin(2 * math.pi * t / 180)
        kappa = int((t // 20) % 2)
        iota = 60.0 if (t // 30) % 2 else 0.0
        drift = -0.18 if 500 <= t < 540 else 0.0
        theta += 0.09 * kappa + 0.0006 * iota + 0.006 * (omega - theta) + drift
        theta += float(rng.normal(0, 0.003))
        obs: dict[str, float | None] = {
            "theta": round(theta, 3),
            "omega": round(omega, 3),
            "kappa": float(kappa),
            "iota": iota,
            "target": 70.0,
        }
        if t % 17 < gap - 1:  # drop gap-1 consecutive samples -> dt == gap
            obs["theta"] = None
        learn: dict[str, float] | bool = {"theta": 0.5} if 300 <= t < 350 else True
        m.observe(t, obs, learn=learn)
    return m


@pytest.mark.skipif(not HAS_NUMBA, reason="numba not installed")
@pytest.mark.parametrize("gap", [3, 5])
def test_numba_numpy_state_bit_identical_with_observation_gaps(gap: int) -> None:
    """Audit #18: numba must divide by dt exactly like numpy (not multiply by 1/dt)."""
    a = _train_gapped("numpy", gap).fusion
    b = _train_gapped("numba", gap).fusion
    assert a is not None and b is not None
    diffs: list[str] = []
    for name in fs.STATE_FIELDS:
        x = np.asarray(getattr(a, name))
        y = np.asarray(getattr(b, name))
        if not np.array_equal(x, y, equal_nan=x.dtype.kind == "f"):
            diffs.append(name)
    assert diffs == []


@pytest.fixture(scope="module")
def plant_numpy() -> CoupledForecaster:
    return _train_gapped("numpy", 2)


def _vec(d: dict[str, float | None]) -> np.ndarray:
    return np.array([np.nan if v is None else v for v in d.values()], dtype=float)


# ---- NaN learn weight: no update / frozen ------------------------------------


def test_rls_step_nan_learn_weight_is_noop() -> None:
    w = np.array([0.1, -0.2, 0.3])
    p = np.eye(3)
    w0, p0 = w.copy(), p.copy()
    rls_step(w, p, np.ones(3), 1.0, 0.99, None, learn_weight=float("nan"))
    assert np.array_equal(w, w0) and np.array_equal(p, p0)


@pytest.mark.skipif(not HAS_NUMBA, reason="numba not installed")
def test_numba_rls_kernel_nan_learn_weight_is_noop() -> None:
    w = np.array([0.1, -0.2, 0.3])
    p = np.eye(3)
    w0, p0 = w.copy(), p.copy()
    acceleration._rls_k(w, p, np.ones(3), 1.0, 0.99, float("nan"), float("nan"))  # pyright: ignore[reportPrivateUsage, reportAttributeAccessIssue, reportUnknownMemberType]
    assert np.array_equal(w, w0) and np.array_equal(p, p0)


def test_fusion_step_nan_learn_weight_matches_frozen(plant_numpy: CoupledForecaster) -> None:
    b = plant_numpy.base
    f = plant_numpy.fusion
    assert f is not None
    d = len(b.binary)
    safe = np.where(np.isfinite(f.last_obs), f.last_obs + 0.05, np.nan)
    t = int(np.max(f.last_time)) + 1
    states: list[fs.FusionState] = []
    for lw in (float("nan"), 0.0):
        s = copy.deepcopy(f)
        fs.step(
            safe.copy(),
            t,
            b.binary,
            b.state.first,
            b.state.scale,
            b.state.low,
            b.state.high,
            s,
            b.roles,
            learn_weights=np.full(d, lw),
        )
        states.append(s)
    for name in fs.STATE_FIELDS:
        x = np.asarray(getattr(states[0], name))
        y = np.asarray(getattr(states[1], name))
        assert np.array_equal(x, y, equal_nan=x.dtype.kind == "f"), name


# ---- hold= ndarray, sample() non-finite ---------------------------------------


def test_hold_accepts_1d_ndarray(plant_numpy: CoupledForecaster) -> None:
    seq = [1.0, 0.0, 1.0]
    r_list = plant_numpy.rollout(hold={"kappa": seq, "iota": [10.0, 20.0]})
    r_arr = plant_numpy.rollout(hold={"kappa": np.array(seq), "iota": np.array([10, 20])})
    assert np.array_equal(_vec(r_list.at(12)), _vec(r_arr.at(12)), equal_nan=True)
    with pytest.raises(ValueError, match="1-D"):
        plant_numpy.rollout(hold={"iota": np.ones((2, 2))})


def test_sample_maps_nonfinite_to_none() -> None:
    m = CoupledForecaster(capacity=4, backend="numpy")
    m.register("theta", "real", role="state")
    m.register("iota", "real", role="control")
    for t in range(5):
        m.observe(t, {"theta": 20.0 + 0.1 * t})
    r = m.rollout(hold={"iota": lambda k: 5.0})
    assert r.at(0)["iota"] is None
    out = r.sample([0, 0.5])
    assert out["iota"] == [(0, None), (0.5, None)]


# ---- lazy epistemic (numpy rollout) ------------------------------------------


def test_numpy_rollout_skips_epistemic_until_requested(
    plant_numpy: CoupledForecaster, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = 0
    real = fs._propagate_epi_numpy  # pyright: ignore[reportPrivateUsage]

    def counting(*args: object) -> None:
        nonlocal calls
        calls += 1
        real(*args)  # pyright: ignore[reportArgumentType]

    monkeypatch.setattr(fs, "_propagate_epi_numpy", counting)
    r = plant_numpy.rollout(hold={"kappa": 1.0})
    r.at(50)
    r.sample([10, 60.5])
    r.time_to("theta", 1e6, "above", max_steps=120)
    r.fork(hold={"kappa": 0.0}).at(150)
    assert calls == 0
    r.epistemic_uncertainty(10)
    assert calls > 0


def _eager(r: fs.Rollout) -> fs.Rollout:
    r.epistemic_uncertainty(0)  # switches the cursor to eager epistemic propagation
    return r


def test_lazy_epistemic_bit_identical_to_eager(plant_numpy: CoupledForecaster) -> None:
    m = plant_numpy

    def scenario(eager: bool) -> list[np.ndarray]:
        def mk(hold: dict[str, fs.HoldValue]) -> fs.Rollout:
            r = m.rollout(hold=hold)
            return _eager(r) if eager else r

        out: list[np.ndarray] = []
        r = mk({"kappa": 1.0, "iota": [10.0, 20.0, 30.0]})
        out.append(_vec(r.at(150)))
        out.append(_vec(r.epistemic_uncertainty(100)))
        out.append(_vec(r.uncertainty(250.5)))
        # fork chains, including zero-length forks with new holds
        g = mk({"kappa": 0.0})
        g.at(40)
        p = g.fork(hold={"kappa": 1.0})
        c = p.fork()
        c2 = c.fork(hold={"iota": 50.0})
        p.at(80)
        c2.at(90)
        out.append(_vec(c2.epistemic_uncertainty(120)))
        out.append(_vec(c.epistemic_uncertainty(60)))
        out.append(_vec(p.epistemic_uncertainty(85)))
        out.append(_vec(g.epistemic_uncertainty(45)))
        # batch from a forked cursor at the fork point and after time_to
        g2 = mk({"kappa": 0.0})
        g2.at(30)
        q = g2.fork(hold={"iota": 25.0})
        traj = np.zeros((2, 25, len(m.base.binary)))
        traj[1, :, m.base.registry["kappa"]] = 1.0
        mask = np.zeros(len(m.base.binary), dtype=bool)
        mask[m.base.registry["kappa"]] = True
        out.extend(q.batch(mask, traj))
        g2.time_to("theta", 1e6, "above", max_steps=200)
        out.extend(g2.batch(mask, traj))
        # callable child of a lazy parent
        h = mk({"kappa": 1.0})
        h.at(20)
        hc = h.fork(hold={"kappa": lambda k: float(k % 3 == 0)})
        out.append(_vec(hc.epistemic_uncertainty(60)))
        out.append(_vec(h.epistemic_uncertainty(40)))
        return out

    lazy = scenario(eager=False)
    eager = scenario(eager=True)
    assert len(lazy) == len(eager)
    for i, (a, b) in enumerate(zip(lazy, eager, strict=True)):
        assert np.array_equal(a, b, equal_nan=True), i
    assert float(np.nanmax(lazy[1])) > 0.0  # epistemic actually exercised


def test_zero_initialized_exogenous_scales_by_dynamic_range() -> None:
    """Zero-initialized exogenous channels must scale by observed dynamic range.

    When a ``ROLE_EXOGENOUS`` channel starts at ``0.0``, its frozen initial
    ``scale`` is ``0.1``. Normalizing by ``max((high - low) / 3.0, scale)``
    prevents feature saturation, velocity explosion, and false scale-matched
    pair gradients with unrelated small-scale ``ROLE_STATE`` channels, while
    maintaining exact NumPy / Numba parity across step, rollout, and batch.
    """
    models: dict[str, CoupledForecaster] = {}
    rollouts_ramp: dict[str, list[float]] = {}
    rollouts_zero: dict[str, list[float]] = {}
    batch_ramp: dict[str, np.ndarray] = {}

    exo_a_f = [500.0 * max(0.0, math.sin(math.pi * s / 480.0)) for s in range(480)]
    exo_c_f = [6.0 * (max(0.0, math.sin(math.pi * s / 480.0)) ** 2) for s in range(480)]
    check_steps = (10, 60, 120, 240, 360, 480)

    for backend in ("numpy", "numba"):
        m = CoupledForecaster(capacity=8, backend=backend)
        m.register("state", "real", role="state")
        m.register("ctrl", "binary", role="control")
        m.register("exo_a", "real", role="exogenous")
        m.register("exo_b", "real", role="exogenous")
        m.register("exo_c", "real", role="exogenous")

        y = 0.35
        for t in range(960):
            u = 1 if (t % 20 < (16 if 460 <= t <= 580 else 10)) else 0
            y += 0.45 * ((0.35 if u else 0.0) - y)
            phase = max(0.0, math.sin(math.pi * (t - 300) / 360.0)) if 300 <= t <= 660 else 0.0
            m.observe(
                t,
                {
                    "state": y,
                    "ctrl": float(u),
                    "exo_a": 200.0 * phase,
                    "exo_b": 180.0 * phase,
                    "exo_c": 2.0 * (phase**2),
                },
            )

        idx_state = m.base.registry["state"]
        idx_exo_a = m.base.registry["exo_a"]
        idx_exo_c = m.base.registry["exo_c"]
        assert float(m.base.state.scale[idx_exo_a]) == pytest.approx(0.1)
        assert float(m.base.state.scale[idx_exo_c]) == pytest.approx(0.1)

        r_ramp = m.rollout({"ctrl": 1.0, "exo_a": exo_a_f, "exo_b": 0.0, "exo_c": exo_c_f})
        r_zero = m.rollout({"ctrl": 1.0, "exo_a": 0.0, "exo_b": 0.0, "exo_c": 0.0})

        if backend == "numpy":
            ws = r_ramp._ws_np  # pyright: ignore[reportPrivateUsage]
            assert ws is not None
            expected_sc_a = (
                float(m.base.state.high[idx_exo_a]) - float(m.base.state.low[idx_exo_a])
            ) / 3.0
            assert float(ws.ctrl_scale[idx_exo_a]) == pytest.approx(expected_sc_a, rel=1e-12)
            assert not bool(ws.pair_compat[idx_state, idx_exo_a])

        vs_r = [float(r_ramp.at(k)["state"] or 0.0) for k in check_steps]
        vs_z = [float(r_zero.at(k)["state"] or 0.0) for k in check_steps]
        max_dev = max(abs(a - b) for a, b in zip(vs_r, vs_z, strict=True))
        assert max_dev < 0.05
        assert min(vs_r) >= 0.25 and max(vs_r) <= 0.40

        d = len(m.base.binary)
        hold_mask = np.zeros(d, dtype=bool)
        for nm in ("ctrl", "exo_a", "exo_b", "exo_c"):
            hold_mask[m.base.registry[nm]] = True
        traj = np.zeros((1, 480, d), dtype=np.float64)
        traj[0, :, m.base.registry["ctrl"]] = 1.0
        traj[0, :, idx_exo_a] = np.asarray(exo_a_f, dtype=np.float64)
        traj[0, :, idx_exo_c] = np.asarray(exo_c_f, dtype=np.float64)
        xhat_b, _ = m.rollout().batch(hold_mask, traj, compute_epistemic=False)
        for k, v_cur in zip(check_steps, vs_r, strict=True):
            assert float(xhat_b[0, k, idx_state]) == pytest.approx(v_cur, rel=1e-12, abs=1e-12)

        models[backend] = m
        rollouts_ramp[backend] = vs_r
        rollouts_zero[backend] = vs_z
        batch_ramp[backend] = xhat_b

    np.testing.assert_allclose(
        models["numpy"].fusion.rate_weights,
        models["numba"].fusion.rate_weights,
        rtol=1e-11,
        atol=1e-11,
    )
    np.testing.assert_allclose(
        models["numpy"].fusion.eq_weights,
        models["numba"].fusion.eq_weights,
        rtol=1e-11,
        atol=1e-11,
    )
    np.testing.assert_allclose(
        rollouts_ramp["numpy"], rollouts_ramp["numba"], rtol=1e-11, atol=1e-11
    )
    np.testing.assert_allclose(
        rollouts_zero["numpy"], rollouts_zero["numba"], rtol=1e-11, atol=1e-11
    )
    np.testing.assert_allclose(
        batch_ramp["numpy"], batch_ramp["numba"], rtol=1e-11, atol=1e-11
    )
