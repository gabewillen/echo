"""Regression tests for fusion audit findings (backend parity, rollout API edges)."""

from __future__ import annotations

import copy
import math
from unittest.mock import Mock

import numpy as np
import pytest

import echo._fast as acceleration
from echo import ControlSpec, CoupledForecaster, StateObjective
from echo import fusion as fs
from echo._numeric import rls_step

HAS_NUMBA = acceleration.available()


def _train_gapped(backend: str, gap: int) -> CoupledForecaster:
    """Train a controlled system whose ``theta`` channel has observation gaps of ``gap`` ticks."""
    m = CoupledForecaster(capacity=8, backend=backend)
    m.register(name="theta", kind="real", role="state")
    m.register(name="omega", kind="real", role="exogenous")
    m.register(name="kappa", kind="binary", role="control")
    m.register(name="iota", kind="real", role="control")
    m.register(name="target", kind="real", role="sink")
    rng = np.random.default_rng(seed=31)
    theta = 68.0
    for t in range(900):
        omega = 45 + 8 * math.sin(2 * math.pi * t / 180)
        kappa = int((t // 20) % 2)
        iota = 60.0 if (t // 30) % 2 else 0.0
        drift = -0.18 if 500 <= t < 540 else 0.0
        theta += 0.09 * kappa + 0.0006 * iota + 0.006 * (omega - theta) + drift
        theta += float(rng.normal(loc=0, scale=0.003))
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
        m.observe(timestamp=t, observations=obs, learn=learn)
    return m


@pytest.mark.skipif(not HAS_NUMBA, reason="numba not installed")
@pytest.mark.parametrize("gap", [3, 5])
def test_numba_numpy_state_bit_identical_with_observation_gaps(gap: int) -> None:
    """Audit #18: numba must divide by dt exactly like numpy (not multiply by 1/dt)."""
    a = _train_gapped(backend="numpy", gap=gap).fusion
    b = _train_gapped(backend="numba", gap=gap).fusion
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
    return _train_gapped(backend="numpy", gap=2)


def _vec(d: dict[str, float | None]) -> np.ndarray:
    return np.array([np.nan if v is None else v for v in d.values()], dtype=float)


# ---- NaN learn weight: no update / frozen ------------------------------------


def test_rls_step_nan_learn_weight_is_noop() -> None:
    w = np.array([0.1, -0.2, 0.3])
    p = np.eye(N=3)
    w0, p0 = w.copy(), p.copy()
    rls_step(
        weights=w,
        precision=p,
        features=np.ones(shape=3),
        target=1.0,
        forget=0.99,
        error_clip=None,
        learn_weight=float("nan"),
    )
    assert np.array_equal(w, w0) and np.array_equal(p, p0)


@pytest.mark.skipif(not HAS_NUMBA, reason="numba not installed")
def test_numba_rls_kernel_nan_learn_weight_is_noop() -> None:
    w = np.array([0.1, -0.2, 0.3])
    p = np.eye(N=3)
    w0, p0 = w.copy(), p.copy()
    acceleration._rls_k(  # pyright: ignore[reportPrivateUsage, reportUnknownMemberType]
        w=w,
        P=p,
        x=np.ones(shape=3),
        y=1.0,
        forget=0.99,
        error_clip=float("nan"),
        learn_weight=float("nan"),
    )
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
            safe=safe.copy(),
            t=t,
            binary=b.binary,
            first=b.state.first,
            scale=b.state.scale,
            low=b.state.low,
            high=b.state.high,
            s=s,
            roles=b.roles,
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
    assert np.array_equal(_vec(d=r_list.at(t=12)), _vec(d=r_arr.at(t=12)), equal_nan=True)
    with pytest.raises(ValueError, match="1-D"):
        plant_numpy.rollout(hold={"iota": np.ones((2, 2))})


def test_sample_maps_nonfinite_to_none() -> None:
    m = CoupledForecaster(capacity=4, backend="numpy")
    m.register(name="theta", kind="real", role="state")
    m.register(name="iota", kind="real", role="control")
    for t in range(5):
        m.observe(timestamp=t, observations={"theta": 20.0 + 0.1 * t})
    r = m.rollout(hold={"iota": lambda k: 5.0})
    assert r.at(t=0)["iota"] is None
    out = r.sample(times=[0, 0.5])
    assert out["iota"] == [(0, None), (0.5, None)]
    assert m.predict_from(hold={"iota": lambda k: 5.0}, at=[0, 0.5]) == out


# ---- lazy epistemic (numpy rollout) ------------------------------------------


def test_numpy_rollout_skips_epistemic_until_requested(
    plant_numpy: CoupledForecaster, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = fs._propagate_epi_numpy  # pyright: ignore[reportPrivateUsage]
    counting = Mock(wraps=real)
    monkeypatch.setattr(fs, "_propagate_epi_numpy", counting)
    r = plant_numpy.rollout(hold={"kappa": 1.0})
    r.at(t=50)
    r.sample(times=[10, 60.5])
    r.time_to(name="theta", level=1e6, direction="above", max_steps=120)
    r.fork(hold={"kappa": 0.0}).at(t=150)
    counting.assert_not_called()
    r.epistemic_uncertainty(t=10)
    assert counting.called


def _eager(r: fs.Rollout) -> fs.Rollout:
    r.epistemic_uncertainty(t=0)  # switches the cursor to eager epistemic propagation
    return r


def test_lazy_epistemic_bit_identical_to_eager(plant_numpy: CoupledForecaster) -> None:
    m = plant_numpy

    def scenario(eager: bool) -> list[np.ndarray]:
        def mk(hold: dict[str, fs.HoldValue]) -> fs.Rollout:
            r = m.rollout(hold=hold)
            return _eager(r=r) if eager else r

        out: list[np.ndarray] = []
        r = mk(hold={"kappa": 1.0, "iota": [10.0, 20.0, 30.0]})
        out.append(_vec(d=r.at(t=150)))
        out.append(_vec(d=r.epistemic_uncertainty(t=100)))
        out.append(_vec(d=r.uncertainty(t=250.5)))
        # fork chains, including zero-length forks with new holds
        g = mk(hold={"kappa": 0.0})
        g.at(t=40)
        p = g.fork(hold={"kappa": 1.0})
        c = p.fork()
        c2 = c.fork(hold={"iota": 50.0})
        p.at(t=80)
        c2.at(t=90)
        out.append(_vec(d=c2.epistemic_uncertainty(t=120)))
        out.append(_vec(d=c.epistemic_uncertainty(t=60)))
        out.append(_vec(d=p.epistemic_uncertainty(t=85)))
        out.append(_vec(d=g.epistemic_uncertainty(t=45)))
        # batch from a forked cursor at the fork point and after time_to
        g2 = mk(hold={"kappa": 0.0})
        g2.at(t=30)
        q = g2.fork(hold={"iota": 25.0})
        traj = np.zeros((2, 25, len(m.base.binary)))
        traj[1, :, m.base.registry["kappa"]] = 1.0
        mask = np.zeros(len(m.base.binary), dtype=bool)
        mask[m.base.registry["kappa"]] = True
        out.extend(q.batch(hold_mask=mask, hold_traj=traj))
        g2.time_to(name="theta", level=1e6, direction="above", max_steps=200)
        out.extend(g2.batch(hold_mask=mask, hold_traj=traj))
        # callable child of a lazy parent
        h = mk(hold={"kappa": 1.0})
        h.at(t=20)
        hc = h.fork(hold={"kappa": lambda k: float(k % 3 == 0)})
        out.append(_vec(d=hc.epistemic_uncertainty(t=60)))
        out.append(_vec(d=h.epistemic_uncertainty(t=40)))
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

    for backend in ("numpy", "numba") if HAS_NUMBA else ("numpy",):
        m = CoupledForecaster(capacity=8, backend=backend)
        m.register(name="state", kind="real", role="state")
        m.register(name="ctrl", kind="binary", role="control")
        m.register(name="exo_a", kind="real", role="exogenous")
        m.register(name="exo_b", kind="real", role="exogenous")
        m.register(name="exo_c", kind="real", role="exogenous")

        y = 0.35
        for t in range(960):
            u = 1 if (t % 20 < (16 if 460 <= t <= 580 else 10)) else 0
            y += 0.45 * ((0.35 if u else 0.0) - y)
            phase = max(0.0, math.sin(math.pi * (t - 300) / 360.0)) if 300 <= t <= 660 else 0.0
            m.observe(
                timestamp=t,
                observations={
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

        r_ramp = m.rollout(hold={"ctrl": 1.0, "exo_a": exo_a_f, "exo_b": 0.0, "exo_c": exo_c_f})
        r_zero = m.rollout(hold={"ctrl": 1.0, "exo_a": 0.0, "exo_b": 0.0, "exo_c": 0.0})

        if backend == "numpy":
            ws = r_ramp._ws_np  # pyright: ignore[reportPrivateUsage]
            assert ws is not None
            expected_sc_a = (
                float(m.base.state.high[idx_exo_a]) - float(m.base.state.low[idx_exo_a])
            ) / 3.0
            assert float(ws.ctrl_scale[idx_exo_a]) == pytest.approx(expected_sc_a, rel=1e-12)
            assert not bool(ws.pair_compat[idx_state, idx_exo_a])

        vs_r = [float(r_ramp.at(t=k)["state"] or 0.0) for k in check_steps]
        vs_z = [float(r_zero.at(t=k)["state"] or 0.0) for k in check_steps]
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
        xhat_b, _ = m.rollout().batch(hold_mask=hold_mask, hold_traj=traj, compute_epistemic=False)
        for k, v_cur in zip(check_steps, vs_r, strict=True):
            assert float(xhat_b[0, k, idx_state]) == pytest.approx(v_cur, rel=1e-12, abs=1e-12)

        models[backend] = m
        rollouts_ramp[backend] = vs_r
        rollouts_zero[backend] = vs_z
        batch_ramp[backend] = xhat_b

    if not HAS_NUMBA:
        return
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
    np.testing.assert_allclose(batch_ramp["numpy"], batch_ramp["numba"], rtol=1e-11, atol=1e-11)


def _train_large_excursion_plant(
    *, backend: str = "numpy", steps: int = 1800
) -> tuple[CoupledForecaster, float, float, float]:
    """Train a coupled 2-state plant where ``fast`` makes >14x scale excursions when actuated.

    ``zone`` evolves slowly around 68 while ``fast`` sits near ``zone`` ~70% of the time and
    jumps +48 when ``u == 1``. Includes a large-excursion ``sink`` channel to cover ROLE_SINK.
    """
    m = CoupledForecaster(capacity=8, backend=backend)
    m.register(name="zone", kind="real", role="state")
    m.register(name="fast", kind="real", role="state")
    m.register(name="aux_sink", kind="real", role="sink")
    m.register(name="exo", kind="real", role="exogenous")
    m.register(name="u", kind="binary", role="control")

    rng = np.random.default_rng(seed=2026)
    zone = 68.0
    fast = 68.0
    u = 0.0
    for t in range(steps):
        exo = 35.0 + 6.0 * math.sin(2.0 * math.pi * t / 720.0)
        if u < 0.5 and zone < 67.6:
            u = 1.0
        elif u > 0.5 and zone > 69.6:
            u = 0.0
        fast_eq = zone + 48.0 * u
        fast += (fast_eq - fast) * 0.35 + float(rng.normal(loc=0.0, scale=0.03))
        zone += (
            0.008 * (fast - zone)
            + 0.002 * (exo - zone)
            + float(rng.normal(loc=0.0, scale=0.005))
        )
        aux_sink = 0.5 * fast + 34.0
        m.observe(
            timestamp=t,
            observations={
                "zone": round(zone, 4),
                "fast": round(fast, 4),
                "aux_sink": round(aux_sink, 4),
                "exo": round(exo, 4),
                "u": u,
            },
        )
    return m, zone, fast, 35.0 + 6.0 * math.sin(2.0 * math.pi * (steps - 1) / 720.0)


def test_large_excursion_state_rollout_tracks_equilibrium() -> None:
    """A fast state with >10x base-scale excursions tracks equilibrium over 15 steps
    instead of saturating its self-damping and pinning to the physical hi_b clamp."""
    m, zone, fast, exo = _train_large_excursion_plant(backend="numpy")
    j_fast = m.base.registry["fast"]
    sc_fast = float(m.base.state.scale[j_fast])
    rng_fast = float(m.base.state.high[j_fast]) - float(m.base.state.low[j_fast])
    assert rng_fast > 10.0 * sc_fast

    # Anchor at idle (u=0, fast near zone) then roll out 15 steps with u=1
    t_next = 1800
    m.observe(
        timestamp=t_next,
        observations={
            "zone": 67.5,
            "fast": 67.5,
            "aux_sink": 67.75,
            "exo": exo,
            "u": 0.0,
        },
    )
    r = m.rollout(hold={"u": 1.0, "exo": exo})
    # Exact ground-truth 15-step trajectory under u=1
    z_sim, f_sim = 67.5, 67.5
    for _ in range(15):
        f_sim += (z_sim + 48.0 - f_sim) * 0.35
        z_sim += 0.008 * (f_sim - z_sim) + 0.002 * (exo - z_sim)

    pred_15 = r.at(t=15)["fast"]
    assert pred_15 is not None
    hi_b = float(m.base.state.high[j_fast]) + 4.0 * sc_fast
    assert pred_15 < hi_b - 5.0
    assert abs(pred_15 - f_sim) < 3.5
    assert math.isfinite(zone) and math.isfinite(fast)


def test_large_excursion_hard_max_does_not_falsely_block_actuation() -> None:
    """Closed-loop plan() with hard_max just above steady-state on a fast large-excursion
    state still actuates to warm the primary state instead of falsely refusing."""
    m, _, _, exo = _train_large_excursion_plant(backend="numba" if HAS_NUMBA else "numpy")
    m.observe(
        timestamp=1800,
        observations={
            "zone": 67.0,
            "fast": 67.0,
            "aux_sink": 67.5,
            "exo": exo,
            "u": 0.0,
        },
    )
    # True steady-state fast is ~67 + 48 = 115; place hard_max at 122 (just above equilibrium)
    plan = m.plan(
        states={
            "zone": StateObjective(low=69.0, high=71.0, weight=4.0),
            "fast": StateObjective(hard_max=122.0),
        },
        controls={"u": ControlSpec(values=(0.0, 1.0), effort_cost=0.1, switch_cost=1.0)},
        u_current={"u": 0.0},
        exogenous={"exo": exo},
        horizon=20,
    )
    assert plan.feasible
    assert plan.action["u"] == 1.0


@pytest.mark.skipif(not HAS_NUMBA, reason="numba not installed")
def test_large_excursion_numpy_numba_bit_exact_parity() -> None:
    """NumPy and Numba produce bit-identical state, rollout, and batch rollout on >10x states."""
    m_np, _, _, exo = _train_large_excursion_plant(backend="numpy", steps=900)
    m_nb, _, _, _ = _train_large_excursion_plant(backend="numba", steps=900)

    assert float(np.max(np.abs(m_np.fusion.rate_weights - m_nb.fusion.rate_weights))) == 0.0
    assert float(np.max(np.abs(m_np.fusion.eq_weights - m_nb.fusion.eq_weights))) == 0.0
    fin_xh = np.isfinite(m_np.fusion.xhat) | np.isfinite(m_nb.fusion.xhat)
    assert float(np.max(np.abs(m_np.fusion.xhat[fin_xh] - m_nb.fusion.xhat[fin_xh]))) == 0.0

    r_np = m_np.rollout(hold={"u": 1.0, "exo": exo})
    r_nb = m_nb.rollout(hold={"u": 1.0, "exo": exo})
    for k in (1, 5, 10, 15, 20):
        p_np = r_np.at(t=k)
        p_nb = r_nb.at(t=k)
        for ch in ("zone", "fast", "aux_sink"):
            v_np = p_np[ch]
            v_nb = p_nb[ch]
            assert v_np is not None and v_nb is not None
            assert abs(v_np - v_nb) == 0.0

    d = len(m_np.base.binary)
    hold_mask = np.zeros((2, d), dtype=bool)
    hold_mask[:, m_np.base.registry["u"]] = True
    hold_mask[:, m_np.base.registry["exo"]] = True
    hold_traj = np.zeros((2, 15, d), dtype=np.float64)
    hold_traj[0, :, m_np.base.registry["u"]] = 0.0
    hold_traj[1, :, m_np.base.registry["u"]] = 1.0
    hold_traj[:, :, m_np.base.registry["exo"]] = exo
    x_np, e_np = m_np.rollout().batch(hold_mask=hold_mask, hold_traj=hold_traj)
    x_nb, e_nb = m_nb.rollout().batch(hold_mask=hold_mask, hold_traj=hold_traj)
    fin = np.isfinite(x_np) | np.isfinite(x_nb)
    assert float(np.max(np.abs(x_np[fin] - x_nb[fin]))) == 0.0
    assert float(np.max(np.abs(e_np - e_nb))) == 0.0


def test_large_excursion_linearize_matches_finite_differences() -> None:
    """linearize() analytical Jacobians match central finite differences when u > 3 and
    asinh_knee > 1, covering both own_pos and pair_compat derivatives."""
    m, _, _, exo = _train_large_excursion_plant(backend="numpy", steps=900)
    j_fast = m.base.registry["fast"]
    # Choose an operating point far above first (u > 3) where asinh_knee > 1
    fast_hot = float(m.base.state.first[j_fast]) + 42.0
    hold_op: dict[str, float] = {"zone": 68.5, "fast": fast_hot, "exo": exo, "u": 1.0}
    lin = m.linearize(hold=hold_op, include_disturbance=False)

    ws = fs._init_rollout_numpy(  # pyright: ignore[reportPrivateUsage]
        s=m.fusion,
        t_now=899,
        binary=m.base.binary,
        last=m.base.state.last,
        first=m.base.state.first,
        scale=m.base.state.scale,
        low=m.base.state.low,
        high=m.base.state.high,
        hold_mask=np.zeros(len(m.base.binary), dtype=bool),
        roles=m.base.roles,
        include_disturbance=False,
    )
    assert float(ws.asinh_knee[j_fast]) > 1.0
    u_fast = (fast_hot - float(ws.safe_first[j_fast])) / float(ws.ctrl_scale[j_fast])
    assert u_fast > 3.0

    def _step_from(x_vals: dict[str, float]) -> np.ndarray:
        r = m.rollout(hold={"exo": exo, "u": x_vals["u"]}, include_disturbance=False)
        ws_r = r._ws_np  # pyright: ignore[reportPrivateUsage]
        assert ws_r is not None
        for nm in lin.state_names:
            ws_r.sim_xhat[m.base.registry[nm]] = x_vals[nm]
        nxt = r.at(t=1)
        return np.array([float(nxt[nm] or 0.0) for nm in lin.state_names], dtype=np.float64)

    eps = 1e-5
    base_next = _step_from(hold_op)
    # Check affine evaluation: x_{t+1} == A @ x0 + B @ u0 + c
    np.testing.assert_allclose(
        lin.A @ lin.x0 + lin.B @ lin.u0 + lin.c, base_next, rtol=1e-9, atol=1e-9
    )

    # Check d(x_{t+1})/d(state) against central finite differences
    for ci, cname in enumerate(lin.state_names):
        p_plus = dict(hold_op)
        p_minus = dict(hold_op)
        p_plus[cname] += eps
        p_minus[cname] -= eps
        fd_col = (_step_from(p_plus) - _step_from(p_minus)) / (2.0 * eps)
        np.testing.assert_allclose(lin.A[:, ci], fd_col, rtol=1e-5, atol=1e-5)


def test_large_excursion_sustained_100x_glitch_immunity() -> None:
    """A sustained 100x glitch does not corrupt high/feat_scale or blow up rollouts."""
    bk = "numba" if HAS_NUMBA else "numpy"
    m, zone, fast, exo = _train_large_excursion_plant(backend=bk)
    m_ref, _, _, _ = _train_large_excursion_plant(backend=bk)
    j_fast = m.base.registry["fast"]
    high_before = float(m.base.state.high[j_fast])
    low_before = float(m.base.state.low[j_fast])

    # Inject a sustained 100x glitch (+5000) for 10 consecutive ticks; compare against
    # an identical reference where the glitched channel is simply missing.
    for k in range(10):
        base_obs = {
            "zone": zone,
            "aux_sink": 0.5 * fast + 34.0,
            "exo": exo,
            "u": 0.0,
        }
        m.observe(timestamp=1800 + k, observations={**base_obs, "fast": fast + 5000.0})
        m_ref.observe(timestamp=1800 + k, observations=base_obs)

    # Glitch must be rejected without expanding base high/low (and hence feat_scale)
    assert float(m.base.state.high[j_fast]) == pytest.approx(high_before)
    assert float(m.base.state.low[j_fast]) == pytest.approx(low_before)

    # Normal observation resumes cleanly and 15-step rollout matches missing-only reference
    resume_obs = {
        "zone": 67.5,
        "fast": 67.5,
        "aux_sink": 67.75,
        "exo": exo,
        "u": 0.0,
    }
    m.observe(timestamp=1810, observations=resume_obs)
    m_ref.observe(timestamp=1810, observations=resume_obs)
    pred_15 = m.rollout(hold={"u": 1.0, "exo": exo}).at(t=15)["fast"]
    ref_15 = m_ref.rollout(hold={"u": 1.0, "exo": exo}).at(t=15)["fast"]
    assert pred_15 is not None and ref_15 is not None and math.isfinite(pred_15)
    assert pred_15 == pytest.approx(ref_15, abs=1e-12)
    assert 105.0 <= pred_15 <= 125.0


@pytest.mark.parametrize(
    "backend",
    ["numpy", pytest.param("numba", marks=pytest.mark.skipif(not HAS_NUMBA, reason="no numba"))],
)
def test_quantized_plateau_preserves_multicontrol_linearized_sensitivity(backend: str) -> None:
    """Co-moving controls split across multiple columns keep full linearized sensitivity
    through a quiet quantized plateau where shadow persistence error collapses."""
    rng = np.random.default_rng(42)
    m = CoupledForecaster(capacity=8, backend=backend)
    m.register(name="x", kind="real", role="state")
    m.register(name="u_main", kind="binary", role="control")
    m.register(name="u_gate", kind="binary", role="control")
    m.register(name="u_prod", kind="binary", role="control")
    m.register(name="u_other", kind="binary", role="control")

    q_step = 0.2
    x = 50.0
    u_main = 0.0
    u_gate = 1.0
    for t in range(600):
        # Cycle u_main + u_gate together (with occasional independent u_gate flips)
        # while u_other cycles independently.
        if t % 24 == 0:
            u_main = 1.0
            u_gate = 1.0
        elif t % 24 == 10:
            u_main = 0.0
        if t % 72 == 40:
            u_gate = 0.0
        elif t % 72 == 52:
            u_gate = 1.0
        u_prod = u_main * u_gate
        u_other = 1.0 if ((t // 15) % 2 == 0) else 0.0
        x += 0.14 * u_prod - 0.045 * (x - 49.0) + float(rng.normal(loc=0.0, scale=0.015))
        qx = round(x / q_step) * q_step
        m.observe(
            timestamp=t,
            observations={
                "x": qx,
                "u_main": u_main,
                "u_gate": u_gate,
                "u_prod": u_prod,
                "u_other": u_other,
            },
        )

    lin_before = m.linearize(include_disturbance=False)
    si = lin_before.state_names.index("x")
    ctrl_idx = [lin_before.control_names.index(nm) for nm in ("u_main", "u_gate", "u_prod")]
    gain_before = float(sum(lin_before.B[si, ci] for ci in ctrl_idx))
    assert gain_before > 0.06

    # Enter a 60-tick quiet/regulated plateau where the quantized sensor stays flat
    # within one quantization step so shadow_frz collapses toward shadow_err.
    x_hold = round(x / q_step) * q_step
    min_gain = gain_before
    for k in range(60):
        t = 600 + k
        u_other = 1.0 if ((t // 15) % 2 == 0) else 0.0
        m.observe(
            timestamp=t,
            observations={
                "x": x_hold,
                "u_main": 0.0,
                "u_gate": 1.0,
                "u_prod": 0.0,
                "u_other": u_other,
            },
        )
        if k % 10 == 9:
            lin_now = m.linearize(include_disturbance=False)
            gain_now = float(sum(lin_now.B[si, ci] for ci in ctrl_idx))
            min_gain = min(min_gain, gain_now)

    j_x = m.base.registry["x"]
    tr = fs._compute_trust(  # pyright: ignore[reportPrivateUsage]
        s=m.fusion,
        j=j_x,
        rj=fs.ROLE_STATE,
        d=len(m.base.roles),
        eff_roles=m.base.roles,
        sc_j=float(m.base.state.scale[j_x]),
        span_j=float(m.base.state.high[j_x] - m.base.state.low[j_x]),
        has_rate=int(m.fusion.rate_labels[j_x]) >= fs.WARM_LABELS,
        has_eq=int(m.fusion.eq_labels[j_x]) >= fs.WARM_LABELS,
    )
    assert tr >= 0.9
    assert min_gain >= 0.70 * gain_before


@pytest.mark.skipif(not HAS_NUMBA, reason="numba not installed")
def test_quantized_plateau_multicontrol_trust_numpy_numba_parity() -> None:
    """Collinear-cluster control trust and linearized Jacobians match across NumPy and Numba,
    and uncoupled random walks with many independent controls keep trust == 0.0."""
    models = {bk: CoupledForecaster(capacity=8, backend=bk) for bk in ("numpy", "numba")}
    for m in models.values():
        m.register(name="x", kind="real", role="state")
        m.register(name="u1", kind="binary", role="control")
        m.register(name="u2", kind="binary", role="control")
        m.register(name="u3", kind="binary", role="control")

    rng = np.random.default_rng(123)
    x = 50.0
    for t in range(520):
        u = 1.0 if (t < 420 and (t % 24) < 10) else 0.0
        if t < 420:
            x += 0.14 * u - 0.04 * (x - 49.0) + float(rng.normal(loc=0.0, scale=0.015))
        qx = round(x / 0.2) * 0.2
        obs = {"x": qx, "u1": u, "u2": u, "u3": u}
        for m in models.values():
            m.observe(timestamp=t, observations=obs)

    lin_np = models["numpy"].linearize(include_disturbance=False)
    lin_nb = models["numba"].linearize(include_disturbance=False)
    np.testing.assert_allclose(lin_np.A, lin_nb.A, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(lin_np.B, lin_nb.B, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(lin_np.c, lin_nb.c, rtol=0.0, atol=1e-12)

    # Uncoupled random walk with 16 independent controls must still have zero control trust
    rng_rw = np.random.default_rng(104)
    m_rw = CoupledForecaster(capacity=18, backend="numba")
    m_rw.register(name="rw", kind="real", role="state")
    for c in range(16):
        m_rw.register(name=f"u{c}", kind="binary", role="control")
    rw = 50.0
    for t in range(700):
        if t < 400:
            rw += float(rng_rw.normal(loc=0.0, scale=0.25))
        obs_rw: dict[str, float] = {"rw": rw}
        for c in range(16):
            obs_rw[f"u{c}"] = 1.0 if (t < 400 and ((t + c * 7) // (15 + c * 3)) % 2 == 0) else 0.0
        m_rw.observe(timestamp=t, observations=obs_rw)
    j_rw = m_rw.base.registry["rw"]
    tr_rw = fs._compute_trust(  # pyright: ignore[reportPrivateUsage]
        s=m_rw.fusion,
        j=j_rw,
        rj=fs.ROLE_STATE,
        d=len(m_rw.base.roles),
        eff_roles=m_rw.base.roles,
        sc_j=float(m_rw.base.state.scale[j_rw]),
        span_j=float(m_rw.base.state.high[j_rw] - m_rw.base.state.low[j_rw]),
        has_rate=int(m_rw.fusion.rate_labels[j_rw]) >= fs.WARM_LABELS,
        has_eq=int(m_rw.fusion.eq_labels[j_rw]) >= fs.WARM_LABELS,
    )
    assert tr_rw == 0.0
