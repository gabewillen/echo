"""Tests for Kulhavy (1987) directional forgetting and per-target driver sparsity."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

import echo._fast as acceleration
from echo import CoupledForecaster
from echo import fusion as fs
from echo._fusion_config import RATE_RIDGE
from echo._numeric import rls_step

_BACKENDS: list[str] = ["numpy", "numba"] if acceleration.available() else ["numpy"]


def test_rls_step_directional_forgetting_leaves_unexcited_column_invariant() -> None:
    """Kulhavy (1987) directional forgetting forgets only along the excited direction."""
    p = np.eye(4, dtype=np.float64)
    w = np.zeros(4, dtype=np.float64)

    # Excite column 1 along with intercept (col 0) so col 1 becomes well-identified.
    for t in range(240):
        u = 1.0 if (t % 2) == 0 else 0.0
        x = np.array([1.0, u, 0.0, 0.0], dtype=np.float64)
        y = 0.05 + 0.4 * u
        rls_step(weights=w, precision=p, features=x, target=y, forget=0.995)

    p1_after_train = float(p[1, 1])
    w1_after_train = float(w[1])
    p3_prior = float(p[3, 3])
    assert p1_after_train < 0.05
    assert p3_prior == pytest.approx(1.0, abs=0.0)

    # Now leave col 1 completely idle for 1000 ticks while col 0 and col 2 stay excited.
    for t in range(1000):
        u2 = 1.0 if (t % 4) < 2 else 0.0
        x = np.array([1.0, 0.0, u2, 0.0], dtype=np.float64)
        y = 0.05 - 0.2 * u2
        rls_step(weights=w, precision=p, features=x, target=y, forget=0.995)

    # Unexcited col 3 stays pinned at its exact initial prior; idle col 1 stays bounded
    # without exponential covariance windup and preserves its learned weight.
    assert float(p[3, 3]) == pytest.approx(1.0, abs=1e-15)
    assert float(p[1, 1]) < 0.06
    assert float(w[1]) == pytest.approx(w1_after_train, rel=0.05)
    np.testing.assert_array_equal(p, p.T)
    assert np.min(np.linalg.eigvalsh(p)) > 0.0


@pytest.mark.parametrize("backend", _BACKENDS)
def test_directional_forgetting_retains_trust_and_rollout_after_long_idle(backend: str) -> None:
    """After 600 idle ticks on u_a with quantized flat y and active u_b, u_a retains
    bounded precision, strong control trust, and learned rollout response."""
    model = CoupledForecaster(capacity=4, backend=backend)
    model.register(name="y", kind="real", role="state")
    model.register(name="u_a", kind="binary", role="control")
    model.register(name="u_b", kind="binary", role="control")

    y = 50.0
    for t in range(300):
        u_a = 1.0 if (t % 30) < 12 else 0.0
        y += 0.28 * u_a - 0.06 * (y - 50.0)
        qy = round(y / 0.2) * 0.2
        model.observe(timestamp=t, observations={"y": qy, "u_a": u_a, "u_b": 0.0})

    jy = model.registry["y"]
    ja = model.registry["u_a"]
    p0_ref = 1.0 / RATE_RIDGE
    assert float(model.fusion.rate_precision[jy, 1 + jy, 1 + jy]) == pytest.approx(
        p0_ref, abs=1e-15
    )

    p_a_trained = float(model.fusion.rate_precision[jy, 1 + ja, 1 + ja])
    base_off = model.rollout(hold={"u_a": 0.0, "u_b": 0.0}, include_disturbance=False).at(30)["y"]
    base_on = model.rollout(hold={"u_a": 1.0, "u_b": 0.0}, include_disturbance=False).at(30)["y"]
    assert base_off is not None and base_on is not None
    trained_delta = base_on - base_off
    assert trained_delta > 1.0

    # 600 ticks with u_a == 0 while y sits flat/quantized and u_b cycles actively.
    y_flat = round(y / 0.2) * 0.2
    for k in range(600):
        t = 300 + k
        u_b = 1.0 if (k % 20) < 8 else 0.0
        model.observe(timestamp=t, observations={"y": y_flat, "u_a": 0.0, "u_b": u_b})

    p0_after = float(model.fusion.rate_precision[jy, 1 + jy, 1 + jy])
    p_a_after = float(model.fusion.rate_precision[jy, 1 + ja, 1 + ja])
    assert p0_after == pytest.approx(p0_ref, abs=1e-15)
    assert p_a_after < 0.5 * p0_after
    assert p_a_after < max(2.0 * p_a_trained, 0.25 * p0_after)

    tr = fs._compute_trust(  # pyright: ignore[reportPrivateUsage]
        s=model.fusion,
        j=jy,
        rj=fs.ROLE_STATE,
        d=len(model.roles),
        eff_roles=model.roles,
        sc_j=float(model.base.state.scale[jy]),
        span_j=float(model.base.state.high[jy] - model.base.state.low[jy]),
        has_rate=int(model.fusion.rate_labels[jy]) >= fs.WARM_LABELS,
        has_eq=int(model.fusion.eq_labels[jy]) >= fs.WARM_LABELS,
    )
    assert tr > 0.5

    after_off = model.rollout(hold={"u_a": 0.0, "u_b": 0.0}, include_disturbance=False).at(30)["y"]
    after_on = model.rollout(hold={"u_a": 1.0, "u_b": 0.0}, include_disturbance=False).at(30)["y"]
    assert after_off is not None and after_on is not None
    after_delta = after_on - after_off
    assert after_delta > 0.5 * trained_delta


@pytest.mark.parametrize("backend", _BACKENDS)
def test_directional_forgetting_tracks_regime_change_on_excited_control(backend: str) -> None:
    """Excited controls still forget exponentially and track a drifting gain."""
    # Direct RLS regime-change tracking on an excited direction (with unexcited col pinned).
    p = np.eye(3, dtype=np.float64)
    w = np.zeros(3, dtype=np.float64)
    for t in range(300):
        u = 1.0 if (t % 2) == 0 else 0.0
        rls_step(
            weights=w,
            precision=p,
            features=np.array([1.0, u, 0.0], dtype=np.float64),
            target=0.1 + 0.4 * u,
            forget=0.99,
        )
    assert float(w[1]) == pytest.approx(0.4, abs=0.05)
    for t in range(600):
        u = 1.0 if (t % 2) == 0 else 0.0
        rls_step(
            weights=w,
            precision=p,
            features=np.array([1.0, u, 0.0], dtype=np.float64),
            target=0.1 - 0.4 * u,
            forget=0.99,
        )
    assert float(w[1]) < -0.35
    assert float(p[2, 2]) == pytest.approx(1.0, abs=1e-15)

    # End-to-end CoupledForecaster tracks a gradual gain increase on an excited control.
    model = CoupledForecaster(capacity=3, backend=backend)
    model.register(name="y", kind="real", role="state")
    model.register(name="u", kind="binary", role="control")

    y = 50.0
    for t in range(400):
        u = 1.0 if (t % 20) < 10 else 0.0
        y += 0.15 * u - 0.08 * (y - 50.0)
        model.observe(timestamp=t, observations={"y": y, "u": u})

    r0 = model.rollout(hold={"u": 0.0}, include_disturbance=False).at(20)["y"]
    r1 = model.rollout(hold={"u": 1.0}, include_disturbance=False).at(20)["y"]
    assert r0 is not None and r1 is not None
    delta_before = r1 - r0
    assert delta_before > 0.5

    for t in range(400, 1400):
        u = 1.0 if (t % 20) < 10 else 0.0
        gain = 0.15 + 0.25 * min(1.0, (t - 400) / 400.0)
        y += gain * u - 0.08 * (y - 50.0)
        model.observe(timestamp=t, observations={"y": y, "u": u})

    r0_new = model.rollout(hold={"u": 0.0}, include_disturbance=False).at(20)["y"]
    r1_new = model.rollout(hold={"u": 1.0}, include_disturbance=False).at(20)["y"]
    assert r0_new is not None and r1_new is not None
    assert (r1_new - r0_new) > 1.5 * delta_before


@pytest.mark.skipif(not acceleration.available(), reason="numba unavailable")
def test_directional_forgetting_numpy_numba_parity() -> None:
    """NumPy and Numba produce bit-matched precision and rollouts across idle stretches."""
    models = {bk: CoupledForecaster(capacity=4, backend=bk) for bk in ("numpy", "numba")}
    for m in models.values():
        m.register(name="y", kind="real", role="state")
        m.register(name="u_a", kind="binary", role="control")
        m.register(name="u_b", kind="binary", role="control")

    y = 50.0
    for t in range(200):
        u_a = 1.0 if (t % 24) < 10 else 0.0
        y += 0.25 * u_a - 0.06 * (y - 50.0)
        obs = {"y": round(y / 0.2) * 0.2, "u_a": u_a, "u_b": 0.0}
        for m in models.values():
            m.observe(timestamp=t, observations=obs)

    y_flat = round(y / 0.2) * 0.2
    for t in range(200, 720):
        u_b = 1.0 if (t % 20) < 8 else 0.0
        obs = {"y": y_flat, "u_a": 0.0, "u_b": u_b}
        for m in models.values():
            m.observe(timestamp=t, observations=obs)

    np.testing.assert_allclose(
        models["numpy"].fusion.rate_precision,
        models["numba"].fusion.rate_precision,
        rtol=0.0,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        models["numpy"].fusion.rate_weights,
        models["numba"].fusion.rate_weights,
        rtol=0.0,
        atol=1e-14,
    )
    r_np = models["numpy"].rollout(hold={"u_a": 1.0, "u_b": 0.0}, include_disturbance=False).at(30)
    r_nb = models["numba"].rollout(hold={"u_a": 1.0, "u_b": 0.0}, include_disturbance=False).at(30)
    assert r_np["y"] is not None and r_nb["y"] is not None
    assert r_np["y"] == pytest.approx(r_nb["y"], rel=0.0, abs=1e-12)


@pytest.mark.parametrize("backend", _BACKENDS)
def test_set_inputs_blocks_collinear_and_disallowed_drivers(backend: str) -> None:
    """Restricting y0 inputs to [u0, y1] prevents collinear u_shared and u1 from
    affecting y0 (exact 0.0 rollout change, zero weights, zero Jacobian entries)."""
    model = CoupledForecaster(capacity=6, backend=backend)
    model.register(name="y0", kind="real", role="state")
    model.register(name="y1", kind="real", role="state")
    model.register(name="e", kind="real", role="exogenous")
    model.register(name="u_shared", kind="binary", role="control")
    model.register(name="u0", kind="binary", role="control")
    model.register(name="u1", kind="binary", role="control")

    # Block u_shared, u1, and e on y0; block u_shared, u0, y0 on y1 so y1 only follows u1 + e.
    model.set_inputs("y0", ["u0", "y1"])
    model.set_inputs("y1", ["u1", "e"])

    y0 = 20.0
    y1 = 22.0
    for t in range(360):
        e = 10.0 + 4.0 * math.sin(2.0 * math.pi * t / 180.0)
        u0 = 1.0 if (t % 30) < 12 else 0.0
        u_shared = u0  # 100% collinear with u0!
        u1 = 1.0 if ((t + 10) % 28) < 10 else 0.0
        y0 += 0.25 * u0 + 0.02 * (y1 - y0) - 0.05 * (y0 - 20.0)
        y1 += 0.20 * u1 + 0.01 * (e - y1) - 0.05 * (y1 - 22.0)
        model.observe(
            timestamp=t,
            observations={
                "y0": y0,
                "y1": y1,
                "e": e,
                "u_shared": u_shared,
                "u0": u0,
                "u1": u1,
            },
        )

    j0 = model.registry["y0"]
    d = len(model.roles)
    p0_prior = 1.0 / RATE_RIDGE
    for blocked in ("u_shared", "u1", "e"):
        kb = model.registry[blocked]
        assert float(model.fusion.rate_weights[j0, 1 + kb]) == 0.0
        assert float(model.fusion.rate_weights[j0, 1 + d + kb]) == 0.0
        assert float(model.fusion.rate_precision[j0, 1 + kb, 1 + kb]) == pytest.approx(
            p0_prior, abs=0.0
        )
        assert float(model.fusion.rate_precision[j0, 1 + d + kb, 1 + d + kb]) == pytest.approx(
            p0_prior, abs=0.0
        )

    # Holding y1 constant isolates direct drivers of y0: changing u_shared or u1 yields exact 0.0.
    base_hold = {"y1": y1, "u_shared": 0.0, "u0": 0.0, "u1": 0.0, "e": 10.0}
    r_base = model.rollout(hold=base_hold, include_disturbance=False).at(30)["y0"]
    r_shared = model.rollout(hold={**base_hold, "u_shared": 1.0}, include_disturbance=False).at(30)[
        "y0"
    ]
    r_u1 = model.rollout(hold={**base_hold, "u1": 1.0}, include_disturbance=False).at(30)["y0"]
    r_exo = model.rollout(hold={**base_hold, "e": 35.0}, include_disturbance=False).at(30)["y0"]
    r_u0 = model.rollout(hold={**base_hold, "u0": 1.0}, include_disturbance=False).at(30)["y0"]
    assert r_base is not None and r_shared is not None and r_u1 is not None
    assert r_exo is not None and r_u0 is not None
    assert r_shared - r_base == 0.0
    assert r_u1 - r_base == 0.0
    assert r_exo - r_base == 0.0
    assert r_u0 - r_base > 0.5

    # Even without holding y1, u_shared drives neither y0 nor y1 -> exact 0.0 change on y0.
    free_base = {"u_shared": 0.0, "u0": 0.0, "u1": 0.0, "e": 10.0}
    f_base = model.rollout(hold=free_base, include_disturbance=False).at(30)["y0"]
    f_shared = model.rollout(hold={**free_base, "u_shared": 1.0}, include_disturbance=False).at(30)[
        "y0"
    ]
    assert f_base is not None and f_shared is not None
    assert f_shared - f_base == 0.0

    # Batch rollout must also produce exact 0.0 change for blocked controls.
    cursor = model.rollout(hold=base_hold, include_disturbance=False)
    hold_mask = np.zeros(d, dtype=np.bool_)
    for name in base_hold:
        hold_mask[model.registry[name]] = True
    hold_traj = np.zeros((3, 1, d), dtype=np.float64)
    for cand_idx, override in enumerate((None, "u_shared", "u1")):
        for name, val in base_hold.items():
            hold_traj[cand_idx, 0, model.registry[name]] = val
        if override is not None:
            hold_traj[cand_idx, 0, model.registry[override]] = 1.0
    xhat_paths, _ = cursor.batch(
        hold_mask=hold_mask,
        hold_traj=hold_traj,
        phase_steps=[30],
        compute_epistemic=False,
    )
    assert float(xhat_paths[1, 30, j0] - xhat_paths[0, 30, j0]) == 0.0
    assert float(xhat_paths[2, 30, j0] - xhat_paths[0, 30, j0]) == 0.0

    # Analytical linearization must have exact 0.0 sensitivity to blocked controls.
    lin = model.linearize(include_disturbance=False)
    si0 = lin.state_names.index("y0")
    ci_shared = lin.control_names.index("u_shared")
    ci_u0 = lin.control_names.index("u0")
    ci_u1 = lin.control_names.index("u1")
    assert float(lin.B[si0, ci_shared]) == 0.0
    assert float(lin.B[si0, ci_u1]) == 0.0
    assert float(lin.B[si0, ci_u0]) > 0.05


@pytest.mark.parametrize("backend", _BACKENDS)
def test_set_inputs_register_order_autogrow_reset_checkpoint_and_validation(
    backend: str, tmp_path: Path
) -> None:
    """Forward references in register(inputs=...), auto-grow, late registrations,
    cursor invalidation, reset to None, and checkpoint round-trip all work cleanly."""
    # Start with capacity=2 to force auto-grow across multiple registrations.
    model = CoupledForecaster(capacity=2, backend=backend)
    model.register(name="y0", kind="real", role="state", inputs=["u0", "y1"])
    model.register(name="y1", kind="real", role="state")
    model.register(name="u0", kind="binary", role="control")
    # Register u_late AFTER y0 already restricted its inputs: must stay blocked on y0.
    model.register(name="u_late", kind="binary", role="control")

    # Input validation
    with pytest.raises(KeyError):
        model.set_inputs("unknown", ["u0"])
    with pytest.raises(TypeError):
        model.set_inputs("y0", "u0")
    with pytest.raises(ValueError):
        model.set_inputs("y0", [""])

    y0 = 10.0
    y1 = 12.0
    for t in range(180):
        u0 = 1.0 if (t % 20) < 8 else 0.0
        y0 += 0.2 * u0 + 0.02 * (y1 - y0) - 0.05 * (y0 - 10.0)
        y1 += -0.04 * (y1 - 12.0)
        model.observe(timestamp=t, observations={"y0": y0, "y1": y1, "u0": u0, "u_late": u0})

    j0 = model.registry["y0"]
    k_late = model.registry["u_late"]
    assert float(model.fusion.rate_weights[j0, 1 + k_late]) == 0.0

    # Checkpoint round-trip preserves input restrictions and exact rollout predictions.
    ckpt = tmp_path / f"sparse_{backend}.npz"
    model.save(path=ckpt)
    restored = CoupledForecaster.load(path=ckpt, backend=backend)

    r_orig = model.rollout(hold={"y1": y1, "u0": 0.0, "u_late": 1.0}, include_disturbance=False).at(
        20
    )["y0"]
    r_rest = restored.rollout(
        hold={"y1": y1, "u0": 0.0, "u_late": 1.0}, include_disturbance=False
    ).at(20)["y0"]
    r_rest_zero = restored.rollout(
        hold={"y1": y1, "u0": 0.0, "u_late": 0.0}, include_disturbance=False
    ).at(20)["y0"]
    assert r_orig is not None and r_rest is not None and r_rest_zero is not None
    assert r_rest == r_orig
    assert r_rest - r_rest_zero == 0.0

    # Changing inputs invalidates existing rollout cursors; None restores unrestricted driving.
    cursor = restored.rollout(hold={"u0": 1.0}, include_disturbance=False)
    assert cursor.at(5)["y0"] is not None
    restored.set_inputs("y0", None)
    with pytest.raises(RuntimeError, match="stale"):
        cursor.at(10)

    # After resetting to None, u_late can now drive y0 during subsequent training.
    for t in range(180, 320):
        u_late = 1.0 if (t % 20) < 10 else 0.0
        y0 += 0.25 * u_late - 0.05 * (y0 - 10.0)
        restored.observe(
            timestamp=t, observations={"y0": y0, "y1": y1, "u0": 0.0, "u_late": u_late}
        )
    assert abs(float(restored.fusion.rate_weights[j0, 1 + k_late])) > 0.05


def test_set_inputs_trust_excludes_disallowed_controls() -> None:
    """_compute_trust only considers controls allowed in target's input mask."""
    model = CoupledForecaster(capacity=4, backend="numpy")
    model.register(name="y", kind="real", role="state")
    model.register(name="u_active", kind="binary", role="control")
    model.register(name="u_unused", kind="binary", role="control")

    y = 50.0
    for t in range(260):
        u = 1.0 if (t % 24) < 10 else 0.0
        y += 0.30 * u - 0.06 * (y - 50.0)
        model.observe(
            timestamp=t,
            observations={"y": round(y / 0.2) * 0.2, "u_active": u, "u_unused": 0.0},
        )

    # Force shadow skill to zero so only control trust can lift trust above 0.
    jy = model.registry["y"]
    model.fusion.shadow_err[jy] = 0.05 * float(model.base.state.high[jy] - model.base.state.low[jy])
    model.fusion.shadow_frz[jy] = model.fusion.shadow_err[jy]

    # Unrestricted: u_active gives strong control trust.
    tr_unrestricted = fs._compute_trust(  # pyright: ignore[reportPrivateUsage]
        s=model.fusion,
        j=jy,
        rj=fs.ROLE_STATE,
        d=len(model.roles),
        eff_roles=model.roles,
        sc_j=float(model.base.state.scale[jy]),
        span_j=float(model.base.state.high[jy] - model.base.state.low[jy]),
        has_rate=True,
        has_eq=False,
        input_mask=None,
    )
    assert tr_unrestricted > 0.5

    # Restrict y to only u_unused (blocking u_active): control trust must drop to 0.0.
    model.set_inputs("y", ["u_unused"])
    tr_restricted = fs._compute_trust(  # pyright: ignore[reportPrivateUsage]
        s=model.fusion,
        j=jy,
        rj=fs.ROLE_STATE,
        d=len(model.roles),
        eff_roles=model.roles,
        sc_j=float(model.base.state.scale[jy]),
        span_j=float(model.base.state.high[jy] - model.base.state.low[jy]),
        has_rate=True,
        has_eq=False,
        input_mask=model._input_mask,  # pyright: ignore[reportPrivateUsage]
    )
    assert tr_restricted == 0.0


@pytest.mark.parametrize("backend", _BACKENDS)
def test_transient_disturbance_spike_does_not_crush_control_trust(backend: str) -> None:
    """A single large transient spike widens all-time high-low span permanently, but must not
    inflate _compute_trust's rate noise scale and collapse ctrl_trust after the channel settles
    and sits flat for 150+ ticks."""
    rng = np.random.default_rng(seed=2026)
    model = CoupledForecaster(capacity=4, backend=backend)
    model.register(name="y", kind="real", role="state")
    model.register(name="u_a", kind="binary", role="control")

    y = 65.0
    step_q = 0.2
    # 1) Train binary control u_a on quantized state y with a single large (+12x) transient
    #    excursion early on, then continue normal cycling so shadow_err settles, then hold flat
    #    for 160 ticks.
    for t in range(1060):
        u_a = 1.0 if (t < 900 and (t % 48) < 12) else 0.0
        y += 0.06 * u_a - 0.015 * (y - 65.0) + float(rng.normal(loc=0.0, scale=0.004))
        y_obs = round(y / step_q) * step_q
        if 120 <= t < 140:
            # Large transient disturbance spike (+12 units, ~60x quantization step).
            y_obs += 12.0 * math.sin(math.pi * (t - 120) / 20.0)
        elif t >= 900:
            # 160 flat ticks after settling.
            y_obs = 64.6
        model.observe(timestamp=t, observations={"y": y_obs, "u_a": u_a})

    jy = model.registry["y"]
    s = model.fusion
    sc_j = float(model.base.state.scale[jy])
    span_j = float(model.base.state.high[jy] - model.base.state.low[jy])
    assert span_j > 10.0  # all-time span permanently expanded by the transient spike

    # Force shadow skill to zero so we specifically verify ctrl_trust stays high (> 0.8)
    # without being crushed by span_j > 10.0.
    s.shadow_frz[jy] = s.shadow_err[jy]
    tr = fs._compute_trust(  # pyright: ignore[reportPrivateUsage]
        s=s,
        j=jy,
        rj=fs.ROLE_STATE,
        d=len(model.roles),
        eff_roles=model.roles,
        sc_j=sc_j,
        span_j=span_j,
        has_rate=int(s.rate_labels[jy]) >= 60,
        has_eq=False,
        input_mask=None,
    )
    assert tr > 0.8, f"expected trust > 0.8 after spike+flat stretch, got {tr:.4f}"

    r_on = model.rollout(hold={"u_a": 1.0}, include_disturbance=False).at(30)["y"]
    r_off = model.rollout(hold={"u_a": 0.0}, include_disturbance=False).at(30)["y"]
    assert r_on is not None and r_off is not None
    assert r_on - r_off > 0.4, (
        f"expected retained positive rollout response, got {r_on - r_off:.4f}"
    )
