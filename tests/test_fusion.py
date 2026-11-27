"""Tests for cross-channel state fusion (:mod:`echo.fusion`) integrated in ECHO."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from echo import CoupledForecaster, FusionState


def _trained_two_room_model(minutes: int = 360) -> CoupledForecaster:
    """Two coupled real channels + one binary actuator driving ``x`` upward when on."""
    m = CoupledForecaster(6)
    m.register("x", "real")
    m.register("y", "real")
    m.register("u", "binary")
    rng = np.random.default_rng(42)
    x, y, u = 68.0, 66.0, 0
    for t in range(minutes):
        if t % 20 == 0:
            u = 1 - u
        y += 0.015 * np.sin(t / 35.0) + rng.normal(0, 0.005)
        x += (0.08 if u else -0.04) + 0.015 * (y - x) + rng.normal(0, 0.005)
        m.observe(t, {"x": round(x, 3), "y": round(y, 3), "u": u})
    return m


def test_fusion_state_attached_and_live_predict_zero_exact() -> None:
    m = _trained_two_room_model(120)
    assert isinstance(m.fusion, FusionState)
    prev_x = m.predict(0.0)["x"]
    prev_y = m.predict(0.0)["y"]
    assert prev_x is not None and prev_y is not None
    next_x = round(prev_x + 0.03, 3)
    next_y = round(prev_y - 0.01, 3)
    m.observe(120, {"x": next_x, "y": next_y, "u": 1})
    p0 = m.predict(0.0)
    assert p0["x"] == pytest.approx(next_x, abs=0.0)
    assert p0["y"] == pytest.approx(next_y, abs=0.0)
    assert p0["x"] == pytest.approx(float(m.base.state.last[m.registry["x"]]), abs=0.0)
    assert m.state_bytes > 0


def test_fusion_propagates_silent_channel_by_binary_actuator() -> None:
    """When ``x`` goes silent, ``predict(0)``, ``predict(40)``, and ``predict_from``
    propagate in the learned direction of the live binary actuator ``u``."""
    base_hi = _trained_two_room_model(360)
    base_lo = _trained_two_room_model(360)
    start_x = base_hi.predict(0.0)["x"]
    assert start_x is not None

    for t in range(360, 450):
        # Silence x for 90 minutes while holding u=1 vs u=0
        base_hi.observe(t, {"y": 66.0, "u": 1})
        base_lo.observe(t, {"y": 66.0, "u": 0})

    p0_hi = base_hi.predict(0.0)["x"]
    p0_lo = base_lo.predict(0.0)["x"]
    p40_hi = base_hi.predict(40.0)["x"]
    p40_lo = base_lo.predict(40.0)["x"]
    base_arm = base_hi.predict(0.0, arm="base")["x"]
    assert p0_hi is not None and p0_lo is not None
    assert p40_hi is not None and p40_lo is not None
    assert base_arm == pytest.approx(start_x, abs=0.0)  # base arm remains unshifted
    assert p0_hi > start_x + 0.5
    assert p0_lo < start_x - 0.5
    assert p0_hi > p0_lo + 1.5
    assert p40_hi > p40_lo + 1.5

    # predict_from starts at the fused anchor when silent
    path = base_hi.predict_from({"u": 0})["x"]
    assert path is not None and path[0] == (0, p0_hi)


def test_fusion_tracks_correlated_real_neighbor_during_outage() -> None:
    """A silent real channel tracks a correlated live real neighbor via fusion."""
    m = CoupledForecaster(4)
    m.register("x", "real")
    m.register("y", "real")
    rng = np.random.default_rng(11)
    for t in range(420):
        y = 65.0 + 3.0 * np.sin(t / 40.0)
        x = y + 2.0 + rng.normal(0, 0.02)
        m.observe(t, {"x": round(x, 3), "y": round(y, 3)})

    last_x = m.predict(0.0)["x"]
    assert last_x is not None
    # Silence x for 180 minutes while y climbs steadily by +4.0
    errs_fused: list[float] = []
    errs_frozen: list[float] = []
    y0 = m.predict(0.0)["y"]
    assert y0 is not None
    for k in range(1, 181):
        y_now = y0 + 4.0 * (k / 180.0)
        x_true = y_now + 2.0
        m.observe(419 + k, {"y": round(y_now, 3)})
        pred = m.predict(0.0)["x"]
        assert pred is not None
        errs_fused.append(abs(pred - x_true))
        errs_frozen.append(abs(last_x - x_true))
    assert float(np.mean(errs_fused)) < 0.65 * float(np.mean(errs_frozen))


def test_fusion_single_channel_outage_stays_bounded() -> None:
    """With no other live channels, a silent channel stays finite and bounded."""
    m = CoupledForecaster(4)
    m.register("solo", "real")
    for t in range(150):
        m.observe(t, {"solo": 70.0 + 0.5 * np.sin(t / 15.0)})
    for t in range(150, 450):
        m.observe(t, {})
    val = m.predict(0.0)["solo"]
    assert val is not None and np.isfinite(val)
    lo = float(m.base.state.low[0]) - 4.0 * float(m.base.state.scale[0])
    hi = float(m.base.state.high[0]) + 4.0 * float(m.base.state.scale[0])
    assert lo - 1e-9 <= val <= hi + 1e-9


def test_admit_age_aware_recovery_and_spike_rejection() -> None:
    """After a multi-hour outage, legitimate drift is admitted immediately (0-min lag),
    while an extreme post-outage spike is still rejected."""
    m = _trained_two_room_model(300)
    # 240-minute outage on x while u=1 heats the room
    for t in range(300, 540):
        m.observe(t, {"y": 66.5, "u": 1})
    # Extreme spike on return must be rejected
    m.observe(540, {"x": 1e6, "y": 66.5, "u": 1})
    assert int(m.extra.rejected_extreme[m.registry["x"]]) >= 1
    p_after_spike = m.predict(0.0)["x"]
    assert p_after_spike is not None and p_after_spike < 200.0
    # Legitimate post-outage reading (+10 above pre-outage last) must snap immediately
    recovered = float(m.base.state.last[m.registry["x"]]) + 10.0
    m.observe(541, {"x": recovered, "y": 66.5, "u": 1})
    assert m.predict(0.0)["x"] == pytest.approx(recovered, abs=0.0)


def test_fusion_retire_clears_target_and_predictor_columns() -> None:
    d = 6
    m = _trained_two_room_model(200)
    jy = m.registry["y"]
    ju = m.registry["u"]
    m.retire("y")
    assert np.isnan(m.fusion.xhat[jy])
    assert np.all(m.fusion.rate_weights[jy, :] == 0.0)
    assert np.all(m.fusion.eq_weights[jy, :] == 0.0)
    assert np.all(m.fusion.rate_weights[:, 1 + jy] == 0.0)
    assert np.all(m.fusion.rate_weights[:, 1 + d + jy] == 0.0)
    assert np.all(m.fusion.eq_weights[:, 1 + jy] == 0.0)
    m.retire("u")
    assert np.all(m.fusion.rate_weights[:, 1 + ju] == 0.0)


def test_fusion_checkpoint_v3_roundtrip_and_v2_migration(tmp_path: Path) -> None:
    m = _trained_two_room_model(240)
    # Put x into an active outage before saving
    for t in range(240, 280):
        m.observe(t, {"y": 66.5, "u": 1})
    p3 = tmp_path / "v3.npz"
    m.save(p3)
    with np.load(p3, allow_pickle=False) as z:
        meta = json.loads(str(z["metadata"]))
        assert meta["format_version"] == 3
        raw_arrays: dict[str, Any] = {k: z[k] for k in z.files}

    # Exact v3 roundtrip during ongoing outage
    reloaded = CoupledForecaster.load(p3)
    for dt in (0, 10, 40, 240):
        assert reloaded.predict(dt) == pytest.approx(m.predict(dt), abs=0.0)
    for t in range(280, 300):
        obs = {"y": 66.6, "u": 1}
        m.observe(t, obs)
        reloaded.observe(t, obs)
    assert reloaded.predict(0.0) == pytest.approx(m.predict(0.0), abs=0.0)
    assert reloaded.predict(40.0) == pytest.approx(m.predict(40.0), abs=0.0)

    # Synthetic v2 checkpoint (no fus_* arrays) migrates cleanly via seed_from_base
    v2_arrays = {k: v for k, v in raw_arrays.items() if not k.startswith("fus_")}
    v2_meta = dict(meta)
    v2_meta["format_version"] = 2
    v2_arrays["metadata"] = np.array(json.dumps(v2_meta))
    p2 = tmp_path / "v2.npz"
    with p2.open("wb") as fh:
        np.savez_compressed(fh, **v2_arrays)
    migrated = CoupledForecaster.load(p2)
    assert migrated.fusion.xhat[migrated.registry["x"]] == pytest.approx(
        migrated.base.state.last[migrated.registry["x"]]
    )
    migrated.observe(280, {"x": 70.0, "y": 66.6, "u": 1})
    assert migrated.predict(0.0)["x"] == pytest.approx(70.0, abs=0.0)
