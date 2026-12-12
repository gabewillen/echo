"""Coupled correction layer for ECHO.

The ensemble layer forecasts every channel independently, from what each
channel itself did. This module adds ECHO's C: a coupled correction that looks
at all channels together. After the ensemble has issued its own per-channel
candidate, a pooled cross-channel context — order statistics over non-saturating
``arcsinh`` channel levels plus per-channel short-term velocities and binary
duty cycles — conditions an online ridge head on the cross-channel structure;
the same layer's robust admission gate quarantines implausible packets before
the ensemble ever sees them.

At issue time each target gets a risk-weighted blend between its own ensemble
candidate and the coupled prediction, with an optional fast-MAE shrinkage gate
that pulls long-horizon blends toward the last anchor when recent errors favour
smaller moves across the target and the house.

What-if support (``predict_from`` / ``time_to``): a pure, read-only rollout
against the trained :mod:`echo.fusion` dynamics for any held real and/or binary
channels or step-by-step trajectories; empty holds return the trained dynamic
forecast. Nothing is copied and nothing is learned by these queries.

The pooled context is ``NPOOL + 2 * capacity`` wide, so its length always
follows the slot capacity; legacy v1 / ``coupled4g`` checkpoints load cleanly
by embedding their narrower tensors into the leading slots.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast, overload

import numpy as np
import numpy.typing as npt
from numpy.lib.npyio import NpzFile

from echo import _fast as _acceleration
from echo import control as ctrl
from echo import fusion as fs
from echo._numeric import dot, knot_interp, rls_project, rls_update_precision
from echo.ensemble import (
    HORIZONS,
    ROLE_CONTROL,
    ROLE_EXOGENOUS,
    ROLE_SINK,
    ROLE_STATE,
    ROLES,
    EnsembleForecaster,
    EnsembleState,
    UInt8Array,
    _next_capacity,  # pyright: ignore[reportPrivateUsage] - package-internal helper
    _validate_roles_array,  # pyright: ignore[reportPrivateUsage] - package-internal helper
    can_drive,
    default_roles_for_binary,
    extrapolate_prediction,
    fast_horizon_index,
    rebuild_ensemble_state,
    refresh_periods,
    scale_decay,
)
from echo.ensemble import checkpoint_key as base_checkpoint_key
from echo.ensemble import state_arrays as base_state_arrays
from echo.ensemble import step as ensemble_step

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]

NPOOL = 22
"""Cross-channel summaries in the pooled context."""
_SHRINK_GRID: FloatArray = np.array([0.0, 0.25, 0.5, 0.75, 1.0, 1.15], dtype=np.float64)
"""Interior shrinkage grid evaluated by the online fast-MAE gate (clamped at 1.0)."""
_CPL_PREC_INIT = 0.1
"""Initial coupled RLS precision diagonal (ridge = 10.0 for regularized cross-channel fit)."""


def n_context(d: int) -> int:
    """Width of the pooled context vector for ``d`` channels."""
    return NPOOL + 2 * d


STATE_FIELDS = (
    "buffer",
    "raw_count",
    "clipped",
    "quarantined",
    "contexts",
    "stamps",
    "bases",
    "bounds",
    "issued",
    "weights",
    "precision",
    "risk",
    "counts",
    "clock",
    "current",
    "labels",
    "seed_buffer",
    "seed_count",
    "trusted_buffer",
    "trusted_count",
    "reference_scale",
    "rejected_extreme",
    "move_ratio",
    "anchor_ring",
    "gate_mae",
    "gate_count",
    "gate_clock",
    "blended_ring",
    "pending_buffer",
    "pending_count",
    "ewma_fast",
    "ewma_slow",
)
"""Canonical field order used for checkpointing."""

# Checkpoint array keys for the coupled layer: identical to the field names
# except the two learned tensors, which the lab writer called W and P.
CHECKPOINT_KEYS: dict[str, str] = {
    name: ("W" if name == "weights" else "P" if name == "precision" else name)
    for name in STATE_FIELDS
}
# The lab writer (coupled4g v6-v8) used singular names for two tensors and
# predated the fast-MAE shrinkage gate arrays.
LEGACY_CHECKPOINT_KEYS: dict[str, str] = {
    **CHECKPOINT_KEYS,
    "contexts": "context",
    "counts": "count",
}
_V2_ONLY_COUPLED_FIELDS = frozenset({"gate_mae", "gate_count", "gate_clock", "blended_ring"})
_OPTIONAL_COUPLED_FIELDS = frozenset({"pending_buffer", "pending_count", "ewma_fast", "ewma_slow"})

# Channel axis of each per-channel coupled state tensor (retire support).
_CHANNEL_AXIS: dict[str, int] = {
    "buffer": 0,
    "raw_count": 0,
    "clipped": 0,
    "quarantined": 0,
    "bases": 2,
    "bounds": 1,
    "issued": 2,
    "weights": 1,
    "risk": 1,
    "counts": 1,
    "clock": 1,
    "current": 2,
    "labels": 1,
    "seed_buffer": 0,
    "seed_count": 0,
    "trusted_buffer": 0,
    "trusted_count": 0,
    "reference_scale": 0,
    "rejected_extreme": 0,
    "move_ratio": 0,
    "anchor_ring": 1,
    "gate_mae": 1,
    "gate_count": 1,
    "gate_clock": 1,
    "blended_ring": 2,
    "pending_buffer": 0,
    "pending_count": 0,
    "ewma_fast": 0,
    "ewma_slow": 0,
}


@dataclass(frozen=True, slots=True)
class ForecastError:
    """Per-channel forecast residual and rolling normal uncertainty at a horizon.

    - ``residual``: signed ``actual_now - forecast_issued_delta_t_ago`` (``None``
      when the channel is silent on the latest tick or no forecast from
      ``delta_t`` ago matured).
    - ``uncertainty``: ECHO's online rolling MAE for this channel at ``delta_t``
      (available even while the channel is silent; ``0.0`` when live at
      ``delta_t == 0``).
    - ``z_score``: ``residual / max(uncertainty, eps)`` — self-calibrated
      anomaly score in multiples of the channel's normal error (``None`` when
      ``residual`` is ``None``).
    """

    residual: float | None
    uncertainty: float
    z_score: float | None


@dataclass(slots=True)
class CoupledState:
    """Mutable, array-only state of the coupled correction layer.

    Owned by the :class:`CoupledForecaster` that allocated it; only this
    module's kernels write to it. Slot ``j`` belongs to channel ``j``.
    """

    buffer: FloatArray  # (d, 7) last 7 admitted values per channel
    raw_count: IntArray  # (d,) int64 real reports seen since allocation
    clipped: IntArray  # (d,) int64 reports rejected or clipped
    quarantined: IntArray  # (d,) int64 startup seed-phase reports
    contexts: FloatArray  # (B, F) pooled context ring
    stamps: IntArray  # (B,) int64 minute each context slot written
    bases: FloatArray  # (B, H, d) ensemble candidate at issue minute
    bounds: FloatArray  # (B, d) per-channel coupled correction budget
    issued: FloatArray  # (B, H, d) coupled predictions, ring by minute
    weights: FloatArray  # (H, d, F) coupled ridge heads
    precision: FloatArray  # (H, F, F) shared per-horizon RLS precision (init _CPL_PREC_INIT)
    risk: FloatArray  # (H, d, 2) EWMA [base loss, coupled loss]
    counts: IntArray  # (H, d) int64 matured labels
    clock: FloatArray  # (H, d) minute of the last matured label
    current: FloatArray  # (2, H, d) rows: base candidate, blended value
    labels: IntArray  # (H, d) int64 learned labels per horizon/channel
    seed_buffer: FloatArray  # (d, 21) startup quarantine sample
    seed_count: IntArray  # (d,) int64 seed samples captured
    trusted_buffer: FloatArray  # (d, 63) trusted reference ring
    trusted_count: IntArray  # (d,) int64 trusted reference samples
    reference_scale: FloatArray  # (d,) trusted scale used by the admission gate
    rejected_extreme: IntArray  # (d,) int64 extreme rejections
    move_ratio: FloatArray  # (d,) retained legacy diagnostic
    anchor_ring: FloatArray  # (B, d) ensemble last value at context write time
    gate_mae: FloatArray  # (H, d, 6) fast EWMA MAE across _SHRINK_GRID
    gate_count: IntArray  # (H, d) int64 matured gate labels
    gate_clock: FloatArray  # (H, d) minute of the last matured gate label
    blended_ring: FloatArray  # (B, H, d) pre-gate blended predictions
    pending_buffer: FloatArray  # (d, 5) consecutive coherent out-of-envelope readings
    pending_count: IntArray  # (d,) int64 streak length in pending_buffer
    ewma_fast: FloatArray  # (d,) fast cadence-adaptive EWMA for multi-scale momentum
    ewma_slow: FloatArray  # (d,) slow cadence-adaptive EWMA for multi-scale momentum


def allocate_state(d: int, H: int, B: int) -> CoupledState:
    """Allocate a fresh coupled state for ``d`` channels, ``H`` horizons and a
    ``B``-minute issued-prediction ring."""
    F = n_context(d)
    precision = np.zeros((H, F, F))
    for h in range(H):
        np.fill_diagonal(precision[h], _CPL_PREC_INIT)
    return CoupledState(
        buffer=np.full((d, 7), np.nan),
        raw_count=np.zeros(d, dtype=np.int64),
        clipped=np.zeros(d, dtype=np.int64),
        quarantined=np.zeros(d, dtype=np.int64),
        contexts=np.zeros((B, F)),
        stamps=np.full(B, -1, dtype=np.int64),
        bases=np.full((B, H, d), np.nan),
        bounds=np.zeros((B, d)),
        issued=np.full((B, H, d), np.nan),
        weights=np.zeros((H, d, F)),
        precision=precision,
        risk=np.zeros((H, d, 2)),
        counts=np.zeros((H, d), dtype=np.int64),
        clock=np.zeros((H, d)),
        current=np.full((2, H, d), np.nan),
        labels=np.zeros((H, d), dtype=np.int64),
        seed_buffer=np.full((d, 21), np.nan),
        seed_count=np.zeros(d, dtype=np.int64),
        trusted_buffer=np.full((d, 63), np.nan),
        trusted_count=np.zeros(d, dtype=np.int64),
        reference_scale=np.ones(d),
        rejected_extreme=np.zeros(d, dtype=np.int64),
        move_ratio=np.ones(d),
        anchor_ring=np.full((B, d), np.nan),
        gate_mae=np.zeros((H, d, len(_SHRINK_GRID))),
        gate_count=np.zeros((H, d), dtype=np.int64),
        gate_clock=np.zeros((H, d)),
        blended_ring=np.full((B, H, d), np.nan),
        pending_buffer=np.full((d, 5), np.nan),
        pending_count=np.zeros(d, dtype=np.int64),
        ewma_fast=np.full(d, np.nan),
        ewma_slow=np.full(d, np.nan),
    )


def state_arrays(state: CoupledState) -> dict[str, FloatArray]:
    """Field name -> array view, in :data:`STATE_FIELDS` checkpoint order."""
    return {name: getattr(state, name) for name in STATE_FIELDS}


def resize_state(state: CoupledState, new_capacity: int) -> CoupledState:
    """Allocate a larger :class:`CoupledState` preserving all existing slots and feature blocks."""
    old_d = state.buffer.shape[0]
    if new_capacity <= old_d:
        raise ValueError(f"new_capacity ({new_capacity}) must exceed current capacity ({old_d})")
    new_d = new_capacity
    new = allocate_state(new_d, H=state.risk.shape[0], B=state.stamps.shape[0])
    new.stamps[:] = state.stamps
    src_arrays = state_arrays(state)
    dst_arrays = state_arrays(new)
    for field_name, axis in _CHANNEL_AXIS.items():
        if field_name == "weights":
            continue
        src = src_arrays[field_name]
        dst = dst_arrays[field_name]
        selector: list[slice] = [slice(None)] * dst.ndim
        selector[axis] = slice(0, old_d)
        dst[tuple(selector)] = src
    # Feature-width F = NPOOL + 2 * d tensors: exact 2-block remap
    # [0 .. NPOOL+d) = pooled summaries + per-slot levels
    # [NPOOL+d .. NPOOL+2*d) = per-slot multi-scale dynamics / binary duty cycles
    old_blocks = (slice(0, NPOOL + old_d), slice(NPOOL + old_d, NPOOL + 2 * old_d))
    new_blocks = (slice(0, NPOOL + old_d), slice(NPOOL + new_d, NPOOL + new_d + old_d))
    for so, sn in zip(old_blocks, new_blocks, strict=True):
        new.contexts[:, sn] = state.contexts[:, so]
        new.weights[:, :old_d, sn] = state.weights[:, :, so]
    for so_i, sn_i in zip(old_blocks, new_blocks, strict=True):
        for so_j, sn_j in zip(old_blocks, new_blocks, strict=True):
            new.precision[:, sn_i, sn_j] = state.precision[:, so_i, so_j]
    return new


def _shrink_weights(weights: FloatArray, cap: float = 6.0) -> None:
    """L1-bounded coupled head weights: a disclosed numerical guard.

    The sum runs in python-float ascending order so the guard matches the
    numba kernel bit for bit (np.sum engages pairwise summation at length 8+).
    """
    level = 0.0
    for a in range(weights.shape[0]):
        value = weights[a]
        level += value if value >= 0.0 else -value
    if level > cap:
        weights *= cap / level


def _softmin_grid(profile: FloatArray, scale_j: float) -> float:
    """Softmin shrinkage weight over :data:`_SHRINK_GRID` (temperature 0.08 * best).

    Returns ``1.0`` directly whenever unshrunk ``g=1.0`` (or ``1.15``) is
    already optimal within 1%, preventing the asymmetric grid below 1.0 from
    artificially shrinking a winning forecast toward persistence."""
    best = float(profile[0])
    for gi in range(1, len(_SHRINK_GRID)):
        val = float(profile[gi])
        if val < best:
            best = val
    if float(profile[4]) <= 1.01 * best or float(profile[5]) <= 1.001 * best:
        return 1.0
    temp = max(0.08 * best, 0.001 * scale_j, 1e-10)
    num = 0.0
    den = 0.0
    for gi in range(len(_SHRINK_GRID)):
        w = float(np.exp(max(-50.0, -(float(profile[gi]) - best) / temp)))
        num += w * float(_SHRINK_GRID[gi])
        den += w
    return num / den


def admit(
    raw: FloatArray,
    binary: BoolArray,
    state: CoupledState,
    *,
    t: int = -1,
    last_time: IntArray | None = None,
    xhat: FloatArray | None = None,
    base: EnsembleState | None = None,
    fusion: fs.FusionState | None = None,
    roles: UInt8Array | None = None,
) -> FloatArray:
    """Robust admission gate with adaptive startup, dynamic envelope, and
    cross-channel corroborated regime confirmation.

    Binary channels must report 0 or 1 (otherwise the packet counts as
    clipped). Real ``ROLE_CONTROL`` channels bypass startup quarantine and
    outlier clipping so actuator step commands admit immediately. Real
    ``ROLE_SINK`` channels tolerate intentional step jumps while still blocking
    absurd sentinels. Real ``ROLE_STATE`` / ``ROLE_EXOGENOUS`` channels begin
    in an explicit startup quarantine (minimum 7 coherent low-spread samples,
    extending up to 21 samples whenever boot packets are noisy or corrupted),
    then maintain a trusted reference ring whose volatility-adaptive radius
    rejects extreme packets and softly clips uncorroborated moderate spikes
    without lagging quiet, quantized, or fast-ramping sensors.

    Out-of-envelope readings above the absurd-sentinel ceiling are rejected
    indefinitely. Below that ceiling, sustained physical regime shifts confirm
    dynamically: 1 tick when clean causally allowed peers' learned cross-channel
    equilibrium accurately predicts the jump, 2 consecutive coherent ticks when
    allowed peers simultaneously shift or an allowed control actuator switches
    (blocking any isolated or simultaneous 1-tick glitch), and 5 consecutive
    coherent ticks when uncorroborated. After an outage gap (``age >= 5``), the
    envelope widens smoothly with ``sqrt(age)`` and also accepts readings
    consistent with the fused estimate ``xhat``. Returns the admitted vector
    (nan where unsupported)."""
    d = len(raw)
    eff_roles = default_roles_for_binary(binary) if roles is None else roles
    out = np.full(d, np.nan)
    lt = fusion.last_time if (last_time is None and fusion is not None) else last_time
    xh = fusion.xhat if (xhat is None and fusion is not None) else xhat
    use_fus = fusion is not None and base is not None

    # Pre-pass: per-channel trusted summaries & peer/control transition flags so
    # every channel can check clean-peer equilibrium agreement and simultaneous shifts.
    locs = np.full(d, np.nan)
    mads = np.zeros(d)
    radii = np.zeros(d)
    absurds = np.zeros(d)
    spds = np.zeros(d)
    clean_in = np.zeros(d, dtype=bool)
    peer_shift = np.zeros(d, dtype=bool)
    ctrl_switched = np.zeros(d, dtype=bool)

    for j in range(d):
        v = raw[j]
        rj = int(eff_roles[j])
        if binary[j]:
            if np.isfinite(v) and (v == 0.0 or v == 1.0) and fusion is not None and t >= 0:
                max_lag = 12 if rj == ROLE_CONTROL else 2
                for lag in range(1, max_lag + 1):
                    at = t - lag
                    if at >= 0:
                        sl = at % 16
                        if (
                            fusion.ring_stamps[sl] == at
                            and np.isfinite(fusion.ring[sl, j])
                            and fusion.ring[sl, j] != v
                        ):
                            if rj == ROLE_CONTROL:
                                ctrl_switched[j] = True
                            else:
                                peer_shift[j] = True
                            break
            continue
        if rj == ROLE_CONTROL:
            if np.isfinite(v) and fusion is not None and t >= 0:
                span_c = 0.0
                if base is not None:
                    if np.isfinite(base.low[j]) and np.isfinite(base.high[j]):
                        span_c = max(float(base.high[j] - base.low[j]), float(base.scale[j]))
                    elif base.scale[j] > 0.0:
                        span_c = float(base.scale[j])
                thresh = max(1e-6, 0.05 * span_c)
                for lag in range(1, 13):
                    at = t - lag
                    if at >= 0:
                        sl = at % 16
                        if (
                            fusion.ring_stamps[sl] == at
                            and np.isfinite(fusion.ring[sl, j])
                            and abs(v - float(fusion.ring[sl, j])) > thresh
                        ):
                            ctrl_switched[j] = True
                            break
            continue
        if state.seed_count[j] >= 21 and state.trusted_count[j] > 0:
            n = min(63, int(state.trusted_count[j]))
            window = state.trusted_buffer[j, :n]
            loc = float(np.median(window))
            mad63 = float(np.median(np.abs(window - loc)))
            ref_scale = float(state.reference_scale[j])
            spd_phys = (
                float(fusion.step_speed[j] * base.scale[j])
                if (
                    fusion is not None
                    and base is not None
                    and fusion.step_speed[j] > 0.0
                    and base.scale[j] > 0.0
                )
                else 0.0
            )
            radius = max(12.0 * mad63, 4.0 * ref_scale, 8.0 * spd_phys, 1e-9)
            obs_span = (
                float(base.high[j] - base.low[j])
                if (base is not None and np.isfinite(base.low[j]) and np.isfinite(base.high[j]))
                else 0.0
            )
            if obs_span < 0.0:
                obs_span = 0.0
            data_scale = max(obs_span, 2.0 * mad63, abs(loc), 2.0 * spd_phys)
            if data_scale <= 1e-9:
                absurd_cap = max(1000.0 * ref_scale, 500.0)
            else:
                absurd_cap = max(
                    30.0 * data_scale, 40.0 * ref_scale, 60.0 * mad63, 100.0 * spd_phys
                )
            locs[j] = loc
            mads[j] = mad63
            radii[j] = radius
            absurds[j] = absurd_cap
            spds[j] = spd_phys
            if np.isfinite(v):
                dv = abs(v - loc)
                if dv <= radius:
                    clean_in[j] = True
                if dv <= absurd_cap and dv > max(4.0 * mad63, 0.5 * ref_scale, 3.0 * spd_phys):
                    peer_shift[j] = True

    eq_lin_cap = 200.0 / 3.0
    for j in range(d):
        v = raw[j]
        if not np.isfinite(v):
            continue
        rj = int(eff_roles[j])
        if binary[j]:
            if v == 0.0 or v == 1.0:
                out[j] = v
            else:
                state.clipped[j] += 1
            continue
        state.raw_count[j] += 1
        if rj == ROLE_CONTROL:
            out[j] = v
            continue
        if rj == ROLE_SINK:
            if state.seed_count[j] < 21:
                if abs(v) > 1e12:
                    state.rejected_extreme[j] += 1
                    state.clipped[j] += 1
                    continue
                state.seed_buffer[j, 0] = v
                state.seed_count[j] = 21
                state.reference_scale[j] = max(0.05 * abs(v), 0.1)
                state.trusted_buffer[j, 0] = v
                state.trusted_count[j] = 1
                state.buffer[j, :] = v
                out[j] = v
                continue
            loc = float(locs[j])
            absurd_cap = float(absurds[j])
            if abs(v - loc) > absurd_cap:
                state.pending_count[j] = 0
                state.rejected_extreme[j] += 1
                state.clipped[j] += 1
                continue
            state.pending_count[j] = 0
            ref_scale = float(state.reference_scale[j])
            mad63 = float(mads[j])
            new_ref = max(ref_scale, 0.05 * abs(v), 1.5 * mad63)
            if new_ref > ref_scale:
                state.reference_scale[j] = new_ref
            state.buffer[j, int(state.trusted_count[j]) % 7] = v
            state.trusted_buffer[j, int(state.trusted_count[j]) % 63] = v
            state.trusted_count[j] += 1
            out[j] = v
            continue
        if state.seed_count[j] < 21:
            sc = int(state.seed_count[j])
            state.seed_buffer[j, sc] = v
            sc += 1
            state.seed_count[j] = sc
            if sc < 7:
                state.quarantined[j] += 1
                continue
            sub = state.seed_buffer[j, :sc]
            med = float(np.median(sub))
            mad = float(np.median(np.abs(sub - med)))
            scale0 = max(0.05 * abs(med), 0.1)
            tol = max(6.0 * mad, 1e-6 * max(1.0, abs(med)))
            early_ok = False
            if sc < 21:
                n_in = 0
                for k in range(sc):
                    if abs(sub[k] - med) <= tol:
                        n_in += 1
                early_ok = (
                    n_in == sc
                    and mad <= 0.25 * scale0
                    and abs(v - med) <= max(6.0 * mad, 0.25 * scale0)
                )
                if not early_ok:
                    state.quarantined[j] += 1
                    continue
            state.reference_scale[j] = max(scale0, 1.5 * mad)
            for k in range(sc):
                if abs(sub[k] - med) <= tol:
                    slot = int(state.trusted_count[j]) % 63
                    state.trusted_buffer[j, slot] = sub[k]
                    state.trusted_count[j] += 1
            state.seed_count[j] = 21
            init_val = v if early_ok else med
            state.buffer[j, :] = init_val
            out[j] = init_val
            continue

        loc = float(locs[j])
        mad63 = float(mads[j])
        ref_scale = float(state.reference_scale[j])
        radius = float(radii[j])
        absurd_cap = float(absurds[j])
        spd_phys = float(spds[j])
        age = t - int(lt[j]) if (t >= 0 and lt is not None and int(lt[j]) >= 0) else 0
        if age >= 5:
            gap_allow = min(6.0, 0.5 * float(np.sqrt(age / 15.0))) * max(ref_scale, 2.0 * spd_phys)
            dist = abs(v - loc)
            if xh is not None and np.isfinite(xh[j]):
                dist = min(dist, abs(v - float(xh[j])))
            rejected = dist > radius + gap_allow
        else:
            rejected = abs(v - loc) > radius

        corroborated = False
        for k in range(d):
            if (
                k != j
                and can_drive(int(eff_roles[k]), rj)
                and (ctrl_switched[k] or peer_shift[k])
            ):
                corroborated = True
                break

        if (
            rejected
            and abs(v - loc) <= absurd_cap
            and corroborated
            and base is not None
            and np.isfinite(base.low[j])
            and np.isfinite(base.high[j])
            and float(base.low[j]) - ref_scale <= v <= float(base.high[j]) + ref_scale
            and xh is not None
            and np.isfinite(xh[j])
            and abs(v - float(xh[j])) <= radius
        ):
            rejected = False

        # Evaluate cross-channel equilibrium corroboration from CLEAN causally allowed peers only
        eq_strong = False
        eq_mod = False
        if (
            use_fus
            and fusion is not None
            and base is not None
            and (rejected or abs(v - loc) > max(3.0 * mad63, 0.15 * ref_scale))
            and abs(v - loc) <= absurd_cap
            and int(fusion.eq_labels[j]) >= 60
            and float(fusion.eq_mad[j]) > 1e-6
            and np.isfinite(base.first[j])
            and float(base.scale[j]) > 0.0
        ):
            eq_skill = 1.0 - float(fusion.eq_err[j]) / float(fusion.eq_mad[j])
            if eq_skill >= 0.45:
                phi_e = np.zeros(d + 1)
                phi_e[0] = 1.0
                n_clean = 0
                for k in range(d):
                    rk = int(eff_roles[k])
                    if k == j or binary[k] or rk == ROLE_CONTROL or not can_drive(rk, rj):
                        continue
                    if not (np.isfinite(base.first[k]) and float(base.scale[k]) > 0.0):
                        continue
                    lv = float(raw[k]) if clean_in[k] else float(fusion.xhat[k])
                    if clean_in[k]:
                        n_clean += 1
                    if np.isfinite(lv):
                        ze = ((lv - float(base.first[k])) / float(base.scale[k])) / 3.0
                        phi_e[1 + k] = max(-eq_lin_cap, min(eq_lin_cap, ze))
                if n_clean >= 1:
                    se = max(-eq_lin_cap, min(eq_lin_cap, dot(fusion.eq_weights[j], phi_e)))
                    z_eq = float(base.first[j]) + float(base.scale[j]) * (se * 3.0)
                    eq_mae_phys = 3.0 * float(base.scale[j]) * float(fusion.eq_err[j])
                    jump_v = abs(v - loc)
                    err_eq = abs(v - z_eq)
                    eq_move = abs(z_eq - loc)
                    if (
                        eq_skill >= 0.65
                        and err_eq <= max(0.5 * radius, 4.0 * eq_mae_phys)
                        and eq_move >= 0.5 * jump_v
                    ):
                        eq_strong = True
                    if err_eq <= max(radius, 5.0 * eq_mae_phys, 0.35 * jump_v) and (
                        eq_move >= 0.30 * jump_v
                    ):
                        eq_mod = True

        if rejected:
            if abs(v - loc) > absurd_cap:
                state.pending_count[j] = 0
                state.rejected_extreme[j] += 1
                state.clipped[j] += 1
                continue
            req_streak = 1 if eq_strong else (2 if (eq_mod or corroborated) else 5)
            pc = int(state.pending_count[j])
            if pc > 0:
                p0 = float(state.pending_buffer[j, 0])
                prev_p = float(state.pending_buffer[j, pc - 1])
                same_side = (v - loc) * (p0 - loc) > 0.0
                step_ok = abs(v - prev_p) <= max(0.75 * abs(v - loc), 4.0 * ref_scale)
                if not (same_side and step_ok):
                    pc = 0
            state.pending_buffer[j, pc] = v
            pc += 1
            if pc < req_streak:
                state.pending_count[j] = pc
                state.rejected_extreme[j] += 1
                state.clipped[j] += 1
                continue
            p_win = state.pending_buffer[j, :pc]
            p_med = float(np.median(p_win))
            p_mad = float(np.median(np.abs(p_win - p_med)))
            jump = abs(p_med - loc)
            if pc >= 2 and p_mad > max(0.5 * jump, 4.0 * ref_scale):
                for q in range(pc - 1):
                    state.pending_buffer[j, q] = state.pending_buffer[j, q + 1]
                state.pending_count[j] = pc - 1
                state.rejected_extreme[j] += 1
                state.clipped[j] += 1
                continue
            # Confirmed sustained or corroborated regime transition: re-anchor gate and scale.
            for q in range(pc):
                state.trusted_buffer[j, q] = state.pending_buffer[j, q]
            state.trusted_count[j] = pc
            state.buffer[j, :] = v
            state.reference_scale[j] = max(ref_scale, 0.05 * abs(p_med), 0.1 * jump)
            state.pending_count[j] = 0
            out[j] = v
            continue

        state.pending_count[j] = 0
        new_ref = max(ref_scale, 0.05 * abs(v), 1.5 * mad63)
        if new_ref > ref_scale:
            ref_scale = new_ref
            state.reference_scale[j] = ref_scale
        tc = int(state.trusted_count[j])
        slot = tc % 7
        state.buffer[j, slot] = v
        med = float(np.median(state.buffer[j]))
        mad = float(np.median(np.abs(state.buffer[j] - med)))
        r_clip = max(6.0 * mad, 3.0 * mad63, 0.15 * ref_scale, 4.0 * spd_phys)
        ramp_ok = False
        if abs(v - med) > r_clip and corroborated and age <= 2 and tc >= 2:
            prev1 = float(state.trusted_buffer[j, (tc - 1) % 63])
            prev2 = float(state.trusted_buffer[j, (tc - 2) % 63])
            if np.isfinite(prev1) and np.isfinite(prev2):
                step1 = v - prev1
                step0 = prev1 - prev2
                if (
                    step1 * step0 > 0.0
                    and abs(step0) > 0.5 * r_clip
                    and abs(step1) <= max(1.35 * abs(step0), 1.5 * r_clip)
                ) or (
                    (prev1 - med) * (v - med) > 0.0
                    and abs(prev1 - med) > r_clip
                    and abs(step1) <= r_clip
                ):
                    ramp_ok = True
        if (age >= 7 or eq_strong or ramp_ok) and abs(v - med) > r_clip:
            # Post-outage recovery or corroborated multi-tick ramp: re-anchor short ring
            # instead of clipping back toward a stale median.
            state.buffer[j, :] = v
            clipped_value = v
        else:
            clipped_value = max(med - r_clip, min(med + r_clip, v))
            if clipped_value != v:
                state.clipped[j] += 1
        state.trusted_buffer[j, tc % 63] = v
        state.trusted_count[j] = tc + 1
        out[j] = clipped_value
    return out


def pool(
    t: int,
    base: EnsembleState,
    binary: BoolArray,
    state: CoupledState | None = None,
    roles: UInt8Array | None = None,
) -> FloatArray:
    """Pooled cross-channel context at minute ``t``.

    Order statistics over non-saturating ``arcsinh`` channel levels and six
    cadence-scaled lagged deltas, binary mean-level/activity and real
    level/cycle-deviation summaries (excluding ``ROLE_SINK`` so sinks never
    leak into pooled physical summaries), per-slot current levels (centered
    binary or ``arcsinh`` real), and per-slot multi-scale dynamics (fast/slow
    EWMA momentum for real channels or 30-min binary duty cycle).
    Capacity-bounded, schema-agnostic.
    """
    history = base.history
    stamps = base.stamps
    last = base.last
    first = base.first
    scale = base.scale
    low_b = base.low
    high_b = base.high
    period = base.period
    d = len(last)
    eff_roles = default_roles_for_binary(binary) if roles is None else roles
    span = len(stamps)
    eff_scales = np.empty(d)
    for j in range(d):
        if binary[j]:
            eff_scales[j] = scale[j]
        else:
            sp_j = (
                (high_b[j] - low_b[j])
                if (np.isfinite(low_b[j]) and np.isfinite(high_b[j]))
                else 0.0
            )
            eff_scales[j] = max(scale[j], 0.15 * sp_j)
    high = np.zeros(7)
    low = np.zeros(7)
    for j in range(d):
        if not np.isfinite(last[j]) or int(eff_roles[j]) == ROLE_SINK:
            continue
        pj = int(period[j])
        if pj == 1440:
            lags = (10, 20, 40, 120, 240, 480)
        else:
            lags = (
                max(1, (10 * pj + 720) // 1440),
                max(2, (20 * pj + 720) // 1440),
                max(4, (40 * pj + 720) // 1440),
                max(8, (120 * pj + 720) // 1440),
                max(12, (240 * pj + 720) // 1440),
                max(18, (480 * pj + 720) // 1440),
            )
        es = eff_scales[j]
        x = np.zeros(7)
        if binary[j]:
            x[0] = np.tanh((last[j] - first[j]) / es)
        else:
            x[0] = np.arcsinh((last[j] - first[j]) / es) / 3.0
        for k in range(6):
            at = t - lags[k]
            v = last[j]
            ring = at % span
            if at >= 0 and stamps[ring] == at and np.isfinite(history[ring, j]):
                v = history[ring, j]
            if binary[j]:
                x[k + 1] = np.tanh((last[j] - v) / es)
            else:
                x[k + 1] = np.arcsinh((last[j] - v) / es) / 3.0
        for k in range(7):
            high[k] = max(high[k], x[k])
            low[k] = min(low[k], x[k])
    ans = np.zeros(n_context(d))
    ans[:7] = high
    ans[7:14] = low
    # level context: binary mean level & activity; real hi/lo/mean level and
    # cycle-ago deviation (excluding ROLE_SINK)
    nb = 0
    bsum = 0.0
    bact = 0.0
    nr = 0
    lhi = -10.0
    llo = 10.0
    lsum = 0.0
    dhi = -10.0
    dlo = 10.0
    dsum = 0.0
    for j in range(d):
        if not np.isfinite(last[j]) or int(eff_roles[j]) == ROLE_SINK:
            continue
        if binary[j]:
            nb += 1
            bsum += last[j]
            at = t - 120
            ring = at % span
            v = last[j]
            if at >= 0 and stamps[ring] == at and np.isfinite(history[ring, j]):
                v = history[ring, j]
            bact += abs(last[j] - v)
        else:
            nr += 1
            es = eff_scales[j]
            level = float(np.arcsinh((last[j] - first[j]) / es) / 3.0)
            lhi = max(lhi, level)
            llo = min(llo, level)
            lsum += level
            at = t - int(period[j])
            ring = at % span
            v = last[j]
            if at >= 0 and stamps[ring] == at and np.isfinite(history[ring, j]):
                v = history[ring, j]
            deviation = float(np.arcsinh((last[j] - v) / es) / 3.0)
            dhi = max(dhi, deviation)
            dlo = min(dlo, deviation)
            dsum += deviation
    if nb > 0:
        ans[14] = bsum / nb
        ans[15] = bact / nb
    if nr > 0:
        ans[16] = lhi
        ans[17] = llo
        ans[18] = lsum / nr
        ans[19] = dhi
        ans[20] = dlo
        ans[21] = dsum / nr
    # per-slot normalised current level (0 for silent/unregistered slots)
    for j in range(d):
        if np.isfinite(last[j]):
            if binary[j]:
                ans[NPOOL + j] = 2.0 * last[j] - 1.0
            else:
                ans[NPOOL + j] = np.arcsinh((last[j] - first[j]) / eff_scales[j]) / 3.0
    # per-slot multi-scale dynamics: fast/slow EWMA momentum or 30-min binary duty cycle
    for j in range(d):
        if not np.isfinite(last[j]):
            continue
        if binary[j]:
            acc = 0.0
            cnt = 0
            for lag in (1, 3, 5, 10, 15, 20, 25, 30):
                at = t - lag
                if at >= 0:
                    r = at % span
                    if stamps[r] == at and np.isfinite(history[r, j]):
                        acc += history[r, j]
                        cnt += 1
            ans[NPOOL + d + j] = (2.0 * (acc / cnt) - 1.0) if cnt > 0 else (2.0 * last[j] - 1.0)
        elif (
            state is not None
            and np.isfinite(state.ewma_fast[j])
            and np.isfinite(state.ewma_slow[j])
        ):
            es = eff_scales[j]
            fast_m = float(np.arcsinh((last[j] - state.ewma_fast[j]) / es))
            slow_m = float(np.arcsinh((last[j] - state.ewma_slow[j]) / es))
            ans[NPOOL + d + j] = 0.5 * fast_m + 0.5 * slow_m
        else:
            at = t - 15
            v = last[j]
            if at >= 0:
                r = at % span
                if stamps[r] == at and np.isfinite(history[r, j]):
                    v = history[r, j]
            ans[NPOOL + d + j] = np.arcsinh((last[j] - v) / eff_scales[j])
    return ans


def step(
    raw: FloatArray,
    t: int,
    binary: BoolArray,
    hs: IntArray,
    width: int,
    stride: int,
    lr: float,
    half: float,
    decay: float,
    fourier: FloatArray,
    base: EnsembleState,
    state: CoupledState,
    budget: float,
    lam: float = 0.0,
    fast_decay: float = 0.0,
    gate_alpha: float = 0.0,
    fusion: fs.FusionState | None = None,
    roles: UInt8Array | None = None,
    learn_weights: FloatArray | None = None,
) -> FloatArray:
    """One coupled minute: admission, matured coupled labels at their origins,
    ensemble step (gate off: admission already handled it), pooled context,
    coupled issuance, and cross-channel state fusion.

    ``budget`` is the per-channel coupled correction budget as a fraction of
    the channel scale. ``gate_alpha`` > 0 enables the fast-MAE shrinkage gate
    (0 disables; ``gate_alpha=0.1`` uses a 720-min EWMA decay). Returns
    ``state.current`` (row 0 base candidates, row 1 the blended value)."""
    d = len(raw)
    eff_roles = default_roles_for_binary(binary) if roles is None else roles
    has_sink = bool(np.any(eff_roles == ROLE_SINK))
    has_exo = bool(np.any(eff_roles == ROLE_EXOGENOUS))
    safe = admit(
        raw,
        binary,
        state,
        t=t,
        last_time=fusion.last_time if fusion is not None else None,
        xhat=fusion.xhat if fusion is not None else None,
        base=base,
        fusion=fusion,
        roles=eff_roles,
    )
    adj = np.zeros((len(hs), d))
    eff_lw: FloatArray | None = None
    if learn_weights is not None or (fusion is not None and bool(np.any(fusion.dist_prob > 0.5))):
        lw_buf = np.ones(d, dtype=np.float64) if learn_weights is None else learn_weights.copy()
        if fusion is not None:
            for j in range(d):
                lw_buf[j] *= fs.disturbance_learning_weight(float(fusion.dist_prob[j]))
        eff_lw = lw_buf
    span = len(base.stamps)
    g_decay_base = (72.0 / gate_alpha) if gate_alpha > 0.0 else 720.0
    for h in range(len(hs)):
        origin = t - int(hs[h])
        ring = origin % len(state.stamps)
        if origin < 0 or state.stamps[ring] != origin:
            continue
        max_stale = max(float(hs[h]), 180.0)
        x_ctx = state.contexts[ring]
        if has_sink:
            x_phys = x_ctx.copy()
            for k in range(d):
                if int(eff_roles[k]) == ROLE_SINK:
                    x_phys[NPOOL + k] = 0.0
                    x_phys[NPOOL + d + k] = 0.0
        else:
            x_phys = x_ctx
        x_exo: FloatArray | None = None
        if has_exo:
            exo_buf = np.zeros(len(x_ctx), dtype=np.float64)
            for k in range(d):
                if int(eff_roles[k]) == ROLE_EXOGENOUS:
                    exo_buf[NPOOL + k] = x_ctx[NPOOL + k]
                    exo_buf[NPOOL + d + k] = x_ctx[NPOOL + d + k]
            x_exo = exo_buf
        projection: FloatArray | None = None
        den = 1.0
        proj_sink: FloatArray | None = None
        den_sink = 1.0
        den_exo = -1.0
        forget_sum = 0.0
        n_upd = 0
        for j in range(d):
            base_value = state.bases[ring, h, j]
            bound = state.bounds[ring, j]
            if not np.isfinite(safe[j]) or not np.isfinite(base_value) or bound <= 0:
                continue
            lw_j = 1.0 if eff_lw is None else float(eff_lw[j])
            if not (lw_j > 0.0):  # 0 or nan: frozen
                continue
            orig_age = base.ages[origin % span, j]
            if not np.isfinite(orig_age) or orig_age > max_stale:
                continue
            y = safe[j] - adj[h, j]
            pj = int(base.period[j])
            h_val = float(hs[h])
            g_decay_j = max(scale_decay(pj, g_decay_base, 24.0), 6.0 * h_val)
            decay_j = max(scale_decay(pj, decay, 24.0), 4.0 * h_val)
            half_j = max(scale_decay(pj, half, 480.0), 16.0 * h_val)
            forget_half_j = float(np.exp(-np.log(2.0) / half_j))
            if gate_alpha > 0.0:
                predicted = state.blended_ring[ring, h, j]
                anchor_then = state.anchor_ring[ring, j]
                if np.isfinite(predicted) and np.isfinite(anchor_then):
                    dp = predicted - anchor_then
                    dt_g = min(60.0, max(1.0, t - float(state.gate_clock[h, j])))
                    ga = 1.0 - float(np.exp(-dt_g / g_decay_j))
                    if lw_j < 1.0:
                        ga *= lw_j
                    for gi in range(len(_SHRINK_GRID)):
                        loss = abs(y - (anchor_then + float(_SHRINK_GRID[gi]) * dp))
                        if state.gate_count[h, j] == 0:
                            state.gate_mae[h, j, gi] = loss
                        else:
                            state.gate_mae[h, j, gi] += ga * (loss - state.gate_mae[h, j, gi])
                    state.gate_count[h, j] += 1
                    state.gate_clock[h, j] = t
            dt_c = min(max(1.0, t - float(state.clock[h, j])), 0.1 * decay_j)
            alpha = 1.0 - float(np.exp(-dt_c / decay_j))
            if lw_j < 1.0:
                alpha *= lw_j
            sample = np.array([abs(y - base_value), abs(y - state.issued[ring, h, j])])
            if state.counts[h, j] == 0:
                state.risk[h, j] = sample
            else:
                state.risk[h, j] += alpha * (sample - state.risk[h, j])
            state.counts[h, j] += 1
            state.clock[h, j] = t
            rj = int(eff_roles[j])
            if rj == ROLE_EXOGENOUS:
                assert x_exo is not None
                if den_exo < 0.0:
                    den_exo = 1.0 + _CPL_PREC_INIT * dot(x_exo, x_exo)
                error = (y - base_value) / bound - dot(state.weights[h, j], x_exo)
                error = max(-1.0, min(1.0, error))
                step_s = _CPL_PREC_INIT * (error / den_exo)
                if lw_j < 1.0:
                    step_s *= lw_j
                state.weights[h, j] += x_exo * step_s
                _shrink_weights(state.weights[h, j])
                state.labels[h, j] += 1
            elif rj == ROLE_SINK:
                if proj_sink is None:
                    if projection is None:
                        projection, den = rls_project(state.precision[h], x_phys)
                    proj_sink = projection.copy()
                    den_sink = den
                    for k in range(d):
                        if int(eff_roles[k]) == ROLE_SINK:
                            for col in (NPOOL + k, NPOOL + d + k):
                                xc = float(x_ctx[col])
                                proj_sink[col] = _CPL_PREC_INIT * xc
                                den_sink += _CPL_PREC_INIT * xc * xc
                error = (y - base_value) / bound - dot(state.weights[h, j], x_ctx)
                error = max(-1.0, min(1.0, error))
                step_s = error / den_sink
                if lw_j < 1.0:
                    step_s *= lw_j
                state.weights[h, j] += proj_sink * step_s
                _shrink_weights(state.weights[h, j])
                state.labels[h, j] += 1
            else:
                if projection is None:
                    projection, den = rls_project(state.precision[h], x_phys)
                error = (y - base_value) / bound - dot(state.weights[h, j], x_phys)
                error = max(-1.0, min(1.0, error))
                step_s = error / den
                if lw_j < 1.0:
                    step_s *= lw_j
                state.weights[h, j] += projection * step_s
                _shrink_weights(state.weights[h, j])
                forget_sum += forget_half_j
                n_upd += 1
                state.labels[h, j] += 1
        if n_upd > 0 and projection is not None:
            rls_update_precision(state.precision[h], projection, den, forget_sum / n_upd)
    ensemble_step(
        safe,
        t,
        binary,
        hs,
        width,
        stride,
        lr,
        half,
        decay,
        False,
        fourier,
        base,
        adj,
        lam,
        fast_decay,
        roles=eff_roles,
        learn_weights=eff_lw,
    )
    for j in range(d):
        if not binary[j] and np.isfinite(base.last[j]):
            v_l = float(base.last[j])
            pj = int(base.period[j])
            tau_f = max(2.0, min(5.0, pj / 48.0))
            tau_s = max(10.0, min(30.0, pj / 12.0))
            af = 1.0 - float(np.exp(-1.0 / tau_f))
            as_ = 1.0 - float(np.exp(-1.0 / tau_s))
            if not np.isfinite(state.ewma_fast[j]):
                state.ewma_fast[j] = v_l
                state.ewma_slow[j] = v_l
            else:
                state.ewma_fast[j] += af * (v_l - state.ewma_fast[j])
                state.ewma_slow[j] += as_ * (v_l - state.ewma_slow[j])
    x = pool(t, base, binary, state, roles=eff_roles)
    if has_sink:
        x_phys_now = x.copy()
        for k in range(d):
            if int(eff_roles[k]) == ROLE_SINK:
                x_phys_now[NPOOL + k] = 0.0
                x_phys_now[NPOOL + d + k] = 0.0
    else:
        x_phys_now = x
    x_exo_now: FloatArray | None = None
    if has_exo:
        exo_now_buf = np.zeros(len(x), dtype=np.float64)
        for k in range(d):
            if int(eff_roles[k]) == ROLE_EXOGENOUS:
                exo_now_buf[NPOOL + k] = x[NPOOL + k]
                exo_now_buf[NPOOL + d + k] = x[NPOOL + d + k]
        x_exo_now = exo_now_buf
    ring = t % len(state.stamps)
    state.contexts[ring] = x
    state.stamps[ring] = t
    state.current[:] = np.nan
    state.anchor_ring[ring] = base.last

    # House-wide median shrinkage consensus across active ROLE_STATE channels
    fast_idx = fast_horizon_index(hs)
    g_house = np.ones(len(hs))
    if gate_alpha > 0.0:
        for h in range(fast_idx, len(hs)):
            vals = np.empty(d)
            cnt_g = 0
            for c in range(d):
                if (
                    not binary[c]
                    and int(eff_roles[c]) == ROLE_STATE
                    and np.isfinite(base.last[c])
                    and state.gate_count[h, c] > 0
                ):
                    vals[cnt_g] = min(
                        1.0, _softmin_grid(state.gate_mae[h, c], float(base.scale[c]))
                    )
                    cnt_g += 1
            if cnt_g > 0:
                g_house[h] = float(np.median(vals[:cnt_g]))

    for j in range(d):
        if binary[j]:
            bound = budget * float(base.scale[j])
        else:
            span_j = (
                float(base.high[j] - base.low[j])
                if (np.isfinite(base.low[j]) and np.isfinite(base.high[j]))
                else 0.0
            )
            bound = budget * max(float(base.scale[j]), 0.12 * span_j)
        state.bounds[ring, j] = bound
        rj = int(eff_roles[j])
        if rj == ROLE_EXOGENOUS:
            assert x_exo_now is not None
            x_j = x_exo_now
        elif rj == ROLE_SINK:
            x_j = x
        else:
            x_j = x_phys_now
        for h in range(len(hs)):
            candidate = float(base.current[11, h, j])
            state.bases[ring, h, j] = candidate
            if not np.isfinite(candidate):
                continue
            coupled_prediction = candidate + bound * max(
                -1.0, min(1.0, dot(state.weights[h, j], x_j))
            )
            if binary[j]:
                coupled_prediction = max(0.0, min(1.0, coupled_prediction))
            state.issued[ring, h, j] = coupled_prediction
            blend = 0.0
            if state.counts[h, j] > 0:
                temp = max(0.1 * state.risk[h, j, 0], 0.001 * base.scale[j], 1e-9)
                v = max(-30.0, min(30.0, (state.risk[h, j, 0] - state.risk[h, j, 1]) / temp))
                blend = 1.0 / (1.0 + float(np.exp(-v)))
            state.current[0, h, j] = candidate
            blended = candidate + blend * (coupled_prediction - candidate)
            state.blended_ring[ring, h, j] = blended
            if (
                gate_alpha > 0.0
                and h > fast_idx
                and np.isfinite(base.last[j])
                and state.gate_count[h, j] > 0
            ):
                g_own = min(1.0, _softmin_grid(state.gate_mae[h, j], float(base.scale[j])))
                if rj in (ROLE_EXOGENOUS, ROLE_SINK):
                    g = g_own
                    if (
                        int(hs[fast_idx]) < int(base.period[j]) // 2
                        and state.gate_count[fast_idx, j] > 0
                    ):
                        g_f = min(
                            1.0,
                            _softmin_grid(state.gate_mae[fast_idx, j], float(base.scale[j])),
                        )
                        if g_f < 0.55 and g_f < g:
                            g = g_f
                else:
                    gh = float(g_house[h])
                    g = (0.5 * g_own + 0.5 * gh) if gh < 0.65 else g_own
                    if (
                        int(hs[fast_idx]) < int(base.period[j]) // 2
                        and state.gate_count[fast_idx, j] > 0
                    ):
                        g_f = 0.5 * min(
                            1.0,
                            _softmin_grid(state.gate_mae[fast_idx, j], float(base.scale[j])),
                        ) + 0.5 * float(g_house[fast_idx])
                        if g_f < 0.55 and g_f < g:
                            g = g_f
                blended = base.last[j] + g * (blended - base.last[j])
            state.current[1, h, j] = blended
    if fusion is not None:
        fs.step(
            safe,
            t,
            binary,
            base.first,
            base.scale,
            base.low,
            base.high,
            fusion,
            eff_roles,
            learn_weights=learn_weights,
        )
    return state.current


class CoupledForecaster:
    """Runtime-keyed full-output conditional map; not an autonomous dynamical flow.

    ECHO's public instrument (the package docstring states the four
    ingredients' contracts). Twenty cold real reports stay unsupported and
    must count as coverage failures, not silent cold-start noise.

    Public surface: ``register(name, kind)``, ``observe(timestamp, dict)``,
    ``predict(delta_t, arm)``, ``error(delta_t, arm)``,
    ``predict_from(hold, response)``, ``time_to(hold, name, level, ...)``,
    ``retire(name)``, ``state_bytes``, ``save(path)`` / ``load(path)``.
    """

    def __init__(
        self,
        capacity: int = 32,
        budget: float = 1.0,
        lam: float = 0.0,
        fast_decay: float = 0.0,
        gate_alpha: float = 0.1,
        backend: str = "auto",
        horizons: Sequence[int] = HORIZONS,
        width: int = 48,
        stride: int = 30,
        max_capacity: int | None = None,
    ) -> None:
        if not np.isfinite(budget) or budget < 0:
            raise ValueError("invalid budget")
        if not np.isfinite(gate_alpha) or gate_alpha < 0:
            raise ValueError("invalid gate_alpha")
        self.backend = _acceleration.resolve(backend)
        self.base = EnsembleForecaster(
            capacity=capacity,
            horizons=horizons,
            width=width,
            stride=stride,
            gate=False,
            backend=self.backend,
            max_capacity=max_capacity,
        )
        self.extra = allocate_state(
            capacity, len(self.base.horizons), int(max(self.base.horizons)) + 1
        )
        self.budget = float(budget)
        self.lam = float(lam)
        self.fast_decay = float(fast_decay)
        self.gate_alpha = float(gate_alpha)
        # cross-channel state fusion: propagates silent real channels and powers
        # input-agnostic counterfactual rollouts (predict_from / time_to)
        self.fusion = fs.allocate_state(capacity)

    @property
    def registry(self) -> Mapping[str, int]:
        """Registered channel name -> slot index (passes through to the base)."""
        return self.base.registry

    @property
    def roles(self) -> UInt8Array:
        """Per-slot causal role ids (passes through to the base)."""
        return self.base.roles

    @property
    def channel_roles(self) -> Mapping[str, str]:
        """Registered channel name -> causal role name (passes through to the base)."""
        return self.base.channel_roles

    def register(self, name: str, kind: str = "real", role: str | None = None) -> None:
        """Bind a channel name; ``kind`` is ``real`` or ``binary`` and ``role``
        is one of ``ROLES`` (see the ensemble layer's register contract).

        Capacity grows automatically across base, coupled, and fusion layers
        atomically whenever all slots are occupied. With ``max_capacity`` set,
        registering past it raises ``ValueError("capacity exhausted ...")``
        before any layer is mutated.
        """
        b = self.base
        old_d = len(b.binary)
        new_extra: CoupledState | None = None
        new_fusion: fs.FusionState | None = None
        if (
            name
            and kind in ("real", "binary")
            and name not in b.registry
            and len(b.registry) >= old_d
        ):
            resolved_role = ("control" if kind == "binary" else "state") if role is None else role
            if resolved_role in ROLES:
                new_d = _next_capacity(old_d, b.max_capacity)
                new_extra = resize_state(self.extra, new_d)
                new_fusion = fs.resize_state(self.fusion, new_d)
        b.register(name, kind, role=role)
        if len(b.binary) != old_d:
            new_d = len(b.binary)
            self.extra = (
                new_extra
                if new_extra is not None and new_extra.buffer.shape[0] == new_d
                else resize_state(self.extra, new_d)
            )
            self.fusion = (
                new_fusion
                if new_fusion is not None and len(new_fusion.xhat) == new_d
                else fs.resize_state(self.fusion, new_d)
            )

    def observe(
        self,
        timestamp: int,
        observations: Mapping[str, float | None],
        *,
        learn: bool | np.bool_ | Mapping[str, bool | float | np.bool_ | np.number[Any]] = True,
    ) -> None:
        """Process one integer-minute report; consecutive minutes required.

        ``learn`` controls parameter updates while always preserving exact live
        state tracking: ``True`` (default) learns on all channels, ``False``
        freezes all weight updates, or a ``{name: bool | float}`` mapping sets
        per-channel learning weights in ``[0.0, 1.0]`` (omitted channels default
        to ``1.0``). NumPy bools/numbers are accepted wherever ``bool``/``float``
        is. A channel with weight ``0`` is fully frozen: no weight, risk, gate,
        or period-refresh changes (the periodic cadence re-estimate skips it).
        Same validation failure modes as the ensemble layer."""
        b = self.base
        if (
            isinstance(timestamp, bool)
            or int(timestamp) != timestamp
            or (b.timestamp is not None and timestamp != b.timestamp + 1)
        ):
            raise ValueError("consecutive integer minutes required")
        d = len(b.binary)
        lw_arr: FloatArray | None
        if isinstance(learn, (bool, np.bool_)):
            lw_arr = None if bool(learn) else np.zeros(d, dtype=np.float64)
        else:
            if not isinstance(cast(object, learn), Mapping):
                raise TypeError("learn must be a bool or a {name: bool | float} mapping")
            lw_arr = np.ones(d, dtype=np.float64)
            for k, lv in learn.items():
                if k not in b.registry:
                    raise KeyError(k)
                if isinstance(lv, (bool, np.bool_)):
                    val = 1.0 if bool(lv) else 0.0
                else:
                    val = float(lv)
                    if not np.isfinite(val) or val < 0.0 or val > 1.0:
                        raise ValueError("learn weight must be in [0, 1]")
                lw_arr[b.registry[k]] = val

        raw = np.full(d, np.nan)
        for k, v in observations.items():
            if k not in b.registry:
                raise KeyError(k)
            if v is None:
                continue
            v = float(v)
            j = b.registry[k]
            if not np.isfinite(v) or (b.binary[j] and v not in (0.0, 1.0)):
                raise ValueError("invalid observation")
            raw[j] = v
        c = b.config
        if lw_arr is None or bool(np.any(lw_arr > 0.0)):
            changed = refresh_periods(
                b.count,
                b.state,
                b.binary,
                c["width"],
                c["ridge"],
                share_consensus=True,
                roles=b.roles,
                learn_weights=lw_arr,
            )
            if np.any(changed):
                for j in range(len(changed)):
                    if changed[j] and (lw_arr is None or lw_arr[j] > 0.0):
                        self.extra.risk[:, j, :] = 0.0
                        self.extra.counts[:, j] = 0
                        self.extra.gate_mae[:, j, :] = 0.0
                        self.extra.gate_count[:, j] = 0
        step_impl = _acceleration.coupled_step if self.backend == "numba" else step
        step_impl(
            raw,
            b.count,
            b.binary,
            b.horizons,
            c["width"],
            c["stride"],
            c["learning_rate"],
            c["half_life"],
            c["risk_decay"],
            b.fourier,
            b.state,
            self.extra,
            self.budget,
            self.lam,
            self.fast_decay,
            self.gate_alpha,
            self.fusion,
            b.roles,
            lw_arr,
        )
        b.note_observation(int(timestamp))

    def disturbances(self) -> dict[str, fs.DisturbanceEstimate | None]:
        """Online inferred latent disturbance estimate per registered channel.

        Returns a :class:`echo.fusion.DisturbanceEstimate` for every warmed-up
        ``ROLE_STATE`` real channel, and ``None`` for binary, non-state, or
        cold channels. Pure read-only query.
        """
        b = self.base
        f = self.fusion
        out: dict[str, fs.DisturbanceEstimate | None] = {}
        for name, j in b.registry.items():
            if b.binary[j] or int(b.roles[j]) != ROLE_STATE or int(f.dist_count[j]) <= 0:
                out[name] = None
                continue
            p = float(f.dist_prob[j])
            out[name] = fs.DisturbanceEstimate(
                probability=p,
                drift=float(f.dist_drift[j]),
                active=p >= 0.5,
                innovation_scale=float(f.dist_scale[j]),
            )
        return out

    def _fused_anchor(self, j: int) -> float:
        """Current cross-channel fused anchor for channel ``j`` (equals
        ``base.state.last[j]`` whenever the channel reported fresh, and
        propagates via :mod:`echo.fusion` while silent)."""
        b = self.base
        if not b.binary[j] and np.isfinite(self.fusion.xhat[j]):
            return float(self.fusion.xhat[j])
        return float(b.state.last[j])

    def _horizon_mae(self, hi: int, j: int, arm: str) -> float | None:
        """Online rolling MAE for channel ``j`` at horizon index ``hi``."""
        s = self.base.state
        e = self.extra
        if arm == "base":
            if int(e.counts[hi, j]) > 0:
                return float(e.risk[hi, j, 0])
            if int(s.risk_count[hi, j]) > 0:
                return float(np.min(s.risk[hi, j]))
            return None
        if self.gate_alpha > 0.0 and int(e.gate_count[hi, j]) > 0:
            return float(e.gate_mae[hi, j, 4])
        if int(e.counts[hi, j]) > 0:
            r0 = float(e.risk[hi, j, 0])
            r1 = float(e.risk[hi, j, 1])
            temp = max(0.1 * r0, 0.001 * float(s.scale[j]), 1e-9)
            v = max(-30.0, min(30.0, (r0 - r1) / temp))
            blend = 1.0 / (1.0 + float(np.exp(-v)))
            return (1.0 - blend) * r0 + blend * r1
        return None

    def _channel_dispersion(self, j: int) -> float:
        s = self.base.state
        return fs.channel_dispersion(
            float(s.low[j]),
            float(s.high[j]),
            float(s.scale[j]),
            bool(self.base.binary[j]),
            float(self.fusion.eq_mad[j]),
        )

    def predict(self, delta_t: float, arm: str = "coupled") -> dict[str, float | None]:
        """Per-channel forecast ``delta_t`` minutes ahead (any finite ``delta_t >= 0``).

        ``arm='coupled'`` (default) uses cross-channel state fusion at
        ``delta_t=0`` (propagating silent real channels from all other live
        real and binary channels) and blends the ensemble candidate with the
        coupled correction anchored to that fused state; ``arm='base'`` returns
        the pure per-channel ensemble candidate. For ``delta_t > max(horizons)``,
        smoothly continues via damped anomaly + diurnal phase continuation.
        Channels with no accepted value yet map to ``None``."""
        h = float(delta_t)
        b = self.base
        if not np.isfinite(h) or h < 0:
            raise ValueError("unsupported horizon")
        arms = {"base": 0, "coupled": 1}
        if arm not in arms:
            raise KeyError(f"unsupported arm {arm!r}; expected base or coupled")
        a = arms[arm]
        h_max = float(b.horizons[-1])
        s = b.state
        out: dict[str, float | None] = {}
        if h <= h_max:
            knots = b.horizons.astype(np.float64)
            for k, j in b.registry.items():
                if not np.isfinite(s.last[j]):
                    out[k] = None
                    continue
                raw_last = float(s.last[j])
                if a == 1:
                    anchor = self._fused_anchor(j)
                    shift = anchor - raw_last
                    vals = self.extra.current[a, :, j] + shift
                    out[k] = knot_interp(h, knots, anchor, vals)
                else:
                    out[k] = knot_interp(h, knots, raw_last, self.extra.current[a, :, j])
            return out

        t_now = b.count - 1
        for k, j in b.registry.items():
            if not np.isfinite(s.last[j]):
                out[k] = None
                continue
            raw_last = float(s.last[j])
            p_raw = float(self.extra.current[a, -1, j])
            if a == 1:
                anchor = self._fused_anchor(j)
                shift = anchor - raw_last
                p_max = (p_raw + shift) if np.isfinite(p_raw) else anchor
            else:
                p_max = p_raw if np.isfinite(p_raw) else raw_last
            if not b.binary[j] and np.isfinite(self.fusion.obs_mean[j]):
                mu_j = float(self.fusion.obs_mean[j])
            elif np.isfinite(s.low[j]) and np.isfinite(s.high[j]):
                mu_j = 0.5 * (float(s.low[j]) + float(s.high[j]))
            else:
                mu_j = raw_last
            out[k] = extrapolate_prediction(
                s.history,
                s.stamps,
                t_now,
                j,
                h,
                h_max,
                p_max,
                int(s.period[j]),
                mu_j,
                bool(b.binary[j]),
            )
        return out

    def error(self, delta_t: float, arm: str = "coupled") -> dict[str, ForecastError | None]:
        """Per-channel forecast residual and rolling uncertainty at ``delta_t``.

        Pure read-only query over ECHO's already-tracked forecast ring and
        online MAE state (zero extra training or mutation). For each registered
        channel:

        - At ``delta_t == 0``: live channels report ``residual=0.0,
          uncertainty=0.0``; silent real channels report ``residual=None`` with
          ``uncertainty`` set to ECHO's live cross-channel shadow-blackout MAE
          (when warmed up).
        - At ``0 < delta_t <= max(horizons)``: ``residual`` is
          ``actual_now - forecast_then`` from ``round(delta_t)`` steps ago
          (``None`` if silent now or the origin is unavailable/stale),
          ``uncertainty`` is ECHO's online rolling MAE interpolated to
          ``delta_t``, and ``z_score`` is ``residual / max(uncertainty, eps)``.
        - At ``delta_t > max(horizons)``: ``uncertainty`` smoothly approaches
          the channel's unconditional dispersion ``sigma_inf``, with
          ``residual=None, z_score=None``.

        Cold channels without matured error statistics yet map to ``None``."""
        h = float(delta_t)
        b = self.base
        if not np.isfinite(h) or h < 0:
            raise ValueError("unsupported horizon")
        if arm not in ("base", "coupled"):
            raise KeyError(f"unsupported arm {arm!r}; expected base or coupled")
        s = b.state
        e = self.extra
        hs = b.horizons
        h_max = float(hs[-1])
        t_now = b.count - 1
        out: dict[str, ForecastError | None] = {}

        if t_now < 0:
            for k in b.registry:
                out[k] = None
            return out

        if h > h_max:
            last_hi = len(hs) - 1
            for k, j in b.registry.items():
                if not np.isfinite(s.last[j]):
                    out[k] = None
                    continue
                u_max = self._horizon_mae(last_hi, j, arm)
                if u_max is None:
                    out[k] = None
                    continue
                sigma_inf = self._channel_dispersion(j)
                u_inf = sigma_inf if sigma_inf > u_max else u_max
                tau_u = max(float(s.period[j]), h_max)
                uncertainty = u_inf - (u_inf - u_max) * math.exp(-(h - h_max) / tau_u)
                out[k] = ForecastError(residual=None, uncertainty=uncertainty, z_score=None)
            return out

        ring_span = len(e.stamps)
        base_span = len(s.stamps)
        # Bracket horizon indices for interpolation
        hi_idx = 0
        while hi_idx < len(hs) - 1 and h > float(hs[hi_idx]):
            hi_idx += 1
        step_h = int(round(h))
        origin = t_now - step_h
        ring = origin % ring_span
        origin_valid = origin >= 0 and int(e.stamps[ring]) == origin
        max_stale = max(float(step_h), 180.0)

        for k, j in b.registry.items():
            if not np.isfinite(s.last[j]):
                out[k] = None
                continue
            is_fresh = int(s.last_time[j]) == t_now
            if h == 0.0:
                if is_fresh:
                    out[k] = ForecastError(residual=0.0, uncertainty=0.0, z_score=0.0)
                elif b.binary[j] or int(b.roles[j]) == ROLE_CONTROL:
                    out[k] = ForecastError(residual=None, uncertainty=0.0, z_score=None)
                elif int(self.fusion.shadow_count[j]) > 0 and np.isfinite(
                    self.fusion.shadow_err[j]
                ):
                    out[k] = ForecastError(
                        residual=None,
                        uncertainty=float(self.fusion.shadow_err[j]),
                        z_score=None,
                    )
                else:
                    out[k] = None
                continue

            # Interpolate rolling MAE uncertainty to horizon h
            if h <= float(hs[0]):
                u_hi = self._horizon_mae(0, j, arm)
                if u_hi is None:
                    out[k] = None
                    continue
                frac = h / float(hs[0])
                uncertainty = frac * u_hi
                lo_h_idx = -1
            else:
                u_lo = self._horizon_mae(hi_idx - 1, j, arm)
                u_hi = self._horizon_mae(hi_idx, j, arm)
                if u_lo is None or u_hi is None:
                    out[k] = None
                    continue
                k_lo = float(hs[hi_idx - 1])
                k_hi = float(hs[hi_idx])
                frac = (h - k_lo) / (k_hi - k_lo)
                uncertainty = u_lo + frac * (u_hi - u_lo)
                lo_h_idx = hi_idx - 1

            # Compute latest signed residual if fresh and origin forecast is available
            residual: float | None = None
            z_score: float | None = None
            if is_fresh and origin_valid:
                orig_age = float(s.ages[origin % base_span, j])
                if np.isfinite(orig_age) and orig_age <= max_stale:
                    pred_ring = e.bases if arm == "base" else e.blended_ring
                    v_lo = (
                        float(e.anchor_ring[ring, j])
                        if lo_h_idx < 0
                        else float(pred_ring[ring, lo_h_idx, j])
                    )
                    v_hi = float(pred_ring[ring, hi_idx, j])
                    if np.isfinite(v_lo) and np.isfinite(v_hi):
                        y_hat = v_lo + frac * (v_hi - v_lo)
                        residual = float(s.last[j]) - y_hat
                        denom = max(uncertainty, 1e-6 * float(s.scale[j]), 1e-9)
                        z_score = residual / denom
            out[k] = ForecastError(residual=residual, uncertainty=uncertainty, z_score=z_score)
        return out

    def _persist_envelope(self, j: int, up_to: int) -> list[float] | None:
        """Non-decreasing persistence MAE envelope over horizon indices ``0..up_to``."""
        s = self.base.state
        env: list[float] = []
        running = 0.0
        for hi in range(up_to + 1):
            if int(s.risk_count[hi, j]) <= 0:
                return None
            val = float(s.risk[hi, j, 0])
            if val > running:
                running = val
            env.append(running)
        return env

    def skill(self, delta_t: float, *, arm: str = "coupled") -> dict[str, float | None]:
        """Continuous forecast skill ``1 - u_model / u_baseline`` at any finite ``delta_t >= 0``.

        - At ``0.0``: ``1.0`` when fresh, live shadow-blackout skill when a real
          channel is silent, and ``None`` for cold or silent binary/control channels.
        - At ``delta_t > 0``: compares ``error(delta_t, arm).uncertainty`` against
          baseline ``min(u_persist(delta_t), sigma_inf)`` (approaching ``sigma_inf``
          past ``max(horizons)`` so ``skill(t) -> 0.0`` smoothly as ``t -> inf``).
        """
        h = float(delta_t)
        b = self.base
        if not np.isfinite(h) or h < 0:
            raise ValueError("unsupported horizon")
        if arm not in ("base", "coupled"):
            raise KeyError(f"unsupported arm {arm!r}; expected base or coupled")
        s = b.state
        hs = b.horizons
        h_max = float(hs[-1])
        t_now = b.count - 1
        out: dict[str, float | None] = {}

        if t_now < 0:
            for k in b.registry:
                out[k] = None
            return out

        if h == 0.0:
            for k, j in b.registry.items():
                if not np.isfinite(s.last[j]):
                    out[k] = None
                    continue
                if int(s.last_time[j]) == t_now:
                    out[k] = 1.0
                elif b.binary[j] or int(b.roles[j]) == ROLE_CONTROL:
                    out[k] = None
                elif (
                    int(self.fusion.shadow_count[j]) > 0
                    and np.isfinite(self.fusion.shadow_err[j])
                    and float(self.fusion.shadow_frz[j]) > 1e-9
                ):
                    out[k] = 1.0 - float(self.fusion.shadow_err[j]) / float(
                        self.fusion.shadow_frz[j]
                    )
                else:
                    out[k] = None
            return out

        hi_idx = 0
        while hi_idx < len(hs) - 1 and h > float(hs[hi_idx]):
            hi_idx += 1

        for k, j in b.registry.items():
            if not np.isfinite(s.last[j]):
                out[k] = None
                continue
            sigma_inf = self._channel_dispersion(j)
            if h <= h_max:
                env = self._persist_envelope(j, hi_idx)
                if env is None:
                    out[k] = None
                    continue
                if h <= float(hs[0]):
                    u_hi = self._horizon_mae(0, j, arm)
                    if u_hi is None:
                        out[k] = None
                        continue
                    frac = h / float(hs[0])
                    u_mod = frac * u_hi
                    u_pers = frac * env[0]
                else:
                    u_lo = self._horizon_mae(hi_idx - 1, j, arm)
                    u_hi = self._horizon_mae(hi_idx, j, arm)
                    if u_lo is None or u_hi is None:
                        out[k] = None
                        continue
                    k_lo = float(hs[hi_idx - 1])
                    k_hi = float(hs[hi_idx])
                    frac = (h - k_lo) / (k_hi - k_lo)
                    u_mod = u_lo + frac * (u_hi - u_lo)
                    u_pers = env[hi_idx - 1] + frac * (env[hi_idx] - env[hi_idx - 1])
                u_base = u_pers if u_pers < sigma_inf else sigma_inf
                if u_base <= 1e-12:
                    out[k] = 0.0
                else:
                    out[k] = 1.0 - u_mod / u_base
            else:
                last_hi = len(hs) - 1
                u_max = self._horizon_mae(last_hi, j, arm)
                env = self._persist_envelope(j, last_hi)
                if u_max is None or env is None:
                    out[k] = None
                    continue
                b_max = env[last_hi] if env[last_hi] < sigma_inf else sigma_inf
                tau_u = max(float(s.period[j]), h_max)
                decay_e = math.exp(-(h - h_max) / tau_u)
                u_inf = sigma_inf if sigma_inf > u_max else u_max
                u_mod = u_inf - (u_inf - u_max) * decay_e
                u_base = sigma_inf - (sigma_inf - b_max) * decay_e
                if u_base <= 1e-12:
                    out[k] = 0.0
                else:
                    out[k] = 1.0 - u_mod / u_base
        return out

    def effective_horizon(
        self,
        *,
        min_skill: float = 0.1,
        arm: str = "coupled",
    ) -> dict[str, float | None]:
        """Data-driven lag ``t >= 0`` where each channel's ``skill(t, arm)`` last
        drops below ``min_skill`` (``None`` for cold channels, ``0.0`` if no
        calibrated horizon knot reaches ``min_skill``, exact crossing past the
        outermost qualifying knot inside ``[hs[0], h_max]``, and closed-form
        exponential solve past ``h_max``)."""
        ms = float(min_skill)
        if not np.isfinite(ms) or ms <= 0.0 or ms >= 1.0:
            raise ValueError("min_skill must be in (0, 1)")
        if arm not in ("base", "coupled"):
            raise KeyError(f"unsupported arm {arm!r}; expected base or coupled")
        b = self.base
        s = b.state
        hs = b.horizons
        h_count = len(hs)
        h_max = float(hs[-1])
        t_now = b.count - 1
        out: dict[str, float | None] = {}

        if t_now < 0:
            for k in b.registry:
                out[k] = None
            return out

        c_target = 1.0 - ms
        for k, j in b.registry.items():
            if not np.isfinite(s.last[j]):
                out[k] = None
                continue
            # Collect matured prefix of horizon knots 0..m
            u_knots: list[float] = []
            p_knots: list[float] = []
            running_p = 0.0
            for hi in range(h_count):
                u_h = self._horizon_mae(hi, j, arm)
                if u_h is None or int(s.risk_count[hi, j]) <= 0:
                    break
                rp = float(s.risk[hi, j, 0])
                if rp > running_p:
                    running_p = rp
                u_knots.append(u_h)
                p_knots.append(running_p)

            n_knots = len(u_knots)
            if n_knots == 0:
                out[k] = None
                continue

            sigma_inf = self._channel_dispersion(j)
            # Find the outermost calibrated horizon knot where skill(hs[i]) >= min_skill
            last_ok = -1
            for hi in range(n_knots):
                b_hi = p_knots[hi] if p_knots[hi] < sigma_inf else sigma_inf
                sk_hi = 0.0 if b_hi <= 1e-12 else (1.0 - u_knots[hi] / b_hi)
                if sk_hi >= ms:
                    last_ok = hi

            if last_ok < 0:
                out[k] = 0.0
                continue

            if last_ok == n_knots - 1:
                # If not all horizons have matured yet, report highest matured horizon
                if n_knots < h_count:
                    out[k] = float(hs[last_ok])
                    continue
                # Skill >= ms at h_max: exact closed-form exponential solve past h_max
                u_max = u_knots[-1]
                b_max = p_knots[-1] if p_knots[-1] < sigma_inf else sigma_inf
                if u_max >= sigma_inf or b_max <= u_max:
                    out[k] = h_max
                    continue
                denom_e = (b_max - u_max) + ms * (sigma_inf - b_max)
                ratio_e = (ms * sigma_inf) / denom_e
                if ratio_e >= 1.0:
                    out[k] = h_max
                elif ratio_e <= 0.0:
                    out[k] = float("inf")
                else:
                    tau_u = max(float(s.period[j]), h_max)
                    out[k] = h_max - tau_u * math.log(ratio_e)
                continue

            # Exact crossing between hs[last_ok] (>= min_skill) and hs[last_ok + 1] (< min_skill)
            t_lo = float(hs[last_ok])
            u_lo = u_knots[last_ok]
            p_lo = p_knots[last_ok]
            b_lo = p_lo if p_lo < sigma_inf else sigma_inf
            t_hi = float(hs[last_ok + 1])
            u_hi = u_knots[last_ok + 1]
            p_hi = p_knots[last_ok + 1]
            b_hi = p_hi if p_hi < sigma_inf else sigma_inf

            f_lo = u_lo - c_target * b_lo
            if f_lo > 0.0:
                f_lo = 0.0
            f_hi = u_hi - c_target * b_hi

            if p_lo < sigma_inf < p_hi:
                frac_k = (sigma_inf - p_lo) / (p_hi - p_lo)
                t_k = t_lo + frac_k * (t_hi - t_lo)
                u_k = u_lo + frac_k * (u_hi - u_lo)
                f_k = u_k - c_target * sigma_inf
                if f_k <= 0.0:
                    t_a, f_a, t_b, f_b = t_k, f_k, t_hi, f_hi
                else:
                    t_a, f_a, t_b, f_b = t_lo, f_lo, t_k, f_k
            else:
                t_a, f_a, t_b, f_b = t_lo, f_lo, t_hi, f_hi

            denom = f_b - f_a
            out[k] = t_a + ((-f_a) / denom) * (t_b - t_a) if denom > 0.0 else t_a
        return out

    def rollout(
        self,
        hold: Mapping[str, fs.HoldValue] | None = None,
        *,
        include_disturbance: bool = True,
    ) -> fs.Rollout:
        """Create a lazy, demand-driven, read-only :class:`echo.fusion.Rollout` cursor.

        Construction is ``O(D)`` with 0 simulation steps run up front. Any
        subsequent ``observe()``, ``retire()``, or ``register()`` invalidates
        the cursor (raising ``RuntimeError("rollout cursor is stale")``).
        """
        b = self.base
        if b.timestamp is None:
            raise ValueError("model has no state yet")
        obs_count = b.count
        next_gen = b.next_generation
        reg_len = len(b.registry)

        def _is_fresh() -> bool:
            return (
                b.count == obs_count
                and b.next_generation == next_gen
                and len(b.registry) == reg_len
            )

        return fs.Rollout(
            fusion=self.fusion,
            t_now=b.count - 1,
            registry=b.registry,
            binary=b.binary,
            roles=b.roles,
            last=b.state.last,
            last_time=b.state.last_time,
            first=b.state.first,
            scale=b.state.scale,
            low=b.state.low,
            high=b.state.high,
            period=b.state.period,
            hold=hold,
            backend=self.backend,
            fresh_check=_is_fresh,
            error_fn=lambda t: self.error(t, arm="coupled"),
            include_disturbance=include_disturbance,
        )

    def linearize(
        self,
        hold: Mapping[str, int | float] | None = None,
        *,
        include_disturbance: bool = True,
    ) -> fs.LinearDynamics:
        """Compute local discrete-time analytical linearization ``x_{t+1} = A x_t + B u_t + c``.

        Differentiates the learned fusion dynamics around the current state
        (with optional scalar ``hold`` overrides for the operating point). Pure
        read-only query.
        """
        b = self.base
        if b.timestamp is None:
            raise ValueError("model has no state yet")
        return fs.linearize_dynamics(
            s=self.fusion,
            t_now=b.count - 1,
            registry=b.registry,
            binary=b.binary,
            roles=b.roles,
            last=b.state.last,
            first=b.state.first,
            scale=b.state.scale,
            low=b.state.low,
            high=b.state.high,
            hold=hold,
            include_disturbance=include_disturbance,
        )

    def plan(
        self,
        states: Mapping[str, ctrl.StateObjective],
        controls: Mapping[str, ctrl.ControlSpec],
        *,
        u_current: Mapping[str, float] | None = None,
        actuator_state: ctrl.ActuatorHistory | None = None,
        exogenous: Mapping[str, fs.HoldValue] | None = None,
        derived_controls: Callable[[Mapping[str, float]], Mapping[str, float]] | None = None,
        feasible_fn: Callable[[Mapping[str, float]], bool] | None = None,
        mutex_groups: Sequence[Sequence[str]] = (),
        max_active: int | None = None,
        min_mode_dwell: int = 0,
        mode_fn: Callable[[Mapping[str, float]], Hashable] | None = None,
        horizon: int | None = None,
        discount_by_uncertainty: bool = True,
        epistemic_weight: float = 0.0,
        multi_phase: bool = True,
        include_disturbance: bool = True,
        max_candidates: int = 64,
    ) -> ctrl.Plan:
        """Solve a constrained receding-horizon predictive control problem.

        Pure read-only query delegating to :func:`echo.control.plan_control`.
        """
        return ctrl.plan_control(
            self,
            states,
            controls,
            u_current=u_current,
            actuator_state=actuator_state,
            exogenous=exogenous,
            derived_controls=derived_controls,
            feasible_fn=feasible_fn,
            mutex_groups=mutex_groups,
            max_active=max_active,
            min_mode_dwell=min_mode_dwell,
            mode_fn=mode_fn,
            horizon=horizon,
            discount_by_uncertainty=discount_by_uncertainty,
            epistemic_weight=epistemic_weight,
            multi_phase=multi_phase,
            include_disturbance=include_disturbance,
            max_candidates=max_candidates,
        )

    def optimize(
        self,
        states: Mapping[str, ctrl.StateObjective],
        controls: Mapping[str, ctrl.ControlSpec],
        *,
        u_current: Mapping[str, float] | None = None,
        actuator_state: ctrl.ActuatorHistory | None = None,
        exogenous: Mapping[str, fs.HoldValue] | None = None,
        derived_controls: Callable[[Mapping[str, float]], Mapping[str, float]] | None = None,
        feasible_fn: Callable[[Mapping[str, float]], bool] | None = None,
        mutex_groups: Sequence[Sequence[str]] = (),
        max_active: int | None = None,
        min_mode_dwell: int = 0,
        mode_fn: Callable[[Mapping[str, float]], Hashable] | None = None,
        horizon: int | None = None,
        discount_by_uncertainty: bool = True,
        epistemic_weight: float = 0.0,
        multi_phase: bool = True,
        include_disturbance: bool = True,
        max_candidates: int = 64,
    ) -> ctrl.Plan:
        """Alias of :meth:`plan`."""
        return self.plan(
            states,
            controls,
            u_current=u_current,
            actuator_state=actuator_state,
            exogenous=exogenous,
            derived_controls=derived_controls,
            feasible_fn=feasible_fn,
            mutex_groups=mutex_groups,
            max_active=max_active,
            min_mode_dwell=min_mode_dwell,
            mode_fn=mode_fn,
            horizon=horizon,
            discount_by_uncertainty=discount_by_uncertainty,
            epistemic_weight=epistemic_weight,
            multi_phase=multi_phase,
            include_disturbance=include_disturbance,
            max_candidates=max_candidates,
        )

    @overload
    def predict_from(
        self,
        hold: Mapping[str, fs.HoldValue],
        response: bool = False,
        *,
        at: None = None,
    ) -> dict[str, list[tuple[int, float]] | None]: ...

    @overload
    def predict_from(
        self,
        hold: Mapping[str, fs.HoldValue],
        response: bool = False,
        *,
        at: Sequence[float],
    ) -> dict[str, list[tuple[float, float]] | None]: ...

    def predict_from(
        self,
        hold: Mapping[str, fs.HoldValue],
        response: bool = False,  # noqa: A002 - upstream parameter name
        *,
        at: Sequence[float] | None = None,
    ) -> dict[str, list[tuple[int, float]] | None] | dict[str, list[tuple[float, float]] | None]:
        """Pure counterfactual for any held real and/or binary channels.

        Paths for every real channel if the channels in ``hold`` are held at
        constant values (scalar), step-by-step future trajectories (sequence,
        holding its final element past the end), or step callables ``u(k)``
        (1-indexed ``k >= 1``); other inputs keep their current state. Returns
        ``{name: [(steps, value), ...]}`` at ``at`` (default ``[0] + list(LAGS)``).
        Nothing is learned or mutated.

        - Empty ``hold`` (with ``response=False``): evaluates ``predict(t, arm="coupled")``
          at the requested knots.
        - Any held channel(s) or ``response=True``: delegates to
          ``self.rollout(hold).sample(knots)``."""
        b = self.base
        if b.timestamp is None:
            raise ValueError("model has no state yet")
        knots: list[Any] = [0] + [int(v) for v in fs.LAGS] if at is None else list(at)
        if len(hold) > 0 or response:
            return self.rollout(hold).sample(knots)

        # Empty hold with response=False: evaluate model's own dynamic forecast at knots.
        parsed: list[tuple[Any, float]] = []
        for raw_t in knots:
            if isinstance(raw_t, bool):
                raise ValueError("unsupported horizon")
            ft = float(raw_t)
            if not np.isfinite(ft) or ft < 0.0:
                raise ValueError("unsupported horizon")
            if isinstance(raw_t, int):
                key_t: int | float = raw_t
            elif isinstance(raw_t, np.integer):
                key_t = int(raw_t.item())
            else:
                key_t = ft
            parsed.append((key_t, ft))

        preds_at = [self.predict(ft, arm="coupled") for _, ft in parsed]
        last = b.state.last
        paths: dict[str, Any] = {}
        for k, j in b.registry.items():
            if not np.isfinite(last[j]) or b.binary[j]:
                paths[k] = None
                continue
            pts: list[tuple[Any, float]] = []
            for (key_t, _), pred_map in zip(parsed, preds_at, strict=True):
                val = pred_map[k]
                pts.append((key_t, float(val) if val is not None else float(last[j])))
            paths[k] = pts
        return paths

    def time_to(
        self,
        hold: Mapping[str, fs.HoldValue],
        name: str,
        level: float,
        direction: str = "below",
        response: bool = False,  # noqa: A002 - upstream parameter name
        *,
        max_steps: int | None = None,
        settle_eps: float = 1e-4,
    ) -> float:
        """Minutes until ``name`` first reaches ``level`` on the held-input
        path, or ``inf`` if it never reaches it (0.0 if already there).

        An unregistered ``name`` raises ``KeyError`` (consistent with
        ``observe``); an invalid ``direction``/``level`` raises ``ValueError``."""
        if direction not in ("above", "below") or not np.isfinite(level):
            raise ValueError("invalid query")
        if name not in self.base.registry:
            raise KeyError(f"unknown channel {name!r}")
        if len(hold) > 0 or response:
            return self.rollout(hold).time_to(
                name,
                level,
                direction,
                max_steps=max_steps,
                settle_eps=settle_eps,
            )
        if self.base.timestamp is None:
            raise ValueError("model has no state yet")
        knots: list[int] = [0] + [int(v) for v in fs.LAGS]
        if max_steps is not None:
            if isinstance(max_steps, bool) or int(max_steps) != max_steps or int(max_steps) < 0:
                raise ValueError("max_steps must be a non-negative integer")
            ms_i = int(max_steps)
            knots = [t for t in knots if t <= ms_i]
            if not knots or knots[-1] < ms_i:
                knots.append(ms_i)
        path = self.predict_from({}, response=False, at=knots)[name]
        if path is None or any(not np.isfinite(v) for _, v in path):
            return float("inf")
        return fs.first_passage(
            np.array([t for t, _ in path], dtype=float),
            np.array([v for _, v in path]),
            float(level),
            direction,
        )

    def retire(self, name: str) -> None:
        """Unregister ``name``; clears that channel's coupled, gate, and
        fusion state (both target rows and cross-channel feature columns so
        reusing the freed slot starts completely clean)."""
        j = self.registry[name]
        d = len(self.base.binary)
        self.base.retire(name)
        fresh = allocate_state(d, len(self.base.horizons), int(max(self.base.horizons)) + 1)
        arrays = state_arrays(self.extra)
        fresh_arrays = state_arrays(fresh)
        for field_name, axis in _CHANNEL_AXIS.items():
            source = fresh_arrays[field_name]
            current = arrays[field_name]
            selector: list[slice | int] = [slice(None)] * current.ndim
            selector[axis] = j
            current[tuple(selector)] = source[tuple(selector)]
        # Clear retired channel's feature columns in every other channel's coupled head
        for col in (NPOOL + j, NPOOL + d + j):
            self.extra.weights[:, :, col] = 0.0
            self.extra.precision[:, col, :] = 0.0
            self.extra.precision[:, :, col] = 0.0
            self.extra.precision[:, col, col] = _CPL_PREC_INIT
        self.extra.stamps[:] = -1
        fs.retire_slot(self.fusion, j)

    @property
    def state_bytes(self) -> int:
        """Total bytes of held state (base ensemble + coupled + fusion)."""
        extras = sum(x.nbytes for x in state_arrays(self.extra).values())
        fusions = sum(x.nbytes for x in fs.state_arrays(self.fusion).values())
        return int(self.base.state_bytes + extras + fusions)

    # ---- checkpoints --------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Write an ``echo.coupled`` format-version-4 checkpoint (compressed
        npz: metadata JSON plus ``ens_``/``cpl_``/``fus_`` arrays)."""
        b = self.base
        meta: dict[str, Any] = dict(
            format="echo.coupled",
            format_version=4,
            budget=self.budget,
            lam=self.lam,
            fast_decay=self.fast_decay,
            gate_alpha=self.gate_alpha,
            config=b.config,
            registry=dict(b.registry),
            generations=dict(b.generations),
            next_generation=b.next_generation,
            timestamp=b.timestamp,
            count=b.count,
        )
        arrays: dict[str, npt.NDArray[Any]] = {
            f"ens_{base_checkpoint_key(k)}": v for k, v in base_state_arrays(b.state).items()
        }
        arrays.update({f"cpl_{CHECKPOINT_KEYS[k]}": v for k, v in state_arrays(self.extra).items()})
        arrays.update(
            {f"fus_{fs.CHECKPOINT_KEYS[k]}": v for k, v in fs.state_arrays(self.fusion).items()}
        )
        payload: dict[str, Any] = {
            "metadata": np.array(json.dumps(meta)),
            "binary": b.binary,
            "roles": b.roles,
        }
        payload.update(arrays)
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("wb") as f:
            np.savez_compressed(f, **payload)

    @classmethod
    def load(cls, path: str | Path, backend: str = "auto") -> CoupledForecaster:
        """Load a checkpoint written by :meth:`save` (v4), or a legacy
        ``echo.coupled`` v1-v3 / ``coupled4g`` v6-v8 checkpoint."""
        with np.load(path, allow_pickle=False) as z:
            meta = cast(dict[str, Any], json.loads(str(z["metadata"])))
            tag = meta.get("format")
            version = meta.get("format_version")
            is_v4 = tag == "echo.coupled" and version == 4
            is_v3 = tag == "echo.coupled" and version == 3
            is_v2 = tag == "echo.coupled" and version == 2
            is_v1 = tag == "echo.coupled" and version == 1
            is_lab = tag == "coupled4g" and version in (6, 7, 8)
            is_modern = is_v4 or is_v3 or is_v2
            if is_v4 or is_v3 or is_v2 or is_v1:
                prefix = ("ens_", "cpl_")
            elif is_lab:
                prefix = ("b_", "e_")
            else:
                raise ValueError("explicit migration required")
            config = dict(cast(dict[str, Any], meta["config"]))
            m = cls(
                capacity=int(config["capacity"]),
                budget=float(meta["budget"]),
                lam=float(meta.get("lam", 0.0)),
                fast_decay=float(meta.get("fast_decay", 0.0)),
                gate_alpha=float(meta.get("gate_alpha", 0.0)),
                backend=backend,
                horizons=cast(Sequence[int], config["horizons"]),
                width=int(config["width"]),
                stride=int(config["stride"]),
                max_capacity=(
                    None
                    if config.get("max_capacity") is None
                    else int(cast(int, config["max_capacity"]))
                ),
            )
            b = m.base
            base_state = rebuild_ensemble_state(
                z, prefix[0], base_state_arrays(b.state), legacy_v1=not is_modern
            )
            m.extra = _rebuild_coupled_group(
                z,
                prefix[1],
                state_arrays(m.extra),
                LEGACY_CHECKPOINT_KEYS if is_lab else CHECKPOINT_KEYS,
                legacy=not is_modern,
            )
            if is_v4 or is_v3:
                m.fusion = _rebuild_group(
                    z,
                    "fus_",
                    fs.STATE_FIELDS,
                    fs.state_arrays(m.fusion),
                    fs.CHECKPOINT_KEYS,
                    fs.FusionState,
                    optional_fields=fs.OPTIONAL_V3_FIELDS,
                )
                _validate_disturbance_state(m.fusion)
            else:
                fs.seed_from_base(m.fusion, base_state.last, base_state.last_time)
            binary_arr = np.asarray(z["binary"]).copy().astype(bool)
            roles_arr = (
                _validate_roles_array(z["roles"], len(binary_arr))
                if "roles" in z.files
                else default_roles_for_binary(binary_arr)
            )
            b.adopt_checkpoint(
                config=config,
                binary=binary_arr,
                state=base_state,
                registry=dict(cast(dict[str, int], meta["registry"])),
                generations=dict(cast(dict[str, int], meta["generations"])),
                next_generation=int(meta["next_generation"]),
                timestamp=meta["timestamp"],
                count=int(meta["count"]),
                roles=roles_arr,
            )
            return m


def _rebuild_group[StateT](
    z: NpzFile,
    prefix: str,
    field_names: tuple[str, ...],
    references: Mapping[str, npt.NDArray[Any]],
    keys: Mapping[str, str],
    build: Callable[..., StateT],
    optional_fields: frozenset[str] = frozenset(),
) -> StateT:
    """Rebuild one state structure from checkpoint arrays, default-filling
    explicitly listed optional fields for backward-compatible minor upgrades."""
    rebuilt: dict[str, npt.NDArray[Any]] = {}
    for name in field_names:
        ref = references[name]
        key = f"{prefix}{keys[name]}"
        if name in optional_fields and key not in z.files:
            rebuilt[name] = ref.copy()
            continue
        a = np.asarray(z[key]).copy()
        if a.shape != ref.shape or a.dtype != ref.dtype:
            raise ValueError(f"invalid tensor {name}")
        rebuilt[name] = a
    return build(**rebuilt)


def _validate_disturbance_state(state: fs.FusionState) -> None:
    """Reject restored signed-CUSUM statistics outside ``[0, cap]`` or a non-finite
    reference, matching the C++20 checkpoint validator."""
    cap = fs.DIST_CUSUM_CAP
    for name in ("dist_cusum_pos", "dist_cusum_neg"):
        a = getattr(state, name)
        if not bool(np.all((a >= 0.0) & (a <= cap))):
            raise ValueError(f"invalid tensor {name}")
    if not bool(np.all(np.isfinite(state.dist_bias))):
        raise ValueError("invalid tensor dist_bias")


def _rebuild_coupled_group(
    z: NpzFile,
    prefix: str,
    references: Mapping[str, npt.NDArray[Any]],
    keys: Mapping[str, str],
    legacy: bool = False,
) -> CoupledState:
    """Rebuild :class:`CoupledState`, migrating legacy v1 / ``coupled4g``
    narrower context widths and missing v2 gate arrays cleanly."""
    rebuilt: dict[str, npt.NDArray[Any]] = {}
    d = references["raw_count"].shape[0]
    legacy_f = NPOOL + d
    for name in STATE_FIELDS:
        ref = references[name]
        key = f"{prefix}{keys[name]}"
        if (
            (legacy and name in _V2_ONLY_COUPLED_FIELDS) or name in _OPTIONAL_COUPLED_FIELDS
        ) and key not in z.files:
            rebuilt[name] = ref.copy()
            continue
        a = np.asarray(z[key]).copy()
        if name == "precision" and a.ndim == 4 and a.shape[0] == ref.shape[0] and a.shape[1] == d:
            # Migrate per-channel (H, d, F, F) precision to shared (H, F, F)
            a = np.mean(a, axis=1)
        if legacy and name in ("contexts", "weights", "precision") and a.shape != ref.shape:
            # Trim pre-capacity-following 54-wide lab checkpoints, then embed into NPOOL+2*d
            src_f = a.shape[-1]
            if src_f == 54 and legacy_f < 54:
                a = a[..., :legacy_f] if name != "precision" else a[..., :legacy_f, :legacy_f]
                src_f = legacy_f
            if src_f == legacy_f and ref.shape[-1] == NPOOL + 2 * d:
                out = ref.copy()
                if name == "precision":
                    out[..., :src_f, :src_f] = a
                else:
                    out[..., :src_f] = a
                a = out
        if a.shape != ref.shape or a.dtype != ref.dtype:
            raise ValueError(f"invalid tensor {name}")
        rebuilt[name] = a
    return CoupledState(**rebuilt)
