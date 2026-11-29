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

What-if support (``predict_from`` / ``time_to``): a pure, unlearned query
against the trained state - held binary inputs drive the response head (which
learned, from real switches, what each input does to every real target at 12
lags); everything else follows the trained dynamic forecast. Nothing is copied
and nothing is learned by these queries.

The pooled context is ``NPOOL + 2 * capacity`` wide, so its length always
follows the slot capacity; legacy v1 / ``coupled4g`` checkpoints load cleanly
by embedding their narrower tensors into the leading slots.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt
from numpy.lib.npyio import NpzFile

from echo import _fast as _acceleration
from echo import fusion as fs
from echo import whatif as wi
from echo._numeric import dot, rls_project, rls_step, rls_update_precision
from echo.ensemble import (
    HORIZONS,
    EnsembleForecaster,
    EnsembleState,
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
_FAST_HORIZON = 2  # horizon index (40 min at defaults) acting as the fast reference
_LABEL_TRUST = 50  # response labels before arm-label surgery is applied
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
# Checkpoint keys for the response head (as written by the lab writer).
RESP_LEGACY_KEYS: dict[str, str] = dict(zip(wi.STATE_FIELDS, wi.LEGACY_KEYS, strict=True))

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


def update(
    weights: FloatArray,
    precision: FloatArray,
    x: FloatArray,
    y: float,
    forget: float,
) -> None:
    """One coupled-head ridge update: RLS with a ±1 clipped innovation, an L1
    weight cap, and a bounded optimizer state."""
    rls_step(weights, precision, x, y, forget, error_clip=1.0)
    _shrink_weights(weights)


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
) -> FloatArray:
    """Robust admission gate with adaptive startup, dynamic envelope, and
    cross-channel corroborated regime confirmation.

    Binary channels must report 0 or 1 (otherwise the packet counts as
    clipped). Real channels begin in an explicit startup quarantine (minimum 7
    coherent low-spread samples, extending up to 21 samples whenever boot
    packets are noisy or corrupted), then maintain a trusted reference ring
    whose volatility-adaptive radius rejects extreme packets and softly clips
    uncorroborated moderate spikes without lagging quiet, quantized, or
    fast-ramping sensors.

    Out-of-envelope readings above the absurd-sentinel ceiling are rejected
    indefinitely. Below that ceiling, sustained physical regime shifts confirm
    dynamically: 1 tick when clean peers' learned cross-channel equilibrium
    accurately predicts the jump, 2 consecutive coherent ticks when peers
    simultaneously shift or a binary actuator switches (blocking any isolated
    or simultaneous 1-tick glitch), and 5 consecutive coherent ticks when
    uncorroborated. After an outage gap (``age >= 5``), the envelope widens
    smoothly with ``sqrt(age)`` and also accepts readings consistent with the
    fused estimate ``xhat``. Returns the admitted vector (nan where unsupported)."""
    d = len(raw)
    out = np.full(d, np.nan)
    lt = fusion.last_time if (last_time is None and fusion is not None) else last_time
    xh = fusion.xhat if (xhat is None and fusion is not None) else xhat
    use_fus = fusion is not None and base is not None

    # Pre-pass: per-channel trusted summaries & peer transition flags so every
    # channel can check clean-peer equilibrium agreement and simultaneous shifts.
    locs = np.full(d, np.nan)
    mads = np.zeros(d)
    radii = np.zeros(d)
    absurds = np.zeros(d)
    spds = np.zeros(d)
    clean_in = np.zeros(d, dtype=bool)
    peer_shift = np.zeros(d, dtype=bool)
    bin_switched = np.zeros(d, dtype=bool)

    for j in range(d):
        v = raw[j]
        if binary[j]:
            if np.isfinite(v) and (v == 0.0 or v == 1.0) and fusion is not None and t >= 0:
                for lag in (1, 2):
                    at = t - lag
                    if at >= 0:
                        sl = at % 16
                        if (
                            fusion.ring_stamps[sl] == at
                            and np.isfinite(fusion.ring[sl, j])
                            and fusion.ring[sl, j] != v
                        ):
                            bin_switched[j] = True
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
            absurd_cap = max(1000.0 * ref_scale, 50.0 * max(abs(loc), 10.0))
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
        if binary[j]:
            if v == 0.0 or v == 1.0:
                out[j] = v
            else:
                state.clipped[j] += 1
            continue
        state.raw_count[j] += 1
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

        # Evaluate cross-channel equilibrium corroboration from CLEAN peers only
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
                    if k == j or binary[k]:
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
            corroborated = False
            for k in range(d):
                if k != j and (bin_switched[k] or peer_shift[k]):
                    corroborated = True
                    break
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
        slot = int(state.trusted_count[j]) % 7
        state.buffer[j, slot] = v
        med = float(np.median(state.buffer[j]))
        mad = float(np.median(np.abs(state.buffer[j] - med)))
        r_clip = max(6.0 * mad, 3.0 * mad63, 0.15 * ref_scale, 4.0 * spd_phys)
        if (age >= 7 or eq_strong) and abs(v - med) > r_clip:
            # Post-outage recovery or strongly peer-corroborated ramp: re-anchor short ring
            # instead of clipping back toward a stale median.
            state.buffer[j, :] = v
            clipped_value = v
        else:
            clipped_value = max(med - r_clip, min(med + r_clip, v))
            if clipped_value != v:
                state.clipped[j] += 1
        state.trusted_buffer[j, int(state.trusted_count[j]) % 63] = v
        state.trusted_count[j] += 1
        out[j] = clipped_value
    return out


def pool(
    t: int,
    base: EnsembleState,
    binary: BoolArray,
    state: CoupledState | None = None,
) -> FloatArray:
    """Pooled cross-channel context at minute ``t``.

    Order statistics over non-saturating ``arcsinh`` channel levels and six
    cadence-scaled lagged deltas, binary mean-level/activity and real
    level/cycle-deviation summaries, per-slot current levels (centered binary
    or ``arcsinh`` real), and per-slot multi-scale dynamics (fast/slow EWMA
    momentum for real channels or 30-min binary duty cycle). Capacity-bounded,
    schema-agnostic.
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
        if not np.isfinite(last[j]):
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
    # cycle-ago deviation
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
        if not np.isfinite(last[j]):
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


def issue_from(
    base: EnsembleState,
    binary: BoolArray,
    hs: IntArray,
    resp: wi.WhatIfState,
    t: int,
    hold: FloatArray,
    current: FloatArray,
    out: FloatArray,
    force_response: bool = False,
) -> None:
    """Pure held-input issuance.

    ``out[j, lag]`` = forecast of real channel ``j`` at ``t + LAGS[l]`` with
    binary inputs held at ``hold`` (nan = unchanged). Inputs left where they
    are give the model's own forecast (``current`` row 1, interpolated over
    ``hs``). Inputs moved give the switch-response path: what has followed a
    switch like this one, from a pre-state like now."""
    W = resp.weights
    d = len(binary)
    phi = np.zeros(wi.n_features(d))
    x = np.zeros(d)
    last = base.last
    first = base.first
    scale = base.scale
    moved = force_response
    for i in range(d):
        if binary[i] and np.isfinite(hold[i]) and np.isfinite(last[i]) and hold[i] != last[i]:
            x[i] = hold[i] - last[i]
            moved = True
    for j in range(d):
        for lag in range(len(wi.LAGS)):
            out[j, lag] = np.nan
        if binary[j] or not np.isfinite(last[j]):
            continue
        if moved:
            for lag in range(len(wi.LAGS)):
                wi.features(
                    base.history,
                    base.stamps,
                    first,
                    scale,
                    binary,
                    t,
                    int(wi.LAGS[lag]),
                    x,
                    j,
                    phi,
                    period=int(base.period[j]),
                )
                out[j, lag] = last[j] + scale[j] * max(-30.0, min(30.0, dot(W[j, lag], phi)))
            continue
        for lag in range(len(wi.LAGS)):
            k = int(wi.LAGS[lag])
            dynamic = last[j]
            if k >= int(hs[-1]):
                dynamic = current[1, len(hs) - 1, j]
            else:
                lo = 0.0
                value_lo = last[j]
                for h in range(len(hs)):
                    if k <= int(hs[h]):
                        dynamic = value_lo + (current[1, h, j] - value_lo) * (k - lo) / (
                            int(hs[h]) - lo
                        )
                        break
                    lo = float(hs[h])
                    value_lo = current[1, h, j]
            out[j, lag] = dynamic if np.isfinite(dynamic) else last[j]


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
    resp: wi.WhatIfState | None,
    horizon_lags: IntArray,
    resp_forget: float,
    lam: float = 0.0,
    fast_decay: float = 0.0,
    gate_alpha: float = 0.0,
    adjust_labels: bool = False,
    fusion: fs.FusionState | None = None,
) -> FloatArray:
    """One coupled minute: admission, matured coupled labels at their origins,
    ensemble step (gate off: admission already handled it), pooled context,
    coupled issuance, optional legacy held-input response step, and
    cross-channel state fusion.

    ``budget`` is the per-channel coupled correction budget as a fraction of
    the channel scale. ``gate_alpha`` > 0 enables the fast-MAE shrinkage gate
    (0 disables; ``gate_alpha=0.1`` uses a 720-min EWMA decay). With
    ``adjust_labels`` (and a non-``None`` ``resp``) the realised held-input
    effect is removed from every arm's label before use. Returns
    ``state.current`` (row 0 base candidates, row 1 the blended value)."""
    safe = admit(
        raw,
        binary,
        state,
        t=t,
        last_time=fusion.last_time if fusion is not None else None,
        xhat=fusion.xhat if fusion is not None else None,
        base=base,
        fusion=fusion,
    )
    adj = np.zeros((len(hs), len(raw)))
    if adjust_labels and resp is not None:
        wi.adjust(
            base.history,
            base.stamps,
            base.first,
            base.scale,
            binary,
            hs,
            horizon_lags,
            t,
            safe,
            resp,
            adj,
            periods=base.period,
        )
    span = len(base.stamps)
    g_decay_base = (72.0 / gate_alpha) if gate_alpha > 0.0 else 720.0
    for h in range(len(hs)):
        origin = t - int(hs[h])
        ring = origin % len(state.stamps)
        if origin < 0 or state.stamps[ring] != origin:
            continue
        max_stale = max(float(hs[h]), 180.0)
        x_ctx = state.contexts[ring]
        projection: FloatArray | None = None
        den = 1.0
        forget_sum = 0.0
        n_upd = 0
        for j in range(len(raw)):
            base_value = state.bases[ring, h, j]
            bound = state.bounds[ring, j]
            if not np.isfinite(safe[j]) or not np.isfinite(base_value) or bound <= 0:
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
            sample = np.array([abs(y - base_value), abs(y - state.issued[ring, h, j])])
            if state.counts[h, j] == 0:
                state.risk[h, j] = sample
            else:
                state.risk[h, j] += alpha * (sample - state.risk[h, j])
            state.counts[h, j] += 1
            state.clock[h, j] = t
            if projection is None:
                projection, den = rls_project(state.precision[h], x_ctx)
            error = (y - base_value) / bound - dot(state.weights[h, j], x_ctx)
            error = max(-1.0, min(1.0, error))
            state.weights[h, j] += projection * (error / den)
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
    )
    for j in range(len(raw)):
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
    x = pool(t, base, binary, state)
    ring = t % len(state.stamps)
    state.contexts[ring] = x
    state.stamps[ring] = t
    state.current[:] = np.nan
    state.anchor_ring[ring] = base.last

    # House-wide median shrinkage consensus across active real channels
    g_house = np.ones(len(hs))
    if gate_alpha > 0.0:
        for h in range(min(_FAST_HORIZON, len(hs)), len(hs)):
            vals = np.empty(len(raw))
            cnt_g = 0
            for c in range(len(raw)):
                if not binary[c] and np.isfinite(base.last[c]) and state.gate_count[h, c] > 0:
                    vals[cnt_g] = min(
                        1.0, _softmin_grid(state.gate_mae[h, c], float(base.scale[c]))
                    )
                    cnt_g += 1
            if cnt_g > 0:
                g_house[h] = float(np.median(vals[:cnt_g]))

    for j in range(len(raw)):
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
        for h in range(len(hs)):
            candidate = float(base.current[11, h, j])
            state.bases[ring, h, j] = candidate
            if not np.isfinite(candidate):
                continue
            coupled_prediction = candidate + bound * max(
                -1.0, min(1.0, dot(state.weights[h, j], x))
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
                and h >= 3
                and np.isfinite(base.last[j])
                and state.gate_count[h, j] > 0
            ):
                g_own = min(1.0, _softmin_grid(state.gate_mae[h, j], float(base.scale[j])))
                gh = float(g_house[h])
                g = (0.5 * g_own + 0.5 * gh) if gh < 0.65 else g_own
                if (
                    len(hs) > _FAST_HORIZON
                    and int(hs[_FAST_HORIZON]) < int(base.period[j]) // 2
                    and state.gate_count[_FAST_HORIZON, j] > 0
                ):
                    g_f = 0.5 * min(
                        1.0,
                        _softmin_grid(state.gate_mae[_FAST_HORIZON, j], float(base.scale[j])),
                    ) + 0.5 * float(g_house[_FAST_HORIZON])
                    if g_f < 0.55 and g_f < g:
                        g = g_f
                blended = base.last[j] + g * (blended - base.last[j])
            state.current[1, h, j] = blended
    if resp is not None:
        wi.step(
            base.history,
            base.ages,
            base.stamps,
            base.last,
            base.first,
            base.scale,
            binary,
            t,
            wi.LAGS,
            resp,
            resp_forget,
            periods=base.period,
        )
    if fusion is not None:
        fs.step(safe, t, binary, base.first, base.scale, base.low, base.high, fusion)
    return state.current


class CoupledForecaster:
    """Runtime-keyed full-output conditional map; not an autonomous dynamical flow.

    ECHO's public instrument (the package docstring states the four
    ingredients' contracts). Twenty cold real reports stay unsupported and
    must count as coverage failures, not silent cold-start noise.

    Public surface: ``register(name, kind)``, ``observe(timestamp, dict)``,
    ``predict(delta_t, arm)``, ``predict_from(hold, response)``,
    ``time_to(hold, name, level, ...)``, ``retire(name)``, ``state_bytes``,
    ``save(path)`` / ``load(path)``.
    """

    def __init__(
        self,
        capacity: int = 32,
        budget: float = 1.0,
        lam: float = 0.0,
        fast_decay: float = 0.0,
        gate_alpha: float = 0.1,
        adjust_labels: bool = False,
        backend: str = "auto",
        horizons: Sequence[int] = HORIZONS,
        width: int = 48,
        stride: int = 30,
    ) -> None:
        if not np.isfinite(budget) or budget < 0:
            raise ValueError("invalid budget")
        if not np.isfinite(gate_alpha) or gate_alpha < 0:
            raise ValueError("invalid gate_alpha")
        # remove the realised input effect from the arms' labels (see model-lab notes)
        self.adjust_labels = bool(adjust_labels)
        self.backend = _acceleration.resolve(backend)
        self.base = EnsembleForecaster(
            capacity=capacity,
            horizons=horizons,
            width=width,
            stride=stride,
            gate=False,
            backend=self.backend,
        )
        self.extra = allocate_state(
            capacity, len(self.base.horizons), int(max(self.base.horizons)) + 1
        )
        self.budget = float(budget)
        self.lam = float(lam)
        self.fast_decay = float(fast_decay)
        self.gate_alpha = float(gate_alpha)
        # Optional legacy binary response head: only allocated when
        # adjust_labels=True (predict_from / time_to run on echo.fusion directly).
        self.resp: wi.WhatIfState | None = (
            wi.allocate_state(capacity, len(wi.LAGS), 0.1) if self.adjust_labels else None
        )
        self.resp_forget = float(np.exp(-np.log(2.0) / 4000.0))
        # cross-channel state fusion: propagates silent real channels and powers
        # input-agnostic counterfactual rollouts (predict_from / time_to)
        self.fusion = fs.allocate_state(capacity)
        # model horizon -> response lag index (only required for adjust_labels)
        base_horizons = self.base.horizons
        if self.adjust_labels:
            if not all(int(h) in {int(v) for v in wi.LAGS} for h in base_horizons):
                raise ValueError("base horizons must be a subset of the response lags")
            self.hl = np.array(
                [int(np.flatnonzero(h == wi.LAGS)[0]) for h in base_horizons], dtype=np.int64
            )
        else:
            self.hl = np.zeros(len(base_horizons), dtype=np.int64)

    @property
    def registry(self) -> Mapping[str, int]:
        """Registered channel name -> slot index (passes through to the base)."""
        return self.base.registry

    def register(self, name: str, kind: str = "real") -> None:
        """Bind a channel name; ``kind`` is ``real`` or ``binary`` (see the
        ensemble layer's register contract)."""
        self.base.register(name, kind)

    def observe(self, timestamp: int, observations: dict[str, float | None]) -> None:
        """Process one integer-minute report; consecutive minutes required.
        Same validation failure modes as the ensemble layer's ``observe``."""
        b = self.base
        if (
            isinstance(timestamp, bool)
            or int(timestamp) != timestamp
            or (b.timestamp is not None and timestamp != b.timestamp + 1)
        ):
            raise ValueError("consecutive integer minutes required")
        raw = np.full(len(b.binary), np.nan)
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
        changed = refresh_periods(
            b.count,
            b.state,
            b.binary,
            c["width"],
            c["ridge"],
            share_consensus=True,
        )
        if np.any(changed):
            for j in range(len(changed)):
                if changed[j]:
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
            self.resp,
            self.hl,
            self.resp_forget,
            self.lam,
            self.fast_decay,
            self.gate_alpha,
            self.adjust_labels,
            self.fusion,
        )
        b.note_observation(int(timestamp))

    def _fused_anchor(self, j: int) -> float:
        """Current cross-channel fused anchor for channel ``j`` (equals
        ``base.state.last[j]`` whenever the channel reported fresh, and
        propagates via :mod:`echo.fusion` while silent)."""
        b = self.base
        if not b.binary[j] and np.isfinite(self.fusion.xhat[j]):
            return float(self.fusion.xhat[j])
        return float(b.state.last[j])

    def predict(self, delta_t: float, arm: str = "coupled") -> dict[str, float | None]:
        """Per-channel forecast ``delta_t`` minutes ahead.

        ``arm='coupled'`` (default) uses cross-channel state fusion at
        ``delta_t=0`` (propagating silent real channels from all other live
        real and binary channels) and blends the ensemble candidate with the
        coupled correction anchored to that fused state; ``arm='base'`` returns
        the pure per-channel ensemble candidate. Channels with no accepted
        value yet map to ``None``."""
        h = float(delta_t)
        b = self.base
        if not np.isfinite(h) or h < 0 or h > max(b.horizons):
            raise ValueError("unsupported horizon")
        arms = {"base": 0, "coupled": 1}
        if arm not in arms:
            raise KeyError(f"unsupported arm {arm!r}; expected base or coupled")
        a = arms[arm]
        knots = np.concatenate((np.array([0.0]), b.horizons.astype(np.float64)))
        s = b.state
        out: dict[str, float | None] = {}
        for k, j in b.registry.items():
            if not np.isfinite(s.last[j]):
                out[k] = None
                continue
            raw_last = float(s.last[j])
            if a == 1:
                anchor = self._fused_anchor(j)
                shift = anchor - raw_last
                vals = np.concatenate((np.array([anchor]), self.extra.current[a, :, j] + shift))
            else:
                vals = np.concatenate((np.array([raw_last]), self.extra.current[a, :, j]))
            out[k] = float(np.interp(h, knots, vals))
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
        - At ``delta_t > 0``: ``residual`` is ``actual_now - forecast_then``
          from ``round(delta_t)`` steps ago (``None`` if silent now or the
          origin is unavailable/stale), ``uncertainty`` is ECHO's online
          rolling MAE interpolated to ``delta_t``, and ``z_score`` is
          ``residual / max(uncertainty, eps)``.

        Cold channels without matured error statistics yet map to ``None``."""
        h = float(delta_t)
        b = self.base
        if not np.isfinite(h) or h < 0 or h > max(b.horizons):
            raise ValueError("unsupported horizon")
        if arm not in ("base", "coupled"):
            raise KeyError(f"unsupported arm {arm!r}; expected base or coupled")
        s = b.state
        e = self.extra
        hs = b.horizons
        t_now = b.count - 1
        out: dict[str, ForecastError | None] = {}

        if t_now < 0:
            for k in b.registry:
                out[k] = None
            return out

        def _horizon_mae(hi: int, j: int) -> float | None:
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
                elif b.binary[j]:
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
                u_hi = _horizon_mae(0, j)
                if u_hi is None:
                    out[k] = None
                    continue
                frac = h / float(hs[0])
                uncertainty = frac * u_hi
                lo_h_idx = -1
            else:
                u_lo = _horizon_mae(hi_idx - 1, j)
                u_hi = _horizon_mae(hi_idx, j)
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

    def predict_from(
        self,
        hold: Mapping[str, int | float | Sequence[int | float]],
        response: bool = False,  # noqa: A002 - upstream parameter name
    ) -> dict[str, list[tuple[int, float]] | None]:
        """Pure counterfactual for any held real and/or binary channels.

        Paths for every real channel if the channels in ``hold`` are held at
        constant values (scalar) or step-by-step future trajectories (sequence,
        holding its final element past the end) from the next tick on; other
        inputs keep their current state. Returns
        ``{name: [(steps, value), ...]}`` anchored at step 0. Nothing is
        learned or mutated.

        - Empty ``hold`` (with ``response=False``): returns the model's own
          dynamic forecast interpolated across ``LAGS``.
        - Any held channel(s) — binary, real, mixed, or step-by-step trajectory
          (or ``response=True``): runs a pure multi-step rollout of ECHO's
          learned cross-channel dynamics (:mod:`echo.fusion`)."""
        b = self.base
        if b.timestamp is None:
            raise ValueError("model has no state yet")
        d = len(b.binary)
        max_lag = int(wi.LAGS[-1])
        hold_mask = np.zeros(d, dtype=bool)
        hold_traj = np.full((max_lag, d), np.nan)
        use_rollout = bool(response)
        for k, raw_val in hold.items():
            if k not in b.registry:
                raise KeyError(k)
            j = b.registry[k]
            use_rollout = True
            if isinstance(raw_val, Sequence) and not isinstance(raw_val, (str, bytes)):
                if len(raw_val) == 0:
                    raise ValueError("hold sequence must be non-empty")
                hold_mask[j] = True
                n_seq = len(raw_val)
                for step_i in range(max_lag):
                    elem = float(raw_val[step_i] if step_i < n_seq else raw_val[-1])
                    if not np.isfinite(elem):
                        raise ValueError("hold values must be finite")
                    if b.binary[j] and elem not in (0.0, 1.0):
                        raise ValueError("hold values must be 0/1 on binary channels")
                    hold_traj[step_i, j] = elem
            else:
                v = float(raw_val)
                if not np.isfinite(v):
                    raise ValueError("hold values must be finite")
                if b.binary[j] and v not in (0.0, 1.0):
                    raise ValueError("hold values must be 0/1 on binary channels")
                hold_mask[j] = True
                hold_traj[:, j] = v

        if use_rollout:
            out = np.empty((d, len(wi.LAGS)))
            rollout_impl = (
                _acceleration.fusion_rollout if self.backend == "numba" else fs.rollout_from
            )
            rollout_impl(
                self.fusion,
                b.count - 1,
                b.binary,
                b.state.last,
                b.state.first,
                b.state.scale,
                b.state.low,
                b.state.high,
                hold_mask,
                hold_traj,
                wi.LAGS,
                out,
            )
            paths: dict[str, list[tuple[int, float]] | None] = {}
            for k, j in b.registry.items():
                if b.binary[j] or (not np.isfinite(b.state.last[j]) and not hold_mask[j]):
                    paths[k] = None
                    continue
                anchor = (
                    self._fused_anchor(j)
                    if np.isfinite(b.state.last[j])
                    else float(hold_traj[0, j])
                )
                paths[k] = [(0, anchor)] + [
                    (int(wi.LAGS[i]), float(out[j, i])) for i in range(len(wi.LAGS))
                ]
            return paths

        # Empty hold with response=False: interpolate model's own dynamic forecast.
        hs = b.horizons
        last = b.state.last
        current = self.extra.current
        paths = {}
        for k, j in b.registry.items():
            if not np.isfinite(last[j]) or b.binary[j]:
                paths[k] = None
                continue
            anchor = self._fused_anchor(j)
            shift = anchor - float(last[j])
            pts: list[tuple[int, float]] = [(0, anchor)]
            for lag_v in wi.LAGS:
                lag_k = int(lag_v)
                dynamic = float(last[j])
                if lag_k >= int(hs[-1]):
                    dynamic = float(current[1, len(hs) - 1, j])
                else:
                    lo = 0.0
                    value_lo = float(last[j])
                    for h in range(len(hs)):
                        if lag_k <= int(hs[h]):
                            dynamic = value_lo + (float(current[1, h, j]) - value_lo) * (
                                lag_k - lo
                            ) / (int(hs[h]) - lo)
                            break
                        lo = float(hs[h])
                        value_lo = float(current[1, h, j])
                val = dynamic if np.isfinite(dynamic) else float(last[j])
                pts.append((lag_k, val + shift))
            paths[k] = pts
        return paths

    def time_to(
        self,
        hold: Mapping[str, int | float | Sequence[int | float]],
        name: str,
        level: float,
        direction: str = "below",
        response: bool = False,  # noqa: A002 - upstream parameter name
    ) -> float:
        """Minutes until ``name`` first reaches ``level`` on the held-input
        path, or ``inf`` if it does not inside the response horizon
        (``LAGS[-1]`` minutes). 0 if already there."""
        if direction not in ("above", "below") or not np.isfinite(level):
            raise ValueError("invalid query")
        path = self.predict_from(hold, response).get(name)
        if path is None or any(not np.isfinite(v) for _, v in path):
            return float("inf")
        return wi.first_passage(
            np.array([t for t, _ in path], dtype=float),
            np.array([v for _, v in path]),
            float(level),
            direction,
        )

    def retire(self, name: str) -> None:
        """Unregister ``name``; clears that channel's coupled, gate, and
        response state (both target rows and cross-channel feature columns so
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
        # Clear retired channel in optional legacy whatif head if allocated
        if self.resp is not None:
            fresh_response = wi.allocate_state(d, len(wi.LAGS), 0.1)
            self.resp.weights[j] = fresh_response.weights[j]
            self.resp.precision[j] = fresh_response.precision[j]
            self.resp.counts[j] = fresh_response.counts[j]
            self.resp.held_levels[:, j] = 0.0
            for m in range(1 + wi.NS):
                col = wi.INPUT_OFFSET + m * d + j
                self.resp.weights[:, :, col] = 0.0
                self.resp.precision[:, :, col, :] = 0.0
                self.resp.precision[:, :, :, col] = 0.0
                self.resp.precision[:, :, col, col] = 10.0
        fs.retire_slot(self.fusion, j)

    @property
    def state_bytes(self) -> int:
        """Total bytes of held state (base ensemble + coupled + fusion, plus
        optional legacy response head when ``adjust_labels=True``)."""
        extras = sum(x.nbytes for x in state_arrays(self.extra).values())
        responses = (
            sum(x.nbytes for x in wi.state_arrays(self.resp).values())
            if self.resp is not None
            else 0
        )
        fusions = sum(x.nbytes for x in fs.state_arrays(self.fusion).values())
        return int(self.base.state_bytes + extras + responses + fusions)

    # ---- checkpoints --------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Write an ``echo.coupled`` format-version-3 checkpoint (compressed
        npz: metadata JSON plus ``ens_``/``cpl_``/``fus_`` arrays, and
        ``rsp_`` when ``adjust_labels=True``)."""
        b = self.base
        meta: dict[str, Any] = dict(
            format="echo.coupled",
            format_version=3,
            adjust_labels=self.adjust_labels,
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
        if self.resp is not None:
            arrays.update(
                {f"rsp_{RESP_LEGACY_KEYS[k]}": v for k, v in wi.state_arrays(self.resp).items()}
            )
        arrays.update(
            {f"fus_{fs.CHECKPOINT_KEYS[k]}": v for k, v in fs.state_arrays(self.fusion).items()}
        )
        payload: dict[str, Any] = {"metadata": np.array(json.dumps(meta)), "binary": b.binary}
        payload.update(arrays)
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("wb") as f:
            np.savez_compressed(f, **payload)

    @classmethod
    def load(cls, path: str | Path, backend: str = "auto") -> CoupledForecaster:
        """Load a checkpoint written by :meth:`save` (v3), or a legacy
        ``echo.coupled`` v1-v2 / ``coupled4g`` v6-v8 checkpoint."""
        with np.load(path, allow_pickle=False) as z:
            meta = cast(dict[str, Any], json.loads(str(z["metadata"])))
            tag = meta.get("format")
            version = meta.get("format_version")
            is_v3 = tag == "echo.coupled" and version == 3
            is_v2 = tag == "echo.coupled" and version == 2
            is_v1 = tag == "echo.coupled" and version == 1
            is_lab = tag == "coupled4g" and version in (6, 7, 8)
            is_modern = is_v3 or is_v2
            if is_v3 or is_v2 or is_v1:
                prefix = ("ens_", "cpl_", "rsp_")
            elif is_lab:
                prefix = ("b_", "e_", "r_")
            else:
                raise ValueError("explicit migration required")
            config = dict(cast(dict[str, Any], meta["config"]))
            m = cls(
                capacity=int(config["capacity"]),
                budget=float(meta["budget"]),
                lam=float(meta.get("lam", 0.0)),
                fast_decay=float(meta.get("fast_decay", 0.0)),
                gate_alpha=float(meta.get("gate_alpha", 0.0)),
                adjust_labels=bool(meta.get("adjust_labels", False)),
                backend=backend,
                horizons=cast(Sequence[int], config["horizons"]),
                width=int(config["width"]),
                stride=int(config["stride"]),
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
            if m.resp is not None:
                if is_modern:
                    m.resp = _rebuild_group(
                        z,
                        prefix[2],
                        wi.STATE_FIELDS,
                        wi.state_arrays(m.resp),
                        RESP_LEGACY_KEYS,
                        wi.WhatIfState,
                    )
                elif not is_lab or (isinstance(version, int) and version >= 8):
                    # Legacy v1 / coupled4g v8 what-if head had 4+4*d features (no 6 context
                    # scalars): carry over held-level ring/counts, embedding legacy W/P.
                    m.resp = _rebuild_legacy_whatif(z, prefix[2], wi.state_arrays(m.resp))
            if is_v3:
                m.fusion = _rebuild_group(
                    z,
                    "fus_",
                    fs.STATE_FIELDS,
                    fs.state_arrays(m.fusion),
                    fs.CHECKPOINT_KEYS,
                    fs.FusionState,
                    optional_fields=fs.OPTIONAL_V3_FIELDS,
                )
            else:
                fs.seed_from_base(m.fusion, base_state.last, base_state.last_time)
            b.adopt_checkpoint(
                config=config,
                binary=np.asarray(z["binary"]).copy().astype(bool),
                state=base_state,
                registry=dict(cast(dict[str, int], meta["registry"])),
                generations=dict(cast(dict[str, int], meta["generations"])),
                next_generation=int(meta["next_generation"]),
                timestamp=meta["timestamp"],
                count=int(meta["count"]),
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


def _rebuild_legacy_whatif(
    z: NpzFile,
    prefix: str,
    references: Mapping[str, npt.NDArray[Any]],
) -> wi.WhatIfState:
    """Migrate a legacy v1 / ``coupled4g`` v8 what-if head (``4 + 4*d`` features)
    into the v2 layout (``10 + 4*d`` features)."""
    d = references["counts"].shape[0]
    old_f = (1 + wi.NS) * (1 + d)
    rebuilt: dict[str, npt.NDArray[Any]] = {}
    for name in wi.STATE_FIELDS:
        ref = references[name]
        key = f"{prefix}{RESP_LEGACY_KEYS[name]}"
        if key not in z.files:
            rebuilt[name] = ref.copy()
            continue
        a = np.asarray(z[key]).copy()
        if name == "weights" and a.shape[-1] == old_f:
            out = ref.copy()
            out[..., : 1 + wi.NS] = a[..., : 1 + wi.NS]
            out[..., wi.INPUT_OFFSET :] = a[..., 1 + wi.NS :]
            a = out
        elif name == "precision" and a.shape[-2:] == (old_f, old_f):
            out = ref.copy()
            s0 = 1 + wi.NS
            off = wi.INPUT_OFFSET
            out[..., :s0, :s0] = a[..., :s0, :s0]
            out[..., :s0, off:] = a[..., :s0, s0:]
            out[..., off:, :s0] = a[..., s0:, :s0]
            out[..., off:, off:] = a[..., s0:, s0:]
            a = out
        if a.shape != ref.shape or a.dtype != ref.dtype:
            raise ValueError(f"invalid tensor {name}")
        rebuilt[name] = a
    return wi.WhatIfState(**rebuilt)
