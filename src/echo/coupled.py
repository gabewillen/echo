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
smaller moves across the target and its peers.

What-if queries (``predict_from`` and ``time_to``) simulate held channels or
trajectories against the trained :mod:`echo.fusion` dynamics. Cursors own
their schedules and simulated history. These queries leave the model unchanged.

The pooled context is ``NPOOL + 2 * capacity`` wide, so its length always
follows the slot capacity; legacy v1 / ``coupled4g`` checkpoints load cleanly
by embedding their narrower tensors into the leading slots.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, NamedTuple, cast, overload

import numpy as np
import numpy.typing as npt
from numpy.lib.npyio import NpzFile

from echo import _checkpoint as checkpoint
from echo import _telemetry as telemetry
from echo import control as ctrl
from echo import fusion as fs
from echo._fusion_config import (
    BIN_LAG_HI,
    BLEND_LOGIT_LIMIT,
    BLEND_RISK_FRACTION,
    BLEND_SCALE_FRACTION,
    BLEND_TEMPERATURE_FLOOR,
    CONTROL_SWITCH_FLOOR,
    CONTROL_SWITCH_FRACTION,
    CPL_PREC_INIT,
    DIST_ACTIVE,
    DIST_GATE_LO,
    EQ_LIN_CAP,
    EQ_STRIDE,
    FULL_GAIN_INDEX,
    MAX_TRAIN_DT,
    NO_SCALE_REJECTION_FLOOR,
    NO_SCALE_REJECTION_GAIN,
    NO_SCALE_THRESHOLD,
    RAMP_CLIP_GAIN,
    RAMP_STEP_GAIN,
    REFERENCE_MAD_GAIN,
    REFERENCE_SCALE_FRACTION,
    REJECTION_DATA_GAIN,
    REJECTION_MAD_GAIN,
    REJECTION_REFERENCE_GAIN,
    REJECTION_SPEED_GAIN,
    RING_SPAN,
    SHADOW_HORIZON,
    SHADOW_LONG_HORIZON,
    SHADOW_WARM,
    SHRINK_GRID,
    VEL_LAG,
    WARM_LABELS,
)
from echo._fusion_config import (
    NPOOL as NPOOL,
)
from echo._numeric import (
    F64_MAX,
    F64_TINY,
    ISSUED_ARMS,
    PRECISION_CAP,
    WEIGHT_LIMIT,
    checked_bool,
    checked_choice,
    checked_horizon,
    checked_real,
    checked_threshold,
    dot,
    equilibrium_support,
    exponential_tail,
    knot_interp,
    linear_value,
    midpoint,
    normalized_delta,
    observation_scale,
    physical_value,
    require_mapping,
    rls_quad,
    rls_update_precision,
    sample_median,
    scaled_delta,
    segment_value,
    unscale_forecast,
)
from echo._observations import ObservationGuard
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
    can_drive,
    checked_registration,
    default_roles_for_binary,
    extrapolate_prediction,
    fast_horizon_index,
    rebuild_ensemble_state,
    refresh_periods,
    scale_decay,
    validate_timestamp,
)
from echo.ensemble import checkpoint_key as base_checkpoint_key
from echo.ensemble import state_arrays as base_state_arrays
from echo.ensemble import step as ensemble_step

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]

_FEATURE_LIMIT = 3.0 * math.asinh(F64_MAX)
"""The largest encoded feature is a real control with a threefold asinh gain."""

_MIN_SEED_REPORTS = 7
"""Even a stable state or exogenous signal must complete startup quarantine."""
_MAX_SINK_SEED = 1e12
_MIN_ADMISSION_RADIUS = 1e-9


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
    "forecast_ring",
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
    "forecast_ring": 2,
}


class _HistoryStarts(NamedTuple):
    """First tick retained for each history after retirement or archive migration."""

    context: int = 0
    blend: int = 0
    forecast: int = 0
    ewma: int = 0


@dataclass(frozen=True, slots=True)
class ForecastError:
    """Per-channel forecast residual and rolling normal uncertainty at a horizon.

    Present values are finite; uncertainty is nonnegative. Residual and z-score
    are either both present or both absent.

    - ``residual``: signed ``actual_now - forecast_issued_delta_t_ago`` (``None``
      when the channel is silent on the latest tick or no forecast from
      ``delta_t`` ago matured).
    - ``uncertainty``: ECHO's online rolling MAE for this channel at ``delta_t``
      (available even while the channel is silent; ``0.0`` when live at
      ``delta_t == 0``).
    - ``z_score``: normalized residual, using the larger of uncertainty,
      an internal model-scale floor, and 1e-9. The result is finite and has
      the residual's sign. The model scale is not stored in this record, so
      direct construction validates the possible range rather than an exact ratio.
      It is ``None`` when ``residual`` is ``None``.
    """

    residual: float | None
    uncertainty: float
    z_score: float | None

    def __post_init__(self) -> None:
        uncertainty = checked_real(value=self.uncertainty, field="uncertainty", allow_bool=False)
        if not math.isfinite(uncertainty) or uncertainty < 0:
            raise ValueError("uncertainty must be finite and nonnegative")
        if (self.residual is None) != (self.z_score is None):
            raise ValueError("residual and z_score must be present together")
        for field in ("residual", "z_score"):
            value = getattr(self, field)
            if value is not None:
                number = checked_real(value=value, field=field, allow_bool=False)
                if not math.isfinite(number):
                    raise ValueError(f"{field} must be finite")
                object.__setattr__(self, field, number)
        object.__setattr__(self, "uncertainty", uncertainty)
        if self.residual is not None and self.z_score is not None:
            residual = self.residual
            score = self.z_score
            if (residual > 0 and score < 0) or (residual < 0 and score > 0):
                raise ValueError("z_score must have the residual's sign")
            lower = abs(residual) / F64_MAX
            upper = abs(
                normalized_delta(value=residual, reference=0.0, scale=max(uncertainty, 1e-9))
            )
            magnitude = abs(score)
            if magnitude < math.nextafter(lower, 0.0) or magnitude > math.nextafter(
                upper, math.inf
            ):
                raise ValueError("z_score is inconsistent with residual and uncertainty")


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
    precision: FloatArray  # (H, F, F) shared per-horizon RLS precision (init CPL_PREC_INIT)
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
    gate_mae: FloatArray  # (H, d, gains) fast EWMA MAE across SHRINK_GRID
    gate_count: IntArray  # (H, d) int64 matured gate labels
    gate_clock: FloatArray  # (H, d) minute of the last matured gate label
    blended_ring: FloatArray  # (B, H, d) pre-gate blended predictions
    pending_buffer: FloatArray  # (d, 5) consecutive coherent out-of-envelope readings
    pending_count: IntArray  # (d,) int64 streak length in pending_buffer
    ewma_fast: FloatArray  # (d,) fast cadence-adaptive EWMA for multi-scale momentum
    ewma_slow: FloatArray  # (d,) slow cadence-adaptive EWMA for multi-scale momentum
    forecast_ring: FloatArray  # (B, H + 1, d) fused anchor followed by public coupled knots


def allocate_state(d: int, H: int, B: int) -> CoupledState:
    """Allocate a fresh coupled state for ``d`` channels, ``H`` horizons and a
    ``B``-minute issued-prediction ring."""
    F = n_context(d)
    precision = np.zeros((H, F, F))
    for h in range(H):
        np.fill_diagonal(precision[h], CPL_PREC_INIT)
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
        gate_mae=np.zeros((H, d, len(SHRINK_GRID))),
        gate_count=np.zeros((H, d), dtype=np.int64),
        gate_clock=np.zeros((H, d)),
        blended_ring=np.full((B, H, d), np.nan),
        pending_buffer=np.full((d, 5), np.nan),
        pending_count=np.zeros(d, dtype=np.int64),
        ewma_fast=np.full(d, np.nan),
        ewma_slow=np.full(d, np.nan),
        forecast_ring=np.full((B, H + 1, d), np.nan),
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
    new = allocate_state(d=new_d, H=state.risk.shape[0], B=state.stamps.shape[0])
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
    """Softmin shrinkage weight over :data:`SHRINK_GRID` (temperature 0.08 * best).

    Returns ``1.0`` directly whenever unshrunk ``g=1.0`` (or ``1.15``) is
    already optimal within 1%, preventing the asymmetric grid below 1.0 from
    artificially shrinking a winning forecast toward persistence."""
    best = float(profile[0])
    for gi in range(1, len(SHRINK_GRID)):
        val = float(profile[gi])
        if val < best:
            best = val
    if float(profile[FULL_GAIN_INDEX]) <= 1.01 * best or float(profile[-1]) <= 1.001 * best:
        return 1.0
    temp = max(0.08 * best, 0.001 * scale_j, 1e-10)
    num = 0.0
    den = 0.0
    for gi in range(len(SHRINK_GRID)):
        w = float(np.exp(max(-50.0, -(float(profile[gi]) - best) / temp)))
        num += w * float(SHRINK_GRID[gi])
        den += w
    return num / den


class _Seed(NamedTuple):
    first: float
    scale: float
    trusted: tuple[float, ...]


def _admitted_seed(*, reports: FloatArray, full: bool) -> _Seed | None:
    """Use the same ordered inliers for admission and checkpoint verification."""
    if len(reports) < _MIN_SEED_REPORTS:
        return None
    location = sample_median(values=reports)
    mad = sample_median(values=reports, center=location)
    scale = observation_scale(value=location)
    tolerance = max(6.0 * mad, 1e-6 * max(1.0, abs(location)))
    trusted = tuple(float(v) for v in reports if abs(float(v) - location) <= tolerance)
    last = float(reports[-1])
    if not full and (
        len(trusted) != len(reports)
        or mad > 0.25 * scale
        or abs(last - location) > max(6.0 * mad, 0.25 * scale)
    ):
        return None
    return _Seed(
        first=location if full else last,
        scale=min(F64_MAX, max(scale, REFERENCE_MAD_GAIN * mad)),
        trusted=trusted,
    )


def _admission_limits(
    *, location: float, deviation: float, scale: float, speed: float, span: float
) -> tuple[float, float]:
    """Admission radius and extreme-rejection cap at the current trusted window."""
    radius = max(12.0 * deviation, 4.0 * scale, 8.0 * speed, _MIN_ADMISSION_RADIUS)
    data_scale = max(span, 2.0 * deviation, abs(location), 2.0 * speed)
    if data_scale <= NO_SCALE_THRESHOLD:
        return radius, max(NO_SCALE_REJECTION_GAIN * scale, NO_SCALE_REJECTION_FLOOR)
    return radius, max(
        REJECTION_DATA_GAIN * data_scale,
        REJECTION_REFERENCE_GAIN * scale,
        REJECTION_MAD_GAIN * deviation,
        REJECTION_SPEED_GAIN * speed,
    )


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
    input_mask: BoolArray | None = None,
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
    without lagging quiet, quantized, or fast-ramping channels.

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
        v = float(raw[j])
        rj = int(eff_roles[j])
        if binary[j]:
            if np.isfinite(v) and (v == 0.0 or v == 1.0) and fusion is not None and t >= 0:
                max_lag = BIN_LAG_HI if rj == ROLE_CONTROL else 2
                for lag in range(1, max_lag + 1):
                    at = t - lag
                    if at >= 0:
                        sl = at % RING_SPAN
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
                        span_c = max(
                            (float(base.high[j]) - float(base.low[j])), float(base.scale[j])
                        )
                    elif base.scale[j] > 0.0:
                        span_c = float(base.scale[j])
                thresh = max(CONTROL_SWITCH_FLOOR, CONTROL_SWITCH_FRACTION * span_c)
                for lag in range(1, BIN_LAG_HI + 1):
                    at = t - lag
                    if at >= 0:
                        sl = at % RING_SPAN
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
            loc = sample_median(values=window)
            mad63 = sample_median(values=window, center=loc)
            ref_scale = float(state.reference_scale[j])
            spd_phys = (
                min(F64_MAX, float(fusion.step_speed[j]) * float(base.scale[j]))
                if (
                    fusion is not None
                    and base is not None
                    and fusion.step_speed[j] > 0.0
                    and base.scale[j] > 0.0
                )
                else 0.0
            )
            obs_span = (
                (float(base.high[j]) - float(base.low[j]))
                if (base is not None and np.isfinite(base.low[j]) and np.isfinite(base.high[j]))
                else 0.0
            )
            radius, absurd_cap = _admission_limits(
                location=loc, deviation=mad63, scale=ref_scale, speed=spd_phys, span=obs_span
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

    for j in range(d):
        v = float(raw[j])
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
                if abs(v) > _MAX_SINK_SEED:
                    state.rejected_extreme[j] += 1
                    state.clipped[j] += 1
                    continue
                state.seed_buffer[j, 0] = v
                state.seed_count[j] = 21
                state.reference_scale[j] = observation_scale(value=v)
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
            new_ref = min(
                F64_MAX,
                max(ref_scale, REFERENCE_SCALE_FRACTION * abs(v), REFERENCE_MAD_GAIN * mad63),
            )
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
            seed = _admitted_seed(
                reports=state.seed_buffer[j, :sc], full=sc == state.seed_buffer.shape[1]
            )
            if seed is None:
                state.quarantined[j] += 1
                continue
            state.reference_scale[j] = seed.scale
            for value in seed.trusted:
                slot = int(state.trusted_count[j]) % state.trusted_buffer.shape[1]
                state.trusted_buffer[j, slot] = value
                state.trusted_count[j] += 1
            state.seed_count[j] = state.seed_buffer.shape[1]
            state.buffer[j, :] = seed.first
            out[j] = seed.first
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
                and can_drive(src_role=int(eff_roles[k]), dst_role=rj)
                and (input_mask is None or bool(input_mask[j, k]))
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
            and int(fusion.eq_labels[j]) >= WARM_LABELS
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
                    if (
                        k == j
                        or binary[k]
                        or rk == ROLE_CONTROL
                        or not can_drive(src_role=rk, dst_role=rj)
                        or (input_mask is not None and not bool(input_mask[j, k]))
                    ):
                        continue
                    if not (np.isfinite(base.first[k]) and float(base.scale[k]) > 0.0):
                        continue
                    lv = float(raw[k]) if clean_in[k] else float(fusion.xhat[k])
                    if clean_in[k]:
                        n_clean += 1
                    if np.isfinite(lv):
                        ze = (
                            normalized_delta(
                                value=lv, reference=float(base.first[k]), scale=float(base.scale[k])
                            )
                            / 3.0
                        )
                        phi_e[1 + k] = max(-EQ_LIN_CAP, min(EQ_LIN_CAP, ze))
                if n_clean >= 1:
                    score = float(dot(weights=fusion.eq_weights[j], features=phi_e))
                    se = max(-EQ_LIN_CAP, min(EQ_LIN_CAP, score))
                    z_eq = physical_value(
                        reference=float(base.first[j]), scale=float(base.scale[j]), offset=se * 3.0
                    )
                    eq_strong, eq_mod = equilibrium_support(
                        value=v,
                        location=loc,
                        equilibrium=z_eq,
                        skill=eq_skill,
                        radius=radius,
                        scale=float(base.scale[j]),
                        error=float(fusion.eq_err[j]),
                    )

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
                same_side = (v > loc and p0 > loc) or (v < loc and p0 < loc)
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
            p_med = sample_median(values=p_win)
            p_mad = sample_median(values=p_win, center=p_med)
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
            state.reference_scale[j] = max(
                ref_scale,
                REFERENCE_SCALE_FRACTION * abs(p_med),
                abs(scaled_delta(value=p_med, reference=loc, factor=0.1)),
            )
            state.pending_count[j] = 0
            out[j] = v
            continue

        state.pending_count[j] = 0
        new_ref = min(
            F64_MAX, max(ref_scale, REFERENCE_SCALE_FRACTION * abs(v), REFERENCE_MAD_GAIN * mad63)
        )
        if new_ref > ref_scale:
            ref_scale = new_ref
            state.reference_scale[j] = ref_scale
        tc = int(state.trusted_count[j])
        slot = tc % 7
        state.buffer[j, slot] = v
        med = sample_median(values=state.buffer[j])
        mad = sample_median(values=state.buffer[j], center=med)
        r_clip = max(6.0 * mad, 3.0 * mad63, 0.15 * ref_scale, 4.0 * spd_phys)
        ramp_ok = False
        if abs(v - med) > r_clip and corroborated and age <= 2 and tc >= 2:
            prev1 = float(state.trusted_buffer[j, (tc - 1) % 63])
            prev2 = float(state.trusted_buffer[j, (tc - 2) % 63])
            if np.isfinite(prev1) and np.isfinite(prev2):
                step1 = v - prev1
                step0 = prev1 - prev2
                if (
                    ((step1 > 0.0 and step0 > 0.0) or (step1 < 0.0 and step0 < 0.0))
                    and abs(step0) > 0.5 * r_clip
                    and abs(step1) <= max(RAMP_STEP_GAIN * abs(step0), RAMP_CLIP_GAIN * r_clip)
                ) or (
                    ((prev1 > med and v > med) or (prev1 < med and v < med))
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
                scaled_delta(value=high_b[j], reference=low_b[j], factor=0.15)
                if (np.isfinite(low_b[j]) and np.isfinite(high_b[j]))
                else 0.0
            )
            eff_scales[j] = max(scale[j], sp_j)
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
            x[0] = np.arcsinh(normalized_delta(value=last[j], reference=first[j], scale=es)) / 3.0
        for k in range(6):
            at = t - lags[k]
            v = last[j]
            ring = at % span
            if at >= 0 and stamps[ring] == at and np.isfinite(history[ring, j]):
                v = history[ring, j]
            if binary[j]:
                x[k + 1] = np.tanh((last[j] - v) / es)
            else:
                x[k + 1] = np.arcsinh(normalized_delta(value=last[j], reference=v, scale=es)) / 3.0
        for k in range(len(x)):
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
            level = float(
                np.arcsinh(normalized_delta(value=last[j], reference=first[j], scale=es)) / 3.0
            )
            lhi = max(lhi, level)
            llo = min(llo, level)
            lsum += level
            at = t - int(period[j])
            ring = at % span
            v = last[j]
            if at >= 0 and stamps[ring] == at and np.isfinite(history[ring, j]):
                v = history[ring, j]
            deviation = float(
                np.arcsinh(normalized_delta(value=last[j], reference=v, scale=es)) / 3.0
            )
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
                ans[NPOOL + j] = (
                    np.arcsinh(
                        normalized_delta(value=last[j], reference=first[j], scale=eff_scales[j])
                    )
                    / 3.0
                )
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
            fast_m = float(
                np.arcsinh(normalized_delta(value=last[j], reference=state.ewma_fast[j], scale=es))
            )
            slow_m = float(
                np.arcsinh(normalized_delta(value=last[j], reference=state.ewma_slow[j], scale=es))
            )
            ans[NPOOL + d + j] = 0.5 * fast_m + 0.5 * slow_m
        else:
            at = t - 15
            v = last[j]
            if at >= 0:
                r = at % span
                if stamps[r] == at and np.isfinite(history[r, j]):
                    v = history[r, j]
            ans[NPOOL + d + j] = np.arcsinh(
                normalized_delta(value=last[j], reference=v, scale=eff_scales[j])
            )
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
    input_mask: BoolArray | None = None,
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
        raw=raw,
        binary=binary,
        state=state,
        t=t,
        last_time=fusion.last_time if fusion is not None else None,
        xhat=fusion.xhat if fusion is not None else None,
        base=base,
        fusion=fusion,
        roles=eff_roles,
        input_mask=input_mask,
    )
    adj = np.zeros((len(hs), d))
    eff_lw: FloatArray | None = None
    if learn_weights is not None or (
        fusion is not None and bool(np.any(fusion.dist_prob > DIST_GATE_LO))
    ):
        lw_buf = np.ones(d, dtype=np.float64) if learn_weights is None else learn_weights.copy()
        if fusion is not None:
            for j in range(d):
                lw_buf[j] *= fs.disturbance_learning_weight(p=float(fusion.dist_prob[j]))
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
        q_phys = 0.0
        den = 1.0
        proj_sink: FloatArray | None = None
        den_sink = 1.0
        den_exo = -1.0
        forget_sum = 0.0
        n_upd = 0
        for j in range(d):
            base_value = float(state.bases[ring, h, j])
            bound = float(state.bounds[ring, j])
            if not np.isfinite(safe[j]) or not np.isfinite(base_value) or bound <= 0:
                continue
            lw_j = 1.0 if eff_lw is None else float(eff_lw[j])
            if not (lw_j > 0.0):  # 0 or nan: frozen
                continue
            orig_age = base.ages[origin % span, j]
            if not np.isfinite(orig_age) or orig_age > max_stale:
                continue
            y = float(safe[j]) - float(adj[h, j])
            pj = int(base.period[j])
            h_val = float(hs[h])
            g_decay_j = max(
                scale_decay(period=pj, base_val=g_decay_base, floor_val=24.0), 6.0 * h_val
            )
            decay_j = max(scale_decay(period=pj, base_val=decay, floor_val=24.0), 4.0 * h_val)
            half_j = max(scale_decay(period=pj, base_val=half, floor_val=480.0), 16.0 * h_val)
            forget_half_j = float(np.exp(-np.log(2.0) / half_j))
            if gate_alpha > 0.0:
                predicted = state.blended_ring[ring, h, j]
                anchor_then = state.anchor_ring[ring, j]
                if np.isfinite(predicted) and np.isfinite(anchor_then):
                    dt_g = min(60.0, max(1.0, t - float(state.gate_clock[h, j])))
                    ga = 1.0 - float(np.exp(-dt_g / g_decay_j))
                    if lw_j < 1.0:
                        ga *= lw_j
                    for gi in range(len(SHRINK_GRID)):
                        estimate = linear_value(
                            start=anchor_then, end=predicted, fraction=float(SHRINK_GRID[gi])
                        )
                        loss = min(F64_MAX, abs(y - estimate))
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
            sample = np.array(
                [
                    min(F64_MAX, abs(y - base_value)),
                    min(F64_MAX, abs(y - float(state.issued[ring, h, j]))),
                ]
            )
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
                    den_exo = 1.0 + CPL_PREC_INIT * dot(weights=x_exo, features=x_exo)
                error = normalized_delta(value=y, reference=base_value, scale=bound) - dot(
                    weights=state.weights[h, j], features=x_exo
                )
                error = max(-1.0, min(1.0, error))
                step_s = CPL_PREC_INIT * (error / den_exo)
                if lw_j < 1.0:
                    step_s *= lw_j
                state.weights[h, j] += x_exo * step_s
                _shrink_weights(state.weights[h, j])
                state.labels[h, j] += 1
            elif rj == ROLE_SINK:
                if proj_sink is None:
                    if projection is None:
                        projection, q_phys = rls_quad(precision=state.precision[h], features=x_phys)
                        den = max(1.0 + q_phys, 1e-12)
                    proj_sink = projection.copy()
                    den_sink = den
                    for k in range(d):
                        if int(eff_roles[k]) == ROLE_SINK:
                            for col in (NPOOL + k, NPOOL + d + k):
                                xc = float(x_ctx[col])
                                proj_sink[col] = CPL_PREC_INIT * xc
                                den_sink += CPL_PREC_INIT * xc * xc
                error = normalized_delta(value=y, reference=base_value, scale=bound) - dot(
                    weights=state.weights[h, j], features=x_ctx
                )
                error = max(-1.0, min(1.0, error))
                step_s = error / den_sink
                if lw_j < 1.0:
                    step_s *= lw_j
                state.weights[h, j] += proj_sink * step_s
                _shrink_weights(state.weights[h, j])
                state.labels[h, j] += 1
            else:
                if projection is None:
                    projection, q_phys = rls_quad(precision=state.precision[h], features=x_phys)
                    den = max(1.0 + q_phys, 1e-12)
                error = normalized_delta(value=y, reference=base_value, scale=bound) - dot(
                    weights=state.weights[h, j], features=x_phys
                )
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
            rls_update_precision(
                precision=state.precision[h],
                projection=projection,
                q=q_phys,
                forget=forget_sum / n_upd,
            )
    ensemble_step(
        raw=safe,
        t=t,
        binary=binary,
        hs=hs,
        width=width,
        stride=stride,
        lr=lr,
        half_life=half,
        risk_decay=decay,
        gate=False,
        fourier=fourier,
        s=base,
        adj=adj,
        lam=lam,
        fast_decay=fast_decay,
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
                state.ewma_fast[j] = linear_value(start=state.ewma_fast[j], end=v_l, fraction=af)
                state.ewma_slow[j] = linear_value(start=state.ewma_slow[j], end=v_l, fraction=as_)
    x = pool(t=t, base=base, binary=binary, state=state, roles=eff_roles)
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

    # Peer-wide median shrinkage consensus across active ROLE_STATE channels
    fast_idx = fast_horizon_index(hs)
    g_peers = np.ones(len(hs))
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
                g_peers[h] = float(np.median(vals[:cnt_g]))

    for j in range(d):
        if binary[j]:
            bound = min(F64_MAX, budget * float(base.scale[j]))
        else:
            scaled_span = (
                scaled_delta(value=base.high[j], reference=base.low[j], factor=0.12)
                if (np.isfinite(base.low[j]) and np.isfinite(base.high[j]))
                else 0.0
            )
            bound = min(F64_MAX, budget * max(float(base.scale[j]), scaled_span))
        state.bounds[ring, j] = bound
        rj = int(eff_roles[j])
        if rj == ROLE_EXOGENOUS:
            assert x_exo_now is not None
            x_j = x_exo_now
        elif rj == ROLE_SINK:
            x_j = x
        else:
            x_j = x_phys_now
        codes = base.issued_scale[t % len(base.issued_scale), :, j]
        for h in range(len(hs)):
            candidate = unscale_forecast(
                value=float(base.current[ISSUED_ARMS, h, j]), code=int(codes[h]), arm=ISSUED_ARMS
            )
            state.bases[ring, h, j] = candidate
            if not np.isfinite(candidate):
                continue
            correction = max(-1.0, min(1.0, dot(weights=state.weights[h, j], features=x_j)))
            coupled_prediction = physical_value(reference=candidate, scale=bound, offset=correction)
            if binary[j]:
                coupled_prediction = max(0.0, min(1.0, coupled_prediction))
            state.issued[ring, h, j] = coupled_prediction
            blend = 0.0
            if state.counts[h, j] > 0:
                r0 = float(state.risk[h, j, 0])
                r1 = float(state.risk[h, j, 1])
                temp = max(
                    BLEND_RISK_FRACTION * r0,
                    BLEND_SCALE_FRACTION * float(base.scale[j]),
                    BLEND_TEMPERATURE_FLOOR,
                )
                v = max(-BLEND_LOGIT_LIMIT, min(BLEND_LOGIT_LIMIT, (r0 - r1) / temp))
                blend = 1.0 / (1.0 + float(np.exp(-v)))
            state.current[0, h, j] = candidate
            blended = linear_value(start=candidate, end=coupled_prediction, fraction=blend)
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
                            _softmin_grid(
                                profile=state.gate_mae[fast_idx, j], scale_j=float(base.scale[j])
                            ),
                        )
                        if g_f < 0.55 and g_f < g:
                            g = g_f
                else:
                    gh = float(g_peers[h])
                    g = (0.5 * g_own + 0.5 * gh) if gh < 0.65 else g_own
                    if (
                        int(hs[fast_idx]) < int(base.period[j]) // 2
                        and state.gate_count[fast_idx, j] > 0
                    ):
                        g_f = 0.5 * min(
                            1.0,
                            _softmin_grid(
                                profile=state.gate_mae[fast_idx, j], scale_j=float(base.scale[j])
                            ),
                        ) + 0.5 * float(g_peers[fast_idx])
                        if g_f < 0.55 and g_f < g:
                            g = g_f
                blended = linear_value(start=base.last[j], end=blended, fraction=g)
            state.current[1, h, j] = blended
    if fusion is not None:
        fs.step(
            safe=safe,
            t=t,
            binary=binary,
            first=base.first,
            scale=base.scale,
            low=base.low,
            high=base.high,
            s=fusion,
            roles=eff_roles,
            learn_weights=learn_weights,
            input_mask=input_mask,
        )
    return state.current


def _checked_arm(*, value: object) -> str:
    return checked_choice(
        value=value,
        choices=("base", "coupled"),
        message="unsupported arm, expected base or coupled",
        exception_type=KeyError,
    )


def _checked_inputs(sources: Iterable[str] | None) -> frozenset[str] | None:
    """Validate optional per-target allowed source names without mutating model state."""
    if sources is None:
        return None
    if isinstance(sources, (str, bytes, bytearray)) or not isinstance(
        cast(object, sources), Iterable
    ):
        raise TypeError("sources must be an iterable of channel names or None")
    allowed: set[str] = set()
    for item in sources:
        if not isinstance(cast(object, item), str) or not item:
            raise ValueError("source channel names must be non-empty strings")
        allowed.add(str.__str__(item))
    return frozenset(allowed)


class CoupledForecaster:
    """Runtime-keyed full-output conditional map; not an autonomous dynamical flow.

    Real state and exogenous channels undergo adaptive startup quarantine.
    Predictions remain unavailable until the channel has an accepted report.

    With ``observation_guard=True``, repeated suspect readings on quantized
    state channels are treated as missing. This is opt-in because genuine
    steady values can resemble stale reports. Check ``observation_faults()``
    alongside ``disturbances()`` when enabled.

    Serialize all calls on one model, including use of borrowed rollout
    cursors. See the Python API contract in README.md for units, ownership,
    checkpoint I/O, optional metrics, limits and failure semantics.
    """

    budget: float
    lam: float
    fast_decay: float
    gate_alpha: float
    base: EnsembleForecaster
    backend: str
    extra: CoupledState
    fusion: fs.FusionState

    @telemetry.measured(operation="coupled.init")
    def __init__(
        self,
        capacity: checkpoint.IntegerSetting = 32,
        budget: checkpoint.NumberSetting = 1.0,
        lam: checkpoint.NumberSetting = 0.0,
        fast_decay: checkpoint.NumberSetting = 0.0,
        gate_alpha: checkpoint.NumberSetting = 0.1,
        backend: str = "auto",
        horizons: checkpoint.Horizons = HORIZONS,
        width: checkpoint.IntegerSetting = 48,
        stride: checkpoint.IntegerSetting = 30,
        max_capacity: checkpoint.IntegerSetting | None = None,
        *,
        observation_guard: bool | np.bool_ = False,
        guard_while_frozen: bool | np.bool_ = False,
    ) -> None:
        """Create an empty model with the dimensions of EnsembleForecaster.

        Use integer capacity and stride >= 1, width >= 25, an optional
        max_capacity >= capacity, and strictly increasing integer horizons
        in [1, 1439] samples. Budget, fast_decay and gate_alpha are finite
        nonnegative numbers. The fast risk share lam is in [0, 1].
        Zero disables the corresponding correction, risk
        mixing, fast-horizon decay override or shrinkage gate respectively.
        NumPy scalars of the corresponding types are normalized on entry.
        Invalid dimensions or tuning values raise ValueError. A nonboolean
        guard flag raises TypeError.

        With ``guard_while_frozen=True`` (when ``observation_guard=True``),
        caller-frozen channels (``learn=False`` or ``learn={ch: 0.0}``) keep
        active observation-guard screening and fault reporting instead of
        clearing their fault status, while still skipping resolution refreshes
        during the frozen window.
        """
        if not isinstance(cast(object, observation_guard), (bool, np.bool_)):
            raise TypeError("observation_guard must be a bool")
        if not isinstance(cast(object, guard_while_frozen), (bool, np.bool_)):
            raise TypeError("guard_while_frozen must be a bool")
        self.budget = checkpoint.number(value=budget, field="budget")
        self.lam = checkpoint.risk_mix(value=lam)
        self.fast_decay = checkpoint.number(value=fast_decay, field="fast_decay")
        self.gate_alpha = checkpoint.number(value=gate_alpha, field="gate_alpha")
        self.base = EnsembleForecaster(
            capacity=capacity,
            horizons=horizons,
            width=width,
            stride=stride,
            gate=False,
            backend=backend,
            max_capacity=max_capacity,
        )
        self.backend = self.base.backend
        config = self.base.config
        capacity = config["capacity"]
        self.extra = allocate_state(
            d=capacity, H=len(config["horizons"]), B=config["horizons"][-1] + 1
        )
        # cross-channel state fusion: propagates silent real channels and powers
        # input-agnostic counterfactual rollouts (predict_from / time_to)
        self.fusion = fs.allocate_state(d=capacity)
        self._history_starts = _HistoryStarts()
        self._observation_guard = ObservationGuard(capacity=capacity) if observation_guard else None
        self._guard_while_frozen = bool(guard_while_frozen)
        self._allowed_inputs: dict[str, frozenset[str]] = {}
        self._input_mask: BoolArray | None = None
        self._inputs_generation: int = 0

    def _sync_input_mask(self) -> None:
        """Materialize the slot-indexed ``(d, d)`` boolean input mask from name restrictions."""
        if not self._allowed_inputs:
            self._input_mask = None
            return
        b = self.base
        d = len(b.binary)
        mask = np.ones((d, d), dtype=np.bool_)
        for target_name, allowed_set in self._allowed_inputs.items():
            j = b.registry.get(target_name)
            if j is None:
                continue
            mask[j, :] = False
            for src_name in allowed_set:
                k = b.registry.get(src_name)
                if k is not None and k != j:
                    mask[j, k] = True
        self._input_mask = mask

    def set_inputs(self, target: str, sources: Iterable[str] | None) -> None:
        """Restrict which source channels may drive ``target`` (``None`` = unrestricted).

        When ``sources`` is specified, only registered channels whose names appear
        in ``sources`` (and are causally role-compatible and distinct from ``target``)
        can drive ``target`` during fusion training, trust evaluation, rollouts, and
        linearization. Channels registered later are resolved automatically against
        stored restrictions. Passing ``sources=None`` restores the default unrestricted
        role-compatible driver set.
        """
        if not isinstance(cast(object, target), str) or target not in self.base.registry:
            raise KeyError(target)
        parsed = _checked_inputs(sources=sources)
        if parsed is None:
            if self._allowed_inputs.pop(target, None) is not None:
                self._inputs_generation += 1
                self._sync_input_mask()
            return
        if self._allowed_inputs.get(target) != parsed:
            self._allowed_inputs[target] = parsed
            self._inputs_generation += 1
            self._sync_input_mask()

    @property
    def registry(self) -> Mapping[str, int]:
        """Registered channel name -> slot index (passes through to the base)."""
        return self.base.registry

    @property
    def roles(self) -> UInt8Array:
        """A copy of the base forecaster’s per-slot causal role ids."""
        return self.base.roles

    @property
    def channel_roles(self) -> Mapping[str, str]:
        """Registered channel name -> causal role name (passes through to the base)."""
        return self.base.channel_roles

    @telemetry.measured(operation="coupled.register")
    def register(
        self,
        name: str,
        kind: str = "real",
        role: str | None = None,
        inputs: Iterable[str] | None = None,
    ) -> None:
        """Bind a channel name; ``kind`` is ``real`` or ``binary`` and ``role``
        is one of ``ROLES`` (see the ensemble layer's register contract).

        Optional ``inputs`` restricts which source channel names may drive this
        channel (equivalent to calling :meth:`set_inputs` after registration;
        ``None`` keeps all role-compatible drivers).

        Capacity grows automatically across base, coupled, and fusion layers
        atomically whenever all slots are occupied. With ``max_capacity`` set,
        registering past it raises ``ValueError("capacity exhausted ...")``
        before any layer is mutated.
        """
        name, kind, role = checked_registration(name=name, kind=kind, role=role)
        parsed_inputs = _checked_inputs(sources=inputs)
        b = self.base
        old_d = len(b.binary)
        new_extra: CoupledState | None = None
        new_fusion: fs.FusionState | None = None
        new_guard: ObservationGuard | None = None
        if name not in b.registry and len(b.registry) >= old_d:
            new_d = _next_capacity(old_d=old_d, max_capacity=b.max_capacity)
            new_extra = resize_state(state=self.extra, new_capacity=new_d)
            new_fusion = fs.resize_state(state=self.fusion, new_capacity=new_d)
            if self._observation_guard is not None:
                new_guard = self._observation_guard.grown(capacity=new_d)
        b.register(name=name, kind=kind, role=role)
        if len(b.binary) != old_d:
            new_d = len(b.binary)
            self._observation_guard = new_guard
            self.extra = (
                new_extra
                if new_extra is not None and new_extra.buffer.shape[0] == new_d
                else resize_state(state=self.extra, new_capacity=new_d)
            )
            self.fusion = (
                new_fusion
                if new_fusion is not None and len(new_fusion.xhat) == new_d
                else fs.resize_state(state=self.fusion, new_capacity=new_d)
            )
        if parsed_inputs is not None and self._allowed_inputs.get(name) != parsed_inputs:
            self._allowed_inputs[name] = parsed_inputs
            self._inputs_generation += 1
        if self._allowed_inputs:
            self._sync_input_mask()

    def _register_batch(self, channels: Sequence[tuple[str, str, str]]) -> None:
        """Bind a batch through the public layer calls, restoring all layers on failure."""
        if not channels:
            return
        b = self.base
        names = [name for name, _, _ in channels]
        if len(set(names)) != len(names) or any(name in b.registry for name in names):
            raise ValueError("a batch channel already exists")
        old_extra, old_fusion, old_guard = self.extra, self.fusion, self._observation_guard
        try:
            b._register_batch(  # pyright: ignore[reportPrivateUsage]
                channels=channels, register=self.register
            )
        except BaseException:
            self.extra, self.fusion, self._observation_guard = old_extra, old_fusion, old_guard
            raise

    @telemetry.measured(operation="coupled.observe", success=None)
    def observe(
        self,
        timestamp: int,
        observations: Mapping[str, float | None],
        *,
        learn: bool | np.bool_ | Mapping[str, bool | float | np.bool_ | np.number[Any]] = True,
    ) -> None:
        """Process one report at the next consecutive integer sample index.

        A non-mapping report raises ``TypeError``. Unknown report or
        learning-weight names raise ``KeyError``. Invalid
        timestamps, non-real or nonfinite values, binary values outside {0, 1} and
        learning weights outside [0, 1] raise ``ValueError`` before advancing
        the model. An empty report advances time. See README.md for the
        Python API contract.

        ``learn`` controls parameter updates while always preserving exact live
        state tracking: ``True`` (default) learns on all channels, ``False``
        freezes all weight updates, or a ``{name: bool | float}`` mapping sets
        per-channel learning weights in ``[0.0, 1.0]`` (omitted channels default
        to ``1.0``). NumPy bools/real numbers are accepted wherever ``bool``/``float``
        is. A channel with weight ``0`` is fully frozen: no weight, risk, gate,
        or period-refresh changes (the periodic cadence re-estimate skips it).
        """
        require_mapping(value=observations, field="observations")
        b = self.base
        timestamp = validate_timestamp(timestamp=timestamp, previous=b.timestamp)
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
                val = checked_real(value=lv, field="learn weight")
                if not np.isfinite(val) or val < 0.0 or val > 1.0:
                    raise ValueError("learn weight must be in [0, 1]")
                lw_arr[b.registry[k]] = val

        raw = np.full(d, np.nan)
        for k, v in observations.items():
            if k not in b.registry:
                raise KeyError(k)
            if v is None:
                continue
            v = checked_real(value=v, field="observation")
            j = b.registry[k]
            if not np.isfinite(v):
                raise ValueError("invalid observation: expected a finite value")
            if b.binary[j] and v not in (0.0, 1.0):
                raise ValueError("invalid observation: expected binary 0 or 1")
            raw[j] = v
        present = int(np.count_nonzero(np.isfinite(raw))) if telemetry.enabled() else None
        # A tiny positive learning step may round to zero during a valid update.
        with np.errstate(under="ignore"):
            if self._observation_guard is not None:
                self._observation_guard.screen(
                    raw=raw,
                    t=b.count,
                    s=b.state,
                    roles=b.roles,
                    binary=b.binary,
                    learn_weights=lw_arr,
                    fusion=self.fusion,
                    input_mask=self._input_mask,
                    guard_while_frozen=self._guard_while_frozen,
                )
            c = b.config
            if lw_arr is None or bool(np.any(lw_arr > 0.0)):
                changed = refresh_periods(
                    t=b.count,
                    s=b.state,
                    binary=b.binary,
                    width=c["width"],
                    ridge=c["ridge"],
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
            if self.backend == "numba":
                from echo import _fast

                step_impl = _fast.coupled_step
            else:
                step_impl = step
            step_impl(
                raw=raw,
                t=b.count,
                binary=b.binary,
                hs=b.horizons,
                width=c["width"],
                stride=c["stride"],
                lr=c["learning_rate"],
                half=c["half_life"],
                decay=c["risk_decay"],
                fourier=b.fourier,
                base=b.state,
                state=self.extra,
                budget=self.budget,
                lam=self.lam,
                fast_decay=self.fast_decay,
                gate_alpha=self.gate_alpha,
                fusion=self.fusion,
                roles=b.roles,
                learn_weights=lw_arr,
                input_mask=self._input_mask,
            )
            # The gate learns from the unshrunk blend. Residuals need the final
            # curve after both the gate and the silent-channel fusion step.
            self.extra.forecast_ring[b.count % len(self.extra.stamps)] = self._forecast_curve()
        b.note_observation(timestamp=timestamp)
        if present is not None:
            ages = b.state.ages[(b.count - 1) % len(b.state.ages)]
            telemetry.observed(
                operation="coupled.observe",
                present=present,
                admitted=int(np.count_nonzero(ages == 0)),
                held=self._observation_guard is not None
                and int(np.count_nonzero(np.isfinite(raw))) < present,
            )

    @telemetry.measured(operation="coupled.observation_faults")
    def observation_faults(self) -> dict[str, str]:
        """Return state reports withheld by the optional observation guard.

        ``flatline`` marks a long exact plateau that disagrees with related
        channels. ``drift`` marks repeated fractional offsets across native
        measurement steps. Both are diagnostics, not proof of a physical fault.
        A genuine steady or drifting value can look identical. Missing,
        resumed and (unless ``guard_while_frozen=True``) caller-frozen channels
        clear their status.
        """
        return self._observation_status()

    def _observation_status(self) -> dict[str, str]:
        guard = self._observation_guard
        if guard is None:
            return {}
        return {
            name: fault
            for name, j in self.registry.items()
            if (fault := guard.fault(j=j)) is not None
        }

    @telemetry.measured(operation="coupled.disturbances")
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
                active=p >= DIST_ACTIVE,
                innovation_scale=float(f.dist_scale[j]),
            )
        return out

    def _forecast_curve(self) -> FloatArray:
        """Return the fused anchor and shifted post-gate knots in public prediction order."""
        last = self.base.state.last
        fused = self.fusion.xhat
        curve = np.empty_like(self.extra.forecast_ring[0])
        curve[0] = np.where(~self.base.binary & np.isfinite(fused), fused, last)
        values = self.extra.current[1]
        with np.errstate(over="ignore"):
            shift = curve[0] - last
            np.add(values, shift, out=curve[1:])
            # Opposite-sign anchors can overflow the shift even if the
            # shifted prediction fits. Reorder only those columns.
            overflow = np.isinf(shift)
            if np.any(overflow):
                curve[1:, overflow] = (values[:, overflow] - last[overflow]) + curve[0, overflow]
        np.clip(curve[1:], a_min=-F64_MAX, a_max=F64_MAX, out=curve[1:])
        return curve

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
            return float(e.gate_mae[hi, j, FULL_GAIN_INDEX])
        if int(e.counts[hi, j]) > 0:
            r0 = float(e.risk[hi, j, 0])
            r1 = float(e.risk[hi, j, 1])
            temp = max(
                BLEND_RISK_FRACTION * r0,
                BLEND_SCALE_FRACTION * float(s.scale[j]),
                BLEND_TEMPERATURE_FLOOR,
            )
            v = max(-BLEND_LOGIT_LIMIT, min(BLEND_LOGIT_LIMIT, (r0 - r1) / temp))
            blend = 1.0 / (1.0 + float(np.exp(-v)))
            return min(F64_MAX, (1.0 - blend) * r0 + blend * r1)
        return None

    def _channel_dispersion(self, j: int) -> float:
        s = self.base.state
        return fs.channel_dispersion(
            low_j=float(s.low[j]),
            high_j=float(s.high[j]),
            scale_j=float(s.scale[j]),
            binary_j=bool(self.base.binary[j]),
            eq_mad_j=float(self.fusion.eq_mad[j]),
        )

    @telemetry.measured(operation="coupled.predict")
    def predict(self, delta_t: float, arm: str = "coupled") -> dict[str, float | None]:
        """Return a fresh dictionary of forecasts ``delta_t`` sample intervals ahead.

        ``arm='coupled'`` (default) uses cross-channel state fusion at
        ``delta_t=0`` (propagating silent real channels from all other live
        real and binary channels) and blends the ensemble candidate with the
        coupled correction anchored to that fused state; ``arm='base'`` returns
        the pure per-channel ensemble candidate. For ``delta_t > max(horizons)``,
        smoothly continues via damped anomaly + diurnal phase continuation.
        Channels with no accepted value yet map to ``None``. Unknown arms raise
        ``KeyError``. Negative or nonfinite offsets raise ``ValueError``.
        See the Python API contract in README.md for shared model rules.
        """
        h = checked_horizon(value=delta_t)
        b = self.base
        arm = _checked_arm(value=arm)
        h_max = float(b.horizons[-1])
        s = b.state
        if arm == "coupled":
            curve = self._forecast_curve()
            anchors, values = curve[0], curve[1:]
        else:
            anchors, values = s.last, self.extra.current[0]
        out: dict[str, float | None] = {}
        if h <= h_max:
            knots = b.horizons.astype(np.float64)
            for k, j in b.registry.items():
                if not np.isfinite(s.last[j]):
                    out[k] = None
                    continue
                out[k] = knot_interp(
                    delta_t=h, knots=knots, origin=float(anchors[j]), values=values[:, j]
                )
            return out

        t_now = b.count - 1
        for k, j in b.registry.items():
            if not np.isfinite(s.last[j]):
                out[k] = None
                continue
            raw_last = float(s.last[j])
            p_raw = float(values[-1, j])
            p_max = p_raw if np.isfinite(p_raw) else float(anchors[j])
            if not b.binary[j] and np.isfinite(self.fusion.obs_mean[j]):
                mu_j = float(self.fusion.obs_mean[j])
            elif np.isfinite(s.low[j]) and np.isfinite(s.high[j]):
                mu_j = midpoint(low=float(s.low[j]), high=float(s.high[j]))
            else:
                mu_j = raw_last
            out[k] = extrapolate_prediction(
                history=s.history,
                stamps=s.stamps,
                t_now=t_now,
                j=j,
                h=h,
                h_max=h_max,
                p_max=p_max,
                period=int(s.period[j]),
                mu_j=mu_j,
                is_binary=bool(b.binary[j]),
            )
        return out

    @telemetry.measured(operation="coupled.error")
    def error(self, delta_t: float, arm: str = "coupled") -> dict[str, ForecastError | None]:
        """Per-channel forecast residual and rolling uncertainty at ``delta_t``.

        At zero, a fresh channel reports three zeros. Silent channels have no
        residual or z-score. Their uncertainty is zero for binary channels
        and controls, or the learned shadow error for other real channels.

        Through the last configured horizon, uncertainty interpolates the
        selected arm's rolling mean absolute error (MAE) from zero. The signed
        residual compares the current report with the forecast issued
        ``round(delta_t)`` steps ago. The coupled forecast includes shrinkage
        and the fused anchor at issue time. Silence, a stale origin or a
        missing historical curve leaves both residual and z-score unset.
        Otherwise the z-score divides the residual by uncertainty with a
        positive denominator floor. Extreme results saturate at finite limits.

        Beyond the last horizon, residual and z-score are always ``None``.
        Uncertainty rises exponentially from the final MAE ``u_max`` toward
        the channel dispersion ``sigma_inf`` if that is larger. Otherwise it
        stays at ``u_max``. The time constant is the larger of the learned
        period and the last horizon. Channels without an accepted report or
        the required error statistics return ``None``.
        """
        h = checked_horizon(value=delta_t)
        b = self.base
        arm = _checked_arm(value=arm)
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
                u_max = self._horizon_mae(hi=last_hi, j=j, arm=arm)
                if u_max is None:
                    out[k] = None
                    continue
                sigma_inf = self._channel_dispersion(j=j)
                u_inf = sigma_inf if sigma_inf > u_max else u_max
                tau_u = max(float(s.period[j]), h_max)
                uncertainty = exponential_tail(
                    start=u_max, limit=u_inf, elapsed=h - h_max, tau=tau_u
                )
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
        # Retirement invalidates shared learning contexts. Other channels'
        # issued values remain valid until their own generation is retired.
        origin_valid = origin >= 0 and int(s.stamps[origin % base_span]) == origin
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
            lo_h_idx = hi_idx - 1
            k_lo = float(hs[lo_h_idx]) if hi_idx else 0.0
            k_hi = float(hs[hi_idx])
            u_lo = self._horizon_mae(hi=lo_h_idx, j=j, arm=arm) if hi_idx else 0.0
            u_hi = self._horizon_mae(hi=hi_idx, j=j, arm=arm)
            if u_lo is None or u_hi is None:
                out[k] = None
                continue
            uncertainty = segment_value(x=h, x0=k_lo, x1=k_hi, y0=u_lo, y1=u_hi)

            # Compute latest signed residual if fresh and origin forecast is available
            residual: float | None = None
            z_score: float | None = None
            if is_fresh and origin_valid:
                orig_age = float(s.ages[origin % base_span, j])
                if np.isfinite(orig_age) and orig_age <= max_stale:
                    if arm == "base":
                        anchor = e.anchor_ring[ring, j]
                        knots = e.bases[ring, :, j]
                    else:
                        anchor = e.forecast_ring[ring, 0, j]
                        knots = e.forecast_ring[ring, 1:, j]
                    v_lo = float(anchor if lo_h_idx < 0 else knots[lo_h_idx])
                    v_hi = float(knots[hi_idx])
                    if np.isfinite(v_lo) and np.isfinite(v_hi):
                        y_hat = segment_value(x=h, x0=k_lo, x1=k_hi, y0=v_lo, y1=v_hi)
                        residual = scaled_delta(value=s.last[j], reference=y_hat, factor=1.0)
                        denom = max(uncertainty, 1e-6 * float(s.scale[j]), 1e-9)
                        z_score = normalized_delta(value=residual, reference=0.0, scale=denom)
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

    @telemetry.measured(operation="coupled.skill")
    def skill(self, delta_t: float, *, arm: str = "coupled") -> dict[str, float | None]:
        """Forecast skill ``1 - u_model / u_baseline`` at finite ``delta_t >= 0``.

        At zero, fresh channels score one. Silent binary channels and controls
        return ``None``. Other silent channels compare the learned shadow error
        with the error of holding the last report when that error exceeds
        ``1e-9``. Otherwise the silent channel returns ``None``, as does any
        channel without an accepted report.

        At positive offsets, ``u_model`` is the uncertainty from ``error``. The
        baseline interpolates the running maximum persistence MAE from zero,
        capped by channel dispersion ``sigma_inf``. Beyond the last horizon it
        approaches ``sigma_inf`` exponentially while model uncertainty tends to
        ``max(u_max, sigma_inf)``, where ``u_max`` is the arm's final MAE.
        Limiting skill is zero if ``u_max <= sigma_inf``, otherwise negative
        (``1 - u_max / sigma_inf``). A baseline at or below ``1e-12`` always
        gives zero at positive offsets. Extreme negative scores saturate at
        the lowest finite float. Missing required statistics give ``None``.
        """
        h = checked_horizon(value=delta_t)
        b = self.base
        arm = _checked_arm(value=arm)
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
                    miss = float(self.fusion.shadow_err[j])
                    baseline = float(self.fusion.shadow_frz[j])
                    out[k] = max(-F64_MAX, 1.0 - miss / baseline)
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
            sigma_inf = self._channel_dispersion(j=j)
            if h <= h_max:
                env = self._persist_envelope(j=j, up_to=hi_idx)
                if env is None:
                    out[k] = None
                    continue
                k_lo = float(hs[hi_idx - 1]) if hi_idx else 0.0
                k_hi = float(hs[hi_idx])
                u_lo = self._horizon_mae(hi=hi_idx - 1, j=j, arm=arm) if hi_idx else 0.0
                u_hi = self._horizon_mae(hi=hi_idx, j=j, arm=arm)
                if u_lo is None or u_hi is None:
                    out[k] = None
                    continue
                u_mod = segment_value(x=h, x0=k_lo, x1=k_hi, y0=u_lo, y1=u_hi)
                u_pers = segment_value(
                    x=h, x0=k_lo, x1=k_hi, y0=env[hi_idx - 1] if hi_idx else 0.0, y1=env[hi_idx]
                )
                u_base = u_pers if u_pers < sigma_inf else sigma_inf
                if u_base <= 1e-12:
                    out[k] = 0.0
                else:
                    out[k] = max(-F64_MAX, 1.0 - u_mod / u_base)
            else:
                last_hi = len(hs) - 1
                u_max = self._horizon_mae(hi=last_hi, j=j, arm=arm)
                env = self._persist_envelope(j=j, up_to=last_hi)
                if u_max is None or env is None:
                    out[k] = None
                    continue
                b_max = env[last_hi] if env[last_hi] < sigma_inf else sigma_inf
                tau_u = max(float(s.period[j]), h_max)
                u_mod = exponential_tail(
                    start=u_max, limit=max(sigma_inf, u_max), elapsed=h - h_max, tau=tau_u
                )
                u_base = exponential_tail(
                    start=b_max, limit=sigma_inf, elapsed=h - h_max, tau=tau_u
                )
                if u_base <= 1e-12:
                    out[k] = 0.0
                else:
                    out[k] = max(-F64_MAX, 1.0 - u_mod / u_base)
        return out

    @telemetry.measured(operation="coupled.effective_horizon")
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
        ms = checked_real(value=min_skill, field="min_skill")
        if not np.isfinite(ms) or ms <= 0.0 or ms >= 1.0:
            raise ValueError("min_skill must be in (0, 1)")
        arm = _checked_arm(value=arm)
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
                u_h = self._horizon_mae(hi=hi, j=j, arm=arm)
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

            sigma_inf = self._channel_dispersion(j=j)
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
                denom_e = min(sigma_inf, (b_max - u_max) + ms * (sigma_inf - b_max))
                numerator = ms * sigma_inf
                if numerator < F64_TINY:
                    # A positive skill threshold can round to zero in channel units.
                    log_ratio = math.log(ms) + math.log(sigma_inf) - math.log(denom_e)
                elif numerator < 0.5 * denom_e:
                    log_ratio = math.log(numerator / denom_e)
                else:
                    # The ratio can round to one while the excess skill still
                    # yields several representable ticks beyond the last knot.
                    excess = (b_max - u_max) - ms * b_max
                    log_ratio = -math.log1p(max(0.0, excess) / numerator)
                tau_u = max(float(s.period[j]), h_max)
                out[k] = h_max - tau_u * min(0.0, log_ratio)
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
                t_k = segment_value(x=sigma_inf, x0=p_lo, x1=p_hi, y0=t_lo, y1=t_hi)
                u_k = segment_value(x=sigma_inf, x0=p_lo, x1=p_hi, y0=u_lo, y1=u_hi)
                f_k = u_k - c_target * sigma_inf
                if f_k <= 0.0:
                    t_a, f_a, t_b, f_b = t_k, f_k, t_hi, f_hi
                else:
                    t_a, f_a, t_b, f_b = t_lo, f_lo, t_k, f_k
            else:
                t_a, f_a, t_b, f_b = t_lo, f_lo, t_hi, f_hi

            if f_b > f_a:
                out[k] = segment_value(x=0.0, x0=f_a, x1=f_b, y0=t_a, y1=t_b)
            else:
                out[k] = t_a
        return out

    @telemetry.measured(operation="coupled.rollout")
    def rollout(
        self,
        hold: Mapping[str, fs.HoldValue] | None = None,
        *,
        include_disturbance: bool = True,
    ) -> fs.Rollout:
        """Create a lazy, demand-driven, read-only :class:`echo.fusion.Rollout` cursor.

        Construction runs no simulation steps and costs ``O(D² + D*L)``
        for slot capacity ``D`` and longest hold length ``L``. A cursor owns
        its history, up to 128 MiB. See :attr:`echo.Rollout.max_steps`.
        Hold sequences are copied. Callbacks must be pure and take a
        one-based step relative to the start of their hold.

        Serialize model access with cursor use. An observation or registry
        change invalidates the cursor and subsequent queries raise
        ``RuntimeError``. Re-registering an identical channel is a no-op.
        A hold other than a mapping or ``None`` raises ``TypeError``.
        An empty model or invalid hold value raises ``ValueError``. Unknown
        held channels raise ``KeyError``. See README.md, Scenarios and planning,
        for shared ownership and capacity limits.
        """
        b = self.base
        if b.timestamp is None:
            raise ValueError("model has no state yet")
        obs_count = b.count
        next_gen = b.next_generation
        reg_len = len(b.registry)
        inputs_gen = self._inputs_generation

        def _is_fresh() -> bool:
            return (
                b.count == obs_count
                and b.next_generation == next_gen
                and len(b.registry) == reg_len
                and self._inputs_generation == inputs_gen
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
            error_fn=lambda t: self.error(delta_t=t, arm="coupled"),
            include_disturbance=include_disturbance,
            input_mask=self._input_mask,
        )

    @telemetry.measured(operation="coupled.linearize")
    def linearize(
        self,
        hold: Mapping[str, int | float] | None = None,
        *,
        include_disturbance: bool = True,
    ) -> fs.LinearDynamics:
        """Compute local discrete-time analytical linearization ``x_{t+1} = A x_t + B u_t + c``.

        Differentiates the learned fusion dynamics around the current state
        (with optional scalar ``hold`` overrides for the operating point). Pure
        read-only query. A hold other than a mapping or ``None`` raises
        ``TypeError``. Raises ``ValueError`` if the affine coefficients
        cannot be represented as finite float64 values.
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
            input_mask=self._input_mask,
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

        See :func:`echo.control.plan_control` for the input, failure and
        synchronization contract. The query reads the current model. Use
        the proposed action only if the returned plan is feasible. Its
        rollout is valid until the next observation or schema change.
        """
        return ctrl.plan_control(
            model=self,
            states=states,
            controls=controls,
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
        """Use :meth:`plan` under the contract in :func:`echo.control.plan_control`."""
        return self.plan(
            states=states,
            controls=controls,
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
    ) -> dict[str, list[tuple[int, float | None]] | None]: ...

    @overload
    def predict_from(
        self,
        hold: Mapping[str, fs.HoldValue],
        response: bool = False,
        *,
        at: Sequence[float],
    ) -> dict[str, list[tuple[float, float | None]] | None]: ...

    @telemetry.measured(operation="coupled.predict_from")
    def predict_from(
        self,
        hold: Mapping[str, fs.HoldValue],
        response: bool = False,  # noqa: A002 - upstream parameter name
        *,
        at: Sequence[float] | None = None,
    ) -> (
        dict[str, list[tuple[int, float | None]] | None]
        | dict[str, list[tuple[float, float | None]] | None]
    ):
        """Sample a scenario for held real or binary channels.

        Paths for every real channel if the channels in ``hold`` are held at
        constant values (scalar), step-by-step future trajectories (sequence,
        holding its final element past the end), or step callables ``u(k)``
        (1-indexed ``k >= 1``); other inputs keep their current state. Returns
        ``{name: [(steps, value), ...]}`` at ``at`` (default ``[0] + list(LAGS)``).
        A channel without a path maps to ``None``. Within a path, a missing
        value at a particular step is also ``None``, as in ``Rollout.sample()``.
        The model is unchanged. An empty ``hold`` with ``response=False``
        evaluates ``predict(delta_t=t, arm="coupled")`` at the requested knots.
        Otherwise this uses ``self.rollout(hold=hold).sample(times=knots)``.
        A non-mapping ``hold`` raises ``TypeError``. A nonboolean ``response``
        raises ``ValueError`` even for nonempty holds.
        See README.md, Scenarios and planning, for limits and callback rules.
        """
        require_mapping(value=hold, field="hold")
        response = checked_bool(value=response, field="response")
        b = self.base
        if b.timestamp is None:
            raise ValueError("model has no state yet")
        knots = fs.DEFAULT_KNOTS if at is None else at
        paths: fs.SampledPaths
        if len(hold) > 0 or response:
            paths = self.rollout(hold=hold).sample(times=knots)
        else:
            parsed = fs.checked_knots(times=knots, d=len(b.binary))
            predictions = [self.predict(delta_t=t, arm="coupled") for _, t in parsed]
            paths = {}
            last = b.state.last
            for key, j in b.registry.items():
                if not np.isfinite(last[j]) or b.binary[j]:
                    paths[key] = None
                    continue
                points: list[tuple[float, float | None]] = []
                for (time_key, _), pred in zip(parsed, predictions, strict=True):
                    value = pred[key]
                    points.append((time_key, value if value is not None else float(last[j])))
                paths[key] = points
        if at is not None:
            return paths
        defaults: dict[str, list[tuple[int, float | None]] | None] = {
            key: None if path is None else [(int(t), value) for t, value in path]
            for key, path in paths.items()
        }
        return defaults

    @telemetry.measured(operation="coupled.time_to")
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
        """Sample intervals until ``name`` first reaches ``level`` on the held-input
        path, or ``inf`` if no crossing is found (0.0 if already there).

        An unregistered ``name`` raises ``KeyError``. A non-mapping ``hold`` raises
        ``TypeError``. Invalid values raise ``ValueError``. Held inputs or ``response=True`` use
        :meth:`echo.Rollout.time_to` and its cursor limit. Otherwise search
        the default forecast knots up to the requested final tick. This
        unheld search preserves integer tick positions through interpolation
        and accepts final ticks within the finite float64 forecast range. See
        README.md, Scenarios and planning, for limits and callback rules.
        """
        require_mapping(value=hold, field="hold")
        response = checked_bool(value=response, field="response")
        level = checked_threshold(value=level, field="level")
        settle_eps = checked_real(value=settle_eps, field="settle_eps")
        if not np.isfinite(settle_eps) or settle_eps < 0.0:
            raise ValueError("settle_eps must be finite and non-negative")
        direction = checked_choice(
            value=direction, choices=("above", "below"), message="invalid query"
        )
        if name not in self.base.registry:
            raise KeyError(f"unknown channel {name!r}")
        if len(hold) > 0 or response:
            return self.rollout(hold=hold).time_to(
                name=name,
                level=level,
                direction=direction,
                max_steps=max_steps,
                settle_eps=settle_eps,
            )
        if self.base.timestamp is None:
            raise ValueError("model has no state yet")
        knots = list(fs.DEFAULT_KNOTS)
        if max_steps is not None:
            ms_i = fs.checked_steps(value=max_steps, field="max_steps")
            knots = [t for t in knots if t <= ms_i]
            if not knots or knots[-1] < ms_i:
                knots.append(ms_i)
        path = self.predict_from(hold={}, response=False, at=knots)[name]
        if path is None:
            return float("inf")
        return fs._sampled_first_passage(  # pyright: ignore[reportPrivateUsage] - checked forecast knots
            path=path, level=level, direction=direction
        )

    @telemetry.measured(operation="coupled.retire")
    def retire(self, name: str) -> None:
        """Unregister ``name``; clears that channel's coupled, gate, and
        fusion state (both target rows and cross-channel feature columns so
        reusing the freed slot starts completely clean). An allocation failure
        leaves all layers unchanged."""
        j = self.registry[name]
        d = len(self.base.binary)
        horizons = self.base.horizons
        fresh = allocate_state(d=d, H=len(horizons), B=int(max(horizons)) + 1)
        arrays = state_arrays(state=self.extra)
        fresh_arrays = state_arrays(state=fresh)
        self.base.retire(name)
        if self._observation_guard is not None:
            self._observation_guard.clear(j=j)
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
            self.extra.precision[:, col, col] = CPL_PREC_INIT
        # Every pooled feature can depend on the retired channel.
        self.extra.contexts.fill(0.0)
        self.extra.stamps[:] = -1
        self._history_starts = self._history_starts._replace(context=self.base.count)
        fs.retire_slot(self.fusion, j)
        self._allowed_inputs.pop(name, None)
        self._inputs_generation += 1
        self._sync_input_mask()

    @property
    def state_bytes(self) -> int:
        """Total bytes of held state (base ensemble + coupled + fusion)."""
        extras = sum(x.nbytes for x in state_arrays(self.extra).values())
        fusions = sum(x.nbytes for x in fs.state_arrays(self.fusion).values())
        guard_bytes = (
            self._observation_guard.state.nbytes if self._observation_guard is not None else 0
        )
        return int(self.base.state_bytes + extras + fusions + guard_bytes)

    # ---- checkpoints --------------------------------------------------

    @telemetry.measured(operation="coupled.save")
    def save(self, path: str | Path) -> None:
        """Write an ``echo.coupled`` v5 checkpoint with guard and scale metadata.

        Channel names retain their exact Python string contents, including
        explicit surrogate code points distinct from a supplementary character.
        The completed compressed NumPy archive replaces the destination atomically.
        Invalid or oversized state raises ValueError before replacement.
        See README.md, Checkpoints, for file ownership and I/O failure semantics.
        """
        b = self.base
        meta: dict[str, object] = dict(
            format="echo.coupled",
            format_version=checkpoint.COUPLED_VERSION,
            forecast_history=True,
            observation_guard=self._observation_guard is not None,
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
        if self._guard_while_frozen:
            meta["guard_while_frozen"] = True
        if self._allowed_inputs:
            meta["inputs"] = {
                target_name: sorted(sources)
                for target_name, sources in sorted(self._allowed_inputs.items())
            }
        arrays: dict[str, npt.NDArray[Any]] = {
            f"ens_{base_checkpoint_key(k)}": v for k, v in base_state_arrays(b.state).items()
        }
        arrays.update({f"cpl_{CHECKPOINT_KEYS[k]}": v for k, v in state_arrays(self.extra).items()})
        arrays["cpl_history_starts"] = np.array(self._history_starts, dtype=np.int64)
        arrays.update(
            {f"fus_{fs.CHECKPOINT_KEYS[k]}": v for k, v in fs.state_arrays(self.fusion).items()}
        )
        if self._observation_guard is not None:
            arrays["cpl_observation_guard"] = self._observation_guard.state
        payload: dict[str, npt.NDArray[np.generic]] = {
            "metadata": np.array(json.dumps(meta, ensure_ascii=False)),
            "binary": b.binary,
            "roles": b.roles,
        }
        payload.update(arrays)
        checkpoint.write(path=path, payload=payload, restore=self._restore)

    @classmethod
    @telemetry.measured(operation="coupled.load")
    def load(cls, path: str | Path | BinaryIO, backend: str = "auto") -> CoupledForecaster:
        """Restore a local coupled v1–v5 or coupled4g v6–v8 checkpoint.

        Archives are limited to 256 members, 256 MiB each, 512 MiB expanded
        and 1 MiB each for metadata and the ZIP directory. Invalid or oversized
        state raises ValueError.
        See README.md, Checkpoints, for file ownership and I/O failure semantics.
        """
        return cls._restore(path=path, backend=backend)

    @classmethod
    def _restore(cls, *, path: str | Path | BinaryIO, backend: str) -> CoupledForecaster:
        backend = checkpoint.backend_name(value=backend)
        with checkpoint.read(path=path, coupled=True, role_count=len(ROLES)) as (z, meta):
            lab = meta.format == "coupled4g"
            legacy = lab or meta.version == 1
            current = meta.version == checkpoint.COUPLED_VERSION
            config = meta.config
            m = cls(
                capacity=config["capacity"],
                budget=meta.budget,
                lam=meta.lam,
                fast_decay=meta.fast_decay,
                gate_alpha=meta.gate_alpha,
                backend=backend,
                observation_guard=meta.observation_guard,
                guard_while_frozen=meta.guard_while_frozen,
                horizons=config["horizons"],
                width=config["width"],
                stride=config["stride"],
                max_capacity=config["max_capacity"],
            )
            b = m.base
            base_state = rebuild_ensemble_state(
                z=z,
                prefix="b_" if lab else "ens_",
                references=base_state_arrays(state=b.state),
                legacy_v1=legacy,
                current=current,
                metadata=meta,
            )
            m.extra, m._history_starts = _rebuild_coupled_group(
                z=z,
                prefix="e_" if lab else "cpl_",
                references=state_arrays(state=m.extra),
                keys=LEGACY_CHECKPOINT_KEYS if lab else CHECKPOINT_KEYS,
                legacy=legacy,
                allow_missing=legacy or meta.version <= 3,
                metadata=meta,
                base=base_state,
            )
            if not lab and meta.version >= 3:
                references = fs.state_arrays(state=m.fusion)
                m.fusion = _rebuild_group(
                    z=z,
                    prefix="fus_",
                    field_names=fs.STATE_FIELDS,
                    references=references,
                    keys=fs.CHECKPOINT_KEYS,
                    build=fs.FusionState,
                    optional_fields=_optional_fusion_fields(z=z, version=meta.version),
                )
                _validate_fusion_state(
                    state=m.fusion, base=base_state, metadata=meta, references=references
                )
                if not m._history_starts.forecast:
                    _validate_pending_window(state=m.extra, base=base_state, fusion=m.fusion)
            else:
                fs.seed_from_base(
                    state=m.fusion, last=base_state.last, last_time=base_state.last_time
                )
            b.adopt_checkpoint(
                config=config,
                binary=meta.binary,
                state=base_state,
                registry=meta.registry,
                generations=meta.generations,
                next_generation=meta.next_generation,
                timestamp=meta.timestamp,
                count=meta.count,
                roles=meta.roles,
            )
            if meta.inputs is not None:
                m._allowed_inputs = {
                    target_name: frozenset(sources) for target_name, sources in meta.inputs.items()
                }
                m._sync_input_mask()
            if m._history_starts.forecast < meta.count:
                newest = (meta.count - 1) % len(m.extra.stamps)
                if not np.array_equal(
                    m.extra.forecast_ring[newest], m._forecast_curve(), equal_nan=True
                ):
                    raise ValueError("inconsistent coupled checkpoint forecast_ring")
            if m._observation_guard is not None:
                m._observation_guard.restore(
                    state=z["cpl_observation_guard"],
                    base=b,
                    last_time=m.fusion.last_time,
                    fusion=m.fusion,
                    input_mask=m._input_mask,
                )
            return m


def _optional_fusion_fields(z: NpzFile, version: int) -> frozenset[str]:
    """Default only complete groups absent from the corresponding older format."""
    if version == checkpoint.COUPLED_VERSION:
        return frozenset()
    stats = frozenset({"dist_prob", "dist_drift", "dist_scale", "dist_count"})
    cusum = frozenset({"dist_cusum_pos", "dist_cusum_neg", "dist_bias"})
    optional: frozenset[str] = (
        fs.OPTIONAL_V3_FIELDS - stats - cusum
        if version == 3
        else frozenset({"shadow_noise"})
    )
    if not any("fus_" + k in z.files for k in cusum):
        optional |= cusum
        if version == 3 and not any("fus_" + k in z.files for k in stats):
            optional |= stats
    return optional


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
        if key not in z.files:
            raise ValueError(f"missing tensor {name}")
        a = np.asarray(z[key])
        if a.shape != ref.shape or a.dtype != ref.dtype:
            raise ValueError(f"invalid tensor {name}")
        rebuilt[name] = a
    return build(**rebuilt)


def _validate_unused_features(
    *,
    cold: BoolArray,
    offsets: tuple[int, ...],
    weights: FloatArray,
    precision: FloatArray,
    features: FloatArray | None = None,
) -> None:
    """Unused source channels cannot contribute to any other target.

    Forgetting can change a dormant feature's precision diagonal. Its
    off-diagonal entries stay zero until there is a nonzero feature.
    """
    for j in np.flatnonzero(cold):
        for start in offsets:
            col = start + int(j)
            if (
                np.any(weights[..., col])
                or (features is not None and np.any(features[..., col]))
                or np.any(precision[..., col, :col])
                or np.any(precision[..., col, col + 1 :])
                or np.any(precision[..., :col, col])
                or np.any(precision[..., col + 1 :, col])
            ):
                raise ValueError("invalid tensor for an unused predictor")


def _validate_fusion_history(
    *, state: fs.FusionState, base: EnsembleState, count: int, fixed: BoolArray
) -> None:
    """Check lag provenance, allowing the empty prefix after a pre-fusion migration."""
    stamps = state.ring_stamps
    written = int(np.count_nonzero(stamps >= 0))
    start = count - written
    if start < 0:
        raise ValueError("invalid tensor ring_stamps")
    ticks = np.arange(start, count, dtype=np.int64)
    slots = ticks % len(stamps)
    if not np.array_equal(stamps[slots], ticks) or np.any(stamps < -1):
        raise ValueError("invalid tensor ring_stamps")
    if np.any(np.isinf(state.ring)) or not np.all(np.isnan(state.ring[stamps < 0])):
        raise ValueError("invalid tensor ring")
    if not written:
        if not np.array_equal(state.xhat, base.last, equal_nan=True):
            raise ValueError("invalid initial fusion estimate")
    elif not np.array_equal(state.ring[slots[-1]], state.xhat, equal_nan=True):
        raise ValueError("invalid latest fusion estimate")

    history_slots = ticks % len(base.history)
    values = base.history[history_slots]
    ages = base.ages[history_slots]
    actual = state.ring[slots]
    anchored = (ages == 0) | fixed
    # On recovery after a long outage the kernel replaces the held lag
    # values with the returning report. It never overwrites an observed tick.
    for before, j in np.argwhere((ages[1:] == 0) & (ages[:-1] >= VEL_LAG)):
        end = int(before) + 1
        first = max(0, end - int(ages[before, j]))
        values[first:end, j] = values[end, j]
        anchored[first:end, j] = True
    if not np.array_equal(np.isfinite(actual), np.isfinite(values)) or not np.array_equal(
        actual[anchored], values[anchored], equal_nan=True
    ):
        raise ValueError("inconsistent fusion ring history")

    # Every tick of a silent real channel accumulates features. When the
    # fusion layer was seeded from an older archive, the first retained tick
    # can be later than the last observation.
    elapsed = np.where(fixed | (state.last_time < 0), 0, count - 1 - state.last_time)
    lower = np.minimum(elapsed, written)
    upper = elapsed if written == len(stamps) else lower
    if (
        np.any((state.dt_acc < lower) | (state.dt_acc > upper))
        or np.any(state.phi_acc[(state.dt_acc == 0) | (state.dt_acc > MAX_TRAIN_DT)])
        or (written < len(stamps) and np.any(state.rate_labels > written))
    ):
        raise ValueError("inconsistent fusion clock")


def _validate_fusion_state(
    *,
    state: fs.FusionState,
    base: EnsembleState,
    metadata: checkpoint.Metadata,
    references: Mapping[str, npt.NDArray[Any]],
) -> None:
    """Fusion estimates may drift on a hold, but their last real anchors cannot."""
    count = metadata.count
    checkpoint.validate_counts(
        count=count,
        rate_labels=state.rate_labels,
        eq_labels=state.eq_labels,
        dt_acc=state.dt_acc,
        shadow_age=state.shadow_age,
        shadow_count=state.shadow_count,
        shadow_long_age=state.shadow_long_age,
        shadow_age_count=state.shadow_age_count,
    )
    checkpoint.validate_finite(
        limit=WEIGHT_LIMIT, rate_weights=state.rate_weights, eq_weights=state.eq_weights
    )
    checkpoint.validate_finite(
        limit=PRECISION_CAP, rate_precision=state.rate_precision, eq_precision=state.eq_precision
    )
    checkpoint.validate_finite(limit=count * _FEATURE_LIMIT, phi_acc=state.phi_acc)
    checkpoint.validate_finite(
        nonnegative=True,
        step_speed=state.step_speed,
        eq_err=state.eq_err,
        eq_mad=state.eq_mad,
        shadow_err=state.shadow_err,
        shadow_frz=state.shadow_frz,
        shadow_noise=state.shadow_noise,
        shadow_age_err=state.shadow_age_err,
    )
    live = np.isfinite(base.last)
    roles = (
        default_roles_for_binary(binary=metadata.binary)
        if metadata.roles is None
        else metadata.roles
    )
    fixed = metadata.binary | (roles == ROLE_CONTROL)
    no_observation = -1
    if (
        not np.array_equal(state.last_obs, base.last, equal_nan=True)
        or not np.array_equal(state.last_time, np.where(live, base.last_time, no_observation))
        or not np.array_equal(np.isfinite(state.xhat), live)
        or np.any(np.isinf(state.xhat))
        or not np.array_equal(state.xhat[fixed], base.last[fixed], equal_nan=True)
    ):
        raise ValueError("inconsistent fusion checkpoint anchors")
    for name in ("obs_mean", "shadow_xhat", "shadow_anchor", "shadow_long_xhat"):
        if np.any(np.isinf(getattr(state, name))):
            raise ValueError(f"invalid tensor {name}")
    # Equilibrium training runs only on the stride grid, including tick zero.
    # Shadow scoring starts after a full warmup of admitted reports.
    shadow_reports = np.maximum(0, base.packets - WARM_LABELS)
    if (
        np.any(state.rate_labels > base.packets)
        or np.any(state.eq_labels > base.packets)
        or np.any(state.eq_labels > (count + EQ_STRIDE - 1) // EQ_STRIDE)
        or np.any(state.shadow_count > shadow_reports)
        or np.any(state.shadow_age_count > shadow_reports[:, None])
        or np.any(state.shadow_age > SHADOW_HORIZON)
        or np.any(state.shadow_long_age > SHADOW_LONG_HORIZON)
        or np.any((state.shadow_age > 0) & ~np.isfinite(state.shadow_xhat))
        or np.any((state.shadow_age > 0) & ~np.isfinite(state.shadow_anchor))
        or np.any((state.shadow_long_age > 0) & ~np.isfinite(state.shadow_long_xhat))
    ):
        raise ValueError("inconsistent fusion training history")
    _validate_fusion_history(state=state, base=base, count=count, fixed=fixed)
    _validate_disturbance_state(
        state=state, base=base, eligible=live & ~fixed & (roles == ROLE_STATE)
    )

    # A binary or control target has no learned dynamics. An older reader
    # can seed its mean, but it cannot have acquired a learner or a shadow.
    untouched = {"ring", "ring_stamps", "last_obs", "last_time", "xhat", "obs_mean"}
    if np.any(~np.isnan(state.obs_mean[~live])):
        raise ValueError("invalid tensor obs_mean on a cold channel")
    checkpoint.validate_cold_slots(
        cold=~live | fixed,
        fields=fs.state_arrays(state=state),
        references=references,
        axes={name: 0 for name in fs.STATE_FIELDS if name not in untouched},
    )
    _validate_unused_features(
        cold=~live,
        offsets=(1, 1 + len(live)),
        weights=state.rate_weights,
        precision=state.rate_precision,
        features=state.phi_acc,
    )
    _validate_unused_features(
        cold=~live, offsets=(1,), weights=state.eq_weights, precision=state.eq_precision
    )


def _validate_disturbance_state(
    *, state: fs.FusionState, base: EnsembleState, eligible: BoolArray
) -> None:
    """Check disturbance probabilities, statistics and clocks before use."""
    if not np.all((state.dist_prob >= 0) & (state.dist_prob <= 1)):
        raise ValueError("invalid tensor dist_prob")
    if not np.all(np.isfinite(state.dist_drift)):
        raise ValueError("invalid tensor dist_drift")
    if not np.all(np.isfinite(state.dist_scale) & (state.dist_scale >= 0)):
        raise ValueError("invalid tensor dist_scale")
    ready = eligible & (state.rate_labels >= WARM_LABELS) & (state.shadow_count >= SHADOW_WARM)
    # Rate warmup, followed by shadow scoring, precedes the first filter update.
    maximum = np.where(ready, np.maximum(0, base.packets - WARM_LABELS - SHADOW_WARM), 0)
    if np.any((state.dist_count < 0) | (state.dist_count > maximum)):
        raise ValueError("invalid tensor dist_count")
    cap = fs.DIST_CUSUM_CAP
    for name, a in (
        ("dist_cusum_pos", state.dist_cusum_pos),
        ("dist_cusum_neg", state.dist_cusum_neg),
    ):
        if not np.all((a >= 0) & (a <= cap)):
            raise ValueError(f"invalid tensor {name}")
    if not np.all(np.isfinite(state.dist_bias)):
        raise ValueError("invalid tensor dist_bias")
    cold = state.dist_count == 0
    for values in (
        state.dist_prob,
        state.dist_drift,
        state.dist_scale,
        state.dist_cusum_pos,
        state.dist_cusum_neg,
        state.dist_bias,
    ):
        if np.any(values[cold] != 0):
            raise ValueError("inconsistent disturbance state without observations")


def _rebuild_coupled_group(
    z: NpzFile,
    prefix: str,
    references: Mapping[str, npt.NDArray[Any]],
    keys: Mapping[str, str],
    legacy: bool,
    allow_missing: bool,
    metadata: checkpoint.Metadata,
    base: EnsembleState,
) -> tuple[CoupledState, _HistoryStarts]:
    """Rebuild :class:`CoupledState`, migrating legacy v1 / ``coupled4g``
    narrower context widths and missing v2 gate arrays cleanly."""
    rebuilt: dict[str, npt.NDArray[Any]] = {}
    count = metadata.count
    current = metadata.version == checkpoint.COUPLED_VERSION
    d = references["raw_count"].shape[0]
    legacy_f = NPOOL + d
    for name in STATE_FIELDS:
        ref = references[name]
        key = f"{prefix}{keys[name]}"
        if name == "forecast_ring" and not current:
            rebuilt[name] = ref
            continue
        if (
            (legacy and name in _V2_ONLY_COUPLED_FIELDS)
            or (allow_missing and name in _OPTIONAL_COUPLED_FIELDS)
        ) and key not in z.files:
            rebuilt[name] = ref.copy()
            continue
        if key not in z.files:
            raise ValueError(f"missing tensor {name}")
        a = np.asarray(z[key])
        if a.dtype != ref.dtype:
            raise ValueError(f"invalid tensor {name}")
        if legacy and name == "precision" and a.ndim == 4 and a.shape[:2] == (ref.shape[0], d):
            # Per-channel (H,d,F,F) precision preceded the shared (H,F,F) head.
            checkpoint.validate_finite(limit=PRECISION_CAP, precision=a)
            a = np.mean(a, axis=1)
        if legacy and name in ("contexts", "weights", "precision") and a.shape != ref.shape:
            # Some legacy writers fixed the input width at 54 even for d>32.
            # Preserve the common leading features and the new axes' cold priors.
            axes = 2 if name == "precision" else 1
            if (
                a.ndim != ref.ndim
                or a.shape[:-axes] != ref.shape[:-axes]
                or a.shape[-1] not in (54, legacy_f)
                or a.shape[-axes:] != (a.shape[-1],) * axes
            ):
                raise ValueError(f"invalid tensor {name}")
            width = min(a.shape[-1], legacy_f)
            out = ref.copy()
            if name == "precision":
                out[..., :width, :width] = a[..., :width, :width]
            else:
                out[..., :width] = a[..., :width]
            a = out
        if a.shape != ref.shape or a.dtype != ref.dtype:
            raise ValueError(f"invalid tensor {name}")
        rebuilt[name] = a
    state = CoupledState(**rebuilt)
    checkpoint.validate_counts(
        count=count,
        raw_count=state.raw_count,
        clipped=state.clipped,
        quarantined=state.quarantined,
        rejected_extreme=state.rejected_extreme,
        labels=state.labels,
        counts=state.counts,
        gate_count=state.gate_count,
    )
    checkpoint.validate_finite(limit=_FEATURE_LIMIT, contexts=state.contexts)
    checkpoint.validate_finite(limit=WEIGHT_LIMIT, weights=state.weights)
    checkpoint.validate_finite(limit=PRECISION_CAP, precision=state.precision)
    checkpoint.validate_finite(
        reference_scale=state.reference_scale,
        bounds=state.bounds,
        move_ratio=state.move_ratio,
        gate_mae=state.gate_mae,
        risk=state.risk,
    )
    for name, clock, updates in (
        ("clock", state.clock, state.labels),
        ("gate_clock", state.gate_clock, state.gate_count),
    ):
        checkpoint.validate_clock(
            metadata=metadata,
            name=name,
            clock=clock,
            updates=updates,
            ages=base.ages,
            last_time=base.last_time,
        )
    if np.any(state.reference_scale <= 0):
        raise ValueError("invalid tensor reference_scale")
    if (
        np.any(state.clipped > state.raw_count)
        or np.any(state.quarantined > state.raw_count)
        or np.any(state.rejected_extreme > state.clipped)
        or np.any(state.counts > state.labels)
        or np.any(state.labels > np.maximum(0, base.packets - 1))
        or np.any((state.labels == 0) & (state.clock != 0))
        or np.any(state.gate_clock > state.clock)
        or np.any(state.gate_count > state.counts)
        or np.any(state.bounds < 0)
        or np.any(state.gate_mae < 0)
        or np.any(state.risk < 0)
    ):
        raise ValueError("inconsistent coupled checkpoint counters or risk")
    # A fully seeded channel uses the buffer width as a sentinel. Pending
    # admission resets as soon as the last slot is filled.
    if np.any((state.seed_count < 0) | (state.seed_count > state.seed_buffer.shape[1])):
        raise ValueError("invalid tensor seed_count")
    if np.any((state.pending_count < 0) | (state.pending_count >= state.pending_buffer.shape[1])):
        raise ValueError("invalid tensor pending_count")
    if np.any((state.trusted_count < 0) | (state.trusted_count > state.raw_count)):
        raise ValueError("invalid tensor trusted_count")
    retired = metadata.next_generation > len(metadata.registry)
    if current:
        starts = np.asarray(z["cpl_history_starts"])
        if (
            starts.dtype != np.int64
            or starts.shape != (len(_HistoryStarts._fields),)
            or np.any((starts < 0) | (starts > count))
        ):
            raise ValueError("invalid tensor history_starts")
        history = _HistoryStarts._make(int(value) for value in starts)
        if (
            (not retired and history.context)
            or history.blend > history.forecast
            or history.ewma > history.forecast
        ):
            raise ValueError("inconsistent coupled checkpoint history_starts")
    else:
        # No historical public curve can be inferred from training values.
        # Retirement resets the shared context clock, leaving a contiguous suffix.
        history = _HistoryStarts(
            context=count - int(np.count_nonzero(state.stamps >= 0)) if retired else 0,
            blend=0 if prefix + "blended_ring" in z.files else count,
            forecast=count,
            ewma=0 if prefix + "ewma_fast" in z.files else count,
        )
        if (prefix + "ewma_fast" in z.files) != (prefix + "ewma_slow" in z.files):
            raise ValueError("incomplete coupled checkpoint momentum")
    _validate_forecasts(state=state, base=base, history=history, metadata=metadata)
    _validate_admission(state=state, base=base, metadata=metadata, history=history)
    unseeded = state.seed_count < state.seed_buffer.shape[1]
    if not np.array_equal(state.reference_scale[unseeded], references["reference_scale"][unseeded]):
        raise ValueError("invalid tensor reference_scale before admission")
    # Older archives invalidated timestamps but kept the retired channel's features.
    state.contexts[state.stamps < 0] = 0.0
    # Unregistered slots never quarantine readings. Registered slots can
    # have valid startup samples before the ensemble sees its first report.
    vacant = np.ones(d, dtype=bool)
    vacant[list(metadata.registry.values())] = False
    if np.any(state.raw_count[vacant | metadata.binary]):
        raise ValueError("invalid checkpoint admissions on a vacant or binary slot")
    _validate_unused_features(
        cold=~np.isfinite(base.last),
        offsets=(NPOOL, NPOOL + d),
        weights=state.weights,
        precision=state.precision,
        features=state.contexts,
    )
    checkpoint.validate_cold_slots(
        cold=~np.isfinite(base.last),
        fields=rebuilt,
        references=references,
        axes={
            name: axis
            for name, axis in _CHANNEL_AXIS.items()
            if name
            not in (
                "bounds",
                "raw_count",
                "seed_count",
                "seed_buffer",
                "quarantined",
                "clipped",
                "rejected_extreme",
            )
        },
    )
    return state, history


def _validate_forecasts(
    *,
    state: CoupledState,
    base: EnsembleState,
    history: _HistoryStarts,
    metadata: checkpoint.Metadata,
) -> None:
    """Every issued row follows the corresponding held or fresh base history."""
    span = len(state.stamps)
    newest = metadata.count - 1
    origins = newest - ((newest - np.arange(span, dtype=np.int64)) % span)
    unwritten = -1
    if not np.array_equal(state.stamps, np.where(origins >= history.context, origins, unwritten)):
        raise ValueError("invalid tensor coupled stamps")
    anchors = base.history[origins % len(base.history)]
    if not np.array_equal(state.anchor_ring, anchors, equal_nan=True):
        raise ValueError("invalid tensor anchor_ring")
    live = np.isfinite(anchors)[:, None, :]
    # The base ring and current candidate are in channel units. The ensemble
    # stores the same candidate in float32, with a separate scale per arm.
    codes = base.issued_scale[newest % span]
    candidate = base.current[-1].astype(np.float64)
    for h, j in np.argwhere(codes):
        candidate[h, j] = unscale_forecast(
            value=float(candidate[h, j]), code=int(codes[h, j]), arm=len(base.current) - 1
        )
    if not np.array_equal(state.current[0], candidate, equal_nan=True) or not np.array_equal(
        state.bases[newest % span], candidate, equal_nan=True
    ):
        raise ValueError("inconsistent coupled checkpoint base candidate")
    for name, values, expected in (
        ("current", state.current, np.isfinite(base.last)),
        ("bases", state.bases, live),
        ("issued", state.issued, live),
        ("blended_ring", state.blended_ring, live & (origins >= history.blend)[:, None, None]),
        ("forecast_ring", state.forecast_ring, live & (origins >= history.forecast)[:, None, None]),
    ):
        if np.any(np.isinf(values)) or np.any(np.isfinite(values) != expected):
            raise ValueError(f"invalid tensor {name}")
        probabilities = values[..., metadata.binary]
        if np.any((probabilities < 0.0) | (probabilities > 1.0)):
            raise ValueError(f"invalid binary forecast in tensor {name}")
    # Only a silent real channel can have a fused origin distinct from its
    # observation history. Older archives may lack the public forecast ring.
    fixed = metadata.binary.copy()
    if metadata.roles is not None:
        fixed |= metadata.roles == ROLE_CONTROL
    fresh = base.ages[origins % len(base.ages)] == 0
    known = (origins >= history.forecast)[:, None] & (fixed | fresh)
    if not np.array_equal(state.forecast_ring[:, 0][known], anchors[known], equal_nan=True):
        raise ValueError("invalid tensor forecast_ring anchor")


def _validate_admission(
    *,
    state: CoupledState,
    base: EnsembleState,
    metadata: checkpoint.Metadata,
    history: _HistoryStarts,
) -> None:
    """Check active windows without treating retained samples after a reset as new evidence."""
    real = ~metadata.binary
    warm = real & np.isfinite(base.last)
    momentum = warm & (metadata.count > history.ewma)
    seeded: BoolArray = state.seed_count == state.seed_buffer.shape[1]
    # A sink can reject arbitrary extremes before its first accepted value.
    # Only real state and exogenous channels can be in startup quarantine.
    cold = ~np.isfinite(base.last)
    rejected = np.zeros_like(state.raw_count)
    if metadata.roles is not None:
        sink = real & (metadata.roles == ROLE_SINK)
        control = real & (metadata.roles == ROLE_CONTROL)
        rejected[sink] = state.raw_count[sink]
        if (
            np.any(state.quarantined[sink | control])
            or np.any(state.seed_count[control])
            or np.any(state.clipped[control])
            or np.any(state.clipped[sink] != state.rejected_extreme[sink])
            or np.any(state.trusted_count[sink] != base.packets[sink])
            or np.any(state.pending_count[sink])
        ):
            raise ValueError("inconsistent sink or control admissions")
    if np.any(cold & (state.clipped != rejected)) or np.any(
        cold & (state.rejected_extreme != rejected)
    ):
        raise ValueError("inconsistent rejected observations on a cold channel")
    if (
        np.any(state.raw_count - state.quarantined - state.rejected_extreme != base.packets * real)
        or np.any(state.clipped > state.raw_count - state.quarantined)
        or np.any(seeded & ~warm)
        or np.any(seeded != (state.trusted_count > 0))
        or np.any(~seeded & (state.seed_count != state.quarantined))
        or np.any(state.pending_count > state.rejected_extreme)
        or np.any((state.pending_count > 0) & ~seeded)
    ):
        raise ValueError("inconsistent coupled checkpoint admissions")

    # The seed count jumps to the full width at early acceptance. Only the
    # quarantined samples and the accepting report occupy the seed buffer.
    seed_used: IntArray = state.quarantined + seeded
    if np.any(seed_used > state.seed_buffer.shape[1]):
        raise ValueError("invalid tensor quarantined")
    seed_columns = np.arange(state.seed_buffer.shape[1], dtype=np.int64)
    seed_filled: BoolArray = seed_columns < seed_used[:, None]
    for name, values, expected in (
        ("ewma_fast", state.ewma_fast, momentum),
        ("ewma_slow", state.ewma_slow, momentum),
        ("buffer", state.buffer, seeded[:, None]),
        ("seed_buffer", state.seed_buffer, seed_filled),
    ):
        if np.any(np.isinf(values)) or np.any(np.isfinite(values) != expected):
            raise ValueError(f"invalid tensor {name}")
    for name, window, used in (
        ("trusted_buffer", state.trusted_buffer, state.trusted_count),
        ("pending_buffer", state.pending_buffer, state.pending_count),
    ):
        active: BoolArray = np.arange(window.shape[1], dtype=np.int64) < used[:, None]
        if (
            np.any(np.isinf(window))
            or not np.all(np.isfinite(window[active]))
            or np.any(np.isfinite(window[~seeded]))
        ):
            raise ValueError(f"invalid tensor {name}")

    # Older gate implementations used different seed scales, which persist
    # through migration. Only validate the seed rule for a full current history.
    if history.forecast:
        return
    roles = (
        metadata.roles if metadata.roles is not None else default_roles_for_binary(metadata.binary)
    )
    guarded = real & ((roles == ROLE_STATE) | (roles == ROLE_EXOGENOUS))
    if np.any(guarded & warm & (~seeded | (seed_used < _MIN_SEED_REPORTS))):
        raise ValueError("inconsistent startup quarantine for an admitted channel")
    for index in np.flatnonzero(seeded | (guarded & (seed_used >= _MIN_SEED_REPORTS))):
        j = int(index)
        reports = state.seed_buffer[j, : seed_used[j]]
        sink_channel = roles[j] == ROLE_SINK
        if sink_channel:
            value = float(reports[0])
            if abs(value) > _MAX_SINK_SEED:
                raise ValueError("invalid sink seed")
            seed = _Seed(first=value, scale=observation_scale(value=value), trusted=(value,))
        else:
            # Startup stops on the first eligible prefix, even for a channel
            # that has yet to release a report.
            seed = None
            for size in range(_MIN_SEED_REPORTS, len(reports) + 1):
                seed = _admitted_seed(
                    reports=reports[:size], full=size == state.seed_buffer.shape[1]
                )
                if seed is not None and size != len(reports):
                    raise ValueError("invalid startup quarantine past seed eligibility")
            if (seed is not None) != seeded[j]:
                raise ValueError("inconsistent coupled checkpoint seed eligibility")
            if seed is None:
                continue
        if state.reference_scale[j] < seed.scale:
            raise ValueError("invalid tensor reference_scale below seed scale")
        if seed.first != base.first[j] or (
            base.packets[j] == 1
            and (
                state.reference_scale[j] != seed.scale or not np.all(state.buffer[j] == seed.first)
            )
        ):
            raise ValueError("inconsistent coupled checkpoint seed")
        _validate_trusted_window(
            state=state, base=base, j=j, seed=seed, sink=bool(sink_channel), count=metadata.count
        )


def _validate_pending_window(
    *, state: CoupledState, base: EnsembleState, fusion: fs.FusionState
) -> None:
    """Pending reports leave the trusted location, scale and speed unchanged."""
    for j in np.flatnonzero(state.pending_count):
        values = state.trusted_buffer[j, : state.trusted_count[j]]
        location = sample_median(values=values)
        scale = float(state.reference_scale[j])
        radius, cap = _admission_limits(
            location=location,
            deviation=sample_median(values=values, center=location),
            scale=scale,
            speed=min(F64_MAX, float(fusion.step_speed[j]) * float(base.scale[j])),
            span=float(base.high[j]) - float(base.low[j]),
        )
        previous = None
        for sample in state.pending_buffer[j, : state.pending_count[j]]:
            value = float(sample)
            distance = abs(value - location)
            if not radius < distance <= cap or (
                previous is not None
                and (
                    (value > location) != (previous > location)
                    or abs(value - previous) > max(0.75 * distance, 4.0 * scale)
                )
            ):
                raise ValueError("inconsistent pending_buffer streak")
            previous = value


def _matches_short_window(
    *,
    short: FloatArray,
    trusted: FloatArray,
    total: int,
    start: int,
    anchor: float,
    sink: bool,
    scale_floor: float,
    packets: FloatArray,
) -> bool:
    """Replay the short ring from the seed or last confirmed shift.

    A later recovery can fill every slot from a single outlier. Only the
    last such fill within this ring can still be visible, and subsequent
    writes must agree with the corresponding raw trusted reports.
    """
    width = len(short)
    begin = max(start, total - width)
    expected = np.full_like(short, anchor)
    for i in range(begin, total):
        expected[i % width] = trusted[i % len(trusted)]
    if np.array_equal(expected, short):
        return True
    if sink:
        return False
    for i in range(total - 1, begin - 1, -1):
        value = float(trusted[i % len(trusted)])
        if short[i % width] != value:
            return False
        # A full recovery always emits its raw report. A clipped packet
        # at this position proves it was an ordinary single-slot write.
        if packets[i - total] != value:
            continue
        # Prior short-ring values came from the previous width-1 reports
        # or from the startup fill. A reset requires a genuine outlier.
        prior = [float(trusted[k % len(trusted)]) for k in range(max(start, i - width + 1), i)]
        if len(prior) < width - 1:
            prior.append(anchor)
        if not any(abs(value - old) > 0.15 * scale_floor for old in prior):
            continue
        if all(short[k % width] == value for k in range(total - width, i)):
            return True
    return False


def _matches_reference_scale(
    *, trusted: FloatArray, total: int, start: int, initial: float, scale: float, exact: bool
) -> bool:
    """Replay the monotone scale while the preceding trusted window is known."""
    expected = initial
    if total > len(trusted):
        # Earlier windows may have raised the scale before rollover.
        return all(
            scale >= REFERENCE_SCALE_FRACTION * abs(float(trusted[i % len(trusted)]))
            for i in range(max(start, total - len(trusted)), total)
        )
    for i in range(start, total):
        previous = trusted[:i]
        location = sample_median(values=previous)
        deviation = sample_median(values=previous, center=location)
        expected = min(
            F64_MAX,
            max(
                expected,
                REFERENCE_SCALE_FRACTION * abs(float(trusted[i])),
                REFERENCE_MAD_GAIN * deviation,
            ),
        )
    return scale == expected if exact else scale >= expected


def _validate_trusted_window(
    *, state: CoupledState, base: EnsembleState, j: int, seed: _Seed, sink: bool, count: int
) -> None:
    """Check the seed and packet witnesses still retained by the admission rings."""
    packets = int(base.packets[j])
    trusted = state.trusted_buffer[j]
    total = int(state.trusted_count[j])
    initial = len(seed.trusted)
    short = state.buffer[j]
    # The nine-packet ensemble window covers every possible fill in the
    # seven-entry short ring, including a partially filled startup window.
    raw = base.packet_buffer[j]
    indices = np.arange(max(0, packets - len(raw)), packets, dtype=np.int64)
    recent = raw[indices % len(raw)]
    pending = state.pending_buffer[j]
    rejected = int(state.rejected_extreme[j])
    clipped = int(state.clipped[j]) - rejected
    if clipped > packets - 1:
        raise ValueError("inconsistent clipping before startup")
    pending_used = int(np.count_nonzero(np.isfinite(pending)))
    if (
        (sink and pending_used)
        or pending_used > rejected + 1
        or np.any(~np.isfinite(pending[:pending_used]))
        or np.any(np.isfinite(trusted[1:]) & ~np.isfinite(trusted[:-1]))
    ):
        raise ValueError("inconsistent admission window occupancy")

    # A committed shift resets the counter to the size of a pending streak,
    # leaving inactive cells intact. A sink never commits such a shift.
    if total == initial + packets - 1:
        retained = max(0, total - len(trusted))
        if pending_used > rejected:
            raise ValueError("inconsistent pending_buffer before reanchor")
        if not np.array_equal(trusted[retained:initial], seed.trusted[retained:]) or np.any(
            np.isfinite(trusted[total:])
        ):
            raise ValueError("inconsistent trusted_buffer seed")
        overlap = packets if sink else packets - 1
        if not _matches_short_window(
            short=short,
            trusted=trusted,
            total=total,
            start=initial,
            anchor=seed.first,
            sink=sink,
            scale_floor=seed.scale,
            packets=recent,
        ):
            raise ValueError(
                "inconsistent sink admission rings" if sink else "inconsistent admission buffer"
            )
        if not _matches_reference_scale(
            trusted=trusted,
            total=total,
            start=initial,
            initial=seed.scale,
            scale=float(state.reference_scale[j]),
            exact=True,
        ):
            raise ValueError("inconsistent reference_scale and trusted_buffer after admission")
    else:
        streak = min(
            total,
            pending_used,
            rejected - int(state.pending_count[j]) + 1,
        )
        if (
            sink
            or packets < 2
            or streak < 1
            or total > packets - 2 + streak
            or (packets <= WARM_LABELS and streak < 2)
            or not np.all(np.isfinite(trusted[:initial]))
        ):
            raise ValueError("inconsistent trusted_count after startup")
        # Try each possible size of the last committed streak. Subsequent
        # rejections may have replaced a prefix of the pending reports.
        for size in range(streak, 0, -1):
            at_shift = packets - (total - size)
            if at_shift < 2 or (size == 1 and at_shift <= WARM_LABELS):
                continue
            if np.count_nonzero(np.isfinite(trusted)) > max(total, initial + at_shift - 2):
                continue
            retained = max(total - len(trusted), rejected - (size - 1))
            if not np.array_equal(trusted[retained:size], pending[retained:size]):
                continue
            lag = total - size
            if lag < len(recent) and recent[-lag - 1] != trusted[size - 1]:
                continue
            if not _matches_short_window(
                short=short,
                trusted=trusted,
                total=total,
                start=size,
                anchor=float(trusted[size - 1]),
                sink=False,
                scale_floor=seed.scale,
                packets=recent,
            ):
                continue
            floor = seed.scale
            if total <= len(trusted):
                median = sample_median(values=trusted[:size])
                floor = max(floor, REFERENCE_SCALE_FRACTION * abs(median))
                if at_shift == 2:
                    location = sample_median(values=np.asarray(seed.trusted))
                    floor = max(
                        floor, abs(scaled_delta(value=median, reference=location, factor=0.1))
                    )
            if _matches_reference_scale(
                trusted=trusted,
                total=total,
                start=size,
                initial=floor,
                scale=float(state.reference_scale[j]),
                exact=at_shift == 2,
            ):
                overlap = total - size + 1
                break
        else:
            raise ValueError("inconsistent admission buffer after reanchor")

    # The ensemble receives ordered admitted values, which can differ from
    # the raw trusted values only when a state or exogenous report was clipped.
    overlap = min(overlap, len(trusted))
    if not overlap:
        return
    if overlap > len(recent):
        span = len(base.stamps)
        rows = np.arange(max(0, count - span), count, dtype=np.int64) % span
        observed = base.history[rows[base.ages[rows, j] == 0], j]
        if len(observed) > len(recent):
            recent = observed
    overlap = min(overlap, len(recent))
    slots = np.arange(total - overlap, total, dtype=np.int64) % len(trusted)
    differences = int(np.count_nonzero(trusted[slots] != recent[-overlap:]))
    # The first packet is a seed, never a clipped trusted update.
    unseen = max(0, packets - 1 - overlap)
    if not differences <= clipped <= differences + unseen:
        raise ValueError("inconsistent trusted_buffer and admitted packets")
