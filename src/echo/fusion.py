"""Cross-channel state fusion for ECHO.

Maintains a bounded, online, domain-agnostic live state estimate ``xhat`` for
every registered channel so ``CoupledForecaster.predict`` stays grounded in
all live channels even when one or more sensors stop reporting.

For every real channel ``j``:
- When an accepted observation arrives, ``xhat[j]`` snaps to the measurement
  and two compact ``O(d)`` RLS heads update from the observed transition:
  1. A damped per-minute dynamics head predicting the normalized rate of change
     ``(dx_j / dt) / scale_j`` from all other live channels (other binary
     actuator states, scale-matched real gradients ``(u_k - xhat_j) / scale_j``,
     general real levels, 10-minute real velocities, and channel ``j``'s own
     damping term constrained ``<= -MIN_DAMP`` for BIBO stability).
  2. A cross-channel equilibrium head predicting channel ``j``'s normalized
     level strictly from all other live real channels.
- When channel ``j`` is silent, ``xhat[j]`` propagates forward every minute by
  combining the bounded rate step with a gentle restoring pull toward the
  cross-channel equilibrium (only when at least one other real channel is
  fresh), clamped within a disclosed safety envelope around the channel's
  observed range.

Everything is schema-agnostic (no hardcoded sensor names, units, or physics
constants), strictly bounded in memory (``O(d^3)`` precision tensors over fixed
slot capacity ``d``), and deterministic across Python and Numba backends.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from echo._numeric import dot, rls_step

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]

_RING_SPAN = 16
_VEL_LAG = 10
_BIN_LAG_LO = 4
_BIN_LAG_HI = 12  # lags 4..12 (centered at 8m) capture physical actuator-to-sensor lag
_RATE_RIDGE = 20.0
_EQ_RIDGE = 5.0
_RATE_HALF_LIFE = 4320.0  # 3-day forgetting for rate dynamics
_EQ_HALF_LIFE = 10080.0  # 7-day forgetting for cross-channel level equilibrium
_MIN_DAMP = 0.002  # minimum self-damping (500-min time constant floor)
_EQ_PULL = 0.006  # gentle equilibrium restoring pull during silence (~167-min tau)
_MAX_RATE_SCALE = 0.15  # cap |dx/dt| <= 0.15 * scale per minute
_WARM_LABELS = 60  # minimum observations before propagating a silent channel
_FRESH_AGE = 90  # max age (min) for another real channel to count as fresh
_MAX_TRAIN_DT = 60  # max gap (min) used to train the rate head
_EQ_STRIDE = 5  # train equilibrium head every 5 minutes on fresh reports

STATE_FIELDS = (
    "xhat",
    "rate_weights",
    "rate_precision",
    "eq_weights",
    "eq_precision",
    "rate_labels",
    "eq_labels",
    "ring",
    "ring_stamps",
    "phi_acc",
    "dt_acc",
    "last_obs",
    "last_time",
)
"""Canonical field order used for checkpointing and Numba tuple packing."""

CHECKPOINT_KEYS: dict[str, str] = {
    name: (
        "rW"
        if name == "rate_weights"
        else "rP"
        if name == "rate_precision"
        else "eW"
        if name == "eq_weights"
        else "eP"
        if name == "eq_precision"
        else name
    )
    for name in STATE_FIELDS
}


def n_rate_features(d: int) -> int:
    """Feature width of the per-channel rate head for slot capacity ``d``."""
    return 2 * d + 2


def n_eq_features(d: int) -> int:
    """Feature width of the per-channel equilibrium head for slot capacity ``d``."""
    return d + 1


@dataclass(slots=True)
class FusionState:
    """Mutable, array-only state of the cross-channel state fusion layer."""

    xhat: FloatArray  # (d,) current fused live state estimate
    rate_weights: FloatArray  # (d, 2*d + 2) per-channel rate RLS weights
    rate_precision: FloatArray  # (d, 2*d + 2, 2*d + 2) rate RLS precision
    eq_weights: FloatArray  # (d, d + 1) cross-channel equilibrium RLS weights
    eq_precision: FloatArray  # (d, d + 1, d + 1) equilibrium RLS precision
    rate_labels: IntArray  # (d,) int64 rate training updates
    eq_labels: IntArray  # (d,) int64 equilibrium training updates
    ring: FloatArray  # (16, d) recent fused state ring for 10-min velocities
    ring_stamps: IntArray  # (16,) int64 minute stamp for each ring row
    phi_acc: FloatArray  # (d, 2*d + 2) integrated rate features since last obs
    dt_acc: IntArray  # (d,) int64 minutes elapsed since last obs
    last_obs: FloatArray  # (d,) last accepted observation per channel
    last_time: IntArray  # (d,) int64 minute of last accepted observation (-1 = none)


def allocate_state(d: int) -> FusionState:
    """Allocate a fresh bounded fusion state for capacity ``d``."""
    nf_r = n_rate_features(d)
    nf_e = n_eq_features(d)
    rate_precision = np.zeros((d, nf_r, nf_r), dtype=np.float64)
    eq_precision = np.zeros((d, nf_e, nf_e), dtype=np.float64)
    for j in range(d):
        np.fill_diagonal(rate_precision[j], 1.0 / _RATE_RIDGE)
        np.fill_diagonal(eq_precision[j], 1.0 / _EQ_RIDGE)
    return FusionState(
        xhat=np.full(d, np.nan, dtype=np.float64),
        rate_weights=np.zeros((d, nf_r), dtype=np.float64),
        rate_precision=rate_precision,
        eq_weights=np.zeros((d, nf_e), dtype=np.float64),
        eq_precision=eq_precision,
        rate_labels=np.zeros(d, dtype=np.int64),
        eq_labels=np.zeros(d, dtype=np.int64),
        ring=np.full((_RING_SPAN, d), np.nan, dtype=np.float64),
        ring_stamps=np.full(_RING_SPAN, -1, dtype=np.int64),
        phi_acc=np.zeros((d, nf_r), dtype=np.float64),
        dt_acc=np.zeros(d, dtype=np.int64),
        last_obs=np.full(d, np.nan, dtype=np.float64),
        last_time=np.full(d, -1, dtype=np.int64),
    )


def state_arrays(state: FusionState) -> dict[str, npt.NDArray[np.generic]]:
    """Field name -> array view, in :data:`STATE_FIELDS` order."""
    return {name: getattr(state, name) for name in STATE_FIELDS}


def seed_from_base(
    state: FusionState,
    last: FloatArray,
    last_time: FloatArray,
) -> None:
    """Initialize a fresh fusion state's anchors from a migrated base checkpoint."""
    d = len(last)
    for j in range(d):
        if np.isfinite(last[j]):
            state.xhat[j] = float(last[j])
            state.last_obs[j] = float(last[j])
            if np.isfinite(last_time[j]):
                state.last_time[j] = int(last_time[j])


def retire_slot(state: FusionState, j: int) -> None:
    """Clear slot ``j`` as both a target and a cross-channel predictor."""
    d = state.xhat.shape[0]
    nf_r = n_rate_features(d)
    nf_e = n_eq_features(d)
    state.xhat[j] = np.nan
    state.rate_weights[j, :] = 0.0
    state.rate_precision[j, :, :] = 0.0
    np.fill_diagonal(state.rate_precision[j], 1.0 / _RATE_RIDGE)
    state.eq_weights[j, :] = 0.0
    state.eq_precision[j, :, :] = 0.0
    np.fill_diagonal(state.eq_precision[j], 1.0 / _EQ_RIDGE)
    state.rate_labels[j] = 0
    state.eq_labels[j] = 0
    state.ring[:, j] = np.nan
    state.phi_acc[j, :] = 0.0
    state.dt_acc[j] = 0
    state.last_obs[j] = np.nan
    state.last_time[j] = -1
    # Clear retired slot's predictor columns in all other targets
    for col in (1 + j, 1 + d + j):
        if col < nf_r:
            state.rate_weights[:, col] = 0.0
            state.rate_precision[:, col, :] = 0.0
            state.rate_precision[:, :, col] = 0.0
            state.rate_precision[:, col, col] = 1.0 / _RATE_RIDGE
            state.phi_acc[:, col] = 0.0
    ecol = 1 + j
    if ecol < nf_e:
        state.eq_weights[:, ecol] = 0.0
        state.eq_precision[:, ecol, :] = 0.0
        state.eq_precision[:, :, ecol] = 0.0
        state.eq_precision[:, ecol, ecol] = 1.0 / _EQ_RIDGE


def step(
    safe: FloatArray,
    t: int,
    binary: BoolArray,
    first: FloatArray,
    scale: FloatArray,
    low: FloatArray,
    high: FloatArray,
    s: FusionState,
) -> FloatArray:
    """One integer-minute cross-channel state fusion step.

    ``safe`` is the admitted observation vector (nan where silent/unsupported).
    Updates ``s.xhat`` in place and returns it.
    """
    d = len(safe)
    nf_r = n_rate_features(d)
    own_pos = nf_r - 1
    nf_e = n_eq_features(d)
    forget_r = float(math.exp(-math.log(2.0) / _RATE_HALF_LIFE))
    forget_e = float(math.exp(-math.log(2.0) / _EQ_HALF_LIFE))

    # 1. Initialize newly seen channels and build live cross-channel state
    live = np.empty(d, dtype=np.float64)
    fresh_real = np.zeros(d, dtype=np.bool_)
    n_fresh_real = 0
    for j in range(d):
        v = safe[j]
        if np.isfinite(v) and not np.isfinite(s.xhat[j]):
            s.xhat[j] = v
            s.last_obs[j] = v
            s.last_time[j] = t
        live[j] = v if np.isfinite(v) else s.xhat[j]
        if not binary[j] and np.isfinite(live[j]):
            is_fresh = bool(np.isfinite(v)) or (
                s.last_time[j] >= 0 and (t - int(s.last_time[j])) <= _FRESH_AGE
            )
            fresh_real[j] = is_fresh
            if is_fresh:
                n_fresh_real += 1

    # Precompute normalized levels, 10-minute real velocities, and lagged binary duty cycles
    prev_t = t - _VEL_LAG
    prev_slot = prev_t % _RING_SPAN
    has_prev = prev_t >= 0 and int(s.ring_stamps[prev_slot]) == prev_t
    z_all = np.zeros(d, dtype=np.float64)
    dz_all = np.zeros(d, dtype=np.float64)
    blag_all = np.zeros(d, dtype=np.float64)
    for j in range(d):
        lv = live[j]
        if binary[j]:
            bsum = 0.0
            bcnt = 0
            for lag in range(_BIN_LAG_LO, _BIN_LAG_HI + 1):
                at = t - lag
                if at >= 0:
                    sl = at % _RING_SPAN
                    if int(s.ring_stamps[sl]) == at and np.isfinite(s.ring[sl, j]):
                        bsum += float(s.ring[sl, j])
                        bcnt += 1
            blag_all[j] = (bsum / bcnt) if bcnt > 0 else (float(lv) if np.isfinite(lv) else 0.0)
        elif np.isfinite(lv) and np.isfinite(first[j]) and scale[j] > 0.0:
            z_all[j] = math.asinh((lv - float(first[j])) / float(scale[j])) / 3.0
            if has_prev and np.isfinite(s.ring[prev_slot, j]):
                dz_all[j] = math.asinh((lv - float(s.ring[prev_slot, j])) / float(scale[j]))

    phi_r = np.zeros(nf_r, dtype=np.float64)
    phi_e = np.zeros(nf_e, dtype=np.float64)

    # 2. Update each channel
    for j in range(d):
        v = safe[j]
        if binary[j]:
            if np.isfinite(v):
                s.xhat[j] = v
                s.last_obs[j] = v
                s.last_time[j] = t
            continue
        if not np.isfinite(s.xhat[j]) or not np.isfinite(first[j]) or scale[j] <= 0.0:
            continue

        sc_j = float(scale[j])
        fi_j = float(first[j])
        xh_j = float(s.xhat[j])

        # Build feature vectors strictly excluding channel j from cross slots
        phi_r[0] = 1.0
        phi_e[0] = 1.0
        for k in range(d):
            if k == j or not np.isfinite(live[k]):
                phi_r[1 + k] = 0.0
                phi_r[1 + d + k] = 0.0
                phi_e[1 + k] = 0.0
                continue
            lv = float(live[k])
            if binary[k]:
                phi_r[1 + k] = lv
                phi_r[1 + d + k] = blag_all[k]
                phi_e[1 + k] = 0.0
            else:
                if np.isfinite(first[k]) and scale[k] > 0.0:
                    sc_k = float(scale[k])
                    fi_k = float(first[k])
                    if (
                        abs(fi_k - fi_j) <= 10.0 * sc_j
                        and sc_k <= 5.0 * sc_j
                        and sc_j <= 5.0 * sc_k
                    ):
                        phi_r[1 + k] = math.asinh((lv - xh_j) / sc_j) / 3.0
                    else:
                        phi_r[1 + k] = z_all[k]
                else:
                    phi_r[1 + k] = 0.0
                phi_r[1 + d + k] = dz_all[k]
                phi_e[1 + k] = z_all[k]
        phi_r[own_pos] = math.asinh((xh_j - fi_j) / sc_j) / 3.0

        # Predict 1-minute rate with stability damping constraint
        rate = 0.0
        if int(s.rate_labels[j]) >= _WARM_LABELS:
            acc = 0.0
            for k in range(nf_r):
                wk = float(s.rate_weights[j, k])
                if k == own_pos and wk > -_MIN_DAMP:
                    wk = -_MIN_DAMP
                acc += wk * float(phi_r[k])
            rate = acc * sc_j
            cap = _MAX_RATE_SCALE * sc_j
            if rate > cap:
                rate = cap
            elif rate < -cap:
                rate = -cap

        # Predict cross-channel equilibrium level (only if >= 1 other real channel is fresh)
        n_fresh_other = n_fresh_real - (1 if fresh_real[j] else 0)
        z_eq = xh_j
        has_eq = False
        if int(s.eq_labels[j]) >= _WARM_LABELS and n_fresh_other >= 1:
            se = dot(s.eq_weights[j], phi_e)
            if se > 2.5:
                se = 2.5
            elif se < -2.5:
                se = -2.5
            z_eq = fi_j + sc_j * math.sinh(se * 3.0)
            has_eq = True

        s.phi_acc[j] += phi_r
        s.dt_acc[j] += 1

        if np.isfinite(v):
            dt = int(s.dt_acc[j])
            if 1 <= dt <= _MAX_TRAIN_DT and np.isfinite(s.last_obs[j]):
                avg_rate_n = ((float(v) - float(s.last_obs[j])) / dt) / sc_j
                if abs(avg_rate_n) <= _MAX_RATE_SCALE:
                    rls_step(
                        s.rate_weights[j],
                        s.rate_precision[j],
                        s.phi_acc[j] / dt,
                        avg_rate_n,
                        forget_r,
                        error_clip=_MAX_RATE_SCALE,
                    )
                    if float(s.rate_weights[j, own_pos]) > -_MIN_DAMP:
                        s.rate_weights[j, own_pos] = -_MIN_DAMP
                    s.rate_labels[j] += 1
            if t % _EQ_STRIDE == 0 and n_fresh_other >= 1:
                tgt_e = math.asinh((float(v) - fi_j) / sc_j) / 3.0
                rls_step(
                    s.eq_weights[j],
                    s.eq_precision[j],
                    phi_e,
                    tgt_e,
                    forget_e,
                    error_clip=1.0,
                )
                s.eq_labels[j] += 1
            s.xhat[j] = float(v)
            s.last_obs[j] = float(v)
            s.last_time[j] = t
            s.phi_acc[j, :] = 0.0
            s.dt_acc[j] = 0
        else:
            nx = xh_j + rate
            if has_eq:
                nx += _EQ_PULL * (z_eq - nx)
            lo_b = float(low[j]) - 4.0 * sc_j if np.isfinite(low[j]) else xh_j - 4.0 * sc_j
            hi_b = float(high[j]) + 4.0 * sc_j if np.isfinite(high[j]) else xh_j + 4.0 * sc_j
            if nx < lo_b:
                nx = lo_b
            elif nx > hi_b:
                nx = hi_b
            s.xhat[j] = nx
            if int(s.dt_acc[j]) > _MAX_TRAIN_DT:
                s.phi_acc[j, :] = 0.0

    slot = t % _RING_SPAN
    s.ring[slot] = s.xhat
    s.ring_stamps[slot] = t
    return s.xhat
