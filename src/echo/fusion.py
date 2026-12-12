"""Cross-channel state fusion for ECHO.

Maintains a bounded, online, domain-agnostic live state estimate ``xhat`` for
every registered channel so ``CoupledForecaster.predict`` stays grounded in
all live channels even when one or more sensors stop reporting.

For every real channel ``j``:
- When an accepted observation arrives, ``xhat[j]`` snaps to the measurement
  and two compact ``O(d)`` RLS heads update from the observed transition:
  1. A damped per-step dynamics head predicting the normalized rate of change
     ``(dx_j / dt) / scale_j`` from all other live channels (other binary
     actuator states, scale-matched real gradients ``(u_k - xhat_j) / scale_j``,
     general real levels, 10-step real velocities, and channel ``j``'s own
     damping term constrained ``<= -MIN_DAMP`` for BIBO stability), with an
     adaptive rate cap scaled to observed per-step speed across cadences.
  2. A linear cross-channel equilibrium head predicting channel ``j``'s
     normalized level strictly from all other live real channels, alongside
     online out-of-sample skill tracking.
- When channel ``j`` is silent, ``xhat[j]`` propagates forward every step by
  combining the bounded rate step with a cadence- and skill-adaptive restoring
  pull toward the clamped cross-channel equilibrium (only when at least one
  other real channel is fresh), bounded inside an asymmetric safety envelope
  that tightens automatically when a channel hugs a physical floor or ceiling.

Everything is schema-agnostic (no hardcoded sensor names, units, or physics
constants), strictly bounded in memory (``O(d^3)`` precision tensors over fixed
slot capacity ``d``), and deterministic across Python and Numba backends.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from echo import _fast as _acceleration
from echo._numeric import dot, matvec_rows, rls_step, safe_hypot
from echo.ensemble import (
    ROLE_CONTROL,
    ROLE_EXOGENOUS,
    ROLE_SINK,
    ROLE_STATE,
    can_drive,
    default_roles_for_binary,
)

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]
UInt8Array = npt.NDArray[np.uint8]

_RING_SPAN = 16
LAGS: IntArray = np.array([5, 10, 15, 20, 30, 40, 60, 90, 120, 180, 240, 480], dtype=np.int64)
"""Standard counterfactual rollout horizons (steps ahead) for ``predict_from``."""
_VEL_LAG = 10
_BIN_LAG_LO = 4
_BIN_LAG_HI = 12  # lags 4..12 (centered at 8m) capture physical actuator-to-sensor lag
_RATE_RIDGE = 20.0
_EQ_RIDGE = 5.0
_RATE_HALF_LIFE = 4320.0  # 3-day forgetting for rate dynamics
_EQ_HALF_LIFE = 10080.0  # 7-day forgetting for cross-channel level equilibrium
_MIN_DAMP = 0.002  # minimum self-damping (500-min time constant floor)
_EQ_PULL = 0.006  # baseline equilibrium restoring pull during silence (~167-step tau)
_EQ_PULL_MAX = 0.35  # upper cap on adaptive equilibrium pull for actuated/dynamic channels
_STATIC_PULL_MAX = 0.92  # upper cap for proven unactuated algebraic sensor arrays
_ACT_GUARD = 0.04  # control-weight share above which static override is fully throttled
_BIN_ACT_GUARD = _ACT_GUARD  # backward-compatible alias
_REF_STEP_FRAC = 0.006  # reference 1-min step fraction of observed range
_SKILL_BOOST_LO = 0.78  # eq skill threshold above which equilibrium pull accelerates
_MAX_RATE_SCALE = 0.15  # baseline cap |dx/dt| <= 0.15 * scale per step
_MAX_RATE_CAP = 50.0  # hard ceiling on adaptive normalized rate cap
_EQ_LIN_CAP = 200.0 / 3.0  # linear equilibrium feature/target saturation cap
_SPEED_ALPHA = 0.02  # EWMA rate for per-step normalized movement speed
_MEAN_ALPHA = 0.002  # slow EWMA rate (~500-step window) for local eq_mad and boundary skew
_EQ_STAT_ALPHA = 0.02  # EWMA rate for out-of-sample equilibrium skill tracking
_POS_LO_TIGHT = 0.22  # mean-position threshold for tight physical lower floor
_POS_HI_TIGHT = 0.78  # mean-position threshold for tight physical upper ceiling
_POS_BLEND_SPAN = 0.18  # smooth transition width from tight boundary to full headroom
_MIN_BOUND_MULT = 0.02  # floor/ceiling margin multiplier when distribution hugs a boundary
_WARM_LABELS = 60  # minimum observations before propagating a silent channel
_FRESH_AGE = 90  # max age (min) for another real channel to count as fresh
_MAX_TRAIN_DT = 60  # max gap (min) used to train the rate head
_EQ_STRIDE = 5  # train equilibrium head every 5 minutes on fresh reports
_SHADOW_HORIZON = 30  # live shadow-blackout episode length for online predictability gating
_SHADOW_MIN_AGE = 5  # minimum shadow age before scoring against Frozen hold
_SHADOW_WARM = 60  # minimum scored shadow ticks before activating predictability shrinkage
_SHADOW_ALPHA = 0.005  # EWMA rate for online shadow blackout vs Frozen MAE
_SHADOW_FULL_SKILL = 0.20  # shadow gain vs Frozen above which full propagation trust applies
SHADOW_AGES: tuple[int, ...] = (5, 15, 45, 135)
"""Ages of the single-channel shadow-blackout error checkpoints behind ``Rollout.uncertainty``.

Each channel's shadow is blacked out alone while every other channel keeps its
live observations, so these errors do not measure joint open-loop error.
"""
_SHADOW_LONG_HORIZON = SHADOW_AGES[-1]
_SHADOW_AGE_ALPHA = 0.05  # EWMA rate for multi-age observational shadow MAE
_SETTLE_WIN = 10  # consecutive small-delta ticks confirming rollout steady state
_DEFAULT_HARD_MAX_STEPS = 100_000  # safety ceiling when max_steps is None on non-settling holds
_DIST_P_STAY_ON = 0.95  # sticky Markov P(z_t=1 | z_{t-1}=1)
_DIST_P_ONSET = 0.02  # sticky Markov P(z_t=1 | z_{t-1}=0)
_DIST_SCALE_ALPHA = 0.015  # slow EWMA rate for normal-regime innovation scale
_DIST_DRIFT_ALPHA = 0.25  # EWMA rate for inferred unmodeled drift during disturbance
_DIST_DRIFT_DECAY = 0.80  # decay rate for inferred drift when returning to normal
_DIST_ROLLOUT_MIN_PROB = 0.25  # minimum posterior before propagating drift into rollouts
_DIST_GATE_LO = 0.50  # disturbance posterior below which learning weight is 1.0
_DIST_GATE_HI = 0.85  # disturbance posterior at/above which learning weight is 0.0
_DIST_CTRL_NOVELTY = 0.60  # control-transition Rayleigh novelty floor (share of unvisited prior)
_DIST_CTRL_VIS_GAIN = 0.45  # onset epistemic speed multiplier for visited control transitions
_DIST_CTRL_EPI_GAIN = 1.25  # onset epistemic cap multiplier for genuinely novel control steps
_DIST_PRED_RATE_TOL = 0.25  # relative tolerance on predicted rate magnitude
_DIST_CUSUM_SLACK = 1.0  # signed CUSUM deadzone in units of sigma0 (1 MAD)
_DIST_CUSUM_Z_CAP = 3.0  # per-tick standardized innovation clamp for CUSUM
_DIST_CUSUM_ALARM = 9.0  # signed CUSUM alarm threshold
_DIST_CUSUM_CAP = 12.0  # signed CUSUM saturation ceiling for fast post-drift recovery
DIST_CUSUM_CAP = _DIST_CUSUM_CAP
"""Public alias: checkpoint validation bounds restored CUSUM statistics by this cap."""
_DIST_BIAS_ALPHA = 0.02  # EWMA rate of the CUSUM innovation reference (absorbs steady model bias)
_DIST_BIAS_CLIP = 3.0  # innovation clip (in sigma0) when updating the CUSUM reference
_EPI_NOVELTY_FLOOR = 0.1  # per-feature control novelty q/(p0*|phi|^2) treated as visited
_CTRL_CAP_GAIN = 5.0  # rate-cap multiple of summed control gains
_CTRL_NOVELTY_GAIN = 3.0  # novel-control tolerance: prior-gain multiples per unit novelty excess
_CTRL_NOVELTY_HOLD = 0.04  # novelty excess above which the disturbance reference stops adapting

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
    "step_speed",
    "obs_mean",
    "eq_err",
    "eq_mad",
    "shadow_xhat",
    "shadow_anchor",
    "shadow_age",
    "shadow_err",
    "shadow_frz",
    "shadow_count",
    "shadow_long_xhat",
    "shadow_long_age",
    "shadow_age_err",
    "shadow_age_count",
    "dist_prob",
    "dist_drift",
    "dist_scale",
    "dist_count",
    "dist_cusum_pos",
    "dist_cusum_neg",
    "dist_bias",
)
"""Canonical field order used for checkpointing and Numba tuple packing."""

OPTIONAL_V3_FIELDS: frozenset[str] = frozenset(
    (
        "step_speed",
        "obs_mean",
        "eq_err",
        "eq_mad",
        "shadow_xhat",
        "shadow_anchor",
        "shadow_age",
        "shadow_err",
        "shadow_frz",
        "shadow_count",
        "shadow_long_xhat",
        "shadow_long_age",
        "shadow_age_err",
        "shadow_age_count",
        "dist_prob",
        "dist_drift",
        "dist_scale",
        "dist_count",
        "dist_cusum_pos",
        "dist_cusum_neg",
        "dist_bias",
    )
)
"""Fields added after initial v3 release; default-filled when loading v3 checkpoints."""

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


def disturbance_learning_weight(p: float) -> float:
    """Automatic selective learning weight in ``[0, 1]`` from disturbance posterior ``p``.

    Returns ``1.0`` for ``p <= 0.5`` (zero impact on clean data), linearly
    decays to ``0.0`` over ``[0.5, 0.85]``, and holds ``0.0`` for ``p >= 0.85``
    to protect learned dynamics from unmodeled disturbances.
    """
    if p <= _DIST_GATE_LO:
        return 1.0
    if p >= _DIST_GATE_HI:
        return 0.0
    return (_DIST_GATE_HI - p) / (_DIST_GATE_HI - _DIST_GATE_LO)


@dataclass(frozen=True, slots=True)
class DisturbanceEstimate:
    """Online inferred latent disturbance estimate for one real state channel."""

    probability: float
    drift: float
    active: bool
    innovation_scale: float


@dataclass(frozen=True, slots=True)
class LinearDynamics:
    """Local discrete-time analytical linearization ``x_{t+1} = A x_t + B u_t + c``."""

    A: FloatArray
    B: FloatArray
    c: FloatArray
    x0: FloatArray
    u0: FloatArray
    state_names: tuple[str, ...]
    control_names: tuple[str, ...]

    def impulse_response(self, steps: int) -> FloatArray:
        """Return ``A^k B`` for ``k = 0 .. steps - 1`` with shape ``(steps, n_s, n_u)``."""
        if isinstance(steps, bool) or int(steps) != steps or int(steps) < 0:
            raise ValueError("steps must be a non-negative integer")
        n = int(steps)
        n_s, n_u = self.B.shape
        out = np.zeros((n, n_s, n_u), dtype=np.float64)
        if n == 0 or n_s == 0 or n_u == 0:
            return out
        cur = self.B.copy()
        out[0] = cur
        for k in range(1, n):
            cur = self.A @ cur
            out[k] = cur
        return out

    def step_response(self, steps: int) -> FloatArray:
        """Cumulative sensitivity ``sum_{m=0}^k A^m B`` with shape ``(steps, n_s, n_u)``."""
        ir = self.impulse_response(steps)
        if ir.shape[0] == 0:
            return ir
        return np.cumsum(ir, axis=0)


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
    step_speed: FloatArray  # (d,) EWMA of |dv/dt| / scale for cadence adaptation
    obs_mean: FloatArray  # (d,) slow EWMA of live values for asymmetric boundary detection
    eq_err: FloatArray  # (d,) EWMA of out-of-sample equilibrium prediction |error|
    eq_mad: FloatArray  # (d,) EWMA of target |deviation from obs_mean| in eq space
    shadow_xhat: FloatArray  # (d,) live single-channel shadow blackout state
    shadow_anchor: FloatArray  # (d,) frozen anchor at start of current shadow episode
    shadow_age: IntArray  # (d,) int64 steps elapsed in current shadow episode
    shadow_err: FloatArray  # (d,) EWMA of shadow blackout |error|
    shadow_frz: FloatArray  # (d,) EWMA of shadow Frozen |error|
    shadow_count: IntArray  # (d,) int64 scored shadow ticks
    shadow_long_xhat: FloatArray  # (d,) long single-channel blackout probe (peers observed)
    shadow_long_age: IntArray  # (d,) int64 steps elapsed in long shadow episode
    shadow_age_err: FloatArray  # (d, 4) EWMA |error| at SHADOW_AGES=(5, 15, 45, 135)
    shadow_age_count: IntArray  # (d, 4) int64 scored samples per shadow age
    dist_prob: FloatArray  # (d,) latent disturbance posterior p_i(t) in [0, 1]
    dist_drift: FloatArray  # (d,) inferred unmodeled per-step drift rate (physical units)
    dist_scale: FloatArray  # (d,) adaptive normal-regime 1-step innovation scale
    dist_count: IntArray  # (d,) int64 disturbance filter updates
    dist_cusum_pos: FloatArray  # (d,) positive signed CUSUM statistic
    dist_cusum_neg: FloatArray  # (d,) negative signed CUSUM statistic
    dist_bias: FloatArray  # (d,) slow EWMA reference of the rate innovation (CUSUM baseline)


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
        step_speed=np.zeros(d, dtype=np.float64),
        obs_mean=np.full(d, np.nan, dtype=np.float64),
        eq_err=np.zeros(d, dtype=np.float64),
        eq_mad=np.zeros(d, dtype=np.float64),
        shadow_xhat=np.full(d, np.nan, dtype=np.float64),
        shadow_anchor=np.full(d, np.nan, dtype=np.float64),
        shadow_age=np.zeros(d, dtype=np.int64),
        shadow_err=np.zeros(d, dtype=np.float64),
        shadow_frz=np.zeros(d, dtype=np.float64),
        shadow_count=np.zeros(d, dtype=np.int64),
        shadow_long_xhat=np.full(d, np.nan, dtype=np.float64),
        shadow_long_age=np.zeros(d, dtype=np.int64),
        shadow_age_err=np.zeros((d, len(SHADOW_AGES)), dtype=np.float64),
        shadow_age_count=np.zeros((d, len(SHADOW_AGES)), dtype=np.int64),
        dist_prob=np.zeros(d, dtype=np.float64),
        dist_drift=np.zeros(d, dtype=np.float64),
        dist_scale=np.zeros(d, dtype=np.float64),
        dist_count=np.zeros(d, dtype=np.int64),
        dist_cusum_pos=np.zeros(d, dtype=np.float64),
        dist_cusum_neg=np.zeros(d, dtype=np.float64),
        dist_bias=np.zeros(d, dtype=np.float64),
    )


def state_arrays(state: FusionState) -> dict[str, npt.NDArray[np.generic]]:
    """Field name -> array view, in :data:`STATE_FIELDS` order."""
    return {name: getattr(state, name) for name in STATE_FIELDS}


_1D_FIELDS: tuple[str, ...] = (
    "xhat",
    "rate_labels",
    "eq_labels",
    "dt_acc",
    "last_obs",
    "last_time",
    "step_speed",
    "obs_mean",
    "eq_err",
    "eq_mad",
    "shadow_xhat",
    "shadow_anchor",
    "shadow_age",
    "shadow_err",
    "shadow_frz",
    "shadow_count",
    "shadow_long_xhat",
    "shadow_long_age",
    "dist_prob",
    "dist_drift",
    "dist_scale",
    "dist_count",
    "dist_cusum_pos",
    "dist_cusum_neg",
    "dist_bias",
)


def resize_state(state: FusionState, new_capacity: int) -> FusionState:
    """Allocate a larger :class:`FusionState` preserving all existing slots and feature blocks."""
    old_d = len(state.xhat)
    if new_capacity <= old_d:
        raise ValueError(f"new_capacity ({new_capacity}) must exceed current capacity ({old_d})")
    new_d = new_capacity
    new = allocate_state(new_d)
    new.ring_stamps[:] = state.ring_stamps
    new.ring[:, :old_d] = state.ring
    src_arrays = state_arrays(state)
    dst_arrays = state_arrays(new)
    for field_name in _1D_FIELDS:
        dst_arrays[field_name][:old_d] = src_arrays[field_name]
    new.shadow_age_err[:old_d, :] = state.shadow_age_err
    new.shadow_age_count[:old_d, :] = state.shadow_age_count
    # Equilibrium heads (nf_e = d + 1): bias + channel slots 0..old_d-1 (no shift)
    new.eq_weights[:old_d, : 1 + old_d] = state.eq_weights
    new.eq_precision[:old_d, : 1 + old_d, : 1 + old_d] = state.eq_precision
    # Rate heads (nf_r = 2 * d + 2): exact 3-block remap
    # [0 .. 1+d) = bias + levels, [1+d .. 1+2*d) = velocities/lagged binary, [2*d+1] = own_pos
    old_blocks = (
        slice(0, 1 + old_d),
        slice(1 + old_d, 1 + 2 * old_d),
        slice(2 * old_d + 1, 2 * old_d + 2),
    )
    new_blocks = (
        slice(0, 1 + old_d),
        slice(1 + new_d, 1 + new_d + old_d),
        slice(2 * new_d + 1, 2 * new_d + 2),
    )
    for so, sn in zip(old_blocks, new_blocks, strict=True):
        new.rate_weights[:old_d, sn] = state.rate_weights[:, so]
        new.phi_acc[:old_d, sn] = state.phi_acc[:, so]
    for so_i, sn_i in zip(old_blocks, new_blocks, strict=True):
        for so_j, sn_j in zip(old_blocks, new_blocks, strict=True):
            new.rate_precision[:old_d, sn_i, sn_j] = state.rate_precision[:, so_i, so_j]
    return new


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
            state.obs_mean[j] = float(last[j])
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
    state.step_speed[j] = 0.0
    state.obs_mean[j] = np.nan
    state.eq_err[j] = 0.0
    state.eq_mad[j] = 0.0
    state.shadow_xhat[j] = np.nan
    state.shadow_anchor[j] = np.nan
    state.shadow_age[j] = 0
    state.shadow_err[j] = 0.0
    state.shadow_frz[j] = 0.0
    state.shadow_count[j] = 0
    state.shadow_long_xhat[j] = np.nan
    state.shadow_long_age[j] = 0
    state.shadow_age_err[j, :] = 0.0
    state.shadow_age_count[j, :] = 0
    state.dist_prob[j] = 0.0
    state.dist_drift[j] = 0.0
    state.dist_scale[j] = 0.0
    state.dist_count[j] = 0
    state.dist_cusum_pos[j] = 0.0
    state.dist_cusum_neg[j] = 0.0
    state.dist_bias[j] = 0.0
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


def _compute_trust(
    s: FusionState,
    j: int,
    rj: int,
    d: int,
    eff_roles: UInt8Array,
    sc_j: float,
    span_j: float,
    has_rate: bool,
    has_eq: bool,
) -> float:
    """Online predictability trust in ``[0, 1]`` combining shadow-blackout skill,
    cross-channel equilibrium skill, and statistically verified control actuation."""
    if int(s.shadow_count[j]) < _SHADOW_WARM:
        return 1.0
    sh_frz = float(s.shadow_frz[j])
    sh_trust = 0.0
    if sh_frz > 1e-9:
        sh_skill = 1.0 - float(s.shadow_err[j]) / sh_frz
        if sh_skill > 0.0:
            sh_trust = 1.0 if sh_skill >= _SHADOW_FULL_SKILL else (sh_skill / _SHADOW_FULL_SKILL)
    eq_trust = 0.0
    if has_eq and float(s.eq_mad[j]) > 1e-6:
        eq_sk_now = 1.0 - float(s.eq_err[j]) / float(s.eq_mad[j])
        if eq_sk_now > 0.58:
            eq_trust = 1.0 if eq_sk_now >= 0.70 else ((eq_sk_now - 0.58) / 0.12)
    trust = sh_trust if sh_trust > eq_trust else eq_trust
    if (
        trust < 1.0
        and rj == ROLE_STATE
        and has_rate
        and span_j > 1e-9
        and float(s.shadow_err[j]) < 0.25 * span_j
    ):
        p0 = float(s.rate_precision[j, 1 + j, 1 + j])
        if p0 > 1e-12:
            sh_rate = float(s.shadow_err[j]) / (_SHADOW_HORIZON * sc_j)
            ds_n = (float(s.dist_scale[j]) / sc_j) if int(s.dist_count[j]) > 0 else 0.0
            span_rate = 0.02 * (span_j / sc_j)
            sig_n = float(s.step_speed[j])
            if ds_n > sig_n:
                sig_n = ds_n
            if sh_rate > sig_n:
                sig_n = sh_rate
            if span_rate > sig_n:
                sig_n = span_rate
            if sig_n < 1e-4:
                sig_n = 1e-4
            max_z = 0.0
            for k in range(d):
                if k != j and int(eff_roles[k]) == ROLE_CONTROL and can_drive(ROLE_CONTROL, rj):
                    for col in (1 + k, 1 + d + k):
                        p_c = float(s.rate_precision[j, col, col])
                        if p_c > 1e-12 and p_c < 0.5 * p0:
                            z_c = abs(float(s.rate_weights[j, col])) / (sig_n * math.sqrt(p_c))
                            if z_c > max_z:
                                max_z = z_c
            if max_z > 6.0:
                ctrl_trust = 1.0 if max_z >= 12.0 else ((max_z - 6.0) / 6.0)
                err_frac = float(s.shadow_err[j]) / span_j
                if err_frac > 0.15:
                    ctrl_trust *= (0.25 - err_frac) / 0.10
                if ctrl_trust > trust:
                    trust = ctrl_trust
    return trust


def step(
    safe: FloatArray,
    t: int,
    binary: BoolArray,
    first: FloatArray,
    scale: FloatArray,
    low: FloatArray,
    high: FloatArray,
    s: FusionState,
    roles: UInt8Array | None = None,
    learn_weights: FloatArray | None = None,
) -> FloatArray:
    """One integer-minute cross-channel state fusion step.

    ``safe`` is the admitted observation vector (nan where silent/unsupported).
    Updates ``s.xhat`` in place and returns it.
    """
    d = len(safe)
    eff_roles = default_roles_for_binary(binary) if roles is None else roles
    nf_r = n_rate_features(d)
    own_pos = nf_r - 1
    nf_e = n_eq_features(d)
    forget_r = float(math.exp(-math.log(2.0) / _RATE_HALF_LIFE))
    forget_e = float(math.exp(-math.log(2.0) / _EQ_HALF_LIFE))

    # 1. Initialize newly seen channels, re-anchor ring after long silence gaps,
    #    and build live cross-channel state
    live = np.empty(d, dtype=np.float64)
    fresh_real = np.zeros(d, dtype=np.bool_)
    for j in range(d):
        v = safe[j]
        if np.isfinite(v):
            if not np.isfinite(s.xhat[j]):
                s.xhat[j] = v
                s.last_obs[j] = v
                s.last_time[j] = t
            elif s.last_time[j] >= 0 and (t - int(s.last_time[j])) > _VEL_LAG:
                lt_j = int(s.last_time[j])
                for sl in range(_RING_SPAN):
                    if int(s.ring_stamps[sl]) > lt_j:
                        s.ring[sl, j] = v
        live[j] = v if np.isfinite(v) else s.xhat[j]
        if not binary[j] and int(eff_roles[j]) != ROLE_CONTROL and np.isfinite(live[j]):
            fresh_real[j] = bool(np.isfinite(v)) or (
                s.last_time[j] >= 0 and (t - int(s.last_time[j])) <= _FRESH_AGE
            )

    # Precompute normalized levels, 10-minute real velocities, and lagged binary duty cycles
    prev_t = t - _VEL_LAG
    prev_slot = prev_t % _RING_SPAN
    has_prev = prev_t >= 0 and int(s.ring_stamps[prev_slot]) == prev_t
    z_all = np.zeros(d, dtype=np.float64)
    ze_all = np.zeros(d, dtype=np.float64)
    dz_all = np.zeros(d, dtype=np.float64)
    blag_all = np.zeros(d, dtype=np.float64)
    feat_scale = np.ones(d, dtype=np.float64)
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
        elif np.isfinite(first[j]) and scale[j] > 0.0:
            sc_j_raw = float(scale[j])
            rj_feat = int(eff_roles[j])
            if rj_feat in (ROLE_CONTROL, ROLE_EXOGENOUS):
                has_lohi_j = np.isfinite(low[j]) and np.isfinite(high[j])
                rng_j_feat = (float(high[j]) - float(low[j])) if has_lohi_j else 0.0
                cand_fs = rng_j_feat if rj_feat == ROLE_CONTROL else (rng_j_feat / 3.0)
                fs_j = cand_fs if cand_fs > sc_j_raw else sc_j_raw
            else:
                fs_j = sc_j_raw
            feat_scale[j] = fs_j
            if np.isfinite(lv):
                if rj_feat == ROLE_CONTROL:
                    z_all[j] = 3.0 * math.asinh(((lv - float(first[j])) / fs_j) / 3.0)
                    ze_all[j] = 0.0
                    if has_prev and np.isfinite(s.ring[prev_slot, j]):
                        dz_all[j] = math.asinh((lv - float(s.ring[prev_slot, j])) / fs_j)
                else:
                    u_j = (lv - float(first[j])) / fs_j
                    z_all[j] = math.asinh(u_j) / 3.0
                    ze = u_j / 3.0
                    if ze > _EQ_LIN_CAP:
                        ze = _EQ_LIN_CAP
                    elif ze < -_EQ_LIN_CAP:
                        ze = -_EQ_LIN_CAP
                    ze_all[j] = ze
                    if has_prev and np.isfinite(s.ring[prev_slot, j]):
                        dz_all[j] = math.asinh((lv - float(s.ring[prev_slot, j])) / fs_j)

    phi_r = np.zeros(nf_r, dtype=np.float64)
    phi_e = np.zeros(nf_e, dtype=np.float64)

    # 2. Update each channel
    for j in range(d):
        v = safe[j]
        rj = int(eff_roles[j])
        if binary[j] or rj == ROLE_CONTROL:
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
        has_lohi = np.isfinite(low[j]) and np.isfinite(high[j])
        rng_j = (float(high[j]) - float(low[j])) if has_lohi else 0.0
        span_j = rng_j if rng_j > sc_j else sc_j

        # Adaptive rate cap scales with observed per-step speed and learned control
        # actuation magnitude so coarse cadences and intermittently-actuated fast
        # channels retain full responsiveness across long idle stretches without
        # uncapping slow channels to their full historical span.
        has_ctrl_driver = False
        ctrl_cap_n = 0.0
        max_ctrl_gain = 0.0
        for k in range(d):
            if (
                k != j
                and int(eff_roles[k]) == ROLE_CONTROL
                and can_drive(ROLE_CONTROL, rj)
                and np.isfinite(live[k])
            ):
                has_ctrl_driver = True
                w1 = float(s.rate_weights[j, 1 + k])
                w2 = float(s.rate_weights[j, 1 + d + k])
                w_ck = abs(w1) + abs(w2)
                ctrl_cap_n += w_ck
                g_k = abs(w1 + w2)
                if abs(w1) > g_k:
                    g_k = abs(w1)
                if abs(w2) > g_k:
                    g_k = abs(w2)
                if g_k > max_ctrl_gain:
                    max_ctrl_gain = g_k
        ctrl_cap_n *= _CTRL_CAP_GAIN
        max_span_cap = 0.5 * (span_j / sc_j)
        if max_span_cap < _MAX_RATE_SCALE:
            max_span_cap = _MAX_RATE_SCALE
        speed_cap_n = 3.5 * float(s.step_speed[j])
        if speed_cap_n < _MAX_RATE_SCALE:
            speed_cap_n = _MAX_RATE_SCALE
        if speed_cap_n > max_span_cap:
            speed_cap_n = max_span_cap
        if speed_cap_n > _MAX_RATE_CAP:
            speed_cap_n = _MAX_RATE_CAP
        rate_cap_n = ctrl_cap_n if ctrl_cap_n > speed_cap_n else speed_cap_n
        if rate_cap_n > max_span_cap:
            rate_cap_n = max_span_cap
        if rate_cap_n > _MAX_RATE_CAP:
            rate_cap_n = _MAX_RATE_CAP

        # Build feature vectors strictly excluding channel j and disallowed causal sources
        phi_r[0] = 1.0
        phi_e[0] = 1.0
        n_fresh_other = 0
        n_other_real = 0
        for k in range(d):
            rk = int(eff_roles[k])
            if k == j or not np.isfinite(live[k]) or not can_drive(rk, rj):
                phi_r[1 + k] = 0.0
                phi_r[1 + d + k] = 0.0
                phi_e[1 + k] = 0.0
                continue
            lv = float(live[k])
            if binary[k]:
                phi_r[1 + k] = lv
                phi_r[1 + d + k] = blag_all[k]
                phi_e[1 + k] = 0.0
            elif rk == ROLE_CONTROL:
                phi_r[1 + k] = z_all[k]
                phi_r[1 + d + k] = dz_all[k]
                phi_e[1 + k] = 0.0
            else:
                n_other_real += 1
                if fresh_real[k]:
                    n_fresh_other += 1
                if np.isfinite(first[k]) and scale[k] > 0.0:
                    fs_k = float(feat_scale[k])
                    fi_k = float(first[k])
                    if (
                        abs(fi_k - fi_j) <= 10.0 * sc_j
                        and fs_k <= 5.0 * sc_j
                        and sc_j <= 5.0 * fs_k
                    ):
                        phi_r[1 + k] = math.asinh((lv - xh_j) / sc_j) / 3.0
                    else:
                        phi_r[1 + k] = z_all[k]
                else:
                    phi_r[1 + k] = 0.0
                phi_r[1 + d + k] = dz_all[k]
                phi_e[1 + k] = ze_all[k]
        phi_r[own_pos] = math.asinh((xh_j - fi_j) / float(feat_scale[j])) / 3.0

        # Predict 1-step rate with stability damping constraint
        rate = 0.0
        if int(s.rate_labels[j]) >= _WARM_LABELS:
            acc = 0.0
            for k in range(nf_r):
                wk = float(s.rate_weights[j, k])
                if k == own_pos and wk > -_MIN_DAMP:
                    wk = -_MIN_DAMP
                acc += wk * float(phi_r[k])
            rate = acc * sc_j
            cap = rate_cap_n * sc_j
            if rate > cap:
                rate = cap
            elif rate < -cap:
                rate = -cap

        # Predict cross-channel equilibrium level (only if >= 1 allowed other real channel is fresh)
        z_eq = xh_j
        has_eq = False
        pred_e = 0.0
        if int(s.eq_labels[j]) >= _WARM_LABELS and n_fresh_other >= 1:
            se = dot(s.eq_weights[j], phi_e)
            if se > _EQ_LIN_CAP:
                se = _EQ_LIN_CAP
            elif se < -_EQ_LIN_CAP:
                se = -_EQ_LIN_CAP
            pred_e = se
            z_eq = fi_j + sc_j * (se * 3.0)
            has_eq = True

        s.phi_acc[j] += phi_r
        s.dt_acc[j] += 1

        # Compute asymmetric physical boundary headroom and skill-adaptive eq_pull
        # once per channel so both the live shadow-blackout validator and silent
        # propagation evaluate the exact same dynamics.
        lo_mult = 1.0
        hi_mult = 1.0
        if (
            has_lohi
            and rng_j > 0.0
            and int(s.rate_labels[j]) >= _WARM_LABELS
            and np.isfinite(s.obs_mean[j])
        ):
            pos = (float(s.obs_mean[j]) - float(low[j])) / rng_j
            if pos < 0.0:
                pos = 0.0
            elif pos > 1.0:
                pos = 1.0
            lo_mult = (pos - _POS_LO_TIGHT) / _POS_BLEND_SPAN
            if lo_mult < _MIN_BOUND_MULT:
                lo_mult = _MIN_BOUND_MULT
            elif lo_mult > 1.0:
                lo_mult = 1.0
            hi_mult = (_POS_HI_TIGHT - pos) / _POS_BLEND_SPAN
            if hi_mult < _MIN_BOUND_MULT:
                hi_mult = _MIN_BOUND_MULT
            elif hi_mult > 1.0:
                hi_mult = 1.0
        lo_b = float(low[j]) - 4.0 * sc_j * lo_mult if np.isfinite(low[j]) else xh_j - 4.0 * sc_j
        hi_b = float(high[j]) + 4.0 * sc_j * hi_mult if np.isfinite(high[j]) else xh_j + 4.0 * sc_j

        eq_pull = 0.0
        eq_skill = 0.0
        if has_eq:
            if z_eq < lo_b:
                z_eq = lo_b
            elif z_eq > hi_b:
                z_eq = hi_b
            if float(s.eq_mad[j]) > 1e-6:
                eq_skill = 1.0 - float(s.eq_err[j]) / float(s.eq_mad[j])
                if eq_skill < 0.0:
                    eq_skill = 0.0
                elif eq_skill > 1.0:
                    eq_skill = 1.0
            elif int(s.eq_labels[j]) < 15:
                eq_skill = 0.5
            step_frac = (float(s.step_speed[j]) * sc_j) / span_j
            speed_ratio = step_frac / _REF_STEP_FRAC
            if speed_ratio < 1.0:
                speed_ratio = 1.0
            # Zero floor when eq_skill == 0 prevents pulling uncoupled channels toward noise
            cadence_pull = _EQ_PULL * speed_ratio * eq_skill
            fresh_frac = (n_fresh_other / n_other_real) if n_other_real > 0 else 1.0
            high_skill = (eq_skill - _SKILL_BOOST_LO) / (1.0 - _SKILL_BOOST_LO)
            if high_skill < 0.0:
                high_skill = 0.0
            skill_pull = (
                _EQ_PULL * eq_skill + 0.22 * high_skill * high_skill * fresh_frac * fresh_frac
            )
            eq_pull = cadence_pull if cadence_pull > skill_pull else skill_pull
            if eq_pull > _EQ_PULL_MAX:
                eq_pull = _EQ_PULL_MAX
            # Unactuated high-skill algebraic arrays: smoothly relax the conservative
            # dynamic pull cap when control actuators have negligible weight on channel j.
            ctrl_w = 0.0
            other_w = 0.0
            for k in range(d):
                rk = int(eff_roles[k])
                if k == j or not can_drive(rk, rj):
                    continue
                w_mag = abs(float(s.rate_weights[j, 1 + k])) + abs(
                    float(s.rate_weights[j, 1 + d + k])
                )
                if rk == ROLE_CONTROL:
                    ctrl_w += w_mag
                else:
                    other_w += w_mag
            tot_w = ctrl_w + other_w
            ctrl_frac = (ctrl_w / tot_w) if tot_w > 1e-9 else 0.0
            unactuated = 1.0 - ctrl_frac / _ACT_GUARD
            if unactuated > 0.0 and eq_skill > 0.55:
                if unactuated > 1.0:
                    unactuated = 1.0
                eq_hi = (eq_skill - 0.55) / 0.35
                if eq_hi > 1.0:
                    eq_hi = 1.0
                eq_adv = 0.0
                if int(s.shadow_count[j]) >= _SHADOW_WARM and float(s.shadow_err[j]) > 1e-9:
                    eq_mae_phys = 3.0 * sc_j * float(s.eq_err[j])
                    adv = 1.0 - eq_mae_phys / float(s.shadow_err[j])
                    if adv > 0.0:
                        eq_adv = 1.0 if adv > 1.0 else adv
                static_pull = (
                    unactuated
                    * (fresh_frac * fresh_frac)
                    * (0.90 * eq_hi * eq_hi + 0.35 * eq_adv * eq_skill)
                )
                if static_pull > _STATIC_PULL_MAX:
                    static_pull = _STATIC_PULL_MAX
                if static_pull > eq_pull:
                    eq_pull = static_pull

        if np.isfinite(v):
            vf = float(v)
            lw_caller = 1.0 if learn_weights is None else float(learn_weights[j])
            if not (lw_caller > 0.0):  # NaN or <= 0 learn weight: frozen (no update)
                lw_caller = 0.0
            dt = int(s.dt_acc[j])
            if dt > _MAX_TRAIN_DT:
                s.dist_cusum_pos[j] = 0.0
                s.dist_cusum_neg[j] = 0.0
            p_new = float(s.dist_prob[j])
            has_novel_ctrl = False
            nov_hold = False
            # Online sticky 0/1 disturbance filter + signed CUSUM (pre-update, zero leakage)
            if (
                rj == ROLE_STATE
                and int(s.rate_labels[j]) >= _WARM_LABELS
                and int(s.shadow_count[j]) >= _SHADOW_WARM
                and 1 <= dt <= _MAX_TRAIN_DT
                and np.isfinite(s.last_obs[j])
            ):
                avg_rate_n_d = ((vf - float(s.last_obs[j])) / dt) / sc_j
                obs_rate_n = avg_rate_n_d
                if obs_rate_n > rate_cap_n:
                    obs_rate_n = rate_cap_n
                elif obs_rate_n < -rate_cap_n:
                    obs_rate_n = -rate_cap_n
                avg_phi_d = s.phi_acc[j] / dt
                pred_rate_n = 0.0
                for k in range(nf_r):
                    wk = float(s.rate_weights[j, k])
                    if k == own_pos and wk > -_MIN_DAMP:
                        wk = -_MIN_DAMP
                    pred_rate_n += wk * float(avg_phi_d[k])
                if pred_rate_n > rate_cap_n:
                    pred_rate_n = rate_cap_n
                elif pred_rate_n < -rate_cap_n:
                    pred_rate_n = -rate_cap_n
                innov = (obs_rate_n - pred_rate_n) * sc_j
                abs_innov = abs(innov)
                scale_floor = 0.25 * float(s.step_speed[j]) * sc_j
                if 1e-4 * sc_j > scale_floor:
                    scale_floor = 1e-4 * sc_j
                if int(s.dist_count[j]) == 0:
                    s.dist_scale[j] = abs_innov if abs_innov > scale_floor else scale_floor
                    s.dist_count[j] = 1
                else:
                    sigma0 = float(s.dist_scale[j])
                    if scale_floor > sigma0:
                        sigma0 = scale_floor
                    # Relative predicted-rate tolerance (sqrt, not hypot: correctly rounded on
                    # every backend for bit-exact NumPy / Numba / C++ parity).
                    tol_abs = _DIST_PRED_RATE_TOL * abs(pred_rate_n * sc_j)
                    sigma0 = safe_hypot(sigma0, tol_abs)
                    p_prev = float(s.dist_prob[j])
                    # Precision-driven novel-control tolerance (independent of p_prev and of
                    # elapsed ticks): the active control direction's remaining rate-head
                    # variance, relative to the own-state prior, widens the innovation band by
                    # the prior control gain, so an unlearned control's effect is read as model
                    # error the RLS head must absorb rather than as disturbance onset evidence.
                    # It shrinks on its own as that direction is learned.
                    r_u = _active_ctrl_novelty(
                        s.rate_precision[j], avg_phi_d, eff_roles, rj, j, d, nf_r
                    )
                    if r_u > 0.0:
                        ep_j = max_ctrl_gain * sc_j
                        sp2 = 2.0 * float(s.step_speed[j]) * sc_j
                        if sp2 > ep_j:
                            ep_j = sp2
                        spn = 0.01 * span_j
                        if spn > ep_j:
                            ep_j = spn
                        sig_nov = _CTRL_NOVELTY_GAIN * ep_j * r_u
                        sigma0 = safe_hypot(sigma0, sig_nov)
                        nov_hold = r_u > _CTRL_NOVELTY_HOLD
                    if p_prev < 0.5:
                        # Control-transition epistemic inflation at onset: avoid freezing RLS on a
                        # never-before-seen or collinearity-breaking ROLE_CONTROL step before its
                        # weight is learned. Evaluate leverage strictly on the control-delta
                        # subspace normalized by the live unvisited prior P[1+j, 1+j] so
                        # ROLE_STATE disturbances cannot inflate sigma0 and visited cycling
                        # controls stay below the novelty floor.
                        p0 = float(s.rate_precision[j, 1 + j, 1 + j])
                        if p0 > 1e-12:
                            dphi_ctrl = np.zeros(nf_r, dtype=np.float64)
                            norm2 = 0.0
                            for k in range(d):
                                if int(eff_roles[k]) == ROLE_CONTROL and can_drive(
                                    ROLE_CONTROL, rj
                                ):
                                    if binary[k]:
                                        diff_c = float(avg_phi_d[1 + k]) - float(
                                            avg_phi_d[1 + d + k]
                                        )
                                    else:
                                        diff_c = float(avg_phi_d[1 + d + k])
                                    if abs(diff_c) > 1e-6:
                                        dphi_ctrl[1 + k] = diff_c
                                        norm2 += diff_c * diff_c
                            if norm2 > 1e-12:
                                q_ctrl = _quad_form(s.rate_precision[j], dphi_ctrl)
                                if q_ctrl > 0.0:
                                    q_norm = q_ctrl / p0
                                    sig_vis = (
                                        _DIST_CTRL_VIS_GAIN
                                        * float(s.step_speed[j])
                                        * sc_j
                                        * math.sqrt(q_norm)
                                    )
                                    sigma0 = safe_hypot(sigma0, sig_vis)
                                    excess = q_norm - _DIST_CTRL_NOVELTY * norm2
                                    if excess > 0.0:
                                        has_novel_ctrl = True
                                        novel_cap_n = (
                                            _MAX_RATE_CAP
                                            if max_span_cap > _MAX_RATE_CAP
                                            else max_span_cap
                                        )
                                        sig_epi = (
                                            _DIST_CTRL_EPI_GAIN
                                            * sc_j
                                            * novel_cap_n
                                            * math.sqrt(excess)
                                        )
                                        sigma0 = safe_hypot(sigma0, sig_epi)
                    # Two-sided signed CUSUM on the innovation relative to its slow reference
                    c_pos = float(s.dist_cusum_pos[j])
                    c_neg = float(s.dist_cusum_neg[j])
                    z_in = (innov - float(s.dist_bias[j])) / sigma0
                    if z_in > _DIST_CUSUM_Z_CAP:
                        z_in = _DIST_CUSUM_Z_CAP
                    elif z_in < -_DIST_CUSUM_Z_CAP:
                        z_in = -_DIST_CUSUM_Z_CAP
                    c_pos += z_in - _DIST_CUSUM_SLACK
                    if c_pos < 0.0:
                        c_pos = 0.0
                    elif c_pos > _DIST_CUSUM_CAP:
                        c_pos = _DIST_CUSUM_CAP
                    c_neg += -z_in - _DIST_CUSUM_SLACK
                    if c_neg < 0.0:
                        c_neg = 0.0
                    elif c_neg > _DIST_CUSUM_CAP:
                        c_neg = _DIST_CUSUM_CAP
                    s.dist_cusum_pos[j] = c_pos
                    s.dist_cusum_neg[j] = c_neg
                    c_max = c_pos if c_pos >= c_neg else c_neg
                    c_sign = 1.0 if c_pos >= c_neg else -1.0
                    cusum_active = c_max >= _DIST_CUSUM_ALARM

                    # Quantization dither: the new value exactly revisits a level held inside the
                    # velocity ring (older than the previous observation), so its rate is an
                    # artifact of quantization rather than a sustained excursion.
                    revisit = False
                    if vf != float(s.last_obs[j]):
                        tol_rv = 1e-9 * sc_j
                        for lag_rv in range(dt + 1, _RING_SPAN):
                            at_rv = t - lag_rv
                            if at_rv < 0:
                                break
                            sl_rv = at_rv % _RING_SPAN
                            if (
                                int(s.ring_stamps[sl_rv]) == at_rv
                                and abs(float(s.ring[sl_rv, j]) - vf) <= tol_rv
                            ):
                                revisit = True
                                break
                    sigma1 = 2.0 * sigma0
                    p_prior = p_prev * _DIST_P_STAY_ON + (1.0 - p_prev) * _DIST_P_ONSET
                    if p_prior < 1e-6:
                        p_prior = 1e-6
                    elif p_prior > 1.0 - 1e-6:
                        p_prior = 1.0 - 1e-6
                    d_hat = float(s.dist_drift[j])
                    if cusum_active and p_prev < 0.5 and d_hat * c_sign <= 0.0:
                        d_hat = innov if innov * c_sign > 0.0 else 0.0
                    elif p_prev < 0.1 and abs_innov > 2.5 * sigma0 and innov * d_hat <= 0.0:
                        d_hat = 0.5 * innov
                    ll0 = -math.log(2.0 * sigma0) - abs_innov / sigma0
                    if not cusum_active and abs_innov <= 2.2 * sigma0 and p_prev < 0.5:
                        ll1 = -math.log(2.0 * sigma1) - abs_innov / sigma1 - 2.5
                    else:
                        oppose_dither = False
                        if p_prev >= 0.5:
                            d_mag = abs(d_hat)
                            if d_mag < 1.5 * sigma0:
                                d_sign = (
                                    1.0
                                    if (d_hat > 0.0 or (d_hat == 0.0 and innov >= 0.0))
                                    else -1.0
                                )
                                d_cand = d_sign * 1.5 * sigma0
                            else:
                                d_cand = d_hat
                            if (
                                revisit
                                and not cusum_active
                                and d_hat * innov < 0.0
                                and abs_innov > 1.5 * sigma0
                            ):
                                oppose_dither = True
                        elif revisit and p_prev >= 0.10:
                            d_cand = d_hat
                            if not cusum_active and d_hat * innov <= 0.0:
                                oppose_dither = True
                        elif not revisit and p_prev >= 0.15 and d_hat * innov > 0.0:
                            d_cand = d_hat
                        else:
                            d_cand = d_hat if cusum_active else 0.7 * innov
                        if oppose_dither:
                            ll1 = -math.log(2.0 * sigma1) - abs(innov - d_cand) / sigma0
                        else:
                            ll1 = -math.log(2.0 * sigma1) - abs(innov - d_cand) / sigma1
                        if p_prev < 0.5 and not cusum_active:
                            ll1 -= 1.5
                    llr = ll1 - ll0
                    # CUSUM alarm only assists onset; sustaining an episode needs HMM evidence,
                    # so a persistent regime offset cannot lock the posterior on.
                    if cusum_active and p_prev < 0.5 and llr < 1.75:
                        llr = 1.75
                    llr_hi = 1.75 if p_prev < 0.5 else 3.5
                    if llr > llr_hi:
                        llr = llr_hi
                    elif llr < -4.0:
                        llr = -4.0
                    diff = (math.log(1.0 - p_prior) - math.log(p_prior)) - llr
                    if diff > 40.0:
                        diff = 40.0
                    elif diff < -40.0:
                        diff = -40.0
                    p_new = 1.0 / (1.0 + math.exp(diff))
                    s.dist_prob[j] = p_new
                    if p_prev >= 0.5 and p_new < 0.5:
                        # Episode resolved: restart the CUSUM so its saturated alarm cannot
                        # immediately re-trigger a new onset.
                        s.dist_cusum_pos[j] = 0.0
                        s.dist_cusum_neg[j] = 0.0
                    if p_new >= 0.15:
                        s.dist_drift[j] = (
                            1.0 - _DIST_DRIFT_ALPHA
                        ) * d_hat + _DIST_DRIFT_ALPHA * innov
                    else:
                        s.dist_drift[j] = _DIST_DRIFT_DECAY * d_hat
                    # Freeze the noise scale while a disturbance is believed or a CUSUM excursion
                    # builds, so a slow ramp cannot inflate the scale and hide itself.
                    # A persistent regime change is instead absorbed by the slow CUSUM reference.
                    if p_new < 0.5 and c_max < 0.5 * _DIST_CUSUM_ALARM and lw_caller > 0.0:
                        sc_in = abs_innov if abs_innov <= 6.0 * sigma0 else 6.0 * sigma0
                        cur_sc = (1.0 - _DIST_SCALE_ALPHA) * float(
                            s.dist_scale[j]
                        ) + _DIST_SCALE_ALPHA * sc_in
                        s.dist_scale[j] = cur_sc if cur_sc > scale_floor else scale_floor
                    # Slow CUSUM reference tracks steady model bias only while undisturbed, and
                    # not while an active control is still novel: that innovation is attributed
                    # to rate-head learning, so a coincident fault cannot be absorbed into it.
                    if p_new < 0.5 and not cusum_active and not nov_hold:
                        b_in = innov
                        if b_in > _DIST_BIAS_CLIP * sigma0:
                            b_in = _DIST_BIAS_CLIP * sigma0
                        elif b_in < -_DIST_BIAS_CLIP * sigma0:
                            b_in = -_DIST_BIAS_CLIP * sigma0
                        s.dist_bias[j] = (1.0 - _DIST_BIAS_ALPHA) * float(
                            s.dist_bias[j]
                        ) + _DIST_BIAS_ALPHA * b_in
                    s.dist_count[j] += 1
            auto_lw = disturbance_learning_weight(p_new)
            eff_lw = lw_caller * auto_lw

            # Honest live shadow-blackout validation: advance shadow_xhat using only
            # cross-channel predictors and its own prior shadow state (zero leakage of vf),
            # then score against Frozen hold before updating RLS weights on vf.
            if eff_lw > 0.0 and int(s.rate_labels[j]) >= _WARM_LABELS:
                sh_j = float(s.shadow_xhat[j])
                sh_a = float(s.shadow_anchor[j])
                sh_age = int(s.shadow_age[j])
                if not np.isfinite(sh_j) or not np.isfinite(sh_a) or sh_age <= 0:
                    s.shadow_xhat[j] = vf
                    s.shadow_anchor[j] = vf
                    s.shadow_age[j] = 1
                else:
                    sh_acc = 0.0
                    for k in range(nf_r):
                        wk = float(s.rate_weights[j, k])
                        if k == own_pos:
                            if wk > -_MIN_DAMP:
                                wk = -_MIN_DAMP
                            sh_acc += wk * (math.asinh((sh_j - fi_j) / float(feat_scale[j])) / 3.0)
                        elif 1 <= k <= d:
                            ck = k - 1
                            rck = int(eff_roles[ck])
                            if (
                                ck != j
                                and not binary[ck]
                                and rck != ROLE_CONTROL
                                and can_drive(rck, rj)
                                and np.isfinite(live[ck])
                                and np.isfinite(first[ck])
                                and scale[ck] > 0.0
                                and abs(float(first[ck]) - fi_j) <= 10.0 * sc_j
                                and float(feat_scale[ck]) <= 5.0 * sc_j
                                and sc_j <= 5.0 * float(feat_scale[ck])
                            ):
                                sh_acc += wk * (math.asinh((float(live[ck]) - sh_j) / sc_j) / 3.0)
                            else:
                                sh_acc += wk * float(phi_r[k])
                        else:
                            sh_acc += wk * float(phi_r[k])
                    sh_rate = sh_acc * sc_j
                    cap = rate_cap_n * sc_j
                    if sh_rate > cap:
                        sh_rate = cap
                    elif sh_rate < -cap:
                        sh_rate = -cap
                    sh_nx = sh_j + sh_rate
                    if has_eq and eq_pull > 0.0:
                        sh_nx += eq_pull * (z_eq - sh_nx)
                    if sh_nx < lo_b:
                        sh_nx = lo_b
                    elif sh_nx > hi_b:
                        sh_nx = hi_b
                    if sh_age >= _SHADOW_MIN_AGE:
                        err_s = abs(sh_nx - vf)
                        frz_s = abs(sh_a - vf)
                        if int(s.shadow_count[j]) == 0:
                            s.shadow_err[j] = err_s
                            s.shadow_frz[j] = frz_s
                        else:
                            s.shadow_err[j] = (1.0 - _SHADOW_ALPHA) * float(
                                s.shadow_err[j]
                            ) + _SHADOW_ALPHA * err_s
                            s.shadow_frz[j] = (1.0 - _SHADOW_ALPHA) * float(
                                s.shadow_frz[j]
                            ) + _SHADOW_ALPHA * frz_s
                        s.shadow_count[j] += 1
                    if sh_age >= _SHADOW_HORIZON:
                        s.shadow_xhat[j] = vf
                        s.shadow_anchor[j] = vf
                        s.shadow_age[j] = 1
                    else:
                        s.shadow_xhat[j] = sh_nx
                        s.shadow_age[j] = sh_age + 1
                # Purely observational multi-age shadow-blackout probe (ages 5, 15, 45, 135).
                # Never feeds back into trust or eq_adv, keeping step() dynamics unchanged.
                shl_j = float(s.shadow_long_xhat[j])
                shl_age = int(s.shadow_long_age[j])
                if not np.isfinite(shl_j) or shl_age <= 0:
                    s.shadow_long_xhat[j] = vf
                    s.shadow_long_age[j] = 1
                else:
                    shl_acc = 0.0
                    for k in range(nf_r):
                        wk = float(s.rate_weights[j, k])
                        if k == own_pos:
                            if wk > -_MIN_DAMP:
                                wk = -_MIN_DAMP
                            shl_acc += wk * (
                                math.asinh((shl_j - fi_j) / float(feat_scale[j])) / 3.0
                            )
                        elif 1 <= k <= d:
                            ck = k - 1
                            rck = int(eff_roles[ck])
                            if (
                                ck != j
                                and not binary[ck]
                                and rck != ROLE_CONTROL
                                and can_drive(rck, rj)
                                and np.isfinite(live[ck])
                                and np.isfinite(first[ck])
                                and scale[ck] > 0.0
                                and abs(float(first[ck]) - fi_j) <= 10.0 * sc_j
                                and float(feat_scale[ck]) <= 5.0 * sc_j
                                and sc_j <= 5.0 * float(feat_scale[ck])
                            ):
                                shl_acc += wk * (math.asinh((float(live[ck]) - shl_j) / sc_j) / 3.0)
                            else:
                                shl_acc += wk * float(phi_r[k])
                        else:
                            shl_acc += wk * float(phi_r[k])
                    shl_rate = shl_acc * sc_j
                    cap_l = rate_cap_n * sc_j
                    if shl_rate > cap_l:
                        shl_rate = cap_l
                    elif shl_rate < -cap_l:
                        shl_rate = -cap_l
                    shl_trust = _compute_trust(s, j, rj, d, eff_roles, sc_j, span_j, True, has_eq)
                    shl_nx = shl_j + shl_trust * shl_rate
                    if has_eq and eq_pull > 0.0 and shl_trust > 0.0:
                        shl_nx += (shl_trust * eq_pull) * (z_eq - shl_nx)
                    if shl_nx < lo_b:
                        shl_nx = lo_b
                    elif shl_nx > hi_b:
                        shl_nx = hi_b
                    for ai, age_target in enumerate(SHADOW_AGES):
                        if shl_age == age_target:
                            err_l = abs(shl_nx - vf)
                            if int(s.shadow_age_count[j, ai]) == 0:
                                s.shadow_age_err[j, ai] = err_l
                            else:
                                s.shadow_age_err[j, ai] = (1.0 - _SHADOW_AGE_ALPHA) * float(
                                    s.shadow_age_err[j, ai]
                                ) + _SHADOW_AGE_ALPHA * err_l
                            s.shadow_age_count[j, ai] += 1
                            break
                    if shl_age >= _SHADOW_LONG_HORIZON:
                        s.shadow_long_xhat[j] = vf
                        s.shadow_long_age[j] = 1
                    else:
                        s.shadow_long_xhat[j] = shl_nx
                        s.shadow_long_age[j] = shl_age + 1
            elif eff_lw <= 0.0:
                s.shadow_age[j] = 0
                s.shadow_long_age[j] = 0
            if eff_lw > 0.0:
                if np.isfinite(s.obs_mean[j]):
                    s.obs_mean[j] = (1.0 - _MEAN_ALPHA) * float(s.obs_mean[j]) + _MEAN_ALPHA * vf
                else:
                    s.obs_mean[j] = vf
            if eff_lw > 0.0 and 1 <= dt <= _MAX_TRAIN_DT and np.isfinite(s.last_obs[j]):
                avg_rate_n = ((vf - float(s.last_obs[j])) / dt) / sc_j
                spd_sample = abs(avg_rate_n)
                if spd_sample > max_span_cap:
                    spd_sample = max_span_cap
                if spd_sample > _MAX_RATE_CAP:
                    spd_sample = _MAX_RATE_CAP
                if float(s.step_speed[j]) <= 0.0:
                    s.step_speed[j] = spd_sample
                else:
                    s.step_speed[j] = (1.0 - _SPEED_ALPHA) * float(
                        s.step_speed[j]
                    ) + _SPEED_ALPHA * spd_sample
                rls_cap_n = (
                    (_MAX_RATE_CAP if max_span_cap > _MAX_RATE_CAP else max_span_cap)
                    if (
                        has_ctrl_driver
                        and (has_novel_ctrl or int(s.rate_labels[j]) < _WARM_LABELS)
                    )
                    else rate_cap_n
                )
                if abs(avg_rate_n) <= rls_cap_n:
                    rls_step(
                        s.rate_weights[j],
                        s.rate_precision[j],
                        s.phi_acc[j] / dt,
                        avg_rate_n,
                        forget_r,
                        error_clip=rls_cap_n,
                        learn_weight=eff_lw,
                    )
                    if float(s.rate_weights[j, own_pos]) > -_MIN_DAMP:
                        s.rate_weights[j, own_pos] = -_MIN_DAMP
                    s.rate_labels[j] += 1
            if eff_lw > 0.0 and t % _EQ_STRIDE == 0 and n_fresh_other >= 1:
                tgt_e = ((vf - fi_j) / sc_j) / 3.0
                if tgt_e > _EQ_LIN_CAP:
                    tgt_e = _EQ_LIN_CAP
                elif tgt_e < -_EQ_LIN_CAP:
                    tgt_e = -_EQ_LIN_CAP
                # Track strictly out-of-sample equilibrium skill before RLS update
                if int(s.eq_labels[j]) >= 10:
                    pre_e = pred_e if has_eq else dot(s.eq_weights[j], phi_e)
                    if pre_e > _EQ_LIN_CAP:
                        pre_e = _EQ_LIN_CAP
                    elif pre_e < -_EQ_LIN_CAP:
                        pre_e = -_EQ_LIN_CAP
                    err_e = abs(tgt_e - pre_e)
                    mean_e = ((float(s.obs_mean[j]) - fi_j) / sc_j) / 3.0
                    mad_e = abs(tgt_e - mean_e)
                    if float(s.eq_mad[j]) <= 0.0:
                        s.eq_err[j] = err_e
                        s.eq_mad[j] = mad_e
                    else:
                        s.eq_err[j] = (1.0 - _EQ_STAT_ALPHA) * float(
                            s.eq_err[j]
                        ) + _EQ_STAT_ALPHA * err_e
                        s.eq_mad[j] = (1.0 - _EQ_STAT_ALPHA) * float(
                            s.eq_mad[j]
                        ) + _EQ_STAT_ALPHA * mad_e
                eq_clip = 0.5 * (span_j / sc_j) / 3.0
                if eq_clip < 1.0:
                    eq_clip = 1.0
                elif eq_clip > 30.0:
                    eq_clip = 30.0
                rls_step(
                    s.eq_weights[j],
                    s.eq_precision[j],
                    phi_e,
                    tgt_e,
                    forget_e,
                    error_clip=eq_clip,
                    learn_weight=eff_lw,
                )
                s.eq_labels[j] += 1
            s.xhat[j] = vf
            s.last_obs[j] = vf
            s.last_time[j] = t
            s.phi_acc[j, :] = 0.0
            s.dt_acc[j] = 0
        else:
            # Online predictability gate: smoothly shrink propagation toward persistence
            # when neither live shadow blackouts nor cross-channel equilibrium prove
            # predictive skill (e.g. unobserved external drivers or uncoupled walks).
            trust = _compute_trust(
                s,
                j,
                rj,
                d,
                eff_roles,
                sc_j,
                span_j,
                int(s.rate_labels[j]) >= _WARM_LABELS,
                has_eq,
            )
            nx = xh_j + trust * rate
            if has_eq and eq_pull > 0.0 and trust > 0.0:
                nx += (trust * eq_pull) * (z_eq - nx)
            if nx < lo_b:
                nx = lo_b
            elif nx > hi_b:
                nx = hi_b
            s.xhat[j] = nx
            s.shadow_age[j] = 0
            s.shadow_long_age[j] = 0
            if int(s.dt_acc[j]) > _MAX_TRAIN_DT:
                s.phi_acc[j, :] = 0.0

    slot = t % _RING_SPAN
    s.ring[slot] = s.xhat
    s.ring_stamps[slot] = t
    return s.xhat


def channel_dispersion(
    low_j: float,
    high_j: float,
    scale_j: float,
    binary_j: bool,
    eq_mad_j: float = 0.0,
) -> float:
    """Unconditional baseline MAE dispersion (``sigma_inf``) for channel ``j``."""
    has_lohi = math.isfinite(low_j) and math.isfinite(high_j)
    span_j = (high_j - low_j) if has_lohi else 0.0
    if span_j < 0.0:
        span_j = 0.0
    if binary_j:
        disp = 0.5 * min(1.0, span_j)
        return disp if disp > 1e-6 else 1e-6
    disp_span = 0.25 * span_j
    disp_mad = (3.0 * scale_j * eq_mad_j) if (eq_mad_j > 1e-6 and scale_j > 0.0) else 0.0
    disp = disp_mad if disp_mad > disp_span else disp_span
    floor = 1e-6 * scale_j if scale_j > 0.0 else 1e-9
    return disp if disp > floor else floor


HoldValue = int | float | Sequence[int | float] | npt.NDArray[Any] | Callable[[int], int | float]


def _quad_form(precision: FloatArray, features: FloatArray) -> float:
    """Quadratic leverage ``features^T @ precision @ features`` skipping exact zeros.

    Preserves exact bit-parity with Numba and across ``resize_state`` auto-grow.
    """
    px = matvec_rows(precision, features)
    total = 0.0
    for i in range(len(features)):
        fi = float(features[i])
        if fi != 0.0:
            total += fi * float(px[i])
    return total


def _ctrl_novelty_excess(precision: FloatArray, phi_ctrl: FloatArray, p0: float, d: int) -> float:
    """Per-feature control-direction novelty ``q / (p0 |phi|^2)`` above the visited floor.

    ``p0`` is the untouched prior variance, so the ratio is ~1 for a never-excited control and
    falls toward 0 as its direction is learned; the floor keeps routinely visited controls
    (whose ratio stays slightly positive through collinearity) from inflating uncertainty.
    """
    n2 = 0.0
    for kk in range(1, 1 + 2 * d):
        fk = float(phi_ctrl[kk])
        n2 += fk * fk
    if n2 <= 0.0:
        return 0.0
    q = _quad_form(precision, phi_ctrl)
    if q <= 0.0:
        return 0.0
    return q / (p0 * n2) - _EPI_NOVELTY_FLOOR


def _active_ctrl_novelty(
    precision: FloatArray,
    avg_phi: FloatArray,
    roles: UInt8Array,
    rj: int,
    j: int,
    d: int,
    nf_r: int,
) -> float:
    """Novelty excess of the currently driving control part of ``avg_phi``, conditioned on
    the rest of the operating point.

    ``c`` holds the level and lag slots of every control that can drive ``rj``; ``o`` is the
    remainder of ``avg_phi`` (intercept, states, exogenous inputs). The extra rate-head
    leverage the controls add, ``phi'P phi - o'P o = 2 o'P c + c'P c``, is compared with the
    own-state prior: ~1 for a control never excited in this context, and <= 0 for a parked or
    routinely cycled control, whose slots are collinear with what was already learned (the
    cross term cancels their individual prior variance). It falls as that operating point is
    learned, so no tick counter is involved.
    """
    p0 = float(precision[1 + j, 1 + j])
    if not (p0 > 1e-12):
        return 0.0
    phi = np.zeros(nf_r, dtype=np.float64)
    for k in range(d):
        if int(roles[k]) == ROLE_CONTROL and can_drive(ROLE_CONTROL, rj):
            phi[1 + k] = float(avg_phi[1 + k])
            phi[1 + d + k] = float(avg_phi[1 + d + k])
    n2 = 0.0
    for kk in range(1, 1 + 2 * d):
        fk = float(phi[kk])
        n2 += fk * fk
    if n2 <= 0.0:
        return 0.0
    px = matvec_rows(precision, phi)
    quad = 0.0
    cross = 0.0
    for a in range(nf_r):
        ca = float(phi[a])
        if ca != 0.0:
            quad += ca * float(px[a])
        else:
            oa = float(avg_phi[a])
            if oa != 0.0:
                cross += oa * float(px[a])
    lev = 2.0 * cross + quad
    if lev <= 0.0:
        return 0.0
    return lev / (p0 * n2) - _EPI_NOVELTY_FLOOR


def _parse_hold(
    hold: Mapping[str, HoldValue] | None,
    registry: Mapping[str, int],
    binary: BoolArray,
) -> tuple[
    BoolArray,
    FloatArray,
    IntArray,
    dict[int, Callable[[int], int | float]],
    dict[int, FloatArray],
    int,
]:
    """Validate and pack a ``hold`` mapping into dense cursor arrays."""
    d = len(binary)
    hold_mask = np.zeros(d, dtype=bool)
    hold_lens = np.zeros(d, dtype=np.int64)
    callables: dict[int, Callable[[int], int | float]] = {}
    seq_map: dict[int, FloatArray] = {}
    max_seq_len = 1

    if hold is not None:
        for k, raw_val in hold.items():
            if k not in registry:
                raise KeyError(k)
            j = registry[k]
            hold_mask[j] = True
            if callable(raw_val):
                callables[j] = raw_val
                hold_lens[j] = -1
            elif (isinstance(raw_val, np.ndarray) and raw_val.ndim != 0) or (
                isinstance(raw_val, Sequence) and not isinstance(raw_val, (str, bytes))
            ):
                if isinstance(raw_val, np.ndarray) and raw_val.ndim != 1:
                    raise ValueError("hold array must be 1-D")
                if len(raw_val) == 0:
                    raise ValueError("hold sequence must be non-empty")
                vals = np.empty(len(raw_val), dtype=np.float64)
                for idx, item in enumerate(raw_val):
                    fv = float(item)
                    if not np.isfinite(fv):
                        raise ValueError("hold values must be finite")
                    if binary[j] and fv not in (0.0, 1.0):
                        raise ValueError("hold values must be 0/1 on binary channels")
                    vals[idx] = fv
                seq_map[j] = vals
                hold_lens[j] = len(vals)
                if len(vals) > max_seq_len:
                    max_seq_len = len(vals)
            else:
                fv = float(raw_val)
                if not np.isfinite(fv):
                    raise ValueError("hold values must be finite")
                if binary[j] and fv not in (0.0, 1.0):
                    raise ValueError("hold values must be 0/1 on binary channels")
                seq_map[j] = np.array([fv], dtype=np.float64)
                hold_lens[j] = 1

    hold_seq = np.full((max_seq_len, d), np.nan, dtype=np.float64)
    for j, arr in seq_map.items():
        hold_seq[: len(arr), j] = arr
    eff_max_seq = max_seq_len if len(seq_map) > 0 else 0
    return hold_mask, hold_seq, hold_lens, callables, seq_map, eff_max_seq


@dataclass(slots=True)
class _NumpyRolloutWorkspace:
    """Precomputed static parameters + mutable cursor state for NumPy rollouts."""

    sim_xhat: FloatArray
    sim_ring: FloatArray
    sim_stamps: IntArray
    epi_std: FloatArray
    cur_k: int
    settle_streak: int
    hold_start_k: int
    t_now: int
    d: int
    binary: BoolArray
    roles: UInt8Array
    is_ctrl: BoolArray
    real_valid: BoolArray
    real_ctrl: BoolArray
    real_nonctrl: BoolArray
    safe_scale: FloatArray
    safe_first: FloatArray
    ctrl_scale: FloatArray
    has_rate_arr: BoolArray
    has_eq_arr: BoolArray
    drive_mask: BoolArray
    active: BoolArray
    any_active: bool
    do_rate: BoolArray
    do_eq: BoolArray
    any_eq: bool
    eq_step_pull: FloatArray
    trust_arr: FloatArray
    rate_cap_phys: FloatArray
    dist_drift_arr: FloatArray
    lo_b: FloatArray
    hi_b: FloatArray
    pair_compat: BoolArray
    has_any_pair: bool
    rw_0: FloatArray
    rw_1: FloatArray
    rw_2: FloatArray
    rw_own: FloatArray
    eq_w_0: FloatArray
    eq_w_feat: FloatArray
    rate_precision: FloatArray
    epi_sig_phys: FloatArray
    epi_damp: FloatArray
    epi_cap: FloatArray
    epi_prior_phys: FloatArray
    epi_p0: FloatArray
    bin_idx: IntArray
    has_bin: bool
    zero_d: FloatArray
    blag_all: FloatArray
    phi_buf: FloatArray
    phi_ctrl_buf: FloatArray


def _init_rollout_numpy(
    s: FusionState,
    t_now: int,
    binary: BoolArray,
    last: FloatArray,
    first: FloatArray,
    scale: FloatArray,
    low: FloatArray,
    high: FloatArray,
    hold_mask: BoolArray,
    roles: UInt8Array,
    include_disturbance: bool = True,
) -> _NumpyRolloutWorkspace:
    """O(D) initialization of a read-only NumPy rollout cursor (0 steps run)."""
    d = len(binary)
    nf_r = 2 * d + 2
    own_pos = nf_r - 1

    sim_xhat = np.empty(d, dtype=np.float64)
    for j in range(d):
        sim_xhat[j] = float(s.xhat[j]) if np.isfinite(s.xhat[j]) else float(last[j])
    sim_ring = s.ring.copy()
    sim_stamps = s.ring_stamps.copy()

    drive_mask = np.zeros((d, d), dtype=bool)
    for j in range(d):
        rj = int(roles[j])
        for k in range(d):
            if k != j and can_drive(int(roles[k]), rj):
                drive_mask[j, k] = True

    lo_b = np.zeros(d, dtype=np.float64)
    hi_b = np.zeros(d, dtype=np.float64)
    rate_cap_n = np.full(d, _MAX_RATE_SCALE, dtype=np.float64)
    eq_pull_arr = np.zeros(d, dtype=np.float64)
    trust_arr = np.ones(d, dtype=np.float64)
    has_rate_arr = np.zeros(d, dtype=bool)
    has_eq_arr = np.zeros(d, dtype=bool)
    dist_drift_arr = np.zeros(d, dtype=np.float64)
    epi_sig_phys = np.zeros(d, dtype=np.float64)
    epi_prior_phys = np.zeros(d, dtype=np.float64)
    epi_p0 = np.zeros(d, dtype=np.float64)

    for j in range(d):
        rj = int(roles[j])
        if (
            binary[j]
            or rj == ROLE_CONTROL
            or not np.isfinite(sim_xhat[j])
            or not np.isfinite(first[j])
            or scale[j] <= 0.0
        ):
            continue
        sc_j = float(scale[j])
        xh_j = float(sim_xhat[j])
        has_lohi = bool(np.isfinite(low[j]) and np.isfinite(high[j]))
        rng_j = float(high[j] - low[j]) if has_lohi else 0.0
        span_j = rng_j if rng_j > sc_j else sc_j

        ctrl_cap_n = 0.0
        max_ctrl_gain = 0.0
        for k in range(d):
            if (
                drive_mask[j, k]
                and int(roles[k]) == ROLE_CONTROL
                and (np.isfinite(sim_xhat[k]) or hold_mask[k])
            ):
                w1 = float(s.rate_weights[j, 1 + k])
                w2 = float(s.rate_weights[j, 1 + d + k])
                w_ck = abs(w1) + abs(w2)
                ctrl_cap_n += w_ck
                g_k = abs(w1 + w2)
                if abs(w1) > g_k:
                    g_k = abs(w1)
                if abs(w2) > g_k:
                    g_k = abs(w2)
                g_k *= sc_j
                if g_k > max_ctrl_gain:
                    max_ctrl_gain = g_k
        ctrl_cap_n *= _CTRL_CAP_GAIN
        ep_j = max_ctrl_gain
        sp2 = 2.0 * float(s.step_speed[j]) * sc_j
        if sp2 > ep_j:
            ep_j = sp2
        spn = 0.01 * span_j
        if spn > ep_j:
            ep_j = spn
        epi_prior_phys[j] = ep_j
        epi_p0[j] = float(s.rate_precision[j, 1 + j, 1 + j])
        max_span_cap = max(_MAX_RATE_SCALE, 0.5 * (span_j / sc_j))
        rc = max(_MAX_RATE_SCALE, 3.5 * float(s.step_speed[j]), ctrl_cap_n)
        rate_cap_n[j] = min(rc, max_span_cap, _MAX_RATE_CAP)

        lo_mult = 1.0
        hi_mult = 1.0
        if (
            has_lohi
            and rng_j > 0.0
            and int(s.rate_labels[j]) >= _WARM_LABELS
            and np.isfinite(s.obs_mean[j])
        ):
            pos = max(0.0, min(1.0, (float(s.obs_mean[j]) - float(low[j])) / rng_j))
            lo_mult = max(_MIN_BOUND_MULT, min(1.0, (pos - _POS_LO_TIGHT) / _POS_BLEND_SPAN))
            hi_mult = max(_MIN_BOUND_MULT, min(1.0, (_POS_HI_TIGHT - pos) / _POS_BLEND_SPAN))
        lo_b[j] = (
            (float(low[j]) - 4.0 * sc_j * lo_mult) if np.isfinite(low[j]) else (xh_j - 4.0 * sc_j)
        )
        hi_b[j] = (
            (float(high[j]) + 4.0 * sc_j * hi_mult) if np.isfinite(high[j]) else (xh_j + 4.0 * sc_j)
        )

        n_other_real_j = 0
        for k in range(d):
            if (
                drive_mask[j, k]
                and not binary[k]
                and int(roles[k]) != ROLE_CONTROL
                and (np.isfinite(sim_xhat[k]) or hold_mask[k])
            ):
                n_other_real_j += 1

        has_rate_arr[j] = int(s.rate_labels[j]) >= _WARM_LABELS
        has_eq_j = int(s.eq_labels[j]) >= _WARM_LABELS and n_other_real_j >= 1
        has_eq_arr[j] = has_eq_j

        if (
            include_disturbance
            and rj == ROLE_STATE
            and float(s.dist_prob[j]) >= _DIST_ROLLOUT_MIN_PROB
        ):
            dist_drift_arr[j] = float(s.dist_prob[j]) * float(s.dist_drift[j])

        base_sig = max(0.25 * float(s.step_speed[j]), 1e-4)
        if int(s.dist_count[j]) > 0:
            sig_n_j = max(float(s.dist_scale[j]) / sc_j, base_sig)
        else:
            sig_n_j = base_sig
        epi_sig_phys[j] = sc_j * sig_n_j

        if has_eq_j:
            eq_skill = 0.0
            if float(s.eq_mad[j]) > 1e-6:
                eq_skill = max(0.0, min(1.0, 1.0 - float(s.eq_err[j]) / float(s.eq_mad[j])))
            elif int(s.eq_labels[j]) < 15:
                eq_skill = 0.5
            step_frac = (float(s.step_speed[j]) * sc_j) / span_j
            speed_ratio = max(1.0, step_frac / _REF_STEP_FRAC)
            cadence_pull = _EQ_PULL * speed_ratio * eq_skill
            high_skill = max(0.0, (eq_skill - _SKILL_BOOST_LO) / (1.0 - _SKILL_BOOST_LO))
            skill_pull = _EQ_PULL * eq_skill + 0.22 * high_skill * high_skill
            eq_pull = min(_EQ_PULL_MAX, max(cadence_pull, skill_pull))
            ctrl_w = 0.0
            other_w = 0.0
            for k in range(d):
                if not drive_mask[j, k]:
                    continue
                w_mag = abs(float(s.rate_weights[j, 1 + k])) + abs(
                    float(s.rate_weights[j, 1 + d + k])
                )
                if int(roles[k]) == ROLE_CONTROL:
                    ctrl_w += w_mag
                else:
                    other_w += w_mag
            tot_w = ctrl_w + other_w
            ctrl_frac = (ctrl_w / tot_w) if tot_w > 1e-9 else 0.0
            unactuated = 1.0 - ctrl_frac / _ACT_GUARD
            if unactuated > 0.0 and eq_skill > 0.55:
                if unactuated > 1.0:
                    unactuated = 1.0
                eq_hi = min(1.0, (eq_skill - 0.55) / 0.35)
                eq_adv = 0.0
                if int(s.shadow_count[j]) >= _SHADOW_WARM and float(s.shadow_err[j]) > 1e-9:
                    eq_mae_phys = 3.0 * sc_j * float(s.eq_err[j])
                    adv = 1.0 - eq_mae_phys / float(s.shadow_err[j])
                    if adv > 0.0:
                        eq_adv = min(1.0, adv)
                static_pull = min(
                    _STATIC_PULL_MAX,
                    unactuated * (0.90 * eq_hi * eq_hi + 0.35 * eq_adv * eq_skill),
                )
                if static_pull > eq_pull:
                    eq_pull = static_pull
            eq_pull_arr[j] = eq_pull

        trust_arr[j] = _compute_trust(
            s, j, rj, d, roles, sc_j, span_j, bool(has_rate_arr[j]), has_eq_j
        )

    is_ctrl = roles == ROLE_CONTROL
    is_exo = roles == ROLE_EXOGENOUS
    real_valid = (~binary) & np.isfinite(first) & (scale > 0.0)
    real_ctrl = real_valid & is_ctrl
    real_nonctrl = real_valid & (~is_ctrl)
    safe_scale = np.where(real_valid, scale, 1.0)
    safe_first = np.where(real_valid, first, 0.0)
    has_lohi_all = np.isfinite(low) & np.isfinite(high)
    rng_all = np.where(has_lohi_all, high - low, 0.0)
    ctrl_scale = np.where(
        real_ctrl,
        np.maximum(safe_scale, rng_all),
        np.where(real_valid & is_exo, np.maximum(safe_scale, rng_all / 3.0), safe_scale),
    )
    active = (
        (~binary) & (~is_ctrl) & (~hold_mask) & np.isfinite(sim_xhat) & (has_rate_arr | has_eq_arr)
    )
    do_rate = active & has_rate_arr
    eq_step_pull = trust_arr * eq_pull_arr
    do_eq = active & has_eq_arr & (eq_step_pull > 0.0)
    rate_cap_phys = rate_cap_n * safe_scale

    pair_compat = (
        drive_mask
        & real_nonctrl[:, None]
        & real_nonctrl[None, :]
        & (np.abs(safe_first[None, :] - safe_first[:, None]) <= 10.0 * safe_scale[:, None])
        & (ctrl_scale[None, :] <= 5.0 * safe_scale[:, None])
        & (safe_scale[:, None] <= 5.0 * ctrl_scale[None, :])
    )

    rw_0 = s.rate_weights[:, 0].copy()
    rw_1 = np.where(drive_mask, s.rate_weights[:, 1 : 1 + d], 0.0)
    rw_2 = np.where(drive_mask, s.rate_weights[:, 1 + d : 1 + 2 * d], 0.0)
    rw_own = np.minimum(s.rate_weights[:, own_pos], -_MIN_DAMP)

    epi_damp = np.clip(np.abs(rw_own), _MIN_DAMP, 0.5)
    epi_cap = np.maximum(0.5 * (hi_b - lo_b), 0.0)

    eq_w_0 = s.eq_weights[:, 0].copy()
    eq_w_feat = np.where(drive_mask & real_nonctrl[None, :], s.eq_weights[:, 1:], 0.0)
    bin_idx = np.flatnonzero(binary).astype(np.int64)

    return _NumpyRolloutWorkspace(
        sim_xhat=sim_xhat,
        sim_ring=sim_ring,
        sim_stamps=sim_stamps,
        epi_std=np.zeros(d, dtype=np.float64),
        cur_k=0,
        settle_streak=0,
        hold_start_k=0,
        t_now=t_now,
        d=d,
        binary=binary,
        roles=roles,
        is_ctrl=is_ctrl,
        real_valid=real_valid,
        real_ctrl=real_ctrl,
        real_nonctrl=real_nonctrl,
        safe_scale=safe_scale,
        safe_first=safe_first,
        ctrl_scale=ctrl_scale,
        has_rate_arr=has_rate_arr,
        has_eq_arr=has_eq_arr,
        drive_mask=drive_mask,
        active=active,
        any_active=bool(np.any(active)),
        do_rate=do_rate,
        do_eq=do_eq,
        any_eq=bool(np.any(do_eq)),
        eq_step_pull=eq_step_pull,
        trust_arr=trust_arr,
        rate_cap_phys=rate_cap_phys,
        dist_drift_arr=dist_drift_arr,
        lo_b=lo_b,
        hi_b=hi_b,
        pair_compat=pair_compat,
        has_any_pair=bool(np.any(pair_compat)),
        rw_0=rw_0,
        rw_1=rw_1,
        rw_2=rw_2,
        rw_own=rw_own,
        eq_w_0=eq_w_0,
        eq_w_feat=eq_w_feat,
        rate_precision=s.rate_precision,
        epi_sig_phys=epi_sig_phys,
        epi_damp=epi_damp,
        epi_cap=epi_cap,
        epi_prior_phys=epi_prior_phys,
        epi_p0=epi_p0,
        bin_idx=bin_idx,
        has_bin=len(bin_idx) > 0,
        zero_d=np.zeros(d, dtype=np.float64),
        blag_all=np.zeros(d, dtype=np.float64),
        phi_buf=np.zeros(nf_r, dtype=np.float64),
        phi_ctrl_buf=np.zeros(nf_r, dtype=np.float64),
    )


def _clone_ws_numpy(
    ws: _NumpyRolloutWorkspace,
    new_hold_mask: BoolArray | None,
) -> _NumpyRolloutWorkspace:
    """O(D) clone of a NumPy rollout workspace, optionally switching hold mask at cur_k."""
    sim_xhat = ws.sim_xhat.copy()
    epi_std = ws.epi_std.copy()
    if new_hold_mask is not None:
        active = (
            (~ws.binary)
            & (~ws.is_ctrl)
            & (~new_hold_mask)
            & np.isfinite(sim_xhat)
            & (ws.has_rate_arr | ws.has_eq_arr)
        )
        do_rate = active & ws.has_rate_arr
        do_eq = active & ws.has_eq_arr & (ws.eq_step_pull > 0.0)
        any_active = bool(np.any(active))
        any_eq = bool(np.any(do_eq))
        epi_std = np.where(new_hold_mask, 0.0, epi_std)
        hold_start_k = ws.cur_k
    else:
        active = ws.active.copy()
        do_rate = ws.do_rate.copy()
        do_eq = ws.do_eq.copy()
        any_active = ws.any_active
        any_eq = ws.any_eq
        hold_start_k = ws.hold_start_k
    return _NumpyRolloutWorkspace(
        sim_xhat=sim_xhat,
        sim_ring=ws.sim_ring.copy(),
        sim_stamps=ws.sim_stamps.copy(),
        epi_std=epi_std,
        cur_k=ws.cur_k,
        settle_streak=0,
        hold_start_k=hold_start_k,
        t_now=ws.t_now,
        d=ws.d,
        binary=ws.binary,
        roles=ws.roles,
        is_ctrl=ws.is_ctrl,
        real_valid=ws.real_valid,
        real_ctrl=ws.real_ctrl,
        real_nonctrl=ws.real_nonctrl,
        safe_scale=ws.safe_scale,
        safe_first=ws.safe_first,
        ctrl_scale=ws.ctrl_scale,
        has_rate_arr=ws.has_rate_arr,
        has_eq_arr=ws.has_eq_arr,
        drive_mask=ws.drive_mask,
        active=active,
        any_active=any_active,
        do_rate=do_rate,
        do_eq=do_eq,
        any_eq=any_eq,
        eq_step_pull=ws.eq_step_pull,
        trust_arr=ws.trust_arr,
        rate_cap_phys=ws.rate_cap_phys,
        dist_drift_arr=ws.dist_drift_arr,
        lo_b=ws.lo_b,
        hi_b=ws.hi_b,
        pair_compat=ws.pair_compat,
        has_any_pair=ws.has_any_pair,
        rw_0=ws.rw_0,
        rw_1=ws.rw_1,
        rw_2=ws.rw_2,
        rw_own=ws.rw_own,
        eq_w_0=ws.eq_w_0,
        eq_w_feat=ws.eq_w_feat,
        rate_precision=ws.rate_precision,
        epi_sig_phys=ws.epi_sig_phys,
        epi_damp=ws.epi_damp,
        epi_cap=ws.epi_cap,
        epi_prior_phys=ws.epi_prior_phys,
        epi_p0=ws.epi_p0,
        bin_idx=ws.bin_idx,
        has_bin=ws.has_bin,
        zero_d=ws.zero_d,
        blag_all=np.zeros(ws.d, dtype=np.float64),
        phi_buf=np.zeros(2 * ws.d + 2, dtype=np.float64),
        phi_ctrl_buf=np.zeros(2 * ws.d + 2, dtype=np.float64),
    )


def _propagate_epi_numpy(
    ws: _NumpyRolloutWorkspace,
    phi1: FloatArray | None,
    base_col1: FloatArray,
    base_col2: FloatArray,
    finite_x: BoolArray,
    z_all: FloatArray,
) -> None:
    """Control-conditioned epistemic std propagation via RLS inverse Gram leverage."""
    d = ws.d
    own_pos = 2 * d + 1
    phi_buf = ws.phi_buf
    phi_ctrl = ws.phi_ctrl_buf
    for j in range(d):
        if not ws.do_rate[j]:
            ws.epi_std[j] = 0.0
            continue
        phi_buf[0] = 1.0
        dm_j = ws.drive_mask[j]
        row1 = phi1[j] if phi1 is not None else base_col1
        has_ctrl_feat = False
        for k in range(d):
            if dm_j[k] and finite_x[k]:
                v1 = float(row1[k])
                v2 = float(base_col2[k])
                phi_buf[1 + k] = v1
                phi_buf[1 + d + k] = v2
                if ws.is_ctrl[k]:
                    phi_ctrl[1 + k] = v1
                    phi_ctrl[1 + d + k] = v2
                    if v1 != 0.0 or v2 != 0.0:
                        has_ctrl_feat = True
                else:
                    phi_ctrl[1 + k] = 0.0
                    phi_ctrl[1 + d + k] = 0.0
            else:
                phi_buf[1 + k] = 0.0
                phi_buf[1 + d + k] = 0.0
                phi_ctrl[1 + k] = 0.0
                phi_ctrl[1 + d + k] = 0.0
        phi_buf[own_pos] = float(z_all[j])
        q_j = _quad_form(ws.rate_precision[j], phi_buf)
        if q_j < 0.0:
            q_j = 0.0
        epi_obs = float(ws.epi_sig_phys[j]) * math.sqrt(q_j)
        p0_j = float(ws.epi_p0[j])
        if has_ctrl_feat and p0_j > 1e-12:
            r_u = _ctrl_novelty_excess(ws.rate_precision[j], phi_ctrl, p0_j, d)
            if r_u > 0.0:
                epi_u = float(ws.epi_prior_phys[j]) * math.sqrt(r_u)
                epi_step = safe_hypot(epi_obs, epi_u)
            else:
                epi_step = epi_obs
        else:
            epi_step = epi_obs
        new_epi = (1.0 - float(ws.epi_damp[j])) * float(ws.epi_std[j]) + float(
            ws.trust_arr[j]
        ) * epi_step
        cap_e = float(ws.epi_cap[j])
        if new_epi > cap_e:
            new_epi = cap_e
        elif new_epi < 0.0:
            new_epi = 0.0
        ws.epi_std[j] = new_epi


def _rate_acc_ordered(
    rw_0: FloatArray,
    rw_1: FloatArray,
    rw_2: FloatArray,
    rw_own: FloatArray,
    level: FloatArray,
    phi1: FloatArray | None,
    lag: FloatArray,
    z_all: FloatArray,
    finite_x: BoolArray,
) -> FloatArray:
    """Rollout rate-head sum ``w0 + sum_k w1_k*level_k + sum_k w2_k*lag_k + w_own*z``,
    accumulated one term at a time in ascending feature order (finite drivers only), the
    same IEEE operation sequence as the Numba and C++20 kernels. ``@`` / ``einsum`` are not
    used here because their summation order is implementation-defined.

    Leading axes (``...``) are candidates; the last axis is the target channel. ``phi1``,
    when given, holds per-target level features ``(..., j, k)`` and overrides ``level``.
    """
    acc = np.array(np.broadcast_to(rw_0, z_all.shape), dtype=np.float64)
    for k in range(rw_0.shape[0]):
        v = phi1[..., :, k] if phi1 is not None else level[..., k, None]
        acc += np.where(finite_x[..., k, None], rw_1[:, k] * v, 0.0)
    for k in range(rw_0.shape[0]):
        acc += np.where(finite_x[..., k, None], rw_2[:, k] * lag[..., k, None], 0.0)
    return acc + rw_own * z_all


def _eq_acc_ordered(
    eq_w_0: FloatArray, eq_w_feat: FloatArray, ze_all: FloatArray, finite_x: BoolArray
) -> FloatArray:
    """Equilibrium-head sum ``w0 + sum_k w_k*ze_k`` in ascending feature order (finite
    drivers only), matching the Numba and C++20 kernels operation for operation."""
    se = np.array(np.broadcast_to(eq_w_0, ze_all.shape), dtype=np.float64)
    for k in range(eq_w_0.shape[0]):
        se += np.where(finite_x[..., k, None], eq_w_feat[:, k] * ze_all[..., k, None], 0.0)
    return se


def _rollout_step_numpy(
    ws: _NumpyRolloutWorkspace,
    hold_mask: BoolArray,
    hold_seq: FloatArray,
    hold_lens: IntArray,
    rel_idx: int,
    compute_epi: bool = True,
) -> float:
    """Advance ``ws`` by one tick in place; returns max relative delta across active channels.

    ``compute_epi=False`` skips the epistemic-std propagation (``ws.epi_std`` is
    then left stale); the simulated state is identical either way.
    """
    step_k = ws.cur_k + 1
    rel_step = step_k - ws.hold_start_k
    sim_t = ws.t_now + step_k
    sim_xhat = ws.sim_xhat
    for j in range(ws.d):
        if hold_mask[j]:
            hlen = int(hold_lens[j])
            if hlen > 0:
                idx = (rel_step - 1) if rel_step <= hlen else (hlen - 1)
                sim_xhat[j] = float(hold_seq[idx, j])
            else:
                sim_xhat[j] = float(hold_seq[rel_idx, j])
            ws.epi_std[j] = 0.0

    max_rel_delta = 0.0
    if ws.any_active:
        prev_xhat = sim_xhat.copy()
        finite_x = np.isfinite(sim_xhat)
        x_clean = np.where(finite_x, sim_xhat, 0.0)
        valid_rv = ws.real_valid & finite_x
        valid_nc = ws.real_nonctrl & finite_x
        valid_rc = ws.real_ctrl & finite_x
        u = np.where(valid_nc, (x_clean - ws.safe_first) / ws.ctrl_scale, 0.0)
        z_std = np.where(valid_nc, np.arcsinh(u) / 3.0, 0.0)
        z_ctrl = np.where(
            valid_rc,
            3.0
            * np.arcsinh(
                np.where(valid_rc, ((x_clean - ws.safe_first) / ws.ctrl_scale) / 3.0, 0.0)
            ),
            0.0,
        )
        z_all = np.where(ws.is_ctrl, z_ctrl, z_std)
        ze_all = np.where(valid_nc, np.clip(u / 3.0, -_EQ_LIN_CAP, _EQ_LIN_CAP), 0.0)

        prev_t = sim_t - _VEL_LAG
        prev_slot = prev_t % _RING_SPAN
        if prev_t >= 0 and int(ws.sim_stamps[prev_slot]) == prev_t:
            prev_row = ws.sim_ring[prev_slot]
            p_ok = valid_rv & np.isfinite(prev_row)
            p_clean = np.where(p_ok, prev_row, 0.0)
            dz_all = np.where(
                p_ok, np.arcsinh(np.where(p_ok, (x_clean - p_clean) / ws.ctrl_scale, 0.0)), 0.0
            )
        else:
            dz_all = ws.zero_d

        if ws.has_bin:
            ws.blag_all[:] = 0.0
            for bi in ws.bin_idx:
                bsum = 0.0
                bcnt = 0
                for lag_b in range(_BIN_LAG_LO, _BIN_LAG_HI + 1):
                    at = sim_t - lag_b
                    if at >= 0:
                        sl = at % _RING_SPAN
                        if int(ws.sim_stamps[sl]) == at and np.isfinite(ws.sim_ring[sl, bi]):
                            bsum += float(ws.sim_ring[sl, bi])
                            bcnt += 1
                ws.blag_all[bi] = (
                    (bsum / bcnt) if bcnt > 0 else (float(x_clean[bi]) if finite_x[bi] else 0.0)
                )

        base_col1 = np.where(ws.binary, np.where(finite_x, x_clean, 0.0), z_all)
        base_col2 = np.where(finite_x, np.where(ws.binary, ws.blag_all, dz_all), 0.0)

        phi1: FloatArray | None = None
        if ws.has_any_pair:
            pair_ok = ws.pair_compat & finite_x[None, :] & finite_x[:, None]
            pair_diff = np.where(
                pair_ok, (x_clean[None, :] - x_clean[:, None]) / ws.safe_scale[:, None], 0.0
            )
            phi1 = np.where(pair_ok, np.arcsinh(pair_diff) / 3.0, base_col1[None, :])

        rate_acc = _rate_acc_ordered(
            ws.rw_0, ws.rw_1, ws.rw_2, ws.rw_own, base_col1, phi1, base_col2, z_all, finite_x
        )
        rate = np.where(
            ws.do_rate,
            np.clip(rate_acc * ws.safe_scale, -ws.rate_cap_phys, ws.rate_cap_phys),
            0.0,
        )
        nx = x_clean + ws.trust_arr * rate + ws.dist_drift_arr

        if ws.any_eq:
            se = np.clip(
                _eq_acc_ordered(ws.eq_w_0, ws.eq_w_feat, ze_all, finite_x),
                -_EQ_LIN_CAP,
                _EQ_LIN_CAP,
            )
            z_eq = np.clip(ws.safe_first + ws.safe_scale * (se * 3.0), ws.lo_b, ws.hi_b)
            nx = np.where(ws.do_eq, nx + ws.eq_step_pull * (z_eq - nx), nx)

        nx = np.clip(nx, ws.lo_b, ws.hi_b)

        # Control-conditioned epistemic std propagation via RLS inverse Gram leverage
        if compute_epi:
            _propagate_epi_numpy(ws, phi1, base_col1, base_col2, finite_x, z_all)

        sim_xhat[:] = np.where(ws.active, nx, sim_xhat)
        rel_deltas = np.where(
            ws.active,
            np.abs(sim_xhat - prev_xhat) / np.maximum(ws.safe_scale, 1e-9),
            0.0,
        )
        max_rel_delta = float(np.max(rel_deltas))

    sl_w = sim_t % _RING_SPAN
    ws.sim_ring[sl_w] = sim_xhat
    ws.sim_stamps[sl_w] = sim_t
    ws.cur_k = step_k
    return max_rel_delta


def _clone_ws_numba(
    ws: tuple[Any, ...],
    roles: UInt8Array,
    binary: BoolArray,
    cur_k: int,
    new_hold_mask: BoolArray | None,
) -> tuple[Any, ...]:
    """O(D) clone of a Numba rollout workspace tuple, optionally switching hold mask at cur_k."""
    sim_xhat = ws[0].copy()
    sim_ring = ws[1].copy()
    sim_stamps = ws[2].copy()
    step_state = ws[3].copy()
    step_state[1] = 0
    epi_std = ws[21].copy()
    if new_hold_mask is not None:
        step_state[2] = cur_k
        has_rate_arr = ws[18]
        has_eq_arr = ws[19]
        is_ctrl = roles == ROLE_CONTROL
        active = (
            (~binary)
            & (~is_ctrl)
            & (~new_hold_mask)
            & np.isfinite(sim_xhat)
            & (has_rate_arr | has_eq_arr)
        )
        epi_std = np.where(new_hold_mask, 0.0, epi_std)
    else:
        active = ws[20].copy()
    return (
        sim_xhat,
        sim_ring,
        sim_stamps,
        step_state,
        *ws[4:20],
        active,
        epi_std,
        *ws[22:],
    )


class Rollout:
    """Lazy, demand-driven, read-only counterfactual rollout cursor.

    Constructed in ``O(D)`` time via :meth:`echo.CoupledForecaster.rollout` with
    **0 simulation steps** executed up front. Advances lazily on demand for
    :meth:`at`, :meth:`sample`, :meth:`time_to`, :meth:`epistemic_uncertainty`,
    and :meth:`uncertainty`, caching every stepped tick in a growable buffer so
    earlier or repeated queries never re-simulate. Supports ``O(D)`` branching
    via :meth:`fork` / :meth:`clone` and batched evaluation via
    :func:`rollout_batch`. Raises ``RuntimeError("rollout cursor is stale")`` if
    queried after any subsequent ``observe()``, ``retire()``, or ``register()``
    on the parent model.

    Modelling assumptions:

    - **Disturbance persistence.** With ``include_disturbance=True``, each
      state channel whose disturbance posterior ``p`` is at least
      ``_DIST_ROLLOUT_MIN_PROB`` gets the current expected drift ``p * drift``
      added on every simulated step for the whole horizon. The rollout does not
      apply the live filter's regime decay (sticky Markov prior, drift decay
      once ``p`` falls), so a short-lived disturbance is extrapolated as
      persistent. Long horizons and :meth:`time_to` crossings can therefore be
      driven by that assumed-constant drift alone. Pass
      ``include_disturbance=False`` to roll out the learned dynamics only.
    - **Uncertainty calibration.** :meth:`uncertainty` is calibrated from
      single-channel-blackout shadow error: each channel is blacked out alone
      while every other channel stays observed. It is not the joint open-loop
      error of this rollout, where all unheld channels are simulated together,
      and can underestimate it for coupled channels at long horizons.
    """

    __slots__ = (
        "_fresh_check",
        "_error_fn",
        "_registry",
        "_binary",
        "_roles",
        "_last",
        "_last_time",
        "_first",
        "_scale",
        "_low",
        "_high",
        "_period",
        "_fusion",
        "_t_now",
        "_d",
        "_backend",
        "_include_disturbance",
        "_hold_mask",
        "_hold_seq",
        "_hold_lens",
        "_callables",
        "_has_callable",
        "_max_seq_len",
        "_hold_start_k",
        "_ws_np",
        "_ws_nb",
        "_cache",
        "_epi_cache",
        "_cur_k",
        "_epi_lazy",
        "_epi_k",
        "_epi_ws",
        "_epi_ws_nb",
        "_epi_parent",
        "_epi_fork_mask",
        "_epi_pending_zero",
    )

    def __init__(
        self,
        *,
        fusion: FusionState,
        t_now: int,
        registry: Mapping[str, int],
        binary: BoolArray,
        roles: UInt8Array,
        last: FloatArray,
        last_time: FloatArray,
        first: FloatArray,
        scale: FloatArray,
        low: FloatArray,
        high: FloatArray,
        period: IntArray,
        hold: Mapping[str, HoldValue] | None,
        backend: str,
        fresh_check: Callable[[], bool],
        error_fn: Callable[[float], Mapping[str, Any]],
        include_disturbance: bool = True,
    ) -> None:
        self._fresh_check = fresh_check
        self._error_fn = error_fn
        self._registry: dict[str, int] = dict(registry)
        self._binary = binary
        self._roles = roles
        self._last = last
        self._last_time = last_time
        self._first = first
        self._scale = scale
        self._low = low
        self._high = high
        self._period = period
        self._fusion = fusion
        self._t_now = t_now
        d = len(binary)
        self._d = d
        self._backend = backend
        self._include_disturbance = bool(include_disturbance)

        hold_mask, hold_seq, hold_lens, callables, seq_map, max_seq_len = _parse_hold(
            hold, self._registry, binary
        )
        self._hold_mask = hold_mask
        self._hold_seq = hold_seq
        self._hold_lens = hold_lens
        self._callables = callables
        self._has_callable = len(callables) > 0
        self._max_seq_len = max_seq_len
        self._hold_start_k = 0

        self._ws_np: _NumpyRolloutWorkspace | None = None
        self._ws_nb: tuple[Any, ...] | None = None
        if backend == "numba" and _acceleration.available():
            self._ws_nb = _acceleration.fusion_rollout_init(
                fusion,
                t_now,
                binary,
                roles,
                last,
                first,
                scale,
                low,
                high,
                hold_mask,
                self._include_disturbance,
            )
            init_xhat = self._ws_nb[0]
        else:
            self._ws_np = _init_rollout_numpy(
                fusion,
                t_now,
                binary,
                last,
                first,
                scale,
                low,
                high,
                hold_mask,
                roles,
                include_disturbance=self._include_disturbance,
            )
            init_xhat = self._ws_np.sim_xhat

        init_cap = 64
        cache = np.full((init_cap, d), np.nan, dtype=np.float64)
        epi_cache = np.zeros((init_cap, d), dtype=np.float64)
        for j in range(d):
            if binary[j]:
                cache[0, j] = np.nan
            elif np.isfinite(init_xhat[j]):
                cache[0, j] = float(init_xhat[j])
            elif j in seq_map:
                cache[0, j] = float(seq_map[j][0])
            else:
                cache[0, j] = np.nan
        self._cache = cache
        self._epi_cache = epi_cache
        self._cur_k = 0
        # Lazy epistemic (NumPy and Numba): ``at``/``sample``/``time_to`` skip the
        # epistemic propagation; ``_epi_ws`` / ``_epi_ws_nb`` is a workspace snapshot
        # at step ``_epi_k`` that replays it on demand (bit-identical, same code path).
        # Callable holds stay eager so callables are never re-invoked.
        self._epi_lazy = False
        self._epi_k = 0
        self._epi_ws: _NumpyRolloutWorkspace | None = None
        self._epi_ws_nb: tuple[Any, ...] | None = None
        self._epi_parent: Rollout | None = None
        self._epi_fork_mask: BoolArray | None = None
        self._epi_pending_zero: tuple[int, BoolArray] | None = None
        if not self._has_callable:
            if self._ws_nb is not None:
                self._epi_lazy = True
                self._epi_ws_nb = _clone_ws_numba(self._ws_nb, roles, binary, 0, None)
            elif self._ws_np is not None:
                self._epi_lazy = True
                self._epi_ws = _clone_ws_numpy(self._ws_np, None)

    def _materialize_epi(self) -> None:
        """Bring a lazy cursor's epistemic rows and ``_epi_ws`` / ``_epi_ws_nb`` up to ``_cur_k``.

        Replays the skipped steps through the backend rollout step with epistemic
        propagation on, from a snapshot taken where it was last valid, so rows are
        bit-identical to an eager rollout. Rows up to a fork point are taken from
        the (materialized) parent.
        """
        if not self._epi_lazy:
            return
        parent = self._epi_parent
        if parent is not None:
            k_f = self._epi_k
            parent._materialize_epi()
            self._epi_cache[: k_f + 1] = parent._epi_cache[: k_f + 1]
            # epi_cache[k] holds ws.epi_std after step k (zeros at k == 0); the fork
            # mask re-applies the zeroing done by forks at k_f with no step since.
            parent_std = parent._epi_cache[k_f].copy()
            fork_mask = self._epi_fork_mask
            restored_std = (
                np.where(fork_mask, 0.0, parent_std) if fork_mask is not None else parent_std
            )
            if self._epi_ws_nb is not None:
                self._epi_ws_nb[21][:] = restored_std
            else:
                assert self._epi_ws is not None
                self._epi_ws.epi_std = restored_std
            self._epi_parent = None
            self._epi_fork_mask = None
        n_steps = self._cur_k - self._epi_k
        if n_steps > 0:
            start_k = self._epi_k + 1
            epi_slice = self._epi_cache[start_k : self._cur_k + 1]
            if self._epi_ws_nb is not None:
                tmp_out = np.empty((n_steps, self._d), dtype=np.float64)
                _acceleration.fusion_rollout_advance(
                    self._epi_ws_nb,
                    self._hold_mask,
                    self._hold_seq,
                    self._hold_lens,
                    n_steps,
                    tmp_out,
                    epi_slice,
                    True,
                )
            else:
                epi_ws = self._epi_ws
                assert epi_ws is not None
                for i in range(n_steps):
                    _rollout_step_numpy(
                        epi_ws, self._hold_mask, self._hold_seq, self._hold_lens, i
                    )
                    epi_slice[i] = epi_ws.epi_std
            self._epi_k = self._cur_k

    def _ensure_epi_eager(self) -> None:
        """Materialize lazy epistemic state and switch to eager propagation."""
        if not self._epi_lazy:
            return
        self._materialize_epi()
        if self._ws_nb is not None:
            assert self._epi_ws_nb is not None
            self._ws_nb[21][:] = self._epi_ws_nb[21]
            self._epi_ws_nb = None
        else:
            assert self._ws_np is not None and self._epi_ws is not None
            self._ws_np.epi_std[:] = self._epi_ws.epi_std
            self._epi_ws = None
        self._epi_lazy = False

    def _check_fresh(self) -> None:
        if not self._fresh_check():
            raise RuntimeError("rollout cursor is stale")

    @property
    def steps_simulated(self) -> int:
        """Number of 1-minute rollout steps simulated so far (read-only diagnostic)."""
        return self._cur_k

    def fork(self, hold: Mapping[str, HoldValue] | None = None) -> Rollout:
        """Create an ``O(D)`` branched copy of this cursor at ``steps_simulated``.

        Preserves the already-simulated prefix ``0..steps_simulated`` without
        re-simulating. If ``hold`` is provided, installs the new hold spec from
        step ``steps_simulated + 1`` onward; otherwise retains the current hold.
        """
        self._check_fresh()
        child = object.__new__(Rollout)
        child._fresh_check = self._fresh_check
        child._error_fn = self._error_fn
        child._registry = self._registry
        child._binary = self._binary
        child._roles = self._roles
        child._last = self._last
        child._last_time = self._last_time
        child._first = self._first
        child._scale = self._scale
        child._low = self._low
        child._high = self._high
        child._period = self._period
        child._fusion = self._fusion
        child._t_now = self._t_now
        child._d = self._d
        child._backend = self._backend
        child._include_disturbance = self._include_disturbance

        new_hold_mask: BoolArray | None = None
        if hold is not None:
            hold_mask, hold_seq, hold_lens, callables, _seq_map, max_seq_len = _parse_hold(
                hold, self._registry, self._binary
            )
            child._hold_mask = hold_mask
            child._hold_seq = hold_seq
            child._hold_lens = hold_lens
            child._callables = callables
            child._has_callable = len(callables) > 0
            child._max_seq_len = max_seq_len
            child._hold_start_k = self._cur_k
            new_hold_mask = hold_mask
        else:
            child._hold_mask = self._hold_mask.copy()
            child._hold_seq = self._hold_seq.copy()
            child._hold_lens = self._hold_lens.copy()
            child._callables = dict(self._callables)
            child._has_callable = self._has_callable
            child._max_seq_len = self._max_seq_len
            child._hold_start_k = self._hold_start_k

        child._epi_lazy = False
        child._epi_k = self._cur_k
        child._epi_ws = None
        child._epi_ws_nb = None
        child._epi_parent = None
        child._epi_fork_mask = None
        child._epi_pending_zero = None

        if self._ws_nb is not None:
            child._ws_np = None
            if self._epi_lazy and (
                child._has_callable or (self._epi_parent is None and self._epi_k == self._cur_k)
            ):
                # The child needs (or can cheaply get) exact epistemic state at cur_k.
                self._materialize_epi()
            if self._epi_lazy and self._epi_k == self._cur_k and self._epi_parent is None:
                assert self._epi_ws_nb is not None
                epi_src_nb = self._epi_ws_nb  # same sim state as self._ws_nb, exact epi_std
            else:
                epi_src_nb = None
            if child._has_callable:
                # Callable holds stay eager (callables must not be re-invoked).
                child._ws_nb = _clone_ws_numba(
                    epi_src_nb if epi_src_nb is not None else self._ws_nb,
                    self._roles,
                    self._binary,
                    self._cur_k,
                    new_hold_mask,
                )
            else:
                child._ws_nb = _clone_ws_numba(
                    self._ws_nb, self._roles, self._binary, self._cur_k, new_hold_mask
                )
                child._epi_lazy = True
                if not self._epi_lazy:
                    child._epi_ws_nb = _clone_ws_numba(
                        child._ws_nb, self._roles, self._binary, self._cur_k, None
                    )
                elif epi_src_nb is not None:
                    child._epi_ws_nb = _clone_ws_numba(
                        epi_src_nb, self._roles, self._binary, self._cur_k, new_hold_mask
                    )
                else:
                    # Resolve epistemic rows up to the fork point from the parent later.
                    child._epi_ws_nb = _clone_ws_numba(
                        self._ws_nb, self._roles, self._binary, self._cur_k, new_hold_mask
                    )
                    child._epi_parent = self
                    zero = new_hold_mask
                    pend = self._epi_pending_zero
                    if pend is not None and pend[0] == self._cur_k:
                        zero = pend[1] if zero is None else (pend[1] | zero)
                    child._epi_fork_mask = zero
                    if zero is not None:
                        child._epi_pending_zero = (self._cur_k, zero)
        else:
            assert self._ws_np is not None
            child._ws_nb = None
            if self._epi_lazy and (
                child._has_callable or (self._epi_parent is None and self._epi_k == self._cur_k)
            ):
                # The child needs (or can cheaply get) exact epistemic state at cur_k.
                self._materialize_epi()
            if self._epi_lazy and self._epi_k == self._cur_k and self._epi_parent is None:
                assert self._epi_ws is not None
                epi_src = self._epi_ws  # same sim state as self._ws_np, exact epi_std
            else:
                epi_src = None
            if child._has_callable:
                # Callable holds stay eager (callables must not be re-invoked).
                child._ws_np = _clone_ws_numpy(
                    epi_src if epi_src is not None else self._ws_np, new_hold_mask
                )
            else:
                child._ws_np = _clone_ws_numpy(self._ws_np, new_hold_mask)
                child._epi_lazy = True
                if not self._epi_lazy:
                    child._epi_ws = _clone_ws_numpy(child._ws_np, None)
                elif epi_src is not None:
                    child._epi_ws = _clone_ws_numpy(epi_src, new_hold_mask)
                else:
                    # Resolve epistemic rows up to the fork point from the parent later.
                    child._epi_ws = _clone_ws_numpy(self._ws_np, new_hold_mask)
                    child._epi_parent = self
                    zero = new_hold_mask
                    pend = self._epi_pending_zero
                    if pend is not None and pend[0] == self._cur_k:
                        zero = pend[1] if zero is None else (pend[1] | zero)
                    child._epi_fork_mask = zero
                    if zero is not None:
                        child._epi_pending_zero = (self._cur_k, zero)

        needed = self._cur_k + 1
        cap = 64
        while cap < needed:
            cap *= 2
        cache = np.full((cap, self._d), np.nan, dtype=np.float64)
        cache[:needed] = self._cache[:needed]
        epi_cache = np.zeros((cap, self._d), dtype=np.float64)
        epi_cache[:needed] = self._epi_cache[:needed]
        child._cache = cache
        child._epi_cache = epi_cache
        child._cur_k = self._cur_k
        return child

    def clone(self, hold: Mapping[str, HoldValue] | None = None) -> Rollout:
        """Alias of :meth:`fork`."""
        return self.fork(hold)

    def _ensure_cache(self, needed_rows: int) -> None:
        cap = self._cache.shape[0]
        if needed_rows <= cap:
            return
        new_cap = cap
        while new_cap < needed_rows:
            new_cap *= 2
        grown = np.full((new_cap, self._d), np.nan, dtype=np.float64)
        grown[: self._cur_k + 1] = self._cache[: self._cur_k + 1]
        self._cache = grown
        grown_epi = np.zeros((new_cap, self._d), dtype=np.float64)
        grown_epi[: self._cur_k + 1] = self._epi_cache[: self._cur_k + 1]
        self._epi_cache = grown_epi

    def _eval_callable_chunk(self, start_k: int, n_steps: int) -> tuple[FloatArray, IntArray]:
        chunk_seq = np.full((n_steps, self._d), np.nan, dtype=np.float64)
        chunk_lens = np.zeros(self._d, dtype=np.int64)
        for j in range(self._d):
            if not self._hold_mask[j]:
                continue
            chunk_lens[j] = -n_steps
            if j in self._callables:
                fn = self._callables[j]
                is_bin = bool(self._binary[j])
                for i in range(n_steps):
                    rel_step = (start_k + i) - self._hold_start_k
                    fv = float(fn(rel_step))
                    if not np.isfinite(fv):
                        raise ValueError("hold values must be finite")
                    if is_bin and fv not in (0.0, 1.0):
                        raise ValueError("hold values must be 0/1 on binary channels")
                    chunk_seq[i, j] = fv
            else:
                hlen = int(self._hold_lens[j])
                for i in range(n_steps):
                    rel_step = (start_k + i) - self._hold_start_k
                    idx = (rel_step - 1) if rel_step <= hlen else (hlen - 1)
                    chunk_seq[i, j] = float(self._hold_seq[idx, j])
        return chunk_seq, chunk_lens

    def _advance_to(self, target_k: int) -> None:
        if target_k <= self._cur_k:
            return
        n_steps = target_k - self._cur_k
        self._ensure_cache(target_k + 1)
        start_k = self._cur_k + 1
        out_slice = self._cache[start_k : target_k + 1]
        epi_slice = self._epi_cache[start_k : target_k + 1]

        if self._has_callable:
            seq_arg, lens_arg = self._eval_callable_chunk(start_k, n_steps)
        else:
            seq_arg, lens_arg = self._hold_seq, self._hold_lens

        if self._ws_nb is not None:
            _acceleration.fusion_rollout_advance(
                self._ws_nb,
                self._hold_mask,
                seq_arg,
                lens_arg,
                n_steps,
                out_slice,
                epi_slice,
                not self._epi_lazy,
            )
            self._cur_k = target_k
        else:
            assert self._ws_np is not None
            ws = self._ws_np
            eager_epi = not self._epi_lazy
            for i in range(n_steps):
                _rollout_step_numpy(ws, self._hold_mask, seq_arg, lens_arg, i, eager_epi)
                out_slice[i] = np.where(
                    (~ws.binary) & np.isfinite(ws.sim_xhat), ws.sim_xhat, np.nan
                )
                if eager_epi:
                    epi_slice[i] = ws.epi_std
            self._cur_k = target_k

    def at(self, t: float) -> dict[str, float | None]:
        """Evaluate all channels at any finite ``t >= 0`` (lazily advancing to ``ceil(t)``)."""
        self._check_fresh()
        hf = float(t)
        if not np.isfinite(hf) or hf < 0.0:
            raise ValueError("unsupported horizon")
        k_hi = math.ceil(hf)
        self._advance_to(k_hi)
        k_lo = math.floor(hf)
        frac = hf - k_lo
        out: dict[str, float | None] = {}
        for name, j in self._registry.items():
            if self._binary[j]:
                out[name] = None
            elif frac == 0.0:
                v = float(self._cache[k_lo, j])
                out[name] = v if np.isfinite(v) else None
            else:
                v_lo = float(self._cache[k_lo, j])
                v_hi = float(self._cache[k_hi, j])
                if np.isfinite(v_lo) and np.isfinite(v_hi):
                    out[name] = v_lo + frac * (v_hi - v_lo)
                else:
                    out[name] = None
        return out

    def sample(self, times: Sequence[float]) -> dict[str, list[tuple[float, float | None]] | None]:
        """Evaluate all channels across ``times`` in a single advance to ``ceil(max(times))``.

        Like :meth:`at`, a non-finite value (e.g. a never-observed channel held by
        a callable) is reported as ``None``.
        """
        self._check_fresh()
        parsed: list[tuple[int | float, float]] = []
        max_k = 0
        for raw_t in times:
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
            ck = math.ceil(ft)
            if ck > max_k:
                max_k = ck
        if parsed:
            self._advance_to(max_k)
        out: dict[str, Any] = {}
        for name, j in self._registry.items():
            if self._binary[j] or (not np.isfinite(self._last[j]) and not self._hold_mask[j]):
                out[name] = None
                continue
            pts: list[tuple[Any, float | None]] = []
            for key_t, ft in parsed:
                k_lo = math.floor(ft)
                k_hi = math.ceil(ft)
                if k_lo == k_hi:
                    val = float(self._cache[k_lo, j])
                else:
                    v_lo = float(self._cache[k_lo, j])
                    v_hi = float(self._cache[k_hi, j])
                    val = v_lo + (ft - k_lo) * (v_hi - v_lo)
                pts.append((key_t, val if math.isfinite(val) else None))
            out[name] = pts
        return out

    def time_to(
        self,
        name: str,
        level: float,
        direction: str = "below",
        *,
        max_steps: int | None = None,
        settle_eps: float = 1e-4,
    ) -> float:
        """First crossing time of ``name`` through ``level`` with exact 1-tick
        interpolation and steady-state early exit (returns ``inf`` when never reached)."""
        self._check_fresh()
        if direction not in ("above", "below") or not np.isfinite(level):
            raise ValueError("invalid query")
        if name not in self._registry:
            raise KeyError(name)
        if max_steps is not None and (
            isinstance(max_steps, bool) or int(max_steps) != max_steps or int(max_steps) < 0
        ):
            raise ValueError("max_steps must be a non-negative integer")
        if not np.isfinite(settle_eps) or settle_eps < 0.0:
            raise ValueError("settle_eps must be finite and non-negative")

        j = self._registry[name]
        sign = 1.0 if direction == "above" else -1.0
        if self._binary[j] or not np.isfinite(self._cache[0, j]):
            return float("inf")
        v0 = float(self._cache[0, j])
        if sign * (v0 - level) >= 0.0:
            return 0.0

        # Scan cached integer ticks 1..cur_k first
        limit_cached = self._cur_k if max_steps is None else min(self._cur_k, int(max_steps))
        for k in range(1, limit_cached + 1):
            prev_y = float(self._cache[k - 1, j])
            cur_y = float(self._cache[k, j])
            if np.isfinite(prev_y) and np.isfinite(cur_y) and sign * (cur_y - level) >= 0.0:
                if cur_y == prev_y:
                    return float(k)
                return float((k - 1) + (level - prev_y) / (cur_y - prev_y))

        hard_limit = _DEFAULT_HARD_MAX_STEPS if max_steps is None else int(max_steps)
        if self._cur_k >= hard_limit:
            return float("inf")

        # Reset steady-state streak at the start of each time_to query
        if self._ws_nb is not None:
            self._ws_nb[3][1] = 0
        else:
            assert self._ws_np is not None
            self._ws_np.settle_streak = 0

        can_settle = not self._has_callable
        settle_after = self._hold_start_k + max(_BIN_LAG_HI, self._max_seq_len)

        chunk = 64
        while self._cur_k < hard_limit:
            rem = hard_limit - self._cur_k
            step_n = chunk if chunk < rem else rem
            self._ensure_cache(self._cur_k + step_n + 1)
            start_k = self._cur_k + 1
            out_slice = self._cache[start_k : start_k + step_n]
            epi_slice = self._epi_cache[start_k : start_k + step_n]

            if self._has_callable:
                seq_arg, lens_arg = self._eval_callable_chunk(start_k, step_n)
            else:
                seq_arg, lens_arg = self._hold_seq, self._hold_lens

            if self._ws_nb is not None:
                status, eta, done = _acceleration.fusion_rollout_time_to(
                    self._ws_nb,
                    self._hold_mask,
                    seq_arg,
                    lens_arg,
                    j,
                    float(level),
                    sign,
                    step_n,
                    float(settle_eps),
                    _SETTLE_WIN,
                    out_slice,
                    epi_slice,
                    not self._epi_lazy,
                )
                self._cur_k += int(done)
                if status == 1:
                    return float(eta)
                if status == 2:
                    return float("inf")
            else:
                assert self._ws_np is not None
                ws = self._ws_np
                eager_epi = not self._epi_lazy
                for i in range(step_n):
                    prev_y = float(self._cache[self._cur_k, j])
                    max_rel_delta = _rollout_step_numpy(
                        ws, self._hold_mask, seq_arg, lens_arg, i, eager_epi
                    )
                    out_slice[i] = np.where(
                        (~ws.binary) & np.isfinite(ws.sim_xhat), ws.sim_xhat, np.nan
                    )
                    if eager_epi:
                        epi_slice[i] = ws.epi_std
                    self._cur_k += 1
                    cur_y = float(self._cache[self._cur_k, j])
                    if np.isfinite(prev_y) and np.isfinite(cur_y) and sign * (cur_y - level) >= 0.0:
                        if cur_y == prev_y:
                            return float(self._cur_k)
                        return float((self._cur_k - 1) + (level - prev_y) / (cur_y - prev_y))
                    if can_settle and self._cur_k > settle_after:
                        if max_rel_delta < settle_eps:
                            ws.settle_streak += 1
                            if ws.settle_streak >= _SETTLE_WIN:
                                return float("inf")
                        else:
                            ws.settle_streak = 0
            if chunk < 2048:
                chunk *= 2
        return float("inf")

    def epistemic_uncertainty(self, t: float) -> dict[str, float | None]:
        """Control-conditioned epistemic std along this rollout at finite ``t >= 0``.

        Derived from per-step RLS inverse Gram leverage
        ``phi_r^T @ rate_precision[j] @ phi_r`` propagated under channel damping.
        Returns ``0.0`` at ``t == 0`` and on held or control channels, ``None``
        on binary or cold unheld real channels.
        """
        self._check_fresh()
        hf = float(t)
        if not np.isfinite(hf) or hf < 0.0:
            raise ValueError("unsupported horizon")
        k_hi = math.ceil(hf)
        self._ensure_epi_eager()
        self._advance_to(k_hi)
        k_lo = math.floor(hf)
        frac = hf - k_lo
        out: dict[str, float | None] = {}
        for name, j in self._registry.items():
            if self._binary[j]:
                out[name] = None
                continue
            if not np.isfinite(self._last[j]) and not self._hold_mask[j]:
                out[name] = None
                continue
            if self._hold_mask[j] or int(self._roles[j]) == ROLE_CONTROL or hf == 0.0:
                out[name] = 0.0
                continue
            if frac == 0.0:
                out[name] = float(self._epi_cache[k_lo, j])
            else:
                e_lo = float(self._epi_cache[k_lo, j])
                e_hi = float(self._epi_cache[k_hi, j])
                out[name] = e_lo + frac * (e_hi - e_lo)
        return out

    def uncertainty(self, t: float, *, epistemic: bool = True) -> dict[str, float | None]:
        """Rollout uncertainty at any finite ``t >= 0``, calibrated from shadow error.

        Combines multi-age shadow-blackout aleatoric MAE (``SHADOW_AGES =
        (5, 15, 45, 135)``) with control-conditioned epistemic std in quadrature
        when ``epistemic=True`` (default); returns pure aleatoric shadow
        uncertainty when ``epistemic=False``.

        The shadow MAE comes from blacking out one channel at a time while every
        other channel keeps its live observations. It is not a joint open-loop
        error: in this rollout all unheld channels are simulated together, so
        for coupled channels the real error can be larger than reported,
        especially at long horizons. It also does not cover the error from the
        persistent-drift assumption (see :class:`Rollout`).
        """
        self._check_fresh()
        hf = float(t)
        if not np.isfinite(hf) or hf < 0.0:
            raise ValueError("unsupported horizon")

        epi_map: dict[str, float | None] | None = None
        if epistemic and hf > 0.0:
            epi_map = self.epistemic_uncertainty(hf)

        out: dict[str, float | None] = {}
        err_fallback: Mapping[str, Any] | None = None
        f = self._fusion

        for name, j in self._registry.items():
            if self._binary[j]:
                out[name] = None
                continue
            if not np.isfinite(self._last[j]):
                out[name] = 0.0 if self._hold_mask[j] else None
                continue
            if self._hold_mask[j]:
                out[name] = 0.0
                continue
            is_fresh = int(self._last_time[j]) == self._t_now
            if hf == 0.0:
                if is_fresh:
                    out[name] = 0.0
                elif int(f.shadow_count[j]) > 0 and np.isfinite(f.shadow_err[j]):
                    out[name] = float(f.shadow_err[j])
                else:
                    out[name] = None
                continue

            u0 = (
                0.0
                if is_fresh
                else (
                    float(f.shadow_err[j])
                    if (int(f.shadow_count[j]) > 0 and np.isfinite(f.shadow_err[j]))
                    else 0.0
                )
            )
            knots_t: list[float] = [0.0]
            knots_u: list[float] = [u0]
            running = u0
            for ai, age in enumerate(SHADOW_AGES):
                if int(f.shadow_age_count[j, ai]) > 0 and np.isfinite(f.shadow_age_err[j, ai]):
                    val = float(f.shadow_age_err[j, ai])
                    if val > running:
                        running = val
                    knots_t.append(float(age))
                    knots_u.append(running)

            alea: float | None
            if len(knots_t) == 1:
                if int(f.shadow_count[j]) > 0 and np.isfinite(f.shadow_err[j]):
                    val = float(f.shadow_err[j])
                    if val > running:
                        running = val
                    knots_t.append(float(_SHADOW_HORIZON))
                    knots_u.append(running)
                    t_last = knots_t[-1]
                    u_last = knots_u[-1]
                    if hf <= t_last:
                        alea = knots_u[0] + (hf / t_last) * (u_last - knots_u[0])
                    else:
                        sigma_inf = channel_dispersion(
                            float(self._low[j]),
                            float(self._high[j]),
                            float(self._scale[j]),
                            False,
                            float(f.eq_mad[j]),
                        )
                        u_inf = sigma_inf if sigma_inf > u_last else u_last
                        tau_u = float(self._period[j])
                        if t_last > tau_u:
                            tau_u = t_last
                        alea = u_inf - (u_inf - u_last) * math.exp(-(hf - t_last) / tau_u)
                else:
                    if err_fallback is None:
                        err_fallback = self._error_fn(hf)
                    fe = err_fallback.get(name)
                    alea = float(fe.uncertainty) if fe is not None else None
            else:
                t_last = knots_t[-1]
                u_last = knots_u[-1]
                if hf <= t_last:
                    hi_i = 1
                    while hi_i < len(knots_t) - 1 and hf > knots_t[hi_i]:
                        hi_i += 1
                    t0, t1 = knots_t[hi_i - 1], knots_t[hi_i]
                    u_a, u_b = knots_u[hi_i - 1], knots_u[hi_i]
                    alea = u_a + ((hf - t0) / (t1 - t0)) * (u_b - u_a)
                else:
                    sigma_inf = channel_dispersion(
                        float(self._low[j]),
                        float(self._high[j]),
                        float(self._scale[j]),
                        False,
                        float(f.eq_mad[j]),
                    )
                    u_inf = sigma_inf if sigma_inf > u_last else u_last
                    tau_u = float(self._period[j])
                    if t_last > tau_u:
                        tau_u = t_last
                    alea = u_inf - (u_inf - u_last) * math.exp(-(hf - t_last) / tau_u)

            if alea is None:
                out[name] = None
            elif epi_map is not None:
                epi_v = epi_map[name]
                if epi_v is not None and epi_v > 0.0:
                    out[name] = math.hypot(alea, epi_v)
                else:
                    out[name] = alea
            else:
                out[name] = alea
        return out

    def _fork_from_prefix(
        self,
        step_k: int,
        prefix_xhat: FloatArray,
        prefix_epi: FloatArray,
    ) -> Rollout:
        """Build an ``O(D)`` forked cursor positioned at ``self._cur_k + step_k``
        from an already-simulated prefix ``(prefix_xhat, prefix_epi)`` returned
        by :meth:`batch`. Maintains full ``Rollout`` cache invariants so
        ``.at()``, ``.fork()``, and ``.batch()`` all work cleanly on the child.
        """
        self._check_fresh()
        if prefix_xhat.ndim != 2 or prefix_xhat.shape[1] != self._d:
            raise ValueError(f"prefix_xhat must have shape (N, {self._d})")
        if prefix_epi.shape != prefix_xhat.shape:
            raise ValueError(f"prefix_epi must match prefix_xhat shape {prefix_xhat.shape}")
        if step_k < 0 or step_k >= prefix_xhat.shape[0]:
            raise ValueError("step_k out of prefix range")
        child = self.fork()
        target_k = self._cur_k + step_k
        child._ensure_cache(target_k + 1)
        if step_k > 0:
            start_k = self._cur_k + 1
            px_slice = prefix_xhat[1 : step_k + 1]
            child._cache[start_k : target_k + 1] = np.where(
                (~self._binary[None, :]) & np.isfinite(px_slice),
                px_slice,
                np.nan,
            )
            child._epi_cache[start_k : target_k + 1] = prefix_epi[1 : step_k + 1]
        k_start = max(1, step_k - _RING_SPAN + 1)
        if child._ws_nb is not None:
            ws = child._ws_nb
            sim_xhat = ws[0]
            sim_ring = ws[1]
            sim_stamps = ws[2]
            step_state = ws[3]
            epi_std = ws[21]
            for k in range(k_start, step_k + 1):
                sim_t = self._t_now + self._cur_k + k
                sl = sim_t % _RING_SPAN
                sim_ring[sl, :] = prefix_xhat[k, :]
                sim_stamps[sl] = sim_t
            sim_xhat[:] = prefix_xhat[step_k, :]
            epi_std[:] = prefix_epi[step_k, :]
            step_state[0] = target_k
            step_state[1] = 0
        else:
            assert child._ws_np is not None
            ws_np = child._ws_np
            for k in range(k_start, step_k + 1):
                sim_t = self._t_now + self._cur_k + k
                sl = sim_t % _RING_SPAN
                ws_np.sim_ring[sl, :] = prefix_xhat[k, :]
                ws_np.sim_stamps[sl] = sim_t
            ws_np.sim_xhat[:] = prefix_xhat[step_k, :]
            ws_np.epi_std[:] = prefix_epi[step_k, :]
            ws_np.cur_k = target_k
            ws_np.settle_streak = 0
        child._epi_lazy = False
        child._epi_ws = None
        child._epi_ws_nb = None
        child._epi_parent = None
        child._epi_fork_mask = None
        child._epi_pending_zero = None
        child._cur_k = target_k
        child._epi_k = target_k
        return child

    def batch(
        self,
        hold_mask: BoolArray,
        hold_traj: FloatArray,
        *,
        phase_steps: IntArray | Sequence[int] | None = None,
        compute_epistemic: bool = True,
        include_sinks: bool = True,
    ) -> tuple[FloatArray, FloatArray]:
        """Evaluate ``K`` candidate hold schedules from this cursor at ``steps_simulated``.

        Pure read-only batched rollout (never mutates ``self``). Supports either
        per-step schedules ``hold_traj (K, H, d)`` with ``phase_steps=None``, or
        piecewise-constant phase schedules ``hold_traj (K, M, d)`` with
        ``phase_steps`` of length ``M`` summing to ``H``. Returns
        ``(xhat_paths, epi_paths)`` each of shape ``(K, H + 1, d)``.

        When ``compute_epistemic=False``, skips the per-step epistemic quadratic
        form and returns an all-zero ``epi_paths``. When ``include_sinks=False``,
        excludes ``ROLE_SINK`` channels from simulation (bit-identical on all
        non-sink channels because sinks never causally drive non-sinks).
        """
        self._check_fresh()
        d = self._d
        traj = np.asarray(hold_traj, dtype=np.float64)
        if traj.ndim != 3 or traj.shape[2] != d:
            raise ValueError(f"hold_traj must have shape (K, M, {d})")
        n_cand, n_rows, _ = traj.shape
        mask_in = np.asarray(hold_mask, dtype=np.bool_)
        if mask_in.ndim == 1:
            if mask_in.shape[0] != d:
                raise ValueError(f"hold_mask must have shape ({d},) or ({n_cand}, {d})")
            mask = np.broadcast_to(mask_in[None, :], (n_cand, d)).copy()
        elif mask_in.ndim == 2 and mask_in.shape == (n_cand, d):
            mask = np.ascontiguousarray(mask_in, dtype=np.bool_)
        else:
            raise ValueError(f"hold_mask must have shape ({d},) or ({n_cand}, {d})")

        if phase_steps is None:
            step_to_row = np.arange(n_rows, dtype=np.int64)
        else:
            ps = np.asarray(phase_steps, dtype=np.int64)
            if ps.ndim != 1 or ps.shape[0] != n_rows or bool(np.any(ps <= 0)):
                raise ValueError(
                    "phase_steps must be a 1D sequence of positive ints matching hold_traj"
                )
            step_to_row = np.repeat(np.arange(n_rows, dtype=np.int64), ps)

        if n_cand > 0 and n_rows > 0:
            held_cols = np.flatnonzero(np.any(mask, axis=0))
            if held_cols.size > 0:
                sub_mask = mask[:, None, held_cols]
                sub_traj = traj[:, :, held_cols]
                if bool(np.any(sub_mask & (~np.isfinite(sub_traj)))):
                    raise ValueError("hold values must be finite")
                held_bin_pos = np.flatnonzero(self._binary[held_cols])
                if held_bin_pos.size > 0:
                    b_mask = sub_mask[:, :, held_bin_pos]
                    b_traj = sub_traj[:, :, held_bin_pos]
                    if bool(np.any(b_mask & (b_traj != 0.0) & (b_traj != 1.0))):
                        raise ValueError("hold values must be 0/1 on binary channels")

        traj_c = np.ascontiguousarray(traj, dtype=np.float64)
        compute_epi = bool(compute_epistemic)
        inc_sinks = bool(include_sinks)
        if self._ws_nb is not None:
            batch_ws_nb = self._ws_nb
            if compute_epi and self._epi_lazy:
                # Same simulated state as ``_ws_nb`` at cur_k, with exact epistemic std.
                self._materialize_epi()
                assert self._epi_ws_nb is not None
                batch_ws_nb = self._epi_ws_nb
            return _acceleration.fusion_rollout_batch(
                batch_ws_nb,
                mask,
                traj_c,
                step_to_row,
                compute_epi,
                inc_sinks,
            )
        assert self._ws_np is not None
        batch_ws = self._ws_np
        if compute_epi and self._epi_lazy:
            # Same simulated state as ``_ws_np`` at cur_k, with exact epistemic std.
            self._materialize_epi()
            assert self._epi_ws is not None
            batch_ws = self._epi_ws
        return _rollout_batch_numpy(
            batch_ws,
            mask,
            traj_c,
            step_to_row,
            compute_epistemic=compute_epi,
            include_sinks=inc_sinks,
        )


def _rollout_batch_numpy(
    ws: _NumpyRolloutWorkspace,
    hold_mask: BoolArray,
    hold_traj: FloatArray,
    step_to_row: IntArray,
    *,
    compute_epistemic: bool = True,
    include_sinks: bool = True,
) -> tuple[FloatArray, FloatArray]:
    """Simulate ``K`` candidate trajectories from ``ws`` at ``ws.cur_k`` in NumPy."""
    n_cand = hold_traj.shape[0]
    horizon = len(step_to_row)
    d = ws.d
    own_pos = 2 * d + 1
    xhat_paths = np.full((n_cand, horizon + 1, d), np.nan, dtype=np.float64)
    epi_paths = np.zeros((n_cand, horizon + 1, d), dtype=np.float64)
    if n_cand == 0:
        return xhat_paths, epi_paths

    sim_xhat = np.broadcast_to(ws.sim_xhat[None, :], (n_cand, d)).copy()
    sim_ring = np.broadcast_to(ws.sim_ring[None, :, :], (n_cand, _RING_SPAN, d)).copy()
    sim_stamps = ws.sim_stamps.copy()
    xhat_paths[:, 0, :] = sim_xhat
    epi_std: FloatArray | None = None
    if compute_epistemic:
        epi_std = np.broadcast_to(ws.epi_std[None, :], (n_cand, d)).copy()
        epi_std = np.where(hold_mask, 0.0, epi_std)
        epi_paths[:, 0, :] = epi_std
    if horizon == 0:
        return xhat_paths, epi_paths

    active = (
        (~ws.binary[None, :])
        & (~ws.is_ctrl[None, :])
        & (~hold_mask)
        & np.isfinite(sim_xhat)
        & (ws.has_rate_arr[None, :] | ws.has_eq_arr[None, :])
    )
    if not include_sinks:
        active &= (ws.roles != ROLE_SINK)[None, :]
    do_rate = active & ws.has_rate_arr[None, :]
    do_eq = active & ws.has_eq_arr[None, :] & (ws.eq_step_pull[None, :] > 0.0)
    any_active = bool(np.any(active))
    any_eq = bool(np.any(do_eq))
    phi_buf = np.zeros(2 * d + 2, dtype=np.float64)
    phi_ctrl = np.zeros(2 * d + 2, dtype=np.float64)
    blag_all = np.zeros((n_cand, d), dtype=np.float64)
    zero_kd = np.zeros((n_cand, d), dtype=np.float64)

    for s_idx in range(horizon):
        step_k = ws.cur_k + 1 + s_idx
        sim_t = ws.t_now + step_k
        row_idx = int(step_to_row[s_idx])
        held_vals = hold_traj[:, row_idx, :]
        sim_xhat = np.where(hold_mask, held_vals, sim_xhat)
        if epi_std is not None:
            epi_std = np.where(hold_mask, 0.0, epi_std)

        if any_active:
            finite_x = np.isfinite(sim_xhat)
            x_clean = np.where(finite_x, sim_xhat, 0.0)
            valid_rv = ws.real_valid[None, :] & finite_x
            valid_nc = ws.real_nonctrl[None, :] & finite_x
            valid_rc = ws.real_ctrl[None, :] & finite_x
            u = np.where(valid_nc, (x_clean - ws.safe_first[None, :]) / ws.ctrl_scale[None, :], 0.0)
            z_std = np.where(valid_nc, np.arcsinh(u) / 3.0, 0.0)
            z_ctrl = np.where(
                valid_rc,
                3.0
                * np.arcsinh(
                    np.where(
                        valid_rc,
                        ((x_clean - ws.safe_first[None, :]) / ws.ctrl_scale[None, :]) / 3.0,
                        0.0,
                    )
                ),
                0.0,
            )
            z_all = np.where(ws.is_ctrl[None, :], z_ctrl, z_std)
            ze_all = np.where(valid_nc, np.clip(u / 3.0, -_EQ_LIN_CAP, _EQ_LIN_CAP), 0.0)

            prev_t = sim_t - _VEL_LAG
            prev_slot = prev_t % _RING_SPAN
            if prev_t >= 0 and int(sim_stamps[prev_slot]) == prev_t:
                prev_row = sim_ring[:, prev_slot, :]
                p_ok = valid_rv & np.isfinite(prev_row)
                p_clean = np.where(p_ok, prev_row, 0.0)
                dz_all = np.where(
                    p_ok,
                    np.arcsinh(np.where(p_ok, (x_clean - p_clean) / ws.ctrl_scale[None, :], 0.0)),
                    0.0,
                )
            else:
                dz_all = zero_kd

            if ws.has_bin:
                blag_all[:] = 0.0
                for bi in ws.bin_idx:
                    bsum = np.zeros(n_cand, dtype=np.float64)
                    bcnt = np.zeros(n_cand, dtype=np.int64)
                    for lag_b in range(_BIN_LAG_LO, _BIN_LAG_HI + 1):
                        at = sim_t - lag_b
                        if at >= 0:
                            sl = at % _RING_SPAN
                            if int(sim_stamps[sl]) == at:
                                col = sim_ring[:, sl, bi]
                                ok = np.isfinite(col)
                                bsum += np.where(ok, col, 0.0)
                                bcnt += ok.astype(np.int64)
                    blag_all[:, bi] = np.where(
                        bcnt > 0,
                        bsum / np.maximum(bcnt, 1),
                        np.where(finite_x[:, bi], x_clean[:, bi], 0.0),
                    )

            base_col1 = np.where(ws.binary[None, :], np.where(finite_x, x_clean, 0.0), z_all)
            base_col2 = np.where(finite_x, np.where(ws.binary[None, :], blag_all, dz_all), 0.0)

            phi1: FloatArray | None = None
            if ws.has_any_pair:
                pair_ok = ws.pair_compat[None, :, :] & finite_x[:, None, :] & finite_x[:, :, None]
                pair_diff = np.where(
                    pair_ok,
                    (x_clean[:, None, :] - x_clean[:, :, None]) / ws.safe_scale[None, :, None],
                    0.0,
                )
                phi1 = np.where(pair_ok, np.arcsinh(pair_diff) / 3.0, base_col1[:, None, :])

            rate_acc = _rate_acc_ordered(
                ws.rw_0, ws.rw_1, ws.rw_2, ws.rw_own, base_col1, phi1, base_col2, z_all, finite_x
            )
            rate = np.where(
                do_rate,
                np.clip(
                    rate_acc * ws.safe_scale[None, :],
                    -ws.rate_cap_phys[None, :],
                    ws.rate_cap_phys[None, :],
                ),
                0.0,
            )
            nx = x_clean + ws.trust_arr[None, :] * rate + ws.dist_drift_arr[None, :]

            if any_eq:
                se = np.clip(
                    _eq_acc_ordered(ws.eq_w_0, ws.eq_w_feat, ze_all, finite_x),
                    -_EQ_LIN_CAP,
                    _EQ_LIN_CAP,
                )
                z_eq = np.clip(
                    ws.safe_first[None, :] + ws.safe_scale[None, :] * (se * 3.0),
                    ws.lo_b[None, :],
                    ws.hi_b[None, :],
                )
                nx = np.where(do_eq, nx + ws.eq_step_pull[None, :] * (z_eq - nx), nx)

            nx = np.clip(nx, ws.lo_b[None, :], ws.hi_b[None, :])

            if epi_std is not None:
                for b in range(n_cand):
                    for j in range(d):
                        if not do_rate[b, j]:
                            epi_std[b, j] = 0.0
                            continue
                        phi_buf[0] = 1.0
                        dm_j = ws.drive_mask[j]
                        row1 = phi1[b, j] if phi1 is not None else base_col1[b]
                        has_ctrl_feat = False
                        for k in range(d):
                            if dm_j[k] and finite_x[b, k]:
                                v1 = float(row1[k])
                                v2 = float(base_col2[b, k])
                                phi_buf[1 + k] = v1
                                phi_buf[1 + d + k] = v2
                                if ws.is_ctrl[k]:
                                    phi_ctrl[1 + k] = v1
                                    phi_ctrl[1 + d + k] = v2
                                    if v1 != 0.0 or v2 != 0.0:
                                        has_ctrl_feat = True
                                else:
                                    phi_ctrl[1 + k] = 0.0
                                    phi_ctrl[1 + d + k] = 0.0
                            else:
                                phi_buf[1 + k] = 0.0
                                phi_buf[1 + d + k] = 0.0
                                phi_ctrl[1 + k] = 0.0
                                phi_ctrl[1 + d + k] = 0.0
                        phi_buf[own_pos] = float(z_all[b, j])
                        q_j = _quad_form(ws.rate_precision[j], phi_buf)
                        if q_j < 0.0:
                            q_j = 0.0
                        epi_obs = float(ws.epi_sig_phys[j]) * math.sqrt(q_j)
                        p0_j = float(ws.epi_p0[j])
                        if has_ctrl_feat and p0_j > 1e-12:
                            r_u = _ctrl_novelty_excess(ws.rate_precision[j], phi_ctrl, p0_j, d)
                            if r_u > 0.0:
                                epi_u = float(ws.epi_prior_phys[j]) * math.sqrt(r_u)
                                epi_step = safe_hypot(epi_obs, epi_u)
                            else:
                                epi_step = epi_obs
                        else:
                            epi_step = epi_obs
                        new_epi = (1.0 - float(ws.epi_damp[j])) * float(epi_std[b, j]) + float(
                            ws.trust_arr[j]
                        ) * epi_step
                        cap_e = float(ws.epi_cap[j])
                        if new_epi > cap_e:
                            new_epi = cap_e
                        elif new_epi < 0.0:
                            new_epi = 0.0
                        epi_std[b, j] = new_epi

            sim_xhat = np.where(active, nx, sim_xhat)

        sl_w = sim_t % _RING_SPAN
        sim_ring[:, sl_w, :] = sim_xhat
        sim_stamps[sl_w] = sim_t
        xhat_paths[:, s_idx + 1, :] = sim_xhat
        if epi_std is not None:
            epi_paths[:, s_idx + 1, :] = epi_std

    return xhat_paths, epi_paths


def rollout_batch(
    base: Rollout,
    hold_mask: BoolArray,
    hold_traj: FloatArray,
    *,
    phase_steps: IntArray | Sequence[int] | None = None,
    compute_epistemic: bool = True,
    include_sinks: bool = True,
) -> tuple[FloatArray, FloatArray]:
    """Evaluate ``K`` candidate hold schedules from ``base`` at ``base.steps_simulated``.

    Delegates to :meth:`Rollout.batch`.
    """
    return base.batch(
        hold_mask,
        hold_traj,
        phase_steps=phase_steps,
        compute_epistemic=compute_epistemic,
        include_sinks=include_sinks,
    )


def linearize_dynamics(
    s: FusionState,
    t_now: int,
    registry: Mapping[str, int],
    binary: BoolArray,
    roles: UInt8Array,
    last: FloatArray,
    first: FloatArray,
    scale: FloatArray,
    low: FloatArray,
    high: FloatArray,
    hold: Mapping[str, int | float] | None = None,
    *,
    include_disturbance: bool = True,
) -> LinearDynamics:
    """Analytically differentiate the 1-step fusion rollout dynamics around ``(x0, u0)``.

    Differentiates ``rate_weights`` (including exact ``asinh`` Jacobians,
    scale-matched pair gradients, velocity features, and ``own_pos`` damping),
    ``eq_weights``, ``trust``, ``eq_pull``, rate/equilibrium/physical saturation
    clamps, and causal role masks. With ``include_disturbance=True`` the affine
    term ``c`` contains the current expected disturbance drift ``p * drift``,
    held constant like in :class:`Rollout` (persistence assumption).
    """
    d = len(binary)
    x_lin = np.empty(d, dtype=np.float64)
    for j in range(d):
        x_lin[j] = float(s.xhat[j]) if np.isfinite(s.xhat[j]) else float(last[j])

    if hold is not None:
        for name, raw_val in hold.items():
            if name not in registry:
                raise KeyError(name)
            j = registry[name]
            fv = float(raw_val)
            if not np.isfinite(fv):
                raise ValueError("hold values must be finite")
            if binary[j] and (fv < 0.0 or fv > 1.0):
                raise ValueError("hold values must be in [0, 1] on binary channels")
            x_lin[j] = fv

    state_names_list: list[str] = []
    state_slots: list[int] = []
    control_names_list: list[str] = []
    control_slots: list[int] = []
    for name, j in registry.items():
        if not np.isfinite(x_lin[j]):
            continue
        rj = int(roles[j])
        if not binary[j] and rj == ROLE_STATE:
            state_names_list.append(name)
            state_slots.append(j)
        elif rj == ROLE_CONTROL:
            control_names_list.append(name)
            control_slots.append(j)

    n_s = len(state_slots)
    n_u = len(control_slots)
    state_names = tuple(state_names_list)
    control_names = tuple(control_names_list)
    x0 = np.array([x_lin[j] for j in state_slots], dtype=np.float64)
    u0 = np.array([x_lin[j] for j in control_slots], dtype=np.float64)
    A = np.zeros((n_s, n_s), dtype=np.float64)
    B = np.zeros((n_s, n_u), dtype=np.float64)
    c = np.zeros(n_s, dtype=np.float64)
    if n_s == 0:
        return LinearDynamics(
            A=A, B=B, c=c, x0=x0, u0=u0, state_names=state_names, control_names=control_names
        )

    zero_hold = np.zeros(d, dtype=bool)
    ws = _init_rollout_numpy(
        s,
        t_now,
        binary,
        last,
        first,
        scale,
        low,
        high,
        zero_hold,
        roles,
        include_disturbance=include_disturbance,
    )

    sim_t = t_now + 1
    finite_x = np.isfinite(x_lin)
    x_clean = np.where(finite_x, x_lin, 0.0)
    valid_rv = ws.real_valid & finite_x
    valid_nc = ws.real_nonctrl & finite_x
    valid_rc = ws.real_ctrl & finite_x

    z_all = np.zeros(d, dtype=np.float64)
    dz_dx_z = np.zeros(d, dtype=np.float64)
    ze_all = np.zeros(d, dtype=np.float64)
    dze_dx = np.zeros(d, dtype=np.float64)
    for k in range(d):
        if valid_nc[k]:
            sc_k = float(ws.ctrl_scale[k])
            u_k = (float(x_clean[k]) - float(ws.safe_first[k])) / sc_k
            z_all[k] = math.asinh(u_k) / 3.0
            dz_dx_z[k] = 1.0 / (3.0 * sc_k * math.sqrt(1.0 + u_k * u_k))
            ze_raw = u_k / 3.0
            if ze_raw > _EQ_LIN_CAP:
                ze_all[k] = _EQ_LIN_CAP
                dze_dx[k] = 0.0
            elif ze_raw < -_EQ_LIN_CAP:
                ze_all[k] = -_EQ_LIN_CAP
                dze_dx[k] = 0.0
            else:
                ze_all[k] = ze_raw
                dze_dx[k] = 1.0 / (3.0 * sc_k)
        elif valid_rc[k]:
            cs_k = float(ws.ctrl_scale[k])
            arg = ((float(x_clean[k]) - float(ws.safe_first[k])) / cs_k) / 3.0
            z_all[k] = 3.0 * math.asinh(arg)
            dz_dx_z[k] = 1.0 / (cs_k * math.sqrt(1.0 + arg * arg))

    prev_t = sim_t - _VEL_LAG
    prev_slot = prev_t % _RING_SPAN
    has_prev = prev_t >= 0 and int(s.ring_stamps[prev_slot]) == prev_t
    dz_all = np.zeros(d, dtype=np.float64)
    ddz_dx = np.zeros(d, dtype=np.float64)
    if has_prev:
        prev_row = s.ring[prev_slot]
        for k in range(d):
            if valid_rv[k] and np.isfinite(prev_row[k]):
                cs_k = float(ws.ctrl_scale[k])
                arg = (float(x_clean[k]) - float(prev_row[k])) / cs_k
                dz_all[k] = math.asinh(arg)
                ddz_dx[k] = 1.0 / (cs_k * math.sqrt(1.0 + arg * arg))

    blag_all = np.zeros(d, dtype=np.float64)
    dblag_dx = np.zeros(d, dtype=np.float64)
    for bi in ws.bin_idx:
        bsum = 0.0
        bcnt = 0
        for lag_b in range(_BIN_LAG_LO, _BIN_LAG_HI + 1):
            at = sim_t - lag_b
            if at >= 0:
                sl = at % _RING_SPAN
                if int(s.ring_stamps[sl]) == at and np.isfinite(s.ring[sl, bi]):
                    bsum += float(s.ring[sl, bi])
                    bcnt += 1
        if bcnt > 0:
            blag_all[bi] = bsum / bcnt
            dblag_dx[bi] = 0.0
        elif finite_x[bi]:
            blag_all[bi] = float(x_clean[bi])
            dblag_dx[bi] = 1.0

    # Map slot index -> column in A (states) or B (controls)
    state_pos = {slot: idx for idx, slot in enumerate(state_slots)}
    ctrl_pos = {slot: idx for idx, slot in enumerate(control_slots)}

    for si, j in enumerate(state_slots):
        xh_j = float(x_lin[j])
        if not ws.active[j]:
            A[si, si] = 1.0
            c[si] = 0.0
            continue
        sc_j = float(ws.safe_scale[j])
        fi_j = float(ws.safe_first[j])
        trust_j = float(ws.trust_arr[j])

        # Accumulate full derivatives d(nx_j)/d(x_k) over all d slots
        d_acc = np.zeros(d, dtype=np.float64)
        rate_val = 0.0
        if ws.do_rate[j]:
            acc = float(ws.rw_0[j]) + float(ws.rw_own[j]) * float(z_all[j])
            d_acc[j] += float(ws.rw_own[j]) * float(dz_dx_z[j])
            dm_j = ws.drive_mask[j]
            for k in range(d):
                if not (dm_j[k] and finite_x[k]):
                    continue
                w1 = float(ws.rw_1[j, k])
                w2 = float(ws.rw_2[j, k])
                if binary[k]:
                    acc += w1 * float(x_clean[k]) + w2 * float(blag_all[k])
                    d_acc[k] += w1 + w2 * float(dblag_dx[k])
                elif ws.pair_compat[j, k]:
                    diff_jk = (float(x_clean[k]) - xh_j) / sc_j
                    acc += w1 * (math.asinh(diff_jk) / 3.0) + w2 * float(dz_all[k])
                    g_jk = w1 / (3.0 * sc_j * math.sqrt(1.0 + diff_jk * diff_jk))
                    d_acc[k] += g_jk + w2 * float(ddz_dx[k])
                    d_acc[j] -= g_jk
                else:
                    acc += w1 * float(z_all[k]) + w2 * float(dz_all[k])
                    d_acc[k] += w1 * float(dz_dx_z[k]) + w2 * float(ddz_dx[k])
            raw_rate = acc * sc_j
            cap = float(ws.rate_cap_phys[j])
            if raw_rate >= cap:
                rate_val = cap
                d_rate = np.zeros(d, dtype=np.float64)
            elif raw_rate <= -cap:
                rate_val = -cap
                d_rate = np.zeros(d, dtype=np.float64)
            else:
                rate_val = raw_rate
                d_rate = d_acc * sc_j
        else:
            d_rate = np.zeros(d, dtype=np.float64)

        nx_pre = xh_j + trust_j * rate_val + float(ws.dist_drift_arr[j])
        d_nx = trust_j * d_rate
        d_nx[j] += 1.0

        if ws.do_eq[j]:
            alpha_eq = float(ws.eq_step_pull[j])
            se_raw = float(ws.eq_w_0[j]) + float(ws.eq_w_feat[j] @ ze_all)
            if se_raw >= _EQ_LIN_CAP:
                se = _EQ_LIN_CAP
                d_se = np.zeros(d, dtype=np.float64)
            elif se_raw <= -_EQ_LIN_CAP:
                se = -_EQ_LIN_CAP
                d_se = np.zeros(d, dtype=np.float64)
            else:
                se = se_raw
                d_se = ws.eq_w_feat[j] * dze_dx
            z_eq_raw = fi_j + sc_j * (se * 3.0)
            if z_eq_raw >= float(ws.hi_b[j]):
                z_eq = float(ws.hi_b[j])
                d_zeq = np.zeros(d, dtype=np.float64)
            elif z_eq_raw <= float(ws.lo_b[j]):
                z_eq = float(ws.lo_b[j])
                d_zeq = np.zeros(d, dtype=np.float64)
            else:
                z_eq = z_eq_raw
                d_zeq = (3.0 * sc_j) * d_se
            nx_raw = nx_pre + alpha_eq * (z_eq - nx_pre)
            d_nx = (1.0 - alpha_eq) * d_nx + alpha_eq * d_zeq
        else:
            nx_raw = nx_pre

        if nx_raw >= float(ws.hi_b[j]):
            nx_val = float(ws.hi_b[j])
            d_nx = np.zeros(d, dtype=np.float64)
        elif nx_raw <= float(ws.lo_b[j]):
            nx_val = float(ws.lo_b[j])
            d_nx = np.zeros(d, dtype=np.float64)
        else:
            nx_val = nx_raw

        for slot_k, col_idx in state_pos.items():
            A[si, col_idx] = float(d_nx[slot_k])
        for slot_k, col_idx in ctrl_pos.items():
            B[si, col_idx] = float(d_nx[slot_k])
        lin_pred = float(A[si] @ x0) + (float(B[si] @ u0) if n_u > 0 else 0.0)
        c[si] = nx_val - lin_pred

    return LinearDynamics(
        A=A, B=B, c=c, x0=x0, u0=u0, state_names=state_names, control_names=control_names
    )


def rollout_from(
    s: FusionState,
    t_now: int,
    binary: BoolArray,
    last: FloatArray,
    first: FloatArray,
    scale: FloatArray,
    low: FloatArray,
    high: FloatArray,
    hold_mask: BoolArray,
    hold_traj: FloatArray,
    lags: IntArray,
    out: FloatArray,
    roles: UInt8Array | None = None,
) -> None:
    """Pure, read-only multi-step counterfactual rollout of the learned fusion
    dynamics over ``1 .. lags[-1]`` ticks.

    Any channel (real or binary) marked in ``hold_mask`` follows its trajectory
    in ``hold_traj[step - 1, j]``; unheld binary and ``ROLE_CONTROL`` channels
    stay at their current state; all unheld non-control real channels evolve
    simultaneously under ``s.rate_weights`` and ``s.eq_weights`` respecting the
    causal role adjacency matrix, with the same BIBO damping, asymmetric bounds,
    and predictability trust used live. Never mutates ``s``.
    """
    d = len(binary)
    eff_roles = default_roles_for_binary(binary) if roles is None else roles
    nf_r = 2 * d + 2
    own_pos = nf_r - 1
    max_lag = int(lags[-1])

    sim_xhat = np.empty(d, dtype=np.float64)
    for j in range(d):
        sim_xhat[j] = float(s.xhat[j]) if np.isfinite(s.xhat[j]) else float(last[j])
    sim_ring = s.ring.copy()
    sim_stamps = s.ring_stamps.copy()

    out[:, :] = np.nan

    drive_mask = np.zeros((d, d), dtype=bool)
    for j in range(d):
        rj = int(eff_roles[j])
        for k in range(d):
            if k != j and can_drive(int(eff_roles[k]), rj):
                drive_mask[j, k] = True

    # Precompute per-channel static rollout parameters (bounds, caps, pull, trust)
    lo_b = np.zeros(d, dtype=np.float64)
    hi_b = np.zeros(d, dtype=np.float64)
    rate_cap_n = np.full(d, _MAX_RATE_SCALE, dtype=np.float64)
    eq_pull_arr = np.zeros(d, dtype=np.float64)
    trust_arr = np.ones(d, dtype=np.float64)
    has_rate_arr = np.zeros(d, dtype=bool)
    has_eq_arr = np.zeros(d, dtype=bool)

    for j in range(d):
        rj = int(eff_roles[j])
        if (
            binary[j]
            or rj == ROLE_CONTROL
            or not np.isfinite(sim_xhat[j])
            or not np.isfinite(first[j])
            or scale[j] <= 0.0
        ):
            continue
        sc_j = float(scale[j])
        xh_j = float(sim_xhat[j])
        has_lohi = bool(np.isfinite(low[j]) and np.isfinite(high[j]))
        rng_j = float(high[j] - low[j]) if has_lohi else 0.0
        span_j = rng_j if rng_j > sc_j else sc_j

        ctrl_cap_n = 0.0
        for k in range(d):
            if (
                drive_mask[j, k]
                and int(eff_roles[k]) == ROLE_CONTROL
                and (np.isfinite(sim_xhat[k]) or hold_mask[k])
            ):
                w_ck = abs(float(s.rate_weights[j, 1 + k])) + abs(
                    float(s.rate_weights[j, 1 + d + k])
                )
                ctrl_cap_n += w_ck
        ctrl_cap_n *= _CTRL_CAP_GAIN
        max_span_cap = max(_MAX_RATE_SCALE, 0.5 * (span_j / sc_j))
        rc = max(_MAX_RATE_SCALE, 3.5 * float(s.step_speed[j]), ctrl_cap_n)
        rate_cap_n[j] = min(rc, max_span_cap, _MAX_RATE_CAP)

        lo_mult = 1.0
        hi_mult = 1.0
        if (
            has_lohi
            and rng_j > 0.0
            and int(s.rate_labels[j]) >= _WARM_LABELS
            and np.isfinite(s.obs_mean[j])
        ):
            pos = max(0.0, min(1.0, (float(s.obs_mean[j]) - float(low[j])) / rng_j))
            lo_mult = max(_MIN_BOUND_MULT, min(1.0, (pos - _POS_LO_TIGHT) / _POS_BLEND_SPAN))
            hi_mult = max(_MIN_BOUND_MULT, min(1.0, (_POS_HI_TIGHT - pos) / _POS_BLEND_SPAN))
        lo_b[j] = (
            (float(low[j]) - 4.0 * sc_j * lo_mult) if np.isfinite(low[j]) else (xh_j - 4.0 * sc_j)
        )
        hi_b[j] = (
            (float(high[j]) + 4.0 * sc_j * hi_mult) if np.isfinite(high[j]) else (xh_j + 4.0 * sc_j)
        )

        n_other_real_j = 0
        for k in range(d):
            if (
                drive_mask[j, k]
                and not binary[k]
                and int(eff_roles[k]) != ROLE_CONTROL
                and (np.isfinite(sim_xhat[k]) or hold_mask[k])
            ):
                n_other_real_j += 1

        has_rate_arr[j] = int(s.rate_labels[j]) >= _WARM_LABELS
        has_eq_j = int(s.eq_labels[j]) >= _WARM_LABELS and n_other_real_j >= 1
        has_eq_arr[j] = has_eq_j

        if has_eq_j:
            eq_skill = 0.0
            if float(s.eq_mad[j]) > 1e-6:
                eq_skill = max(0.0, min(1.0, 1.0 - float(s.eq_err[j]) / float(s.eq_mad[j])))
            elif int(s.eq_labels[j]) < 15:
                eq_skill = 0.5
            step_frac = (float(s.step_speed[j]) * sc_j) / span_j
            speed_ratio = max(1.0, step_frac / _REF_STEP_FRAC)
            cadence_pull = _EQ_PULL * speed_ratio * eq_skill
            high_skill = max(0.0, (eq_skill - _SKILL_BOOST_LO) / (1.0 - _SKILL_BOOST_LO))
            skill_pull = _EQ_PULL * eq_skill + 0.22 * high_skill * high_skill
            eq_pull = min(_EQ_PULL_MAX, max(cadence_pull, skill_pull))
            ctrl_w = 0.0
            other_w = 0.0
            for k in range(d):
                if not drive_mask[j, k]:
                    continue
                w_mag = abs(float(s.rate_weights[j, 1 + k])) + abs(
                    float(s.rate_weights[j, 1 + d + k])
                )
                if int(eff_roles[k]) == ROLE_CONTROL:
                    ctrl_w += w_mag
                else:
                    other_w += w_mag
            tot_w = ctrl_w + other_w
            ctrl_frac = (ctrl_w / tot_w) if tot_w > 1e-9 else 0.0
            unactuated = 1.0 - ctrl_frac / _ACT_GUARD
            if unactuated > 0.0 and eq_skill > 0.55:
                if unactuated > 1.0:
                    unactuated = 1.0
                eq_hi = min(1.0, (eq_skill - 0.55) / 0.35)
                eq_adv = 0.0
                if int(s.shadow_count[j]) >= _SHADOW_WARM and float(s.shadow_err[j]) > 1e-9:
                    eq_mae_phys = 3.0 * sc_j * float(s.eq_err[j])
                    adv = 1.0 - eq_mae_phys / float(s.shadow_err[j])
                    if adv > 0.0:
                        eq_adv = min(1.0, adv)
                static_pull = min(
                    _STATIC_PULL_MAX,
                    unactuated * (0.90 * eq_hi * eq_hi + 0.35 * eq_adv * eq_skill),
                )
                if static_pull > eq_pull:
                    eq_pull = static_pull
            eq_pull_arr[j] = eq_pull

        trust_arr[j] = _compute_trust(
            s, j, rj, d, eff_roles, sc_j, span_j, bool(has_rate_arr[j]), has_eq_j
        )

    # Precompute static masks and causally masked weight views for vectorized rollout
    any_hold = bool(np.any(hold_mask))
    is_ctrl = eff_roles == ROLE_CONTROL
    is_exo = eff_roles == ROLE_EXOGENOUS
    real_valid = (~binary) & np.isfinite(first) & (scale > 0.0)
    real_ctrl = real_valid & is_ctrl
    real_nonctrl = real_valid & (~is_ctrl)
    safe_scale = np.where(real_valid, scale, 1.0)
    safe_first = np.where(real_valid, first, 0.0)
    has_lohi_all = np.isfinite(low) & np.isfinite(high)
    rng_all = np.where(has_lohi_all, high - low, 0.0)
    ctrl_scale = np.where(
        real_ctrl,
        np.maximum(safe_scale, rng_all),
        np.where(real_valid & is_exo, np.maximum(safe_scale, rng_all / 3.0), safe_scale),
    )
    active = (
        (~binary) & (~is_ctrl) & (~hold_mask) & np.isfinite(sim_xhat) & (has_rate_arr | has_eq_arr)
    )
    do_rate = active & has_rate_arr
    eq_step_pull = trust_arr * eq_pull_arr
    do_eq = active & has_eq_arr & (eq_step_pull > 0.0)
    rate_cap_phys = rate_cap_n * safe_scale

    pair_compat = (
        drive_mask
        & real_nonctrl[:, None]
        & real_nonctrl[None, :]
        & (np.abs(safe_first[None, :] - safe_first[:, None]) <= 10.0 * safe_scale[:, None])
        & (ctrl_scale[None, :] <= 5.0 * safe_scale[:, None])
        & (safe_scale[:, None] <= 5.0 * ctrl_scale[None, :])
    )
    has_any_pair = bool(np.any(pair_compat))

    rw_0 = s.rate_weights[:, 0]
    rw_1 = np.where(drive_mask, s.rate_weights[:, 1 : 1 + d], 0.0)
    rw_2 = np.where(drive_mask, s.rate_weights[:, 1 + d : 1 + 2 * d], 0.0)
    rw_own = np.minimum(s.rate_weights[:, own_pos], -_MIN_DAMP)

    eq_w_0 = s.eq_weights[:, 0]
    eq_w_feat = np.where(drive_mask & real_nonctrl[None, :], s.eq_weights[:, 1:], 0.0)
    bin_idx = np.flatnonzero(binary)
    has_bin = len(bin_idx) > 0
    zero_d = np.zeros(d, dtype=np.float64)
    blag_all = np.zeros(d, dtype=np.float64)

    lag_ptr = 0
    n_lags = len(lags)
    for step_i in range(1, max_lag + 1):
        sim_t = t_now + step_i
        if any_hold:
            sim_xhat[hold_mask] = hold_traj[step_i - 1, hold_mask]

        if np.any(active):
            finite_x = np.isfinite(sim_xhat)
            x_clean = np.where(finite_x, sim_xhat, 0.0)
            valid_rv = real_valid & finite_x
            valid_nc = real_nonctrl & finite_x
            valid_rc = real_ctrl & finite_x
            u = np.where(valid_nc, (x_clean - safe_first) / ctrl_scale, 0.0)
            z_std = np.where(valid_nc, np.arcsinh(u) / 3.0, 0.0)
            z_ctrl = np.where(
                valid_rc,
                3.0
                * np.arcsinh(np.where(valid_rc, ((x_clean - safe_first) / ctrl_scale) / 3.0, 0.0)),
                0.0,
            )
            z_all = np.where(is_ctrl, z_ctrl, z_std)
            ze_all = np.where(valid_nc, np.clip(u / 3.0, -_EQ_LIN_CAP, _EQ_LIN_CAP), 0.0)

            prev_t = sim_t - _VEL_LAG
            prev_slot = prev_t % _RING_SPAN
            if prev_t >= 0 and int(sim_stamps[prev_slot]) == prev_t:
                prev_row = sim_ring[prev_slot]
                p_ok = valid_rv & np.isfinite(prev_row)
                p_clean = np.where(p_ok, prev_row, 0.0)
                dz_all = np.where(
                    p_ok, np.arcsinh(np.where(p_ok, (x_clean - p_clean) / ctrl_scale, 0.0)), 0.0
                )
            else:
                dz_all = zero_d

            if has_bin:
                blag_all[:] = 0.0
                for bi in bin_idx:
                    bsum = 0.0
                    bcnt = 0
                    for lag_b in range(_BIN_LAG_LO, _BIN_LAG_HI + 1):
                        at = sim_t - lag_b
                        if at >= 0:
                            sl = at % _RING_SPAN
                            if int(sim_stamps[sl]) == at and np.isfinite(sim_ring[sl, bi]):
                                bsum += float(sim_ring[sl, bi])
                                bcnt += 1
                    blag_all[bi] = (
                        (bsum / bcnt) if bcnt > 0 else (x_clean[bi] if finite_x[bi] else 0.0)
                    )

            base_col1 = np.where(binary, np.where(finite_x, x_clean, 0.0), z_all)
            base_col2 = np.where(finite_x, np.where(binary, blag_all, dz_all), 0.0)

            if has_any_pair:
                pair_ok = pair_compat & finite_x[None, :] & finite_x[:, None]
                pair_diff = np.where(
                    pair_ok, (x_clean[None, :] - x_clean[:, None]) / safe_scale[:, None], 0.0
                )
                phi1 = np.where(pair_ok, np.arcsinh(pair_diff) / 3.0, base_col1[None, :])
            else:
                phi1 = None

            rate_acc = _rate_acc_ordered(
                rw_0, rw_1, rw_2, rw_own, base_col1, phi1, base_col2, z_all, finite_x
            )
            rate = np.where(
                do_rate, np.clip(rate_acc * safe_scale, -rate_cap_phys, rate_cap_phys), 0.0
            )
            nx = x_clean + trust_arr * rate

            if np.any(do_eq):
                se = np.clip(
                    _eq_acc_ordered(eq_w_0, eq_w_feat, ze_all, finite_x), -_EQ_LIN_CAP, _EQ_LIN_CAP
                )
                z_eq = np.clip(safe_first + safe_scale * (se * 3.0), lo_b, hi_b)
                nx = np.where(do_eq, nx + eq_step_pull * (z_eq - nx), nx)

            nx = np.clip(nx, lo_b, hi_b)
            sim_xhat = np.where(active, nx, sim_xhat)

        sl_w = sim_t % _RING_SPAN
        sim_ring[sl_w] = sim_xhat
        sim_stamps[sl_w] = sim_t

        if lag_ptr < n_lags and step_i == int(lags[lag_ptr]):
            out[:, lag_ptr] = np.where((~binary) & np.isfinite(sim_xhat), sim_xhat, np.nan)
            lag_ptr += 1


def first_passage(
    knots_t: FloatArray,
    knots_y: FloatArray,
    level: float,
    direction: str,
) -> float:
    """First crossing of ``level`` on the piecewise-linear path; ``inf`` when
    the path never reaches it. 0.0 when the path already sits at or has
    crossed ``level`` at the anchor."""
    sign = 1.0 if direction == "above" else -1.0
    if sign * (knots_y[0] - level) >= 0:
        return 0.0
    for a in range(1, len(knots_t)):
        p, q = knots_y[a - 1], knots_y[a]
        if not (np.isfinite(p) and np.isfinite(q)):
            continue
        if sign * (q - level) >= 0:
            return float(knots_t[a - 1] + (level - p) / (q - p) * (knots_t[a] - knots_t[a - 1]))
    return float("inf")
