"""Cross-channel state fusion for ECHO.

Maintains a bounded, online, domain-agnostic live state estimate ``xhat`` for
every registered channel so ``CoupledForecaster.predict`` stays grounded in
all live channels even when one or more channels stop reporting.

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

Everything is schema-agnostic (no hardcoded channel names, units, or physics
constants), strictly bounded in memory (``O(d^3)`` precision tensors over fixed
slot capacity ``d``), and deterministic across Python and Numba backends.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence, Sized
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
import numpy.typing as npt

from echo import _telemetry as telemetry
from echo._checkpoint import backend_name
from echo._fusion_config import (
    ACT_GUARD,
    BIN_LAG_HI,
    BIN_LAG_LO,
    CTRL_CAP_GAIN,
    CTRL_NOVELTY_GAIN,
    CTRL_NOVELTY_HOLD,
    CTRL_PRIOR_BUDGET,
    DIST_ACTIVE,
    DIST_BIAS_ALPHA,
    DIST_BIAS_CLIP,
    DIST_CTRL_EPI_GAIN,
    DIST_CTRL_NOVELTY,
    DIST_CTRL_VIS_GAIN,
    DIST_CUSUM_ALARM,
    DIST_CUSUM_SLACK,
    DIST_CUSUM_Z_CAP,
    DIST_DRIFT_ALPHA,
    DIST_DRIFT_DECAY,
    DIST_DRIFT_MIN_PROB,
    DIST_FLAT_EQ_MULT,
    DIST_FLAT_MIN_EQ_SKILL,
    DIST_FLAT_SPAN_FRAC,
    DIST_GATE_HI,
    DIST_GATE_LO,
    DIST_GATE_WIDTH,
    DIST_LLR_ACTIVE,
    DIST_LLR_MIN,
    DIST_LLR_ONSET,
    DIST_LOGIT_LIMIT,
    DIST_P_ONSET,
    DIST_P_STAY_ON,
    DIST_PRED_RATE_TOL,
    DIST_REVISIT_MIN_PROB,
    DIST_ROLLOUT_MIN_PROB,
    DIST_SCALE_ALPHA,
    DIST_SCALE_CLIP,
    DIST_SCALE_CTRL_FRACTION,
    DIST_SCALE_FLOOR,
    DIST_SCALE_SPEED_FRACTION,
    EPI_NOVELTY_FLOOR,
    EQ_HALF_LIFE,
    EQ_LIN_CAP,
    EQ_PULL,
    EQ_PULL_MAX,
    EQ_RIDGE,
    EQ_STAT_ALPHA,
    EQ_STRIDE,
    EXO_EXPAND_GAIN,
    EXO_EXPAND_GATE,
    FRESH_AGE,
    MAX_EPI_DAMP,
    MAX_RATE_CAP,
    MAX_RATE_SCALE,
    MAX_TRAIN_DT,
    MEAN_ALPHA,
    MIN_BOUND_MULT,
    MIN_DAMP,
    POS_BLEND_SPAN,
    POS_HI_TIGHT,
    POS_LO_TIGHT,
    RATE_HALF_LIFE,
    RATE_RIDGE,
    REF_STEP_FRAC,
    RELATIVE_SCALE_FLOOR,
    RING_SPAN,
    SHADOW_AGE_ALPHA,
    SHADOW_AGE_COUNT,
    SHADOW_ALPHA,
    SHADOW_FULL_SKILL,
    SHADOW_HORIZON,
    SHADOW_LONG_HORIZON,
    SHADOW_MIN_AGE,
    SHADOW_SIGMA_SCALE,
    SHADOW_WARM,
    SKILL_BOOST_LO,
    SPEED_ALPHA,
    STATIC_PULL_MAX,
    VEL_LAG,
    WARM_LABELS,
)
from echo._fusion_config import (
    DIST_CUSUM_CAP as DIST_CUSUM_CAP,
)
from echo._fusion_config import (
    SHADOW_AGES as SHADOW_AGES,
)
from echo._numeric import (
    F64_MAX,
    LEARNING_LIMIT,
    brackets_level,
    checked_bool,
    checked_choice,
    checked_horizon,
    checked_items,
    checked_length,
    checked_real,
    checked_threshold,
    crossing_time,
    dot,
    exponential_tail,
    linear_value,
    matvec_rows,
    normalized_delta,
    normalized_rate,
    physical_value,
    require_mapping,
    rls_step,
    safe_hypot,
    segment_value,
    shrink_precision_diagonal,
)
from echo.ensemble import (
    ROLE_CONTROL,
    ROLE_EXOGENOUS,
    ROLE_SINK,
    ROLE_STATE,
    can_drive,
    default_roles_for_binary,
)

if TYPE_CHECKING:
    from echo._fast import RolloutWorkspace
    from echo.coupled import ForecastError

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]
UInt8Array = npt.NDArray[np.uint8]

DEFAULT_KNOTS = (0, 5, 10, 15, 20, 30, 40, 60, 90, 120, 180, 240, 480)
LAGS: IntArray = np.frombuffer(
    np.array(DEFAULT_KNOTS[1:], dtype=np.int64).tobytes(), dtype=np.int64
)
"""Standard counterfactual rollout horizons (steps ahead) for ``predict_from``."""
_SETTLE_WIN = 10  # consecutive small-delta ticks confirming rollout steady state
_DEFAULT_HARD_MAX_STEPS = 100_000  # safety ceiling when max_steps is None on non-settling holds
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
    "shadow_noise",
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
        "shadow_noise",
    )
)
"""Fields eligible for defaults in coupled v3 checkpoints.

The loader can default individual fields outside the disturbance state.
CUSUM and bias fields must appear together. The disturbance statistics may
be omitted only when the entire disturbance state is absent.
"""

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
    if p <= DIST_GATE_LO:
        return 1.0
    if p >= DIST_GATE_HI:
        return 0.0
    return (DIST_GATE_HI - p) / DIST_GATE_WIDTH


@dataclass(frozen=True, slots=True)
class DisturbanceEstimate:
    """Online inferred latent disturbance estimate for one real state channel.

    Probability is finite and in [0, 1]. Drift is finite, and innovation scale
    is finite and nonnegative.
    """

    probability: float
    drift: float
    active: bool
    innovation_scale: float

    def __post_init__(self) -> None:
        probability = checked_real(value=self.probability, field="probability", allow_bool=False)
        drift = checked_real(value=self.drift, field="drift", allow_bool=False)
        scale = checked_real(
            value=self.innovation_scale, field="innovation_scale", allow_bool=False
        )
        if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
            raise ValueError("probability must be finite and in [0, 1]")
        if not math.isfinite(drift):
            raise ValueError("drift must be finite")
        if not math.isfinite(scale) or scale < 0:
            raise ValueError("innovation_scale must be finite and nonnegative")
        object.__setattr__(self, "probability", probability)
        object.__setattr__(self, "drift", drift)
        object.__setattr__(self, "innovation_scale", scale)
        object.__setattr__(self, "active", checked_bool(value=self.active, field="active"))


@dataclass(frozen=True, slots=True)
class LinearDynamics:
    """Local discrete-time analytical linearization ``x_{t+1} = A x_t + B u_t + c``.

    Coefficients are independent read-only snapshots of the constructor inputs.
    Response arrays returned by methods belong to the caller.
    """

    A: FloatArray
    B: FloatArray
    c: FloatArray
    x0: FloatArray
    u0: FloatArray
    state_names: tuple[str, ...]
    control_names: tuple[str, ...]

    def __post_init__(self) -> None:
        for label, names in (
            ("state_names", self.state_names),
            ("control_names", self.control_names),
        ):
            if (
                not isinstance(cast(object, names), tuple)
                or any(not isinstance(cast(object, name), str) or not name for name in names)
                or len(set(names)) != len(names)
            ):
                raise ValueError(f"{label} must contain unique nonempty names")
        if set(self.state_names) & set(self.control_names):
            raise ValueError("state and control names must be distinct")
        n_s, n_u = len(self.state_names), len(self.control_names)
        snapshots: dict[str, FloatArray] = {}
        for label, shape in (
            ("A", (n_s, n_s)),
            ("B", (n_s, n_u)),
            ("c", (n_s,)),
            ("x0", (n_s,)),
            ("u0", (n_u,)),
        ):
            array = cast(FloatArray, getattr(self, label))
            if (
                not isinstance(cast(object, array), np.ndarray)
                or array.dtype != np.float64
                or array.shape != shape
                or not bool(np.isfinite(array).all())
            ):
                raise ValueError(f"{label} must be a finite float64 array of shape {shape}")
            snapshots[label] = np.frombuffer(array.tobytes(order="C"), dtype=np.float64).reshape(
                shape
            )
        for label, array in snapshots.items():
            object.__setattr__(self, label, array)

    @telemetry.measured(operation="linear.impulse_response")
    def impulse_response(self, steps: int) -> FloatArray:
        """Return ``A^k B`` for ``k = 0 .. steps - 1`` with shape ``(steps, n_s, n_u)``."""
        n = checked_steps(value=steps, field="steps")
        n_s, n_u = self.B.shape
        out = np.zeros((n, n_s, n_u), dtype=np.float64)
        if n == 0 or n_s == 0 or n_u == 0:
            return out
        cur = self.B.copy()
        out[0] = cur
        with np.errstate(under="ignore"):
            for k in range(1, n):
                cur = self.A @ cur
                out[k] = cur
        return out

    @telemetry.measured(operation="linear.step_response")
    def step_response(self, steps: int) -> FloatArray:
        """Cumulative sensitivity ``sum_{m=0}^k A^m B`` with shape ``(steps, n_s, n_u)``."""
        ir = self.impulse_response(steps=steps)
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
    shadow_age_err: FloatArray  # (d, SHADOW_AGE_COUNT) EWMA |error| at SHADOW_AGES
    shadow_age_count: IntArray  # (d, SHADOW_AGE_COUNT) scored samples per age
    dist_prob: FloatArray  # (d,) latent disturbance posterior p_i(t) in [0, 1]
    dist_drift: FloatArray  # (d,) inferred unmodeled per-step drift rate (physical units)
    dist_scale: FloatArray  # (d,) adaptive normal-regime 1-step innovation scale
    dist_count: IntArray  # (d,) int64 disturbance filter updates
    dist_cusum_pos: FloatArray  # (d,) positive signed CUSUM statistic
    dist_cusum_neg: FloatArray  # (d,) negative signed CUSUM statistic
    dist_bias: FloatArray  # (d,) slow EWMA reference of the rate innovation (CUSUM baseline)
    shadow_noise: FloatArray  # (d,) Huber-clipped, quiet-frozen shadow MAE for rate noise scale


def allocate_state(d: int) -> FusionState:
    """Allocate a fresh bounded fusion state for capacity ``d``."""
    nf_r = n_rate_features(d)
    nf_e = n_eq_features(d)
    rate_precision = np.zeros((d, nf_r, nf_r), dtype=np.float64)
    eq_precision = np.zeros((d, nf_e, nf_e), dtype=np.float64)
    for j in range(d):
        np.fill_diagonal(rate_precision[j], 1.0 / RATE_RIDGE)
        np.fill_diagonal(eq_precision[j], 1.0 / EQ_RIDGE)
    return FusionState(
        xhat=np.full(d, np.nan, dtype=np.float64),
        rate_weights=np.zeros((d, nf_r), dtype=np.float64),
        rate_precision=rate_precision,
        eq_weights=np.zeros((d, nf_e), dtype=np.float64),
        eq_precision=eq_precision,
        rate_labels=np.zeros(d, dtype=np.int64),
        eq_labels=np.zeros(d, dtype=np.int64),
        ring=np.full((RING_SPAN, d), np.nan, dtype=np.float64),
        ring_stamps=np.full(RING_SPAN, -1, dtype=np.int64),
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
        shadow_age_err=np.zeros((d, SHADOW_AGE_COUNT), dtype=np.float64),
        shadow_age_count=np.zeros((d, SHADOW_AGE_COUNT), dtype=np.int64),
        dist_prob=np.zeros(d, dtype=np.float64),
        dist_drift=np.zeros(d, dtype=np.float64),
        dist_scale=np.zeros(d, dtype=np.float64),
        dist_count=np.zeros(d, dtype=np.int64),
        dist_cusum_pos=np.zeros(d, dtype=np.float64),
        dist_cusum_neg=np.zeros(d, dtype=np.float64),
        dist_bias=np.zeros(d, dtype=np.float64),
        shadow_noise=np.zeros(d, dtype=np.float64),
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
    "shadow_noise",
)


def resize_state(state: FusionState, new_capacity: int) -> FusionState:
    """Allocate a larger :class:`FusionState` preserving all existing slots and feature blocks."""
    old_d = len(state.xhat)
    if new_capacity <= old_d:
        raise ValueError(f"new_capacity ({new_capacity}) must exceed current capacity ({old_d})")
    new_d = new_capacity
    new = allocate_state(d=new_d)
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
    np.fill_diagonal(state.rate_precision[j], 1.0 / RATE_RIDGE)
    state.eq_weights[j, :] = 0.0
    state.eq_precision[j, :, :] = 0.0
    np.fill_diagonal(state.eq_precision[j], 1.0 / EQ_RIDGE)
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
    state.shadow_noise[j] = 0.0
    # Clear retired slot's predictor columns in all other targets
    for col in (1 + j, 1 + d + j):
        if col < nf_r:
            state.rate_weights[:, col] = 0.0
            state.rate_precision[:, col, :] = 0.0
            state.rate_precision[:, :, col] = 0.0
            state.rate_precision[:, col, col] = 1.0 / RATE_RIDGE
            state.phi_acc[:, col] = 0.0
    ecol = 1 + j
    if ecol < nf_e:
        state.eq_weights[:, ecol] = 0.0
        state.eq_precision[:, ecol, :] = 0.0
        state.eq_precision[:, :, ecol] = 0.0
        state.eq_precision[:, ecol, ecol] = 1.0 / EQ_RIDGE


def _edge_allowed(input_mask: BoolArray | None, j: int, k: int) -> bool:
    """Return whether source ``k`` is allowed to drive target ``j`` under optional sparsity."""
    return input_mask is None or bool(input_mask[j, k])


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
    input_mask: BoolArray | None = None,
) -> float:
    """Online predictability trust in ``[0, 1]`` combining shadow-blackout skill,
    cross-channel equilibrium skill, and statistically verified control actuation."""
    if int(s.shadow_count[j]) < SHADOW_WARM:
        return 1.0
    sh_frz = float(s.shadow_frz[j])
    sh_trust = 0.0
    if sh_frz > 1e-9:
        sh_skill = 1.0 - float(s.shadow_err[j]) / sh_frz
        if sh_skill > 0.0:
            sh_trust = 1.0 if sh_skill >= SHADOW_FULL_SKILL else (sh_skill / SHADOW_FULL_SKILL)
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
            sh_base = (
                float(s.shadow_noise[j])
                if float(s.shadow_noise[j]) > 0.0
                else float(s.shadow_err[j])
            )
            sh_rate = (SHADOW_SIGMA_SCALE * sh_base) / sc_j
            ds_n = (float(s.dist_scale[j]) / sc_j) if int(s.dist_count[j]) > 0 else 0.0
            sig_n = float(s.step_speed[j])
            if ds_n > sig_n:
                sig_n = ds_n
            if sh_rate > sig_n:
                sig_n = sh_rate
            if sig_n < DIST_SCALE_FLOOR:
                sig_n = DIST_SCALE_FLOOR
            max_z = 0.0
            # Collect visited ROLE_CONTROL columns (level + lag) and evaluate both
            # single-column z-stats and collinear co-moving clusters anchored at each
            # column (partners sharing negative posterior covariance with the anchor:
            # sign(w_a * w_b) * P[a, b] < 0 and |rho_{ab}| >= 0.15). Checking the
            # Rayleigh posterior-to-prior variance ratio q < 0.5 * p0 * ||v||^2 and
            # directional z-statistic cancels multicollinearity VIF across co-moving
            # controls without accumulating noise across unrelated controls.
            ctrl_cols = np.empty(2 * d, dtype=np.int64)
            n_cc = 0
            for k in range(d):
                if (
                    k != j
                    and int(eff_roles[k]) == ROLE_CONTROL
                    and can_drive(src_role=ROLE_CONTROL, dst_role=rj)
                    and _edge_allowed(input_mask=input_mask, j=j, k=k)
                ):
                    for col in (1 + k, 1 + d + k):
                        p_c = float(s.rate_precision[j, col, col])
                        if p_c > 1e-12 and p_c < 0.99 * p0:
                            ctrl_cols[n_cc] = col
                            n_cc += 1
                            if p_c < 0.5 * p0:
                                z_c = abs(float(s.rate_weights[j, col])) / (sig_n * math.sqrt(p_c))
                                if z_c > max_z:
                                    max_z = z_c
            if n_cc >= 2:
                cl_idx = np.empty(n_cc, dtype=np.int64)
                cl_u = np.empty(n_cc, dtype=np.float64)
                for ia in range(n_cc):
                    ca = int(ctrl_cols[ia])
                    wa = float(s.rate_weights[j, ca])
                    if wa == 0.0:
                        continue
                    pa = float(s.rate_precision[j, ca, ca])
                    sqrt_pa = math.sqrt(pa)
                    cl_idx[0] = ca
                    ua = wa / pa
                    cl_u[0] = ua
                    u_max = abs(ua)
                    m_cl = 1
                    for ib in range(n_cc):
                        if ib == ia:
                            continue
                        cb = int(ctrl_cols[ib])
                        wb = float(s.rate_weights[j, cb])
                        if wb == 0.0:
                            continue
                        pab = float(s.rate_precision[j, ca, cb])
                        same_sign = (wa > 0.0 and wb > 0.0) or (wa < 0.0 and wb < 0.0)
                        if (same_sign and pab >= 0.0) or (not same_sign and pab <= 0.0):
                            continue
                        pb = float(s.rate_precision[j, cb, cb])
                        if abs(pab) >= 0.15 * sqrt_pa * math.sqrt(pb):
                            cl_idx[m_cl] = cb
                            ub = wb / pb
                            cl_u[m_cl] = ub
                            aub = abs(ub)
                            if aub > u_max:
                                u_max = aub
                            m_cl += 1
                    if m_cl >= 2 and u_max > 0.0 and math.isfinite(u_max):
                        num = 0.0
                        v2 = 0.0
                        q = 0.0
                        for ii in range(m_cl):
                            ci = int(cl_idx[ii])
                            vi = float(cl_u[ii]) / u_max
                            num += vi * float(s.rate_weights[j, ci])
                            v2 += vi * vi
                            q += vi * vi * float(s.rate_precision[j, ci, ci])
                            for ij in range(ii + 1, m_cl):
                                cj = int(cl_idx[ij])
                                vj = float(cl_u[ij]) / u_max
                                q += 2.0 * vi * vj * float(s.rate_precision[j, ci, cj])
                        if (
                            q > 0.0
                            and math.isfinite(q)
                            and math.isfinite(num)
                            and q < 0.5 * p0 * v2
                        ):
                            z_cl = num / (sig_n * math.sqrt(q))
                            if z_cl > max_z:
                                max_z = z_cl
            if max_z > 6.0:
                ctrl_trust = 1.0 if max_z >= 8.0 else ((max_z - 6.0) / 2.0)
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
    input_mask: BoolArray | None = None,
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
    forget_r = float(math.exp(-math.log(2.0) / RATE_HALF_LIFE))
    forget_e = float(math.exp(-math.log(2.0) / EQ_HALF_LIFE))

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
            elif s.last_time[j] >= 0 and (t - int(s.last_time[j])) > VEL_LAG:
                lt_j = int(s.last_time[j])
                for sl in range(RING_SPAN):
                    if int(s.ring_stamps[sl]) > lt_j:
                        s.ring[sl, j] = v
        live[j] = v if np.isfinite(v) else s.xhat[j]
        if not binary[j] and int(eff_roles[j]) != ROLE_CONTROL and np.isfinite(live[j]):
            fresh_real[j] = bool(np.isfinite(v)) or (
                s.last_time[j] >= 0 and (t - int(s.last_time[j])) <= FRESH_AGE
            )

    # Precompute normalized levels, 10-minute real velocities, and lagged binary duty cycles
    prev_t = t - VEL_LAG
    prev_slot = prev_t % RING_SPAN
    has_prev = prev_t >= 0 and int(s.ring_stamps[prev_slot]) == prev_t
    z_all = np.zeros(d, dtype=np.float64)
    ze_all = np.zeros(d, dtype=np.float64)
    dz_all = np.zeros(d, dtype=np.float64)
    blag_all = np.zeros(d, dtype=np.float64)
    feat_scale = np.ones(d, dtype=np.float64)
    asinh_knee = np.ones(d, dtype=np.float64)
    exo_expand_ch = np.zeros(d, dtype=np.float64)
    for j in range(d):
        lv = live[j]
        if binary[j]:
            bsum = 0.0
            bcnt = 0
            for lag in range(BIN_LAG_LO, BIN_LAG_HI + 1):
                at = t - lag
                if at >= 0:
                    sl = at % RING_SPAN
                    if int(s.ring_stamps[sl]) == at and np.isfinite(s.ring[sl, j]):
                        bsum += float(s.ring[sl, j])
                        bcnt += 1
            blag_all[j] = (bsum / bcnt) if bcnt > 0 else (float(lv) if np.isfinite(lv) else 0.0)
        elif np.isfinite(first[j]) and scale[j] > 0.0:
            sc_j_raw = float(scale[j])
            fi_j_raw = float(first[j])
            rj_feat = int(eff_roles[j])
            has_lohi_j = np.isfinite(low[j]) and np.isfinite(high[j])
            if rj_feat == ROLE_CONTROL:
                cand_fs = min(F64_MAX, float(high[j]) - float(low[j])) if has_lohi_j else 0.0
                fs_j = cand_fs if cand_fs > sc_j_raw else sc_j_raw
                knee_j = 1.0
            elif rj_feat == ROLE_EXOGENOUS:
                cand_fs = (
                    min(F64_MAX, float(high[j]) - float(low[j])) / 3.0 if has_lohi_j else 0.0
                )
                fs_j = cand_fs if cand_fs > sc_j_raw else sc_j_raw
                knee_j = 1.0
            else:
                # Non-exogenous real channels stay on their fixed base scale up to
                # a 10.5*scale excursion from first[j]; beyond that, smoothly widen
                # feat_scale (toward max_dev/6) and the linear asinh knee (up to 3)
                # so large-excursion states stay linear and compact without shifting
                # normal channels, pair-difference ridge scaling, or equilibrium heads.
                fs_j = sc_j_raw
                knee_j = 1.0
                if has_lohi_j:
                    dev_hi = min(F64_MAX, abs(float(high[j]) - fi_j_raw))
                    dev_lo = min(F64_MAX, abs(fi_j_raw - float(low[j])))
                    max_dev = dev_hi if dev_hi > dev_lo else dev_lo
                    ratio = max_dev / sc_j_raw
                    if ratio > 10.5:
                        ramp_mult = 1.0 + (ratio - 10.5) / 3.0
                        cap_mult = ratio / 6.0
                        fs_mult = cap_mult if cap_mult < ramp_mult else ramp_mult
                        fs_j = sc_j_raw * fs_mult
                        cand_knee = 2.0 * fs_mult - 1.0
                        knee_j = 3.0 if cand_knee > 3.0 else cand_knee
            feat_scale[j] = fs_j
            asinh_knee[j] = knee_j
            if np.isfinite(lv):
                if rj_feat == ROLE_CONTROL:
                    z_all[j] = 3.0 * math.asinh(
                        (normalized_delta(value=lv, reference=fi_j_raw, scale=fs_j)) / 3.0
                    )
                    ze_all[j] = 0.0
                    if has_prev and np.isfinite(s.ring[prev_slot, j]):
                        dz_all[j] = math.asinh(
                            normalized_delta(
                                value=lv, reference=float(s.ring[prev_slot, j]), scale=fs_j
                            )
                        )
                else:
                    u_j = normalized_delta(value=lv, reference=fi_j_raw, scale=fs_j)
                    z_all[j] = (knee_j / 3.0) * math.asinh(u_j / knee_j)
                    eq_sc_j = fs_j if rj_feat == ROLE_EXOGENOUS else sc_j_raw
                    ze = normalized_delta(value=lv, reference=fi_j_raw, scale=eq_sc_j) / 3.0
                    if ze > EQ_LIN_CAP:
                        ze = EQ_LIN_CAP
                    elif ze < -EQ_LIN_CAP:
                        ze = -EQ_LIN_CAP
                    ze_all[j] = ze
                    if has_prev and np.isfinite(s.ring[prev_slot, j]):
                        dz_raw = math.asinh(
                            normalized_delta(
                                value=lv, reference=float(s.ring[prev_slot, j]), scale=fs_j
                            )
                        )
                        if (
                            rj_feat == ROLE_EXOGENOUS
                            and has_lohi_j
                            and fs_j > sc_j_raw
                            and (
                                (lv >= float(high[j]) and dz_raw > 0.0)
                                or (lv <= float(low[j]) and dz_raw < 0.0)
                            )
                        ):
                            exo_expand_ch[j] = abs(dz_raw)
                            if abs(dz_raw) > EXO_EXPAND_GATE:
                                # While a zero-/small-scale exogenous channel is still rapidly
                                # expanding its dynamic range (high - low)/3, its normalized level
                                # stays pinned at +/-asinh(3)/3 while physical drive grows manyfold;
                                # defer RLS feature credit until the scale stabilizes.
                                z_all[j] = 0.0
                                dz_all[j] = 0.0
                            else:
                                dz_all[j] = dz_raw
                        else:
                            dz_all[j] = dz_raw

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
        fs_j = float(feat_scale[j])
        ps_j = fs_j if rj == ROLE_EXOGENOUS else sc_j
        knee_j = float(asinh_knee[j])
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
                and can_drive(src_role=ROLE_CONTROL, dst_role=rj)
                and _edge_allowed(input_mask=input_mask, j=j, k=k)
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
        ctrl_cap_n *= CTRL_CAP_GAIN
        span_n = span_j / sc_j
        if not np.isfinite(span_j):
            span_n = normalized_delta(value=float(high[j]), reference=float(low[j]), scale=sc_j)
        max_span_cap = 0.5 * span_n
        if max_span_cap < MAX_RATE_SCALE:
            max_span_cap = MAX_RATE_SCALE
        speed_cap_n = 3.5 * float(s.step_speed[j])
        if speed_cap_n < MAX_RATE_SCALE:
            speed_cap_n = MAX_RATE_SCALE
        if speed_cap_n > max_span_cap:
            speed_cap_n = max_span_cap
        if speed_cap_n > MAX_RATE_CAP:
            speed_cap_n = MAX_RATE_CAP
        rate_cap_n = ctrl_cap_n if ctrl_cap_n > speed_cap_n else speed_cap_n
        if rate_cap_n > max_span_cap:
            rate_cap_n = max_span_cap
        if rate_cap_n > MAX_RATE_CAP:
            rate_cap_n = MAX_RATE_CAP

        # Build feature vectors strictly excluding channel j and disallowed causal sources
        phi_r[0] = 1.0
        phi_e[0] = 1.0
        n_fresh_other = 0
        n_other_real = 0
        for k in range(d):
            rk = int(eff_roles[k])
            if (
                k == j
                or not np.isfinite(live[k])
                or not can_drive(src_role=rk, dst_role=rj)
                or not _edge_allowed(input_mask=input_mask, j=j, k=k)
            ):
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
                    ps_k = float(feat_scale[k]) if rk == ROLE_EXOGENOUS else float(scale[k])
                    fi_k = float(first[k])
                    if (
                        abs(fi_k - fi_j) <= 10.0 * ps_j
                        and ps_k <= 5.0 * ps_j
                        and ps_j <= 5.0 * ps_k
                    ):
                        phi_r[1 + k] = (
                            math.asinh(normalized_delta(value=lv, reference=xh_j, scale=ps_j))
                            / 3.0
                        )
                    else:
                        phi_r[1 + k] = z_all[k]
                else:
                    phi_r[1 + k] = 0.0
                phi_r[1 + d + k] = dz_all[k]
                phi_e[1 + k] = ze_all[k]
        phi_r[own_pos] = (knee_j / 3.0) * math.asinh(
            normalized_delta(value=xh_j, reference=fi_j, scale=fs_j) / knee_j
        )

        # Predict 1-step rate with stability damping constraint
        rate = 0.0
        if int(s.rate_labels[j]) >= WARM_LABELS:
            acc = 0.0
            for k in range(nf_r):
                wk = float(s.rate_weights[j, k])
                if k == own_pos and wk > -MIN_DAMP:
                    wk = -MIN_DAMP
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
        if int(s.eq_labels[j]) >= WARM_LABELS and n_fresh_other >= 1:
            se = float(dot(weights=s.eq_weights[j], features=phi_e))
            if se > EQ_LIN_CAP:
                se = EQ_LIN_CAP
            elif se < -EQ_LIN_CAP:
                se = -EQ_LIN_CAP
            pred_e = se
            z_eq = physical_value(reference=fi_j, scale=sc_j, offset=se * 3.0)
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
            and int(s.rate_labels[j]) >= WARM_LABELS
            and np.isfinite(s.obs_mean[j])
        ):
            pos = (float(s.obs_mean[j]) - float(low[j])) / rng_j
            if pos < 0.0:
                pos = 0.0
            elif pos > 1.0:
                pos = 1.0
            lo_mult = (pos - POS_LO_TIGHT) / POS_BLEND_SPAN
            if lo_mult < MIN_BOUND_MULT:
                lo_mult = MIN_BOUND_MULT
            elif lo_mult > 1.0:
                lo_mult = 1.0
            hi_mult = (POS_HI_TIGHT - pos) / POS_BLEND_SPAN
            if hi_mult < MIN_BOUND_MULT:
                hi_mult = MIN_BOUND_MULT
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
            speed_ratio = step_frac / REF_STEP_FRAC
            if speed_ratio < 1.0:
                speed_ratio = 1.0
            # Zero floor when eq_skill == 0 prevents pulling uncoupled channels toward noise
            cadence_pull = EQ_PULL * speed_ratio * eq_skill
            fresh_frac = (n_fresh_other / n_other_real) if n_other_real > 0 else 1.0
            high_skill = (eq_skill - SKILL_BOOST_LO) / (1.0 - SKILL_BOOST_LO)
            if high_skill < 0.0:
                high_skill = 0.0
            skill_pull = (
                EQ_PULL * eq_skill + 0.22 * high_skill * high_skill * fresh_frac * fresh_frac
            )
            eq_pull = cadence_pull if cadence_pull > skill_pull else skill_pull
            if eq_pull > EQ_PULL_MAX:
                eq_pull = EQ_PULL_MAX
            # Unactuated high-skill algebraic arrays: smoothly relax the conservative
            # dynamic pull cap when control actuators have negligible weight on channel j.
            ctrl_w = 0.0
            other_w = 0.0
            for k in range(d):
                rk = int(eff_roles[k])
                if (
                    k == j
                    or not can_drive(src_role=rk, dst_role=rj)
                    or not _edge_allowed(input_mask=input_mask, j=j, k=k)
                ):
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
            unactuated = 1.0 - ctrl_frac / ACT_GUARD
            if unactuated > 0.0 and eq_skill > 0.55:
                if unactuated > 1.0:
                    unactuated = 1.0
                eq_hi = (eq_skill - 0.55) / 0.35
                if eq_hi > 1.0:
                    eq_hi = 1.0
                eq_adv = 0.0
                if int(s.shadow_count[j]) >= SHADOW_WARM and float(s.shadow_err[j]) > 1e-9:
                    eq_mae_phys = 3.0 * sc_j * float(s.eq_err[j])
                    adv = 1.0 - eq_mae_phys / float(s.shadow_err[j])
                    if adv > 0.0:
                        eq_adv = 1.0 if adv > 1.0 else adv
                static_pull = (
                    unactuated
                    * (fresh_frac * fresh_frac)
                    * (0.90 * eq_hi * eq_hi + 0.35 * eq_adv * eq_skill)
                )
                if static_pull > STATIC_PULL_MAX:
                    static_pull = STATIC_PULL_MAX
                if static_pull > eq_pull:
                    eq_pull = static_pull

        if np.isfinite(v):
            vf = float(v)
            lw_caller = 1.0 if learn_weights is None else float(learn_weights[j])
            if not (lw_caller > 0.0):  # NaN or <= 0 learn weight: frozen (no update)
                lw_caller = 0.0
            dt = int(s.dt_acc[j])
            if dt > MAX_TRAIN_DT:
                s.dist_cusum_pos[j] = 0.0
                s.dist_cusum_neg[j] = 0.0
            p_new = float(s.dist_prob[j])
            relax_rate_cap = False
            mixed_onset = False
            nov_hold = False
            # Online sticky 0/1 disturbance filter + signed CUSUM (pre-update, zero leakage)
            if (
                rj == ROLE_STATE
                and int(s.rate_labels[j]) >= WARM_LABELS
                and int(s.shadow_count[j]) >= SHADOW_WARM
                and 1 <= dt <= MAX_TRAIN_DT
                and np.isfinite(s.last_obs[j])
            ):
                avg_rate_n_d = normalized_rate(
                    value=vf, reference=float(s.last_obs[j]), dt=dt, scale=sc_j
                )
                obs_rate_n = avg_rate_n_d
                if obs_rate_n > rate_cap_n:
                    obs_rate_n = rate_cap_n
                elif obs_rate_n < -rate_cap_n:
                    obs_rate_n = -rate_cap_n
                avg_phi_d = s.phi_acc[j] / dt
                pred_rate_n = 0.0
                for k in range(nf_r):
                    wk = float(s.rate_weights[j, k])
                    if k == own_pos and wk > -MIN_DAMP:
                        wk = -MIN_DAMP
                    pred_rate_n += wk * float(avg_phi_d[k])
                if pred_rate_n > rate_cap_n:
                    pred_rate_n = rate_cap_n
                elif pred_rate_n < -rate_cap_n:
                    pred_rate_n = -rate_cap_n
                # The two likelihoods share units, so the log scale cancels.
                # Use channel units internally for extreme scales and persist physical values.
                dist_unit = sc_j if sc_j > LEARNING_LIMIT else 1.0
                dist_sc = sc_j / dist_unit
                innov = (obs_rate_n - pred_rate_n) * dist_sc
                abs_innov = abs(innov)
                scale_floor = DIST_SCALE_SPEED_FRACTION * float(s.step_speed[j]) * dist_sc
                capped_ctrl_gain = rate_cap_n if max_ctrl_gain > rate_cap_n else max_ctrl_gain
                ctrl_scale_floor = DIST_SCALE_CTRL_FRACTION * capped_ctrl_gain * dist_sc
                if ctrl_scale_floor > scale_floor:
                    scale_floor = ctrl_scale_floor
                if DIST_SCALE_FLOOR * dist_sc > scale_floor:
                    scale_floor = DIST_SCALE_FLOOR * dist_sc
                if int(s.dist_count[j]) == 0:
                    s.dist_scale[j] = min(F64_MAX, max(abs_innov, scale_floor) * dist_unit)
                    s.dist_count[j] = 1
                else:
                    sigma0 = float(s.dist_scale[j]) / dist_unit
                    if scale_floor > sigma0:
                        sigma0 = scale_floor
                    # Relative predicted-rate tolerance (sqrt, not hypot: correctly rounded on
                    # every backend for bit-exact NumPy / Numba / C++ parity).
                    tol_abs = DIST_PRED_RATE_TOL * abs(pred_rate_n * dist_sc)
                    sigma0 = safe_hypot(a=sigma0, b=tol_abs)
                    p_prev = float(s.dist_prob[j])
                    # Precision-driven novel-control tolerance (independent of p_prev and of
                    # elapsed ticks): the active control direction's remaining rate-head
                    # variance, relative to the own-state prior, widens the innovation band by
                    # the prior control gain, so an unlearned control's effect is read as model
                    # error the RLS head must absorb rather than as disturbance onset evidence.
                    # It shrinks on its own as that direction is learned.
                    r_u = _active_ctrl_novelty(
                        precision=s.rate_precision[j],
                        avg_phi=avg_phi_d,
                        roles=eff_roles,
                        rj=rj,
                        j=j,
                        d=d,
                        nf_r=nf_r,
                        input_mask=input_mask,
                    )
                    if p_prev < DIST_ACTIVE:
                        r_u_off = _inactive_binary_ctrl_novelty(
                            precision=s.rate_precision[j],
                            avg_phi=avg_phi_d,
                            binary=binary,
                            roles=eff_roles,
                            obs_mean=s.obs_mean,
                            first=first,
                            scale=scale,
                            feat_scale=feat_scale,
                            asinh_knee=asinh_knee,
                            rj=rj,
                            j=j,
                            d=d,
                            nf_r=nf_r,
                            input_mask=input_mask,
                        )
                        if r_u_off > 0.0:
                            r_u_off_sd = math.sqrt(r_u_off)
                            if r_u_off_sd > r_u:
                                r_u = r_u_off_sd
                    if r_u > 0.0:
                        ep_j = max_ctrl_gain * dist_sc
                        pr_abs = abs(pred_rate_n * dist_sc)
                        if pr_abs > ep_j:
                            ep_j = pr_abs
                        sp2 = 2.0 * float(s.step_speed[j]) * dist_sc
                        if sp2 > ep_j:
                            ep_j = sp2
                        spn = 0.01 * (
                            span_j / dist_unit if np.isfinite(span_j) else span_n * dist_sc
                        )
                        if spn > ep_j:
                            ep_j = spn
                        sig_nov = CTRL_NOVELTY_GAIN * ep_j * r_u
                        sigma0 = safe_hypot(a=sigma0, b=sig_nov)
                        nov_hold = r_u > CTRL_NOVELTY_HOLD
                    # Dynamic-range expansion tolerance for exogenous drivers: while an
                    # exogenous channel's adaptive feature scale (high - low)/3 > scale is
                    # actively expanding at a new all-time extreme, its normalized level
                    # feature stays pinned near +/-asinh(3)/3 while physical drive grows, so
                    # the resulting innovation is scale-adaptation error for RLS to learn
                    # rather than disturbance onset evidence.
                    exo_expand = 0.0
                    for k in range(d):
                        if (
                            int(eff_roles[k]) == ROLE_EXOGENOUS
                            and can_drive(src_role=ROLE_EXOGENOUS, dst_role=rj)
                            and _edge_allowed(input_mask=input_mask, j=j, k=k)
                        ):
                            ad = float(exo_expand_ch[k])
                            if ad > exo_expand:
                                exo_expand = ad
                    if exo_expand > 0.0:
                        ep_e = 2.0 * float(s.step_speed[j]) * dist_sc
                        spn_e = 0.01 * (
                            span_j / dist_unit if np.isfinite(span_j) else span_n * dist_sc
                        )
                        if spn_e > ep_e:
                            ep_e = spn_e
                        sig_exo = EXO_EXPAND_GAIN * ep_e * exo_expand
                        sigma0 = safe_hypot(a=sigma0, b=sig_exo)
                        if exo_expand > CTRL_NOVELTY_HOLD:
                            nov_hold = True
                    if p_prev < DIST_ACTIVE:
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
                                if (
                                    int(eff_roles[k]) == ROLE_CONTROL
                                    and can_drive(src_role=ROLE_CONTROL, dst_role=rj)
                                    and _edge_allowed(input_mask=input_mask, j=j, k=k)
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
                                q_ctrl = _quad_form(
                                    precision=s.rate_precision[j], features=dphi_ctrl
                                )
                                if q_ctrl > 0.0:
                                    q_norm = q_ctrl / p0
                                    sig_vis = (
                                        DIST_CTRL_VIS_GAIN
                                        * float(s.step_speed[j])
                                        * dist_sc
                                        * math.sqrt(q_norm)
                                    )
                                    sigma0 = safe_hypot(a=sigma0, b=sig_vis)
                                    novelty_floor = DIST_CTRL_NOVELTY * norm2
                                    excess = q_norm - novelty_floor
                                    if excess > 0.0:
                                        relax_rate_cap, mixed_onset = _control_onset(
                                            precision=s.rate_precision[j],
                                            weights=s.rate_weights[j],
                                            delta=dphi_ctrl,
                                            p0=p0,
                                            novelty_floor=novelty_floor,
                                        )
                                        novel_cap_n = (
                                            MAX_RATE_CAP
                                            if max_span_cap > MAX_RATE_CAP
                                            else max_span_cap
                                        )
                                        sig_epi = (
                                            DIST_CTRL_EPI_GAIN
                                            * dist_sc
                                            * novel_cap_n
                                            * math.sqrt(excess)
                                        )
                                        sigma0 = safe_hypot(a=sigma0, b=sig_epi)
                    # Two-sided signed CUSUM on the innovation relative to its slow reference
                    c_pos = float(s.dist_cusum_pos[j])
                    c_neg = float(s.dist_cusum_neg[j])
                    z_in = (innov - float(s.dist_bias[j]) / dist_unit) / sigma0
                    if z_in > DIST_CUSUM_Z_CAP:
                        z_in = DIST_CUSUM_Z_CAP
                    elif z_in < -DIST_CUSUM_Z_CAP:
                        z_in = -DIST_CUSUM_Z_CAP
                    c_pos += z_in - DIST_CUSUM_SLACK
                    if c_pos < 0.0:
                        c_pos = 0.0
                    elif c_pos > DIST_CUSUM_CAP:
                        c_pos = DIST_CUSUM_CAP
                    c_neg += -z_in - DIST_CUSUM_SLACK
                    if c_neg < 0.0:
                        c_neg = 0.0
                    elif c_neg > DIST_CUSUM_CAP:
                        c_neg = DIST_CUSUM_CAP
                    s.dist_cusum_pos[j] = c_pos
                    s.dist_cusum_neg[j] = c_neg
                    c_max = c_pos if c_pos >= c_neg else c_neg
                    c_sign = 1.0 if c_pos >= c_neg else -1.0
                    cusum_active = c_max >= DIST_CUSUM_ALARM
                    # Flatline disagreement: a sensor reporting identically unchanged values
                    # across the full velocity ring while a high-skill peer equilibrium moves
                    # decisively away cannot be trusted to train dynamics or equilibrium heads.
                    flat_disagree = False
                    if (
                        dt == 1
                        and has_eq
                        and eq_skill >= DIST_FLAT_MIN_EQ_SKILL
                        and vf == float(s.last_obs[j])
                        and t >= RING_SPAN - 2
                    ):
                        avf = abs(vf)
                        tol_fl = 1e-12 * (avf if avf > sc_j else sc_j)
                        flat_ring = True
                        for lag_fl in range(1, RING_SPAN - 1):
                            at_fl = t - lag_fl
                            sl_fl = at_fl % RING_SPAN
                            if int(s.ring_stamps[sl_fl]) != at_fl or not (
                                abs(float(s.ring[sl_fl, j]) - vf) <= tol_fl
                            ):
                                flat_ring = False
                                break
                        if flat_ring and np.isfinite(z_eq):
                            flat_err_n = abs(
                                normalized_delta(value=vf, reference=z_eq, scale=sc_j)
                            )
                            flat_thresh_n = DIST_FLAT_EQ_MULT * (3.0 * float(s.eq_err[j]))
                            span_floor_n = DIST_FLAT_SPAN_FRAC * span_n
                            if span_floor_n > flat_thresh_n:
                                flat_thresh_n = span_floor_n
                            if (
                                np.isfinite(flat_err_n)
                                and np.isfinite(flat_thresh_n)
                                and flat_err_n > flat_thresh_n
                            ):
                                flat_disagree = True
                                c_sign = 1.0 if vf >= z_eq else -1.0
                                if c_sign > 0.0:
                                    if c_pos < DIST_CUSUM_ALARM:
                                        c_pos = DIST_CUSUM_ALARM
                                    s.dist_cusum_pos[j] = c_pos
                                else:
                                    if c_neg < DIST_CUSUM_ALARM:
                                        c_neg = DIST_CUSUM_ALARM
                                    s.dist_cusum_neg[j] = c_neg
                                c_max = c_pos if c_pos >= c_neg else c_neg
                                cusum_active = True

                    # Quantization dither: the new value exactly revisits a level held inside the
                    # velocity ring (older than the previous observation), so its rate is an
                    # artifact of quantization rather than a sustained excursion.
                    revisit = False
                    if vf != float(s.last_obs[j]):
                        tol_rv = 1e-9 * sc_j
                        for lag_rv in range(dt + 1, RING_SPAN):
                            at_rv = t - lag_rv
                            if at_rv < 0:
                                break
                            sl_rv = at_rv % RING_SPAN
                            if (
                                int(s.ring_stamps[sl_rv]) == at_rv
                                and abs(float(s.ring[sl_rv, j]) - vf) <= tol_rv
                            ):
                                revisit = True
                                break
                    sigma1 = 2.0 * sigma0
                    p_prior = p_prev * DIST_P_STAY_ON + (1.0 - p_prev) * DIST_P_ONSET
                    if p_prior < 1e-6:
                        p_prior = 1e-6
                    elif p_prior > 1.0 - 1e-6:
                        p_prior = 1.0 - 1e-6
                    d_hat = float(s.dist_drift[j]) / dist_unit
                    if cusum_active and p_prev < DIST_ACTIVE and d_hat * c_sign <= 0.0:
                        d_hat = innov if innov * c_sign > 0.0 else 0.0
                    elif (
                        p_prev < DIST_REVISIT_MIN_PROB
                        and abs_innov > 2.5 * sigma0
                        and innov * d_hat <= 0.0
                    ):
                        d_hat = 0.5 * innov
                    ll0 = -math.log(2.0 * sigma0) - abs_innov / sigma0
                    if not cusum_active and abs_innov <= 2.2 * sigma0 and p_prev < DIST_ACTIVE:
                        ll1 = -math.log(2.0 * sigma1) - abs_innov / sigma1 - 2.5
                    else:
                        oppose_dither = False
                        if p_prev >= DIST_ACTIVE:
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
                                not cusum_active
                                and d_hat * innov < 0.0
                                and abs_innov > 1.5 * sigma0
                            ):
                                oppose_dither = True
                        elif revisit and p_prev >= DIST_REVISIT_MIN_PROB:
                            d_cand = d_hat
                            if not cusum_active and d_hat * innov <= 0.0:
                                oppose_dither = True
                        elif not revisit and p_prev >= DIST_DRIFT_MIN_PROB and d_hat * innov > 0.0:
                            d_cand = d_hat
                        else:
                            d_cand = d_hat if cusum_active else 0.7 * innov
                        if oppose_dither:
                            ll1 = -math.log(2.0 * sigma1) - abs(innov - d_cand) / sigma0
                        else:
                            ll1 = -math.log(2.0 * sigma1) - abs(innov - d_cand) / sigma1
                        if p_prev < DIST_ACTIVE and not cusum_active:
                            ll1 -= 1.5
                    llr = ll1 - ll0
                    # CUSUM alarm only assists onset; sustaining an episode needs HMM evidence
                    # (or active flatline disagreement with peer equilibrium), so a persistent
                    # regime offset cannot lock the posterior on.
                    if (
                        (cusum_active and p_prev < DIST_ACTIVE) or flat_disagree
                    ) and llr < DIST_LLR_ONSET:
                        llr = DIST_LLR_ONSET
                    llr_hi = DIST_LLR_ONSET if p_prev < DIST_ACTIVE else DIST_LLR_ACTIVE
                    if llr > llr_hi:
                        llr = llr_hi
                    elif llr < DIST_LLR_MIN:
                        llr = DIST_LLR_MIN
                    diff = (math.log(1.0 - p_prior) - math.log(p_prior)) - llr
                    if diff > DIST_LOGIT_LIMIT:
                        diff = DIST_LOGIT_LIMIT
                    elif diff < -DIST_LOGIT_LIMIT:
                        diff = -DIST_LOGIT_LIMIT
                    p_new = 1.0 / (1.0 + math.exp(diff))
                    s.dist_prob[j] = p_new
                    if p_prev >= DIST_ACTIVE and p_new < DIST_ACTIVE:
                        # Episode resolved: restart the CUSUM so its saturated alarm cannot
                        # immediately re-trigger a new onset.
                        s.dist_cusum_pos[j] = 0.0
                        s.dist_cusum_neg[j] = 0.0
                    if p_new >= DIST_DRIFT_MIN_PROB:
                        drift = (1.0 - DIST_DRIFT_ALPHA) * d_hat + DIST_DRIFT_ALPHA * innov
                    else:
                        drift = DIST_DRIFT_DECAY * d_hat
                    s.dist_drift[j] = min(F64_MAX, max(-F64_MAX, drift * dist_unit))
                    # Freeze the noise scale while a disturbance is believed or a CUSUM excursion
                    # builds, so a slow ramp cannot inflate the scale and hide itself.
                    # A persistent regime change is instead absorbed by the slow CUSUM reference.
                    if p_new < DIST_ACTIVE and c_max < 0.5 * DIST_CUSUM_ALARM and lw_caller > 0.0:
                        sc_in = (
                            abs_innov
                            if abs_innov <= DIST_SCALE_CLIP * sigma0
                            else DIST_SCALE_CLIP * sigma0
                        )
                        cur_dist_sc = float(s.dist_scale[j]) / dist_unit
                        r_lo = vf
                        r_hi = vf
                        for rs in range(RING_SPAN):
                            rv = float(s.ring[rs, j])
                            if np.isfinite(rv):
                                if rv < r_lo:
                                    r_lo = rv
                                if rv > r_hi:
                                    r_hi = rv
                        if (r_hi - r_lo) > 0.0 or sc_in > cur_dist_sc:
                            cur_sc = (1.0 - DIST_SCALE_ALPHA) * cur_dist_sc + (
                                DIST_SCALE_ALPHA * sc_in
                            )
                            s.dist_scale[j] = min(F64_MAX, max(cur_sc, scale_floor) * dist_unit)
                    # Slow CUSUM reference tracks steady model bias only while undisturbed,
                    # not while a CUSUM excursion is already building (>= 25% of alarm,
                    # preventing slow-drift frog-boiling) unless a stale opposite-sign bias
                    # itself opposes c_sign (in which case it may only decay toward 0), not
                    # while an active control or expanding exogenous driver is novel, and not
                    # when caller learning is frozen.
                    b_cur = float(s.dist_bias[j]) / dist_unit
                    if (
                        p_new < DIST_ACTIVE
                        and (c_max < 0.25 * DIST_CUSUM_ALARM or b_cur * c_sign < 0.0)
                        and not nov_hold
                        and lw_caller > 0.0
                    ):
                        b_in = innov
                        if b_in > DIST_BIAS_CLIP * sigma0:
                            b_in = DIST_BIAS_CLIP * sigma0
                        elif b_in < -DIST_BIAS_CLIP * sigma0:
                            b_in = -DIST_BIAS_CLIP * sigma0
                        bias = (1.0 - DIST_BIAS_ALPHA) * b_cur + DIST_BIAS_ALPHA * b_in
                        if c_max >= 0.25 * DIST_CUSUM_ALARM and bias * c_sign > 0.0:
                            bias = 0.0
                        s.dist_bias[j] = min(F64_MAX, max(-F64_MAX, bias * dist_unit))
                    s.dist_count[j] += 1
            auto_lw = disturbance_learning_weight(p=p_new)
            eff_lw = lw_caller * auto_lw

            # Honest live shadow-blackout validation: advance shadow_xhat using only
            # cross-channel predictors and its own prior shadow state (zero leakage of vf),
            # then score against Frozen hold before updating RLS weights on vf.
            if eff_lw > 0.0 and int(s.rate_labels[j]) >= WARM_LABELS:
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
                            if wk > -MIN_DAMP:
                                wk = -MIN_DAMP
                            sh_acc += wk * (
                                (knee_j / 3.0)
                                * math.asinh(
                                    normalized_delta(value=sh_j, reference=fi_j, scale=fs_j)
                                    / knee_j
                                )
                            )
                        elif 1 <= k <= d:
                            ck = k - 1
                            rck = int(eff_roles[ck])
                            if (
                                ck != j
                                and not binary[ck]
                                and rck != ROLE_CONTROL
                                and can_drive(src_role=rck, dst_role=rj)
                                and _edge_allowed(input_mask=input_mask, j=j, k=ck)
                                and np.isfinite(live[ck])
                                and np.isfinite(first[ck])
                                and scale[ck] > 0.0
                                and abs(float(first[ck]) - fi_j) <= 10.0 * ps_j
                                and (
                                    float(feat_scale[ck])
                                    if rck == ROLE_EXOGENOUS
                                    else float(scale[ck])
                                )
                                <= 5.0 * ps_j
                                and ps_j
                                <= 5.0
                                * (
                                    float(feat_scale[ck])
                                    if rck == ROLE_EXOGENOUS
                                    else float(scale[ck])
                                )
                            ):
                                sh_acc += wk * (
                                    math.asinh(
                                        normalized_delta(
                                            value=float(live[ck]), reference=sh_j, scale=ps_j
                                        )
                                    )
                                    / 3.0
                                )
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
                    sh_nx = min(F64_MAX, max(-F64_MAX, sh_j + sh_rate))
                    if has_eq and eq_pull > 0.0:
                        sh_nx = linear_value(start=sh_nx, end=z_eq, fraction=eq_pull)
                    if sh_nx < lo_b:
                        sh_nx = lo_b
                    elif sh_nx > hi_b:
                        sh_nx = hi_b
                    if sh_age >= SHADOW_MIN_AGE:
                        err_s = min(F64_MAX, abs(sh_nx - vf))
                        frz_s = min(F64_MAX, abs(sh_a - vf))
                        if int(s.shadow_count[j]) == 0:
                            s.shadow_err[j] = err_s
                            s.shadow_frz[j] = frz_s
                            s.shadow_noise[j] = err_s
                        else:
                            s.shadow_err[j] = (1.0 - SHADOW_ALPHA) * float(
                                s.shadow_err[j]
                            ) + SHADOW_ALPHA * err_s
                            s.shadow_frz[j] = (1.0 - SHADOW_ALPHA) * float(
                                s.shadow_frz[j]
                            ) + SHADOW_ALPHA * frz_s
                            sn = float(s.shadow_noise[j])
                            err_c = err_s
                            if (
                                sn > 0.0
                                and int(s.shadow_count[j]) >= 10
                                and err_c > DIST_SCALE_CLIP * sn
                            ):
                                err_c = DIST_SCALE_CLIP * sn
                            if sn == 0.0:
                                s.shadow_noise[j] = err_c
                            else:
                                r_lo = vf
                                r_hi = vf
                                for rs in range(RING_SPAN):
                                    rv = float(s.ring[rs, j])
                                    if np.isfinite(rv):
                                        if rv < r_lo:
                                            r_lo = rv
                                        if rv > r_hi:
                                            r_hi = rv
                                if (r_hi - r_lo) > 0.0 or err_c > sn:
                                    s.shadow_noise[j] = (
                                        1.0 - DIST_SCALE_ALPHA
                                    ) * sn + DIST_SCALE_ALPHA * err_c
                        s.shadow_count[j] += 1
                    if sh_age >= SHADOW_HORIZON:
                        s.shadow_xhat[j] = vf
                        s.shadow_anchor[j] = vf
                        s.shadow_age[j] = 1
                    else:
                        s.shadow_xhat[j] = sh_nx
                        s.shadow_age[j] = sh_age + 1
                # Purely observational multi-age shadow-blackout probe.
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
                            if wk > -MIN_DAMP:
                                wk = -MIN_DAMP
                            shl_acc += wk * (
                                (knee_j / 3.0)
                                * math.asinh(
                                    normalized_delta(value=shl_j, reference=fi_j, scale=fs_j)
                                    / knee_j
                                )
                            )
                        elif 1 <= k <= d:
                            ck = k - 1
                            rck = int(eff_roles[ck])
                            if (
                                ck != j
                                and not binary[ck]
                                and rck != ROLE_CONTROL
                                and can_drive(src_role=rck, dst_role=rj)
                                and _edge_allowed(input_mask=input_mask, j=j, k=ck)
                                and np.isfinite(live[ck])
                                and np.isfinite(first[ck])
                                and scale[ck] > 0.0
                                and abs(float(first[ck]) - fi_j) <= 10.0 * ps_j
                                and (
                                    float(feat_scale[ck])
                                    if rck == ROLE_EXOGENOUS
                                    else float(scale[ck])
                                )
                                <= 5.0 * ps_j
                                and ps_j
                                <= 5.0
                                * (
                                    float(feat_scale[ck])
                                    if rck == ROLE_EXOGENOUS
                                    else float(scale[ck])
                                )
                            ):
                                shl_acc += wk * (
                                    math.asinh(
                                        normalized_delta(
                                            value=float(live[ck]), reference=shl_j, scale=ps_j
                                        )
                                    )
                                    / 3.0
                                )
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
                    shl_trust = _compute_trust(
                        s=s,
                        j=j,
                        rj=rj,
                        d=d,
                        eff_roles=eff_roles,
                        sc_j=sc_j,
                        span_j=span_j,
                        has_rate=True,
                        has_eq=has_eq,
                        input_mask=input_mask,
                    )
                    shl_nx = min(F64_MAX, max(-F64_MAX, shl_j + shl_trust * shl_rate))
                    if has_eq and eq_pull > 0.0 and shl_trust > 0.0:
                        shl_nx = linear_value(start=shl_nx, end=z_eq, fraction=shl_trust * eq_pull)
                    if shl_nx < lo_b:
                        shl_nx = lo_b
                    elif shl_nx > hi_b:
                        shl_nx = hi_b
                    for ai, age_target in enumerate(SHADOW_AGES):
                        if shl_age == age_target:
                            err_l = min(F64_MAX, abs(shl_nx - vf))
                            if int(s.shadow_age_count[j, ai]) == 0:
                                s.shadow_age_err[j, ai] = err_l
                            else:
                                s.shadow_age_err[j, ai] = (1.0 - SHADOW_AGE_ALPHA) * float(
                                    s.shadow_age_err[j, ai]
                                ) + SHADOW_AGE_ALPHA * err_l
                            s.shadow_age_count[j, ai] += 1
                            break
                    if shl_age >= SHADOW_LONG_HORIZON:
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
                    s.obs_mean[j] = (1.0 - MEAN_ALPHA) * float(s.obs_mean[j]) + MEAN_ALPHA * vf
                else:
                    s.obs_mean[j] = vf
            if eff_lw > 0.0 and 1 <= dt <= MAX_TRAIN_DT and np.isfinite(s.last_obs[j]):
                avg_rate_n = normalized_rate(
                    value=vf, reference=float(s.last_obs[j]), dt=dt, scale=sc_j
                )
                spd_sample = abs(avg_rate_n)
                if spd_sample > max_span_cap:
                    spd_sample = max_span_cap
                if spd_sample > MAX_RATE_CAP:
                    spd_sample = MAX_RATE_CAP
                if float(s.step_speed[j]) <= 0.0:
                    s.step_speed[j] = spd_sample
                else:
                    s.step_speed[j] = (1.0 - SPEED_ALPHA) * float(
                        s.step_speed[j]
                    ) + SPEED_ALPHA * spd_sample
                rls_cap_n = (
                    (MAX_RATE_CAP if max_span_cap > MAX_RATE_CAP else max_span_cap)
                    if (has_ctrl_driver and (relax_rate_cap or int(s.rate_labels[j]) < WARM_LABELS))
                    else rate_cap_n
                )
                if abs(avg_rate_n) <= rls_cap_n:
                    if mixed_onset:
                        # Forgetting also inflates contrasts between controls that always
                        # moved together. Bound the entire head, including its unvisited
                        # reference, on the first accepted mixed label. Row and column
                        # scaling preserves positive semidefiniteness.
                        shrink_precision_diagonal(
                            precision=s.rate_precision[j], cap=CTRL_PRIOR_BUDGET
                        )
                    rls_step(
                        weights=s.rate_weights[j],
                        precision=s.rate_precision[j],
                        features=s.phi_acc[j] / dt,
                        target=avg_rate_n,
                        forget=forget_r,
                        error_clip=rls_cap_n,
                        learn_weight=eff_lw,
                    )
                    if float(s.rate_weights[j, own_pos]) > -MIN_DAMP:
                        # If both intercept and damping are less identified than at
                        # initialization, a coordinate-only clamp can leave a large
                        # uncompensated offset after each update. Project the constrained
                        # fit in the RLS metric along P[:, own] / P[own, own].
                        p_own = float(s.rate_precision[j, own_pos, own_pos])
                        if (
                            p_own > 1.0 / RATE_RIDGE
                            and s.rate_precision[j, 0, 0] > 1.0 / RATE_RIDGE
                        ):
                            shift = (float(s.rate_weights[j, own_pos]) + MIN_DAMP) / p_own
                            for k in range(own_pos):
                                s.rate_weights[j, k] -= shift * s.rate_precision[j, k, own_pos]
                        s.rate_weights[j, own_pos] = -MIN_DAMP
                    s.rate_labels[j] += 1
            if eff_lw > 0.0 and t % EQ_STRIDE == 0 and n_fresh_other >= 1:
                tgt_e = (normalized_delta(value=vf, reference=fi_j, scale=sc_j)) / 3.0
                if tgt_e > EQ_LIN_CAP:
                    tgt_e = EQ_LIN_CAP
                elif tgt_e < -EQ_LIN_CAP:
                    tgt_e = -EQ_LIN_CAP
                # Track strictly out-of-sample equilibrium skill before RLS update
                if int(s.eq_labels[j]) >= 10:
                    pre_e = pred_e if has_eq else dot(s.eq_weights[j], phi_e)
                    if pre_e > EQ_LIN_CAP:
                        pre_e = EQ_LIN_CAP
                    elif pre_e < -EQ_LIN_CAP:
                        pre_e = -EQ_LIN_CAP
                    err_e = abs(tgt_e - pre_e)
                    mean_e = (
                        normalized_delta(value=float(s.obs_mean[j]), reference=fi_j, scale=sc_j)
                    ) / 3.0
                    mad_e = abs(tgt_e - mean_e)
                    if float(s.eq_mad[j]) <= 0.0:
                        s.eq_err[j] = err_e
                        s.eq_mad[j] = mad_e
                    else:
                        s.eq_err[j] = (1.0 - EQ_STAT_ALPHA) * float(
                            s.eq_err[j]
                        ) + EQ_STAT_ALPHA * err_e
                        s.eq_mad[j] = (1.0 - EQ_STAT_ALPHA) * float(
                            s.eq_mad[j]
                        ) + EQ_STAT_ALPHA * mad_e
                eq_clip = 0.5 * (span_j / sc_j) / 3.0
                if eq_clip < 1.0:
                    eq_clip = 1.0
                elif eq_clip > 30.0:
                    eq_clip = 30.0
                rls_step(
                    weights=s.eq_weights[j],
                    precision=s.eq_precision[j],
                    features=phi_e,
                    target=tgt_e,
                    forget=forget_e,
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
                s=s,
                j=j,
                rj=rj,
                d=d,
                eff_roles=eff_roles,
                sc_j=sc_j,
                span_j=span_j,
                has_rate=int(s.rate_labels[j]) >= WARM_LABELS,
                has_eq=has_eq,
                input_mask=input_mask,
            )
            nx = min(F64_MAX, max(-F64_MAX, xh_j + trust * rate))
            if has_eq and eq_pull > 0.0 and trust > 0.0:
                nx = linear_value(start=nx, end=z_eq, fraction=trust * eq_pull)
            if nx < lo_b:
                nx = lo_b
            elif nx > hi_b:
                nx = hi_b
            s.xhat[j] = nx
            s.shadow_age[j] = 0
            s.shadow_long_age[j] = 0
            if int(s.dt_acc[j]) > MAX_TRAIN_DT:
                s.phi_acc[j, :] = 0.0

    slot = t % RING_SPAN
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
    binary_j = checked_bool(value=binary_j, field="binary_j")
    low_j, high_j = float(low_j), float(high_j)
    scale_j, eq_mad_j = float(scale_j), float(eq_mad_j)
    has_lohi = math.isfinite(low_j) and math.isfinite(high_j)
    span_j = (high_j - low_j) if has_lohi else 0.0
    if span_j < 0.0:
        span_j = 0.0
    if binary_j:
        disp = 0.5 * min(1.0, span_j)
        return disp if disp > 1e-6 else 1e-6
    # The quarter-span can be finite even when the full span overflows.
    disp_span = 0.25 * span_j if math.isfinite(span_j) else 0.25 * high_j - 0.25 * low_j
    disp_mad = 0.0
    if eq_mad_j > 1e-6 and scale_j > 0.0:
        units = 3.0 * scale_j
        mad = units * eq_mad_j if math.isfinite(units) else scale_j * (3.0 * eq_mad_j)
        disp_mad = min(F64_MAX, mad)
    disp = disp_mad if disp_mad > disp_span else disp_span
    floor = 1e-6 * scale_j if scale_j > 0.0 else 1e-9
    return disp if disp > floor else floor


HoldValue = (
    int | float | Sequence[int | float] | npt.NDArray[np.generic] | Callable[[int], int | float]
)
type _IntegerScalar = (
    np.int8 | np.int16 | np.int32 | np.int64 | np.uint8 | np.uint16 | np.uint32 | np.uint64
)
type PhaseSteps = npt.NDArray[_IntegerScalar] | Sequence[int | _IntegerScalar]
type SampledPaths = dict[str, list[tuple[float, float | None]] | None]

# The value, epistemic and hold-history matrices use 8 + 8 + 1 bytes per slot.
_ROLLOUT_BYTES = 128 * 1024**2
_HISTORY_CELL_BYTES = 17
_INITIAL_HISTORY_ROWS = 64


def _row_limit(d: int) -> int:
    rows = _ROLLOUT_BYTES // (_HISTORY_CELL_BYTES * d)
    if rows < 1:
        raise ValueError("rollout capacity exceeds history budget")
    return rows


def _batch_row_limit(*, d: int, candidates: int) -> int:
    """Rows per candidate, including the origin, for two float64 result arrays."""
    return _ROLLOUT_BYTES // (16 * max(candidates, 1) * d)


def checked_steps(value: object, field: str, limit: int | None = None) -> int:
    """Reject lossy integer conversions before allocating or advancing a cursor."""
    if isinstance(value, (bool, np.bool_, np.timedelta64)) or not isinstance(
        value, (int, np.integer)
    ):
        raise ValueError(f"{field} must be a non-negative integer")
    k = value.__index__()
    if k < 0:
        raise ValueError(f"{field} must be a non-negative integer")
    if limit is not None and k > limit:
        raise ValueError(f"{field} outside supported step range")
    return k


def checked_knots(*, times: Iterable[float], d: int) -> list[tuple[float, float]]:
    """Bound query count independently of horizon and retain integer keys."""
    limit = _row_limit(d=d)
    sized = isinstance(times, Sized)
    count = checked_length(value=times, field="times", limit=limit) if sized else limit
    result: list[tuple[float, float]] = []
    for raw in checked_items(value=times, field="times", count=count, exact=sized):
        t = checked_horizon(value=raw)
        key = int(raw) if isinstance(raw, (int, np.integer)) else t
        result.append((key, t))
    return result


def _crossing_query(*, level: object, direction: object) -> tuple[float, int]:
    """Validate a threshold and map its direction to the corresponding comparison sign."""
    threshold = checked_threshold(value=level, field="level")
    direction = checked_choice(value=direction, choices=("above", "below"), message="invalid query")
    return threshold, 1 if direction == "above" else -1


def _quad_form(precision: FloatArray, features: FloatArray) -> float:
    """Quadratic leverage ``features^T @ precision @ features`` skipping exact zeros.

    Preserves exact bit-parity with Numba and across ``resize_state`` auto-grow.
    """
    px = matvec_rows(precision=precision, features=features)
    total = 0.0
    for i in range(len(features)):
        fi = float(features[i])
        if fi != 0.0:
            total += fi * float(px[i])
    return total


def _control_onset(
    precision: FloatArray, weights: FloatArray, delta: FloatArray, p0: float, novelty_floor: float
) -> tuple[bool, bool]:
    """Return whether to raise the rate cap and whether trained and dormant inputs mix.

    A never-excited level has zero weight and no cross-covariance. Its variance grows
    through forgetting alone. When it switches alongside learned controls, keep its
    full contribution to disturbance tolerance, but require the learned part to justify
    raising the rate cap for the whole transition. This prevents a coincident state jump
    from being learned as the dormant control's gain. Consumes the scratch delta.
    """
    dormant = trained = False
    for col in range(len(delta)):
        if delta[col] != 0.0:
            if weights[col] == 0.0 and np.count_nonzero(precision[col]) == 1:
                delta[col] = 0.0
                dormant = True
            else:
                trained = True
    if not (dormant and trained):
        return True, False
    return _quad_form(precision=precision, features=delta) / p0 > novelty_floor, True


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
    q = _quad_form(precision=precision, features=phi_ctrl)
    if q <= 0.0:
        return 0.0
    return q / (p0 * n2) - EPI_NOVELTY_FLOOR


def _active_ctrl_novelty(
    precision: FloatArray,
    avg_phi: FloatArray,
    roles: UInt8Array,
    rj: int,
    j: int,
    d: int,
    nf_r: int,
    input_mask: BoolArray | None = None,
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
        if (
            int(roles[k]) == ROLE_CONTROL
            and can_drive(src_role=ROLE_CONTROL, dst_role=rj)
            and _edge_allowed(input_mask=input_mask, j=j, k=k)
        ):
            phi[1 + k] = float(avg_phi[1 + k])
            phi[1 + d + k] = float(avg_phi[1 + d + k])
    n2 = 0.0
    for kk in range(1, 1 + 2 * d):
        fk = float(phi[kk])
        n2 += fk * fk
    if n2 <= 0.0:
        return 0.0
    px = matvec_rows(precision=precision, features=phi)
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
    return lev / (p0 * n2) - EPI_NOVELTY_FLOOR


def _inactive_binary_ctrl_novelty(
    precision: FloatArray,
    avg_phi: FloatArray,
    binary: BoolArray,
    roles: UInt8Array,
    obs_mean: FloatArray,
    first: FloatArray,
    scale: FloatArray,
    feat_scale: FloatArray,
    asinh_knee: FloatArray,
    rj: int,
    j: int,
    d: int,
    nf_r: int,
    input_mask: BoolArray | None = None,
) -> float:
    """Novelty excess when one or more binary controls drop to an under-visited ``0`` state.

    Complements :func:`_active_ctrl_novelty`, which sees zero control features whenever a
    binary control sits at ``0``. Evaluates the posterior leverage drop
    ``phi_bar' P phi_bar - (phi_bar + e_flip)' P (phi_bar + e_flip)`` at the slow historical
    nominal operating point ``phi_bar`` (built from ``obs_mean``, hence invariant to current
    state disturbances) when flipping currently-inactive binary controls toward ``1`` lowers
    posterior variance. Positive only while the ``0`` state is under-visited relative to ``1``,
    and decays automatically as RLS learns the ``0`` operating point.
    """
    p0 = float(precision[1 + j, 1 + j])
    if not (p0 > 1e-12):
        return 0.0
    any_low = False
    for k in range(d):
        if (
            binary[k]
            and int(roles[k]) == ROLE_CONTROL
            and can_drive(src_role=ROLE_CONTROL, dst_role=rj)
            and _edge_allowed(input_mask=input_mask, j=j, k=k)
            and (float(avg_phi[1 + k]) < 0.5 or float(avg_phi[1 + d + k]) < 0.5)
        ):
            any_low = True
            break
    if not any_low:
        return 0.0
    phi_bar = np.zeros(nf_r, dtype=np.float64)
    phi_bar[0] = 1.0
    fi_j = float(first[j])
    sc_j = float(scale[j])
    fs_j = float(feat_scale[j])
    ps_j = fs_j if rj == ROLE_EXOGENOUS else sc_j
    knee_j = float(asinh_knee[j])
    om_j = float(obs_mean[j])
    ref_j = om_j if np.isfinite(om_j) else fi_j
    for k in range(d):
        rk = int(roles[k])
        if (
            k == j
            or not can_drive(src_role=rk, dst_role=rj)
            or not _edge_allowed(input_mask=input_mask, j=j, k=k)
        ):
            continue
        if rk == ROLE_CONTROL:
            phi_bar[1 + k] = float(avg_phi[1 + k])
            phi_bar[1 + d + k] = float(avg_phi[1 + d + k])
        elif (
            not binary[k]
            and np.isfinite(obs_mean[k])
            and np.isfinite(first[k])
            and scale[k] > 0.0
        ):
            om_k = float(obs_mean[k])
            fi_k = float(first[k])
            fs_k = float(feat_scale[k])
            ps_k = fs_k if rk == ROLE_EXOGENOUS else float(scale[k])
            if abs(fi_k - fi_j) <= 10.0 * ps_j and ps_k <= 5.0 * ps_j and ps_j <= 5.0 * ps_k:
                phi_bar[1 + k] = (
                    math.asinh(normalized_delta(value=om_k, reference=ref_j, scale=ps_j)) / 3.0
                )
            else:
                knee_k = float(asinh_knee[k])
                u_k = normalized_delta(value=om_k, reference=fi_k, scale=fs_k)
                phi_bar[1 + k] = (knee_k / 3.0) * math.asinh(u_k / knee_k)
    if np.isfinite(om_j) and np.isfinite(fi_j) and sc_j > 0.0:
        phi_bar[nf_r - 1] = (knee_j / 3.0) * math.asinh(
            normalized_delta(value=om_j, reference=fi_j, scale=fs_j) / knee_j
        )
    p_bar = matvec_rows(precision=precision, features=phi_bar)
    e_flip = np.zeros(nf_r, dtype=np.float64)
    n2 = 0.0
    best_single = 0.0
    for k in range(d):
        if (
            binary[k]
            and int(roles[k]) == ROLE_CONTROL
            and can_drive(src_role=ROLE_CONTROL, dst_role=rj)
            and _edge_allowed(input_mask=input_mask, j=j, k=k)
        ):
            du_lvl = 1.0 - float(avg_phi[1 + k])
            du_lag = 1.0 - float(avg_phi[1 + d + k])
            if du_lvl > 0.5 or du_lag > 0.5:
                grad = du_lvl * float(p_bar[1 + k]) + du_lag * float(p_bar[1 + d + k])
                p_kk = float(precision[1 + k, 1 + k])
                q_k = (
                    du_lvl * du_lvl * p_kk
                    + 2.0 * du_lvl * du_lag * float(precision[1 + k, 1 + d + k])
                    + du_lag * du_lag * float(precision[1 + d + k, 1 + d + k])
                )
                drop_k = -2.0 * grad - q_k
                if drop_k > 0.0 or (grad < -1e-12 and 0.35 * p0 < p_kk < 0.999 * p0):
                    nk2 = du_lvl * du_lvl + du_lag * du_lag
                    if drop_k > 0.0:
                        cand_k = drop_k / (p0 * nk2)
                        if cand_k > best_single:
                            best_single = cand_k
                    e_flip[1 + k] = du_lvl
                    e_flip[1 + d + k] = du_lag
                    n2 += nk2
    if n2 <= 0.0:
        return 0.0
    p_flip = matvec_rows(precision=precision, features=e_flip)
    cross = 0.0
    quad = 0.0
    for a in range(nf_r):
        ea = float(e_flip[a])
        if ea != 0.0:
            cross += ea * float(p_bar[a])
            quad += ea * float(p_flip[a])
    drop = -2.0 * cross - quad
    denom = n2 if n2 < 2.0 else 2.0
    comb = (drop / (p0 * denom)) if drop > 0.0 else 0.0
    best = comb if comb > best_single else best_single
    if best <= 0.0:
        return 0.0
    return best - EPI_NOVELTY_FLOOR


def control_novelty(
    *,
    precision: FloatArray,
    avg_phi: FloatArray,
    binary: BoolArray,
    roles: UInt8Array,
    obs_mean: FloatArray,
    first: FloatArray,
    scale: FloatArray,
    feat_scale: FloatArray,
    asinh_knee: FloatArray,
    rj: int,
    j: int,
    d: int,
    nf_r: int,
    input_mask: BoolArray | None = None,
) -> float:
    """Combined active and inactive-binary control novelty excess at ``avg_phi``."""
    r_u = _active_ctrl_novelty(
        precision=precision,
        avg_phi=avg_phi,
        roles=roles,
        rj=rj,
        j=j,
        d=d,
        nf_r=nf_r,
        input_mask=input_mask,
    )
    r_u_off = _inactive_binary_ctrl_novelty(
        precision=precision,
        avg_phi=avg_phi,
        binary=binary,
        roles=roles,
        obs_mean=obs_mean,
        first=first,
        scale=scale,
        feat_scale=feat_scale,
        asinh_knee=asinh_knee,
        rj=rj,
        j=j,
        d=d,
        nf_r=nf_r,
        input_mask=input_mask,
    )
    return r_u if r_u >= r_u_off else r_u_off


def _checked_hold(*, value: object, binary: bool) -> float:
    """Apply the same domain to scalar, sequence and callable rollout inputs."""
    result = checked_real(value=value, field="hold")
    if not math.isfinite(result):
        raise ValueError("hold values must be finite")
    if binary and result not in (0.0, 1.0):
        raise ValueError("hold values must be 0/1 on binary channels")
    return result


def _parse_hold(
    hold: Mapping[str, HoldValue] | None,
    registry: Mapping[str, int],
    binary: BoolArray,
) -> tuple[
    BoolArray,
    FloatArray,
    IntArray,
    dict[int, Callable[[int], int | float]],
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
        require_mapping(value=hold, field="hold")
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
                count = checked_length(
                    value=raw_val, field="hold sequence", limit=_row_limit(d=d) - 1
                )
                if not count:
                    raise ValueError("hold sequence must be non-empty")
                vals = np.empty(count, dtype=np.float64)
                items = checked_items(value=raw_val, field="hold sequence", count=count)
                for idx, item in enumerate(items):
                    vals[idx] = _checked_hold(value=item, binary=bool(binary[j]))
                seq_map[j] = vals
                hold_lens[j] = count
                max_seq_len = max(max_seq_len, count)
            else:
                fv = _checked_hold(value=raw_val, binary=bool(binary[j]))
                seq_map[j] = np.array([fv], dtype=np.float64)
                hold_lens[j] = 1

    hold_seq = np.full((max_seq_len, d), np.nan, dtype=np.float64)
    for j, arr in seq_map.items():
        hold_seq[: len(arr), j] = arr
    eff_max_seq = max_seq_len if len(seq_map) > 0 else 0
    return hold_mask, hold_seq, hold_lens, callables, eff_max_seq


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
    cold: BoolArray
    real_ctrl: BoolArray
    real_nonctrl: BoolArray
    safe_scale: FloatArray
    safe_first: FloatArray
    ctrl_scale: FloatArray
    eq_scale: FloatArray
    asinh_knee: FloatArray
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


# Normalized changes, damped responses and uncertainty terms can round to
# zero. Keep that policy inside the arithmetic kernels, away from holds,
# freshness checks and other callbacks that run under the caller's settings.
@np.errstate(under="ignore")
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
    input_mask: BoolArray | None = None,
) -> _NumpyRolloutWorkspace:
    """Set up D slots in O(D²) time and workspace without simulating any steps."""
    d = len(binary)
    nf_r = 2 * d + 2
    own_pos = nf_r - 1

    sim_xhat = np.empty(d, dtype=np.float64)
    for j in range(d):
        sim_xhat[j] = float(s.xhat[j]) if np.isfinite(s.xhat[j]) else float(last[j])
    sim_ring = s.ring.copy()
    sim_stamps = s.ring_stamps.copy()

    is_ctrl = roles == ROLE_CONTROL
    real_valid = (~binary) & np.isfinite(first) & (scale > 0.0)
    real_nonctrl = real_valid & (~is_ctrl)
    drive_mask = np.zeros((d, d), dtype=bool)
    for j in range(d):
        rj = int(roles[j])
        for k in range(d):
            if (
                k != j
                and can_drive(src_role=int(roles[k]), dst_role=rj)
                and _edge_allowed(input_mask=input_mask, j=j, k=k)
            ):
                drive_mask[j, k] = True

    lo_b = np.zeros(d, dtype=np.float64)
    hi_b = np.zeros(d, dtype=np.float64)
    rate_cap_n = np.full(d, MAX_RATE_SCALE, dtype=np.float64)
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
        rng_j = min(F64_MAX, float(high[j]) - float(low[j])) if has_lohi else 0.0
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
        ctrl_cap_n *= CTRL_CAP_GAIN
        ep_j = max_ctrl_gain
        sp2 = 2.0 * float(s.step_speed[j]) * sc_j
        if sp2 > ep_j:
            ep_j = sp2
        spn = 0.01 * span_j
        if spn > ep_j:
            ep_j = spn
        epi_prior_phys[j] = min(F64_MAX, ep_j)
        epi_p0[j] = float(s.rate_precision[j, 1 + j, 1 + j])
        max_span_cap = max(MAX_RATE_SCALE, 0.5 * (span_j / sc_j))
        rc = max(MAX_RATE_SCALE, 3.5 * float(s.step_speed[j]), ctrl_cap_n)
        rate_cap_n[j] = min(rc, max_span_cap, MAX_RATE_CAP)

        lo_mult = 1.0
        hi_mult = 1.0
        if (
            has_lohi
            and rng_j > 0.0
            and int(s.rate_labels[j]) >= WARM_LABELS
            and np.isfinite(s.obs_mean[j])
        ):
            pos = max(0.0, min(1.0, (float(s.obs_mean[j]) - float(low[j])) / rng_j))
            lo_mult = max(MIN_BOUND_MULT, min(1.0, (pos - POS_LO_TIGHT) / POS_BLEND_SPAN))
            hi_mult = max(MIN_BOUND_MULT, min(1.0, (POS_HI_TIGHT - pos) / POS_BLEND_SPAN))
        lo_b[j] = (
            (float(low[j]) - 4.0 * sc_j * lo_mult) if np.isfinite(low[j]) else (xh_j - 4.0 * sc_j)
        )
        hi_b[j] = (
            (float(high[j]) + 4.0 * sc_j * hi_mult) if np.isfinite(high[j]) else (xh_j + 4.0 * sc_j)
        )
        lo_b[j] = max(-F64_MAX, lo_b[j])
        hi_b[j] = min(F64_MAX, hi_b[j])

        # A future hold cannot supply the calibration of a live equilibrium peer.
        n_other_real_j = 0
        for k in range(d):
            if drive_mask[j, k] and real_nonctrl[k] and np.isfinite(sim_xhat[k]):
                n_other_real_j += 1

        has_rate_arr[j] = int(s.rate_labels[j]) >= WARM_LABELS
        has_eq_j = int(s.eq_labels[j]) >= WARM_LABELS and n_other_real_j >= 1
        has_eq_arr[j] = has_eq_j

        if (
            include_disturbance
            and rj == ROLE_STATE
            and float(s.dist_prob[j]) >= DIST_ROLLOUT_MIN_PROB
        ):
            dist_drift_arr[j] = float(s.dist_prob[j]) * float(s.dist_drift[j])

        base_sig = max(DIST_SCALE_SPEED_FRACTION * float(s.step_speed[j]), DIST_SCALE_FLOOR)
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
            speed_ratio = max(1.0, step_frac / REF_STEP_FRAC)
            cadence_pull = EQ_PULL * speed_ratio * eq_skill
            high_skill = max(0.0, (eq_skill - SKILL_BOOST_LO) / (1.0 - SKILL_BOOST_LO))
            skill_pull = EQ_PULL * eq_skill + 0.22 * high_skill * high_skill
            eq_pull = min(EQ_PULL_MAX, max(cadence_pull, skill_pull))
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
            unactuated = 1.0 - ctrl_frac / ACT_GUARD
            if unactuated > 0.0 and eq_skill > 0.55:
                if unactuated > 1.0:
                    unactuated = 1.0
                eq_hi = min(1.0, (eq_skill - 0.55) / 0.35)
                eq_adv = 0.0
                if int(s.shadow_count[j]) >= SHADOW_WARM and float(s.shadow_err[j]) > 1e-9:
                    eq_mae_phys = 3.0 * sc_j * float(s.eq_err[j])
                    adv = 1.0 - eq_mae_phys / float(s.shadow_err[j])
                    if adv > 0.0:
                        eq_adv = min(1.0, adv)
                static_pull = min(
                    STATIC_PULL_MAX,
                    unactuated * (0.90 * eq_hi * eq_hi + 0.35 * eq_adv * eq_skill),
                )
                if static_pull > eq_pull:
                    eq_pull = static_pull
            eq_pull_arr[j] = eq_pull

        trust_arr[j] = _compute_trust(
            s=s,
            j=j,
            rj=rj,
            d=d,
            eff_roles=roles,
            sc_j=sc_j,
            span_j=span_j,
            has_rate=bool(has_rate_arr[j]),
            has_eq=has_eq_j,
            input_mask=input_mask,
        )

    is_exo = roles == ROLE_EXOGENOUS
    real_ctrl = real_valid & is_ctrl
    safe_scale = np.where(real_valid, scale, 1.0)
    safe_first = np.where(real_valid, first, 0.0)
    has_lohi_all = np.isfinite(low) & np.isfinite(high)
    # Spans and caps are stored in physical units. Bound them before using them
    # as denominators or limits. Oversized compatibility tolerances compare as +inf.
    with np.errstate(over="ignore"):
        rng_all = np.where(has_lohi_all, np.minimum(high - low, F64_MAX), 0.0)
        dev_hi_all = np.where(
            has_lohi_all & real_valid, np.minimum(np.abs(high - safe_first), F64_MAX), 0.0
        )
        dev_lo_all = np.where(
            has_lohi_all & real_valid, np.minimum(np.abs(safe_first - low), F64_MAX), 0.0
        )
        max_dev_all = np.maximum(dev_hi_all, dev_lo_all)
    with np.errstate(over="ignore", divide="ignore"):
        dev_ratio = np.where(real_nonctrl & (~is_exo), max_dev_all / safe_scale, 0.0)
        state_mult = np.where(
            dev_ratio > 10.5,
            np.minimum(dev_ratio / 6.0, 1.0 + (dev_ratio - 10.5) / 3.0),
            1.0,
        )
        asinh_knee = np.where(
            dev_ratio > 10.5,
            np.minimum(3.0, 2.0 * state_mult - 1.0),
            1.0,
        )
    ctrl_scale = np.where(
        real_ctrl,
        np.maximum(safe_scale, rng_all),
        np.where(
            real_valid & is_exo,
            np.maximum(safe_scale, rng_all / 3.0),
            np.where(real_valid, safe_scale * state_mult, safe_scale),
        ),
    )
    eq_scale = np.where(real_valid & is_exo, ctrl_scale, safe_scale)
    active = (
        (~binary) & (~is_ctrl) & (~hold_mask) & np.isfinite(sim_xhat) & (has_rate_arr | has_eq_arr)
    )
    do_rate = active & has_rate_arr
    eq_step_pull = trust_arr * eq_pull_arr
    do_eq = active & has_eq_arr & (eq_step_pull > 0.0)
    with np.errstate(over="ignore"):
        rate_cap_phys = np.minimum(rate_cap_n * safe_scale, F64_MAX)
        pair_compat = (
            drive_mask
            & real_nonctrl[:, None]
            & real_nonctrl[None, :]
            & (np.abs(safe_first[None, :] - safe_first[:, None]) <= 10.0 * eq_scale[:, None])
            & (eq_scale[None, :] <= 5.0 * eq_scale[:, None])
            & (eq_scale[:, None] <= 5.0 * eq_scale[None, :])
        )

    rw_0 = s.rate_weights[:, 0].copy()
    rw_1 = np.where(drive_mask, s.rate_weights[:, 1 : 1 + d], 0.0)
    rw_2 = np.where(drive_mask, s.rate_weights[:, 1 + d : 1 + 2 * d], 0.0)
    rw_own = np.minimum(s.rate_weights[:, own_pos], -MIN_DAMP)

    epi_damp = np.clip(a=np.abs(rw_own), a_min=MIN_DAMP, a_max=MAX_EPI_DAMP)
    with np.errstate(over="ignore"):
        span = hi_b - lo_b
        epi_cap = np.maximum(np.where(np.isinf(span), 0.5 * hi_b - 0.5 * lo_b, 0.5 * span), 0.0)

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
        cold=~np.isfinite(last),
        real_ctrl=real_ctrl,
        real_nonctrl=real_nonctrl,
        safe_scale=safe_scale,
        safe_first=safe_first,
        ctrl_scale=ctrl_scale,
        eq_scale=eq_scale,
        asinh_knee=asinh_knee,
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
        cold=ws.cold,
        real_ctrl=ws.real_ctrl,
        real_nonctrl=ws.real_nonctrl,
        safe_scale=ws.safe_scale,
        safe_first=ws.safe_first,
        ctrl_scale=ws.ctrl_scale,
        eq_scale=ws.eq_scale,
        asinh_knee=ws.asinh_knee,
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
        q_j = _quad_form(precision=ws.rate_precision[j], features=phi_buf)
        if q_j < 0.0:
            q_j = 0.0
        epi_obs = float(ws.epi_sig_phys[j]) * math.sqrt(q_j)
        p0_j = float(ws.epi_p0[j])
        if has_ctrl_feat and p0_j > 1e-12:
            r_u = _ctrl_novelty_excess(
                precision=ws.rate_precision[j], phi_ctrl=phi_ctrl, p0=p0_j, d=d
            )
            if r_u > 0.0:
                epi_u = float(ws.epi_prior_phys[j]) * math.sqrt(r_u)
                epi_step = safe_hypot(a=epi_obs, b=epi_u)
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


def _normalized_changes(values: FloatArray, reference: FloatArray, scale: FloatArray) -> FloatArray:
    """Vector form of normalized_delta, including broadcast candidate and peer axes."""
    with np.errstate(over="ignore"):
        delta = values - reference
        result = delta / scale
        if np.any(np.isinf(result)):
            result = np.where(np.isinf(delta), values / scale - reference / scale, result)
            np.clip(result, -F64_MAX, F64_MAX, out=result)
    return result


@np.errstate(under="ignore")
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
        elif not ws.binary[j] and ws.cold[j]:
            sim_xhat[j] = np.nan

    max_rel_delta = 0.0
    if ws.any_active:
        prev_xhat = sim_xhat.copy()
        finite_x = np.isfinite(sim_xhat)
        x_clean = np.where(finite_x, sim_xhat, 0.0)
        valid_rv = ws.real_valid & finite_x
        valid_nc = ws.real_nonctrl & finite_x
        valid_rc = ws.real_ctrl & finite_x
        levels = _normalized_changes(values=x_clean, reference=ws.safe_first, scale=ws.ctrl_scale)
        u = np.where(valid_nc, levels, 0.0)
        z_std = np.where(valid_nc, (ws.asinh_knee / 3.0) * np.arcsinh(u / ws.asinh_knee), 0.0)
        z_ctrl = np.where(
            valid_rc,
            3.0 * np.arcsinh(np.where(valid_rc, levels / 3.0, 0.0)),
            0.0,
        )
        z_all = np.where(ws.is_ctrl, z_ctrl, z_std)
        u_eq = _normalized_changes(values=x_clean, reference=ws.safe_first, scale=ws.eq_scale)
        ze_all = np.where(valid_nc, np.clip(u_eq / 3.0, -EQ_LIN_CAP, EQ_LIN_CAP), 0.0)

        prev_t = sim_t - VEL_LAG
        prev_slot = prev_t % RING_SPAN
        if prev_t >= 0 and int(ws.sim_stamps[prev_slot]) == prev_t:
            prev_row = ws.sim_ring[prev_slot]
            p_ok = valid_rv & np.isfinite(prev_row)
            p_clean = np.where(p_ok, prev_row, 0.0)
            dz_all = np.where(
                p_ok,
                np.arcsinh(
                    _normalized_changes(values=x_clean, reference=p_clean, scale=ws.ctrl_scale)
                ),
                0.0,
            )
        else:
            dz_all = ws.zero_d

        if ws.has_bin:
            ws.blag_all[:] = 0.0
            for bi in ws.bin_idx:
                bsum = 0.0
                bcnt = 0
                for lag_b in range(BIN_LAG_LO, BIN_LAG_HI + 1):
                    at = sim_t - lag_b
                    if at >= 0:
                        sl = at % RING_SPAN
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
                pair_ok,
                _normalized_changes(
                    values=x_clean[None, :],
                    reference=x_clean[:, None],
                    scale=ws.eq_scale[:, None],
                ),
                0.0,
            )
            phi1 = np.where(
                pair_ok,
                np.arcsinh(pair_diff) / 3.0,
                base_col1[None, :],
            )

        rate_acc = _rate_acc_ordered(
            rw_0=ws.rw_0,
            rw_1=ws.rw_1,
            rw_2=ws.rw_2,
            rw_own=ws.rw_own,
            level=base_col1,
            phi1=phi1,
            lag=base_col2,
            z_all=z_all,
            finite_x=finite_x,
        )
        rate = np.where(
            ws.do_rate,
            np.clip(rate_acc * ws.safe_scale, -ws.rate_cap_phys, ws.rate_cap_phys),
            0.0,
        )
        nx = x_clean + ws.trust_arr * rate + ws.dist_drift_arr

        if ws.any_eq:
            se = np.clip(
                _eq_acc_ordered(
                    eq_w_0=ws.eq_w_0, eq_w_feat=ws.eq_w_feat, ze_all=ze_all, finite_x=finite_x
                ),
                -EQ_LIN_CAP,
                EQ_LIN_CAP,
            )
            z_eq = np.clip(ws.safe_first + ws.safe_scale * (se * 3.0), ws.lo_b, ws.hi_b)
            nx = np.where(ws.do_eq, nx + ws.eq_step_pull * (z_eq - nx), nx)

        nx = np.clip(nx, ws.lo_b, ws.hi_b)

        # Control-conditioned epistemic std propagation via RLS inverse Gram leverage
        if compute_epi:
            _propagate_epi_numpy(
                ws=ws,
                phi1=phi1,
                base_col1=base_col1,
                base_col2=base_col2,
                finite_x=finite_x,
                z_all=z_all,
            )

        sim_xhat[:] = np.where(ws.active, nx, sim_xhat)
        rel_deltas = np.where(
            ws.active,
            np.abs(
                _normalized_changes(
                    values=sim_xhat,
                    reference=prev_xhat,
                    scale=np.maximum(ws.safe_scale, RELATIVE_SCALE_FLOOR),
                )
            ),
            0.0,
        )
        max_rel_delta = float(np.max(rel_deltas))

    sl_w = sim_t % RING_SPAN
    ws.sim_ring[sl_w] = sim_xhat
    ws.sim_stamps[sl_w] = sim_t
    ws.cur_k = step_k
    return max_rel_delta


def _clone_ws_numba(
    ws: RolloutWorkspace,
    roles: UInt8Array,
    binary: BoolArray,
    cur_k: int,
    new_hold_mask: BoolArray | None,
) -> RolloutWorkspace:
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


@dataclass(frozen=True, slots=True)
class _ShadowCurve:
    """One real channel's shadow calibration, shared by the cursor and planner."""

    times: tuple[float, ...]
    errors: tuple[float, ...]
    limit: float
    tau: float

    def at(self, *, hf: float) -> float:
        """Interpolate calibrated ages, then approach the dispersion exponentially."""
        for i in range(1, len(self.times)):
            if hf <= self.times[i]:
                return segment_value(
                    x=hf,
                    x0=self.times[i - 1],
                    x1=self.times[i],
                    y0=self.errors[i - 1],
                    y1=self.errors[i],
                )
        return exponential_tail(
            start=self.errors[-1], limit=self.limit, elapsed=hf - self.times[-1], tau=self.tau
        )


class Rollout:
    """Lazy, demand-driven, read-only counterfactual rollout cursor.

    :meth:`echo.CoupledForecaster.rollout` runs zero simulation steps at
    construction. With slot capacity ``D`` and longest held sequence ``L``,
    setup costs ``O(D² + D*L)``. Each cursor caches simulated values, hold
    masks and epistemic errors, up to 128 MiB of history including tick zero.
    :attr:`max_steps` gives the largest supported integer tick. An unsupported
    horizon or oversized schedule raises ``ValueError`` before advancing.

    A cursor owns its history. :meth:`fork` copies the simulated prefix.
    Value queries skip epistemic work until requested. Deferred propagation
    uses the recorded inputs, including binary channels, without calling
    hold functions again. Callbacks are borrowed and must be pure. Returned
    mappings, lists and batch arrays belong to the caller.

    Serialize access to a cursor and its source model. An observation or
    registry change makes queries and forks raise ``RuntimeError``. Registering
    an identical channel leaves cursors valid. Each tick is one uniform sample interval.
    See the Python API contract in README.md for ownership and failure semantics.

    Modelling assumptions:

    - **Disturbance persistence.** With ``include_disturbance=True``, each
      state channel whose disturbance posterior ``p`` is at least
      ``DIST_ROLLOUT_MIN_PROB`` gets the current expected drift ``p * drift``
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
        "_held",
        "_row_limit",
    )

    @telemetry.measured(operation="rollout.init")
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
        error_fn: Callable[[float], Mapping[str, ForecastError | None]],
        include_disturbance: bool = True,
        input_mask: BoolArray | None = None,
    ) -> None:
        backend = backend_name(value=backend)
        self._include_disturbance = checked_bool(
            value=include_disturbance, field="include_disturbance"
        )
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
        self._row_limit = _row_limit(d=d)
        self._backend = backend

        hold_mask, hold_seq, hold_lens, callables, max_seq_len = _parse_hold(
            hold=hold, registry=self._registry, binary=binary
        )
        self._hold_mask = hold_mask
        self._hold_seq = hold_seq
        self._hold_lens = hold_lens
        self._callables = callables
        self._has_callable = len(callables) > 0
        self._max_seq_len = max_seq_len
        self._hold_start_k = 0

        self._ws_np: _NumpyRolloutWorkspace | None = None
        self._ws_nb: RolloutWorkspace | None = None
        if backend == "numba":
            from echo import _fast
        else:
            _fast = None
        if _fast is not None and _fast.available():
            self._ws_nb = _fast.fusion_rollout_init(
                fusion=fusion,
                t_now=t_now,
                binary=binary,
                roles=roles,
                last=last,
                first=first,
                scale=scale,
                low=low,
                high=high,
                hold_mask=hold_mask,
                include_disturbance=self._include_disturbance,
                input_mask=input_mask,
            )
            init_xhat = self._ws_nb[0]
        else:
            self._ws_np = _init_rollout_numpy(
                s=fusion,
                t_now=t_now,
                binary=binary,
                last=last,
                first=first,
                scale=scale,
                low=low,
                high=high,
                hold_mask=hold_mask,
                roles=roles,
                include_disturbance=self._include_disturbance,
                input_mask=input_mask,
            )
            init_xhat = self._ws_np.sim_xhat

        init_cap = min(_INITIAL_HISTORY_ROWS, self._row_limit)
        self._held = np.empty((init_cap, d), dtype=np.bool_)
        # Holds start at step one. The origin retains its measured or estimated uncertainty.
        self._held[0] = False
        cache = np.full((init_cap, d), np.nan, dtype=np.float64)
        epi_cache = np.zeros((init_cap, d), dtype=np.float64)
        for j in range(d):
            if binary[j]:
                cache[0, j] = np.nan
            elif np.isfinite(init_xhat[j]):
                cache[0, j] = float(init_xhat[j])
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
        self._epi_ws_nb: RolloutWorkspace | None = None
        if not self._has_callable:
            if self._ws_nb is not None:
                self._epi_lazy = True
                self._epi_ws_nb = _clone_ws_numba(
                    ws=self._ws_nb, roles=roles, binary=binary, cur_k=0, new_hold_mask=None
                )
            elif self._ws_np is not None:
                self._epi_lazy = True
                self._epi_ws = _clone_ws_numpy(ws=self._ws_np, new_hold_mask=None)

    def _materialize_epi(self) -> None:
        """Replay each constant-mask interval from this cursor's own snapshot."""
        if not self._epi_lazy or self._epi_k == self._cur_k:
            return
        start = self._epi_k + 1
        end = self._cur_k + 1
        held = self._held[start:end]
        switches = np.flatnonzero(np.any(held[1:] != held[:-1], axis=1))
        # Zero lengths select per-row holds. The cached raw values include all
        # binary drivers, so a fork needs neither its parent nor old callbacks.
        lengths = np.zeros(self._d, dtype=np.int64)
        first = start
        for segment in range(len(switches) + 1):
            stop = end if segment == len(switches) else first + int(switches[segment]) + 1
            mask = self._held[start]
            values = self._cache[start:stop]
            epi = self._epi_cache[start:stop]
            if self._epi_ws_nb is not None:
                from echo import _fast

                self._epi_ws_nb = _clone_ws_numba(
                    ws=self._epi_ws_nb,
                    roles=self._roles,
                    binary=self._binary,
                    cur_k=start - 1,
                    new_hold_mask=mask,
                )
                _fast.fusion_rollout_advance(
                    ws=self._epi_ws_nb,
                    hold_mask=mask,
                    hold_seq=values,
                    hold_lens=lengths,
                    n_steps=stop - start,
                    out_buf=np.empty_like(values),
                    out_epi=epi,
                    compute_epistemic=True,
                )
            else:
                assert self._epi_ws is not None
                self._epi_ws = _clone_ws_numpy(ws=self._epi_ws, new_hold_mask=mask)
                for i in range(stop - start):
                    _rollout_step_numpy(
                        ws=self._epi_ws,
                        hold_mask=mask,
                        hold_seq=values,
                        hold_lens=lengths,
                        rel_idx=i,
                    )
                    epi[i] = self._epi_ws.epi_std
            self._epi_k = stop - 1
            start = stop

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
        if not checked_bool(value=self._fresh_check(), field="fresh_check result"):
            raise RuntimeError("rollout cursor is stale")

    @property
    def steps_simulated(self) -> int:
        """Number of 1-minute rollout steps simulated so far (read-only diagnostic)."""
        return self._cur_k

    @property
    def max_steps(self) -> int:
        """Largest query horizon for this cursor, floor(128 MiB / (17 * capacity)) − 1."""
        return self._row_limit - 1

    def _validate_time(self, t: float) -> float:
        hf = checked_horizon(value=t)
        if hf > self.max_steps:
            raise ValueError(f"unsupported horizon, rollout limit is {self.max_steps} steps")
        return hf

    @telemetry.measured(operation="rollout.fork")
    def fork(self, hold: Mapping[str, HoldValue] | None = None) -> Rollout:
        """Branch at the last simulated tick, preserving values and uncertainties.

        Copy time and space are ``O(D*(K+1+L))`` for capacity ``D``, prefix
        length ``K`` and replacement sequence length ``L``. Without a new
        hold the cursor shares the immutable schedule. A replacement hold
        applies from ``K+1`` onward. An empty mapping releases previous holds.
        A non-mapping hold other than ``None`` raises ``TypeError``.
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
        child._row_limit = self._row_limit
        child._backend = self._backend
        child._include_disturbance = self._include_disturbance

        new_hold_mask: BoolArray | None = None
        if hold is not None:
            hold_mask, hold_seq, hold_lens, callables, max_seq_len = _parse_hold(
                hold=hold, registry=self._registry, binary=self._binary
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
            child._hold_mask = self._hold_mask
            child._hold_seq = self._hold_seq
            child._hold_lens = self._hold_lens
            child._callables = self._callables
            child._has_callable = self._has_callable
            child._max_seq_len = self._max_seq_len
            child._hold_start_k = self._hold_start_k

        child._epi_lazy = self._epi_lazy
        child._epi_k = self._epi_k
        child._epi_ws = None
        child._epi_ws_nb = None
        if self._ws_nb is not None:
            child._ws_np = None
            child._ws_nb = _clone_ws_numba(
                ws=self._ws_nb,
                roles=self._roles,
                binary=self._binary,
                cur_k=self._cur_k,
                new_hold_mask=new_hold_mask,
            )
            if self._epi_ws_nb is not None:
                child._epi_ws_nb = _clone_ws_numba(
                    ws=self._epi_ws_nb,
                    roles=self._roles,
                    binary=self._binary,
                    cur_k=self._epi_k,
                    new_hold_mask=None,
                )
        else:
            assert self._ws_np is not None
            child._ws_nb = None
            child._ws_np = _clone_ws_numpy(ws=self._ws_np, new_hold_mask=new_hold_mask)
            if self._epi_ws is not None:
                child._epi_ws = _clone_ws_numpy(ws=self._epi_ws, new_hold_mask=None)

        needed = self._cur_k + 1
        child._cache = self._cache[:needed].copy()
        child._epi_cache = self._epi_cache[:needed].copy()
        child._held = self._held[:needed].copy()
        child._cur_k = self._cur_k
        return child

    @telemetry.measured(operation="rollout.clone")
    def clone(self, hold: Mapping[str, HoldValue] | None = None) -> Rollout:
        """Alias of :meth:`fork`."""
        return self.fork(hold)

    def _ensure_cache(self, needed_rows: int) -> None:
        if needed_rows > self._row_limit:
            raise ValueError(f"unsupported horizon, rollout limit is {self.max_steps} steps")
        cap = self._cache.shape[0]
        if needed_rows <= cap:
            return
        shape = (min(self._row_limit, max(needed_rows, 2 * cap)), self._d)
        grown = np.empty(shape, dtype=np.float64)
        grown_epi = np.zeros(shape, dtype=np.float64)
        grown_held = np.empty(shape, dtype=np.bool_)
        used = self._cur_k + 1
        grown[:used] = self._cache[:used]
        grown_epi[:used] = self._epi_cache[:used]
        grown_held[:used] = self._held[:used]
        self._cache = grown
        self._epi_cache = grown_epi
        self._held = grown_held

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
                    chunk_seq[i, j] = _checked_hold(value=fn(rel_step), binary=is_bin)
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
        self._ensure_cache(needed_rows=target_k + 1)
        start_k = self._cur_k + 1
        self._held[start_k : target_k + 1] = self._hold_mask
        out_slice = self._cache[start_k : target_k + 1]
        epi_slice = self._epi_cache[start_k : target_k + 1]

        if self._has_callable:
            seq_arg, lens_arg = self._eval_callable_chunk(start_k=start_k, n_steps=n_steps)
        else:
            seq_arg, lens_arg = self._hold_seq, self._hold_lens

        if self._ws_nb is not None:
            from echo import _fast

            _fast.fusion_rollout_advance(
                ws=self._ws_nb,
                hold_mask=self._hold_mask,
                hold_seq=seq_arg,
                hold_lens=lens_arg,
                n_steps=n_steps,
                out_buf=out_slice,
                out_epi=epi_slice,
                compute_epistemic=not self._epi_lazy,
            )
            self._cur_k = target_k
        else:
            assert self._ws_np is not None
            ws = self._ws_np
            eager_epi = not self._epi_lazy
            for i in range(n_steps):
                _rollout_step_numpy(
                    ws=ws,
                    hold_mask=self._hold_mask,
                    hold_seq=seq_arg,
                    hold_lens=lens_arg,
                    rel_idx=i,
                    compute_epi=eager_epi,
                )
                out_slice[i] = ws.sim_xhat
                if eager_epi:
                    epi_slice[i] = ws.epi_std
            self._cur_k = target_k

    @telemetry.measured(operation="rollout.at")
    def at(self, t: float) -> dict[str, float | None]:
        """Evaluate all channels at ``0 <= t <= max_steps``, advancing to ``ceil(t)``."""
        self._check_fresh()
        hf = self._validate_time(t=t)
        k_hi = math.ceil(hf)
        self._advance_to(target_k=k_hi)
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
                    out[name] = segment_value(x=hf, x0=k_lo, x1=k_hi, y0=v_lo, y1=v_hi)
                else:
                    out[name] = None
        return out

    @telemetry.measured(operation="rollout.sample")
    def sample(self, times: Sequence[float]) -> SampledPaths:
        """Sample in input order, advancing once after validating every horizon.

        Binary channels and entirely unsupported paths map to ``None``.
        An individual missing value within a supported path also maps to ``None``.
        """
        self._check_fresh()
        parsed = checked_knots(times=times, d=self._d)
        if parsed:
            self._advance_to(target_k=math.ceil(max(t for _, t in parsed)))
        out: SampledPaths = {}
        for name, j in self._registry.items():
            if self._binary[j]:
                out[name] = None
                continue
            if not np.isfinite(self._last[j]):
                available = (
                    any(
                        self._held[math.floor(t), j] or self._held[math.ceil(t), j]
                        for _, t in parsed
                    )
                    if parsed
                    else self._hold_mask[j]
                )
                if not available:
                    out[name] = None
                    continue
            pts: list[tuple[float, float | None]] = []
            for key_t, ft in parsed:
                k_lo = math.floor(ft)
                k_hi = math.ceil(ft)
                val = float(self._cache[k_lo, j])
                if k_lo != k_hi:
                    val = segment_value(
                        x=ft, x0=k_lo, x1=k_hi, y0=val, y1=float(self._cache[k_hi, j])
                    )
                pts.append((key_t, val if math.isfinite(val) else None))
            out[name] = pts
        return out

    @telemetry.measured(operation="rollout.time_to")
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
        interpolation and steady-state early exit. Return ``inf`` when no crossing
        is found. Search at most 100,000 steps by default, subject to
        :attr:`max_steps`. An explicit limit must fit the cursor budget.
        A finite initial value may meet the threshold at tick zero. Missing
        samples break the path. Later adjacent finite samples can still cross.
        Callable holds are evaluated in chunks. If one raises, its exception
        propagates and completed chunks stay cached; the failing chunk adds no
        simulated steps. An error at step 65 leaves 64 steps cached. After
        correcting the callback, a retry on this cursor scans that prefix and
        re-evaluates the failed chunk if further simulation is needed.
        """
        self._check_fresh()
        level, sign = _crossing_query(level=level, direction=direction)
        if name not in self._registry:
            raise KeyError(name)
        hard_limit = (
            min(_DEFAULT_HARD_MAX_STEPS, self.max_steps)
            if max_steps is None
            else checked_steps(value=max_steps, field="max_steps", limit=self.max_steps)
        )
        settle_eps = checked_real(value=settle_eps, field="settle_eps")
        if not math.isfinite(settle_eps) or settle_eps < 0.0:
            raise ValueError("settle_eps must be finite and non-negative")

        j = self._registry[name]
        if self._binary[j]:
            return float("inf")
        v0 = float(self._cache[0, j])
        if math.isfinite(v0) and sign * v0 >= sign * level:
            return 0.0

        # Scan cached integer ticks 1..cur_k first
        limit_cached = min(self._cur_k, hard_limit)
        for k in range(1, limit_cached + 1):
            prev_y = float(self._cache[k - 1, j])
            cur_y = float(self._cache[k, j])
            if brackets_level(start=prev_y, end=cur_y, level=level, sign=sign):
                return crossing_time(
                    level=level, start=prev_y, end=cur_y, t0=float(k - 1), t1=float(k)
                )

        if self._cur_k >= hard_limit or (not np.isfinite(self._last[j]) and not self._hold_mask[j]):
            return float("inf")

        # Reset steady-state streak at the start of each time_to query
        scan_level = float(level)
        if self._ws_nb is not None:
            self._ws_nb[3][1] = 0
            # The compiled scan compares float64 samples. Round a nonrepresentable
            # integer threshold toward the first float that actually meets it.
            if sign * scan_level < sign * level:
                scan_level = math.nextafter(scan_level, sign * math.inf)
        else:
            assert self._ws_np is not None
            self._ws_np.settle_streak = 0

        can_settle = not self._has_callable
        settle_after = self._hold_start_k + max(BIN_LAG_HI, self._max_seq_len)

        chunk = 64
        while self._cur_k < hard_limit:
            rem = hard_limit - self._cur_k
            step_n = chunk if chunk < rem else rem
            self._ensure_cache(needed_rows=self._cur_k + step_n + 1)
            start_k = self._cur_k + 1
            self._held[start_k : start_k + step_n] = self._hold_mask
            out_slice = self._cache[start_k : start_k + step_n]
            epi_slice = self._epi_cache[start_k : start_k + step_n]

            if self._has_callable:
                seq_arg, lens_arg = self._eval_callable_chunk(start_k=start_k, n_steps=step_n)
            else:
                seq_arg, lens_arg = self._hold_seq, self._hold_lens

            if self._ws_nb is not None:
                from echo import _fast

                status, _, done = _fast.fusion_rollout_time_to(
                    ws=self._ws_nb,
                    hold_mask=self._hold_mask,
                    hold_seq=seq_arg,
                    hold_lens=lens_arg,
                    target_j=j,
                    level=scan_level,
                    sign=float(sign),
                    max_steps=step_n,
                    settle_eps=float(settle_eps),
                    settle_win=_SETTLE_WIN,
                    out_buf=out_slice,
                    out_epi=epi_slice,
                    compute_epistemic=not self._epi_lazy,
                )
                self._cur_k += int(done)
                if status == 1:
                    # The compiled scan stops on the crossing step. Use its
                    # cached bracket for the same rounding as a cached query.
                    k = self._cur_k
                    return crossing_time(
                        level=level,
                        start=float(self._cache[k - 1, j]),
                        end=float(self._cache[k, j]),
                        t0=float(k - 1),
                        t1=float(k),
                    )
                if status == 2:
                    return float("inf")
            else:
                assert self._ws_np is not None
                ws = self._ws_np
                eager_epi = not self._epi_lazy
                for i in range(step_n):
                    prev_y = float(self._cache[self._cur_k, j])
                    max_rel_delta = _rollout_step_numpy(
                        ws=ws,
                        hold_mask=self._hold_mask,
                        hold_seq=seq_arg,
                        hold_lens=lens_arg,
                        rel_idx=i,
                        compute_epi=eager_epi,
                    )
                    out_slice[i] = ws.sim_xhat
                    if eager_epi:
                        epi_slice[i] = ws.epi_std
                    self._cur_k += 1
                    cur_y = float(self._cache[self._cur_k, j])
                    if brackets_level(start=prev_y, end=cur_y, level=level, sign=sign):
                        k = self._cur_k
                        return crossing_time(
                            level=level, start=prev_y, end=cur_y, t0=float(k - 1), t1=float(k)
                        )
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

    @telemetry.measured(operation="rollout.epistemic_uncertainty")
    def epistemic_uncertainty(self, t: float) -> dict[str, float | None]:
        """Control-conditioned epistemic std for ``0 <= t <= max_steps``.

        Derived from per-step RLS inverse Gram leverage
        ``phi_r^T @ rate_precision[j] @ phi_r`` propagated under channel damping.
        Returns ``0.0`` at ``t == 0`` and on held or control channels, ``None``
        on binary or cold unheld real channels.
        """
        self._check_fresh()
        hf = self._validate_time(t=t)
        k_hi = math.ceil(hf)
        self._ensure_epi_eager()
        self._advance_to(target_k=k_hi)
        k_lo = math.floor(hf)
        frac = hf - k_lo
        out: dict[str, float | None] = {}
        for name, j in self._registry.items():
            if self._binary[j]:
                out[name] = None
                continue
            if not np.isfinite(self._last[j]) and not (self._held[k_lo, j] and self._held[k_hi, j]):
                out[name] = None
                continue
            if int(self._roles[j]) == ROLE_CONTROL or hf == 0.0:
                out[name] = 0.0
                continue
            if frac == 0.0:
                out[name] = float(self._epi_cache[k_lo, j])
            else:
                e_lo = float(self._epi_cache[k_lo, j])
                e_hi = float(self._epi_cache[k_hi, j])
                out[name] = segment_value(x=hf, x0=k_lo, x1=k_hi, y0=e_lo, y1=e_hi)
        return out

    @telemetry.measured(operation="rollout.uncertainty")
    def uncertainty(self, t: float, *, epistemic: bool = True) -> dict[str, float | None]:
        """Rollout uncertainty for ``0 <= t <= max_steps``, calibrated from shadow error.

        Combines multi-age shadow-blackout aleatoric MAE (``SHADOW_AGES``)
        with control-conditioned epistemic std in quadrature
        when ``epistemic=True`` (default); returns pure aleatoric shadow
        uncertainty when ``epistemic=False``.

        The shadow MAE comes from blacking out one channel at a time while every
        other channel keeps its live observations. It is not a joint open-loop
        error: in this rollout all unheld channels are simulated together, so
        for coupled channels the real error can be larger than reported,
        especially at long horizons. It also does not cover the error from the
        persistent-drift assumption (see :class:`Rollout`).
        """
        epistemic = checked_bool(value=epistemic, field="epistemic")
        self._check_fresh()
        hf = self._validate_time(t=t)

        lo, hi = math.floor(hf), math.ceil(hf)
        mask_lo = self._held[lo] if lo <= self._cur_k else self._hold_mask
        mask_hi = self._held[hi] if hi <= self._cur_k else self._hold_mask
        out = self._aleatoric(hf=hf, held=mask_hi)
        if lo != hi and not np.array_equal(mask_lo, mask_hi):
            # Interpolate across the actual hold transition, preserving the
            # continuous shadow-error calibration on all unaffected channels.
            before = self._aleatoric(hf=lo, held=mask_lo)
            after = self._aleatoric(hf=hi, held=mask_hi)
            for name, j in self._registry.items():
                if mask_lo[j] != mask_hi[j]:
                    left, right = before[name], after[name]
                    out[name] = (
                        None
                        if left is None or right is None
                        else segment_value(x=hf, x0=lo, x1=hi, y0=left, y1=right)
                    )
        if epistemic and hf > 0.0:
            for name, std in self.epistemic_uncertainty(t=hf).items():
                alea = out[name]
                if alea is not None and std is not None and std > 0.0:
                    out[name] = math.hypot(alea, std)
        return out

    def _aleatoric(self, hf: float, held: BoolArray) -> dict[str, float | None]:
        """Evaluate the shadow-error curve under the hold mask at this tick."""
        out: dict[str, float | None] = {}
        err_fallback: Mapping[str, ForecastError | None] | None = None
        f = self._fusion

        for name, j in self._registry.items():
            if self._binary[j]:
                out[name] = None
                continue
            if not np.isfinite(self._last[j]):
                out[name] = 0.0 if held[j] else None
                continue
            if held[j]:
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

            curve = self._shadow_curve(j=j)
            if curve is None:
                if err_fallback is None:
                    err_fallback = self._error_fn(hf)
                fe = err_fallback.get(name)
                out[name] = float(fe.uncertainty) if fe is not None else None
            else:
                out[name] = curve.at(hf=hf)
        return out

    def _shadow_curve(self, *, j: int) -> _ShadowCurve | None:
        """Return the positive-age curve, or None to use the coupled forecast error."""
        f = self._fusion
        has_shadow = int(f.shadow_count[j]) > 0 and math.isfinite(f.shadow_err[j])
        fresh = int(self._last_time[j]) == self._t_now
        times = [0.0]
        errors = [float(f.shadow_err[j]) if has_shadow and not fresh else 0.0]
        for ai, age in enumerate(SHADOW_AGES):
            if int(f.shadow_age_count[j, ai]) > 0 and math.isfinite(f.shadow_age_err[j, ai]):
                times.append(float(age))
                errors.append(max(errors[-1], float(f.shadow_age_err[j, ai])))
        if len(times) == 1:
            if not has_shadow:
                return None
            times.append(float(SHADOW_HORIZON))
            errors.append(max(errors[-1], float(f.shadow_err[j])))
        dispersion = channel_dispersion(
            low_j=float(self._low[j]),
            high_j=float(self._high[j]),
            scale_j=float(self._scale[j]),
            binary_j=False,
            eq_mad_j=float(f.eq_mad[j]),
        )
        return _ShadowCurve(
            times=tuple(times),
            errors=tuple(errors),
            limit=max(errors[-1], dispersion),
            tau=max(times[-1], float(self._period[j])),
        )

    def _fork_from_prefix(
        self,
        step_k: int,
        prefix_xhat: FloatArray,
        prefix_epi: FloatArray,
        prefix_hold_mask: BoolArray | None = None,
    ) -> Rollout:
        """Build a forked cursor positioned at ``self._cur_k + step_k``
        from an already-simulated prefix ``(prefix_xhat, prefix_epi)`` returned
        by :meth:`batch`. Maintains full ``Rollout`` cache invariants so
        ``.at()``, ``.fork()``, and ``.batch()`` all work cleanly on the child.
        """
        self._check_fresh()
        if prefix_xhat.ndim != 2 or prefix_xhat.shape[1] != self._d:
            raise ValueError(f"prefix_xhat must have shape (N, {self._d})")
        if prefix_epi.shape != prefix_xhat.shape:
            raise ValueError(f"prefix_epi must match prefix_xhat shape {prefix_xhat.shape}")
        step_k = checked_steps(value=step_k, field="step_k", limit=self.max_steps - self._cur_k)
        if step_k >= prefix_xhat.shape[0]:
            raise ValueError("step_k out of prefix range")
        target_k = self._cur_k + step_k
        if prefix_hold_mask is not None and prefix_hold_mask.shape != (self._d,):
            raise ValueError("prefix_hold_mask must match slot capacity")
        child = self.fork()
        child._ensure_cache(needed_rows=target_k + 1)
        child._ensure_epi_eager()
        if step_k > 0:
            start_k = self._cur_k + 1
            child._held[start_k : target_k + 1] = (
                self._hold_mask if prefix_hold_mask is None else prefix_hold_mask
            )
            child._cache[start_k : target_k + 1] = prefix_xhat[1 : step_k + 1]
            child._epi_cache[start_k : target_k + 1] = prefix_epi[1 : step_k + 1]
        k_start = max(1, step_k - RING_SPAN + 1)
        if child._ws_nb is not None:
            ws = child._ws_nb
            sim_xhat = ws[0]
            sim_ring = ws[1]
            sim_stamps = ws[2]
            step_state = ws[3]
            epi_std = ws[21]
            for k in range(k_start, step_k + 1):
                sim_t = self._t_now + self._cur_k + k
                sl = sim_t % RING_SPAN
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
                sl = sim_t % RING_SPAN
                ws_np.sim_ring[sl, :] = prefix_xhat[k, :]
                ws_np.sim_stamps[sl] = sim_t
            ws_np.sim_xhat[:] = prefix_xhat[step_k, :]
            ws_np.epi_std[:] = prefix_epi[step_k, :]
            ws_np.cur_k = target_k
            ws_np.settle_streak = 0
        child._cur_k = target_k
        child._epi_k = target_k
        return child

    @telemetry.measured(operation="rollout.batch")
    def batch(
        self,
        hold_mask: BoolArray,
        hold_traj: FloatArray,
        *,
        phase_steps: PhaseSteps | None = None,
        compute_epistemic: bool = True,
        include_sinks: bool = True,
    ) -> tuple[FloatArray, FloatArray]:
        """Evaluate ``K`` candidate hold schedules from this cursor at ``steps_simulated``.

        Pure read-only batched rollout (never mutates ``self``). Supports either
        per-step schedules ``hold_traj (K, H, d)`` with ``phase_steps=None``, or
        piecewise-constant phase schedules ``hold_traj (K, M, d)`` with
        positive integer ``phase_steps`` of length ``M`` summing to ``H``.
        Returns ``(xhat_paths, epi_paths)`` each of shape ``(K, H + 1, d)``.
        Row zero is the current branch point. Candidate holds start at row one.
        Masks must be Boolean or contain only zero and one. Masked entries
        in schedules, flags or phase lengths raise ``ValueError``. Nonfinite
        placeholders are allowed only in unheld columns.
        Invalid lengths and results over 128 MiB raise ``ValueError`` before
        simulation or allocation of the expanded schedules.

        When ``compute_epistemic=False``, skips the per-step epistemic quadratic
        form and returns an all-zero ``epi_paths``. When ``include_sinks=False``,
        excludes ``ROLE_SINK`` channels from simulation (bit-identical on all
        non-sink channels because sinks never causally drive non-sinks).
        """
        compute_epi = checked_bool(value=compute_epistemic, field="compute_epistemic")
        inc_sinks = checked_bool(value=include_sinks, field="include_sinks")
        self._check_fresh()
        d = self._d
        raw_traj = np.asarray(hold_traj)
        if raw_traj.ndim != 3 or raw_traj.shape[2] != d:
            raise ValueError(f"hold_traj must have shape (K, M, {d})")
        n_cand, n_rows, _ = raw_traj.shape
        raw_mask = np.asarray(hold_mask)
        if raw_mask.shape not in ((d,), (n_cand, d)):
            raise ValueError(f"hold_mask must have shape ({d},) or ({n_cand}, {d})")
        max_horizon = min(self.max_steps, _batch_row_limit(d=d, candidates=n_cand) - 1)
        if n_rows > max_horizon:
            raise ValueError("hold_traj exceeds rollout batch limit")
        if np.ma.is_masked(hold_traj) or np.ma.is_masked(hold_mask):
            raise ValueError("masked hold schedules and masks are unsupported")
        lengths: list[int] | None = None
        if phase_steps is not None:
            count = checked_length(value=phase_steps, field="phase_steps", limit=n_rows)
            if count != n_rows or (isinstance(phase_steps, np.ndarray) and phase_steps.ndim != 1):
                raise ValueError("phase_steps must be a 1D sequence matching hold_traj")
            if np.ma.is_masked(phase_steps):
                raise ValueError("masked phase lengths are unsupported")
            lengths = []
            remaining = max_horizon
            for value in checked_items(value=phase_steps, field="phase_steps", count=count):
                length = checked_steps(value=value, field="phase_steps", limit=remaining)
                if not length:
                    raise ValueError("phase_steps must be positive integers")
                lengths.append(length)
                remaining -= length
        if raw_traj.dtype.kind not in "biuf" or raw_mask.dtype.kind not in "biuf":
            raise ValueError("hold_traj and hold_mask must contain real values")
        if raw_mask.dtype.kind != "b" and not np.all((raw_mask == 0) | (raw_mask == 1)):
            raise ValueError("hold_mask entries must be boolean or exactly 0 or 1")
        traj = np.asarray(raw_traj, dtype=np.float64)
        mask_in = np.asarray(raw_mask, dtype=np.bool_)
        if mask_in.ndim == 1:
            mask = np.broadcast_to(mask_in[None, :], (n_cand, d)).copy()
        else:
            mask = np.ascontiguousarray(mask_in, dtype=np.bool_)

        step_to_row = np.arange(n_rows, dtype=np.int64)
        if lengths is not None:
            step_to_row = np.repeat(step_to_row, np.asarray(lengths, dtype=np.int64))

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
        if self._ws_nb is not None:
            from echo import _fast

            batch_ws_nb = self._ws_nb
            if compute_epi and self._epi_lazy:
                # Same simulated state as ``_ws_nb`` at cur_k, with exact epistemic std.
                self._materialize_epi()
                assert self._epi_ws_nb is not None
                batch_ws_nb = self._epi_ws_nb
            return _fast.fusion_rollout_batch(
                ws=batch_ws_nb,
                hold_mask_batch=mask,
                hold_traj_batch=traj_c,
                step_to_row=step_to_row,
                compute_epistemic=compute_epi,
                include_sinks=inc_sinks,
            )
        assert self._ws_np is not None
        batch_ws = self._ws_np
        if compute_epi and self._epi_lazy:
            # Same simulated state as ``_ws_np`` at cur_k, with exact epistemic std.
            self._materialize_epi()
            assert self._epi_ws is not None
            batch_ws = self._epi_ws
        return _rollout_batch_numpy(
            ws=batch_ws,
            hold_mask=mask,
            hold_traj=traj_c,
            step_to_row=step_to_row,
            compute_epistemic=compute_epi,
            include_sinks=inc_sinks,
        )


@np.errstate(under="ignore")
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
    sim_ring = np.broadcast_to(ws.sim_ring[None, :, :], (n_cand, RING_SPAN, d)).copy()
    sim_stamps = ws.sim_stamps.copy()
    xhat_paths[:, 0, :] = sim_xhat
    epi_std: FloatArray | None = None
    if compute_epistemic:
        epi_std = np.broadcast_to(ws.epi_std[None, :], (n_cand, d)).copy()
        epi_paths[:, 0, :] = epi_std
    if horizon == 0:
        return xhat_paths, epi_paths

    sim_xhat[:, (~ws.binary) & ws.cold] = np.nan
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
            levels = _normalized_changes(
                values=x_clean, reference=ws.safe_first, scale=ws.ctrl_scale
            )
            u = np.where(valid_nc, levels, 0.0)
            z_std = np.where(
                valid_nc,
                (ws.asinh_knee[None, :] / 3.0) * np.arcsinh(u / ws.asinh_knee[None, :]),
                0.0,
            )
            z_ctrl = np.where(
                valid_rc,
                3.0
                * np.arcsinh(
                    np.where(
                        valid_rc,
                        levels / 3.0,
                        0.0,
                    )
                ),
                0.0,
            )
            z_all = np.where(ws.is_ctrl[None, :], z_ctrl, z_std)
            u_eq = _normalized_changes(values=x_clean, reference=ws.safe_first, scale=ws.eq_scale)
            ze_all = np.where(valid_nc, np.clip(u_eq / 3.0, -EQ_LIN_CAP, EQ_LIN_CAP), 0.0)

            prev_t = sim_t - VEL_LAG
            prev_slot = prev_t % RING_SPAN
            if prev_t >= 0 and int(sim_stamps[prev_slot]) == prev_t:
                prev_row = sim_ring[:, prev_slot, :]
                p_ok = valid_rv & np.isfinite(prev_row)
                p_clean = np.where(p_ok, prev_row, 0.0)
                dz_all = np.where(
                    p_ok,
                    np.arcsinh(
                        _normalized_changes(values=x_clean, reference=p_clean, scale=ws.ctrl_scale)
                    ),
                    0.0,
                )
            else:
                dz_all = zero_kd

            if ws.has_bin:
                blag_all[:] = 0.0
                for bi in ws.bin_idx:
                    bsum = np.zeros(n_cand, dtype=np.float64)
                    bcnt = np.zeros(n_cand, dtype=np.int64)
                    for lag_b in range(BIN_LAG_LO, BIN_LAG_HI + 1):
                        at = sim_t - lag_b
                        if at >= 0:
                            sl = at % RING_SPAN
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
                    _normalized_changes(
                        values=x_clean[:, None, :],
                        reference=x_clean[:, :, None],
                        scale=ws.eq_scale[None, :, None],
                    ),
                    0.0,
                )
                phi1 = np.where(
                    pair_ok,
                    np.arcsinh(pair_diff) / 3.0,
                    base_col1[:, None, :],
                )

            rate_acc = _rate_acc_ordered(
                rw_0=ws.rw_0,
                rw_1=ws.rw_1,
                rw_2=ws.rw_2,
                rw_own=ws.rw_own,
                level=base_col1,
                phi1=phi1,
                lag=base_col2,
                z_all=z_all,
                finite_x=finite_x,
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
                    _eq_acc_ordered(
                        eq_w_0=ws.eq_w_0, eq_w_feat=ws.eq_w_feat, ze_all=ze_all, finite_x=finite_x
                    ),
                    -EQ_LIN_CAP,
                    EQ_LIN_CAP,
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
                        q_j = _quad_form(precision=ws.rate_precision[j], features=phi_buf)
                        if q_j < 0.0:
                            q_j = 0.0
                        epi_obs = float(ws.epi_sig_phys[j]) * math.sqrt(q_j)
                        p0_j = float(ws.epi_p0[j])
                        if has_ctrl_feat and p0_j > 1e-12:
                            r_u = _ctrl_novelty_excess(
                                precision=ws.rate_precision[j], phi_ctrl=phi_ctrl, p0=p0_j, d=d
                            )
                            if r_u > 0.0:
                                epi_u = float(ws.epi_prior_phys[j]) * math.sqrt(r_u)
                                epi_step = safe_hypot(a=epi_obs, b=epi_u)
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

        sl_w = sim_t % RING_SPAN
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
    phase_steps: PhaseSteps | None = None,
    compute_epistemic: bool = True,
    include_sinks: bool = True,
) -> tuple[FloatArray, FloatArray]:
    """Evaluate ``K`` candidate hold schedules from ``base`` at ``base.steps_simulated``.

    Delegates to :meth:`Rollout.batch`.
    """
    return base.batch(
        hold_mask=hold_mask,
        hold_traj=hold_traj,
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
    input_mask: BoolArray | None = None,
) -> LinearDynamics:
    """Analytically differentiate the 1-step fusion rollout dynamics around ``(x0, u0)``.

    Differentiates ``rate_weights`` (including exact ``asinh`` Jacobians,
    scale-matched pair gradients, velocity features, and ``own_pos`` damping),
    ``eq_weights``, ``trust``, ``eq_pull``, rate/equilibrium/physical saturation
    clamps, and causal role masks. With ``include_disturbance=True`` the affine
    term ``c`` contains the current expected disturbance drift ``p * drift``,
    held constant like in :class:`Rollout` (persistence assumption).
    Raise ``ValueError`` if the affine map at this operating point is outside
    the finite float64 range.
    """
    include_disturbance = checked_bool(value=include_disturbance, field="include_disturbance")
    d = len(binary)
    x_lin = np.empty(d, dtype=np.float64)
    for j in range(d):
        x_lin[j] = float(s.xhat[j]) if np.isfinite(s.xhat[j]) else float(last[j])

    if hold is not None:
        require_mapping(value=hold, field="hold")
        for name, raw_val in hold.items():
            if name not in registry:
                raise KeyError(name)
            j = registry[name]
            fv = checked_real(value=raw_val, field="hold")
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
            A=A,
            B=B,
            c=c,
            x0=x0,
            u0=u0,
            state_names=state_names,
            control_names=control_names,
        )

    zero_hold = np.zeros(d, dtype=bool)
    ws = _init_rollout_numpy(
        s=s,
        t_now=t_now,
        binary=binary,
        last=last,
        first=first,
        scale=scale,
        low=low,
        high=high,
        hold_mask=zero_hold,
        roles=roles,
        include_disturbance=include_disturbance,
        input_mask=input_mask,
    )

    message = "linearization outside the finite float64 range"
    try:
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            _fill_linearization(
                ws=ws,
                x_lin=x_lin,
                state_slots=state_slots,
                control_slots=control_slots,
                A=A,
                B=B,
                c=c,
                x0=x0,
                u0=u0,
            )
    except (FloatingPointError, OverflowError) as exc:
        raise ValueError(message) from exc
    if not all(np.all(np.isfinite(array)) for array in (A, B, c)):
        raise ValueError(message)
    return LinearDynamics(
        A=A,
        B=B,
        c=c,
        x0=x0,
        u0=u0,
        state_names=state_names,
        control_names=control_names,
    )


def _feature_slope(
    *, scale: float, argument: float = 0.0, divisor: float = 1.0, gain: float = 1.0
) -> float:
    """Differentiate a scaled linear or asinh feature with one division when possible.

    The asinh factor is one for linear features. A large normalized argument
    can overflow its square, and the full denominator can overflow even when
    its reciprocal is representable.
    """
    factor = safe_hypot(a=1.0, b=argument)
    denominator = divisor * scale * factor
    if math.isfinite(denominator):
        return gain / denominator
    return (gain / scale) / factor / divisor


def _fill_linearization(
    *,
    ws: _NumpyRolloutWorkspace,
    x_lin: FloatArray,
    state_slots: list[int],
    control_slots: list[int],
    A: FloatArray,
    B: FloatArray,
    c: FloatArray,
    x0: FloatArray,
    u0: FloatArray,
) -> None:
    """Fill the Jacobian and affine term after reading all caller-supplied mappings."""
    d = ws.d
    sim_t = ws.t_now + 1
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
            knee_k = float(ws.asinh_knee[k])
            u_k = normalized_delta(value=x_clean[k], reference=ws.safe_first[k], scale=sc_k)
            arg_k = u_k / knee_k
            z_all[k] = (knee_k / 3.0) * math.asinh(arg_k)
            if abs(u_k) < F64_MAX:
                dz_dx_z[k] = _feature_slope(scale=sc_k, argument=arg_k, divisor=3.0)
            eq_sc_k = float(ws.eq_scale[k])
            u_eq_k = normalized_delta(value=x_clean[k], reference=ws.safe_first[k], scale=eq_sc_k)
            ze_raw = u_eq_k / 3.0
            if ze_raw > EQ_LIN_CAP:
                ze_all[k] = EQ_LIN_CAP
                dze_dx[k] = 0.0
            elif ze_raw < -EQ_LIN_CAP:
                ze_all[k] = -EQ_LIN_CAP
                dze_dx[k] = 0.0
            else:
                ze_all[k] = ze_raw
                dze_dx[k] = _feature_slope(scale=eq_sc_k, divisor=3.0)
        elif valid_rc[k]:
            cs_k = float(ws.ctrl_scale[k])
            u_k = normalized_delta(value=x_clean[k], reference=ws.safe_first[k], scale=cs_k)
            arg = u_k / 3.0
            z_all[k] = 3.0 * math.asinh(arg)
            if abs(u_k) < F64_MAX:
                dz_dx_z[k] = _feature_slope(scale=cs_k, argument=arg)

    prev_t = sim_t - VEL_LAG
    prev_slot = prev_t % RING_SPAN
    has_prev = prev_t >= 0 and int(ws.sim_stamps[prev_slot]) == prev_t
    dz_all = np.zeros(d, dtype=np.float64)
    ddz_dx = np.zeros(d, dtype=np.float64)
    if has_prev:
        prev_row = ws.sim_ring[prev_slot]
        for k in range(d):
            if valid_rv[k] and np.isfinite(prev_row[k]):
                cs_k = float(ws.ctrl_scale[k])
                arg = normalized_delta(value=x_clean[k], reference=prev_row[k], scale=cs_k)
                dz_all[k] = math.asinh(arg)
                if abs(arg) < F64_MAX:
                    ddz_dx[k] = _feature_slope(scale=cs_k, argument=arg)

    blag_all = np.zeros(d, dtype=np.float64)
    dblag_dx = np.zeros(d, dtype=np.float64)
    for bi in ws.bin_idx:
        bsum = 0.0
        bcnt = 0
        for lag_b in range(BIN_LAG_LO, BIN_LAG_HI + 1):
            at = sim_t - lag_b
            if at >= 0:
                sl = at % RING_SPAN
                if int(ws.sim_stamps[sl]) == at and np.isfinite(ws.sim_ring[sl, bi]):
                    bsum += float(ws.sim_ring[sl, bi])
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
                if ws.binary[k]:
                    acc += w1 * float(x_clean[k]) + w2 * float(blag_all[k])
                    d_acc[k] += w1 + w2 * float(dblag_dx[k])
                elif ws.pair_compat[j, k]:
                    ps_j = float(ws.eq_scale[j])
                    diff_jk = normalized_delta(value=x_clean[k], reference=xh_j, scale=ps_j)
                    acc += w1 * (math.asinh(diff_jk) / 3.0) + w2 * float(dz_all[k])
                    g_jk = (
                        _feature_slope(scale=ps_j, argument=diff_jk, divisor=3.0, gain=w1)
                        if abs(diff_jk) < F64_MAX
                        else 0.0
                    )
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
            if se_raw >= EQ_LIN_CAP:
                se = EQ_LIN_CAP
                d_se = np.zeros(d, dtype=np.float64)
            elif se_raw <= -EQ_LIN_CAP:
                se = -EQ_LIN_CAP
                d_se = np.zeros(d, dtype=np.float64)
            else:
                se = se_raw
                d_se = ws.eq_w_feat[j] * dze_dx
            z_eq_raw = physical_value(reference=fi_j, scale=sc_j, offset=se * 3.0)
            if z_eq_raw >= float(ws.hi_b[j]):
                z_eq = float(ws.hi_b[j])
                d_zeq = np.zeros(d, dtype=np.float64)
            elif z_eq_raw <= float(ws.lo_b[j]):
                z_eq = float(ws.lo_b[j])
                d_zeq = np.zeros(d, dtype=np.float64)
            else:
                z_eq = z_eq_raw
                units = 3.0 * sc_j
                d_zeq = units * d_se if math.isfinite(units) else (sc_j * d_se) * 3.0
            nx_raw = linear_value(start=nx_pre, end=z_eq, fraction=alpha_eq)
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
        lin_pred = float(A[si] @ x0) + (float(B[si] @ u0) if control_slots else 0.0)
        c[si] = nx_val - lin_pred


def _first_crossing(*, points: Iterable[tuple[float, float]], level: float, sign: int) -> float:
    """Scan an ordered, nonempty path without narrowing its time or measurement units."""
    samples = iter(points)
    t0, prev = next(samples)
    if math.isfinite(prev) and sign * prev >= sign * level:
        return float(t0)
    for t1, cur in samples:
        if brackets_level(start=prev, end=cur, level=level, sign=sign):
            return crossing_time(level=level, start=prev, end=cur, t0=t0, t1=t1)
        t0, prev = t1, cur
    return math.inf


@telemetry.measured(operation="fusion.first_passage")
def _sampled_first_passage(
    *, path: Sequence[tuple[float, float | None]], level: float, direction: str
) -> float:
    """Search a forecast sampled at checked increasing knots, retaining Python integer keys."""
    level, sign = _crossing_query(level=level, direction=direction)
    if not path:
        raise ValueError("expected a nonempty forecast path")
    points = ((t, math.nan if value is None else value) for t, value in path)
    return _first_crossing(points=points, level=level, sign=sign)


@telemetry.measured(operation="fusion.first_passage")
def first_passage(
    knots_t: npt.NDArray[_IntegerScalar | np.floating],
    knots_y: npt.NDArray[_IntegerScalar | np.floating | np.bool_],
    level: float,
    direction: str,
) -> float:
    """Return the first witnessed crossing time in the units of ``knots_t``.

    Supply aligned nonempty 1-D real arrays without masked entries. Elapsed
    times must be finite, nonnegative and strictly increasing. The threshold
    must be finite and in the units of ``knots_y``. Invalid inputs or a direction
    other than ``"above"`` or ``"below"`` raise ``ValueError``. This synchronous query
    borrows both arrays without modifying or retaining them.

    Return the first timestamp if its finite value already meets the inclusive
    threshold. Otherwise interpolate only between adjacent finite samples that
    cross in the requested direction. Nonfinite values break the path. Return
    infinity if no such crossing is observed. Integer times, samples and levels
    retain their precision through interpolation. The returned time is a float.
    """
    level, sign = _crossing_query(level=level, direction=direction)
    if np.ma.is_masked(knots_t) or np.ma.is_masked(knots_y):
        raise ValueError("masked knots are unsupported, use NaN for missing samples")
    knots_t = np.asarray(knots_t)
    knots_y = np.asarray(knots_y)
    if (
        knots_t.ndim != 1
        or not knots_t.size
        or knots_t.shape != knots_y.shape
        or knots_t.dtype.kind not in "iuf"
        or knots_y.dtype.kind not in "biuf"
    ):
        raise ValueError("expected aligned nonempty 1-D real knot arrays")
    if knots_t.dtype.kind == "f":
        with np.errstate(over="ignore", under="ignore"):
            knots_t = np.asarray(knots_t, dtype=np.float64)
    if not np.all(np.isfinite(knots_t)) or knots_t[0] < 0 or np.any(knots_t[1:] <= knots_t[:-1]):
        raise ValueError("elapsed times must be finite, nonnegative and strictly increasing")
    # Python integers compare exactly with floats and subtract without wrapping.
    time = int if knots_t.dtype.kind in "iu" else float
    sample = int if knots_y.dtype.kind in "iu" else float
    points = ((time(t), sample(v)) for t, v in zip(knots_t, knots_y, strict=True))
    return _first_crossing(points=points, level=level, sign=sign)
