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
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from echo._numeric import dot, rls_step

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]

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
_BIN_ACT_GUARD = 0.04  # binary-weight share above which static override is fully throttled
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
    )
)
"""Fields added after initial v3 release; default-filled when loading earlier v3 checkpoints."""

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
    step_speed: FloatArray  # (d,) EWMA of |dv/dt| / scale for cadence adaptation
    obs_mean: FloatArray  # (d,) slow EWMA of live values for asymmetric boundary detection
    eq_err: FloatArray  # (d,) EWMA of out-of-sample equilibrium prediction |error|
    eq_mad: FloatArray  # (d,) EWMA of target |deviation from obs_mean| in eq space
    shadow_xhat: FloatArray  # (d,) live open-loop shadow blackout state
    shadow_anchor: FloatArray  # (d,) frozen anchor at start of current shadow episode
    shadow_age: IntArray  # (d,) int64 steps elapsed in current shadow episode
    shadow_err: FloatArray  # (d,) EWMA of shadow blackout |error|
    shadow_frz: FloatArray  # (d,) EWMA of shadow Frozen |error|
    shadow_count: IntArray  # (d,) int64 scored shadow ticks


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
    n_live_real = 0
    for j in range(d):
        v = safe[j]
        if np.isfinite(v) and not np.isfinite(s.xhat[j]):
            s.xhat[j] = v
            s.last_obs[j] = v
            s.last_time[j] = t
        live[j] = v if np.isfinite(v) else s.xhat[j]
        if not binary[j] and np.isfinite(live[j]):
            n_live_real += 1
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
    ze_all = np.zeros(d, dtype=np.float64)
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
            u_j = (lv - float(first[j])) / float(scale[j])
            z_all[j] = math.asinh(u_j) / 3.0
            ze = u_j / 3.0
            if ze > _EQ_LIN_CAP:
                ze = _EQ_LIN_CAP
            elif ze < -_EQ_LIN_CAP:
                ze = -_EQ_LIN_CAP
            ze_all[j] = ze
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
        has_lohi = np.isfinite(low[j]) and np.isfinite(high[j])
        rng_j = (float(high[j]) - float(low[j])) if has_lohi else 0.0
        span_j = rng_j if rng_j > sc_j else sc_j

        # Adaptive rate cap scales with observed per-step speed so coarse cadences
        # (10m/15m/1h) retain labels while 1m slow channels keep the 0.15 * scale floor.
        rate_cap_n = 3.5 * float(s.step_speed[j])
        if rate_cap_n < _MAX_RATE_SCALE:
            rate_cap_n = _MAX_RATE_SCALE
        max_span_cap = 0.5 * (span_j / sc_j)
        if max_span_cap < _MAX_RATE_SCALE:
            max_span_cap = _MAX_RATE_SCALE
        if rate_cap_n > max_span_cap:
            rate_cap_n = max_span_cap
        if rate_cap_n > _MAX_RATE_CAP:
            rate_cap_n = _MAX_RATE_CAP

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
                phi_e[1 + k] = ze_all[k]
        phi_r[own_pos] = math.asinh((xh_j - fi_j) / sc_j) / 3.0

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

        # Predict cross-channel equilibrium level (only if >= 1 other real channel is fresh)
        n_fresh_other = n_fresh_real - (1 if fresh_real[j] else 0)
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
        if has_eq:
            if z_eq < lo_b:
                z_eq = lo_b
            elif z_eq > hi_b:
                z_eq = hi_b
            eq_skill = 0.0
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
            n_other_real = n_live_real - 1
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
            # dynamic pull cap when binary actuators have negligible weight on channel j.
            bin_w = 0.0
            real_w = 0.0
            for k in range(d):
                if binary[k]:
                    bin_w += abs(float(s.rate_weights[j, 1 + k])) + abs(
                        float(s.rate_weights[j, 1 + d + k])
                    )
                elif k != j:
                    real_w += abs(float(s.rate_weights[j, 1 + k])) + abs(
                        float(s.rate_weights[j, 1 + d + k])
                    )
            tot_w = bin_w + real_w
            bin_frac = (bin_w / tot_w) if tot_w > 1e-9 else 0.0
            unactuated = 1.0 - bin_frac / _BIN_ACT_GUARD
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
            # Honest live shadow-blackout validation: advance shadow_xhat using only
            # cross-channel predictors and its own prior shadow state (zero leakage of vf),
            # then score against Frozen hold before updating RLS weights on vf.
            if int(s.rate_labels[j]) >= _WARM_LABELS:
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
                            sh_acc += wk * (math.asinh((sh_j - fi_j) / sc_j) / 3.0)
                        elif 1 <= k <= d:
                            ck = k - 1
                            if (
                                ck != j
                                and not binary[ck]
                                and np.isfinite(live[ck])
                                and np.isfinite(first[ck])
                                and scale[ck] > 0.0
                                and abs(float(first[ck]) - fi_j) <= 10.0 * sc_j
                                and float(scale[ck]) <= 5.0 * sc_j
                                and sc_j <= 5.0 * float(scale[ck])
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
            if np.isfinite(s.obs_mean[j]):
                s.obs_mean[j] = (1.0 - _MEAN_ALPHA) * float(s.obs_mean[j]) + _MEAN_ALPHA * vf
            else:
                s.obs_mean[j] = vf
            dt = int(s.dt_acc[j])
            if 1 <= dt <= _MAX_TRAIN_DT and np.isfinite(s.last_obs[j]):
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
                if abs(avg_rate_n) <= rate_cap_n:
                    rls_step(
                        s.rate_weights[j],
                        s.rate_precision[j],
                        s.phi_acc[j] / dt,
                        avg_rate_n,
                        forget_r,
                        error_clip=rate_cap_n,
                    )
                    if float(s.rate_weights[j, own_pos]) > -_MIN_DAMP:
                        s.rate_weights[j, own_pos] = -_MIN_DAMP
                    s.rate_labels[j] += 1
            if t % _EQ_STRIDE == 0 and n_fresh_other >= 1:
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
            trust = 1.0
            if int(s.shadow_count[j]) >= _SHADOW_WARM:
                sh_frz = float(s.shadow_frz[j])
                sh_trust = 0.0
                if sh_frz > 1e-9:
                    sh_skill = 1.0 - float(s.shadow_err[j]) / sh_frz
                    if sh_skill > 0.0:
                        sh_trust = (
                            1.0
                            if sh_skill >= _SHADOW_FULL_SKILL
                            else (sh_skill / _SHADOW_FULL_SKILL)
                        )
                eq_trust = 0.0
                if has_eq and float(s.eq_mad[j]) > 1e-6:
                    eq_sk_now = 1.0 - float(s.eq_err[j]) / float(s.eq_mad[j])
                    if eq_sk_now > 0.58:
                        eq_trust = 1.0 if eq_sk_now >= 0.70 else ((eq_sk_now - 0.58) / 0.12)
                trust = sh_trust if sh_trust > eq_trust else eq_trust
            nx = xh_j + trust * rate
            if has_eq and eq_pull > 0.0 and trust > 0.0:
                nx += (trust * eq_pull) * (z_eq - nx)
            if nx < lo_b:
                nx = lo_b
            elif nx > hi_b:
                nx = hi_b
            s.xhat[j] = nx
            s.shadow_age[j] = 0
            if int(s.dt_acc[j]) > _MAX_TRAIN_DT:
                s.phi_acc[j, :] = 0.0

    slot = t % _RING_SPAN
    s.ring[slot] = s.xhat
    s.ring_stamps[slot] = t
    return s.xhat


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
) -> None:
    """Pure, read-only multi-step counterfactual rollout of the learned fusion
    dynamics over ``1 .. lags[-1]`` ticks.

    Any channel (real or binary) marked in ``hold_mask`` follows its trajectory
    in ``hold_traj[step - 1, j]``; unheld binary channels stay at their current
    state; all unheld real channels evolve simultaneously under ``s.rate_weights``
    and ``s.eq_weights`` with the same BIBO damping, asymmetric bounds, and
    predictability trust used live. Never mutates ``s``.
    """
    d = len(binary)
    nf_r = 2 * d + 2
    own_pos = nf_r - 1
    max_lag = int(lags[-1])

    sim_xhat = np.empty(d, dtype=np.float64)
    for j in range(d):
        sim_xhat[j] = float(s.xhat[j]) if np.isfinite(s.xhat[j]) else float(last[j])
    sim_ring = s.ring.copy()
    sim_stamps = s.ring_stamps.copy()

    out[:, :] = np.nan

    n_live_real = 0
    for j in range(d):
        if not binary[j] and (np.isfinite(sim_xhat[j]) or hold_mask[j]):
            n_live_real += 1

    # Precompute per-channel static rollout parameters (bounds, caps, pull, trust)
    lo_b = np.zeros(d, dtype=np.float64)
    hi_b = np.zeros(d, dtype=np.float64)
    rate_cap_n = np.full(d, _MAX_RATE_SCALE, dtype=np.float64)
    eq_pull_arr = np.zeros(d, dtype=np.float64)
    trust_arr = np.ones(d, dtype=np.float64)
    has_rate_arr = np.zeros(d, dtype=bool)
    has_eq_arr = np.zeros(d, dtype=bool)

    for j in range(d):
        if (
            binary[j]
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

        rc = max(_MAX_RATE_SCALE, 3.5 * float(s.step_speed[j]))
        max_span_cap = max(_MAX_RATE_SCALE, 0.5 * (span_j / sc_j))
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

        has_rate_arr[j] = int(s.rate_labels[j]) >= _WARM_LABELS
        has_eq_j = int(s.eq_labels[j]) >= _WARM_LABELS and (n_live_real - 1) >= 1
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
            bin_w = 0.0
            real_w = 0.0
            for k in range(d):
                if binary[k]:
                    bin_w += abs(float(s.rate_weights[j, 1 + k])) + abs(
                        float(s.rate_weights[j, 1 + d + k])
                    )
                elif k != j:
                    real_w += abs(float(s.rate_weights[j, 1 + k])) + abs(
                        float(s.rate_weights[j, 1 + d + k])
                    )
            tot_w = bin_w + real_w
            bin_frac = (bin_w / tot_w) if tot_w > 1e-9 else 0.0
            unactuated = 1.0 - bin_frac / _BIN_ACT_GUARD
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

        trust = 1.0
        if int(s.shadow_count[j]) >= _SHADOW_WARM:
            sh_frz = float(s.shadow_frz[j])
            sh_trust = 0.0
            if sh_frz > 1e-9:
                sh_skill = 1.0 - float(s.shadow_err[j]) / sh_frz
                if sh_skill > 0.0:
                    sh_trust = (
                        1.0 if sh_skill >= _SHADOW_FULL_SKILL else (sh_skill / _SHADOW_FULL_SKILL)
                    )
            eq_trust = 0.0
            if has_eq_j and float(s.eq_mad[j]) > 1e-6:
                eq_sk_now = 1.0 - float(s.eq_err[j]) / float(s.eq_mad[j])
                if eq_sk_now > 0.58:
                    eq_trust = 1.0 if eq_sk_now >= 0.70 else ((eq_sk_now - 0.58) / 0.12)
            trust = sh_trust if sh_trust > eq_trust else eq_trust
        trust_arr[j] = trust

    # Precompute static masks and zero-diagonal weight views for vectorized rollout
    any_hold = bool(np.any(hold_mask))
    real_valid = (~binary) & np.isfinite(first) & (scale > 0.0)
    safe_scale = np.where(real_valid, scale, 1.0)
    safe_first = np.where(real_valid, first, 0.0)
    active = (~binary) & (~hold_mask) & np.isfinite(sim_xhat) & (has_rate_arr | has_eq_arr)
    do_rate = active & has_rate_arr
    eq_step_pull = trust_arr * eq_pull_arr
    do_eq = active & has_eq_arr & (eq_step_pull > 0.0)
    rate_cap_phys = rate_cap_n * safe_scale

    off_diag = ~np.eye(d, dtype=bool)
    pair_compat = (
        off_diag
        & real_valid[:, None]
        & real_valid[None, :]
        & (np.abs(safe_first[None, :] - safe_first[:, None]) <= 10.0 * safe_scale[:, None])
        & (safe_scale[None, :] <= 5.0 * safe_scale[:, None])
        & (safe_scale[:, None] <= 5.0 * safe_scale[None, :])
    )
    has_any_pair = bool(np.any(pair_compat))

    rw_0 = s.rate_weights[:, 0]
    rw_1 = s.rate_weights[:, 1 : 1 + d].copy()
    rw_2 = s.rate_weights[:, 1 + d : 1 + 2 * d].copy()
    np.fill_diagonal(rw_1, 0.0)
    np.fill_diagonal(rw_2, 0.0)
    rw_own = np.minimum(s.rate_weights[:, own_pos], -_MIN_DAMP)

    eq_w_0 = s.eq_weights[:, 0]
    eq_w_feat = s.eq_weights[:, 1:].copy()
    np.fill_diagonal(eq_w_feat, 0.0)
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
            u = np.where(valid_rv, (x_clean - safe_first) / safe_scale, 0.0)
            z_all = np.where(valid_rv, np.arcsinh(u) / 3.0, 0.0)
            ze_all = np.where(valid_rv, np.clip(u / 3.0, -_EQ_LIN_CAP, _EQ_LIN_CAP), 0.0)

            prev_t = sim_t - _VEL_LAG
            prev_slot = prev_t % _RING_SPAN
            if prev_t >= 0 and int(sim_stamps[prev_slot]) == prev_t:
                prev_row = sim_ring[prev_slot]
                p_ok = valid_rv & np.isfinite(prev_row)
                p_clean = np.where(p_ok, prev_row, 0.0)
                dz_all = np.where(
                    p_ok, np.arcsinh(np.where(p_ok, (x_clean - p_clean) / safe_scale, 0.0)), 0.0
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
                term1 = np.einsum("jk,jk->j", rw_1, phi1)
            else:
                term1 = rw_1 @ base_col1

            rate_acc = rw_0 + term1 + (rw_2 @ base_col2) + rw_own * z_all
            rate = np.where(
                do_rate, np.clip(rate_acc * safe_scale, -rate_cap_phys, rate_cap_phys), 0.0
            )
            nx = x_clean + trust_arr * rate

            if np.any(do_eq):
                se = np.clip(eq_w_0 + (eq_w_feat @ ze_all), -_EQ_LIN_CAP, _EQ_LIN_CAP)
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
