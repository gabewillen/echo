"""Optional numba fast path for ECHO (fused full-step kernels).

Design contract:

- Import-time optional: this module is importable without numba installed
  (`njit is None`). :func:`resolve` selects the backend and enables Numba
  disk caching only when acceleration is requested and available.
- One njit call per minute per layer: the fused kernels mirror the numpy
  kernels in :mod:`echo.ensemble`, :mod:`echo.coupled` and :mod:`echo.fusion`
  operation for operation, and receive state as plain tuples of the canonical
  field order (see :data:`echo.ensemble.STATE_FIELDS` et al.), so mutations
  flow back through the very same array objects.
- Bit-parity discipline inside njit: no ``np.dot``/``@``/``np.matmul`` (BLAS
  reassociates under thread scheduling - the documented lab flake), explicit
  column-accumulated mat-vec and python-ordered scalar dots instead; no
  ``np.clip`` (manual clamps); medians match numpy's value-unique order
  statistics. Elementwise updates use the same association order as the numpy
  kernels. Scalar transcendental calls (``tanh``/``arcsinh``/``exp``) are
  library-level ulp-equivalent, verified within FP tolerance by the parity
  suite.
- Not covered by basedpyright strict (numba ships no stubs); behavior is
  pinned by :mod:`tests.test_backends` and ``scripts/equivalence_check.py``.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import fields
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from echo._checkpoint import backend_name
from echo._fusion_config import (
    ACT_GUARD,
    ANALOG_DISTANCE_CAP,
    AR_FEATURES,
    AR_HALF_LIFE,
    AR_LAGS,
    BIN_LAG_HI,
    BIN_LAG_LO,
    BLEND_LOGIT_LIMIT,
    BLEND_RISK_FRACTION,
    BLEND_SCALE_FRACTION,
    BLEND_TEMPERATURE_FLOOR,
    CONTROL_SWITCH_FLOOR,
    CONTROL_SWITCH_FRACTION,
    CPL_PREC_INIT,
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
    DIST_CUSUM_CAP,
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
    EQ_STAT_ALPHA,
    EQ_STRIDE,
    EXO_EXPAND_GAIN,
    EXO_EXPAND_GATE,
    FRESH_AGE,
    FULL_GAIN_INDEX,
    MAX_EPI_DAMP,
    MAX_RATE_CAP,
    MAX_RATE_SCALE,
    MAX_TRAIN_DT,
    MEAN_ALPHA,
    MIN_BOUND_MULT,
    MIN_DAMP,
    NO_SCALE_REJECTION_FLOOR,
    NO_SCALE_REJECTION_GAIN,
    NO_SCALE_THRESHOLD,
    NPOOL,
    POS_BLEND_SPAN,
    POS_HI_TIGHT,
    POS_LO_TIGHT,
    PRECISION_DIAGONAL_CAP,
    RAMP_CLIP_GAIN,
    RAMP_STEP_GAIN,
    RATE_HALF_LIFE,
    RATE_RIDGE,
    REF_STEP_FRAC,
    REFERENCE_MAD_GAIN,
    REFERENCE_SCALE_FRACTION,
    REJECTION_DATA_GAIN,
    REJECTION_MAD_GAIN,
    REJECTION_REFERENCE_GAIN,
    REJECTION_SPEED_GAIN,
    RELATIVE_SCALE_FLOOR,
    RING_SPAN,
    ROLE_CONTROL,
    ROLE_EXOGENOUS,
    ROLE_SINK,
    ROLE_STATE,
    S_FEATURES,
    SEASONAL_CYCLES,
    SHADOW_AGE_ALPHA,
    SHADOW_AGE_COUNT,
    SHADOW_AGES,
    SHADOW_ALPHA,
    SHADOW_FULL_SKILL,
    SHADOW_HORIZON,
    SHADOW_LONG_HORIZON,
    SHADOW_MIN_AGE,
    SHADOW_SIGMA_SCALE,
    SHADOW_WARM,
    SHRINK_GRID,
    SKILL_BOOST_LO,
    SPEED_ALPHA,
    STATIC_PULL_MAX,
    VEL_LAG,
    WARM_LABELS,
)
from echo._numeric import (
    F64_MAX,
    ISSUED_ARMS,
    ISSUED_SCALE_MASK,
    LEARNING_LIMIT,
    MIN_GATE_PACKETS,
    PRECISION_CAP,
    RLS_DENOMINATOR_FLOOR,
    brackets_level,
    crossing_fraction,
    equilibrium_support,
    linear_value,
    mixed_risk,
    normalized_delta,
    normalized_rate,
    observation_scale,
    physical_value,
    sample_median,
    scale_forecasts,
    scaled_delta,
    seasonal_change,
    unscale_forecast,
)

if TYPE_CHECKING:
    from echo.coupled import CoupledState
    from echo.ensemble import EnsembleState
    from echo.fusion import FusionState

try:  # pragma: no cover - import path exercised in environments without numba
    from numba import njit
except ImportError:  # pragma: no cover
    njit = None


def _default_roles(binary: npt.NDArray[np.bool_]) -> npt.NDArray[np.uint8]:
    return np.where(binary, ROLE_CONTROL, ROLE_STATE).astype(np.uint8)


# Type aliases reused for readability; numba specializes on runtime types.
F = np.float64


_FloatArray = npt.NDArray[np.float64]
_IntArray = npt.NDArray[np.int64]
_BoolArray = npt.NDArray[np.bool_]

# Fixed order returned by the compiled initializer and used by all rollout kernels.
type RolloutWorkspace = tuple[
    _FloatArray,
    _FloatArray,
    _IntArray,
    _IntArray,
    _IntArray,  # states, ring, timestamps
    _BoolArray,
    npt.NDArray[np.uint8],  # binary, roles
    _FloatArray,
    _FloatArray,
    _FloatArray,
    _FloatArray,  # first, scale, low, high
    _FloatArray,
    _FloatArray,  # rate and equilibrium weights
    _FloatArray,
    _FloatArray,
    _FloatArray,
    _FloatArray,
    _FloatArray,  # bounds, cap, pull, trust
    _BoolArray,
    _BoolArray,
    _BoolArray,  # has_rate, has_eq, active
    _FloatArray,
    _FloatArray,
    _FloatArray,  # epistemic std, drift, inverse Gram
    _FloatArray,
    _FloatArray,
    _FloatArray,
    _FloatArray,
    _FloatArray,  # uncertainty parameters
    _BoolArray,  # cold channels
    _BoolArray,  # optional (d, d) per-target input mask (or (0, 0) when unrestricted)
]

_EMPTY_INPUT_MASK: _BoolArray = np.empty((0, 0), dtype=np.bool_)


def _pack_state(
    state: EnsembleState | CoupledState | FusionState,
) -> tuple[npt.NDArray[np.generic], ...]:
    """Borrow the state arrays in their declared dataclass order for a single kernel call."""
    return tuple(getattr(state, field.name) for field in fields(state))


def available() -> bool:
    """Whether the numba backend can be used in this environment."""
    return njit is not None


# Import builds this list once. The module then freezes it below. Importing
# _numba_cache after backend selection enables disk caching exactly once, with
# Python's module loader serializing simultaneous selections.
_cache_callback_build: list[Callable[[], None]] = []


def resolve(backend: str) -> str:
    """Resolve a requested backend name to what actually runs.

    ``auto`` picks numba when installed, else numpy. Requesting ``numba``
    without numba installed is an error (install ``echo[numba]``).
    """
    backend = backend_name(value=backend)
    if backend == "auto":
        backend = "numba" if available() else "numpy"
    if backend == "numba" and not available():
        raise ValueError("numba backend requested but numba is not installed; install echo[numba]")
    if backend == "numba":
        importlib.import_module("echo._numba_cache")
    return backend


if njit is not None:  # all kernels below compile lazily on first call

    def _kernel[**P, R](function: Callable[P, R]) -> Callable[P, R]:
        # Numba creates directories when enabling its cache, even before compilation.
        dispatcher = njit(cache=False)(function)
        if dispatcher is not function:  # NUMBA_DISABLE_JIT returns the original function.
            _cache_callback_build.append(dispatcher.enable_caching)
        return dispatcher

    # ---- shared numeric kernels (mirrors of echo._numeric) --------------

    _scale_forecasts = _kernel(function=scale_forecasts)
    _unscale_forecast = _kernel(function=unscale_forecast)
    _observation_scale = _kernel(function=observation_scale)
    _normalized_delta = _kernel(function=normalized_delta)
    _normalized_rate = _kernel(function=normalized_rate)
    _scaled_delta = _kernel(function=scaled_delta)
    _linear_value = _kernel(function=linear_value)
    _mixed_risk = _kernel(function=mixed_risk)
    _physical_value = _kernel(function=physical_value)
    _equilibrium_support = _kernel(function=equilibrium_support)
    _sample_median = _kernel(function=sample_median)
    _brackets_level = _kernel(function=brackets_level)
    _crossing_fraction = _kernel(function=crossing_fraction)
    _seasonal_change = _kernel(function=seasonal_change)

    @_kernel
    def _safe_hypot(a, b):  # twin of echo._numeric.safe_hypot (same operation order)
        aa = abs(a)
        bb = abs(b)
        m = aa if aa > bb else bb
        if m > 1e-150 and m < 1e150:
            return np.sqrt(a * a + b * b)
        if m == 0.0 or not np.isfinite(m):
            return np.sqrt(a * a + b * b)
        ra = a / m
        rb = b / m
        return m * np.sqrt(ra * ra + rb * rb)

    @_kernel
    def _dot(w, x):  # sequential accumulation, python order, exact-zero skip
        total = 0.0
        for i in range(len(x)):
            xi = x[i]
            if xi != 0.0:
                total += w[i] * xi
        return total

    @_kernel
    def _matvec(P, x):  # column accumulation: px[a] ascends in b, skipping exact zeros
        f = x.shape[0]
        px = np.zeros(f)
        for b in range(f):
            xb = x[b]
            if xb != 0.0:
                for a in range(f):
                    px[a] += xb * P[a, b]
        return px

    @_kernel
    def _diag_cap(
        P, cap=PRECISION_DIAGONAL_CAP
    ):  # row-then-column scaling per ascending row, as in numpy
        f = P.shape[0]
        for i in range(f):
            if P[i, i] > cap:
                ratio = np.sqrt(cap / P[i, i])
                for b in range(f):
                    P[i, b] *= ratio
                for a in range(f):
                    P[a, i] *= ratio

    @_kernel
    def _dist_lw(p):
        if p <= DIST_GATE_LO:
            return 1.0
        if p >= DIST_GATE_HI:
            return 0.0
        return (DIST_GATE_HI - p) / DIST_GATE_WIDTH

    @_kernel
    def _quad_form_nb(P, x):
        px = _matvec(P=P, x=x)
        total = 0.0
        for i in range(x.shape[0]):
            xi = x[i]
            if xi != 0.0:
                total += xi * px[i]
        return total

    @_kernel
    def _control_onset_nb(P, weights, delta, p0, novelty_floor):
        # Twin of fusion._control_onset. Only the scratch delta is consumed.
        dormant = trained = False
        for col in range(len(delta)):
            if delta[col] != 0.0:
                if weights[col] == 0.0 and np.count_nonzero(P[col]) == 1:
                    delta[col] = 0.0
                    dormant = True
                else:
                    trained = True
        if not (dormant and trained):
            return True, False
        return _quad_form_nb(P=P, x=delta) / p0 > novelty_floor, True

    @_kernel
    def _ctrl_novelty_excess_nb(P, phi_ctrl, p0, d):
        n2 = 0.0
        for kk in range(1, 1 + 2 * d):
            fk = phi_ctrl[kk]
            n2 += fk * fk
        if n2 <= 0.0:
            return 0.0
        q = _quad_form_nb(P=P, x=phi_ctrl)
        if q <= 0.0:
            return 0.0
        return q / (p0 * n2) - EPI_NOVELTY_FLOOR

    @_kernel
    def _edge_allowed(input_mask, j, k):
        return input_mask.shape[0] == 0 or input_mask[j, k]

    @_kernel
    def _active_ctrl_novelty_nb(P, avg_phi, phi_nov, roles, rj, j, d, input_mask):
        p0 = P[1 + j, 1 + j]
        if not (p0 > 1e-12):
            return 0.0
        for kk in range(phi_nov.shape[0]):
            phi_nov[kk] = 0.0
        for k in range(d):
            if (
                roles[k] == ROLE_CONTROL
                and _can_drive(src_role=ROLE_CONTROL, dst_role=rj)
                and _edge_allowed(input_mask, j, k)
            ):
                phi_nov[1 + k] = avg_phi[1 + k]
                phi_nov[1 + d + k] = avg_phi[1 + d + k]
        n2 = 0.0
        for kk in range(1, 1 + 2 * d):
            fk = phi_nov[kk]
            n2 += fk * fk
        if n2 <= 0.0:
            return 0.0
        px = _matvec(P=P, x=phi_nov)
        quad = 0.0
        cross = 0.0
        for a in range(phi_nov.shape[0]):
            ca = phi_nov[a]
            if ca != 0.0:
                quad += ca * px[a]
            else:
                oa = avg_phi[a]
                if oa != 0.0:
                    cross += oa * px[a]
        lev = 2.0 * cross + quad
        if lev <= 0.0:
            return 0.0
        return lev / (p0 * n2) - EPI_NOVELTY_FLOOR

    @_kernel
    def _inactive_binary_ctrl_novelty_nb(
        P,
        avg_phi,
        phi_bar,
        e_flip,
        binary,
        roles,
        obs_mean,
        first,
        scale,
        feat_scale,
        asinh_knee,
        rj,
        j,
        d,
        input_mask,
    ):
        p0 = P[1 + j, 1 + j]
        if not (p0 > 1e-12):
            return 0.0
        any_low = False
        for k in range(d):
            if (
                binary[k]
                and roles[k] == ROLE_CONTROL
                and _can_drive(src_role=ROLE_CONTROL, dst_role=rj)
                and _edge_allowed(input_mask, j, k)
                and (avg_phi[1 + k] < 0.5 or avg_phi[1 + d + k] < 0.5)
            ):
                any_low = True
                break
        if not any_low:
            return 0.0
        nf_r = phi_bar.shape[0]
        for kk in range(nf_r):
            phi_bar[kk] = 0.0
            e_flip[kk] = 0.0
        phi_bar[0] = 1.0
        fi_j = first[j]
        sc_j = scale[j]
        fs_j = feat_scale[j]
        ps_j = fs_j if rj == ROLE_EXOGENOUS else sc_j
        knee_j = asinh_knee[j]
        om_j = obs_mean[j]
        ref_j = om_j if np.isfinite(om_j) else fi_j
        for k in range(d):
            rk = roles[k]
            if (
                k == j
                or not _can_drive(src_role=rk, dst_role=rj)
                or not _edge_allowed(input_mask, j, k)
            ):
                continue
            if rk == ROLE_CONTROL:
                phi_bar[1 + k] = avg_phi[1 + k]
                phi_bar[1 + d + k] = avg_phi[1 + d + k]
            elif (
                not binary[k]
                and np.isfinite(obs_mean[k])
                and np.isfinite(first[k])
                and scale[k] > 0.0
            ):
                om_k = obs_mean[k]
                fi_k = first[k]
                fs_k = feat_scale[k]
                ps_k = fs_k if rk == ROLE_EXOGENOUS else scale[k]
                if abs(fi_k - fi_j) <= 10.0 * ps_j and ps_k <= 5.0 * ps_j and ps_j <= 5.0 * ps_k:
                    phi_bar[1 + k] = (
                        np.arcsinh(_normalized_delta(value=om_k, reference=ref_j, scale=ps_j)) / 3.0
                    )
                else:
                    knee_k = asinh_knee[k]
                    u_k = _normalized_delta(value=om_k, reference=fi_k, scale=fs_k)
                    phi_bar[1 + k] = (knee_k / 3.0) * np.arcsinh(u_k / knee_k)
        if np.isfinite(om_j) and np.isfinite(fi_j) and sc_j > 0.0:
            phi_bar[nf_r - 1] = (knee_j / 3.0) * np.arcsinh(
                _normalized_delta(value=om_j, reference=fi_j, scale=fs_j) / knee_j
            )
        p_bar = _matvec(P=P, x=phi_bar)
        n2 = 0.0
        best_single = 0.0
        for k in range(d):
            if (
                binary[k]
                and roles[k] == ROLE_CONTROL
                and _can_drive(src_role=ROLE_CONTROL, dst_role=rj)
                and _edge_allowed(input_mask, j, k)
            ):
                du_lvl = 1.0 - avg_phi[1 + k]
                du_lag = 1.0 - avg_phi[1 + d + k]
                if du_lvl > 0.5 or du_lag > 0.5:
                    grad = du_lvl * p_bar[1 + k] + du_lag * p_bar[1 + d + k]
                    p_kk = P[1 + k, 1 + k]
                    q_k = (
                        du_lvl * du_lvl * p_kk
                        + 2.0 * du_lvl * du_lag * P[1 + k, 1 + d + k]
                        + du_lag * du_lag * P[1 + d + k, 1 + d + k]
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
        p_flip = _matvec(P=P, x=e_flip)
        cross = 0.0
        quad = 0.0
        for a in range(nf_r):
            ea = e_flip[a]
            if ea != 0.0:
                cross += ea * p_bar[a]
                quad += ea * p_flip[a]
        drop = -2.0 * cross - quad
        denom = n2 if n2 < 2.0 else 2.0
        comb = (drop / (p0 * denom)) if drop > 0.0 else 0.0
        best = comb if comb > best_single else best_single
        if best <= 0.0:
            return 0.0
        return best - EPI_NOVELTY_FLOOR

    @_kernel
    def _rls_k(w, P, x, y, forget, error_clip, learn_weight):
        if not (learn_weight > 0.0):  # NaN-safe: NaN or <= 0 skips the update
            return
        f = x.shape[0]
        w_eff = 1.0 if learn_weight >= 1.0 else learn_weight
        eff_forget = forget if w_eff >= 1.0 else (1.0 - w_eff * (1.0 - forget))
        px = _matvec(P, x)
        q = 0.0
        for a in range(f):
            xa = x[a]
            if xa != 0.0:
                q += xa * px[a]
        den = eff_forget + w_eff * q
        if den < RLS_DENOMINATOR_FLOOR:
            den = RLS_DENOMINATOR_FLOOR
        error = y - _dot(w=w, x=x)
        if error_clip == error_clip:  # NaN sentinel disables clipping
            if error > error_clip:
                error = error_clip
            elif error < -error_clip:
                error = -error_clip
        step_scale = (w_eff * error) / den
        for a in range(f):
            w[a] += px[a] * step_scale
        if q > RLS_DENOMINATOR_FLOOR and np.isfinite(q) and np.isfinite(den):
            alpha = (w_eff - (1.0 - eff_forget) / q) / den
            if alpha != 0.0 and np.isfinite(alpha):
                all_fin = True
                for a in range(f):
                    if not np.isfinite(px[a]):
                        all_fin = False
                        break
                if all_fin:
                    for a in range(f):
                        pa = px[a]
                        if pa != 0.0:
                            for b in range(f):
                                pb = px[b]
                                if pb != 0.0:
                                    P[a, b] -= (pa * pb) * alpha
        _diag_cap(P)
        for a in range(f):
            for b in range(f):
                v = P[a, b]
                if v > PRECISION_CAP:
                    P[a, b] = PRECISION_CAP
                elif v < -PRECISION_CAP:
                    P[a, b] = -PRECISION_CAP

    @_kernel
    def _nlms(w, x, y, lr):
        f = x.shape[0]
        error = y - _dot(w, x)
        if error > 20.0:
            error = 20.0
        elif error < -20.0:
            error = -20.0
        den = 1.0 + _dot(x, x)
        num = min(lr, LEARNING_LIMIT) * error
        for q in range(f):
            w[q] += (num * x[q]) / den

    # ---- ring readers / seasonal helpers (mirrors of echo.ensemble) -----

    @_kernel
    def _hv(history, stamps, index, j, fallback):
        if index < 0:
            return fallback
        slot = index % stamps.shape[0]
        if stamps[slot] != index:
            return fallback
        v = history[slot, j]
        if not np.isfinite(v):
            return fallback
        return v

    @_kernel
    def _eff_stride(period, width, base_stride):
        if period == 1440:
            return base_stride
        s = (period + width // 2) // width
        return s if s >= 1 else 1

    @_kernel
    def _scale_decay(period, base_val, floor_val):
        if period == 1440:
            return base_val
        v = base_val * (period / 1440.0)
        return v if v >= floor_val else floor_val

    @_kernel
    def _fast_horizon_index(hs, period):
        n = hs.shape[0]
        target = period / 36.0
        if target < 1.0:
            target = 1.0
        log_t = np.log(target)
        best_i = 0
        h0 = float(hs[0])
        if h0 < 1.0:
            h0 = 1.0
        best_d = abs(np.log(h0) - log_t)
        for i in range(1, n):
            hi = float(hs[i])
            if hi < 1.0:
                hi = 1.0
            dist = abs(np.log(hi) - log_t)
            if dist < best_d:
                best_d = dist
                best_i = i
        return best_i

    @_kernel
    def _can_drive(src_role, dst_role):
        if dst_role == ROLE_CONTROL:
            return False
        if dst_role == ROLE_EXOGENOUS:
            return src_role == ROLE_EXOGENOUS
        if dst_role == ROLE_STATE:
            return src_role != ROLE_SINK
        return True

    @_kernel
    def _day_weights(history, stamps, scale, binary, roles, t, period, target_role):
        d = scale.shape[0]
        exo_only = target_role == ROLE_EXOGENOUS
        allow_sink_fallback = target_role == ROLE_SINK
        l0 = period // 24
        if l0 < 1:
            l0 = 1
        l1 = period // 12
        if l1 < 2:
            l1 = 2
        l2 = period // 6
        if l2 < 4:
            l2 = 4
        l3 = period // 3
        if l3 < 8:
            l3 = 8
        shape_lags = (l0, l1, l2, l3)
        dist = np.full(6, np.nan)
        span = stamps.shape[0]
        for k in range(6):
            b = t - (k + 1) * period
            if b < 0 or stamps[b % span] != b:
                continue
            total = 0.0
            n = 0
            for c in range(d):
                rc = roles[c]
                if exo_only:
                    if rc != ROLE_EXOGENOUS or binary[c]:
                        continue
                else:
                    if (rc != ROLE_STATE and rc != ROLE_EXOGENOUS) or binary[c]:
                        continue
                xn = _hv(history, stamps, t, c, np.nan)
                xb = _hv(history, stamps, b, c, np.nan)
                if not (np.isfinite(xn) and np.isfinite(xb)):
                    continue
                d_val = abs(xn - xb) / scale[c]
                if d_val > ANALOG_DISTANCE_CAP:
                    d_val = ANALOG_DISTANCE_CAP
                total += d_val
                n += 1
                for lag in shape_lags:
                    pn = _hv(history, stamps, t - lag, c, xn)
                    pb = _hv(history, stamps, b - lag, c, xb)
                    d2 = abs((xn - pn) - (xb - pb)) / scale[c]
                    if d2 > ANALOG_DISTANCE_CAP:
                        d2 = ANALOG_DISTANCE_CAP
                    total += d2
                    n += 1
            if n == 0:
                for c in range(d):
                    rc = roles[c]
                    if exo_only:
                        if rc != ROLE_EXOGENOUS:
                            continue
                    elif rc == ROLE_SINK:
                        continue
                    xn = _hv(history=history, stamps=stamps, index=t, j=c, fallback=np.nan)
                    xb = _hv(history=history, stamps=stamps, index=b, j=c, fallback=np.nan)
                    if not (np.isfinite(xn) and np.isfinite(xb)):
                        continue
                    d_val = abs(xn - xb) / scale[c]
                    if d_val > ANALOG_DISTANCE_CAP:
                        d_val = ANALOG_DISTANCE_CAP
                    total += d_val
                    n += 1
                    for lag in shape_lags:
                        pn = _hv(history=history, stamps=stamps, index=t - lag, j=c, fallback=xn)
                        pb = _hv(history=history, stamps=stamps, index=b - lag, j=c, fallback=xb)
                        d2 = abs((xn - pn) - (xb - pb)) / scale[c]
                        if d2 > ANALOG_DISTANCE_CAP:
                            d2 = ANALOG_DISTANCE_CAP
                        total += d2
                        n += 1
            if n == 0 and allow_sink_fallback:
                for c in range(d):
                    xn = _hv(history, stamps, t, c, np.nan)
                    xb = _hv(history, stamps, b, c, np.nan)
                    if not (np.isfinite(xn) and np.isfinite(xb)):
                        continue
                    d_val = abs(xn - xb) / scale[c]
                    if d_val > ANALOG_DISTANCE_CAP:
                        d_val = ANALOG_DISTANCE_CAP
                    total += d_val
                    n += 1
                    for lag in shape_lags:
                        pn = _hv(history, stamps, t - lag, c, xn)
                        pb = _hv(history, stamps, b - lag, c, xb)
                        d2 = abs((xn - pn) - (xb - pb)) / scale[c]
                        if d2 > ANALOG_DISTANCE_CAP:
                            d2 = ANALOG_DISTANCE_CAP
                        total += d2
                        n += 1
            if n > 0:
                dist[k] = total / n
        weights = np.zeros(6)
        conf = 0.0
        vals = np.empty(6)
        m = 0
        for k in range(6):
            if np.isfinite(dist[k]):
                vals[m] = dist[k]
                m += 1
        if m > 0:
            sub = vals[:m].copy()
            tau = np.median(sub)
            if tau < 1e-6:
                tau = 1e-6
            best = sub[0]
            for j2 in range(1, m):
                if sub[j2] < best:
                    best = sub[j2]
            for k in range(6):
                if np.isfinite(dist[k]):
                    weights[k] = np.exp(-(dist[k] - best) / tau)
            msum = 0.0
            for q in range(m):
                msum += vals[q]
            mavg = msum / m
            if mavg < 1e-9:
                mavg = 1e-9
            conf = 1.0 - best / mavg
        return weights, conf

    @_kernel
    def _analog(history, stamps, t, j, horizon, anchor, weights, period):
        rem = horizon % period
        if rem == 0:
            return 0.0, 0.0
        num = 0.0
        den = 0.0
        best_v = 0.0
        best_w = -1.0
        for k in range(6):
            w = weights[k]
            if w <= 0.0:
                continue
            b = t - (k + 1) * period
            u = _hv(history, stamps, b, j, np.nan)
            v = _hv(history, stamps, b + rem, j, np.nan)
            if not (np.isfinite(u) and np.isfinite(v)):
                continue
            num += w * (v - u)
            den += w
            if w > best_w:
                best_w = w
                best_v = v - u
        if den <= 0.0:
            return 0.0, 0.0
        return num / den, best_v

    @_kernel
    def _seasons(history, stamps, t, j, horizon, anchor, period):
        rem = horizon % period
        vals = np.empty(SEASONAL_CYCLES)
        bases = np.empty(SEASONAL_CYCLES)
        n = 0
        for days in range(1, SEASONAL_CYCLES + 1):
            b = t - days * period
            k = (t + rem - days * period) if rem > 0 else b
            v = _hv(history, stamps, k, j, np.nan)
            u = _hv(history, stamps, b, j, np.nan)
            if np.isfinite(v) and np.isfinite(u):
                vals[n] = v
                bases[n] = u
                n += 1
        day_idx = (t + rem - period) if rem > 0 else (t - period)
        day = _hv(history, stamps, day_idx, j, anchor)
        base = _hv(history, stamps, t - period, j, anchor)
        median = anchor
        mbase = anchor
        if n > 0:
            median = _sample_median(values=vals[:n])
            mbase = _sample_median(values=bases[:n])
        dc = _seasonal_change(anchor=anchor, level=day, base=base)
        mc = _seasonal_change(anchor=anchor, level=median, base=mbase)
        return day, median, dc, mc, base, mbase, n / float(SEASONAL_CYCLES)

    @_kernel
    def _ar_features(history, stamps, t, j, scale, anchor):
        ax = np.zeros(AR_FEATURES)
        ax[0] = 1.0
        for q, lag in enumerate(AR_LAGS):
            v = (
                anchor - _hv(history=history, stamps=stamps, index=t - lag, j=j, fallback=anchor)
            ) / scale
            if v > 30.0:
                v = 30.0
            elif v < -30.0:
                v = -30.0
            ax[1 + q] = v
        return ax

    @_kernel
    def _context(
        history,
        ages,
        stamps,
        t,
        j,
        width,
        stride,
        first,
        scale,
        horizon,
        fourier,
        day_w,
        day_conf,
        period,
    ):
        anchor = _hv(history, stamps, t, j, np.nan)
        ax = np.zeros(AR_FEATURES)
        dx = np.zeros(2 * width + 2)
        ex = np.zeros(24)
        sx = np.zeros(S_FEATURES)
        if not np.isfinite(anchor):
            return ax, dx, ex, sx, 0.0, 0.0, False
        ax = _ar_features(history, stamps, t, j, scale, anchor)
        eff_stride = _eff_stride(period, width, stride)
        win = np.empty(width)
        for q in range(width):
            past = _hv(history, stamps, t - (width - 1 - q) * eff_stride, j, anchor)
            win[q] = (past - first) / scale
        for q in range(width):  # bounded encoding, a disclosed numerical guard
            if win[q] > 30.0:
                win[q] = 30.0
            elif win[q] < -30.0:
                win[q] = -30.0
        total = 0.0
        for q in range(width):
            total += win[q]
        mean = total / width
        prefix = np.zeros(width + 1)
        for q in range(width):
            prefix[q + 1] = prefix[q] + win[q]
        for q in range(width):
            left = q - 12
            right = q + 12
            hi = right + 1
            if hi > width:
                hi = width
            lo = left if left > 0 else 0
            smoothed = prefix[hi] - prefix[lo]
            if left < 0:
                smoothed += (-left) * win[0]
            if right >= width:
                smoothed += (right - width + 1) * win[-1]
            trend = smoothed / 25.0
            dx[q] = win[q] - trend
            dx[width + q] = trend
        dx[2 * width] = 1.0
        dx[2 * width + 1] = 1.0
        for q in range(width):  # column accumulation preserves per-row order
            dev = win[q] - mean
            for a in range(24):
                ex[a] += dev * fourier[a, q]
        day, med, dc, mc, _base, mbase, _support = _seasons(
            history, stamps, t, j, horizon, anchor, period
        )
        sx[0] = 1.0
        if period == 1440:
            sx_lags = (10, 40, 120, 480, 1440)
        else:
            sl0 = (10 * period + 720) // 1440
            if sl0 < 1:
                sl0 = 1
            sl1 = (40 * period + 720) // 1440
            if sl1 < 2:
                sl1 = 2
            sl2 = (120 * period + 720) // 1440
            if sl2 < 4:
                sl2 = 4
            sl3 = (480 * period + 720) // 1440
            if sl3 < 8:
                sl3 = 8
            sx_lags = (sl0, sl1, sl2, sl3, period)
        for q in range(5):
            sx[1 + q] = (anchor - _hv(history, stamps, t - sx_lags[q], j, anchor)) / scale
        sx[6] = (day - anchor) / scale
        sx[7] = (med - anchor) / scale
        sx[8] = (dc - anchor) / scale
        sx[9] = (mc - anchor) / scale
        sx[10] = (anchor - mbase) / scale
        age = ages[t % stamps.shape[0], j]
        sx[11] = min(1.0, max(0.0, age) / 480.0)
        if not np.isfinite(age):
            sx[11] = 1.0
        analog_change, analog_best = _analog(history, stamps, t, j, horizon, anchor, day_w, period)
        sx[12] = analog_change / scale
        sx[13] = analog_best / scale
        sx[14] = day_conf
        slags = (3, 5, 20)
        for q in range(3):
            sx[15 + q] = (anchor - _hv(history, stamps, t - slags[q], j, anchor)) / scale
        for q in range(1, S_FEATURES):
            if sx[q] > 30.0:
                sx[q] = 30.0
            elif sx[q] < -30.0:
                sx[q] = -30.0
        physical_mean = _physical_value(reference=first, scale=scale, offset=mean)
        return ax, dx, ex, sx, anchor, physical_mean, True

    # ---- fused ensemble step (mirror of echo.ensemble.step) --------------

    @_kernel
    def _ensemble_fused(
        s_tuple,
        raw,
        t,
        binary,
        roles,
        hs,
        width,
        stride,
        lr,
        half_life,
        risk_decay,
        gate,
        fourier,
        adj,
        lam,
        fast_decay,
        learn_weights,
        use_lw,
    ):
        (
            history,
            ages,
            stamps,
            last,
            last_time,
            first,
            scale,
            low,
            high,
            packet_buffer,
            packets,
            rejections,
            n_weights,
            n_inverse,
            d_weights,
            e_weights,
            e_inverse,
            a_weights,
            a_inverse,
            c_weights,
            c_inverse,
            issued,
            risk,
            risk_count,
            risk_time,
            current,
            labels,
            period,
            period_score,
            issued_scale,
        ) = s_tuple
        d = last.shape[0]
        h_count = hs.shape[0]
        fast_idx = _fast_horizon_index(hs=hs, period=1440)
        span = stamps.shape[0]
        issued_span = issued.shape[0]
        if t:
            issued_scale[(t - 1) % issued_span] &= ISSUED_SCALE_MASK
        accepted = np.zeros(d, np.bool_)
        for j in range(d):
            v = raw[j]
            if not np.isfinite(v):
                continue
            packet_buffer[j, packets[j] % 9] = v
            packets[j] += 1
            n = min(9, packets[j])
            vals = packet_buffer[j, :n]
            med = _sample_median(values=vals)
            mad = _sample_median(values=vals, center=med)
            limit = max(20.0 * 1.4826 * mad, 4.0 * abs(med), 1e-9)
            rj = roles[j]
            if (
                gate
                and not binary[j]
                and rj != ROLE_CONTROL
                and rj != ROLE_SINK
                and n >= MIN_GATE_PACKETS
                and abs(v - med) > limit
            ):
                rejections[j] += 1
                continue
            accepted[j] = True
            if not np.isfinite(last[j]):
                first[j] = v
                scale[j] = _observation_scale(value=v)
        for h in range(h_count):
            origin = t - hs[h]
            if origin < 0:
                continue
            dw_p_o = -1
            dw_m_o = -1
            dwo = np.zeros(6)
            cfo = 0.0
            max_stale = max(float(hs[h]), 180.0)
            for j in range(d):
                if not accepted[j]:
                    continue
                lw_j = learn_weights[j] if use_lw else 1.0
                if lw_j <= 0.0:
                    continue
                orig_age = ages[origin % span, j]
                if not np.isfinite(orig_age) or orig_age > max_stale:
                    continue
                pj = period[j]
                rj = roles[j]
                dw_mode = (
                    ROLE_EXOGENOUS
                    if rj == ROLE_EXOGENOUS
                    else (ROLE_SINK if rj == ROLE_SINK else ROLE_STATE)
                )
                if pj != dw_p_o or dw_mode != dw_m_o:
                    dwo, cfo = _day_weights(
                        history=history,
                        stamps=stamps,
                        scale=scale,
                        binary=binary,
                        roles=roles,
                        t=origin,
                        period=pj,
                        target_role=dw_mode,
                    )
                    dw_p_o = pj
                    dw_m_o = dw_mode
                ax, dx, ex, sx, anchor, mean, valid = _context(
                    history,
                    ages,
                    stamps,
                    origin,
                    j,
                    width,
                    stride,
                    first[j],
                    scale[j],
                    hs[h],
                    fourier,
                    dwo,
                    cfo,
                    pj,
                )
                if not valid:
                    continue
                actual = raw[j] - adj[h, j]
                reference = risk_time[h, j]
                h_val = float(hs[h])
                base_decay = fast_decay if (fast_decay > 0.0 and h == fast_idx) else risk_decay
                decay = _scale_decay(pj, base_decay, 24.0)
                if 4.0 * h_val > decay:
                    decay = 4.0 * h_val
                dt_risk = max(1.0, t - reference)
                max_dt = 0.1 * decay
                if dt_risk > max_dt:
                    dt_risk = max_dt
                alpha = 1.0 - np.exp(-dt_risk / decay)
                if lw_j < 1.0:
                    alpha *= lw_j
                issued_row = issued[origin % issued_span, h, j]
                code = issued_scale[origin % issued_span, h, j]
                for k in range(ISSUED_ARMS):
                    p = _unscale_forecast(value=np.float64(issued_row[k]), code=code, arm=k)
                    if not np.isfinite(p):
                        p = anchor
                    loss = min(F64_MAX, abs(actual - p))
                    if risk_count[h, j] == 0:
                        risk[h, j, k] = loss
                    else:
                        risk[h, j, k] += (loss - risk[h, j, k]) * alpha
                risk_count[h, j] += 1
                risk_time[h, j] = t
                ar_hl = _scale_decay(period=pj, base_val=AR_HALF_LIFE, floor_val=96.0)
                if 8.0 * h_val > ar_hl:
                    ar_hl = 8.0 * h_val
                hl = _scale_decay(pj, half_life, 480.0)
                if 16.0 * h_val > hl:
                    hl = 16.0 * h_val
                forget_ar_j = np.exp(-np.log(2.0) / ar_hl)
                forget_half_j = np.exp(-np.log(2.0) / hl)
                residual = _normalized_delta(value=actual, reference=anchor, scale=scale[j])
                _rls_k(
                    w=n_weights[h, j],
                    P=n_inverse[h, j],
                    x=ax,
                    y=residual,
                    forget=forget_ar_j,
                    error_clip=20.0,
                    learn_weight=lw_j,
                )
                _nlms(
                    w=d_weights[h, j],
                    x=dx,
                    y=_normalized_delta(value=actual, reference=first[j], scale=scale[j]),
                    lr=lr if lw_j >= 1.0 else lr * lw_j,
                )
                _rls_k(
                    w=e_weights[h, j],
                    P=e_inverse[h, j],
                    x=ex,
                    y=_normalized_delta(value=actual, reference=mean, scale=scale[j]),
                    forget=1.0,
                    error_clip=LEARNING_LIMIT,
                    learn_weight=lw_j,
                )
                _rls_k(
                    w=a_weights[h, j],
                    P=a_inverse[h, j],
                    x=sx,
                    y=residual,
                    forget=forget_half_j,
                    error_clip=20.0,
                    learn_weight=lw_j,
                )
                _rls_k(
                    w=c_weights[h, j],
                    P=c_inverse[h, j],
                    x=sx,
                    y=residual,
                    forget=1.0,
                    error_clip=20.0,
                    learn_weight=lw_j,
                )
                labels[h, j] += 1
        for j in range(d):
            if accepted[j]:
                last[j] = raw[j]
                last_time[j] = t
                if raw[j] < low[j]:
                    low[j] = raw[j]
                if raw[j] > high[j]:
                    high[j] = raw[j]
        slot = t % span
        stamps[slot] = t
        for j in range(d):
            if np.isfinite(last[j]):
                history[slot, j] = last[j]
                ages[slot, j] = t - last_time[j]
            else:
                history[slot, j] = np.nan
                ages[slot, j] = np.nan
        for row in range(current.shape[0]):
            for h in range(current.shape[1]):
                for j in range(current.shape[2]):
                    current[row, h, j] = np.nan
        dw_p_t = -1
        dw_m_t = -1
        dwt = np.zeros(6)
        cft = 0.0
        for j in range(d):
            if not np.isfinite(last[j]):
                continue
            pj = period[j]
            rj = roles[j]
            dw_mode = (
                ROLE_EXOGENOUS
                if rj == ROLE_EXOGENOUS
                else (ROLE_SINK if rj == ROLE_SINK else ROLE_STATE)
            )
            if pj != dw_p_t or dw_mode != dw_m_t:
                dwt, cft = _day_weights(
                    history=history,
                    stamps=stamps,
                    scale=scale,
                    binary=binary,
                    roles=roles,
                    t=t,
                    period=pj,
                    target_role=dw_mode,
                )
                dw_p_t = pj
                dw_m_t = dw_mode
            anchor = last[j]
            span_lim = high[j] - low[j]
            if scale[j] > span_lim:
                span_lim = scale[j]
            for h in range(h_count):
                ax, dx, ex, sx, _anc, mean, _valid = _context(
                    history,
                    ages,
                    stamps,
                    t,
                    j,
                    width,
                    stride,
                    first[j],
                    scale[j],
                    hs[h],
                    fourier,
                    dwt,
                    cft,
                    pj,
                )
                day, med, dc, mc, _b, _mb, _sp = _seasons(history, stamps, t, j, hs[h], anchor, pj)
                pred = np.empty(shape=ISSUED_ARMS + 1)
                pred[0] = anchor
                pred[1] = day
                pred[2] = med
                pred[3] = _physical_value(
                    reference=anchor, scale=scale[j], offset=_dot(w=n_weights[h, j], x=ax)
                )
                pred[4] = _physical_value(
                    reference=first[j], scale=scale[j], offset=_dot(w=d_weights[h, j], x=dx)
                )
                pred[5] = _physical_value(
                    reference=mean, scale=scale[j], offset=_dot(w=e_weights[h, j], x=ex)
                )
                pred[6] = _physical_value(
                    reference=anchor, scale=scale[j], offset=_dot(w=a_weights[h, j], x=sx)
                )
                pred[7] = _physical_value(
                    reference=anchor, scale=scale[j], offset=_dot(w=c_weights[h, j], x=sx)
                )
                pred[8] = dc
                pred[9] = mc
                pred[10] = _physical_value(reference=anchor, scale=scale[j], offset=sx[12])
                for k in range(ISSUED_ARMS):
                    if binary[j]:
                        if pred[k] > 1.0:
                            pred[k] = 1.0
                        elif pred[k] < 0.0:
                            pred[k] = 0.0
                    elif k >= 3:
                        hi = anchor + 2 * span_lim
                        lo = anchor - 2 * span_lim
                        if pred[k] > hi:
                            pred[k] = hi
                        elif pred[k] < lo:
                            pred[k] = lo
                estimate = anchor
                if risk_count[h, j] > 0:
                    profile = risk[h, j].copy()
                    factor = 1.0
                    if lam > 0.0 and h > fast_idx and risk_count[fast_idx, j] > 0:
                        factor = _mixed_risk(profile=profile, fast=risk[fast_idx, j], lam=lam)
                    best = np.min(profile)
                    temperature = max(0.10 * best, factor * 0.001 * scale[j], factor * 1e-10)
                    num = 0.0
                    den = 0.0
                    rescale = max(abs(anchor), span_lim) > F64_MAX / 64
                    for k in range(ISSUED_ARMS):
                        w = np.exp(max(-50.0, -(profile[k] - best) / temperature))
                        if rescale:
                            w *= 0.0625
                        num += w * pred[k]
                        den += w
                    estimate = num / den
                    if rescale:
                        estimate = min(F64_MAX, max(-F64_MAX, estimate))
                pred[ISSUED_ARMS] = estimate
                code = _scale_forecasts(values=pred)
                issued_scale[t % issued_span, h, j] = code
                for k in range(ISSUED_ARMS):
                    current[k, h, j] = pred[k]
                    issued[t % issued_span, h, j, k] = pred[k]
                current[ISSUED_ARMS, h, j] = pred[ISSUED_ARMS]
        return current

    # ---- ensemble wrapper (same argument contract as echo.ensemble.step) --

    def ensemble_step(
        raw: npt.NDArray[np.float64],
        t: int,
        binary: npt.NDArray[np.bool_],
        hs: npt.NDArray[np.int64],
        width: int,
        stride: int,
        lr: float,
        half_life: float,
        risk_decay: float,
        gate: bool,
        fourier: npt.NDArray[np.float64],
        s: EnsembleState,
        adj: npt.NDArray[np.float64],
        lam: float = 0.0,
        fast_decay: float = 0.0,
        roles: npt.NDArray[np.uint8] | None = None,
        learn_weights: npt.NDArray[np.float64] | None = None,
    ) -> npt.NDArray[np.float32]:
        """Numba twin of :func:`echo.ensemble.step` (same signature, same order)."""
        eff_roles = _default_roles(binary=binary) if roles is None else roles
        use_lw = learn_weights is not None
        lw_arr = learn_weights if learn_weights is not None else np.ones(len(raw), dtype=np.float64)
        return _ensemble_fused(
            s_tuple=_pack_state(state=s),
            raw=raw,
            t=t,
            binary=binary,
            roles=eff_roles,
            hs=hs,
            width=width,
            stride=stride,
            lr=lr,
            half_life=half_life,
            risk_decay=risk_decay,
            gate=gate,
            fourier=fourier,
            adj=adj,
            lam=lam,
            fast_decay=fast_decay,
            learn_weights=lw_arr,
            use_lw=use_lw,
        )

    # ---- coupled layer (mirror of echo.coupled kernels) --------------------

    @_kernel
    def _softmin_grid(prof, scale_j):
        best_g = prof[0]
        for gi in range(1, len(SHRINK_GRID)):
            if prof[gi] < best_g:
                best_g = prof[gi]
        if prof[FULL_GAIN_INDEX] <= 1.01 * best_g or prof[-1] <= 1.001 * best_g:
            return 1.0
        temp_g = max(0.08 * best_g, 0.001 * scale_j, 1e-10)
        gn = 0.0
        gd = 0.0
        for gi in range(len(SHRINK_GRID)):
            wg = np.exp(max(-50.0, -(prof[gi] - best_g) / temp_g))
            gn += wg * SHRINK_GRID[gi]
            gd += wg
        return gn / gd

    @_kernel
    def _admit(cpl_tuple, raw, binary, roles, t, base_tuple, fus_tuple, use_fusion, input_mask):
        (
            buffer_,
            raw_count,
            clipped,
            quarantined,
            contexts,
            stamps,
            bases,
            bounds,
            issued,
            weights,
            precision,
            risk,
            counts,
            clock,
            current,
            labels,
            seed_buffer,
            seed_count,
            trusted_buffer,
            trusted_count,
            reference_scale,
            rejected_extreme,
            move_ratio,
            anchor_ring,
            gate_mae,
            gate_count,
            gate_clock,
            blended_ring,
            pending_buffer,
            pending_count,
            _ewma_fast,
            _ewma_slow,
            _forecast_ring,
        ) = cpl_tuple
        first = base_tuple[5]
        scale = base_tuple[6]
        base_low = base_tuple[7]
        base_high = base_tuple[8]
        xhat = fus_tuple[0]
        eq_weights = fus_tuple[3]
        eq_labels = fus_tuple[6]
        fus_ring = fus_tuple[7]
        fus_ring_stamps = fus_tuple[8]
        last_time = fus_tuple[12]
        step_speed = fus_tuple[13]
        eq_err = fus_tuple[15]
        eq_mad = fus_tuple[16]

        d = raw.shape[0]
        out = np.full(d, np.nan)
        locs = np.full(d, np.nan)
        mads = np.zeros(d)
        radii = np.zeros(d)
        absurds = np.zeros(d)
        spds = np.zeros(d)
        clean_in = np.zeros(d, np.bool_)
        peer_shift = np.zeros(d, np.bool_)
        ctrl_switched = np.zeros(d, np.bool_)

        for j in range(d):
            v = raw[j]
            rj = roles[j]
            if binary[j]:
                if np.isfinite(v) and (v == 0.0 or v == 1.0) and use_fusion and t >= 0:
                    max_lag = BIN_LAG_HI if rj == ROLE_CONTROL else 2
                    for lag in range(1, max_lag + 1):
                        at = t - lag
                        if at >= 0:
                            sl = at % RING_SPAN
                            if (
                                fus_ring_stamps[sl] == at
                                and np.isfinite(fus_ring[sl, j])
                                and fus_ring[sl, j] != v
                            ):
                                if rj == ROLE_CONTROL:
                                    ctrl_switched[j] = True
                                else:
                                    peer_shift[j] = True
                                break
                continue
            if rj == ROLE_CONTROL:
                if np.isfinite(v) and use_fusion and t >= 0:
                    span_c = 0.0
                    if np.isfinite(base_low[j]) and np.isfinite(base_high[j]):
                        diff_c = base_high[j] - base_low[j]
                        span_c = diff_c if diff_c > scale[j] else scale[j]
                    elif scale[j] > 0.0:
                        span_c = scale[j]
                    thresh = CONTROL_SWITCH_FRACTION * span_c
                    if thresh < CONTROL_SWITCH_FLOOR:
                        thresh = CONTROL_SWITCH_FLOOR
                    for lag in range(1, BIN_LAG_HI + 1):
                        at = t - lag
                        if at >= 0:
                            sl = at % RING_SPAN
                            if (
                                fus_ring_stamps[sl] == at
                                and np.isfinite(fus_ring[sl, j])
                                and abs(v - fus_ring[sl, j]) > thresh
                            ):
                                ctrl_switched[j] = True
                                break
                continue
            if seed_count[j] >= 21 and trusted_count[j] > 0:
                n = min(63, trusted_count[j])
                window = trusted_buffer[j, :n].copy()
                loc = _sample_median(values=window)
                mad63 = _sample_median(values=window, center=loc)
                ref_scale = reference_scale[j]
                spd_phys = (
                    min(F64_MAX, step_speed[j] * scale[j])
                    if (use_fusion and step_speed[j] > 0.0 and scale[j] > 0.0)
                    else 0.0
                )
                radius = max(12.0 * mad63, 4.0 * ref_scale, 8.0 * spd_phys, 1e-9)
                obs_span = (
                    (base_high[j] - base_low[j])
                    if (np.isfinite(base_low[j]) and np.isfinite(base_high[j]))
                    else 0.0
                )
                if obs_span < 0.0:
                    obs_span = 0.0
                data_scale = max(obs_span, 2.0 * mad63, abs(loc), 2.0 * spd_phys)
                if data_scale <= NO_SCALE_THRESHOLD:
                    absurd_cap = max(NO_SCALE_REJECTION_GAIN * ref_scale, NO_SCALE_REJECTION_FLOOR)
                else:
                    absurd_cap = max(
                        REJECTION_DATA_GAIN * data_scale,
                        REJECTION_REFERENCE_GAIN * ref_scale,
                        REJECTION_MAD_GAIN * mad63,
                        REJECTION_SPEED_GAIN * spd_phys,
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

        phi_e = np.zeros(d + 1)
        for j in range(d):
            v = raw[j]
            if not np.isfinite(v):
                continue
            rj = roles[j]
            if binary[j]:
                if v == 0.0 or v == 1.0:
                    out[j] = v
                else:
                    clipped[j] += 1
                continue
            raw_count[j] += 1
            if rj == ROLE_CONTROL:
                out[j] = v
                continue
            if rj == ROLE_SINK:
                if seed_count[j] < 21:
                    if abs(v) > 1e12:
                        rejected_extreme[j] += 1
                        clipped[j] += 1
                        continue
                    seed_buffer[j, 0] = v
                    seed_count[j] = 21
                    reference_scale[j] = _observation_scale(value=v)
                    trusted_buffer[j, 0] = v
                    trusted_count[j] = 1
                    for q in range(buffer_.shape[1]):
                        buffer_[j, q] = v
                    out[j] = v
                    continue
                loc = locs[j]
                absurd_cap = absurds[j]
                if abs(v - loc) > absurd_cap:
                    pending_count[j] = 0
                    rejected_extreme[j] += 1
                    clipped[j] += 1
                    continue
                pending_count[j] = 0
                ref_scale = reference_scale[j]
                mad63 = mads[j]
                new_ref = min(
                    F64_MAX,
                    max(ref_scale, REFERENCE_SCALE_FRACTION * abs(v), REFERENCE_MAD_GAIN * mad63),
                )
                if new_ref > ref_scale:
                    reference_scale[j] = new_ref
                buffer_[j, trusted_count[j] % 7] = v
                trusted_buffer[j, trusted_count[j] % 63] = v
                trusted_count[j] += 1
                out[j] = v
                continue
            if seed_count[j] < 21:
                sc = seed_count[j]
                seed_buffer[j, sc] = v
                sc += 1
                seed_count[j] = sc
                if sc < 7:
                    quarantined[j] += 1
                    continue
                sub = seed_buffer[j, :sc].copy()
                med = _sample_median(values=sub)
                mad = _sample_median(values=sub, center=med)
                scale0 = _observation_scale(value=med)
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
                        quarantined[j] += 1
                        continue
                reference_scale[j] = min(F64_MAX, max(scale0, REFERENCE_MAD_GAIN * mad))
                for k in range(sc):
                    if abs(sub[k] - med) <= tol:
                        trusted_buffer[j, trusted_count[j] % 63] = sub[k]
                        trusted_count[j] += 1
                seed_count[j] = 21
                init_val = v if early_ok else med
                for q in range(7):
                    buffer_[j, q] = init_val
                out[j] = init_val
                continue

            loc = locs[j]
            mad63 = mads[j]
            ref_scale = reference_scale[j]
            radius = radii[j]
            absurd_cap = absurds[j]
            spd_phys = spds[j]
            age = t - last_time[j] if (use_fusion and t >= 0 and last_time[j] >= 0) else 0
            if age >= 5:
                gap_base = ref_scale if ref_scale > 2.0 * spd_phys else 2.0 * spd_phys
                gap_allow = min(6.0, 0.5 * np.sqrt(age / 15.0)) * gap_base
                dist = abs(v - loc)
                if np.isfinite(xhat[j]):
                    d_x = abs(v - xhat[j])
                    if d_x < dist:
                        dist = d_x
                rejected = dist > radius + gap_allow
            else:
                rejected = abs(v - loc) > radius

            corroborated = False
            for k in range(d):
                if (
                    k != j
                    and _can_drive(src_role=roles[k], dst_role=rj)
                    and _edge_allowed(input_mask, j, k)
                    and (ctrl_switched[k] or peer_shift[k])
                ):
                    corroborated = True
                    break

            if (
                rejected
                and abs(v - loc) <= absurd_cap
                and corroborated
                and np.isfinite(base_low[j])
                and np.isfinite(base_high[j])
                and base_low[j] - ref_scale <= v <= base_high[j] + ref_scale
                and use_fusion
                and np.isfinite(xhat[j])
                and abs(v - xhat[j]) <= radius
            ):
                rejected = False

            eq_strong = False
            eq_mod = False
            if (
                use_fusion
                and (rejected or abs(v - loc) > max(3.0 * mad63, 0.15 * ref_scale))
                and abs(v - loc) <= absurd_cap
                and eq_labels[j] >= WARM_LABELS
                and eq_mad[j] > 1e-6
                and np.isfinite(first[j])
                and scale[j] > 0.0
            ):
                eq_skill = 1.0 - eq_err[j] / eq_mad[j]
                if eq_skill >= 0.45:
                    phi_e[0] = 1.0
                    n_clean = 0
                    for k in range(d):
                        phi_e[1 + k] = 0.0
                        rk = roles[k]
                        if (
                            k == j
                            or binary[k]
                            or rk == ROLE_CONTROL
                            or not _can_drive(src_role=rk, dst_role=rj)
                            or not _edge_allowed(input_mask, j, k)
                        ):
                            continue
                        if not (np.isfinite(first[k]) and scale[k] > 0.0):
                            continue
                        lv = raw[k] if clean_in[k] else xhat[k]
                        if clean_in[k]:
                            n_clean += 1
                        if np.isfinite(lv):
                            ze = (
                                _normalized_delta(value=lv, reference=first[k], scale=scale[k])
                                / 3.0
                            )
                            if ze > EQ_LIN_CAP:
                                ze = EQ_LIN_CAP
                            elif ze < -EQ_LIN_CAP:
                                ze = -EQ_LIN_CAP
                            phi_e[1 + k] = ze
                    if n_clean >= 1:
                        se = _dot(eq_weights[j], phi_e)
                        if se > EQ_LIN_CAP:
                            se = EQ_LIN_CAP
                        elif se < -EQ_LIN_CAP:
                            se = -EQ_LIN_CAP
                        z_eq = _physical_value(reference=first[j], scale=scale[j], offset=se * 3.0)
                        eq_strong, eq_mod = _equilibrium_support(
                            value=v,
                            location=loc,
                            equilibrium=z_eq,
                            skill=eq_skill,
                            radius=radius,
                            scale=scale[j],
                            error=eq_err[j],
                        )

            if rejected:
                if abs(v - loc) > absurd_cap:
                    pending_count[j] = 0
                    rejected_extreme[j] += 1
                    clipped[j] += 1
                    continue
                req_streak = 1 if eq_strong else (2 if (eq_mod or corroborated) else 5)
                pc = pending_count[j]
                if pc > 0:
                    p0 = pending_buffer[j, 0]
                    prev_p = pending_buffer[j, pc - 1]
                    same_side = (v > loc and p0 > loc) or (v < loc and p0 < loc)
                    step_ok = abs(v - prev_p) <= max(0.75 * abs(v - loc), 4.0 * ref_scale)
                    if not (same_side and step_ok):
                        pc = 0
                pending_buffer[j, pc] = v
                pc += 1
                if pc < req_streak:
                    pending_count[j] = pc
                    rejected_extreme[j] += 1
                    clipped[j] += 1
                    continue
                p_win = pending_buffer[j, :pc].copy()
                p_med = _sample_median(values=p_win)
                p_mad = _sample_median(values=p_win, center=p_med)
                jump = abs(p_med - loc)
                if pc >= 2 and p_mad > max(0.5 * jump, 4.0 * ref_scale):
                    for q in range(pc - 1):
                        pending_buffer[j, q] = pending_buffer[j, q + 1]
                    pending_count[j] = pc - 1
                    rejected_extreme[j] += 1
                    clipped[j] += 1
                    continue
                for q in range(pc):
                    trusted_buffer[j, q] = pending_buffer[j, q]
                trusted_count[j] = pc
                for q in range(7):
                    buffer_[j, q] = v
                new_scale = max(
                    ref_scale,
                    REFERENCE_SCALE_FRACTION * abs(p_med),
                    abs(_scaled_delta(value=p_med, reference=loc, factor=0.1)),
                )
                reference_scale[j] = new_scale
                pending_count[j] = 0
                out[j] = v
                continue

            pending_count[j] = 0
            new_ref = min(
                F64_MAX,
                max(ref_scale, REFERENCE_SCALE_FRACTION * abs(v), REFERENCE_MAD_GAIN * mad63),
            )
            if new_ref > ref_scale:
                ref_scale = new_ref
                reference_scale[j] = ref_scale
            tc = trusted_count[j]
            buffer_[j, tc % 7] = v
            med = _sample_median(values=buffer_[j])
            mad = _sample_median(values=buffer_[j], center=med)
            r_clip = max(6.0 * mad, 3.0 * mad63, 0.15 * ref_scale, 4.0 * spd_phys)
            ramp_ok = False
            if abs(v - med) > r_clip and corroborated and age <= 2 and tc >= 2:
                prev1 = trusted_buffer[j, (tc - 1) % 63]
                prev2 = trusted_buffer[j, (tc - 2) % 63]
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
                for q in range(7):
                    buffer_[j, q] = v
                admitted = v
            else:
                admitted = max(med - r_clip, min(med + r_clip, v))
                if admitted != v:
                    clipped[j] += 1
            trusted_buffer[j, tc % 63] = v
            trusted_count[j] = tc + 1
            out[j] = admitted
        return out

    @_kernel
    def _compute_trust_nb(
        j,
        rj,
        d,
        roles,
        sc_j,
        span_j,
        has_rate,
        has_eq,
        shadow_count,
        shadow_err,
        shadow_frz,
        shadow_noise,
        eq_err,
        eq_mad,
        rate_weights,
        rate_precision,
        step_speed,
        dist_scale,
        dist_count,
        input_mask,
    ):
        if shadow_count[j] < SHADOW_WARM:
            return 1.0
        sh_frz = shadow_frz[j]
        sh_trust = 0.0
        if sh_frz > 1e-9:
            sh_skill = 1.0 - shadow_err[j] / sh_frz
            if sh_skill > 0.0:
                sh_trust = 1.0 if sh_skill >= SHADOW_FULL_SKILL else (sh_skill / SHADOW_FULL_SKILL)
        eq_trust = 0.0
        if has_eq and eq_mad[j] > 1e-6:
            eq_sk_now = 1.0 - eq_err[j] / eq_mad[j]
            if eq_sk_now > 0.58:
                eq_trust = 1.0 if eq_sk_now >= 0.70 else ((eq_sk_now - 0.58) / 0.12)
        trust = sh_trust if sh_trust > eq_trust else eq_trust
        if (
            trust < 1.0
            and rj == ROLE_STATE
            and has_rate
            and span_j > 1e-9
            and shadow_err[j] < 0.25 * span_j
        ):
            p0 = rate_precision[j, 1 + j, 1 + j]
            if p0 > 1e-12:
                sh_base = shadow_noise[j] if shadow_noise[j] > 0.0 else shadow_err[j]
                sh_rate = (SHADOW_SIGMA_SCALE * sh_base) / sc_j
                ds_n = (dist_scale[j] / sc_j) if dist_count[j] > 0 else 0.0
                sig_n = step_speed[j]
                if ds_n > sig_n:
                    sig_n = ds_n
                if sh_rate > sig_n:
                    sig_n = sh_rate
                if sig_n < DIST_SCALE_FLOOR:
                    sig_n = DIST_SCALE_FLOOR
                max_z = 0.0
                ctrl_cols = np.empty(2 * d, dtype=np.int64)
                n_cc = 0
                for k in range(d):
                    if (
                        k != j
                        and roles[k] == ROLE_CONTROL
                        and _can_drive(src_role=ROLE_CONTROL, dst_role=rj)
                        and _edge_allowed(input_mask, j, k)
                    ):
                        c1 = 1 + k
                        p_c1 = rate_precision[j, c1, c1]
                        if p_c1 > 1e-12 and p_c1 < 0.99 * p0:
                            ctrl_cols[n_cc] = c1
                            n_cc += 1
                            if p_c1 < 0.5 * p0:
                                z_c1 = abs(rate_weights[j, c1]) / (sig_n * np.sqrt(p_c1))
                                if z_c1 > max_z:
                                    max_z = z_c1
                        c2 = 1 + d + k
                        p_c2 = rate_precision[j, c2, c2]
                        if p_c2 > 1e-12 and p_c2 < 0.99 * p0:
                            ctrl_cols[n_cc] = c2
                            n_cc += 1
                            if p_c2 < 0.5 * p0:
                                z_c2 = abs(rate_weights[j, c2]) / (sig_n * np.sqrt(p_c2))
                                if z_c2 > max_z:
                                    max_z = z_c2
                if n_cc >= 2:
                    cl_idx = np.empty(n_cc, dtype=np.int64)
                    cl_u = np.empty(n_cc, dtype=np.float64)
                    for ia in range(n_cc):
                        ca = ctrl_cols[ia]
                        wa = rate_weights[j, ca]
                        if wa == 0.0:
                            continue
                        pa = rate_precision[j, ca, ca]
                        sqrt_pa = np.sqrt(pa)
                        cl_idx[0] = ca
                        ua = wa / pa
                        cl_u[0] = ua
                        u_max = abs(ua)
                        m_cl = 1
                        for ib in range(n_cc):
                            if ib == ia:
                                continue
                            cb = ctrl_cols[ib]
                            wb = rate_weights[j, cb]
                            if wb == 0.0:
                                continue
                            pab = rate_precision[j, ca, cb]
                            same_sign = (wa > 0.0 and wb > 0.0) or (wa < 0.0 and wb < 0.0)
                            if (same_sign and pab >= 0.0) or (not same_sign and pab <= 0.0):
                                continue
                            pb = rate_precision[j, cb, cb]
                            if abs(pab) >= 0.15 * sqrt_pa * np.sqrt(pb):
                                cl_idx[m_cl] = cb
                                ub = wb / pb
                                cl_u[m_cl] = ub
                                aub = abs(ub)
                                if aub > u_max:
                                    u_max = aub
                                m_cl += 1
                        if m_cl >= 2 and u_max > 0.0 and np.isfinite(u_max):
                            num = 0.0
                            v2 = 0.0
                            q = 0.0
                            for ii in range(m_cl):
                                ci = cl_idx[ii]
                                vi = cl_u[ii] / u_max
                                num += vi * rate_weights[j, ci]
                                v2 += vi * vi
                                q += vi * vi * rate_precision[j, ci, ci]
                                for ij in range(ii + 1, m_cl):
                                    cj = cl_idx[ij]
                                    vj = cl_u[ij] / u_max
                                    q += 2.0 * vi * vj * rate_precision[j, ci, cj]
                            if (
                                q > 0.0
                                and np.isfinite(q)
                                and np.isfinite(num)
                                and q < 0.5 * p0 * v2
                            ):
                                z_cl = num / (sig_n * np.sqrt(q))
                                if z_cl > max_z:
                                    max_z = z_cl
                if max_z > 6.0:
                    ctrl_trust = 1.0 if max_z >= 8.0 else ((max_z - 6.0) / 2.0)
                    err_frac = shadow_err[j] / span_j
                    if err_frac > 0.15:
                        ctrl_trust *= (0.25 - err_frac) / 0.10
                    if ctrl_trust > trust:
                        trust = ctrl_trust
        return trust

    @_kernel
    def _fusion_step(
        fus_tuple,
        safe,
        t,
        binary,
        roles,
        first,
        scale,
        low,
        high,
        learn_weights,
        use_lw,
        input_mask,
    ):
        (
            xhat,
            rate_weights,
            rate_precision,
            eq_weights,
            eq_precision,
            rate_labels,
            eq_labels,
            ring,
            ring_stamps,
            phi_acc,
            dt_acc,
            last_obs,
            last_time,
            step_speed,
            obs_mean,
            eq_err,
            eq_mad,
            shadow_xhat,
            shadow_anchor,
            shadow_age,
            shadow_err,
            shadow_frz,
            shadow_count,
            shadow_long_xhat,
            shadow_long_age,
            shadow_age_err,
            shadow_age_count,
            dist_prob,
            dist_drift,
            dist_scale,
            dist_count,
            dist_cusum_pos,
            dist_cusum_neg,
            dist_bias,
            shadow_noise,
        ) = fus_tuple
        d = safe.shape[0]
        nf_r = 2 * d + 2
        own_pos = nf_r - 1
        nf_e = d + 1
        forget_r = np.exp(-np.log(2.0) / RATE_HALF_LIFE)
        forget_e = np.exp(-np.log(2.0) / EQ_HALF_LIFE)

        live = np.empty(d, dtype=np.float64)
        fresh_real = np.zeros(d, dtype=np.bool_)
        for j in range(d):
            v = safe[j]
            if np.isfinite(v):
                if not np.isfinite(xhat[j]):
                    xhat[j] = v
                    last_obs[j] = v
                    last_time[j] = t
                elif last_time[j] >= 0 and (t - last_time[j]) > VEL_LAG:
                    lt_j = last_time[j]
                    for sl in range(RING_SPAN):
                        if ring_stamps[sl] > lt_j:
                            ring[sl, j] = v
            live[j] = v if np.isfinite(v) else xhat[j]
            if not binary[j] and roles[j] != ROLE_CONTROL and np.isfinite(live[j]):
                fresh_real[j] = np.isfinite(v) or (
                    last_time[j] >= 0 and (t - last_time[j]) <= FRESH_AGE
                )

        prev_t = t - VEL_LAG
        prev_slot = prev_t % RING_SPAN
        has_prev = prev_t >= 0 and ring_stamps[prev_slot] == prev_t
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
                        if ring_stamps[sl] == at and np.isfinite(ring[sl, j]):
                            bsum += ring[sl, j]
                            bcnt += 1
                blag_all[j] = (bsum / bcnt) if bcnt > 0 else (lv if np.isfinite(lv) else 0.0)
            elif np.isfinite(first[j]) and scale[j] > 0.0:
                rj_f = roles[j]
                if rj_f == ROLE_CONTROL:
                    has_lohi_j = np.isfinite(low[j]) and np.isfinite(high[j])
                    rng_ctrl = min(F64_MAX, high[j] - low[j]) if has_lohi_j else 0.0
                    ctrl_scale = rng_ctrl if rng_ctrl > scale[j] else scale[j]
                    feat_scale[j] = ctrl_scale
                    if np.isfinite(lv):
                        z_all[j] = 3.0 * np.arcsinh(
                            (_normalized_delta(value=lv, reference=first[j], scale=ctrl_scale))
                            / 3.0
                        )
                        ze_all[j] = 0.0
                        if has_prev and np.isfinite(ring[prev_slot, j]):
                            dz_all[j] = np.arcsinh(
                                _normalized_delta(
                                    value=lv, reference=ring[prev_slot, j], scale=ctrl_scale
                                )
                            )
                else:
                    sc_j_raw = scale[j]
                    fi_j_raw = first[j]
                    fs_j = sc_j_raw
                    knee_j = 1.0
                    if np.isfinite(low[j]) and np.isfinite(high[j]):
                        if rj_f == ROLE_EXOGENOUS:
                            cand_fs = min(F64_MAX, high[j] - low[j]) / 3.0
                            if cand_fs > fs_j:
                                fs_j = cand_fs
                        else:
                            dev_hi = min(F64_MAX, abs(high[j] - fi_j_raw))
                            dev_lo = min(F64_MAX, abs(fi_j_raw - low[j]))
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
                        u_j = _normalized_delta(value=lv, reference=fi_j_raw, scale=fs_j)
                        z_all[j] = (knee_j / 3.0) * np.arcsinh(u_j / knee_j)
                        eq_sc_j = fs_j if rj_f == ROLE_EXOGENOUS else sc_j_raw
                        ze = _normalized_delta(value=lv, reference=fi_j_raw, scale=eq_sc_j) / 3.0
                        if ze > EQ_LIN_CAP:
                            ze = EQ_LIN_CAP
                        elif ze < -EQ_LIN_CAP:
                            ze = -EQ_LIN_CAP
                        ze_all[j] = ze
                        if has_prev and np.isfinite(ring[prev_slot, j]):
                            dz_raw = np.arcsinh(
                                _normalized_delta(
                                    value=lv, reference=ring[prev_slot, j], scale=fs_j
                                )
                            )
                            if (
                                rj_f == ROLE_EXOGENOUS
                                and np.isfinite(low[j])
                                and np.isfinite(high[j])
                                and fs_j > sc_j_raw
                                and (
                                    (lv >= high[j] and dz_raw > 0.0)
                                    or (lv <= low[j] and dz_raw < 0.0)
                                )
                            ):
                                exo_expand_ch[j] = abs(dz_raw)
                                if abs(dz_raw) > EXO_EXPAND_GATE:
                                    z_all[j] = 0.0
                                    dz_all[j] = 0.0
                                else:
                                    dz_all[j] = dz_raw
                            else:
                                dz_all[j] = dz_raw

        phi_r = np.zeros(nf_r, dtype=np.float64)
        phi_e = np.zeros(nf_e, dtype=np.float64)
        avg_phi = np.empty(nf_r, dtype=np.float64)
        dphi_ctrl = np.zeros(nf_r, dtype=np.float64)
        phi_nov = np.zeros(nf_r, dtype=np.float64)
        phi_bar = np.zeros(nf_r, dtype=np.float64)
        e_flip = np.zeros(nf_r, dtype=np.float64)

        for j in range(d):
            v = safe[j]
            rj = roles[j]
            if binary[j] or rj == ROLE_CONTROL:
                if np.isfinite(v):
                    xhat[j] = v
                    last_obs[j] = v
                    last_time[j] = t
                continue
            if not np.isfinite(xhat[j]) or not np.isfinite(first[j]) or scale[j] <= 0.0:
                continue

            sc_j = scale[j]
            fs_j = feat_scale[j]
            ps_j = fs_j if rj == ROLE_EXOGENOUS else sc_j
            knee_j = asinh_knee[j]
            fi_j = first[j]
            xh_j = xhat[j]
            has_lohi = np.isfinite(low[j]) and np.isfinite(high[j])
            rng_j = (high[j] - low[j]) if has_lohi else 0.0
            span_j = rng_j if rng_j > sc_j else sc_j

            has_ctrl_driver = False
            ctrl_cap_n = 0.0
            max_ctrl_gain = 0.0
            for k in range(d):
                if (
                    k != j
                    and roles[k] == ROLE_CONTROL
                    and _can_drive(src_role=ROLE_CONTROL, dst_role=rj)
                    and _edge_allowed(input_mask, j, k)
                    and np.isfinite(live[k])
                ):
                    has_ctrl_driver = True
                    w1 = rate_weights[j, 1 + k]
                    w2 = rate_weights[j, 1 + d + k]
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
                span_n = _normalized_delta(value=high[j], reference=low[j], scale=sc_j)
            max_span_cap = 0.5 * span_n
            if max_span_cap < MAX_RATE_SCALE:
                max_span_cap = MAX_RATE_SCALE
            speed_cap_n = 3.5 * step_speed[j]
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

            phi_r[0] = 1.0
            phi_e[0] = 1.0
            n_fresh_other = 0
            n_other_real = 0
            for k in range(d):
                rk = roles[k]
                if (
                    k == j
                    or not np.isfinite(live[k])
                    or not _can_drive(src_role=rk, dst_role=rj)
                    or not _edge_allowed(input_mask, j, k)
                ):
                    phi_r[1 + k] = 0.0
                    phi_r[1 + d + k] = 0.0
                    phi_e[1 + k] = 0.0
                    continue
                lv = live[k]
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
                        ps_k = feat_scale[k] if rk == ROLE_EXOGENOUS else scale[k]
                        fi_k = first[k]
                        if (
                            abs(fi_k - fi_j) <= 10.0 * ps_j
                            and ps_k <= 5.0 * ps_j
                            and ps_j <= 5.0 * ps_k
                        ):
                            phi_r[1 + k] = (
                                np.arcsinh(
                                    _normalized_delta(value=lv, reference=xh_j, scale=ps_j)
                                )
                                / 3.0
                            )
                        else:
                            phi_r[1 + k] = z_all[k]
                    else:
                        phi_r[1 + k] = 0.0
                    phi_r[1 + d + k] = dz_all[k]
                    phi_e[1 + k] = ze_all[k]
            phi_r[own_pos] = (knee_j / 3.0) * np.arcsinh(
                _normalized_delta(value=xh_j, reference=fi_j, scale=fs_j) / knee_j
            )

            rate = 0.0
            if rate_labels[j] >= WARM_LABELS:
                acc = 0.0
                for k in range(nf_r):
                    wk = rate_weights[j, k]
                    if k == own_pos and wk > -MIN_DAMP:
                        wk = -MIN_DAMP
                    acc += wk * phi_r[k]
                rate = acc * sc_j
                cap = rate_cap_n * sc_j
                if rate > cap:
                    rate = cap
                elif rate < -cap:
                    rate = -cap

            z_eq = xh_j
            has_eq = False
            pred_e = 0.0
            if eq_labels[j] >= WARM_LABELS and n_fresh_other >= 1:
                se = _dot(w=eq_weights[j], x=phi_e)
                if se > EQ_LIN_CAP:
                    se = EQ_LIN_CAP
                elif se < -EQ_LIN_CAP:
                    se = -EQ_LIN_CAP
                pred_e = se
                z_eq = _physical_value(reference=fi_j, scale=sc_j, offset=se * 3.0)
                has_eq = True

            for k in range(nf_r):
                phi_acc[j, k] += phi_r[k]
            dt_acc[j] += 1

            lo_mult = 1.0
            hi_mult = 1.0
            if (
                has_lohi
                and rng_j > 0.0
                and rate_labels[j] >= WARM_LABELS
                and np.isfinite(obs_mean[j])
            ):
                pos = (obs_mean[j] - low[j]) / rng_j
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
            lo_b = low[j] - 4.0 * sc_j * lo_mult if np.isfinite(low[j]) else xh_j - 4.0 * sc_j
            hi_b = high[j] + 4.0 * sc_j * hi_mult if np.isfinite(high[j]) else xh_j + 4.0 * sc_j

            eq_pull = 0.0
            eq_skill = 0.0
            if has_eq:
                if z_eq < lo_b:
                    z_eq = lo_b
                elif z_eq > hi_b:
                    z_eq = hi_b
                if eq_mad[j] > 1e-6:
                    eq_skill = 1.0 - eq_err[j] / eq_mad[j]
                    if eq_skill < 0.0:
                        eq_skill = 0.0
                    elif eq_skill > 1.0:
                        eq_skill = 1.0
                elif eq_labels[j] < 15:
                    eq_skill = 0.5
                step_frac = (step_speed[j] * sc_j) / span_j
                speed_ratio = step_frac / REF_STEP_FRAC
                if speed_ratio < 1.0:
                    speed_ratio = 1.0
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
                ctrl_w = 0.0
                other_w = 0.0
                for k in range(d):
                    rk = roles[k]
                    if (
                        k == j
                        or not _can_drive(src_role=rk, dst_role=rj)
                        or not _edge_allowed(input_mask, j, k)
                    ):
                        continue
                    w_mag = abs(rate_weights[j, 1 + k]) + abs(rate_weights[j, 1 + d + k])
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
                    if shadow_count[j] >= SHADOW_WARM and shadow_err[j] > 1e-9:
                        eq_mae_phys = 3.0 * sc_j * eq_err[j]
                        adv = 1.0 - eq_mae_phys / shadow_err[j]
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
                lw_caller = learn_weights[j] if use_lw else 1.0
                if not (lw_caller > 0.0):  # NaN or <= 0 learn weight: frozen (no update)
                    lw_caller = 0.0
                dt = dt_acc[j]
                if dt > MAX_TRAIN_DT:
                    dist_cusum_pos[j] = 0.0
                    dist_cusum_neg[j] = 0.0
                p_new = dist_prob[j]
                relax_rate_cap = False
                mixed_onset = False
                nov_hold = False
                if (
                    rj == ROLE_STATE
                    and rate_labels[j] >= WARM_LABELS
                    and shadow_count[j] >= SHADOW_WARM
                    and 1 <= dt <= MAX_TRAIN_DT
                    and np.isfinite(last_obs[j])
                ):
                    avg_rate_n_d = _normalized_rate(
                        value=v, reference=last_obs[j], dt=dt, scale=sc_j
                    )
                    obs_rate_n = avg_rate_n_d
                    if obs_rate_n > rate_cap_n:
                        obs_rate_n = rate_cap_n
                    elif obs_rate_n < -rate_cap_n:
                        obs_rate_n = -rate_cap_n
                    pred_rate_n = 0.0
                    for k in range(nf_r):
                        # Divide (not multiply by 1/dt) to round exactly like numpy.
                        ap_k = phi_acc[j, k] / dt
                        avg_phi[k] = ap_k
                        wk = rate_weights[j, k]
                        if k == own_pos and wk > -MIN_DAMP:
                            wk = -MIN_DAMP
                        pred_rate_n += wk * ap_k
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
                    scale_floor = DIST_SCALE_SPEED_FRACTION * step_speed[j] * dist_sc
                    capped_ctrl_gain = rate_cap_n if max_ctrl_gain > rate_cap_n else max_ctrl_gain
                    ctrl_scale_floor = DIST_SCALE_CTRL_FRACTION * capped_ctrl_gain * dist_sc
                    if ctrl_scale_floor > scale_floor:
                        scale_floor = ctrl_scale_floor
                    if DIST_SCALE_FLOOR * dist_sc > scale_floor:
                        scale_floor = DIST_SCALE_FLOOR * dist_sc
                    if dist_count[j] == 0:
                        dist_scale[j] = min(F64_MAX, max(abs_innov, scale_floor) * dist_unit)
                        dist_count[j] = 1
                    else:
                        sigma0 = dist_scale[j] / dist_unit
                        if scale_floor > sigma0:
                            sigma0 = scale_floor
                        tol_abs = DIST_PRED_RATE_TOL * abs(pred_rate_n * dist_sc)
                        sigma0 = _safe_hypot(a=sigma0, b=tol_abs)
                        p_prev = dist_prob[j]
                        r_u = _active_ctrl_novelty_nb(
                            P=rate_precision[j],
                            avg_phi=avg_phi,
                            phi_nov=phi_nov,
                            roles=roles,
                            rj=rj,
                            j=j,
                            d=d,
                            input_mask=input_mask,
                        )
                        if p_prev < DIST_ACTIVE:
                            r_u_off = _inactive_binary_ctrl_novelty_nb(
                                P=rate_precision[j],
                                avg_phi=avg_phi,
                                phi_bar=phi_bar,
                                e_flip=e_flip,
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
                                input_mask=input_mask,
                            )
                            if r_u_off > 0.0:
                                r_u_off_sd = np.sqrt(r_u_off)
                                if r_u_off_sd > r_u:
                                    r_u = r_u_off_sd
                        if r_u > 0.0:
                            ep_j = max_ctrl_gain * dist_sc
                            pr_abs = abs(pred_rate_n * dist_sc)
                            if pr_abs > ep_j:
                                ep_j = pr_abs
                            sp2 = 2.0 * step_speed[j] * dist_sc
                            if sp2 > ep_j:
                                ep_j = sp2
                            spn = 0.01 * (
                                span_j / dist_unit if np.isfinite(span_j) else span_n * dist_sc
                            )
                            if spn > ep_j:
                                ep_j = spn
                            sig_nov = CTRL_NOVELTY_GAIN * ep_j * r_u
                            sigma0 = _safe_hypot(a=sigma0, b=sig_nov)
                            nov_hold = r_u > CTRL_NOVELTY_HOLD
                        exo_expand = 0.0
                        for k in range(d):
                            if (
                                roles[k] == ROLE_EXOGENOUS
                                and _can_drive(src_role=ROLE_EXOGENOUS, dst_role=rj)
                                and _edge_allowed(input_mask, j, k)
                            ):
                                ad = exo_expand_ch[k]
                                if ad > exo_expand:
                                    exo_expand = ad
                        if exo_expand > 0.0:
                            ep_e = 2.0 * step_speed[j] * dist_sc
                            spn_e = 0.01 * (
                                span_j / dist_unit if np.isfinite(span_j) else span_n * dist_sc
                            )
                            if spn_e > ep_e:
                                ep_e = spn_e
                            sig_exo = EXO_EXPAND_GAIN * ep_e * exo_expand
                            sigma0 = _safe_hypot(a=sigma0, b=sig_exo)
                            if exo_expand > CTRL_NOVELTY_HOLD:
                                nov_hold = True
                        if p_prev < DIST_ACTIVE:
                            p0 = rate_precision[j, 1 + j, 1 + j]
                            if p0 > 1e-12:
                                norm2 = 0.0
                                for k in range(d):
                                    dphi_ctrl[1 + k] = 0.0
                                    if (
                                        roles[k] == ROLE_CONTROL
                                        and _can_drive(src_role=ROLE_CONTROL, dst_role=rj)
                                        and _edge_allowed(input_mask, j, k)
                                    ):
                                        if binary[k]:
                                            diff_c = avg_phi[1 + k] - avg_phi[1 + d + k]
                                        else:
                                            diff_c = avg_phi[1 + d + k]
                                        if abs(diff_c) > 1e-6:
                                            dphi_ctrl[1 + k] = diff_c
                                            norm2 += diff_c * diff_c
                                if norm2 > 1e-12:
                                    q_ctrl = _quad_form_nb(P=rate_precision[j], x=dphi_ctrl)
                                    if q_ctrl > 0.0:
                                        q_norm = q_ctrl / p0
                                        sig_vis = (
                                            DIST_CTRL_VIS_GAIN
                                            * step_speed[j]
                                            * dist_sc
                                            * np.sqrt(q_norm)
                                        )
                                        sigma0 = _safe_hypot(a=sigma0, b=sig_vis)
                                        novelty_floor = DIST_CTRL_NOVELTY * norm2
                                        excess = q_norm - novelty_floor
                                        if excess > 0.0:
                                            relax_rate_cap, mixed_onset = _control_onset_nb(
                                                P=rate_precision[j],
                                                weights=rate_weights[j],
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
                                                * np.sqrt(excess)
                                            )
                                            sigma0 = _safe_hypot(a=sigma0, b=sig_epi)
                        c_pos = dist_cusum_pos[j]
                        c_neg = dist_cusum_neg[j]
                        z_in = (innov - dist_bias[j] / dist_unit) / sigma0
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
                        dist_cusum_pos[j] = c_pos
                        dist_cusum_neg[j] = c_neg
                        c_max = c_pos if c_pos >= c_neg else c_neg
                        c_sign = 1.0 if c_pos >= c_neg else -1.0
                        cusum_active = c_max >= DIST_CUSUM_ALARM
                        flat_disagree = False
                        if (
                            dt == 1
                            and has_eq
                            and eq_skill >= DIST_FLAT_MIN_EQ_SKILL
                            and v == last_obs[j]
                            and t >= RING_SPAN - 2
                        ):
                            avf = abs(v)
                            tol_fl = 1e-12 * (avf if avf > sc_j else sc_j)
                            flat_ring = True
                            for lag_fl in range(1, RING_SPAN - 1):
                                at_fl = t - lag_fl
                                sl_fl = at_fl % RING_SPAN
                                if ring_stamps[sl_fl] != at_fl or not (
                                    abs(ring[sl_fl, j] - v) <= tol_fl
                                ):
                                    flat_ring = False
                                    break
                            if flat_ring and np.isfinite(z_eq):
                                flat_err_n = abs(
                                    _normalized_delta(value=v, reference=z_eq, scale=sc_j)
                                )
                                flat_thresh_n = DIST_FLAT_EQ_MULT * (3.0 * eq_err[j])
                                span_floor_n = DIST_FLAT_SPAN_FRAC * span_n
                                if span_floor_n > flat_thresh_n:
                                    flat_thresh_n = span_floor_n
                                if (
                                    np.isfinite(flat_err_n)
                                    and np.isfinite(flat_thresh_n)
                                    and flat_err_n > flat_thresh_n
                                ):
                                    flat_disagree = True
                                    c_sign = 1.0 if v >= z_eq else -1.0
                                    if c_sign > 0.0:
                                        if c_pos < DIST_CUSUM_ALARM:
                                            c_pos = DIST_CUSUM_ALARM
                                        dist_cusum_pos[j] = c_pos
                                    else:
                                        if c_neg < DIST_CUSUM_ALARM:
                                            c_neg = DIST_CUSUM_ALARM
                                        dist_cusum_neg[j] = c_neg
                                    c_max = c_pos if c_pos >= c_neg else c_neg
                                    cusum_active = True

                        revisit = False
                        if v != last_obs[j]:
                            tol_rv = 1e-9 * sc_j
                            for lag_rv in range(dt + 1, RING_SPAN):
                                at_rv = t - lag_rv
                                if at_rv < 0:
                                    break
                                sl_rv = at_rv % RING_SPAN
                                if (
                                    ring_stamps[sl_rv] == at_rv
                                    and abs(ring[sl_rv, j] - v) <= tol_rv
                                ):
                                    revisit = True
                                    break
                        sigma1 = 2.0 * sigma0
                        p_prior = p_prev * DIST_P_STAY_ON + (1.0 - p_prev) * DIST_P_ONSET
                        if p_prior < 1e-6:
                            p_prior = 1e-6
                        elif p_prior > 1.0 - 1e-6:
                            p_prior = 1.0 - 1e-6
                        d_hat = dist_drift[j] / dist_unit
                        if cusum_active and p_prev < DIST_ACTIVE and d_hat * c_sign <= 0.0:
                            d_hat = innov if innov * c_sign > 0.0 else 0.0
                        elif (
                            p_prev < DIST_REVISIT_MIN_PROB
                            and abs_innov > 2.5 * sigma0
                            and innov * d_hat <= 0.0
                        ):
                            d_hat = 0.5 * innov
                        ll0 = -np.log(2.0 * sigma0) - abs_innov / sigma0
                        if not cusum_active and abs_innov <= 2.2 * sigma0 and p_prev < DIST_ACTIVE:
                            ll1 = -np.log(2.0 * sigma1) - abs_innov / sigma1 - 2.5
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
                            elif (
                                not revisit
                                and p_prev >= DIST_DRIFT_MIN_PROB
                                and d_hat * innov > 0.0
                            ):
                                d_cand = d_hat
                            else:
                                d_cand = d_hat if cusum_active else 0.7 * innov
                            if oppose_dither:
                                ll1 = -np.log(2.0 * sigma1) - abs(innov - d_cand) / sigma0
                            else:
                                ll1 = -np.log(2.0 * sigma1) - abs(innov - d_cand) / sigma1
                            if p_prev < DIST_ACTIVE and not cusum_active:
                                ll1 -= 1.5
                        llr = ll1 - ll0
                        if (
                            (cusum_active and p_prev < DIST_ACTIVE) or flat_disagree
                        ) and llr < DIST_LLR_ONSET:
                            llr = DIST_LLR_ONSET
                        llr_hi = DIST_LLR_ONSET if p_prev < DIST_ACTIVE else DIST_LLR_ACTIVE
                        if llr > llr_hi:
                            llr = llr_hi
                        elif llr < DIST_LLR_MIN:
                            llr = DIST_LLR_MIN
                        diff = (np.log(1.0 - p_prior) - np.log(p_prior)) - llr
                        if diff > DIST_LOGIT_LIMIT:
                            diff = DIST_LOGIT_LIMIT
                        elif diff < -DIST_LOGIT_LIMIT:
                            diff = -DIST_LOGIT_LIMIT
                        p_new = 1.0 / (1.0 + np.exp(diff))
                        dist_prob[j] = p_new
                        if p_prev >= DIST_ACTIVE and p_new < DIST_ACTIVE:
                            dist_cusum_pos[j] = 0.0
                            dist_cusum_neg[j] = 0.0
                        drift = (
                            (1.0 - DIST_DRIFT_ALPHA) * d_hat + DIST_DRIFT_ALPHA * innov
                            if p_new >= DIST_DRIFT_MIN_PROB
                            else DIST_DRIFT_DECAY * d_hat
                        )
                        dist_drift[j] = min(F64_MAX, max(-F64_MAX, drift * dist_unit))
                        if (
                            p_new < DIST_ACTIVE
                            and c_max < 0.5 * DIST_CUSUM_ALARM
                            and lw_caller > 0.0
                        ):
                            sc_in = (
                                abs_innov
                                if abs_innov <= DIST_SCALE_CLIP * sigma0
                                else DIST_SCALE_CLIP * sigma0
                            )
                            cur_dist_sc = dist_scale[j] / dist_unit
                            r_lo = v
                            r_hi = v
                            for rs in range(RING_SPAN):
                                rv = ring[rs, j]
                                if np.isfinite(rv):
                                    if rv < r_lo:
                                        r_lo = rv
                                    if rv > r_hi:
                                        r_hi = rv
                            if (r_hi - r_lo) > 0.0 or sc_in > cur_dist_sc:
                                cur_sc = (1.0 - DIST_SCALE_ALPHA) * cur_dist_sc + (
                                    DIST_SCALE_ALPHA * sc_in
                                )
                                dist_scale[j] = min(F64_MAX, max(cur_sc, scale_floor) * dist_unit)
                        b_cur = dist_bias[j] / dist_unit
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
                            dist_bias[j] = min(F64_MAX, max(-F64_MAX, bias * dist_unit))
                        dist_count[j] += 1
                auto_lw = _dist_lw(p=p_new)
                eff_lw = lw_caller * auto_lw

                if eff_lw > 0.0 and rate_labels[j] >= WARM_LABELS:
                    sh_j = shadow_xhat[j]
                    sh_a = shadow_anchor[j]
                    sh_age = shadow_age[j]
                    if not np.isfinite(sh_j) or not np.isfinite(sh_a) or sh_age <= 0:
                        shadow_xhat[j] = v
                        shadow_anchor[j] = v
                        shadow_age[j] = 1
                    else:
                        sh_acc = 0.0
                        for k in range(nf_r):
                            wk = rate_weights[j, k]
                            if k == own_pos:
                                if wk > -MIN_DAMP:
                                    wk = -MIN_DAMP
                                sh_acc += wk * (
                                    (knee_j / 3.0)
                                    * np.arcsinh(
                                        _normalized_delta(value=sh_j, reference=fi_j, scale=fs_j)
                                        / knee_j
                                    )
                                )
                            elif 1 <= k <= d:
                                ck = k - 1
                                rck = roles[ck]
                                if (
                                    ck != j
                                    and not binary[ck]
                                    and rck != ROLE_CONTROL
                                    and _can_drive(src_role=rck, dst_role=rj)
                                    and _edge_allowed(input_mask, j, ck)
                                    and np.isfinite(live[ck])
                                    and np.isfinite(first[ck])
                                    and scale[ck] > 0.0
                                    and abs(first[ck] - fi_j) <= 10.0 * ps_j
                                    and (
                                        feat_scale[ck] if rck == ROLE_EXOGENOUS else scale[ck]
                                    )
                                    <= 5.0 * ps_j
                                    and ps_j
                                    <= 5.0
                                    * (
                                        feat_scale[ck] if rck == ROLE_EXOGENOUS else scale[ck]
                                    )
                                ):
                                    sh_acc += wk * (
                                        np.arcsinh(
                                            _normalized_delta(
                                                value=live[ck], reference=sh_j, scale=ps_j
                                            )
                                        )
                                        / 3.0
                                    )
                                else:
                                    sh_acc += wk * phi_r[k]
                            else:
                                sh_acc += wk * phi_r[k]
                        sh_rate = sh_acc * sc_j
                        cap = rate_cap_n * sc_j
                        if sh_rate > cap:
                            sh_rate = cap
                        elif sh_rate < -cap:
                            sh_rate = -cap
                        sh_nx = min(F64_MAX, max(-F64_MAX, sh_j + sh_rate))
                        if has_eq and eq_pull > 0.0:
                            sh_nx = _linear_value(start=sh_nx, end=z_eq, fraction=eq_pull)
                        if sh_nx < lo_b:
                            sh_nx = lo_b
                        elif sh_nx > hi_b:
                            sh_nx = hi_b
                        if sh_age >= SHADOW_MIN_AGE:
                            err_s = min(F64_MAX, abs(sh_nx - v))
                            frz_s = min(F64_MAX, abs(sh_a - v))
                            if shadow_count[j] == 0:
                                shadow_err[j] = err_s
                                shadow_frz[j] = frz_s
                                shadow_noise[j] = err_s
                            else:
                                shadow_err[j] = (1.0 - SHADOW_ALPHA) * shadow_err[
                                    j
                                ] + SHADOW_ALPHA * err_s
                                shadow_frz[j] = (1.0 - SHADOW_ALPHA) * shadow_frz[
                                    j
                                ] + SHADOW_ALPHA * frz_s
                                sn = shadow_noise[j]
                                err_c = err_s
                                if (
                                    sn > 0.0
                                    and shadow_count[j] >= 10
                                    and err_c > DIST_SCALE_CLIP * sn
                                ):
                                    err_c = DIST_SCALE_CLIP * sn
                                if sn == 0.0:
                                    shadow_noise[j] = err_c
                                else:
                                    r_lo = v
                                    r_hi = v
                                    for rs in range(RING_SPAN):
                                        rv = ring[rs, j]
                                        if np.isfinite(rv):
                                            if rv < r_lo:
                                                r_lo = rv
                                            if rv > r_hi:
                                                r_hi = rv
                                    if (r_hi - r_lo) > 0.0 or err_c > sn:
                                        shadow_noise[j] = (
                                            1.0 - DIST_SCALE_ALPHA
                                        ) * sn + DIST_SCALE_ALPHA * err_c
                            shadow_count[j] += 1
                        if sh_age >= SHADOW_HORIZON:
                            shadow_xhat[j] = v
                            shadow_anchor[j] = v
                            shadow_age[j] = 1
                        else:
                            shadow_xhat[j] = sh_nx
                            shadow_age[j] = sh_age + 1
                    shl_j = shadow_long_xhat[j]
                    shl_age = shadow_long_age[j]
                    if not np.isfinite(shl_j) or shl_age <= 0:
                        shadow_long_xhat[j] = v
                        shadow_long_age[j] = 1
                    else:
                        shl_acc = 0.0
                        for k in range(nf_r):
                            wk = rate_weights[j, k]
                            if k == own_pos:
                                if wk > -MIN_DAMP:
                                    wk = -MIN_DAMP
                                shl_acc += wk * (
                                    (knee_j / 3.0)
                                    * np.arcsinh(
                                        _normalized_delta(value=shl_j, reference=fi_j, scale=fs_j)
                                        / knee_j
                                    )
                                )
                            elif 1 <= k <= d:
                                ck = k - 1
                                rck = roles[ck]
                                if (
                                    ck != j
                                    and not binary[ck]
                                    and rck != ROLE_CONTROL
                                    and _can_drive(src_role=rck, dst_role=rj)
                                    and _edge_allowed(input_mask, j, ck)
                                    and np.isfinite(live[ck])
                                    and np.isfinite(first[ck])
                                    and scale[ck] > 0.0
                                    and abs(first[ck] - fi_j) <= 10.0 * ps_j
                                    and (
                                        feat_scale[ck] if rck == ROLE_EXOGENOUS else scale[ck]
                                    )
                                    <= 5.0 * ps_j
                                    and ps_j
                                    <= 5.0
                                    * (
                                        feat_scale[ck] if rck == ROLE_EXOGENOUS else scale[ck]
                                    )
                                ):
                                    shl_acc += wk * (
                                        np.arcsinh(
                                            _normalized_delta(
                                                value=live[ck], reference=shl_j, scale=ps_j
                                            )
                                        )
                                        / 3.0
                                    )
                                else:
                                    shl_acc += wk * phi_r[k]
                            else:
                                shl_acc += wk * phi_r[k]
                        shl_rate = shl_acc * sc_j
                        cap_l = rate_cap_n * sc_j
                        if shl_rate > cap_l:
                            shl_rate = cap_l
                        elif shl_rate < -cap_l:
                            shl_rate = -cap_l
                        shl_trust = _compute_trust_nb(
                            j=j,
                            rj=rj,
                            d=d,
                            roles=roles,
                            sc_j=sc_j,
                            span_j=span_j,
                            has_rate=True,
                            has_eq=has_eq,
                            shadow_count=shadow_count,
                            shadow_err=shadow_err,
                            shadow_frz=shadow_frz,
                            shadow_noise=shadow_noise,
                            eq_err=eq_err,
                            eq_mad=eq_mad,
                            rate_weights=rate_weights,
                            rate_precision=rate_precision,
                            step_speed=step_speed,
                            dist_scale=dist_scale,
                            dist_count=dist_count,
                            input_mask=input_mask,
                        )
                        shl_nx = min(F64_MAX, max(-F64_MAX, shl_j + shl_trust * shl_rate))
                        if has_eq and eq_pull > 0.0 and shl_trust > 0.0:
                            shl_nx = _linear_value(
                                start=shl_nx, end=z_eq, fraction=shl_trust * eq_pull
                            )
                        if shl_nx < lo_b:
                            shl_nx = lo_b
                        elif shl_nx > hi_b:
                            shl_nx = hi_b
                        for ai in range(SHADOW_AGE_COUNT):
                            if shl_age == SHADOW_AGES[ai]:
                                err_l = min(F64_MAX, abs(shl_nx - v))
                                if shadow_age_count[j, ai] == 0:
                                    shadow_age_err[j, ai] = err_l
                                else:
                                    shadow_age_err[j, ai] = (
                                        1.0 - SHADOW_AGE_ALPHA
                                    ) * shadow_age_err[j, ai] + SHADOW_AGE_ALPHA * err_l
                                shadow_age_count[j, ai] += 1
                                break
                        if shl_age >= SHADOW_LONG_HORIZON:
                            shadow_long_xhat[j] = v
                            shadow_long_age[j] = 1
                        else:
                            shadow_long_xhat[j] = shl_nx
                            shadow_long_age[j] = shl_age + 1
                elif eff_lw <= 0.0:
                    shadow_age[j] = 0
                    shadow_long_age[j] = 0
                if eff_lw > 0.0:
                    if np.isfinite(obs_mean[j]):
                        obs_mean[j] = (1.0 - MEAN_ALPHA) * obs_mean[j] + MEAN_ALPHA * v
                    else:
                        obs_mean[j] = v
                if eff_lw > 0.0 and 1 <= dt <= MAX_TRAIN_DT and np.isfinite(last_obs[j]):
                    avg_rate_n = _normalized_rate(value=v, reference=last_obs[j], dt=dt, scale=sc_j)
                    spd_sample = abs(avg_rate_n)
                    if spd_sample > max_span_cap:
                        spd_sample = max_span_cap
                    if spd_sample > MAX_RATE_CAP:
                        spd_sample = MAX_RATE_CAP
                    if step_speed[j] <= 0.0:
                        step_speed[j] = spd_sample
                    else:
                        step_speed[j] = (1.0 - SPEED_ALPHA) * step_speed[
                            j
                        ] + SPEED_ALPHA * spd_sample
                    rls_cap_n = (
                        (MAX_RATE_CAP if max_span_cap > MAX_RATE_CAP else max_span_cap)
                        if (has_ctrl_driver and (relax_rate_cap or rate_labels[j] < WARM_LABELS))
                        else rate_cap_n
                    )
                    if abs(avg_rate_n) <= rls_cap_n:
                        if mixed_onset:
                            _diag_cap(P=rate_precision[j], cap=CTRL_PRIOR_BUDGET)
                        for k in range(nf_r):
                            # Divide (not multiply by 1/dt) to round exactly like numpy.
                            avg_phi[k] = phi_acc[j, k] / dt
                        _rls_k(
                            w=rate_weights[j],
                            P=rate_precision[j],
                            x=avg_phi,
                            y=avg_rate_n,
                            forget=forget_r,
                            error_clip=rls_cap_n,
                            learn_weight=eff_lw,
                        )
                        if rate_weights[j, own_pos] > -MIN_DAMP:
                            # Match the weakly identified damping projection in fusion.step.
                            p_own = rate_precision[j, own_pos, own_pos]
                            if (
                                p_own > 1.0 / RATE_RIDGE
                                and rate_precision[j, 0, 0] > 1.0 / RATE_RIDGE
                            ):
                                shift = (rate_weights[j, own_pos] + MIN_DAMP) / p_own
                                for k in range(own_pos):
                                    rate_weights[j, k] -= shift * rate_precision[j, k, own_pos]
                            rate_weights[j, own_pos] = -MIN_DAMP
                        rate_labels[j] += 1
                if eff_lw > 0.0 and t % EQ_STRIDE == 0 and n_fresh_other >= 1:
                    tgt_e = (_normalized_delta(value=v, reference=fi_j, scale=sc_j)) / 3.0
                    if tgt_e > EQ_LIN_CAP:
                        tgt_e = EQ_LIN_CAP
                    elif tgt_e < -EQ_LIN_CAP:
                        tgt_e = -EQ_LIN_CAP
                    if eq_labels[j] >= 10:
                        pre_e = pred_e if has_eq else _dot(eq_weights[j], phi_e)
                        if pre_e > EQ_LIN_CAP:
                            pre_e = EQ_LIN_CAP
                        elif pre_e < -EQ_LIN_CAP:
                            pre_e = -EQ_LIN_CAP
                        err_e = abs(tgt_e - pre_e)
                        mean_e = (
                            _normalized_delta(value=obs_mean[j], reference=fi_j, scale=sc_j)
                        ) / 3.0
                        mad_e = abs(tgt_e - mean_e)
                        if eq_mad[j] <= 0.0:
                            eq_err[j] = err_e
                            eq_mad[j] = mad_e
                        else:
                            eq_err[j] = (1.0 - EQ_STAT_ALPHA) * eq_err[j] + EQ_STAT_ALPHA * err_e
                            eq_mad[j] = (1.0 - EQ_STAT_ALPHA) * eq_mad[j] + EQ_STAT_ALPHA * mad_e
                    eq_clip = 0.5 * (span_j / sc_j) / 3.0
                    if eq_clip < 1.0:
                        eq_clip = 1.0
                    elif eq_clip > 30.0:
                        eq_clip = 30.0
                    _rls_k(
                        w=eq_weights[j],
                        P=eq_precision[j],
                        x=phi_e,
                        y=tgt_e,
                        forget=forget_e,
                        error_clip=eq_clip,
                        learn_weight=eff_lw,
                    )
                    eq_labels[j] += 1
                xhat[j] = v
                last_obs[j] = v
                last_time[j] = t
                for k in range(nf_r):
                    phi_acc[j, k] = 0.0
                dt_acc[j] = 0
            else:
                trust = _compute_trust_nb(
                    j=j,
                    rj=rj,
                    d=d,
                    roles=roles,
                    sc_j=sc_j,
                    span_j=span_j,
                    has_rate=rate_labels[j] >= WARM_LABELS,
                    has_eq=has_eq,
                    shadow_count=shadow_count,
                    shadow_err=shadow_err,
                    shadow_frz=shadow_frz,
                    shadow_noise=shadow_noise,
                    eq_err=eq_err,
                    eq_mad=eq_mad,
                    rate_weights=rate_weights,
                    rate_precision=rate_precision,
                    step_speed=step_speed,
                    dist_scale=dist_scale,
                    dist_count=dist_count,
                    input_mask=input_mask,
                )
                nx = min(F64_MAX, max(-F64_MAX, xh_j + trust * rate))
                if has_eq and eq_pull > 0.0 and trust > 0.0:
                    nx = _linear_value(start=nx, end=z_eq, fraction=trust * eq_pull)
                if nx < lo_b:
                    nx = lo_b
                elif nx > hi_b:
                    nx = hi_b
                xhat[j] = nx
                shadow_age[j] = 0
                shadow_long_age[j] = 0
                if dt_acc[j] > MAX_TRAIN_DT:
                    for k in range(nf_r):
                        phi_acc[j, k] = 0.0

        slot = t % RING_SPAN
        for j in range(d):
            ring[slot, j] = xhat[j]
        ring_stamps[slot] = t

    @_kernel
    def _fusion_rollout_init(
        fus_tuple,
        t_now,
        binary,
        roles,
        last,
        first,
        scale,
        low,
        high,
        hold_mask,
        include_disturbance,
        input_mask,
    ):
        (
            xhat,
            rate_weights,
            rate_precision,
            eq_weights,
            _eq_precision,
            rate_labels,
            eq_labels,
            ring,
            ring_stamps,
            _phi_acc,
            _dt_acc,
            _last_obs,
            _last_time,
            step_speed,
            obs_mean,
            eq_err,
            eq_mad,
            _shadow_xhat,
            _shadow_anchor,
            _shadow_age,
            shadow_err,
            shadow_frz,
            shadow_count,
            _shadow_long_xhat,
            _shadow_long_age,
            _shadow_age_err,
            _shadow_age_count,
            dist_prob,
            dist_drift,
            dist_scale,
            dist_count,
            _dist_cusum_pos,
            _dist_cusum_neg,
            _dist_bias,
            shadow_noise,
        ) = fus_tuple
        d = binary.shape[0]
        own_pos = 2 * d + 1

        sim_xhat = np.empty(d, dtype=np.float64)
        for j in range(d):
            sim_xhat[j] = xhat[j] if np.isfinite(xhat[j]) else last[j]
        sim_ring = ring.copy()
        sim_stamps = ring_stamps.copy()
        step_state = np.zeros(shape=3, dtype=np.int64)
        t_now_arr = np.empty(shape=1, dtype=np.int64)
        t_now_arr[0] = t_now

        lo_b = np.zeros(d, dtype=np.float64)
        hi_b = np.zeros(d, dtype=np.float64)
        rate_cap_n = np.full(d, MAX_RATE_SCALE, dtype=np.float64)
        eq_pull_arr = np.zeros(d, dtype=np.float64)
        trust_arr = np.ones(d, dtype=np.float64)
        has_rate_arr = np.zeros(d, dtype=np.bool_)
        has_eq_arr = np.zeros(d, dtype=np.bool_)
        active = np.zeros(d, dtype=np.bool_)
        epi_std = np.zeros(d, dtype=np.float64)
        dist_drift_arr = np.zeros(d, dtype=np.float64)
        epi_sig_phys = np.zeros(d, dtype=np.float64)
        epi_damp = np.full(d, MIN_DAMP, dtype=np.float64)
        epi_cap = np.zeros(d, dtype=np.float64)
        epi_prior_phys = np.zeros(d, dtype=np.float64)
        epi_p0 = np.zeros(d, dtype=np.float64)

        for j in range(d):
            rw_o = rate_weights[j, own_pos]
            if rw_o > -MIN_DAMP:
                rw_o = -MIN_DAMP
            dm_j = -rw_o
            if dm_j < MIN_DAMP:
                dm_j = MIN_DAMP
            elif dm_j > MAX_EPI_DAMP:
                dm_j = MAX_EPI_DAMP
            epi_damp[j] = dm_j

            rj = roles[j]
            if (
                binary[j]
                or rj == ROLE_CONTROL
                or not np.isfinite(sim_xhat[j])
                or not np.isfinite(first[j])
                or scale[j] <= 0.0
            ):
                continue
            sc_j = scale[j]
            xh_j = sim_xhat[j]
            has_lohi = np.isfinite(low[j]) and np.isfinite(high[j])
            rng_j = min(F64_MAX, high[j] - low[j]) if has_lohi else 0.0
            span_j = rng_j if rng_j > sc_j else sc_j

            ctrl_cap_n = 0.0
            max_ctrl_gain = 0.0
            for k in range(d):
                if (
                    k != j
                    and roles[k] == ROLE_CONTROL
                    and _can_drive(src_role=ROLE_CONTROL, dst_role=rj)
                    and _edge_allowed(input_mask, j, k)
                    and (np.isfinite(sim_xhat[k]) or hold_mask[k])
                ):
                    w1 = rate_weights[j, 1 + k]
                    w2 = rate_weights[j, 1 + d + k]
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
            sp2 = 2.0 * step_speed[j] * sc_j
            if sp2 > ep_j:
                ep_j = sp2
            spn = 0.01 * span_j
            if spn > ep_j:
                ep_j = spn
            epi_prior_phys[j] = min(F64_MAX, ep_j)
            epi_p0[j] = rate_precision[j, 1 + j, 1 + j]
            max_span_cap = 0.5 * (span_j / sc_j)
            if max_span_cap < MAX_RATE_SCALE:
                max_span_cap = MAX_RATE_SCALE
            rc = 3.5 * step_speed[j]
            if ctrl_cap_n > rc:
                rc = ctrl_cap_n
            if rc < MAX_RATE_SCALE:
                rc = MAX_RATE_SCALE
            if rc > max_span_cap:
                rc = max_span_cap
            if rc > MAX_RATE_CAP:
                rc = MAX_RATE_CAP
            rate_cap_n[j] = rc

            lo_mult = 1.0
            hi_mult = 1.0
            if (
                has_lohi
                and rng_j > 0.0
                and rate_labels[j] >= WARM_LABELS
                and np.isfinite(obs_mean[j])
            ):
                pos = (obs_mean[j] - low[j]) / rng_j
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
            lo_b[j] = low[j] - 4.0 * sc_j * lo_mult if np.isfinite(low[j]) else xh_j - 4.0 * sc_j
            hi_b[j] = high[j] + 4.0 * sc_j * hi_mult if np.isfinite(high[j]) else xh_j + 4.0 * sc_j
            lo_b[j] = max(-F64_MAX, lo_b[j])
            hi_b[j] = min(F64_MAX, hi_b[j])
            ec = _scaled_delta(value=hi_b[j], reference=lo_b[j], factor=0.5)
            epi_cap[j] = ec if ec > 0.0 else 0.0

            n_other_real_j = 0
            for k in range(d):
                rk = roles[k]
                if (
                    k != j
                    and not binary[k]
                    and rk != ROLE_CONTROL
                    and _can_drive(src_role=rk, dst_role=rj)
                    and _edge_allowed(input_mask, j, k)
                    and np.isfinite(first[k])
                    and scale[k] > 0.0
                    and np.isfinite(sim_xhat[k])
                ):
                    n_other_real_j += 1

            has_rate_arr[j] = rate_labels[j] >= WARM_LABELS
            has_eq_j = eq_labels[j] >= WARM_LABELS and n_other_real_j >= 1
            has_eq_arr[j] = has_eq_j

            if include_disturbance and rj == ROLE_STATE and dist_prob[j] >= DIST_ROLLOUT_MIN_PROB:
                dist_drift_arr[j] = dist_prob[j] * dist_drift[j]

            base_sig = DIST_SCALE_SPEED_FRACTION * step_speed[j]
            if base_sig < DIST_SCALE_FLOOR:
                base_sig = DIST_SCALE_FLOOR
            sig_n_j = base_sig
            if dist_count[j] > 0:
                ds_n = dist_scale[j] / sc_j
                if ds_n > sig_n_j:
                    sig_n_j = ds_n
            epi_sig_phys[j] = sc_j * sig_n_j

            if has_eq_j:
                eq_skill = 0.0
                if eq_mad[j] > 1e-6:
                    eq_skill = 1.0 - eq_err[j] / eq_mad[j]
                    if eq_skill < 0.0:
                        eq_skill = 0.0
                    elif eq_skill > 1.0:
                        eq_skill = 1.0
                elif eq_labels[j] < 15:
                    eq_skill = 0.5
                step_frac = (step_speed[j] * sc_j) / span_j
                speed_ratio = step_frac / REF_STEP_FRAC
                if speed_ratio < 1.0:
                    speed_ratio = 1.0
                cadence_pull = EQ_PULL * speed_ratio * eq_skill
                high_skill = (eq_skill - SKILL_BOOST_LO) / (1.0 - SKILL_BOOST_LO)
                if high_skill < 0.0:
                    high_skill = 0.0
                skill_pull = EQ_PULL * eq_skill + 0.22 * high_skill * high_skill
                eq_pull = cadence_pull if cadence_pull > skill_pull else skill_pull
                if eq_pull > EQ_PULL_MAX:
                    eq_pull = EQ_PULL_MAX
                ctrl_w = 0.0
                other_w = 0.0
                for k in range(d):
                    rk = roles[k]
                    if (
                        k == j
                        or not _can_drive(src_role=rk, dst_role=rj)
                        or not _edge_allowed(input_mask, j, k)
                    ):
                        continue
                    w_mag = abs(rate_weights[j, 1 + k]) + abs(rate_weights[j, 1 + d + k])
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
                    if shadow_count[j] >= SHADOW_WARM and shadow_err[j] > 1e-9:
                        eq_mae_phys = 3.0 * sc_j * eq_err[j]
                        adv = 1.0 - eq_mae_phys / shadow_err[j]
                        if adv > 0.0:
                            eq_adv = 1.0 if adv > 1.0 else adv
                    static_pull = unactuated * (0.90 * eq_hi * eq_hi + 0.35 * eq_adv * eq_skill)
                    if static_pull > STATIC_PULL_MAX:
                        static_pull = STATIC_PULL_MAX
                    if static_pull > eq_pull:
                        eq_pull = static_pull
                eq_pull_arr[j] = eq_pull

            trust_arr[j] = _compute_trust_nb(
                j=j,
                rj=rj,
                d=d,
                roles=roles,
                sc_j=sc_j,
                span_j=span_j,
                has_rate=has_rate_arr[j],
                has_eq=has_eq_j,
                shadow_count=shadow_count,
                shadow_err=shadow_err,
                shadow_frz=shadow_frz,
                shadow_noise=shadow_noise,
                eq_err=eq_err,
                eq_mad=eq_mad,
                rate_weights=rate_weights,
                rate_precision=rate_precision,
                step_speed=step_speed,
                dist_scale=dist_scale,
                dist_count=dist_count,
                input_mask=input_mask,
            )

            if not hold_mask[j] and (has_rate_arr[j] or has_eq_j):
                active[j] = True

        return (
            sim_xhat,
            sim_ring,
            sim_stamps,
            step_state,
            t_now_arr,
            binary,
            roles,
            first,
            scale,
            low,
            high,
            rate_weights,
            eq_weights,
            lo_b,
            hi_b,
            rate_cap_n,
            eq_pull_arr,
            trust_arr,
            has_rate_arr,
            has_eq_arr,
            active,
            epi_std,
            dist_drift_arr,
            rate_precision,
            epi_sig_phys,
            epi_damp,
            epi_cap,
            epi_prior_phys,
            epi_p0,
            ~np.isfinite(last),
            input_mask,
        )

    @_kernel
    def _fusion_rollout_step_one(
        ws,
        hold_mask,
        hold_seq,
        hold_lens,
        rel_idx,
        z_all,
        ze_all,
        dz_all,
        blag_all,
        phi_r,
        phi_e,
        phi_ctrl,
        next_xhat,
        compute_epistemic=True,
    ):
        (
            sim_xhat,
            sim_ring,
            sim_stamps,
            step_state,
            t_now_arr,
            binary,
            roles,
            first,
            scale,
            low,
            high,
            rate_weights,
            eq_weights,
            lo_b,
            hi_b,
            rate_cap_n,
            eq_pull_arr,
            trust_arr,
            has_rate_arr,
            has_eq_arr,
            active,
            epi_std,
            dist_drift_arr,
            rate_precision,
            epi_sig_phys,
            epi_damp,
            epi_cap,
            epi_prior_phys,
            epi_p0,
            cold,
            input_mask,
        ) = ws
        d = binary.shape[0]
        nf_r = 2 * d + 2
        own_pos = nf_r - 1

        step_k = step_state[0] + 1
        rel_step = step_k - step_state[2]
        sim_t = t_now_arr[0] + step_k
        for j in range(d):
            if hold_mask[j]:
                hlen = hold_lens[j]
                if hlen > 0:
                    idx = (rel_step - 1) if rel_step <= hlen else (hlen - 1)
                    sim_xhat[j] = hold_seq[idx, j]
                else:
                    sim_xhat[j] = hold_seq[rel_idx, j]
                if compute_epistemic:
                    epi_std[j] = 0.0
            elif not binary[j] and cold[j]:
                # Releasing a hypothetical cold value does not supply a measurement.
                sim_xhat[j] = np.nan

        prev_t = sim_t - VEL_LAG
        prev_slot = prev_t % RING_SPAN
        has_prev = prev_t >= 0 and sim_stamps[prev_slot] == prev_t
        for j in range(d):
            lv = sim_xhat[j]
            z_all[j] = 0.0
            ze_all[j] = 0.0
            dz_all[j] = 0.0
            blag_all[j] = 0.0
            if binary[j]:
                bsum = 0.0
                bcnt = 0
                for lag_b in range(BIN_LAG_LO, BIN_LAG_HI + 1):
                    at = sim_t - lag_b
                    if at >= 0:
                        sl = at % RING_SPAN
                        if sim_stamps[sl] == at and np.isfinite(sim_ring[sl, j]):
                            bsum += sim_ring[sl, j]
                            bcnt += 1
                blag_all[j] = (bsum / bcnt) if bcnt > 0 else (lv if np.isfinite(lv) else 0.0)
            elif np.isfinite(lv) and np.isfinite(first[j]) and scale[j] > 0.0:
                rj_s = roles[j]
                if rj_s == ROLE_CONTROL:
                    has_lohi_j = np.isfinite(low[j]) and np.isfinite(high[j])
                    rng_ctrl = min(F64_MAX, high[j] - low[j]) if has_lohi_j else 0.0
                    ctrl_scale = rng_ctrl if rng_ctrl > scale[j] else scale[j]
                    z_all[j] = 3.0 * np.arcsinh(
                        (_normalized_delta(value=lv, reference=first[j], scale=ctrl_scale)) / 3.0
                    )
                    ze_all[j] = 0.0
                    if has_prev and np.isfinite(sim_ring[prev_slot, j]):
                        dz_all[j] = np.arcsinh(
                            _normalized_delta(
                                value=lv, reference=sim_ring[prev_slot, j], scale=ctrl_scale
                            )
                        )
                else:
                    sc_j_s = scale[j]
                    fi_j_s = first[j]
                    fs_j = sc_j_s
                    knee_s = 1.0
                    if np.isfinite(low[j]) and np.isfinite(high[j]):
                        if rj_s == ROLE_EXOGENOUS:
                            cand_fs = min(F64_MAX, high[j] - low[j]) / 3.0
                            if cand_fs > fs_j:
                                fs_j = cand_fs
                        else:
                            dev_hi = min(F64_MAX, abs(high[j] - fi_j_s))
                            dev_lo = min(F64_MAX, abs(fi_j_s - low[j]))
                            max_dev = dev_hi if dev_hi > dev_lo else dev_lo
                            ratio = max_dev / sc_j_s
                            if ratio > 10.5:
                                ramp_mult = 1.0 + (ratio - 10.5) / 3.0
                                cap_mult = ratio / 6.0
                                fs_mult = cap_mult if cap_mult < ramp_mult else ramp_mult
                                fs_j = sc_j_s * fs_mult
                                cand_ks = 2.0 * fs_mult - 1.0
                                knee_s = 3.0 if cand_ks > 3.0 else cand_ks
                    u_j = _normalized_delta(value=lv, reference=fi_j_s, scale=fs_j)
                    z_all[j] = (knee_s / 3.0) * np.arcsinh(u_j / knee_s)
                    eq_sc_j = fs_j if rj_s == ROLE_EXOGENOUS else sc_j_s
                    ze = _normalized_delta(value=lv, reference=fi_j_s, scale=eq_sc_j) / 3.0
                    if ze > EQ_LIN_CAP:
                        ze = EQ_LIN_CAP
                    elif ze < -EQ_LIN_CAP:
                        ze = -EQ_LIN_CAP
                    ze_all[j] = ze
                    if has_prev and np.isfinite(sim_ring[prev_slot, j]):
                        dz_all[j] = np.arcsinh(
                            _normalized_delta(
                                value=lv, reference=sim_ring[prev_slot, j], scale=fs_j
                            )
                        )

        max_rel_delta = 0.0
        for j in range(d):
            next_xhat[j] = sim_xhat[j]
            if not active[j]:
                if compute_epistemic:
                    epi_std[j] = 0.0
                continue
            rj = roles[j]
            sc_j = scale[j]
            fi_j = first[j]
            ps_j = sc_j
            if rj == ROLE_EXOGENOUS and np.isfinite(low[j]) and np.isfinite(high[j]):
                cand_j_ps = min(F64_MAX, high[j] - low[j]) / 3.0
                if cand_j_ps > ps_j:
                    ps_j = cand_j_ps
            xh_j = sim_xhat[j]
            phi_r[0] = 1.0
            phi_e[0] = 1.0
            for k in range(d):
                rk = roles[k]
                if (
                    k == j
                    or not np.isfinite(sim_xhat[k])
                    or not _can_drive(src_role=rk, dst_role=rj)
                    or not _edge_allowed(input_mask, j, k)
                ):
                    phi_r[1 + k] = 0.0
                    phi_r[1 + d + k] = 0.0
                    phi_e[1 + k] = 0.0
                    continue
                lv = sim_xhat[k]
                if binary[k]:
                    phi_r[1 + k] = lv
                    phi_r[1 + d + k] = blag_all[k]
                    phi_e[1 + k] = 0.0
                elif rk == ROLE_CONTROL:
                    phi_r[1 + k] = z_all[k]
                    phi_r[1 + d + k] = dz_all[k]
                    phi_e[1 + k] = 0.0
                else:
                    if np.isfinite(first[k]) and scale[k] > 0.0:
                        ps_k = scale[k]
                        fi_k = first[k]
                        if rk == ROLE_EXOGENOUS and np.isfinite(low[k]) and np.isfinite(high[k]):
                            cand_k = min(F64_MAX, high[k] - low[k]) / 3.0
                            if cand_k > ps_k:
                                ps_k = cand_k
                        if (
                            abs(fi_k - fi_j) <= 10.0 * ps_j
                            and ps_k <= 5.0 * ps_j
                            and ps_j <= 5.0 * ps_k
                        ):
                            phi_r[1 + k] = (
                                np.arcsinh(
                                    _normalized_delta(value=lv, reference=xh_j, scale=ps_j)
                                )
                                / 3.0
                            )
                        else:
                            phi_r[1 + k] = z_all[k]
                    else:
                        phi_r[1 + k] = 0.0
                    phi_r[1 + d + k] = dz_all[k]
                    phi_e[1 + k] = ze_all[k]
            phi_r[own_pos] = z_all[j]

            rate = 0.0
            if has_rate_arr[j]:
                acc = 0.0
                for k in range(nf_r):
                    wk = rate_weights[j, k]
                    if k == own_pos and wk > -MIN_DAMP:
                        wk = -MIN_DAMP
                    acc += wk * phi_r[k]
                rate = acc * sc_j
                cap = min(F64_MAX, rate_cap_n[j] * sc_j)
                if rate > cap:
                    rate = cap
                elif rate < -cap:
                    rate = -cap
                if compute_epistemic:
                    q_j = _quad_form_nb(P=rate_precision[j], x=phi_r)
                    if q_j < 0.0:
                        q_j = 0.0
                    epi_obs = epi_sig_phys[j] * np.sqrt(q_j)
                    p0_j = epi_p0[j]
                    has_ctrl_feat = False
                    if p0_j > 1e-12:
                        for k in range(d):
                            if roles[k] == ROLE_CONTROL:
                                v1 = phi_r[1 + k]
                                v2 = phi_r[1 + d + k]
                                phi_ctrl[1 + k] = v1
                                phi_ctrl[1 + d + k] = v2
                                if v1 != 0.0 or v2 != 0.0:
                                    has_ctrl_feat = True
                            else:
                                phi_ctrl[1 + k] = 0.0
                                phi_ctrl[1 + d + k] = 0.0
                    if has_ctrl_feat:
                        r_u = _ctrl_novelty_excess_nb(
                            P=rate_precision[j], phi_ctrl=phi_ctrl, p0=p0_j, d=d
                        )
                        if r_u > 0.0:
                            epi_u = epi_prior_phys[j] * np.sqrt(r_u)
                            epi_step = _safe_hypot(a=epi_obs, b=epi_u)
                        else:
                            epi_step = epi_obs
                    else:
                        epi_step = epi_obs
                    new_epi = (1.0 - epi_damp[j]) * epi_std[j] + trust_arr[j] * epi_step
                    if new_epi > epi_cap[j]:
                        new_epi = epi_cap[j]
                    elif new_epi < 0.0:
                        new_epi = 0.0
                    epi_std[j] = new_epi
            elif compute_epistemic:
                epi_std[j] = 0.0

            nx = xh_j + trust_arr[j] * rate + dist_drift_arr[j]
            if has_eq_arr[j] and eq_pull_arr[j] > 0.0 and trust_arr[j] > 0.0:
                se = _dot(w=eq_weights[j], x=phi_e)
                if se > EQ_LIN_CAP:
                    se = EQ_LIN_CAP
                elif se < -EQ_LIN_CAP:
                    se = -EQ_LIN_CAP
                z_eq = fi_j + sc_j * (se * 3.0)
                if z_eq < lo_b[j]:
                    z_eq = lo_b[j]
                elif z_eq > hi_b[j]:
                    z_eq = hi_b[j]
                nx += (trust_arr[j] * eq_pull_arr[j]) * (z_eq - nx)
            if nx < lo_b[j]:
                nx = lo_b[j]
            elif nx > hi_b[j]:
                nx = hi_b[j]
            next_xhat[j] = nx
            denom = sc_j if sc_j > RELATIVE_SCALE_FLOOR else RELATIVE_SCALE_FLOOR
            rel_d = abs(_normalized_delta(value=nx, reference=xh_j, scale=denom))
            if rel_d > max_rel_delta:
                max_rel_delta = rel_d

        for j in range(d):
            sim_xhat[j] = next_xhat[j]
        sl_w = sim_t % RING_SPAN
        for j in range(d):
            sim_ring[sl_w, j] = sim_xhat[j]
        sim_stamps[sl_w] = sim_t
        step_state[0] = step_k
        return max_rel_delta

    @_kernel
    def _fusion_rollout_advance(
        ws, hold_mask, hold_seq, hold_lens, n_steps, out_buf, out_epi, compute_epistemic=True
    ):
        sim_xhat = ws[0]
        binary = ws[5]
        epi_std = ws[21]
        d = binary.shape[0]
        z_all = np.zeros(d, dtype=np.float64)
        ze_all = np.zeros(d, dtype=np.float64)
        dz_all = np.zeros(d, dtype=np.float64)
        blag_all = np.zeros(d, dtype=np.float64)
        phi_r = np.zeros(2 * d + 2, dtype=np.float64)
        phi_e = np.zeros(d + 1, dtype=np.float64)
        phi_ctrl = np.zeros(2 * d + 2, dtype=np.float64)
        next_xhat = np.empty(d, dtype=np.float64)
        for i in range(n_steps):
            _fusion_rollout_step_one(
                ws=ws,
                hold_mask=hold_mask,
                hold_seq=hold_seq,
                hold_lens=hold_lens,
                rel_idx=i,
                z_all=z_all,
                ze_all=ze_all,
                dz_all=dz_all,
                blag_all=blag_all,
                phi_r=phi_r,
                phi_e=phi_e,
                phi_ctrl=phi_ctrl,
                next_xhat=next_xhat,
                compute_epistemic=compute_epistemic,
            )
            for j in range(d):
                # Binary driver values are needed for deferred epistemic replay.
                out_buf[i, j] = sim_xhat[j]
                if compute_epistemic:
                    out_epi[i, j] = epi_std[j]

    @_kernel
    def _fusion_rollout_time_to(
        ws,
        hold_mask,
        hold_seq,
        hold_lens,
        target_j,
        level,
        sign,
        max_steps,
        settle_eps,
        settle_win,
        out_buf,
        out_epi,
        compute_epistemic=True,
    ):
        sim_xhat = ws[0]
        step_state = ws[3]
        binary = ws[5]
        epi_std = ws[21]
        d = binary.shape[0]
        can_settle = True
        max_hl = BIN_LAG_HI
        for j in range(d):
            hl = hold_lens[j]
            if hl < 0:
                can_settle = False
            elif hl > max_hl:
                max_hl = hl
        settle_after = step_state[2] + max_hl
        z_all = np.zeros(d, dtype=np.float64)
        ze_all = np.zeros(d, dtype=np.float64)
        dz_all = np.zeros(d, dtype=np.float64)
        blag_all = np.zeros(d, dtype=np.float64)
        phi_r = np.zeros(2 * d + 2, dtype=np.float64)
        phi_e = np.zeros(d + 1, dtype=np.float64)
        phi_ctrl = np.zeros(2 * d + 2, dtype=np.float64)
        next_xhat = np.empty(d, dtype=np.float64)

        for i in range(max_steps):
            prev_y = sim_xhat[target_j]
            max_rel_delta = _fusion_rollout_step_one(
                ws=ws,
                hold_mask=hold_mask,
                hold_seq=hold_seq,
                hold_lens=hold_lens,
                rel_idx=i,
                z_all=z_all,
                ze_all=ze_all,
                dz_all=dz_all,
                blag_all=blag_all,
                phi_r=phi_r,
                phi_e=phi_e,
                phi_ctrl=phi_ctrl,
                next_xhat=next_xhat,
                compute_epistemic=compute_epistemic,
            )
            for j in range(d):
                # Binary driver values are needed for deferred epistemic replay.
                out_buf[i, j] = sim_xhat[j]
                if compute_epistemic:
                    out_epi[i, j] = epi_std[j]
            step_k = step_state[0]
            cur_y = sim_xhat[target_j]
            if _brackets_level(start=prev_y, end=cur_y, level=level, sign=sign):
                eta = float(step_k - 1) + _crossing_fraction(start=prev_y, end=cur_y, level=level)
                return 1, eta, i + 1
            if can_settle and step_k > settle_after:
                if max_rel_delta < settle_eps:
                    step_state[1] += 1
                    if step_state[1] >= settle_win:
                        return 2, np.inf, i + 1
                else:
                    step_state[1] = 0
        return 0, np.inf, max_steps

    @_kernel
    def _fusion_rollout_batch(
        ws,
        hold_mask_batch,
        hold_traj_batch,
        step_to_row,
        compute_epistemic=True,
        include_sinks=True,
    ):
        (
            base_xhat,
            base_ring,
            base_stamps,
            base_step_state,
            t_now_arr,
            binary,
            roles,
            first,
            scale,
            low,
            high,
            rate_weights,
            eq_weights,
            lo_b,
            hi_b,
            rate_cap_n,
            eq_pull_arr,
            trust_arr,
            has_rate_arr,
            has_eq_arr,
            _base_active,
            base_epi_std,
            dist_drift_arr,
            rate_precision,
            epi_sig_phys,
            epi_damp,
            epi_cap,
            epi_prior_phys,
            epi_p0,
            cold,
            input_mask,
        ) = ws
        d = binary.shape[0]
        nf_r = 2 * d + 2
        own_pos = nf_r - 1
        n_cand = hold_traj_batch.shape[0]
        horizon = step_to_row.shape[0]
        cur_k = base_step_state[0]
        t_now = t_now_arr[0]

        xhat_paths = np.full((n_cand, horizon + 1, d), np.nan, dtype=np.float64)
        epi_paths = np.zeros((n_cand, horizon + 1, d), dtype=np.float64)
        if n_cand == 0:
            return xhat_paths, epi_paths

        # Hoist candidate- and step-invariant metadata outside the (b, s_idx) loops.
        valid_real = np.zeros(d, dtype=np.bool_)
        ctrl_scale = np.ones(d, dtype=np.float64)
        asinh_knee = np.ones(d, dtype=np.float64)
        rw_own = np.empty(d, dtype=np.float64)
        rate_cap_phys = np.empty(d, dtype=np.float64)
        eq_step_pull = np.empty(d, dtype=np.float64)
        do_eq_base = np.zeros(d, dtype=np.bool_)
        valid_idx = np.empty(d, dtype=np.int64)
        n_valid = 0
        for j in range(d):
            wk_own = rate_weights[j, own_pos]
            rw_own[j] = -MIN_DAMP if wk_own > -MIN_DAMP else wk_own
            sc_j = scale[j]
            rate_cap_phys[j] = min(F64_MAX, rate_cap_n[j] * sc_j)
            esp = trust_arr[j] * eq_pull_arr[j]
            eq_step_pull[j] = esp
            do_eq_base[j] = has_eq_arr[j] and esp > 0.0
            is_vr = not binary[j] and np.isfinite(first[j]) and sc_j > 0.0
            valid_real[j] = is_vr
            if is_vr:
                rj_v = roles[j]
                fi_j_v = first[j]
                fs_v = sc_j
                if np.isfinite(low[j]) and np.isfinite(high[j]):
                    if rj_v == ROLE_CONTROL:
                        cand_j_v = min(F64_MAX, high[j] - low[j])
                        if cand_j_v > fs_v:
                            fs_v = cand_j_v
                    elif rj_v == ROLE_EXOGENOUS:
                        cand_j_v = min(F64_MAX, high[j] - low[j]) / 3.0
                        if cand_j_v > fs_v:
                            fs_v = cand_j_v
                    else:
                        dev_hi_v = min(F64_MAX, abs(high[j] - fi_j_v))
                        dev_lo_v = min(F64_MAX, abs(fi_j_v - low[j]))
                        max_dev_v = dev_hi_v if dev_hi_v > dev_lo_v else dev_lo_v
                        ratio_v = max_dev_v / sc_j
                        if ratio_v > 10.5:
                            ramp_mult_v = 1.0 + (ratio_v - 10.5) / 3.0
                            cap_mult_v = ratio_v / 6.0
                            fs_mult_v = cap_mult_v if cap_mult_v < ramp_mult_v else ramp_mult_v
                            fs_v = sc_j * fs_mult_v
                            cand_kv = 2.0 * fs_mult_v - 1.0
                            asinh_knee[j] = 3.0 if cand_kv > 3.0 else cand_kv
                ctrl_scale[j] = fs_v
            if (include_sinks or roles[j] != ROLE_SINK) and (binary[j] or is_vr):
                valid_idx[n_valid] = j
                n_valid += 1

        # Precompute per-target driver lists in ascending k order and scale-matched pair flags.
        pair_compat = np.zeros((d, d), dtype=np.bool_)
        drv_idx = np.empty((d, d), dtype=np.int64)
        drv_len = np.zeros(d, dtype=np.int64)
        for j in range(d):
            rj = roles[j]
            if (
                binary[j]
                or rj == ROLE_CONTROL
                or (not include_sinks and rj == ROLE_SINK)
                or not (has_rate_arr[j] or has_eq_arr[j])
            ):
                continue
            ps_j = ctrl_scale[j] if rj == ROLE_EXOGENOUS else scale[j]
            fi_j = first[j]
            cnt = 0
            for vi in range(n_valid):
                k = valid_idx[vi]
                if k == j:
                    continue
                rk = roles[k]
                if not _can_drive(src_role=rk, dst_role=rj) or not _edge_allowed(input_mask, j, k):
                    continue
                drv_idx[j, cnt] = k
                cnt += 1
                if not binary[k] and rk != ROLE_CONTROL and valid_real[k]:
                    ps_k = ctrl_scale[k] if rk == ROLE_EXOGENOUS else scale[k]
                    if (
                        abs(first[k] - fi_j) <= 10.0 * ps_j
                        and ps_k <= 5.0 * ps_j
                        and ps_j <= 5.0 * ps_k
                    ):
                        pair_compat[j, k] = True
            drv_len[j] = cnt

        sim_xhat = np.empty(d, dtype=np.float64)
        sim_ring = np.empty((RING_SPAN, d), dtype=np.float64)
        sim_stamps = np.empty(shape=RING_SPAN, dtype=np.int64)
        epi_std = np.zeros(d, dtype=np.float64)
        held_idx = np.empty(d, dtype=np.int64)
        active_idx = np.empty(d, dtype=np.int64)
        finite_x = np.zeros(d, dtype=np.bool_)
        z_all = np.zeros(d, dtype=np.float64)
        ze_all = np.zeros(d, dtype=np.float64)
        col1 = np.zeros(d, dtype=np.float64)
        col2 = np.zeros(d, dtype=np.float64)
        phi_r = np.zeros(nf_r, dtype=np.float64)
        phi_ctrl = np.zeros(nf_r, dtype=np.float64)
        next_xhat = np.empty(d, dtype=np.float64)

        for b in range(n_cand):
            n_held = 0
            n_active = 0
            for j in range(d):
                xh = base_xhat[j]
                sim_xhat[j] = xh
                xhat_paths[b, 0, j] = xh
                is_held = hold_mask_batch[b, j]
                if not is_held and not binary[j] and cold[j]:
                    sim_xhat[j] = np.nan
                if is_held:
                    held_idx[n_held] = j
                    n_held += 1
                is_act = (
                    not binary[j]
                    and roles[j] != ROLE_CONTROL
                    and not is_held
                    and np.isfinite(xh)
                    and (has_rate_arr[j] or has_eq_arr[j])
                    and (include_sinks or roles[j] != ROLE_SINK)
                )
                if is_act:
                    active_idx[n_active] = j
                    n_active += 1
                if compute_epistemic:
                    epi_paths[b, 0, j] = base_epi_std[j]
                    epi_std[j] = base_epi_std[j] if is_act else 0.0
            if horizon == 0:
                continue
            for r_i in range(RING_SPAN):
                sim_stamps[r_i] = base_stamps[r_i]
                for j in range(d):
                    sim_ring[r_i, j] = base_ring[r_i, j]

            for s_idx in range(horizon):
                sim_t = t_now + cur_k + 1 + s_idx
                row_idx = step_to_row[s_idx]
                for hi in range(n_held):
                    j = held_idx[hi]
                    sim_xhat[j] = hold_traj_batch[b, row_idx, j]

                if n_active > 0:
                    prev_t = sim_t - VEL_LAG
                    prev_slot = prev_t % RING_SPAN
                    has_prev = prev_t >= 0 and sim_stamps[prev_slot] == prev_t
                    for vi in range(n_valid):
                        j = valid_idx[vi]
                        lv = sim_xhat[j]
                        fin = np.isfinite(lv)
                        finite_x[j] = fin
                        if not fin:
                            z_all[j] = 0.0
                            ze_all[j] = 0.0
                            col1[j] = 0.0
                            col2[j] = 0.0
                            continue
                        if binary[j]:
                            bsum = 0.0
                            bcnt = 0
                            for lag_b in range(BIN_LAG_LO, BIN_LAG_HI + 1):
                                at = sim_t - lag_b
                                if at >= 0:
                                    sl = at % RING_SPAN
                                    if sim_stamps[sl] == at and np.isfinite(sim_ring[sl, j]):
                                        bsum += sim_ring[sl, j]
                                        bcnt += 1
                            col1[j] = lv
                            col2[j] = (bsum / bcnt) if bcnt > 0 else lv
                            ze_all[j] = 0.0
                        elif roles[j] == ROLE_CONTROL:
                            cs = ctrl_scale[j]
                            zj = 3.0 * np.arcsinh(
                                (_normalized_delta(value=lv, reference=first[j], scale=cs)) / 3.0
                            )
                            z_all[j] = zj
                            ze_all[j] = 0.0
                            col1[j] = zj
                            if has_prev and np.isfinite(sim_ring[prev_slot, j]):
                                col2[j] = np.arcsinh(
                                    _normalized_delta(
                                        value=lv, reference=sim_ring[prev_slot, j], scale=cs
                                    )
                                )
                            else:
                                col2[j] = 0.0
                        else:
                            fs_j = ctrl_scale[j]
                            knee_j = asinh_knee[j]
                            u_j = _normalized_delta(value=lv, reference=first[j], scale=fs_j)
                            zj = (knee_j / 3.0) * np.arcsinh(u_j / knee_j)
                            z_all[j] = zj
                            eq_sc_j = fs_j if roles[j] == ROLE_EXOGENOUS else scale[j]
                            ze = (
                                _normalized_delta(value=lv, reference=first[j], scale=eq_sc_j)
                                / 3.0
                            )
                            if ze > EQ_LIN_CAP:
                                ze = EQ_LIN_CAP
                            elif ze < -EQ_LIN_CAP:
                                ze = -EQ_LIN_CAP
                            ze_all[j] = ze
                            col1[j] = zj
                            if has_prev and np.isfinite(sim_ring[prev_slot, j]):
                                col2[j] = np.arcsinh(
                                    _normalized_delta(
                                        value=lv, reference=sim_ring[prev_slot, j], scale=fs_j
                                    )
                                )
                            else:
                                col2[j] = 0.0

                    for ai in range(n_active):
                        j = active_idx[ai]
                        sc_j = scale[j]
                        ps_j = ctrl_scale[j] if roles[j] == ROLE_EXOGENOUS else sc_j
                        fi_j = first[j]
                        xh_j = sim_xhat[j]
                        d_len = drv_len[j]
                        do_r = has_rate_arr[j]
                        do_e = do_eq_base[j]
                        zj = z_all[j]

                        rate = 0.0
                        se = eq_weights[j, 0] if do_e else 0.0
                        if do_r:
                            acc = rate_weights[j, 0]
                            if compute_epistemic:
                                phi_r[0] = 1.0
                                phi_r[own_pos] = zj
                                for mi in range(d_len):
                                    k = drv_idx[j, mi]
                                    if not finite_x[k]:
                                        continue
                                    p1 = (
                                        (
                                            np.arcsinh(
                                                _normalized_delta(
                                                    value=sim_xhat[k], reference=xh_j, scale=ps_j
                                                )
                                            )
                                            / 3.0
                                        )
                                        if pair_compat[j, k]
                                        else col1[k]
                                    )
                                    phi_r[1 + k] = p1
                                    acc += rate_weights[j, 1 + k] * p1
                                    if do_e:
                                        se += eq_weights[j, 1 + k] * ze_all[k]
                                for mi in range(d_len):
                                    k = drv_idx[j, mi]
                                    if not finite_x[k]:
                                        continue
                                    p2 = col2[k]
                                    phi_r[1 + d + k] = p2
                                    acc += rate_weights[j, 1 + d + k] * p2
                            else:
                                for mi in range(d_len):
                                    k = drv_idx[j, mi]
                                    if not finite_x[k]:
                                        continue
                                    p1 = (
                                        (
                                            np.arcsinh(
                                                _normalized_delta(
                                                    value=sim_xhat[k], reference=xh_j, scale=ps_j
                                                )
                                            )
                                            / 3.0
                                        )
                                        if pair_compat[j, k]
                                        else col1[k]
                                    )
                                    acc += rate_weights[j, 1 + k] * p1
                                    if do_e:
                                        se += eq_weights[j, 1 + k] * ze_all[k]
                                for mi in range(d_len):
                                    k = drv_idx[j, mi]
                                    if not finite_x[k]:
                                        continue
                                    acc += rate_weights[j, 1 + d + k] * col2[k]
                            acc += rw_own[j] * zj
                            rate = acc * sc_j
                            cap = rate_cap_phys[j]
                            if rate > cap:
                                rate = cap
                            elif rate < -cap:
                                rate = -cap
                            if compute_epistemic:
                                q_j = _quad_form_nb(P=rate_precision[j], x=phi_r)
                                has_ctrl_feat = False
                                p0_j = epi_p0[j]
                                if p0_j > 1e-12:
                                    for mi in range(d_len):
                                        k = drv_idx[j, mi]
                                        if roles[k] == ROLE_CONTROL:
                                            v1 = phi_r[1 + k]
                                            v2 = phi_r[1 + d + k]
                                            phi_ctrl[1 + k] = v1
                                            phi_ctrl[1 + d + k] = v2
                                            if v1 != 0.0 or v2 != 0.0:
                                                has_ctrl_feat = True
                                if q_j < 0.0:
                                    q_j = 0.0
                                epi_obs = epi_sig_phys[j] * np.sqrt(q_j)
                                if has_ctrl_feat:
                                    r_u = _ctrl_novelty_excess_nb(
                                        P=rate_precision[j], phi_ctrl=phi_ctrl, p0=p0_j, d=d
                                    )
                                    if r_u > 0.0:
                                        epi_u = epi_prior_phys[j] * np.sqrt(r_u)
                                        epi_step = _safe_hypot(a=epi_obs, b=epi_u)
                                    else:
                                        epi_step = epi_obs
                                    for mi in range(d_len):
                                        k = drv_idx[j, mi]
                                        if roles[k] == ROLE_CONTROL:
                                            phi_ctrl[1 + k] = 0.0
                                            phi_ctrl[1 + d + k] = 0.0
                                else:
                                    epi_step = epi_obs
                                for mi in range(d_len):
                                    k = drv_idx[j, mi]
                                    phi_r[1 + k] = 0.0
                                    phi_r[1 + d + k] = 0.0
                                new_epi = (1.0 - epi_damp[j]) * epi_std[j] + trust_arr[j] * epi_step
                                if new_epi > epi_cap[j]:
                                    new_epi = epi_cap[j]
                                elif new_epi < 0.0:
                                    new_epi = 0.0
                                epi_std[j] = new_epi
                        else:
                            if compute_epistemic:
                                epi_std[j] = 0.0
                            if do_e:
                                for mi in range(d_len):
                                    k = drv_idx[j, mi]
                                    if finite_x[k]:
                                        se += eq_weights[j, 1 + k] * ze_all[k]

                        nx = xh_j + trust_arr[j] * rate + dist_drift_arr[j]
                        if do_e:
                            if se > EQ_LIN_CAP:
                                se = EQ_LIN_CAP
                            elif se < -EQ_LIN_CAP:
                                se = -EQ_LIN_CAP
                            z_eq = fi_j + sc_j * (se * 3.0)
                            if z_eq < lo_b[j]:
                                z_eq = lo_b[j]
                            elif z_eq > hi_b[j]:
                                z_eq = hi_b[j]
                            nx += eq_step_pull[j] * (z_eq - nx)
                        if nx < lo_b[j]:
                            nx = lo_b[j]
                        elif nx > hi_b[j]:
                            nx = hi_b[j]
                        next_xhat[j] = nx

                    for ai in range(n_active):
                        j = active_idx[ai]
                        sim_xhat[j] = next_xhat[j]
                        if compute_epistemic:
                            epi_paths[b, s_idx + 1, j] = epi_std[j]

                sl_w = sim_t % RING_SPAN
                for j in range(d):
                    xh = sim_xhat[j]
                    sim_ring[sl_w, j] = xh
                    xhat_paths[b, s_idx + 1, j] = xh
                sim_stamps[sl_w] = sim_t
        return xhat_paths, epi_paths

    @_kernel
    def _pool(t, base_tuple, binary, roles, ewma_fast, ewma_slow):
        history = base_tuple[0]
        stamps = base_tuple[2]
        last = base_tuple[3]
        first = base_tuple[5]
        scale = base_tuple[6]
        low_b = base_tuple[7]
        high_b = base_tuple[8]
        period = base_tuple[27]
        d = last.shape[0]
        span = stamps.shape[0]
        eff_scales = np.empty(d)
        for j in range(d):
            if binary[j]:
                eff_scales[j] = scale[j]
            else:
                sp_j = (
                    _scaled_delta(value=high_b[j], reference=low_b[j], factor=0.15)
                    if (np.isfinite(low_b[j]) and np.isfinite(high_b[j]))
                    else 0.0
                )
                eff_scales[j] = max(scale[j], sp_j)
        high_f = np.zeros(7)
        low_f = np.zeros(7)
        for j in range(d):
            if not np.isfinite(last[j]) or roles[j] == ROLE_SINK:
                continue
            pj = period[j]
            if pj == 1440:
                lags = (10, 20, 40, 120, 240, 480)
            else:
                lg0 = (10 * pj + 720) // 1440
                if lg0 < 1:
                    lg0 = 1
                lg1 = (20 * pj + 720) // 1440
                if lg1 < 2:
                    lg1 = 2
                lg2 = (40 * pj + 720) // 1440
                if lg2 < 4:
                    lg2 = 4
                lg3 = (120 * pj + 720) // 1440
                if lg3 < 8:
                    lg3 = 8
                lg4 = (240 * pj + 720) // 1440
                if lg4 < 12:
                    lg4 = 12
                lg5 = (480 * pj + 720) // 1440
                if lg5 < 18:
                    lg5 = 18
                lags = (lg0, lg1, lg2, lg3, lg4, lg5)
            es = eff_scales[j]
            x = np.zeros(7)
            if binary[j]:
                x[0] = np.tanh((last[j] - first[j]) / es)
            else:
                x[0] = (
                    np.arcsinh(_normalized_delta(value=last[j], reference=first[j], scale=es)) / 3.0
                )
            for k in range(6):
                at = t - lags[k]
                v = last[j]
                at_ring = at % span
                if at >= 0 and stamps[at_ring] == at and np.isfinite(history[at_ring, j]):
                    v = history[at_ring, j]
                if binary[j]:
                    x[k + 1] = np.tanh((last[j] - v) / es)
                else:
                    x[k + 1] = (
                        np.arcsinh(_normalized_delta(value=last[j], reference=v, scale=es)) / 3.0
                    )
            for k in range(len(x)):
                if x[k] > high_f[k]:
                    high_f[k] = x[k]
                if x[k] < low_f[k]:
                    low_f[k] = x[k]
        ans = np.zeros(NPOOL + 2 * d)
        ans[:7] = high_f
        ans[7:14] = low_f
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
            if not np.isfinite(last[j]) or roles[j] == ROLE_SINK:
                continue
            if binary[j]:
                nb += 1
                bsum += last[j]
                at = t - 120
                at_ring = at % span
                v = last[j]
                if at >= 0 and stamps[at_ring] == at and np.isfinite(history[at_ring, j]):
                    v = history[at_ring, j]
                bact += abs(last[j] - v)
            else:
                nr += 1
                es = eff_scales[j]
                level = (
                    np.arcsinh(_normalized_delta(value=last[j], reference=first[j], scale=es)) / 3.0
                )
                if level > lhi:
                    lhi = level
                if level < llo:
                    llo = level
                lsum += level
                at = t - period[j]
                at_ring = at % span
                v = last[j]
                if at >= 0 and stamps[at_ring] == at and np.isfinite(history[at_ring, j]):
                    v = history[at_ring, j]
                deviation = (
                    np.arcsinh(_normalized_delta(value=last[j], reference=v, scale=es)) / 3.0
                )
                if deviation > dhi:
                    dhi = deviation
                if deviation < dlo:
                    dlo = deviation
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
        for j in range(d):
            if np.isfinite(last[j]):
                if binary[j]:
                    ans[NPOOL + j] = 2.0 * last[j] - 1.0
                else:
                    ans[NPOOL + j] = (
                        np.arcsinh(
                            _normalized_delta(
                                value=last[j], reference=first[j], scale=eff_scales[j]
                            )
                        )
                        / 3.0
                    )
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
            elif np.isfinite(ewma_fast[j]) and np.isfinite(ewma_slow[j]):
                es = eff_scales[j]
                fast_m = np.arcsinh(
                    _normalized_delta(value=last[j], reference=ewma_fast[j], scale=es)
                )
                slow_m = np.arcsinh(
                    _normalized_delta(value=last[j], reference=ewma_slow[j], scale=es)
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
                    _normalized_delta(value=last[j], reference=v, scale=eff_scales[j])
                )
        return ans

    @_kernel
    def _coupled_fused(
        base_tuple,
        cpl_tuple,
        fus_tuple,
        use_fusion,
        raw,
        t,
        binary,
        roles,
        hs,
        width,
        stride,
        lr,
        half,
        decay,
        fourier,
        budget,
        lam,
        fast_decay,
        gate_alpha,
        learn_weights,
        use_lw,
        input_mask,
    ):
        (
            buffer_,
            raw_count,
            clipped,
            quarantined,
            contexts,
            stamps,
            bases,
            bounds,
            issued,
            weights,
            precision,
            risk,
            counts,
            clock,
            current,
            labels,
            seed_buffer,
            seed_count,
            trusted_buffer,
            trusted_count,
            reference_scale,
            rejected_extreme,
            move_ratio,
            anchor_ring,
            gate_mae,
            gate_count,
            gate_clock,
            blended_ring,
            pending_buffer,
            pending_count,
            ewma_fast,
            ewma_slow,
            _forecast_ring,
        ) = cpl_tuple
        d = raw.shape[0]
        has_sink = False
        has_exo = False
        for k in range(d):
            if roles[k] == ROLE_SINK:
                has_sink = True
            elif roles[k] == ROLE_EXOGENOUS:
                has_exo = True
        safe = _admit(
            cpl_tuple=cpl_tuple,
            raw=raw,
            binary=binary,
            roles=roles,
            t=t,
            base_tuple=base_tuple,
            fus_tuple=fus_tuple,
            use_fusion=use_fusion,
            input_mask=input_mask,
        )
        adj = np.zeros((hs.shape[0], d))
        eff_lw = np.ones(d, dtype=np.float64)
        use_eff_lw = use_lw
        if use_lw:
            for j in range(d):
                eff_lw[j] = learn_weights[j]
        if use_fusion:
            dist_prob = fus_tuple[27]
            for j in range(d):
                if dist_prob[j] > DIST_GATE_LO:
                    eff_lw[j] *= _dist_lw(p=dist_prob[j])
                    use_eff_lw = True
        base_ages = base_tuple[1]
        base_span = base_tuple[2].shape[0]
        base_period = base_tuple[27]
        g_decay_base = (72.0 / gate_alpha) if gate_alpha > 0.0 else 720.0
        for h in range(hs.shape[0]):
            origin = t - hs[h]
            ring = origin % stamps.shape[0]
            if origin < 0 or stamps[ring] != origin:
                continue
            max_stale = max(float(hs[h]), 180.0)
            x_ctx = contexts[ring]
            f_ctx = x_ctx.shape[0]
            if has_sink:
                x_phys = x_ctx.copy()
                for k in range(d):
                    if roles[k] == ROLE_SINK:
                        x_phys[NPOOL + k] = 0.0
                        x_phys[NPOOL + d + k] = 0.0
            else:
                x_phys = x_ctx
            x_exo = np.zeros(f_ctx)
            if has_exo:
                for k in range(d):
                    if roles[k] == ROLE_EXOGENOUS:
                        x_exo[NPOOL + k] = x_ctx[NPOOL + k]
                        x_exo[NPOOL + d + k] = x_ctx[NPOOL + d + k]
            px = np.zeros(f_ctx)
            px_sink = np.zeros(f_ctx)
            has_proj = False
            has_proj_sink = False
            q_phys = 0.0
            den = 1.0
            den_sink = 1.0
            den_exo = -1.0
            forget_sum = 0.0
            n_upd = 0
            for j in range(d):
                base_value = bases[ring, h, j]
                bound = bounds[ring, j]
                if not np.isfinite(safe[j]) or not np.isfinite(base_value) or bound <= 0:
                    continue
                lw_j = eff_lw[j] if use_eff_lw else 1.0
                if lw_j <= 0.0:
                    continue
                orig_age = base_ages[origin % base_span, j]
                if not np.isfinite(orig_age) or orig_age > max_stale:
                    continue
                y = safe[j] - adj[h, j]
                pj = base_period[j]
                h_val = float(hs[h])
                g_decay_j = _scale_decay(pj, g_decay_base, 24.0)
                if 6.0 * h_val > g_decay_j:
                    g_decay_j = 6.0 * h_val
                decay_j = _scale_decay(pj, decay, 24.0)
                if 4.0 * h_val > decay_j:
                    decay_j = 4.0 * h_val
                half_j = _scale_decay(pj, half, 480.0)
                if 16.0 * h_val > half_j:
                    half_j = 16.0 * h_val
                forget_half_j = np.exp(-np.log(2.0) / half_j)
                if gate_alpha > 0.0:
                    predicted = blended_ring[ring, h, j]
                    anchor_then = anchor_ring[ring, j]
                    if np.isfinite(predicted) and np.isfinite(anchor_then):
                        dt_g = max(1.0, t - gate_clock[h, j])
                        if dt_g > 60.0:
                            dt_g = 60.0
                        ga = 1.0 - np.exp(-dt_g / g_decay_j)
                        if lw_j < 1.0:
                            ga *= lw_j
                        for gi in range(len(SHRINK_GRID)):
                            estimate = _linear_value(
                                start=anchor_then, end=predicted, fraction=SHRINK_GRID[gi]
                            )
                            loss = min(F64_MAX, abs(y - estimate))
                            if gate_count[h, j] == 0:
                                gate_mae[h, j, gi] = loss
                            else:
                                gate_mae[h, j, gi] += ga * (loss - gate_mae[h, j, gi])
                        gate_count[h, j] += 1
                        gate_clock[h, j] = t
                dt_c = max(1.0, t - clock[h, j])
                max_dt_c = 0.1 * decay_j
                if dt_c > max_dt_c:
                    dt_c = max_dt_c
                alpha = 1.0 - np.exp(-dt_c / decay_j)
                if lw_j < 1.0:
                    alpha *= lw_j
                v0 = min(F64_MAX, abs(y - base_value))
                v1 = min(F64_MAX, abs(y - issued[ring, h, j]))
                if counts[h, j] == 0:
                    risk[h, j, 0] = v0
                    risk[h, j, 1] = v1
                else:
                    risk[h, j, 0] += alpha * (v0 - risk[h, j, 0])
                    risk[h, j, 1] += alpha * (v1 - risk[h, j, 1])
                counts[h, j] += 1
                clock[h, j] = t
                rj = roles[j]
                w = weights[h, j]
                if rj == ROLE_EXOGENOUS:
                    if den_exo < 0.0:
                        den_exo = 1.0 + CPL_PREC_INIT * _dot(w=x_exo, x=x_exo)
                    err = _normalized_delta(value=y, reference=base_value, scale=bound) - _dot(
                        w=w, x=x_exo
                    )
                    if err > 1.0:
                        err = 1.0
                    elif err < -1.0:
                        err = -1.0
                    step_scale = CPL_PREC_INIT * (err / den_exo)
                    if lw_j < 1.0:
                        step_scale *= lw_j
                    level = 0.0
                    for a in range(f_ctx):
                        wa = w[a] + x_exo[a] * step_scale
                        w[a] = wa
                        level += -wa if wa < 0.0 else wa
                    if level > 6.0:
                        inv_l = 6.0 / level
                        for a in range(f_ctx):
                            w[a] *= inv_l
                    labels[h, j] += 1
                elif rj == ROLE_SINK:
                    if not has_proj_sink:
                        if not has_proj:
                            px = _matvec(P=precision[h], x=x_phys)
                            q_phys = 0.0
                            for a in range(f_ctx):
                                xa = x_phys[a]
                                if xa != 0.0:
                                    q_phys += xa * px[a]
                            den = 1.0 + q_phys
                            if den < RLS_DENOMINATOR_FLOOR:
                                den = RLS_DENOMINATOR_FLOOR
                            has_proj = True
                        for a in range(f_ctx):
                            px_sink[a] = px[a]
                        den_sink = den
                        for k in range(d):
                            if roles[k] == ROLE_SINK:
                                c1 = NPOOL + k
                                xc1 = x_ctx[c1]
                                px_sink[c1] = CPL_PREC_INIT * xc1
                                den_sink += CPL_PREC_INIT * xc1 * xc1
                                c2 = NPOOL + d + k
                                xc2 = x_ctx[c2]
                                px_sink[c2] = CPL_PREC_INIT * xc2
                                den_sink += CPL_PREC_INIT * xc2 * xc2
                        has_proj_sink = True
                    err = _normalized_delta(value=y, reference=base_value, scale=bound) - _dot(
                        w=w, x=x_ctx
                    )
                    if err > 1.0:
                        err = 1.0
                    elif err < -1.0:
                        err = -1.0
                    step_scale = err / den_sink
                    if lw_j < 1.0:
                        step_scale *= lw_j
                    level = 0.0
                    for a in range(f_ctx):
                        wa = w[a] + px_sink[a] * step_scale
                        w[a] = wa
                        level += -wa if wa < 0.0 else wa
                    if level > 6.0:
                        inv_l = 6.0 / level
                        for a in range(f_ctx):
                            w[a] *= inv_l
                    labels[h, j] += 1
                else:
                    if not has_proj:
                        px = _matvec(P=precision[h], x=x_phys)
                        q_phys = 0.0
                        for a in range(f_ctx):
                            xa = x_phys[a]
                            if xa != 0.0:
                                q_phys += xa * px[a]
                        den = 1.0 + q_phys
                        if den < RLS_DENOMINATOR_FLOOR:
                            den = RLS_DENOMINATOR_FLOOR
                        has_proj = True
                    err = _normalized_delta(value=y, reference=base_value, scale=bound) - _dot(
                        w=w, x=x_phys
                    )
                    if err > 1.0:
                        err = 1.0
                    elif err < -1.0:
                        err = -1.0
                    step_scale = err / den
                    if lw_j < 1.0:
                        step_scale *= lw_j
                    level = 0.0
                    for a in range(f_ctx):
                        wa = w[a] + px[a] * step_scale
                        w[a] = wa
                        level += -wa if wa < 0.0 else wa
                    if level > 6.0:
                        inv_l = 6.0 / level
                        for a in range(f_ctx):
                            w[a] *= inv_l
                    forget_sum += forget_half_j
                    n_upd += 1
                    labels[h, j] += 1
            if n_upd > 0:
                forget_h = forget_sum / n_upd
                Ph = precision[h]
                if q_phys > RLS_DENOMINATOR_FLOOR and np.isfinite(q_phys):
                    den_h = forget_h + q_phys
                    if den_h < RLS_DENOMINATOR_FLOOR:
                        den_h = RLS_DENOMINATOR_FLOOR
                    if np.isfinite(den_h):
                        alpha_h = (1.0 - (1.0 - forget_h) / q_phys) / den_h
                        if alpha_h != 0.0 and np.isfinite(alpha_h):
                            all_fin_h = True
                            for a in range(f_ctx):
                                if not np.isfinite(px[a]):
                                    all_fin_h = False
                                    break
                            if all_fin_h:
                                for a in range(f_ctx):
                                    pa = px[a]
                                    if pa != 0.0:
                                        for b in range(f_ctx):
                                            pb = px[b]
                                            if pb != 0.0:
                                                Ph[a, b] -= (pa * pb) * alpha_h
                _diag_cap(Ph)
                for a in range(f_ctx):
                    for b in range(f_ctx):
                        v = Ph[a, b]
                        if v > PRECISION_CAP:
                            Ph[a, b] = PRECISION_CAP
                        elif v < -PRECISION_CAP:
                            Ph[a, b] = -PRECISION_CAP
        _ensemble_fused(
            s_tuple=base_tuple,
            raw=safe,
            t=t,
            binary=binary,
            roles=roles,
            hs=hs,
            width=width,
            stride=stride,
            lr=lr,
            half_life=half,
            risk_decay=decay,
            gate=False,
            fourier=fourier,
            adj=adj,
            lam=lam,
            fast_decay=fast_decay,
            learn_weights=eff_lw,
            use_lw=use_eff_lw,
        )
        base_last = base_tuple[3]
        base_scale = base_tuple[6]
        base_low = base_tuple[7]
        base_high = base_tuple[8]
        base_current = base_tuple[25]
        base_codes = base_tuple[29]
        for j in range(d):
            if not binary[j] and np.isfinite(base_last[j]):
                v_l = base_last[j]
                pj = base_period[j]
                tau_f = pj / 48.0
                if tau_f < 2.0:
                    tau_f = 2.0
                elif tau_f > 5.0:
                    tau_f = 5.0
                tau_s = pj / 12.0
                if tau_s < 10.0:
                    tau_s = 10.0
                elif tau_s > 30.0:
                    tau_s = 30.0
                af = 1.0 - np.exp(-1.0 / tau_f)
                as_ = 1.0 - np.exp(-1.0 / tau_s)
                if not np.isfinite(ewma_fast[j]):
                    ewma_fast[j] = v_l
                    ewma_slow[j] = v_l
                else:
                    ewma_fast[j] = _linear_value(start=ewma_fast[j], end=v_l, fraction=af)
                    ewma_slow[j] = _linear_value(start=ewma_slow[j], end=v_l, fraction=as_)
        x = _pool(
            t=t,
            base_tuple=base_tuple,
            binary=binary,
            roles=roles,
            ewma_fast=ewma_fast,
            ewma_slow=ewma_slow,
        )
        f_now = x.shape[0]
        if has_sink:
            x_phys_now = x.copy()
            for k in range(d):
                if roles[k] == ROLE_SINK:
                    x_phys_now[NPOOL + k] = 0.0
                    x_phys_now[NPOOL + d + k] = 0.0
        else:
            x_phys_now = x
        x_exo_now = np.zeros(f_now)
        if has_exo:
            for k in range(d):
                if roles[k] == ROLE_EXOGENOUS:
                    x_exo_now[NPOOL + k] = x[NPOOL + k]
                    x_exo_now[NPOOL + d + k] = x[NPOOL + d + k]
        ring = t % stamps.shape[0]
        for q in range(f_now):
            contexts[ring, q] = x[q]
        stamps[ring] = t
        for h in range(current.shape[1]):
            for j in range(current.shape[2]):
                current[0, h, j] = np.nan
                current[1, h, j] = np.nan
        for j in range(d):
            anchor_ring[ring, j] = base_last[j]

        fast_idx = _fast_horizon_index(hs=hs, period=1440)
        g_peers = np.ones(hs.shape[0])
        if gate_alpha > 0.0:
            for h in range(fast_idx, hs.shape[0]):
                vals = np.empty(d)
                cnt_g = 0
                for c in range(d):
                    if (
                        not binary[c]
                        and roles[c] == ROLE_STATE
                        and np.isfinite(base_last[c])
                        and gate_count[h, c] > 0
                    ):
                        gv = _softmin_grid(gate_mae[h, c], base_scale[c])
                        vals[cnt_g] = 1.0 if gv > 1.0 else gv
                        cnt_g += 1
                if cnt_g > 0:
                    g_peers[h] = np.median(vals[:cnt_g].copy())

        for j in range(d):
            if binary[j]:
                bound = min(F64_MAX, budget * base_scale[j])
            else:
                scaled_span = (
                    _scaled_delta(value=base_high[j], reference=base_low[j], factor=0.12)
                    if (np.isfinite(base_low[j]) and np.isfinite(base_high[j]))
                    else 0.0
                )
                bound = min(F64_MAX, budget * max(base_scale[j], scaled_span))
            bounds[ring, j] = bound
            rj = roles[j]
            x_j = x_exo_now if rj == ROLE_EXOGENOUS else (x if rj == ROLE_SINK else x_phys_now)
            for h in range(hs.shape[0]):
                code = base_codes[t % base_codes.shape[0], h, j]
                candidate = _unscale_forecast(
                    value=np.float64(base_current[ISSUED_ARMS, h, j]), code=code, arm=ISSUED_ARMS
                )
                bases[ring, h, j] = candidate
                if not np.isfinite(candidate):
                    continue
                capped = _dot(w=weights[h, j], x=x_j)
                if capped > 1.0:
                    capped = 1.0
                elif capped < -1.0:
                    capped = -1.0
                coupled_prediction = _physical_value(
                    reference=candidate, scale=bound, offset=capped
                )
                if binary[j]:
                    if coupled_prediction > 1.0:
                        coupled_prediction = 1.0
                    elif coupled_prediction < 0.0:
                        coupled_prediction = 0.0
                issued[ring, h, j] = coupled_prediction
                blend = 0.0
                if counts[h, j] > 0:
                    temp = max(
                        BLEND_RISK_FRACTION * risk[h, j, 0],
                        BLEND_SCALE_FRACTION * base_scale[j],
                        BLEND_TEMPERATURE_FLOOR,
                    )
                    v = (risk[h, j, 0] - risk[h, j, 1]) / temp
                    if v > BLEND_LOGIT_LIMIT:
                        v = BLEND_LOGIT_LIMIT
                    elif v < -BLEND_LOGIT_LIMIT:
                        v = -BLEND_LOGIT_LIMIT
                    blend = 1.0 / (1.0 + np.exp(-v))
                current[0, h, j] = candidate
                blended = _linear_value(start=candidate, end=coupled_prediction, fraction=blend)
                blended_ring[ring, h, j] = blended
                if (
                    gate_alpha > 0.0
                    and h > fast_idx
                    and np.isfinite(base_last[j])
                    and gate_count[h, j] > 0
                ):
                    gv = _softmin_grid(gate_mae[h, j], base_scale[j])
                    g_own = 1.0 if gv > 1.0 else gv
                    if rj in (ROLE_EXOGENOUS, ROLE_SINK):
                        g = g_own
                        if hs[fast_idx] < base_period[j] // 2 and gate_count[fast_idx, j] > 0:
                            gvf = _softmin_grid(prof=gate_mae[fast_idx, j], scale_j=base_scale[j])
                            g_f = 1.0 if gvf > 1.0 else gvf
                            if g_f < 0.55 and g_f < g:
                                g = g_f
                    else:
                        gh = g_peers[h]
                        g = (0.5 * g_own + 0.5 * gh) if gh < 0.65 else g_own
                        if hs[fast_idx] < base_period[j] // 2 and gate_count[fast_idx, j] > 0:
                            gvf = _softmin_grid(prof=gate_mae[fast_idx, j], scale_j=base_scale[j])
                            g_fast = 1.0 if gvf > 1.0 else gvf
                            g_f = 0.5 * g_fast + 0.5 * g_peers[fast_idx]
                            if g_f < 0.55 and g_f < g:
                                g = g_f
                    blended = _linear_value(start=base_last[j], end=blended, fraction=g)
                current[1, h, j] = blended
        if use_fusion:
            _fusion_step(
                fus_tuple=fus_tuple,
                safe=safe,
                t=t,
                binary=binary,
                roles=roles,
                first=base_tuple[5],
                scale=base_tuple[6],
                low=base_tuple[7],
                high=base_tuple[8],
                learn_weights=learn_weights,
                use_lw=use_lw,
                input_mask=input_mask,
            )
        return current

    def coupled_step(
        raw: npt.NDArray[np.float64],
        t: int,
        binary: npt.NDArray[np.bool_],
        hs: npt.NDArray[np.int64],
        width: int,
        stride: int,
        lr: float,
        half: float,
        decay: float,
        fourier: npt.NDArray[np.float64],
        base: EnsembleState,
        state: CoupledState,
        budget: float,
        lam: float,
        fast_decay: float,
        gate_alpha: float,
        fusion: FusionState,
        roles: npt.NDArray[np.uint8] | None = None,
        learn_weights: npt.NDArray[np.float64] | None = None,
        input_mask: npt.NDArray[np.bool_] | None = None,
    ) -> npt.NDArray[np.float64]:
        eff_roles = _default_roles(binary=binary) if roles is None else roles
        use_lw = learn_weights is not None
        lw_arr = learn_weights if learn_weights is not None else np.ones(len(raw), dtype=np.float64)
        eff_mask = _EMPTY_INPUT_MASK if input_mask is None else input_mask
        return _coupled_fused(
            base_tuple=_pack_state(state=base),
            cpl_tuple=_pack_state(state=state),
            fus_tuple=_pack_state(state=fusion),
            use_fusion=True,
            raw=raw,
            t=t,
            binary=binary,
            roles=eff_roles,
            hs=hs,
            width=width,
            stride=stride,
            lr=lr,
            half=half,
            decay=decay,
            fourier=fourier,
            budget=budget,
            lam=lam,
            fast_decay=fast_decay,
            gate_alpha=gate_alpha,
            learn_weights=lw_arr,
            use_lw=use_lw,
            input_mask=eff_mask,
        )

    def fusion_rollout_init(
        fusion: FusionState,
        t_now: int,
        binary: npt.NDArray[np.bool_],
        roles: npt.NDArray[np.uint8],
        last: npt.NDArray[np.float64],
        first: npt.NDArray[np.float64],
        scale: npt.NDArray[np.float64],
        low: npt.NDArray[np.float64],
        high: npt.NDArray[np.float64],
        hold_mask: npt.NDArray[np.bool_],
        include_disturbance: bool = True,
        input_mask: npt.NDArray[np.bool_] | None = None,
    ) -> RolloutWorkspace:
        eff_mask = _EMPTY_INPUT_MASK if input_mask is None else input_mask
        return _fusion_rollout_init(
            fus_tuple=_pack_state(state=fusion),
            t_now=t_now,
            binary=binary,
            roles=roles,
            last=last,
            first=first,
            scale=scale,
            low=low,
            high=high,
            hold_mask=hold_mask,
            include_disturbance=include_disturbance,
            input_mask=eff_mask,
        )

    def fusion_rollout_advance(
        ws: RolloutWorkspace,
        hold_mask: npt.NDArray[np.bool_],
        hold_seq: npt.NDArray[np.float64],
        hold_lens: npt.NDArray[np.int64],
        n_steps: int,
        out_buf: npt.NDArray[np.float64],
        out_epi: npt.NDArray[np.float64],
        compute_epistemic: bool = True,
    ) -> None:
        _fusion_rollout_advance(
            ws=ws,
            hold_mask=hold_mask,
            hold_seq=hold_seq,
            hold_lens=hold_lens,
            n_steps=n_steps,
            out_buf=out_buf,
            out_epi=out_epi,
            compute_epistemic=compute_epistemic,
        )

    def fusion_rollout_time_to(
        ws: RolloutWorkspace,
        hold_mask: npt.NDArray[np.bool_],
        hold_seq: npt.NDArray[np.float64],
        hold_lens: npt.NDArray[np.int64],
        target_j: int,
        level: float,
        sign: float,
        max_steps: int,
        settle_eps: float,
        settle_win: int,
        out_buf: npt.NDArray[np.float64],
        out_epi: npt.NDArray[np.float64],
        compute_epistemic: bool = True,
    ) -> tuple[int, float, int]:
        return _fusion_rollout_time_to(
            ws=ws,
            hold_mask=hold_mask,
            hold_seq=hold_seq,
            hold_lens=hold_lens,
            target_j=target_j,
            level=level,
            sign=sign,
            max_steps=max_steps,
            settle_eps=settle_eps,
            settle_win=settle_win,
            out_buf=out_buf,
            out_epi=out_epi,
            compute_epistemic=compute_epistemic,
        )

    def fusion_rollout_batch(
        ws: RolloutWorkspace,
        hold_mask_batch: npt.NDArray[np.bool_],
        hold_traj_batch: npt.NDArray[np.float64],
        step_to_row: npt.NDArray[np.int64],
        compute_epistemic: bool = True,
        include_sinks: bool = True,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        return _fusion_rollout_batch(
            ws=ws,
            hold_mask_batch=hold_mask_batch,
            hold_traj_batch=hold_traj_batch,
            step_to_row=step_to_row,
            compute_epistemic=compute_epistemic,
            include_sinks=include_sinks,
        )

else:  # pragma: no cover - exercised only when numba is absent

    def _unavailable(*args, **kwargs):  # pragma: no cover
        raise ValueError("numba is not installed; install echo[numba] to use this backend")

    ensemble_step = _unavailable  # type: ignore[assignment]
    coupled_step = _unavailable  # type: ignore[assignment]
    fusion_rollout_init = _unavailable  # type: ignore[assignment]
    fusion_rollout_advance = _unavailable  # type: ignore[assignment]
    fusion_rollout_time_to = _unavailable  # type: ignore[assignment]
    fusion_rollout_batch = _unavailable  # type: ignore[assignment]

cache_callbacks = tuple(_cache_callback_build)
