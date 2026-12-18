"""Per-channel ensemble forecaster for ECHO.

Several simple forecasts ("arms") are issued per reading for every registered
channel; their opinions are blended with a risk-weighted softmin that favours
arms which have been accurate lately. A bounded history window covers 10,080
sample intervals plus the largest horizon. Learning runs online, one sample at
a time, with no pretraining and no replay epochs.

Arms (:data:`ARMS`): filtered persistence (the last accepted value), yesterday,
7-day sample median, analog-day (yesterday's deviation from a similar day),
four online learners (a fast local AR-RLS over fine lags 1..60 min, a DLinear-
style moving-average adaptation, a masked direct-output Fourier learner, plus
adaptive and cumulative seasonal-residual RLS heads with short-lag slopes),
day/median/analog change arms, and a risk-weighted candidate compiled from all
of the above.

Contracts:

- Numerical kernels use explicit inputs. Only checkpoint calls access model
  files. The embedding application owns optional OpenTelemetry collection.
- Historical holds are estimates, never new labels; only accepted reports
  train, and deeply stale origins after multi-hour/day outages do not poison
  risk or learner weights. The outlier gate can suppress a report per channel;
  rejected packets are counted, never silently reinterpreted.
- State is array-only and bounded in stream length: the history ring never
  grows with stream span (per-channel arrays grow only with slot capacity,
  optionally capped by ``max_capacity``). State tensors are owned by the
  forecaster instance; this module's kernels are the only writers.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, BinaryIO, Literal, Protocol, TypedDict, cast

import numpy as np
import numpy.typing as npt
from numpy.lib.npyio import NpzFile

from echo import _checkpoint as checkpoint
from echo import _telemetry as telemetry
from echo._fusion_config import (
    ANALOG_DISTANCE_CAP,
    AR_FEATURES,
    AR_HALF_LIFE,
    AR_LAGS,
    S_FEATURES,
    SEASONAL_CYCLES,
)
from echo._fusion_config import (
    ROLE_CONTROL as ROLE_CONTROL,
)
from echo._fusion_config import (
    ROLE_EXOGENOUS as ROLE_EXOGENOUS,
)
from echo._fusion_config import (
    ROLE_SINK as ROLE_SINK,
)
from echo._fusion_config import (
    ROLE_STATE as ROLE_STATE,
)
from echo._fusion_config import (
    ROLES as ROLES,
)
from echo._numeric import (
    CURRENT_SCALE_MASK,
    F32_MAX,
    F32_TINY,
    F64_MAX,
    ISSUED_ARMS,
    ISSUED_SCALE_MASK,
    LEARNING_LIMIT,
    MIN_GATE_PACKETS,
    PRECISION_CAP,
    SCALE_BITS,
    SCALE_MASK,
    WEIGHT_LIMIT,
    checked_choice,
    checked_horizon,
    checked_real,
    checked_threshold,
    crossing_time,
    knot_interp,
    midpoint,
    mixed_risk,
    normalized_delta,
    observation_scale,
    physical_value,
    require_mapping,
    rls_step,
    sample_median,
    scale_forecasts,
    scaled_delta,
    seasonal_change,
    segment_value,
    unscale_forecast,
    valid_forecast_scales,
)
from echo._numeric import dot as numeric_dot

FloatArray = npt.NDArray[np.float64]
F32Array = npt.NDArray[np.float32]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]
UInt8Array = npt.NDArray[np.uint8]


def default_roles_for_binary(binary: BoolArray) -> UInt8Array:
    """Default per-slot causal roles matching legacy ``kind`` semantics:
    ``binary -> control``, ``real -> state``."""
    return np.where(binary, ROLE_CONTROL, ROLE_STATE).astype(np.uint8)


def can_drive(src_role: int, dst_role: int) -> bool:
    """Return whether a channel with ``src_role`` may causally drive ``dst_role``."""
    if dst_role == ROLE_CONTROL:
        return False
    if dst_role == ROLE_EXOGENOUS:
        return src_role == ROLE_EXOGENOUS
    if dst_role == ROLE_STATE:
        return src_role != ROLE_SINK
    return True


def _validate_roles_array(raw_roles: npt.NDArray[Any], capacity: int) -> UInt8Array:
    """Validate and normalize a checkpoint/API roles array."""
    arr = np.asarray(raw_roles)
    if arr.shape != (capacity,) or arr.dtype.kind not in ("u", "i"):
        raise ValueError("invalid roles")
    if arr.size > 0 and (int(np.min(arr)) < 0 or int(np.max(arr)) >= len(ROLES)):
        raise ValueError("invalid roles")
    return arr.astype(np.uint8, copy=True)


HORIZONS = (10, 20, 40, 120, 240, 480)
"""Default forecast horizons in sample intervals. Each must be below 1,440."""
ARMS = (
    "filtered_persistence",
    "seasonal_day",
    "seasonal_median7",
    "nlinear_online",
    "dlinear_online",
    "elf_masked_online",
    "seasonal_residual_adaptive",
    "seasonal_residual_cumulative",
    "day_change",
    "median7_change",
    "analog_change",
    "candidate",
)
"""Arm names, in issued order; index 11 is the risk-weighted blend."""


class _ThresholdReached(TypedDict):
    status: Literal["already_reached", "issued_mean_curve_crossing"]
    minutes: float


class _ThresholdMissed(TypedDict):
    status: Literal["no_mean_curve_crossing"]
    minutes: None
    censor_minutes: int


class _ThresholdUnknown(TypedDict):
    status: Literal["never_observed"]
    minutes: None


type ThresholdResult = _ThresholdReached | _ThresholdMissed | _ThresholdUnknown
"""Only missed crossings carry a censor horizon. Reached levels have a numeric time."""


_MIN_PERIOD = 12
_MAX_PERIOD = 1440
_PERIOD_EXPONENT = np.finfo(np.float64).maxexp // 8
_LOG_WEIGHT_FLOOR = -50.0
STATE_FIELDS = (
    "history",
    "ages",
    "stamps",
    "last",
    "last_time",
    "first",
    "scale",
    "low",
    "high",
    "packet_buffer",
    "packets",
    "rejections",
    "nlinear_weights",
    "nlinear_precision",
    "dlinear_weights",
    "elf_weights",
    "elf_precision",
    "analog_weights",
    "analog_precision",
    "cumulative_weights",
    "cumulative_precision",
    "issued",
    "risk",
    "risk_count",
    "risk_time",
    "current",
    "labels",
    "period",
    "period_score",
    "issued_scale",
)
"""Canonical field order used for checkpointing."""

_OPTIONAL_ENSEMBLE_FIELDS = frozenset({"period", "period_score", "issued_scale"})

CHECKPOINT_KEYS: dict[str, str] = {
    "nlinear_weights": "n_weights",
    "nlinear_precision": "n_inverse",
    "dlinear_weights": "d_weights",
    "elf_weights": "e_weights",
    "elf_precision": "e_inverse",
    "analog_weights": "a_weights",
    "analog_precision": "a_inverse",
    "cumulative_weights": "c_weights",
    "cumulative_precision": "c_inverse",
}


def checkpoint_key(name: str) -> str:
    """Checkpoint array key for a :data:`STATE_FIELDS` entry."""
    return CHECKPOINT_KEYS.get(name, name)


# Channel axis of each state tensor, used by retire() to clear one generation.
_CHANNEL_AXIS: dict[str, int] = {
    "history": 1,
    "ages": 1,
    "last": 0,
    "last_time": 0,
    "first": 0,
    "scale": 0,
    "low": 0,
    "high": 0,
    "packet_buffer": 0,
    "packets": 0,
    "rejections": 0,
    "nlinear_weights": 1,
    "nlinear_precision": 1,
    "dlinear_weights": 1,
    "elf_weights": 1,
    "elf_precision": 1,
    "analog_weights": 1,
    "analog_precision": 1,
    "cumulative_weights": 1,
    "cumulative_precision": 1,
    "issued": 2,
    "risk": 1,
    "risk_count": 1,
    "risk_time": 1,
    "current": 2,
    "labels": 1,
    "period": 0,
    "period_score": 0,
    "issued_scale": 2,
}


@dataclass(slots=True)
class EnsembleState:
    """Mutable, array-only state of the per-channel ensemble.

    Owned by the forecaster instance; only this module's kernels write to it.
    Axis slot ``j`` is channel ``j``. Field dtypes/shapes are the checkpoint
    contract (see :data:`STATE_FIELDS`).
    """

    history: FloatArray
    ages: FloatArray
    stamps: IntArray
    last: FloatArray
    last_time: FloatArray
    first: FloatArray
    scale: FloatArray
    low: FloatArray
    high: FloatArray
    packet_buffer: FloatArray
    packets: IntArray
    rejections: IntArray
    nlinear_weights: FloatArray
    nlinear_precision: FloatArray
    dlinear_weights: FloatArray
    elf_weights: FloatArray
    elf_precision: FloatArray
    analog_weights: FloatArray
    analog_precision: FloatArray
    cumulative_weights: FloatArray
    cumulative_precision: FloatArray
    issued: F32Array
    risk: FloatArray
    risk_count: IntArray
    risk_time: FloatArray
    current: F32Array
    labels: IntArray
    period: IntArray
    period_score: FloatArray
    issued_scale: IntArray  # (origin ring, horizon, slot), see scale_forecasts


def fourier_basis(width: int) -> FloatArray:
    """Orthogonal real coordinates for the low-frequency conjugate Fourier
    pairs over a window of ``width`` samples (12 harmonics -> 24 rows)."""
    q = np.arange(width, dtype=float)
    out: list[FloatArray] = []
    for k in range(1, 13):
        out.extend(
            [
                np.sqrt(2.0 / width) * np.cos(2 * np.pi * k * q / width),
                np.sqrt(2.0 / width) * np.sin(2 * np.pi * k * q / width),
            ]
        )
    return cast(FloatArray, np.array(out))  # pyright: ignore[reportUnnecessaryCast] - np.array collapses the list[FloatArray] typing


def allocate_state(
    capacity: int,
    horizons: Sequence[int] | IntArray,
    width: int,
    ridge: float,
) -> EnsembleState:
    """Allocate a fresh, bounded state for ``capacity`` channels.

    The history ring is ``7 * 1440 + max(horizon) + 2`` minutes: 7 days of
    seasonal history plus the maximum target delay. Never grows with stream
    span.
    """
    hs = np.asarray(horizons, dtype=np.int64)
    span = 7 * 1440 + int(hs.max()) + 2
    buckets = int(hs.max()) + 1
    h_count = len(hs)
    d = capacity
    d_features = 2 * width + 2

    nlinear_weights = np.zeros((h_count, d, AR_FEATURES))
    dlinear_weights = np.zeros((h_count, d, d_features))
    for q in range(width):
        dlinear_weights[:, :, q] = 1.0 / width
        dlinear_weights[:, :, width + q] = 1.0 / width
    analog_weights = np.zeros((h_count, d, S_FEATURES))
    # RLS precision: zeros + diagonal fill (matches the reference allocation);
    # np.empty would leave off-diagonals holding allocator garbage, and the
    # first recursive update reads the whole matrix through P @ x.
    nlinear_precision = np.zeros((h_count, d, AR_FEATURES, AR_FEATURES))
    elf_precision = np.zeros((h_count, d, 24, 24))
    analog_precision = np.zeros((h_count, d, S_FEATURES, S_FEATURES))
    cumulative_precision = np.zeros((h_count, d, S_FEATURES, S_FEATURES))
    inv_r = min(PRECISION_CAP, 1.0 / ridge)
    for h in range(h_count):
        for j in range(d):
            np.fill_diagonal(nlinear_precision[h, j], inv_r)
            np.fill_diagonal(elf_precision[h, j], inv_r)
            np.fill_diagonal(analog_precision[h, j], inv_r)
            np.fill_diagonal(cumulative_precision[h, j], inv_r)

    return EnsembleState(
        history=np.full((span, d), np.nan),
        ages=np.full((span, d), np.nan),
        stamps=np.full(span, -1, dtype=np.int64),
        last=np.full(d, np.nan),
        last_time=np.zeros(d),
        first=np.zeros(d),
        scale=np.ones(d),
        low=np.full(d, np.inf),
        high=np.full(d, -np.inf),
        packet_buffer=np.full((d, 9), np.nan),
        packets=np.zeros(d, dtype=np.int64),
        rejections=np.zeros(d, dtype=np.int64),
        nlinear_weights=nlinear_weights,
        nlinear_precision=nlinear_precision,
        dlinear_weights=dlinear_weights,
        elf_weights=np.zeros((h_count, d, 24)),
        elf_precision=elf_precision,
        analog_weights=analog_weights,
        analog_precision=analog_precision,
        cumulative_weights=analog_weights.copy(),
        cumulative_precision=cumulative_precision,
        issued=np.full((buckets, h_count, d, ISSUED_ARMS), np.nan, dtype=np.float32),
        risk=np.zeros((h_count, d, ISSUED_ARMS)),
        risk_count=np.zeros((h_count, d), dtype=np.int64),
        risk_time=np.zeros((h_count, d)),
        current=np.full((ISSUED_ARMS + 1, h_count, d), np.nan, dtype=np.float32),
        labels=np.zeros((h_count, d), dtype=np.int64),
        period=np.full(d, 1440, dtype=np.int64),
        period_score=np.zeros(d, dtype=np.float64),
        issued_scale=np.zeros((buckets, h_count, d), dtype=np.int64),
    )


def _next_capacity(old_d: int, max_capacity: int | None = None) -> int:
    """Growth schedule: double below 32, then grow linearly by +16.

    With ``max_capacity`` set, growth is clamped to it and a full model at
    ``max_capacity`` raises ``ValueError("capacity exhausted ...")``.
    """
    grown = max(1, old_d * 2) if old_d < 32 else old_d + 16
    if max_capacity is None:
        return grown
    if old_d >= max_capacity:
        raise ValueError(
            f"capacity exhausted (max_capacity={max_capacity}); "
            "retire a channel or raise max_capacity"
        )
    return min(grown, max_capacity)


def resize_state(
    state: EnsembleState,
    new_capacity: int,
    horizons: Sequence[int] | IntArray,
    width: int,
    ridge: float,
) -> EnsembleState:
    """Allocate a larger :class:`EnsembleState` preserving all existing slots bit-for-bit."""
    old_d = len(state.last)
    if new_capacity <= old_d:
        raise ValueError(f"new_capacity ({new_capacity}) must exceed current capacity ({old_d})")
    new = allocate_state(capacity=new_capacity, horizons=horizons, width=width, ridge=ridge)
    new.stamps[:] = state.stamps
    src_arrays = state_arrays(state)
    dst_arrays = state_arrays(new)
    for field_name, axis in _CHANNEL_AXIS.items():
        src = src_arrays[field_name]
        dst = dst_arrays[field_name]
        selector: list[slice] = [slice(None)] * dst.ndim
        selector[axis] = slice(0, old_d)
        dst[tuple(selector)] = src
    return new


def _effective_stride(period: int, width: int, base_stride: int) -> int:
    """Context sampling stride scaled to the inferred cycle (bit-identical at 1440)."""
    if period == 1440:
        return base_stride
    return max(1, (period + width // 2) // width)


def scale_decay(period: int, base_val: float, floor_val: float) -> float:
    """Scale a 1-minute forgetting/risk time constant to the inferred cycle."""
    if period == 1440:
        return base_val
    return max(floor_val, base_val * (period / 1440.0))


def fast_horizon_index(hs: Sequence[int] | IntArray, period: int = 1440) -> int:
    """Horizon index in ``hs`` closest in log-space to ``max(1.0, period / 36.0)``.

    At defaults ``HORIZONS = (10, 20, 40, 120, 240, 480)`` and ``period = 1440``,
    ``target = 40.0`` selects index ``2`` (bit-identical to ``_FAST_HORIZON = 2``).
    """
    n = len(hs)
    if n == 0:
        raise ValueError("horizons must be non-empty")
    target = max(1.0, float(period) / 36.0)
    log_t = math.log(target)
    best_i = 0
    best_d = abs(math.log(max(1.0, float(hs[0]))) - log_t)
    for i in range(1, n):
        dist = abs(math.log(max(1.0, float(hs[i]))) - log_t)
        if dist < best_d:
            best_d = dist
            best_i = i
    return best_i


def _seasonal_phase_median(
    history: FloatArray,
    stamps: IntArray,
    t_now: int,
    j: int,
    h_int: int,
    period: int,
) -> tuple[float, float]:
    """7-cycle median and support (0..1) at phase ``(t_now + h_int) mod period``."""
    rem = h_int % period
    vals = np.empty(shape=SEASONAL_CYCLES, dtype=np.float64)
    n = 0
    for days in range(1, SEASONAL_CYCLES + 1):
        k = (t_now + rem - days * period) if rem > 0 else (t_now - days * period)
        v = history_value(history=history, stamps=stamps, index=k, j=j, fallback=np.nan)
        if np.isfinite(v):
            vals[n] = v
            n += 1
    if n == 0:
        return math.nan, 0.0
    return sample_median(values=vals[:n]), n / float(SEASONAL_CYCLES)


def _target_base_at(
    history: FloatArray,
    stamps: IntArray,
    t_now: int,
    j: int,
    h: int,
    period: int,
    mu_j: float,
) -> float:
    """Blend the phase median at one integer tick with the long-run mean."""
    median, support = _seasonal_phase_median(
        history=history, stamps=stamps, t_now=t_now, j=j, h_int=h, period=period
    )
    if not math.isfinite(median):
        return mu_j
    full_weight_cycles = 3.0
    cycles = min(full_weight_cycles, support * SEASONAL_CYCLES)
    return segment_value(x=cycles, x0=0.0, x1=full_weight_cycles, y0=mu_j, y1=median)


def extrapolate_prediction(
    history: FloatArray,
    stamps: IntArray,
    t_now: int,
    j: int,
    h: float,
    h_max: float,
    p_max: float,
    period: int,
    mu_j: float,
    is_binary: bool,
) -> float:
    """Smoothly continue a forecast past ``h_max`` via damped anomaly + diurnal phase."""

    def target(*, tick: int) -> float:
        return _target_base_at(
            history=history, stamps=stamps, t_now=t_now, j=j, h=tick, period=period, mu_j=mu_j
        )

    # The last configured horizon is an integer. Keep a fractional phase
    # displacement separate until the large seasonal terms have cancelled.
    tb_max = target(tick=int(h_max))
    nearest = round(h)
    anchor = tb_max if nearest == h_max else target(tick=nearest)
    distance = abs(h - nearest)
    other = target(tick=nearest + (1 if h > nearest else -1)) if distance else anchor
    tau_p = max(float(period), h_max)
    elapsed = (h - h_max) / tau_p
    half_remaining = 0.5
    if elapsed <= -math.log(half_remaining):
        # Anchor the first half of the decay at the issued forecast. Computing
        # exp(-elapsed) directly can erase the entire change near h_max.
        change = scaled_delta(value=tb_max, reference=p_max, factor=-math.expm1(-elapsed))
        phase = scaled_delta(value=other, reference=anchor, factor=distance)
        terms = (anchor, -tb_max, phase, p_max, change)
        try:
            pred = math.fsum(terms)
        except OverflowError:
            # Five finite terms may overflow before the opposing terms cancel.
            pred = 8.0 * math.fsum(term * 0.125 for term in terms)
        pred = min(F64_MAX, max(-F64_MAX, pred))
    else:
        tb_h = segment_value(x=distance, x0=0.0, x1=1.0, y0=anchor, y1=other)
        decay = math.exp(-elapsed)
        anomaly = p_max - tb_max
        if math.isfinite(anomaly):
            pred = min(F64_MAX, max(-F64_MAX, tb_h + decay * anomaly))
        else:
            # A damped difference can be representable even when the raw one is not.
            pred = seasonal_change(anchor=tb_h, level=decay * p_max, base=decay * tb_max)
    if is_binary:
        if pred < 0.0:
            pred = 0.0
        elif pred > 1.0:
            pred = 1.0
    return pred


def detect_period(
    x: FloatArray,
    min_p: int = _MIN_PERIOD,
    max_p: int = _MAX_PERIOD,
) -> tuple[int, float]:
    """Infer the dominant fundamental cycle period from a contiguous 1D slice.

    Uses overlap-normalized FFT autocorrelation on both linearly detrended
    levels and 5-step differences (cancelling multi-day trends), scored with a
    harmonic-comb peak-vs-half-cycle-trough contrast (cancelling even harmonics
    and random walks), a bimodal half-period guard, and fundamental divisor
    reduction (cancelling odd harmonics). Returns ``(1440, score)`` when no
    clear periodicity exists.
    """
    n = len(x)
    fin = np.isfinite(x)
    if int(np.sum(fin)) < max(4 * min_p, 240):
        return 1440, 0.0
    idx = np.arange(n, dtype=np.float64)
    samples = x[fin]
    # ACF normalization multiplies two sums of squares. Keep four powers
    # of the signal plus the window lengths within the float64 exponent.
    exponent = math.frexp(float(np.max(np.abs(samples))))[1]
    if exponent > _PERIOD_EXPONENT:
        samples = np.ldexp(samples, _PERIOD_EXPONENT - exponent)
        samples -= samples[0]
    y = np.interp(idx, idx[fin], samples)
    t_c = idx - float(np.mean(idx))
    dt = float(np.dot(t_c, t_c))
    slope = float(np.dot(t_c, y - float(np.mean(y)))) / dt if dt > 0.0 else 0.0
    z = (y - float(np.mean(y))) - slope * t_c

    def _acf(sig: FloatArray, lm: int) -> FloatArray:
        m = len(sig)
        nfft = 1 << int(np.ceil(np.log2(2 * m)))
        f = np.fft.rfft(sig, n=nfft)
        ac = np.fft.irfft(f * np.conj(f), n=nfft)[:m]
        if ac[0] <= 1e-12:
            return np.zeros(lm + 1, dtype=np.float64)
        cs = np.concatenate((np.array([0.0]), np.cumsum(sig * sig)))
        lags = np.arange(0, lm + 1)
        return ac[lags] / np.sqrt(np.maximum(cs[m - lags] * (cs[m] - cs[lags]), 1e-24))

    l_max = min(int(2.6 * max_p), n - max(16, n // 5))
    p_hi = min(max_p, (2 * l_max) // 5)
    if p_hi < min_p:
        return 1440, 0.0

    r_lvl = _acf(z, l_max)
    w = 5
    d5 = y[w:] - y[:-w]
    d5 = d5 - float(np.mean(d5))
    l_max_d = min(l_max, len(d5) - max(16, len(d5) // 5))
    r_d5 = _acf(d5, l_max_d) if l_max_d >= 90 else np.zeros(l_max + 1, dtype=np.float64)

    def _comb(r: FloatArray, lm: int, p_lo: int) -> FloatArray:
        hi_p = min(p_hi, (2 * lm) // 5)
        sc = np.zeros(p_hi + 1, dtype=np.float64)
        for p in range(p_lo, hi_p + 1):
            if r[p] < r[p - 1] or r[p] < r[p + 1]:
                continue
            half = p // 2
            if r[p] <= 0.20 or r[2 * p] <= 0.08 or r[2 * p] > r[p] + 0.12:
                continue
            s_sum = 0.0
            m_cnt = 0
            for mult in range(1, 6):
                pk = mult * p
                hi = pk + half
                if hi > lm:
                    break
                lo = pk - half
                s_sum += float(r[pk]) - 0.5 * (float(r[lo]) + float(r[hi]))
                m_cnt += 1
            if m_cnt >= 2:
                sc[p] = s_sum / m_cnt
        return sc

    sc_lvl = _comb(r_lvl, l_max, min_p)
    sc_d5 = _comb(r_d5, l_max_d, max(min_p, 36)) if l_max_d >= 90 else np.zeros_like(sc_lvl)
    scores = np.maximum(sc_lvl, sc_d5)

    best_p = int(np.argmax(scores))
    best_sc = float(scores[best_p])
    if best_sc < 0.30:
        return 1440, best_sc

    chosen = best_p
    for div in range(best_p // min_p, 1, -1):
        cand = int(round(best_p / div))
        if cand < min_p:
            continue
        lo_c = max(min_p, cand - 2)
        hi_c = min(p_hi, cand + 2)
        sub_p = lo_c + int(np.argmax(scores[lo_c : hi_c + 1]))
        if scores[sub_p] >= max(0.30, 0.40 * best_sc):
            chosen = sub_p
            break
    return chosen, float(scores[chosen])


def _best_period_consensus(
    hits: list[tuple[int, float]],
    active_n: int,
) -> tuple[int, float, bool]:
    """Quorum-guarded period consensus helper."""
    if not hits:
        return 1440, 0.0, False
    quorum = 2 if active_n >= 3 else 1
    best_cluster_p = 1440
    best_cluster_sc = 0.0
    best_cluster_sz = 0
    for p_anchor, _ in hits:
        members = [(p, sc) for p, sc in hits if abs(p - p_anchor) <= 3]
        if len(members) >= quorum:
            mean_sc = float(np.mean([sc for _, sc in members]))
            if (len(members), mean_sc) > (best_cluster_sz, best_cluster_sc):
                best_cluster_sz = len(members)
                best_cluster_sc = mean_sc
                best_cluster_p = int(round(float(np.median([p for p, _ in members]))))
    if best_cluster_sz >= quorum:
        return best_cluster_p, best_cluster_sc, True
    return 1440, 0.0, False


def refresh_periods(
    t: int,
    s: EnsembleState,
    binary: BoolArray,
    width: int,
    ridge: float,
    *,
    share_consensus: bool = False,
    roles: UInt8Array | None = None,
    learn_weights: FloatArray | None = None,
) -> BoolArray:
    """Periodically re-estimate each active non-control real channel's diurnal
    period from its recent history ring. Returns a bool mask of channels whose
    cadence shifted substantially (triggering clean seasonal-learner reset).

    Channels whose ``learn_weights`` entry is not ``> 0`` (``0`` or nan) are
    frozen: their period, period score, learners, risk and issued ring are
    left untouched (their history still informs the shared consensus)."""
    d = len(s.last)
    eff_roles = default_roles_for_binary(binary) if roles is None else roles
    changed = np.zeros(d, dtype=bool)
    if t < 720 or not (t in (720, 1440, 2880, 4800) or (t > 4800 and t % 2880 == 0)):
        return changed
    span = len(s.stamps)
    win_n = min(t, 4800, span)
    start = t - win_n
    idxs = (np.arange(start, t, dtype=np.int64)) % span
    valid_rows = s.stamps[idxs] == np.arange(start, t, dtype=np.int64)

    cand_p = np.full(d, 1440, dtype=np.int64)
    cand_sc = np.zeros(d, dtype=np.float64)
    active_exo = 0
    active_state = 0
    active_sink = 0
    hits_exo: list[tuple[int, float]] = []
    hits_state: list[tuple[int, float]] = []
    hits_sink: list[tuple[int, float]] = []
    for j in range(d):
        rj = int(eff_roles[j])
        if binary[j] or rj == ROLE_CONTROL or not np.isfinite(s.last[j]):
            continue
        series = np.where(valid_rows, s.history[idxs, j], np.nan)
        p_hat, sc_hat = detect_period(series)
        cand_p[j] = p_hat
        cand_sc[j] = sc_hat
        active_sink += 1
        if rj == ROLE_EXOGENOUS:
            active_exo += 1
            active_state += 1
        elif rj == ROLE_STATE:
            active_state += 1
        if sc_hat >= 0.40:
            hit = (p_hat, sc_hat)
            hits_sink.append(hit)
            if rj == ROLE_EXOGENOUS:
                hits_exo.append(hit)
                hits_state.append(hit)
            elif rj == ROLE_STATE:
                hits_state.append(hit)

    # Multi-channel consensus stays strictly causally clean:
    # - exogenous consensus uses only exogenous channels
    # - state consensus uses state + exogenous (never sink)
    # - sink consensus may use state + exogenous + sink
    if share_consensus:
        exo_p, exo_sc, has_exo_c = _best_period_consensus(hits=hits_exo, active_n=active_exo)
        st_p, st_sc, has_st_c = _best_period_consensus(hits=hits_state, active_n=active_state)
        sk_p, sk_sc, has_sk_c = _best_period_consensus(hits=hits_sink, active_n=active_sink)
        for j in range(d):
            rj = int(eff_roles[j])
            if binary[j] or rj == ROLE_CONTROL or not np.isfinite(s.last[j]):
                continue
            if cand_sc[j] >= 0.30:
                continue
            if rj == ROLE_EXOGENOUS and has_exo_c:
                cand_p[j] = exo_p
                cand_sc[j] = 0.8 * exo_sc
            elif rj == ROLE_STATE and has_st_c:
                cand_p[j] = st_p
                cand_sc[j] = 0.8 * st_sc
            elif rj == ROLE_SINK and has_sk_c:
                cand_p[j] = sk_p
                cand_sc[j] = 0.8 * sk_sc

    h_count = s.risk.shape[0]
    inv_r = min(PRECISION_CAP, 1.0 / ridge)
    for j in range(d):
        rj = int(eff_roles[j])
        if binary[j] or rj == ROLE_CONTROL or not np.isfinite(s.last[j]):
            continue
        if learn_weights is not None and not (float(learn_weights[j]) > 0.0):
            continue
        if cand_sc[j] < 0.30:
            continue
        old_p = int(s.period[j])
        old_sc = float(s.period_score[j])
        new_p = int(cand_p[j])
        new_sc = float(cand_sc[j])
        if new_p == old_p:
            if new_sc > old_sc:
                s.period_score[j] = new_sc
            continue
        # Never jump upward from a locked fundamental period to an integer multiple
        if old_p != 1440 and new_p > old_p:
            mult = int(round(new_p / old_p))
            if mult >= 2 and abs(new_p - mult * old_p) <= max(4, mult * 2):
                continue
        if old_p == 1440 or abs(new_p - old_p) <= 3 or new_sc > old_sc + 0.25:
            s.period[j] = new_p
            s.period_score[j] = new_sc
            if abs(new_p - old_p) > 3:
                changed[j] = True
                # Reset stride- and period-dependent learners cleanly for channel j
                s.dlinear_weights[:, j, :] = 0.0
                s.dlinear_weights[:, j, : 2 * width] = 1.0 / width
                s.elf_weights[:, j, :] = 0.0
                s.elf_precision[:, j, :, :] = 0.0
                s.analog_weights[:, j, :] = 0.0
                s.analog_precision[:, j, :, :] = 0.0
                s.cumulative_weights[:, j, :] = 0.0
                s.cumulative_precision[:, j, :, :] = 0.0
                for h in range(h_count):
                    np.fill_diagonal(s.elf_precision[h, j], inv_r)
                    np.fill_diagonal(s.analog_precision[h, j], inv_r)
                    np.fill_diagonal(s.cumulative_precision[h, j], inv_r)
                s.risk[:, j, :] = 0.0
                s.risk_count[:, j] = 0
                s.issued[:, :, j, :] = np.nan
                s.issued_scale[:, :, j] = 0
    return changed


def state_arrays(
    state: EnsembleState,
) -> dict[str, FloatArray | F32Array | IntArray]:
    """Field name -> array view, in :data:`STATE_FIELDS` checkpoint order."""
    return {name: getattr(state, name) for name in STATE_FIELDS}


def history_value(
    history: FloatArray,
    stamps: IntArray,
    index: int,
    j: int,
    fallback: float,
) -> float:
    """Timestamp-checked ring read with a caller-supplied fallback."""
    if index < 0:
        return fallback
    slot = index % len(stamps)
    if stamps[slot] != index or not np.isfinite(history[slot, j]):
        return fallback
    return float(history[slot, j])


def day_weights(
    history: FloatArray,
    stamps: IntArray,
    scale: FloatArray,
    t: int,
    binary: BoolArray | None = None,
    period: int = 1440,
    roles: UInt8Array | None = None,
    target_role: int = ROLE_STATE,
) -> tuple[FloatArray, float]:
    """Similarity of the state now to the state at ``t - (k+1)*period``, k = 0..5,
    respecting causal channel roles:

    - For ``ROLE_EXOGENOUS`` targets: match only over ``ROLE_EXOGENOUS`` channels
      (real exogenous first, falling back to all finite exogenous).
    - For ``ROLE_STATE`` / ``ROLE_CONTROL`` / ``ROLE_SINK`` targets: match over
      real ``ROLE_STATE`` + ``ROLE_EXOGENOUS`` channels (excluding ``control`` and
      ``sink``), falling back to all non-sink finite channels (and all finite
      channels only when ``target_role == ROLE_SINK``).

    Distances self-normalise (softmin with the median distance as scale).
    Returns (weights, day-match confidence)."""
    d = len(scale)
    if roles is not None:
        eff_roles = roles
    elif binary is not None:
        eff_roles = default_roles_for_binary(binary)
    else:
        eff_roles = np.full(shape=d, fill_value=ROLE_STATE, dtype=np.uint8)
    exo_only = target_role == ROLE_EXOGENOUS
    allow_sink_fallback = target_role == ROLE_SINK
    shape_lags = (
        max(1, period // 24),
        max(2, period // 12),
        max(4, period // 6),
        max(8, period // 3),
    )
    dist = np.full(6, np.nan)
    for k in range(6):
        b = t - (k + 1) * period
        if b < 0 or stamps[b % len(stamps)] != b:
            continue
        total = 0.0
        n = 0
        for c in range(d):
            rc = int(eff_roles[c])
            is_bin_c = bool(binary[c]) if binary is not None else False
            if exo_only:
                if rc != ROLE_EXOGENOUS or is_bin_c:
                    continue
            else:
                if rc not in (ROLE_STATE, ROLE_EXOGENOUS) or is_bin_c:
                    continue
            xn = history_value(history, stamps, t, c, np.nan)
            xb = history_value(history, stamps, b, c, np.nan)
            if not (np.isfinite(xn) and np.isfinite(xb)):
                continue
            total += min(ANALOG_DISTANCE_CAP, abs(xn - xb) / scale[c])
            n += 1
            for lag in shape_lags:
                pn = history_value(history, stamps, t - lag, c, xn)
                pb = history_value(history, stamps, b - lag, c, xb)
                total += min(ANALOG_DISTANCE_CAP, abs((xn - pn) - (xb - pb)) / scale[c])
                n += 1
        if n == 0:
            for c in range(d):
                rc = int(eff_roles[c])
                if exo_only:
                    if rc != ROLE_EXOGENOUS:
                        continue
                elif rc == ROLE_SINK:
                    continue
                xn = history_value(history=history, stamps=stamps, index=t, j=c, fallback=np.nan)
                xb = history_value(history=history, stamps=stamps, index=b, j=c, fallback=np.nan)
                if not (np.isfinite(xn) and np.isfinite(xb)):
                    continue
                total += min(ANALOG_DISTANCE_CAP, abs(xn - xb) / scale[c])
                n += 1
                for lag in shape_lags:
                    pn = history_value(
                        history=history, stamps=stamps, index=t - lag, j=c, fallback=xn
                    )
                    pb = history_value(
                        history=history, stamps=stamps, index=b - lag, j=c, fallback=xb
                    )
                    total += min(ANALOG_DISTANCE_CAP, abs((xn - pn) - (xb - pb)) / scale[c])
                    n += 1
        if n == 0 and allow_sink_fallback:
            for c in range(d):
                xn = history_value(history, stamps, t, c, np.nan)
                xb = history_value(history, stamps, b, c, np.nan)
                if not (np.isfinite(xn) and np.isfinite(xb)):
                    continue
                total += min(ANALOG_DISTANCE_CAP, abs(xn - xb) / scale[c])
                n += 1
                for lag in shape_lags:
                    pn = history_value(history, stamps, t - lag, c, xn)
                    pb = history_value(history, stamps, b - lag, c, xb)
                    total += min(ANALOG_DISTANCE_CAP, abs((xn - pn) - (xb - pb)) / scale[c])
                    n += 1
        if n > 0:
            dist[k] = total / n
    weights = np.zeros(6)
    conf = 0.0
    live = [float(dist[k]) for k in range(6) if np.isfinite(dist[k])]
    if live:
        arr = np.array(live)
        tau = max(float(np.median(arr)), 1e-6)
        best = float(np.min(arr))
        for k in range(6):
            if np.isfinite(dist[k]):
                weights[k] = np.exp(-(dist[k] - best) / tau)
        conf = 1.0 - best / max(float(np.mean(arr)), 1e-9)
    return weights, conf


def analog(
    history: FloatArray,
    stamps: IntArray,
    t: int,
    j: int,
    horizon: int,
    anchor: float,
    weights: FloatArray,
    period: int = 1440,
) -> tuple[float, float]:
    """Weighted analog-day change and the best single analog change found."""
    rem = horizon % period
    if rem == 0:
        return 0.0, 0.0
    num = 0.0
    den = 0.0
    best_v = 0.0
    best_w = -1.0
    for k in range(6):
        w = float(weights[k])
        if w <= 0.0:
            continue
        b = t - (k + 1) * period
        u = history_value(history, stamps, b, j, np.nan)
        v = history_value(history, stamps, b + rem, j, np.nan)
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


def seasons(
    history: FloatArray,
    stamps: IntArray,
    t: int,
    j: int,
    horizon: int,
    anchor: float,
    period: int = 1440,
) -> tuple[float, float, float, float, float, float, float]:
    """Seasonal baselines: previous cycle, 7-cycle median, and change-of-baseline
    forms built from the ringed history (phase-safe for ``horizon >= period``).
    Returns (day, median, day-change versus previous cycle, median-change
    versus median-base, base, median-base, support)."""
    rem = horizon % period
    vals = np.empty(SEASONAL_CYCLES)
    bases = np.empty(SEASONAL_CYCLES)
    n = 0
    for days in range(1, SEASONAL_CYCLES + 1):
        b = t - days * period
        k = (t + rem - days * period) if rem > 0 else b
        v = history_value(history, stamps, k, j, np.nan)
        u = history_value(history, stamps, b, j, np.nan)
        if np.isfinite(v) and np.isfinite(u):
            vals[n] = v
            bases[n] = u
            n += 1
    day_idx = (t + rem - period) if rem > 0 else (t - period)
    day = history_value(history, stamps, day_idx, j, anchor)
    base = history_value(history, stamps, t - period, j, anchor)
    median = anchor
    mbase = anchor
    if n:
        median = sample_median(values=vals[:n])
        mbase = sample_median(values=bases[:n])
    dc = seasonal_change(anchor=float(anchor), level=float(day), base=float(base))
    mc = seasonal_change(anchor=float(anchor), level=float(median), base=float(mbase))
    return day, median, dc, mc, base, mbase, n / float(SEASONAL_CYCLES)


def ar_features(
    history: FloatArray,
    stamps: IntArray,
    t: int,
    j: int,
    scale: float,
    anchor: float,
) -> FloatArray:
    """Fast local AR-RLS feature vector: bias plus scaled fine-lag deltas."""
    ax = np.zeros(AR_FEATURES)
    ax[0] = 1.0
    for q, lag in enumerate(AR_LAGS):
        v = (anchor - history_value(history, stamps, t - lag, j, anchor)) / scale
        ax[1 + q] = max(-30.0, min(30.0, v))
    return ax


def context(
    history: FloatArray,
    ages: FloatArray,
    stamps: IntArray,
    t: int,
    j: int,
    width: int,
    stride: int,
    first: float,
    scale: float,
    horizon: int,
    fourier: FloatArray,
    day_w: FloatArray,
    day_conf: float,
    period: int = 1440,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, float, float, bool]:
    """Deterministic, timestamp-checked context for the online learners.

    Returns (ax, dx, ex, sx, anchor, scale-anchored window mean, valid). The
    bounded encoding is a disclosed common numerical guard, not a claim.
    """
    anchor = history_value(history, stamps, t, j, np.nan)
    ax = np.zeros(AR_FEATURES)
    dx = np.zeros(2 * width + 2)
    ex = np.zeros(24)
    sx = np.zeros(S_FEATURES)
    if not np.isfinite(anchor):
        return ax, dx, ex, sx, 0.0, 0.0, False
    ax = ar_features(history, stamps, t, j, scale, anchor)
    eff_stride = _effective_stride(period, width, stride)
    win = np.empty(width)
    for q in range(width):
        past = history_value(history, stamps, t - (width - 1 - q) * eff_stride, j, anchor)
        win[q] = (past - first) / scale
    # Bounded encoding is a disclosed common numerical guard, not a claim.
    win = np.clip(win, -30.0, 30.0)
    # Sequential mean accumulation matches the reference kernels' njit mean
    # (numpy's np.mean pairs up partial sums; one ulp here can flip the RLS
    # denominator through its knife edge thousands of minutes later).
    total = 0.0
    for q in range(width):
        total += win[q]
    mean = total / width
    # DLinear moving-average decomposition with endpoint padding (kernel size 25).
    prefix = np.zeros(width + 1)
    for q in range(width):
        prefix[q + 1] = prefix[q] + win[q]
    for q in range(width):
        left = q - 12
        right = q + 12
        smoothed = prefix[min(width, right + 1)] - prefix[max(0, left)]
        if left < 0:
            smoothed += (-left) * win[0]
        if right >= width:
            smoothed += (right - width + 1) * win[-1]
        trend = smoothed / 25.0
        dx[q] = win[q] - trend
        dx[width + q] = trend
    dx[2 * width] = 1.0
    dx[2 * width + 1] = 1.0
    # Orthogonal real coordinates for low-frequency conjugate Fourier pairs.
    # Column accumulation keeps the exact ascending per-component order the
    # reference kernels use.
    ex = np.zeros(24)
    for q in range(width):
        ex += (win[q] - mean) * fourier[:, q]
    day, med, dc, mc, _base, mbase, _support = seasons(
        history, stamps, t, j, horizon, anchor, period=period
    )
    sx[0] = 1.0
    if period == 1440:
        sx_lags = (10, 40, 120, 480, 1440)
    else:
        sx_lags = (
            max(1, (10 * period + 720) // 1440),
            max(2, (40 * period + 720) // 1440),
            max(4, (120 * period + 720) // 1440),
            max(8, (480 * period + 720) // 1440),
            period,
        )
    for q, lag in enumerate(sx_lags):
        sx[1 + q] = (anchor - history_value(history, stamps, t - lag, j, anchor)) / scale
    sx[6] = (day - anchor) / scale
    sx[7] = (med - anchor) / scale
    sx[8] = (dc - anchor) / scale
    sx[9] = (mc - anchor) / scale
    sx[10] = (anchor - mbase) / scale
    age = ages[t % len(stamps), j]
    sx[11] = min(1.0, max(0.0, float(age)) / 480.0) if np.isfinite(age) else 1.0
    analog_change, analog_best = analog(
        history, stamps, t, j, horizon, anchor, day_w, period=period
    )
    sx[12] = analog_change / scale
    sx[13] = analog_best / scale
    sx[14] = day_conf
    for q, lag in enumerate((3, 5, 20)):
        sx[15 + q] = (anchor - history_value(history, stamps, t - lag, j, anchor)) / scale
    for q in range(1, S_FEATURES):
        sx[q] = max(-30.0, min(30.0, sx[q]))
    physical_mean = physical_value(reference=first, scale=scale, offset=float(mean))
    return ax, dx, ex, sx, anchor, physical_mean, True


def nlms(weights: FloatArray, features: FloatArray, y: float, lr: float) -> None:
    """One normalized-least-mean-squares update, in place."""
    error = y - numeric_dot(weights=weights, features=features)
    error = max(-20.0, min(20.0, error))
    den = 1.0 + numeric_dot(weights=features, features=features)
    weights += min(lr, LEARNING_LIMIT) * error * features / den


def step(
    raw: FloatArray,
    t: int,
    binary: BoolArray,
    hs: IntArray,
    width: int,
    stride: int,
    lr: float,
    half_life: float,
    risk_decay: float,
    gate: bool,
    fourier: FloatArray,
    s: EnsembleState,
    adj: FloatArray,
    lam: float = 0.0,
    fast_decay: float = 0.0,
    roles: UInt8Array | None = None,
    learn_weights: FloatArray | None = None,
) -> F32Array:
    """One integer-minute event: gate, accept, mature labels at their origins,
    re-learn, then issue this minute's arms and blend into ``s.current``.

    ``raw`` is the packed per-channel report vector (nan = not reported).
    ``adj`` is an optional per-horizon label offset subtracted before scoring.
    ``lam`` blends horizon risk against the fast-decay
    risk profile. ``fast_decay`` overrides decay at the fast horizon.
    Returns ``s.current`` (rows 0..10 arms, row 11 the risk-weighted blend).
    Use ``unscale_forecast`` with this origin's ``s.issued_scale`` for physical units.
    """
    d = len(s.last)
    eff_roles = default_roles_for_binary(binary) if roles is None else roles
    h_count = len(hs)
    fast_idx = fast_horizon_index(hs)
    span = len(s.stamps)
    issued_span = s.issued.shape[0]
    if t:
        s.issued_scale[(t - 1) % issued_span] &= ISSUED_SCALE_MASK
    accepted = np.zeros(d, dtype=bool)
    for j in range(d):
        v = float(raw[j])
        if not np.isfinite(v):
            continue
        s.packet_buffer[j, int(s.packets[j]) % 9] = v
        s.packets[j] += 1
        n = min(9, int(s.packets[j]))
        vals = s.packet_buffer[j, :n]
        med = sample_median(values=vals)
        mad = sample_median(values=vals, center=med)
        limit = max(20.0 * 1.4826 * mad, 4.0 * abs(med), 1e-9)
        rj = int(eff_roles[j])
        if (
            gate
            and not binary[j]
            and rj not in (ROLE_CONTROL, ROLE_SINK)
            and n >= MIN_GATE_PACKETS
            and abs(v - med) > limit
        ):
            s.rejections[j] += 1
            continue
        accepted[j] = True
        if not np.isfinite(s.last[j]):
            s.first[j] = v
            s.scale[j] = observation_scale(value=v)
    # Mature labels update the old origin's deterministic, timestamp-checked
    # context. Held values are predictor inputs, never labels.
    for h in range(h_count):
        origin = t - int(hs[h])
        if origin < 0:
            continue
        dw_cache_o: dict[tuple[int, int], tuple[FloatArray, float]] = {}
        max_stale = max(float(hs[h]), 180.0)
        for j in range(d):
            if not accepted[j]:
                continue
            lw_j = 1.0 if learn_weights is None else float(learn_weights[j])
            if not (lw_j > 0.0):  # 0 or nan: frozen
                continue
            orig_age = s.ages[origin % span, j]
            if not np.isfinite(orig_age) or orig_age > max_stale:
                continue
            pj = int(s.period[j])
            rj = int(eff_roles[j])
            dw_mode = (
                ROLE_EXOGENOUS
                if rj == ROLE_EXOGENOUS
                else (ROLE_SINK if rj == ROLE_SINK else ROLE_STATE)
            )
            dw_key = (pj, dw_mode)
            if dw_key not in dw_cache_o:
                dw_cache_o[dw_key] = day_weights(
                    history=s.history,
                    stamps=s.stamps,
                    scale=s.scale,
                    t=origin,
                    binary=binary,
                    period=pj,
                    roles=eff_roles,
                    target_role=dw_mode,
                )
            dwo, cfo = dw_cache_o[dw_key]
            ax, dx, ex, sx, anchor, mean, valid = context(
                s.history,
                s.ages,
                s.stamps,
                origin,
                j,
                width,
                stride,
                float(s.first[j]),
                float(s.scale[j]),
                int(hs[h]),
                fourier,
                dwo,
                cfo,
                period=pj,
            )
            if not valid:
                continue
            actual = float(raw[j]) - float(adj[h, j])
            reference = s.risk_time[h, j]
            h_val = float(hs[h])
            base_decay = fast_decay if (fast_decay > 0.0 and h == fast_idx) else risk_decay
            decay = max(scale_decay(period=pj, base_val=base_decay, floor_val=24.0), 4.0 * h_val)
            dt_risk = min(max(1.0, t - reference), 0.1 * decay)
            alpha = 1.0 - np.exp(-dt_risk / decay)
            if lw_j < 1.0:
                alpha *= lw_j
            issued_row = s.issued[origin % issued_span, h, j]
            code = int(s.issued_scale[origin % issued_span, h, j])
            for k in range(ISSUED_ARMS):
                p = float(issued_row[k])
                if code:
                    p = unscale_forecast(value=p, code=code, arm=k)
                if not np.isfinite(p):
                    p = anchor
                loss = min(F64_MAX, abs(actual - p))
                if s.risk_count[h, j] == 0:
                    s.risk[h, j, k] = loss
                else:
                    s.risk[h, j, k] += (loss - s.risk[h, j, k]) * alpha
            s.risk_count[h, j] += 1
            s.risk_time[h, j] = t
            ar_hl = max(scale_decay(period=pj, base_val=AR_HALF_LIFE, floor_val=96.0), 8.0 * h_val)
            hl = max(scale_decay(period=pj, base_val=half_life, floor_val=480.0), 16.0 * h_val)
            forget_ar_j = float(np.exp(-np.log(2.0) / ar_hl))
            forget_half_j = float(np.exp(-np.log(2.0) / hl))
            residual = normalized_delta(value=actual, reference=anchor, scale=float(s.scale[j]))
            rls_step(
                weights=s.nlinear_weights[h, j],
                precision=s.nlinear_precision[h, j],
                features=ax,
                target=residual,
                forget=forget_ar_j,
                error_clip=20.0,
                learn_weight=lw_j,
            )
            nlms(
                weights=s.dlinear_weights[h, j],
                features=dx,
                y=normalized_delta(
                    value=actual, reference=float(s.first[j]), scale=float(s.scale[j])
                ),
                lr=lr if lw_j >= 1.0 else lr * lw_j,
            )
            rls_step(
                weights=s.elf_weights[h, j],
                precision=s.elf_precision[h, j],
                features=ex,
                target=normalized_delta(value=actual, reference=mean, scale=float(s.scale[j])),
                forget=1.0,
                error_clip=LEARNING_LIMIT,
                learn_weight=lw_j,
            )
            rls_step(
                weights=s.analog_weights[h, j],
                precision=s.analog_precision[h, j],
                features=sx,
                target=residual,
                forget=forget_half_j,
                error_clip=20.0,
                learn_weight=lw_j,
            )
            rls_step(
                weights=s.cumulative_weights[h, j],
                precision=s.cumulative_precision[h, j],
                features=sx,
                target=residual,
                forget=1.0,
                error_clip=20.0,
                learn_weight=lw_j,
            )
            s.labels[h, j] += 1
    # Correct only actual accepted measurements.
    for j in range(d):
        if accepted[j]:
            s.last[j] = raw[j]
            s.last_time[j] = t
            s.low[j] = min(s.low[j], raw[j])
            s.high[j] = max(s.high[j], raw[j])
    slot = t % span
    s.stamps[slot] = t
    s.history[slot] = s.last
    for j in range(d):
        s.ages[slot, j] = t - s.last_time[j] if np.isfinite(s.last[j]) else np.nan
    s.current[:] = np.nan
    dw_cache_t: dict[tuple[int, int], tuple[FloatArray, float]] = {}
    for j in range(d):
        if not np.isfinite(s.last[j]):
            continue
        pj = int(s.period[j])
        rj = int(eff_roles[j])
        dw_mode = (
            ROLE_EXOGENOUS
            if rj == ROLE_EXOGENOUS
            else (ROLE_SINK if rj == ROLE_SINK else ROLE_STATE)
        )
        dw_key = (pj, dw_mode)
        if dw_key not in dw_cache_t:
            dw_cache_t[dw_key] = day_weights(
                history=s.history,
                stamps=s.stamps,
                scale=s.scale,
                t=t,
                binary=binary,
                period=pj,
                roles=eff_roles,
                target_role=dw_mode,
            )
        dwt, cft = dw_cache_t[dw_key]
        anchor = float(s.last[j])
        span_lim = max(float(s.high[j]) - float(s.low[j]), float(s.scale[j]))
        for h in range(h_count):
            ax, dx, ex, sx, _anchor, mean, _valid = context(
                s.history,
                s.ages,
                s.stamps,
                t,
                j,
                width,
                stride,
                float(s.first[j]),
                float(s.scale[j]),
                int(hs[h]),
                fourier,
                dwt,
                cft,
                period=pj,
            )
            day, med, dc, mc, _b, _mb, _sp = seasons(
                s.history, s.stamps, t, j, int(hs[h]), anchor, period=pj
            )
            pred = np.empty(ISSUED_ARMS + 1)
            pred[0] = anchor
            pred[1] = day
            pred[2] = med
            pred[3] = physical_value(
                reference=anchor,
                scale=float(s.scale[j]),
                offset=float(numeric_dot(weights=s.nlinear_weights[h, j], features=ax)),
            )
            pred[4] = physical_value(
                reference=float(s.first[j]),
                scale=float(s.scale[j]),
                offset=float(numeric_dot(weights=s.dlinear_weights[h, j], features=dx)),
            )
            pred[5] = physical_value(
                reference=mean,
                scale=float(s.scale[j]),
                offset=float(numeric_dot(weights=s.elf_weights[h, j], features=ex)),
            )
            pred[6] = physical_value(
                reference=anchor,
                scale=float(s.scale[j]),
                offset=float(numeric_dot(weights=s.analog_weights[h, j], features=sx)),
            )
            pred[7] = physical_value(
                reference=anchor,
                scale=float(s.scale[j]),
                offset=float(numeric_dot(weights=s.cumulative_weights[h, j], features=sx)),
            )
            pred[8] = dc
            pred[9] = mc
            pred[10] = physical_value(
                reference=anchor, scale=float(s.scale[j]), offset=float(sx[12])
            )
            for k in range(ISSUED_ARMS):
                if binary[j]:
                    pred[k] = max(0.0, min(1.0, pred[k]))
                # Preserve raw seasonal baselines. Learned numeric guards are recorded.
                elif k >= 3:
                    pred[k] = max(anchor - 2 * span_lim, min(anchor + 2 * span_lim, pred[k]))
            estimate = anchor
            if s.risk_count[h, j] > 0:
                profile = s.risk[h, j].copy()
                factor = 1.0
                if lam > 0.0 and h > fast_idx and s.risk_count[fast_idx, j] > 0:
                    factor = mixed_risk(profile=profile, fast=s.risk[fast_idx, j], lam=lam)
                best = float(np.min(profile))
                temperature = max(0.10 * best, factor * 0.001 * float(s.scale[j]), factor * 1e-10)
                max_gap = -_LOG_WEIGHT_FLOOR * temperature
                num = 0.0
                den = 0.0
                # A common power of two cancels in the weighted mean and keeps
                # its eleven-term numerator finite near the float64 limit.
                rescale = max(abs(anchor), span_lim) > F64_MAX / 64
                for k in range(ISSUED_ARMS):
                    excess = float(profile[k]) - best
                    # The log weight is floored, even for a huge loss next to
                    # a near-perfect arm. Compare before the division can overflow.
                    log_weight = _LOG_WEIGHT_FLOOR if excess > max_gap else -excess / temperature
                    w = np.exp(log_weight)
                    if rescale:
                        w *= 0.0625
                    num += w * pred[k]
                    den += w
                estimate = float(num) / float(den)
                if rescale:
                    estimate = min(F64_MAX, max(-F64_MAX, estimate))
            pred[ISSUED_ARMS] = estimate
            code = scale_forecasts(values=pred)
            s.issued_scale[t % issued_span, h, j] = code
            s.current[:, h, j] = pred
            s.issued[t % issued_span, h, j] = pred[:ISSUED_ARMS]
    return s.current


def checked_registration(
    *, name: object, kind: object, role: object
) -> tuple[str, str, str | None]:
    """Validate all selectors before a duplicate check or any capacity change."""
    if not isinstance(name, str) or not str.__str__(name):
        raise ValueError("invalid name/type")
    kind = checked_choice(value=kind, choices=("real", "binary"), message="invalid name/type")
    if role is not None:
        role = checked_choice(value=role, choices=ROLES, message="invalid role")
    return str.__str__(name), kind, role


def validate_timestamp(timestamp: object, previous: int | None) -> int:
    """Normalize an exact sample index before either backend runs."""
    message = "consecutive signed 64-bit integer minutes required"
    # Check integrality at the supplied precision. Comparing the raw scalar
    # with a signed 64-bit bound can overflow a narrow floating dtype.
    if (
        isinstance(timestamp, (bool, np.bool_, np.timedelta64))
        or not isinstance(timestamp, (int, float, np.integer, np.floating))
        or (isinstance(timestamp, (float, np.floating)) and not timestamp.is_integer())
    ):
        raise ValueError(message)
    index = int(cast(checkpoint.NumberSetting, timestamp))
    if not -(1 << 63) <= index < (1 << 63) or (previous is not None and index != previous + 1):
        raise ValueError(message)
    return index


class _BatchRegister(Protocol):
    def __call__(self, name: str, kind: str, role: str | None) -> None: ...


class EnsembleForecaster:
    """Per-channel ensemble forecaster (the E, H, O of ECHO).

    Dynamic names over slot-indexed array state. State is bounded in stream
    length but grows with slot capacity: registering past the current capacity
    auto-grows every per-channel array (doubling below 32 slots, then +16),
    and retiring never shrinks it. Pass ``max_capacity`` to cap growth;
    registering past it raises ``ValueError``. Registering a channel never
    touches existing channels' learned weights or immediate predictions. For
    full cross-channel coupled correction and held-input counterfactuals, use
    :class:`echo.coupled.CoupledForecaster`.

    Serialize all calls on one model. The model owns its tensors, and the
    caller owns returned forecasts. See the Python API contract in README.md
    for units, ownership, checkpoint I/O, metrics and failure semantics.
    """

    @telemetry.measured(operation="ensemble.init")
    def __init__(
        self,
        capacity: checkpoint.IntegerSetting = 32,
        horizons: checkpoint.Horizons = HORIZONS,
        width: checkpoint.IntegerSetting = 48,
        stride: checkpoint.IntegerSetting = 30,
        learning_rate: checkpoint.NumberSetting = 0.05,
        half_life: checkpoint.NumberSetting = 15360.0,
        risk_decay: checkpoint.NumberSetting = 3840.0,
        gate: bool | np.bool_ = True,
        ridge: checkpoint.NumberSetting = 0.1,
        backend: str = "auto",
        max_capacity: checkpoint.IntegerSetting | None = None,
    ) -> None:
        """Create an empty model, copying settings into Python scalars.

        Use positive integer capacity and stride, width >= 25 and an optional
        integer max_capacity >= capacity. The oldest lag (width-1)*stride
        must fit a signed 64-bit sample index. Horizons are a nonempty,
        strictly increasing integer sequence from 1 to 1439 samples.
        Learning rate, half-life, risk decay and ridge must be finite and
        positive, with a finite reciprocal for ridge. Only gate takes a
        boolean. Matching NumPy scalars are accepted. Invalid settings
        raise ValueError before allocating learner state.
        """
        backend = checkpoint.backend_name(value=backend)
        config = checkpoint.configuration(
            cfg=dict(
                capacity=capacity,
                horizons=horizons,
                width=width,
                stride=stride,
                learning_rate=learning_rate,
                half_life=half_life,
                risk_decay=risk_decay,
                gate=gate,
                ridge=ridge,
                max_capacity=max_capacity,
            )
        )
        if backend == "numpy":
            self._backend = backend
        else:
            from echo import _fast

            self._backend = _fast.resolve(backend=backend)
        self._config: checkpoint.Config = config
        self._horizons = np.array(config["horizons"], dtype=np.int64)
        self._binary = np.zeros(shape=config["capacity"], dtype=bool)
        self._roles: UInt8Array = np.full(
            shape=config["capacity"], fill_value=ROLE_STATE, dtype=np.uint8
        )
        self._state = allocate_state(
            capacity=config["capacity"],
            horizons=self._horizons,
            width=config["width"],
            ridge=config["ridge"],
        )
        self._fourier = fourier_basis(width=config["width"])
        self._registry: dict[str, int] = {}
        self._generations: dict[str, int] = {}
        self._next_generation = 0
        self._timestamp: int | None = None
        self._count = 0

    # ---- introspection ----------------------------------------------------

    @property
    def config(self) -> checkpoint.Config:
        """Return a caller-owned snapshot of the current configuration."""
        snapshot = self._config.copy()
        snapshot["horizons"] = self._config["horizons"].copy()
        return snapshot

    @property
    def max_capacity(self) -> int | None:
        """Optional slot-capacity ceiling for auto-grow (``None`` = unbounded)."""
        return self._config["max_capacity"]

    @property
    def registry(self) -> Mapping[str, int]:
        """Registered channel name -> slot index (immutable mapping view)."""
        return MappingProxyType(self._registry)

    @property
    def horizons(self) -> IntArray:
        """A copy of the forecast horizons in sample intervals."""
        return self._horizons.copy()

    @property
    def binary(self) -> BoolArray:
        """A copy of per-slot kind flags (True = binary channel)."""
        return self._binary.copy()

    @property
    def roles(self) -> UInt8Array:
        """A copy of per-slot causal role ids (see :data:`ROLES`)."""
        return self._roles.copy()

    @property
    def channel_roles(self) -> Mapping[str, str]:
        """Registered channel name -> causal role name (immutable mapping view)."""
        return MappingProxyType({k: ROLES[int(self._roles[j])] for k, j in self._registry.items()})

    @property
    def state(self) -> EnsembleState:
        """The mutable ensemble state (package-internal access)."""
        return self._state

    @property
    def fourier(self) -> FloatArray:
        """The Fourier basis used by the ELF learner."""
        return self._fourier

    @property
    def timestamp(self) -> int | None:
        """Sample index of the last observation (None before the first)."""
        return self._timestamp

    @property
    def count(self) -> int:
        """Number of sample intervals processed."""
        return self._count

    @property
    def generations(self) -> Mapping[str, int]:
        """Registration generation counter per channel (checkpoint metadata)."""
        return MappingProxyType(self._generations)

    @property
    def next_generation(self) -> int:
        """The registration generation the next registered channel will receive."""
        return self._next_generation

    @property
    def gate(self) -> bool:
        """Whether the per-channel outlier gate is enabled."""
        return self._config["gate"]

    @property
    def backend(self) -> str:
        """The resolved compute backend for the fused kernels (numba or numpy)."""
        return self._backend

    @property
    def state_bytes(self) -> int:
        """Total bytes of ensemble state (diagnostic). Scales with the current
        slot capacity, which grows on registration up to ``max_capacity``."""
        total = sum(x.nbytes for x in state_arrays(self._state).values())
        return int(total + self._binary.nbytes + self._roles.nbytes + self._fourier.nbytes)

    # ---- learning ---------------------------------------------------------

    def note_observation(self, timestamp: int) -> None:
        """Advance the observation clock after a caller-driven :func:`step`.

        Package-internal: :class:`echo.coupled.CoupledForecaster` runs the
        kernels directly and records the minute here.
        """
        if self._timestamp is not None and timestamp != self._timestamp + 1:
            raise ValueError("consecutive integer minutes required")
        self._timestamp = timestamp
        self._count += 1

    def _grow(self, new_capacity: int) -> None:
        """Grow slot capacity in place without modifying existing channels."""
        old_d = len(self._binary)
        new_state = resize_state(
            state=self._state,
            new_capacity=new_capacity,
            horizons=self._horizons,
            width=self._config["width"],
            ridge=self._config["ridge"],
        )
        new_binary = np.zeros(new_capacity, dtype=bool)
        new_binary[:old_d] = self._binary
        new_roles: UInt8Array = np.full(shape=new_capacity, fill_value=ROLE_STATE, dtype=np.uint8)
        new_roles[:old_d] = self._roles
        self._state = new_state
        self._binary = new_binary
        self._roles = new_roles
        self._config["capacity"] = new_capacity

    @telemetry.measured(operation="ensemble.register")
    def register(self, name: str, kind: str = "real", role: str | None = None) -> None:
        """Bind ``name`` to a slot; ``kind`` is ``real`` or ``binary`` and
        ``role`` is one of :data:`ROLES` (defaults to ``"control"`` for
        ``"binary"`` and ``"state"`` for ``"real"``).

        Re-registering the same name/kind/role is a no-op; re-registering an
        existing name with ``role=None`` compares only ``kind`` (so it keeps a
        non-default role). Existing channel state is never touched by any
        register call; capacity grows automatically when all slots are
        occupied, unless ``max_capacity`` is set and reached, in which case
        ``ValueError("capacity exhausted ...")`` is raised and nothing changes.
        """
        name, kind, role = checked_registration(name=name, kind=kind, role=role)
        resolved_role = ("control" if kind == "binary" else "state") if role is None else role
        role_id = ROLES.index(resolved_role)
        if name in self._registry:
            slot = self._registry[name]
            if self._binary[slot] != (kind == "binary") or (
                role is not None and int(self._roles[slot]) != role_id
            ):
                raise ValueError("retire to change type")
            return
        taken = set(self._registry.values())
        free = [i for i in range(len(self._binary)) if i not in taken]
        if not free:
            old_d = len(self._binary)
            self._grow(new_capacity=_next_capacity(old_d=old_d, max_capacity=self.max_capacity))
            j = old_d
        else:
            j = free[0]
        self._registry[name] = j
        self._binary[j] = kind == "binary"
        self._roles[j] = role_id
        self._generations[name] = self._next_generation
        self._next_generation += 1

    def _register_batch(
        self,
        channels: Sequence[tuple[str, str, str]],
        *,
        register: _BatchRegister | None = None,
    ) -> None:
        """Bind a prepared batch atomically for the coupled layer."""
        names = [name for name, _, _ in channels]
        if len(set(names)) != len(names) or any(name in self._registry for name in names):
            raise ValueError("a batch channel already exists")
        previous_binary = self._binary
        previous_binary_values = previous_binary.copy()
        previous_roles = self._roles
        previous_role_values = previous_roles.copy()
        previous_state = self._state
        previous_capacity = self._config["capacity"]
        previous_generation = self._next_generation
        bind = self.register if register is None else register
        try:
            for name, kind, role in channels:
                bind(name=name, kind=kind, role=role)
        except BaseException:
            for name in names:
                self._registry.pop(name, None)
                self._generations.pop(name, None)
            previous_binary[:] = previous_binary_values
            previous_roles[:] = previous_role_values
            self._binary = previous_binary
            self._roles = previous_roles
            self._state = previous_state
            self._config["capacity"] = previous_capacity
            self._next_generation = previous_generation
            raise

    @telemetry.measured(operation="ensemble.observe", success=None)
    def observe(self, timestamp: int, observations: Mapping[str, float | None]) -> None:
        """Process one report at the next consecutive integer sample index.

        ``observations`` must be a mapping from channel names to values or
        ``None`` or the call raises ``TypeError``. Unknown names raise
        ``KeyError``. Invalid timestamps, non-real or nonfinite values and binary values
        outside {0, 1} raise ``ValueError`` before advancing the model. Omission
        and ``None`` both denote a missing report. See README.md for the
        Python API contract.
        """
        require_mapping(value=observations, field="observations")
        timestamp = validate_timestamp(timestamp=timestamp, previous=self._timestamp)
        row = np.full(len(self._binary), np.nan)
        for k, v in observations.items():
            if k not in self._registry:
                raise KeyError(k)
            if v is None:
                continue
            v = checked_real(value=v, field="report")
            j = self._registry[k]
            if not np.isfinite(v):
                raise ValueError("invalid report: expected a finite value")
            if self._binary[j] and v not in (0.0, 1.0):
                raise ValueError("invalid report: expected binary 0 or 1")
            row[j] = v
        # A tiny positive learning step may round to zero during a valid update.
        with np.errstate(under="ignore"):
            c = self._config
            refresh_periods(
                t=self._count,
                s=self._state,
                binary=self._binary,
                width=c["width"],
                ridge=c["ridge"],
                share_consensus=False,
                roles=self._roles,
            )
            if self._backend == "numba":
                from echo import _fast

                step_impl = _fast.ensemble_step
            else:
                step_impl = step
            step_impl(
                raw=row,
                t=self._count,
                binary=self._binary,
                hs=self._horizons,
                width=c["width"],
                stride=c["stride"],
                lr=c["learning_rate"],
                half_life=c["half_life"],
                risk_decay=c["risk_decay"],
                gate=c["gate"],
                fourier=self._fourier,
                s=self._state,
                adj=np.zeros((len(self._horizons), len(self._binary))),
                roles=self._roles,
            )
        self._timestamp = timestamp
        self._count += 1
        if telemetry.enabled():
            ages = self._state.ages[(self._count - 1) % len(self._state.ages)]
            telemetry.observed(
                operation="ensemble.observe",
                present=int(np.count_nonzero(np.isfinite(row))),
                admitted=int(np.count_nonzero(ages == 0)),
            )

    # ---- queries ----------------------------------------------------------

    def _current_curve(self, arm: int, j: int) -> F32Array | FloatArray:
        """Decode a channel's current knots, leaving the ordinary float32 view intact."""
        s = self._state
        codes = s.issued_scale[(self._count - 1) % len(s.issued_scale), :, j]
        curve = s.current[arm, :, j]
        if not np.any(codes):
            return curve
        return np.array(
            [
                unscale_forecast(value=float(v), code=int(c), arm=arm)
                for v, c in zip(curve, codes, strict=True)
            ]
        )

    @telemetry.measured(operation="ensemble.predict")
    def predict(self, delta_t: float, arm: str = "candidate") -> dict[str, float | None]:
        """Return a fresh dictionary of forecasts ``delta_t`` sample intervals ahead.

        For ``0 <= delta_t <= max(horizons)``, piecewise-linearly interpolates
        over the issued horizons; for ``delta_t > max(horizons)``, smoothly
        continues via damped anomaly + diurnal phase continuation.

        ``arm`` names one of :data:`ARMS`. The default ``candidate`` is the
        risk-weighted blend. Channels with no accepted value map to ``None``.
        Unknown arms and non-real, negative or nonfinite offsets raise ``ValueError``.
        See the Python API contract in README.md for shared model rules.
        """
        h = checked_horizon(value=delta_t)
        arm = checked_choice(value=arm, choices=ARMS, message="unsupported arm")
        a = ARMS.index(arm)
        s = self._state
        h_max = float(self._horizons[-1])
        if h <= h_max:
            knots = self._horizons.astype(np.float64)
            return {
                k: (
                    None
                    if not np.isfinite(value := s.last[j])
                    else knot_interp(
                        delta_t=h,
                        knots=knots,
                        origin=float(value),
                        values=self._current_curve(arm=a, j=j),
                    )
                )
                for k, j in self._registry.items()
            }
        t_now = self._count - 1
        out: dict[str, float | None] = {}
        for k, j in self._registry.items():
            raw_last = float(s.last[j])
            if not np.isfinite(raw_last):
                out[k] = None
                continue
            if a == 0:  # filtered_persistence stays anchored
                out[k] = raw_last
                continue
            p_max = float(self._current_curve(arm=a, j=j)[-1])
            if not np.isfinite(p_max):
                p_max = raw_last
            mu_j = (
                midpoint(low=float(s.low[j]), high=float(s.high[j]))
                if (np.isfinite(s.low[j]) and np.isfinite(s.high[j]))
                else raw_last
            )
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
                is_binary=bool(self._binary[j]),
            )
        return out

    @telemetry.measured(operation="ensemble.time_to_threshold")
    def time_to_threshold(
        self,
        name: str,
        value: float,
        direction: str = "above",
        arm: str = "candidate",
    ) -> ThresholdResult:
        """Return the first crossing on the chosen arm's issued mean curve.

        ``minutes`` and ``censor_minutes`` count sample intervals. Status is
        ``never_observed`` before admission or ``no_mean_curve_crossing`` if
        the threshold is missed. An unregistered name raises ``KeyError``.
        Invalid directions, thresholds and arms raise ``ValueError``.
        See the Python API contract in README.md for shared model rules.
        """
        value = checked_threshold(value=value, field="threshold")
        direction = checked_choice(
            value=direction, choices=("above", "below"), message="invalid query"
        )
        arm = checked_choice(value=arm, choices=ARMS, message="unsupported arm")
        if name not in self._registry:
            raise KeyError(f"unknown channel {name!r}")
        j = self._registry[name]
        s = self._state
        prev = float(s.last[j])
        sign = 1 if direction == "above" else -1
        if not np.isfinite(prev):
            return {"minutes": None, "status": "never_observed"}
        if sign * prev >= sign * value:
            return {"minutes": 0.0, "status": "already_reached"}
        old_t = 0.0
        curve = self._current_curve(arm=ARMS.index(arm), j=j)
        for h, p in zip(self._horizons, curve, strict=True):
            p_float = float(p)
            if sign * p_float >= sign * value:
                return {
                    "minutes": crossing_time(
                        level=value, start=prev, end=p_float, t0=old_t, t1=float(h)
                    ),
                    "status": "issued_mean_curve_crossing",
                }
            prev = p_float
            old_t = float(h)
        return {
            "minutes": None,
            "status": "no_mean_curve_crossing",
            "censor_minutes": int(max(self._horizons)),
        }

    @telemetry.measured(operation="ensemble.retire")
    def retire(self, name: str) -> None:
        """Unregister ``name`` and clear exactly its generation's state; other
        channels keep every learned weight. An allocation failure leaves the
        model unchanged."""
        if name not in self._registry:
            raise KeyError(name)
        j = self._registry[name]
        fresh = allocate_state(
            capacity=len(self._binary),
            horizons=self._config["horizons"],
            width=self._config["width"],
            ridge=self._config["ridge"],
        )
        fresh_arrays = state_arrays(state=fresh)
        current_arrays = state_arrays(state=self._state)
        self._registry.pop(name)
        self._generations.pop(name)
        self._binary[j] = False
        self._roles[j] = ROLE_STATE
        for field_name, axis in _CHANNEL_AXIS.items():
            source = fresh_arrays[field_name]
            current = current_arrays[field_name]
            selector: list[slice | int] = [slice(None)] * current.ndim
            selector[axis] = j
            current[tuple(selector)] = source[tuple(selector)]

    # ---- checkpoints --------------------------------------------------

    def adopt_checkpoint(
        self,
        config: checkpoint.Config,
        binary: BoolArray,
        state: EnsembleState,
        registry: dict[str, int],
        generations: dict[str, int],
        next_generation: int,
        timestamp: int | None,
        count: int,
        roles: UInt8Array | None = None,
    ) -> None:
        """Adopt a complete checkpoint (package-internal reload surface used
        by both ``load`` and the coupled layer's composed checkpoint)."""
        hs = np.asarray(config["horizons"], dtype=np.int64)
        if state.last.shape[0] != len(binary) or len(binary) != config["capacity"]:
            raise ValueError("state must cover the configured capacity")
        if state.issued.shape[0] != int(max(hs)) + 1:
            raise ValueError("issued ring must follow the configured horizons")
        if len(set(registry.values())) != len(registry) or any(
            j < 0 or j >= len(binary) for j in registry.values()
        ):
            raise ValueError("invalid registry")
        resolved_roles = (
            default_roles_for_binary(binary)
            if roles is None
            else _validate_roles_array(raw_roles=roles, capacity=len(binary))
        )
        self._config = config.copy()
        self._config["horizons"] = config["horizons"].copy()
        self._horizons = hs
        self._binary = binary.copy()
        self._roles = resolved_roles
        self._state = state
        self._fourier = fourier_basis(width=config["width"])
        self._registry = dict(registry)
        self._generations = dict(generations)
        self._next_generation = next_generation
        self._timestamp = timestamp
        self._count = count

    @telemetry.measured(operation="ensemble.save")
    def save(self, path: str | Path) -> None:
        """Write an ``echo.ensemble`` v3 checkpoint with per-arm forecast scales.

        Channel names retain their exact Python string contents, including
        explicit surrogate code points distinct from a supplementary character.
        The completed compressed NumPy archive replaces the destination atomically.
        Invalid or oversized state raises ValueError before replacement.
        See README.md, Checkpoints, for file ownership and I/O failure semantics.
        """
        meta: dict[str, object] = dict(
            format="echo.ensemble",
            format_version=checkpoint.ENSEMBLE_VERSION,
            config=self.config,
            registry=dict(self._registry),
            generations=dict(self._generations),
            next_generation=self._next_generation,
            timestamp=self._timestamp,
            count=self._count,
        )
        payload: dict[str, npt.NDArray[np.generic]] = {
            "metadata": np.array(json.dumps(meta, ensure_ascii=False)),
            "binary": self._binary,
            "roles": self._roles,
        }
        payload.update({checkpoint_key(k): v for k, v in state_arrays(self._state).items()})
        checkpoint.write(path=path, payload=payload, restore=self._restore)

    @classmethod
    @telemetry.measured(operation="ensemble.load")
    def load(cls, path: str | Path | BinaryIO, backend: str = "auto") -> EnsembleForecaster:
        """Restore a local ensemble v1–v3 or causal_online_suite v1 checkpoint.

        Archives are limited to 256 members, 256 MiB each, 512 MiB expanded
        and 1 MiB each for metadata and the ZIP directory. Invalid or oversized
        state raises ValueError.
        See README.md, Checkpoints, for file ownership and I/O failure semantics.
        """
        return cls._restore(path=path, backend=backend)

    @classmethod
    def _restore(cls, *, path: str | Path | BinaryIO, backend: str) -> EnsembleForecaster:
        backend = checkpoint.backend_name(value=backend)
        with checkpoint.read(path=path, coupled=False, role_count=len(ROLES)) as (z, meta):
            fresh = cls(**meta.config, backend=backend)
            rebuilt = rebuild_ensemble_state(
                z=z,
                prefix="",
                references=state_arrays(state=fresh._state),
                legacy_v1=meta.version == 1,
                current=meta.version == checkpoint.ENSEMBLE_VERSION,
                metadata=meta,
            )
            fresh.adopt_checkpoint(
                config=meta.config,
                binary=meta.binary,
                state=rebuilt,
                registry=meta.registry,
                generations=meta.generations,
                next_generation=meta.next_generation,
                timestamp=meta.timestamp,
                count=meta.count,
                roles=meta.roles,
            )
            return fresh


def _validate_issued_scales(*, state: EnsembleState, count: int, binary: BoolArray) -> None:
    """Check units against the physical ring and the duplicate current forecast.

    Historical entries carry eleven arms. Only the newest row has a twelfth
    scale for the blend, whose sole stored value is in ``current``.
    """
    codes = state.issued_scale
    newest = (count - 1) % len(codes)
    error = "invalid checkpoint array issued_scale"
    if (
        np.any(codes < 0)
        or np.any(codes[newest] > CURRENT_SCALE_MASK)
        or np.any(codes[:newest] > ISSUED_SCALE_MASK)
        or np.any(codes[newest + 1 :] > ISSUED_SCALE_MASK)
        or np.any(codes[count:])
        or np.any(np.isinf(state.issued))
        or np.any(np.isinf(state.current))
        or np.any(np.isfinite(state.current) != np.isfinite(state.last))
        or np.any(np.isnan(state.issued) != np.isnan(state.issued[..., :1]))
        or not np.array_equal(
            np.moveaxis(state.current[:-1], source=0, destination=-1),
            state.issued[newest],
            equal_nan=True,
        )
    ):
        raise ValueError(error)

    # Period refresh clears older rows for a channel across every horizon.
    # Only a contiguous suffix ending at the newest issue can remain.
    active = np.isfinite(state.issued[..., 0])
    suffix = np.roll(active[:, 0, :], shift=-((newest + 1) % len(codes)), axis=0)
    if np.any(active != active[:, :1]) or np.any(suffix[:-1] & ~suffix[1:]):
        raise ValueError(error)
    if np.any(binary):
        for values in (state.current[:, :, binary], state.issued[:, :, binary, :]):
            if np.any((values < 0.0) | (values > 1.0)):
                raise ValueError(error)

    # Replay the writer once per exceptional origin, independently of the
    # recorded persistence unit. All horizons share the same physical anchor.
    # A whole row with no scales can come from a raw float32 checkpoint, even
    # after a subsequent save in the current format.
    origins = count - 1 - ((newest - np.arange(len(codes))) % len(codes))
    anchors = state.history[origins % len(state.history)]
    expected_units = np.zeros_like(anchors, dtype=np.int64)
    magnitude = np.abs(anchors)
    exceptional = (magnitude > F32_MAX) | ((magnitude > 0) & (magnitude < F32_TINY))
    for row, j in np.argwhere(exceptional & np.any(codes != 0, axis=1)):
        expected_units[row, j] = scale_forecasts(values=anchors[row, j : j + 1])
    with np.errstate(over="ignore", under="ignore"):
        expected = anchors.astype(np.float32)
    matches = (state.issued[..., 0] == expected[:, None, :]) & (
        (codes & SCALE_MASK) == expected_units[:, None, :]
    )
    if np.any(active & ~matches):
        raise ValueError(error)

    # Before the first risk update the blend is the same persistence forecast.
    fallback = (state.risk_count == 0) & active[newest]
    blend_units = codes[newest] >> (ISSUED_ARMS * SCALE_BITS)
    if np.any(
        fallback
        & ((state.current[-1] != expected[newest]) | (blend_units != expected_units[newest]))
    ):
        raise ValueError(error)
    if not np.any(codes):
        return
    for arm in range(ISSUED_ARMS + 1):
        blend = arm == ISSUED_ARMS
        if not valid_forecast_scales(
            values=state.current[arm] if blend else state.issued[..., arm],
            codes=codes[newest] if blend else codes,
            arm=arm,
            binary=binary,
        ):
            raise ValueError(error)


def _validate_packets(*, state: EnsembleState, j: int, recent: FloatArray, accepted: int) -> None:
    """Compare overlapping raw and admitted suffixes, including a pre-ring hold."""
    total = int(state.packets[j])
    width = state.packet_buffer.shape[1]
    indices = np.arange(max(0, total - width), total, dtype=np.int64)
    raw = state.packet_buffer[j, indices % width]
    first = state.first[j]
    if total <= width and (
        raw[0] != first or not np.any(raw == state.low[j]) or not np.any(raw == state.high[j])
    ):
        raise ValueError("inconsistent checkpoint first packet or channel bounds")
    if state.rejections[j]:
        # The gate can drop packets but cannot reorder reports. At most one
        # accepted report can be missing for each packet that left the ring.
        overlap = min(len(recent), max(0, accepted - (total - len(raw))))
        cursor = len(raw)
        for value in recent[::-1][:overlap]:
            while cursor and raw[cursor - 1] != value:
                cursor -= 1
            if not cursor:
                raise ValueError("inconsistent checkpoint packet_buffer")
            cursor -= 1
    else:
        overlap = min(len(recent), len(raw))
        if not np.array_equal(raw[-overlap:], recent[-overlap:]):
            raise ValueError("inconsistent checkpoint packet_buffer")
        if len(raw) > len(recent):
            recent = raw

    # The independently stored first admission may be the only point that
    # has aged out of both windows. Every further missing extreme needs a
    # separate earlier admission.
    unknown = accepted - len(recent)
    if not unknown and recent[0] != first:
        raise ValueError("inconsistent checkpoint first observation")
    low = min(first, np.min(recent))
    high = max(first, np.max(recent))
    unexplained = int(state.low[j] < low) + int(state.high[j] > high)
    if state.low[j] > low or state.high[j] < high or unexplained > max(0, unknown - 1):
        raise ValueError("inconsistent checkpoint channel bounds")


def _validate_history(*, state: EnsembleState, metadata: checkpoint.Metadata) -> None:
    """Check source readings, holds and the clock independently of forecast precision."""
    count = metadata.count
    span = len(state.stamps)
    start = count - min(count, span)
    ticks = np.arange(start, count, dtype=np.int64)
    slots = ticks % span
    if not np.array_equal(state.stamps[slots], ticks) or np.any(state.stamps[count:] != -1):
        raise ValueError("invalid checkpoint count or history stamps")
    if (
        not np.all(np.isnan(state.history[count:]))
        or not np.all(np.isnan(state.ages[count:]))
        or np.any(np.isinf(state.history))
        or np.any(np.isinf(state.ages))
    ):
        raise ValueError("invalid checkpoint history or ages")
    checkpoint.validate_counts(count=count, packets=state.packets, rejections=state.rejections)
    if np.any(state.rejections > state.packets) or (
        not metadata.config["gate"] and np.any(state.rejections)
    ):
        raise ValueError("invalid checkpoint rejections")
    filled: BoolArray = (
        np.arange(state.packet_buffer.shape[1], dtype=np.int64) < state.packets[:, None]
    )
    if not np.all(np.isfinite(state.packet_buffer[filled])) or not np.all(
        np.isnan(state.packet_buffer[~filled])
    ):
        raise ValueError("invalid checkpoint packet_buffer")
    binary = metadata.binary
    packets = state.packet_buffer[filled & binary[:, None]]
    if (
        np.any((packets != 0.0) & (packets != 1.0))
        or np.any(state.rejections[binary])
        or np.any((state.first[binary] != 0.0) & (state.first[binary] != 1.0))
    ):
        raise ValueError("invalid checkpoint binary readings")

    accepted = state.packets - state.rejections
    bypass = binary.copy()
    if metadata.roles is not None:
        bypass |= (metadata.roles == ROLE_CONTROL) | (metadata.roles == ROLE_SINK)
    if np.any((state.rejections > 0) & (bypass | (accepted < MIN_GATE_PACKETS - 1))):
        raise ValueError("invalid checkpoint rejections before gate activation")
    cold = accepted == 0
    if (
        np.any(state.packets[cold])
        or not np.all(np.isnan(state.last[cold]))
        or not np.all(np.isposinf(state.low[cold]))
        or not np.all(np.isneginf(state.high[cold]))
        or np.any(state.last_time[cold] != 0)
        or not np.all(np.isnan(state.history[:, cold]))
        or not np.all(np.isnan(state.ages[:, cold]))
    ):
        raise ValueError("inconsistent checkpoint for an unobserved channel")
    registered = set(metadata.registry.values())
    for j in np.flatnonzero(~cold):
        values = state.history[slots, j]
        ages = state.ages[slots, j]
        low, high = state.low[j], state.high[j]
        if (
            j not in registered
            or not np.isfinite(low)
            or not np.isfinite(high)
            or not low <= state.first[j] <= high
            or not low <= state.last[j] <= high
            or state.last[j] != values[-1]
        ):
            raise ValueError("inconsistent checkpoint last value or channel bounds")
        if state.scale[j] != observation_scale(value=state.first[j]):
            raise ValueError("invalid checkpoint scale for first observation")

        # A hold can predate even the oldest retained row. Every later age
        # follows from that initial age and the zero-age admissions alone.
        reported = ages == 0
        prior = int(accepted[j]) - int(np.count_nonzero(reported))
        no_observation = -1
        latest = np.where(reported, ticks, no_observation)
        if ages[0] > 0:
            if not 1 <= prior <= start or ages[0] > start:
                raise ValueError("invalid checkpoint age before history")
            latest[0] = start - int(ages[0])
            if prior > latest[0] + 1:
                raise ValueError("invalid checkpoint admission count before hold")
        elif not 0 <= prior <= start or (prior and not reported[0]):
            raise ValueError("inconsistent checkpoint admission count")
        np.maximum.accumulate(latest, out=latest)
        present = latest >= 0
        expected = np.where(present, ticks - latest, np.nan)
        if state.last_time[j] != latest[-1] or not np.array_equal(ages, expected, equal_nan=True):
            raise ValueError("inconsistent checkpoint last_time or ages")
        held = ages[1:] > 0
        observed = values[present]
        if (
            not np.array_equal(present, np.isfinite(values))
            or not np.all((observed >= low) & (observed <= high))
            or not np.array_equal(values[1:][held], values[:-1][held])
            or (metadata.binary[j] and np.any((observed != 0.0) & (observed != 1.0)))
            or (metadata.binary[j] and (low not in (0.0, 1.0) or high not in (0.0, 1.0)))
        ):
            raise ValueError("inconsistent checkpoint history")
        reported[0] = present[0]
        _validate_packets(state=state, j=int(j), recent=values[reported], accepted=int(accepted[j]))


def _validate_learners(*, state: EnsembleState, metadata: checkpoint.Metadata) -> None:
    """A cold learner also needs finite weights and valid divisors for its first update."""
    count = metadata.count
    prior = 1.0 / metadata.config["ridge"]
    if prior > PRECISION_CAP:
        # An untrained checkpoint may encode the exact reciprocal-ridge prior.
        # Only a complete, untouched diagonal prior can use the bounded seed.
        for matrices in (
            state.nlinear_precision,
            state.elf_precision,
            state.analog_precision,
            state.cumulative_precision,
        ):
            diagonal = np.diagonal(matrices, axis1=-2, axis2=-1)
            initial = (
                (state.risk_count == 0)
                & np.all(diagonal == prior, axis=-1)
                & (np.count_nonzero(matrices, axis=(-2, -1)) == matrices.shape[-1])
            )
            matrices[initial] = np.eye(N=matrices.shape[-1]) * PRECISION_CAP
    checkpoint.validate_finite(period_score=state.period_score, risk=state.risk)
    checkpoint.validate_finite(
        limit=WEIGHT_LIMIT,
        n_weights=state.nlinear_weights,
        d_weights=state.dlinear_weights,
        e_weights=state.elf_weights,
        a_weights=state.analog_weights,
        c_weights=state.cumulative_weights,
    )
    checkpoint.validate_finite(
        limit=PRECISION_CAP,
        n_inverse=state.nlinear_precision,
        e_inverse=state.elf_precision,
        a_inverse=state.analog_precision,
        c_inverse=state.cumulative_precision,
    )
    checkpoint.validate_clock(
        metadata=metadata,
        name="risk_time",
        clock=state.risk_time,
        updates=state.labels,
        ages=state.ages,
        last_time=state.last_time,
    )
    if np.any((state.period < _MIN_PERIOD) | (state.period > _MAX_PERIOD)) or np.any(
        state.period_score < 0
    ):
        raise ValueError("invalid checkpoint period")
    checkpoint.validate_counts(count=count, labels=state.labels, risk_count=state.risk_count)
    if (
        np.any(state.labels > np.maximum(0, state.packets - state.rejections - 1))
        or np.any(state.risk_count > state.labels)
        or np.any((state.labels == 0) & (state.risk_time != 0))
        or np.any(state.risk < 0)
    ):
        raise ValueError("inconsistent checkpoint learner counters or risk")


def rebuild_ensemble_state(
    z: NpzFile,
    prefix: str,
    references: Mapping[str, npt.NDArray[Any]],
    legacy_v1: bool,
    current: bool,
    metadata: checkpoint.Metadata,
) -> EnsembleState:
    """Rebuild a checked ensemble, supplying absent fields only on legacy schemas."""
    rebuilt: dict[str, npt.NDArray[Any]] = {}
    for name in STATE_FIELDS:
        ref = references[name]
        key = f"{prefix}{checkpoint_key(name)}"
        if not current and name in _OPTIONAL_ENSEMBLE_FIELDS and key not in z.files:
            rebuilt[name] = ref.copy()
            continue
        if legacy_v1 and name in ("nlinear_weights", "nlinear_precision"):
            # Legacy v1 carried a 49-feat NLMS arm; start the 9-feat AR-RLS fresh.
            rebuilt[name] = ref.copy()
            continue
        if key not in z.files:
            raise ValueError(f"missing checkpoint array {name}")
        a: npt.NDArray[Any] = np.asarray(z[key])
        if ref.dtype != a.dtype or a.ndim != ref.ndim:
            raise ValueError(f"invalid checkpoint array {name}")
        if (
            legacy_v1
            and name in ("analog_weights", "cumulative_weights")
            and a.shape == (*ref.shape[:-1], 15)
        ):
            out = ref.copy()
            out[..., :15] = a
            a = out
        elif (
            legacy_v1
            and name in ("analog_precision", "cumulative_precision")
            and a.shape == (*ref.shape[:-2], 15, 15)
        ):
            out = ref.copy()
            out[..., :15, :15] = a
            a = out
        if ref.dtype != a.dtype or ref.shape != a.shape:
            raise ValueError(f"invalid checkpoint array {name}")
        rebuilt[name] = a
    state = EnsembleState(**rebuilt)  # pyright: ignore[reportArgumentType, reportCallIssue]
    _validate_history(state=state, metadata=metadata)
    _validate_learners(state=state, metadata=metadata)
    _validate_issued_scales(state=state, count=metadata.count, binary=metadata.binary)
    checkpoint.validate_cold_slots(
        cold=state.packets == 0, fields=rebuilt, references=references, axes=_CHANNEL_AXIS
    )
    return state
