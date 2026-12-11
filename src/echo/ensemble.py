"""Per-channel ensemble forecaster for ECHO.

Several simple forecasts ("arms") are issued per reading for every registered
channel; their opinions are blended with a risk-weighted softmin that favours
arms which have been accurate lately. Everything is driven by what the channel
did over a bounded history window - the last 7 days of minute samples plus the
largest horizon - and learning runs online, one integer minute at a time, with
no pretraining and no replay epochs.

Arms (:data:`ARMS`): filtered persistence (the last accepted value), yesterday,
7-day sample median, analog-day (yesterday's deviation from a similar day),
four online learners (a fast local AR-RLS over fine lags 1..60 min, a DLinear-
style moving-average adaptation, a masked direct-output Fourier learner, plus
adaptive and cumulative seasonal-residual RLS heads with short-lag slopes),
day/median/analog change arms, and a risk-weighted candidate compiled from all
of the above.

Contracts:

- Deterministic: no ambient clocks, random sources or filesystems; all
  external inputs arrive as explicit arguments.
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
from typing import Any, cast

import numpy as np
import numpy.typing as npt

from echo import _fast as _acceleration
from echo._numeric import dot as numeric_dot
from echo._numeric import rls_step

FloatArray = npt.NDArray[np.float64]
F32Array = npt.NDArray[np.float32]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]
UInt8Array = npt.NDArray[np.uint8]

ROLE_STATE: int = 0
"""Endogenous physical state variable (default for ``kind="real"``)."""
ROLE_CONTROL: int = 1
"""Exogenous actuated control input (default for ``kind="binary"``)."""
ROLE_EXOGENOUS: int = 2
"""External driving disturbance (e.g. weather, solar, open-window sensor)."""
ROLE_SINK: int = 3
"""Downstream readout/setpoint driven by others without feeding back into state."""
ROLES: tuple[str, ...] = ("state", "control", "exogenous", "sink")
"""Canonical causal channel role names, indexed by ``ROLE_*`` constants."""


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
"""Default forecast horizons (minutes); all must stay below one day."""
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

_AR_LAGS = (1, 2, 3, 5, 10, 20, 40, 60)
_AR_FEATURES = 1 + len(_AR_LAGS)  # 9 features: bias + fine local lags
_AR_HALF_LIFE = 2880.0  # 2-day forgetting for fast local AR-RLS
_S_FEATURES = 18  # 15 original seasonal/analog features + 3 short lags (3, 5, 20)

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
)
"""Canonical field order used for checkpointing."""

_OPTIONAL_ENSEMBLE_FIELDS = frozenset({"period", "period_score"})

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
}

_ISSUED_ARMS = 11  # issued arms per horizon; index 11 of `current` is the blend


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

    nlinear_weights = np.zeros((h_count, d, _AR_FEATURES))
    dlinear_weights = np.zeros((h_count, d, d_features))
    for q in range(width):
        dlinear_weights[:, :, q] = 1.0 / width
        dlinear_weights[:, :, width + q] = 1.0 / width
    analog_weights = np.zeros((h_count, d, _S_FEATURES))
    # RLS precision: zeros + diagonal fill (matches the reference allocation);
    # np.empty would leave off-diagonals holding allocator garbage, and the
    # first recursive update reads the whole matrix through P @ x.
    nlinear_precision = np.zeros((h_count, d, _AR_FEATURES, _AR_FEATURES))
    elf_precision = np.zeros((h_count, d, 24, 24))
    analog_precision = np.zeros((h_count, d, _S_FEATURES, _S_FEATURES))
    cumulative_precision = np.zeros((h_count, d, _S_FEATURES, _S_FEATURES))
    for h in range(h_count):
        for j in range(d):
            np.fill_diagonal(nlinear_precision[h, j], 1.0 / ridge)
            np.fill_diagonal(elf_precision[h, j], 1.0 / ridge)
            np.fill_diagonal(analog_precision[h, j], 1.0 / ridge)
            np.fill_diagonal(cumulative_precision[h, j], 1.0 / ridge)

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
        issued=np.full((buckets, h_count, d, _ISSUED_ARMS), np.nan, dtype=np.float32),
        risk=np.zeros((h_count, d, _ISSUED_ARMS)),
        risk_count=np.zeros((h_count, d), dtype=np.int64),
        risk_time=np.zeros((h_count, d)),
        current=np.full((12, h_count, d), np.nan, dtype=np.float32),
        labels=np.zeros((h_count, d), dtype=np.int64),
        period=np.full(d, 1440, dtype=np.int64),
        period_score=np.zeros(d, dtype=np.float64),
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


def _validate_max_capacity(capacity: int, max_capacity: int | None) -> int | None:
    """Validate an optional growth ceiling against the initial capacity."""
    if max_capacity is None:
        return None
    if (
        isinstance(max_capacity, (bool, np.bool_))
        or int(max_capacity) != max_capacity
        or int(max_capacity) < capacity
    ):
        raise ValueError("max_capacity must be None or an integer >= capacity")
    return int(max_capacity)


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
    new = allocate_state(new_capacity, horizons, width, ridge)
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
    vals = np.empty(7, dtype=np.float64)
    n = 0
    for days in range(1, 8):
        k = (t_now + rem - days * period) if rem > 0 else (t_now - days * period)
        v = history_value(history, stamps, k, j, np.nan)
        if np.isfinite(v):
            vals[n] = v
            n += 1
    if n == 0:
        return math.nan, 0.0
    return float(np.median(vals[:n])), n / 7.0


def _target_base_at(
    history: FloatArray,
    stamps: IntArray,
    t_now: int,
    j: int,
    h: float,
    period: int,
    mu_j: float,
) -> float:
    """Phase-wrapped 7-cycle median smoothly blended with long-run mean ``mu_j``."""
    h_lo = math.floor(h)
    h_hi = math.ceil(h)
    med_lo, sup_lo = _seasonal_phase_median(history, stamps, t_now, j, h_lo, period)
    w_lo = min(1.0, (sup_lo * 7.0) / 3.0)
    base_lo = (
        (w_lo * med_lo + (1.0 - w_lo) * mu_j) if (w_lo > 0.0 and math.isfinite(med_lo)) else mu_j
    )
    if h_lo == h_hi:
        return base_lo
    med_hi, sup_hi = _seasonal_phase_median(history, stamps, t_now, j, h_hi, period)
    w_hi = min(1.0, (sup_hi * 7.0) / 3.0)
    base_hi = (
        (w_hi * med_hi + (1.0 - w_hi) * mu_j) if (w_hi > 0.0 and math.isfinite(med_hi)) else mu_j
    )
    return base_lo + (h - h_lo) * (base_hi - base_lo)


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
    tb_h = _target_base_at(history, stamps, t_now, j, h, period, mu_j)
    tb_max = _target_base_at(history, stamps, t_now, j, h_max, period, mu_j)
    tau_p = max(float(period), h_max)
    pred = tb_h + math.exp(-(h - h_max) / tau_p) * (p_max - tb_max)
    if is_binary:
        if pred < 0.0:
            pred = 0.0
        elif pred > 1.0:
            pred = 1.0
    return pred


def detect_period(
    x: FloatArray,
    min_p: int = 12,
    max_p: int = 1440,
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
    y = np.interp(idx, idx[fin], x[fin])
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
        exo_p, exo_sc, has_exo_c = _best_period_consensus(hits_exo, active_exo)
        st_p, st_sc, has_st_c = _best_period_consensus(hits_state, active_state)
        sk_p, sk_sc, has_sk_c = _best_period_consensus(hits_sink, active_sink)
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
    inv_r = 1.0 / ridge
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
    return changed


def state_arrays(state: EnsembleState) -> dict[str, FloatArray | F32Array | IntArray]:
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
    return history[slot, j]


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
        eff_roles = np.full(d, ROLE_STATE, dtype=np.uint8)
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
            total += min(4.0, abs(xn - xb) / scale[c])
            n += 1
            for lag in shape_lags:
                pn = history_value(history, stamps, t - lag, c, xn)
                pb = history_value(history, stamps, b - lag, c, xb)
                total += min(4.0, abs((xn - pn) - (xb - pb)) / scale[c])
                n += 1
        if n == 0:
            for c in range(d):
                rc = int(eff_roles[c])
                if exo_only:
                    if rc != ROLE_EXOGENOUS:
                        continue
                elif rc == ROLE_SINK:
                    continue
                xn = history_value(history, stamps, t, c, np.nan)
                xb = history_value(history, stamps, b, c, np.nan)
                if not (np.isfinite(xn) and np.isfinite(xb)):
                    continue
                total += min(4.0, abs(xn - xb) / scale[c])
                n += 1
                for lag in shape_lags:
                    pn = history_value(history, stamps, t - lag, c, xn)
                    pb = history_value(history, stamps, b - lag, c, xb)
                    total += min(4.0, abs((xn - pn) - (xb - pb)) / scale[c])
                    n += 1
        if n == 0 and allow_sink_fallback:
            for c in range(d):
                xn = history_value(history, stamps, t, c, np.nan)
                xb = history_value(history, stamps, b, c, np.nan)
                if not (np.isfinite(xn) and np.isfinite(xb)):
                    continue
                total += min(4.0, abs(xn - xb) / scale[c])
                n += 1
                for lag in shape_lags:
                    pn = history_value(history, stamps, t - lag, c, xn)
                    pb = history_value(history, stamps, b - lag, c, xb)
                    total += min(4.0, abs((xn - pn) - (xb - pb)) / scale[c])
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
    vals = np.empty(7)
    bases = np.empty(7)
    n = 0
    for days in range(1, 8):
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
        median = float(np.median(vals[:n]))
        mbase = float(np.median(bases[:n]))
    return day, median, anchor + day - base, anchor + median - mbase, base, mbase, n / 7.0


def ar_features(
    history: FloatArray,
    stamps: IntArray,
    t: int,
    j: int,
    scale: float,
    anchor: float,
) -> FloatArray:
    """Fast local AR-RLS feature vector: bias plus scaled fine-lag deltas."""
    ax = np.zeros(_AR_FEATURES)
    ax[0] = 1.0
    for q, lag in enumerate(_AR_LAGS):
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
    ax = np.zeros(_AR_FEATURES)
    dx = np.zeros(2 * width + 2)
    ex = np.zeros(24)
    sx = np.zeros(_S_FEATURES)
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
    for q in range(1, _S_FEATURES):
        sx[q] = max(-30.0, min(30.0, sx[q]))
    return ax, dx, ex, sx, anchor, first + scale * mean, True


def nlms(weights: FloatArray, features: FloatArray, y: float, lr: float) -> None:
    """One normalized-least-mean-squares update, in place."""
    error = y - numeric_dot(weights, features)
    error = max(-20.0, min(20.0, error))
    den = 1.0 + numeric_dot(features, features)
    weights += lr * error * features / den


def rls(
    weights: FloatArray,
    precision: FloatArray,
    features: FloatArray,
    y: float,
    forget: float,
    clip_error: bool,
    learn_weight: float = 1.0,
) -> None:
    """One recursive-least-squares update; ``clip_error`` bounds the innovation."""
    rls_step(
        weights,
        precision,
        features,
        y,
        forget,
        error_clip=20.0 if clip_error else None,
        learn_weight=learn_weight,
    )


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
    risk profile; ``fast_decay`` applies its own decay to horizon index 2.
    Returns ``s.current`` (rows 0..10 arms, row 11 the risk-weighted blend).
    """
    d = len(s.last)
    eff_roles = default_roles_for_binary(binary) if roles is None else roles
    h_count = len(hs)
    fast_idx = fast_horizon_index(hs)
    span = len(s.stamps)
    issued_span = s.issued.shape[0]
    accepted = np.zeros(d, dtype=bool)
    for j in range(d):
        v = raw[j]
        if not np.isfinite(v):
            continue
        s.packet_buffer[j, int(s.packets[j]) % 9] = v
        s.packets[j] += 1
        n = min(9, int(s.packets[j]))
        vals = np.sort(s.packet_buffer[j, :n])
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med)))
        limit = max(20.0 * 1.4826 * mad, 4.0 * abs(med), 1e-9)
        rj = int(eff_roles[j])
        if (
            gate
            and not binary[j]
            and rj not in (ROLE_CONTROL, ROLE_SINK)
            and n >= 5
            and abs(v - med) > limit
        ):
            s.rejections[j] += 1
            continue
        accepted[j] = True
        if not np.isfinite(s.last[j]):
            s.first[j] = v
            s.scale[j] = max(0.05 * abs(v), 0.1)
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
                    s.history,
                    s.stamps,
                    s.scale,
                    origin,
                    binary,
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
            actual = float(raw[j]) - adj[h, j]
            reference = s.risk_time[h, j]
            h_val = float(hs[h])
            base_decay = fast_decay if (fast_decay > 0.0 and h == fast_idx) else risk_decay
            decay = max(scale_decay(pj, base_decay, 24.0), 4.0 * h_val)
            dt_risk = min(max(1.0, t - reference), 0.1 * decay)
            alpha = 1.0 - np.exp(-dt_risk / decay)
            if lw_j < 1.0:
                alpha *= lw_j
            issued_row = s.issued[origin % issued_span, h, j]
            for k in range(_ISSUED_ARMS):
                p = float(issued_row[k])
                if not np.isfinite(p):
                    p = anchor
                loss = abs(actual - p)
                if s.risk_count[h, j] == 0:
                    s.risk[h, j, k] = loss
                else:
                    s.risk[h, j, k] += (loss - s.risk[h, j, k]) * alpha
            s.risk_count[h, j] += 1
            s.risk_time[h, j] = t
            ar_hl = max(scale_decay(pj, _AR_HALF_LIFE, 96.0), 8.0 * h_val)
            hl = max(scale_decay(pj, half_life, 480.0), 16.0 * h_val)
            forget_ar_j = float(np.exp(-np.log(2.0) / ar_hl))
            forget_half_j = float(np.exp(-np.log(2.0) / hl))
            rls(
                s.nlinear_weights[h, j],
                s.nlinear_precision[h, j],
                ax,
                (actual - anchor) / s.scale[j],
                forget_ar_j,
                True,
                learn_weight=lw_j,
            )
            nlms(
                s.dlinear_weights[h, j],
                dx,
                (actual - s.first[j]) / s.scale[j],
                lr if lw_j >= 1.0 else lr * lw_j,
            )
            rls(
                s.elf_weights[h, j],
                s.elf_precision[h, j],
                ex,
                (actual - mean) / s.scale[j],
                1.0,
                False,
                learn_weight=lw_j,
            )
            rls(
                s.analog_weights[h, j],
                s.analog_precision[h, j],
                sx,
                (actual - anchor) / s.scale[j],
                forget_half_j,
                True,
                learn_weight=lw_j,
            )
            rls(
                s.cumulative_weights[h, j],
                s.cumulative_precision[h, j],
                sx,
                (actual - anchor) / s.scale[j],
                1.0,
                True,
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
                s.history,
                s.stamps,
                s.scale,
                t,
                binary,
                period=pj,
                roles=eff_roles,
                target_role=dw_mode,
            )
        dwt, cft = dw_cache_t[dw_key]
        anchor = float(s.last[j])
        span_lim = max(s.high[j] - s.low[j], s.scale[j])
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
            pred = np.empty(_ISSUED_ARMS)
            pred[0] = anchor
            pred[1] = day
            pred[2] = med
            pred[3] = anchor + s.scale[j] * numeric_dot(s.nlinear_weights[h, j], ax)
            pred[4] = float(s.first[j]) + s.scale[j] * numeric_dot(s.dlinear_weights[h, j], dx)
            pred[5] = mean + s.scale[j] * numeric_dot(s.elf_weights[h, j], ex)
            pred[6] = anchor + s.scale[j] * numeric_dot(s.analog_weights[h, j], sx)
            pred[7] = anchor + s.scale[j] * numeric_dot(s.cumulative_weights[h, j], sx)
            pred[8] = dc
            pred[9] = mc
            pred[10] = anchor + s.scale[j] * float(sx[12])
            for k in range(_ISSUED_ARMS):
                if binary[j]:
                    pred[k] = max(0.0, min(1.0, pred[k]))
                # Preserve raw seasonal baselines. Learned numeric guards are recorded.
                elif k >= 3:
                    pred[k] = max(anchor - 2 * span_lim, min(anchor + 2 * span_lim, pred[k]))
                s.current[k, h, j] = pred[k]
                s.issued[t % issued_span, h, j, k] = pred[k]
            estimate = anchor
            if s.risk_count[h, j] > 0:
                profile = s.risk[h, j].copy()
                if lam > 0.0 and h > fast_idx and s.risk_count[fast_idx, j] > 0:
                    b_hot = max(float(np.min(s.risk[h, j])), 1e-12)
                    b_fast = max(float(np.min(s.risk[fast_idx, j])), 1e-12)
                    for k in range(_ISSUED_ARMS):
                        profile[k] = b_hot * (
                            (1.0 - lam) * s.risk[h, j, k] / b_hot
                            + lam * s.risk[fast_idx, j, k] / b_fast
                        )
                best = float(np.min(profile))
                temperature = max(0.10 * best, 0.001 * s.scale[j], 1e-10)
                num = 0.0
                den = 0.0
                for k in range(_ISSUED_ARMS):
                    w = np.exp(max(-50.0, -(profile[k] - best) / temperature))
                    num += w * pred[k]
                    den += w
                estimate = num / den
            s.current[11, h, j] = estimate
    return s.current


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

    Public surface: ``register(name, kind)``, ``observe(timestamp, dict)``,
    ``predict(delta_t, arm)``, ``time_to_threshold(name, ...)``,
    ``retire(name)``, ``state_bytes``, ``save(path)`` / ``load(path)``.
    """

    def __init__(
        self,
        capacity: int = 32,
        horizons: Sequence[int] = HORIZONS,
        width: int = 48,
        stride: int = 30,
        learning_rate: float = 0.05,
        half_life: float = 15360.0,
        risk_decay: float = 3840.0,
        gate: bool = True,
        ridge: float = 0.1,
        backend: str = "auto",
        max_capacity: int | None = None,
    ) -> None:
        self._backend = _acceleration.resolve(backend)
        if capacity < 1 or width < 25 or stride < 1 or max(horizons) >= 1440:
            raise ValueError("invalid dimensions/horizons")
        max_cap = _validate_max_capacity(capacity, max_capacity)
        if learning_rate <= 0 or ridge <= 0 or half_life <= 0 or risk_decay <= 0:
            raise ValueError("positive learning constants required")
        hs = np.asarray(horizons, dtype=np.int64)
        if np.any(hs <= 0) or np.any(np.diff(hs) <= 0):
            raise ValueError("positive sorted horizons required")
        self._config: dict[str, Any] = dict(
            capacity=capacity,
            horizons=[int(x) for x in hs],
            width=width,
            stride=stride,
            learning_rate=learning_rate,
            half_life=half_life,
            risk_decay=risk_decay,
            gate=gate,
            ridge=ridge,
            max_capacity=max_cap,
        )
        self._horizons = hs
        self._binary = np.zeros(capacity, dtype=bool)
        self._roles: UInt8Array = np.full(capacity, ROLE_STATE, dtype=np.uint8)
        self._state = allocate_state(capacity, hs, width, ridge)
        self._fourier = fourier_basis(width)
        self._registry: dict[str, int] = {}
        self._generations: dict[str, int] = {}
        self._next_generation = 0
        self._timestamp: int | None = None
        self._count = 0

    # ---- introspection ----------------------------------------------------

    @property
    def config(self) -> dict[str, Any]:
        """The forecaster configuration (constructor arguments)."""
        return dict(self._config)

    @property
    def max_capacity(self) -> int | None:
        """Optional slot-capacity ceiling for auto-grow (``None`` = unbounded)."""
        raw = self._config.get("max_capacity")
        return None if raw is None else int(raw)

    @property
    def registry(self) -> Mapping[str, int]:
        """Registered channel name -> slot index (immutable mapping view)."""
        return MappingProxyType(self._registry)

    @property
    def horizons(self) -> IntArray:
        """Forecast horizons in minutes."""
        return self._horizons

    @property
    def binary(self) -> BoolArray:
        """Per-slot kind flags (True = binary channel)."""
        return self._binary

    @property
    def roles(self) -> UInt8Array:
        """Per-slot causal role ids (see :data:`ROLES`)."""
        return self._roles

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
        """Minute of the last processed observation (None before the first)."""
        return self._timestamp

    @property
    def count(self) -> int:
        """Number of minutes processed."""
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
            self._state,
            new_capacity,
            self._horizons,
            int(self._config["width"]),
            float(self._config["ridge"]),
        )
        new_binary = np.zeros(new_capacity, dtype=bool)
        new_binary[:old_d] = self._binary
        new_roles: UInt8Array = np.full(new_capacity, ROLE_STATE, dtype=np.uint8)
        new_roles[:old_d] = self._roles
        self._state = new_state
        self._binary = new_binary
        self._roles = new_roles
        self._config["capacity"] = new_capacity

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
        if not name or kind not in ("real", "binary"):
            raise ValueError("invalid name/type")
        resolved_role = ("control" if kind == "binary" else "state") if role is None else role
        if resolved_role not in ROLES:
            raise ValueError("invalid role")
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
            self._grow(_next_capacity(old_d, self.max_capacity))
            j = old_d
        else:
            j = free[0]
        self._registry[name] = j
        self._binary[j] = kind == "binary"
        self._roles[j] = role_id
        self._generations[name] = self._next_generation
        self._next_generation += 1

    def observe(self, timestamp: int, observations: dict[str, float | None]) -> None:
        """Process one integer-minute report; the next call must be consecutive.

        ``observations`` is ``{name: value or None}``. Unknown names raise
        ``KeyError``; non-finite values and non-0/1 binary reports raise
        ``ValueError``. Unreported channels simply stay nan for this minute.
        """
        if (
            isinstance(timestamp, bool)
            or int(timestamp) != timestamp
            or (self._timestamp is not None and timestamp != self._timestamp + 1)
        ):
            raise ValueError("integer minute events required")
        row = np.full(len(self._binary), np.nan)
        for k, v in observations.items():
            if k not in self._registry:
                raise KeyError(k)
            if v is None:
                continue
            v = float(v)
            j = self._registry[k]
            if not np.isfinite(v) or (self._binary[j] and v not in (0.0, 1.0)):
                raise ValueError("invalid report")
            row[j] = v
        c = self._config
        refresh_periods(
            self._count,
            self._state,
            self._binary,
            c["width"],
            c["ridge"],
            share_consensus=False,
            roles=self._roles,
        )
        step_impl = _acceleration.ensemble_step if self._backend == "numba" else step
        step_impl(
            row,
            self._count,
            self._binary,
            self._horizons,
            c["width"],
            c["stride"],
            c["learning_rate"],
            c["half_life"],
            c["risk_decay"],
            c["gate"],
            self._fourier,
            self._state,
            np.zeros((len(self._horizons), len(self._binary))),
            roles=self._roles,
        )
        self._timestamp = int(timestamp)
        self._count += 1

    # ---- queries ----------------------------------------------------------

    def predict(self, delta_t: float, arm: str = "candidate") -> dict[str, float | None]:
        """Per-channel blended forecast ``delta_t`` minutes ahead.

        For ``0 <= delta_t <= max(horizons)``, piecewise-linearly interpolates
        over the issued horizons; for ``delta_t > max(horizons)``, smoothly
        continues via damped anomaly + diurnal phase continuation.

        ``arm`` names one of :data:`ARMS`; ``candidate`` is the risk-weighted
        blend. Channels with no accepted value yet map to ``None``.
        """
        h = float(delta_t)
        if not np.isfinite(h) or h < 0:
            raise ValueError("unsupported horizon")
        if arm not in ARMS:
            raise ValueError(f"unsupported arm {arm!r}")
        a = ARMS.index(arm)
        s = self._state
        h_max = float(self._horizons[-1])
        if h <= h_max:
            knots = np.concatenate((np.array([0.0]), self._horizons.astype(np.float64)))
            return {
                k: (
                    None
                    if not np.isfinite(value := s.last[j])
                    else float(
                        np.interp(
                            h,
                            knots,
                            np.concatenate(
                                (np.array([float(value)]), s.current[a, :, j].astype(np.float64))
                            ),
                        )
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
            p_max = float(s.current[a, -1, j])
            if not np.isfinite(p_max):
                p_max = raw_last
            mu_j = (
                0.5 * (float(s.low[j]) + float(s.high[j]))
                if (np.isfinite(s.low[j]) and np.isfinite(s.high[j]))
                else raw_last
            )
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
                bool(self._binary[j]),
            )
        return out

    def time_to_threshold(
        self,
        name: str,
        value: float,
        direction: str = "above",
        arm: str = "candidate",
    ) -> dict[str, Any]:
        """Minutes until ``name`` first reaches ``value`` on the chosen arm's
        mean curve - inside the covered horizons; ``never_observed`` before
        the first report; ``no_mean_curve_crossing`` (with ``censor_minutes``)
        when the curve never reaches the value. An unregistered ``name``
        raises ``KeyError`` (like ``observe``)."""
        if direction not in ("above", "below") or not np.isfinite(value):
            raise ValueError("invalid query")
        if arm not in ARMS:
            raise ValueError(f"unsupported arm {arm!r}")
        if name not in self._registry:
            raise KeyError(f"unknown channel {name!r}")
        j = self._registry[name]
        s = self._state
        prev = float(s.last[j])
        sign = 1 if direction == "above" else -1
        if not np.isfinite(prev):
            return {"minutes": None, "status": "never_observed"}
        if sign * (prev - value) >= 0:
            return {"minutes": 0.0, "status": "already_reached"}
        old_t = 0.0
        curve = s.current[ARMS.index(arm), :, j]
        for h, p in zip(self._horizons, curve, strict=True):
            p_float = float(p)
            if sign * (p_float - value) >= 0:
                return {
                    "minutes": float(old_t + (value - prev) / (p_float - prev) * (h - old_t)),
                    "status": "issued_mean_curve_crossing",
                }
            prev = p_float
            old_t = float(h)
        return {
            "minutes": None,
            "status": "no_mean_curve_crossing",
            "censor_minutes": int(max(self._horizons)),
        }

    def retire(self, name: str) -> None:
        """Unregister ``name`` and clear exactly its generation's state; other
        channels keep every learned weight."""
        if name not in self._registry:
            raise KeyError(name)
        j = self._registry.pop(name)
        self._generations.pop(name)
        self._binary[j] = False
        self._roles[j] = ROLE_STATE
        fresh = allocate_state(
            len(self._binary),
            self._config["horizons"],
            self._config["width"],
            self._config["ridge"],
        )
        fresh_arrays = state_arrays(fresh)
        current_arrays = state_arrays(self._state)
        for field_name, axis in _CHANNEL_AXIS.items():
            source = fresh_arrays[field_name]
            current = current_arrays[field_name]
            selector: list[slice | int] = [slice(None)] * current.ndim
            selector[axis] = j
            current[tuple(selector)] = source[tuple(selector)]

    # ---- checkpoints --------------------------------------------------

    def adopt_checkpoint(
        self,
        config: dict[str, Any],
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
        if state.last.shape[0] != len(binary):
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
            else _validate_roles_array(roles, len(binary))
        )
        self._config = dict(config)
        self._config["max_capacity"] = _validate_max_capacity(
            len(binary), cast("int | None", config.get("max_capacity"))
        )
        self._horizons = hs
        self._binary = binary.copy()
        self._roles = resolved_roles
        self._state = state
        self._fourier = fourier_basis(int(config["width"]))
        self._registry = dict(registry)
        self._generations = dict(generations)
        self._next_generation = next_generation
        self._timestamp = timestamp
        self._count = count

    def save(self, path: str | Path) -> None:
        """Write an ``echo.ensemble`` format-version-2 checkpoint (compressed
        npz: metadata JSON + state arrays)."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        meta: dict[str, Any] = dict(
            format="echo.ensemble",
            format_version=2,
            config=self.config,
            registry=dict(self._registry),
            generations=dict(self._generations),
            next_generation=self._next_generation,
            timestamp=self._timestamp,
            count=self._count,
        )
        payload: dict[str, Any] = {
            "metadata": np.array(json.dumps(meta)),
            "binary": self._binary,
            "roles": self._roles,
        }
        payload.update({checkpoint_key(k): v for k, v in state_arrays(self._state).items()})
        with p.open("wb") as f:
            np.savez_compressed(f, **payload)

    @classmethod
    def load(cls, path: str | Path, backend: str = "auto") -> EnsembleForecaster:
        """Load a checkpoint written by :meth:`save` (v2), or a legacy
        ``echo.ensemble`` v1 / ``causal_online_suite`` v1 checkpoint."""
        with np.load(path, allow_pickle=False) as z:
            meta = cast(dict[str, Any], json.loads(str(z["metadata"])))
            fmt = meta.get("format")
            ver = meta.get("format_version")
            is_v2 = fmt == "echo.ensemble" and ver == 2
            is_v1 = fmt in ("echo.ensemble", "causal_online_suite") and ver == 1
            if not (is_v2 or is_v1):
                raise ValueError("explicit migration required")
            config = dict(cast(dict[str, Any], meta["config"]))
            fresh = cls(**config, backend=backend)
            references = state_arrays(fresh._state)
            rebuilt = rebuild_ensemble_state(z, "", references, legacy_v1=is_v1)
            binary_arr = np.asarray(z["binary"]).copy().astype(bool)
            roles_arr = (
                _validate_roles_array(z["roles"], len(binary_arr))
                if "roles" in z.files
                else default_roles_for_binary(binary_arr)
            )
            fresh.adopt_checkpoint(
                config=config,
                binary=binary_arr,
                state=rebuilt,
                registry=dict(cast(dict[str, int], meta["registry"])),
                generations=dict(cast(dict[str, int], meta["generations"])),
                next_generation=int(meta["next_generation"]),
                timestamp=meta["timestamp"],
                count=int(meta["count"]),
                roles=roles_arr,
            )
            return fresh


def rebuild_ensemble_state(
    z: Any,
    prefix: str,
    references: Mapping[str, npt.NDArray[Any]],
    legacy_v1: bool = False,
) -> EnsembleState:
    """Rebuild an :class:`EnsembleState` from checkpoint arrays (v2 strict, or
    legacy v1 / ``causal_online_suite`` migration)."""
    rebuilt: dict[str, npt.NDArray[Any]] = {}
    for name in STATE_FIELDS:
        ref = references[name]
        key = f"{prefix}{checkpoint_key(name)}"
        if name in _OPTIONAL_ENSEMBLE_FIELDS and key not in z.files:
            rebuilt[name] = ref.copy()
            continue
        if legacy_v1 and name in ("nlinear_weights", "nlinear_precision"):
            # Legacy v1 carried a 49-feat NLMS arm; start the 9-feat AR-RLS fresh.
            rebuilt[name] = ref.copy()
            continue
        a: npt.NDArray[Any] = np.asarray(z[key]).copy()
        if legacy_v1 and name in ("analog_weights", "cumulative_weights") and a.shape[-1] == 15:
            out = ref.copy()
            out[..., :15] = a
            a = out
        elif (
            legacy_v1
            and name in ("analog_precision", "cumulative_precision")
            and a.shape[-2:] == (15, 15)
        ):
            out = ref.copy()
            out[..., :15, :15] = a
            a = out
        if ref.dtype != a.dtype or ref.shape != a.shape:
            raise ValueError(f"invalid checkpoint array {name}")
        rebuilt[name] = a
    return EnsembleState(**rebuilt)  # pyright: ignore[reportArgumentType, reportCallIssue]
