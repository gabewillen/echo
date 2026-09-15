"""Held-input step-response head for ECHO.

Answers "what does target ``j`` do over the next ``k`` minutes if the binary
inputs are held at ``v``?" with an interrupted-time-series regression learned
online at switch minutes. Domain-agnostic: every binary channel is an input and
every real channel a target; nothing about which input belongs to which target
is assumed - the joint regression sorts that out from the variety of switch
combinations in the stream.

Training sample (one per switch minute ``e``, per lag ``k``, per target that
actually reported at ``e-1+k``):

    features  phi = [1, slopes..., x_i..., x_i * slope_m ...]
        slope_m = (y_j(e-1) - y_j(e-1-m)) / scale_j   pre-switch trend
        x_i     = mean(u_i[e..e-1+k]) - u_i(e-1)      realised held deviation
    label     (y_j(e-1+k) - y_j(e-1)) / scale_j

Query at minute ``t`` with hold ``v``: ``x_i = v_i - u_i(t)`` and
``path(k) = y_j(t) + scale_j * W . phi``.
Only the switch minute's pre-state is used as context, so the feedback loop
that opens an input *because* the target moved is not in the regressor.

``effect`` is the input-dependent part of that fit (the ``x`` terms only).
Callers that adjust arm labels subtract the realised effect so their arms model
the state with inputs held; a what-if query adds ``effect(hold - current)``
back.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from echo._numeric import dot, rls_step

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]

LAGS: IntArray = np.array([5, 10, 15, 20, 30, 40, 60, 90, 120, 180, 240, 480], dtype=np.int64)
"""Response lags (minutes) at which held-input paths are issued."""
SLOPES: IntArray = np.array([3, 10, 30], dtype=np.int64)
"""Pre-switch trend windows (minutes)."""
_LABEL_TRUST = 50
"""Response labels required before the effect is trusted for label surgery."""
RING: int = int(LAGS.max()) + 16
"""Held-level ring length: the longest lag plus slack (496 minutes)."""
NS: int = len(SLOPES)
"""Number of pre-switch trend features."""

STATE_FIELDS = ("weights", "precision", "counts", "held_levels", "switched", "stamps")
"""Canonical field order used for checkpointing."""
LEGACY_KEYS: tuple[str, ...] = ("W", "P", "count", "csum", "switched", "stamps")
"""Checkpoint keys written by the original lab implementation."""


def n_features(n_channels: int) -> int:
    """Length of the regressor's feature vector for ``n_channels`` channels."""
    return (1 + NS) * (1 + n_channels)


@dataclass(slots=True)
class ResponseState:
    """Mutable, array-only state of the step-response head.

    Owned by the forecaster that allocated it; only this module's kernels
    mutate it, and only when a minute report is processed. Deterministic.
    """

    weights: FloatArray  # (d, L, F) per-target, per-lag regression weights
    precision: FloatArray  # (d, L, F, F) recursive-least-squares state
    counts: IntArray  # (d, L) labels learned per target/lag
    held_levels: FloatArray  # (RING, d) cumulative held binary levels ring
    switched: BoolArray  # (RING,) whether a switch happened that minute
    stamps: IntArray  # (RING,) minute each ring slot was written


def allocate_state(n_channels: int, n_lags: int, ridge: float = 0.1) -> ResponseState:
    """Allocate a fresh response state for ``n_channels`` channels, ``n_lags`` lags."""
    width = n_features(n_channels)
    weights = np.zeros((n_channels, n_lags, width))
    # zeros + diagonal fill: np.empty would leave off-diagonals holding
    # allocator garbage that the first recursive update reads through P @ x.
    precision = np.zeros((n_channels, n_lags, width, width))
    for j in range(n_channels):
        for lag in range(n_lags):
            np.fill_diagonal(precision[j, lag], 1.0 / ridge)
    return ResponseState(
        weights=weights,
        precision=precision,
        counts=np.zeros((n_channels, n_lags), dtype=np.int64),
        held_levels=np.zeros((RING, n_channels)),
        switched=np.zeros(RING, dtype=bool),
        stamps=np.full(RING, -1, dtype=np.int64),
    )


def state_arrays(state: ResponseState) -> dict[str, npt.NDArray[np.generic]]:
    """Field name -> array view, in :data:`STATE_FIELDS` checkpoint order."""
    return {name: getattr(state, name) for name in STATE_FIELDS}


def history_at(history: FloatArray, stamps: IntArray, index: int, channel: int) -> float:
    """Minutely history read, timestamp-checked.

    Returns NaN when the ring slot does not currently hold exactly minute
    ``index`` for ``channel`` (never invents data).
    """
    if index < 0:
        return np.nan
    slot = index % len(stamps)
    if stamps[slot] != index:
        return np.nan
    return history[slot, channel]


def features(
    history: FloatArray,
    stamps: IntArray,
    scale: FloatArray,
    binary: BoolArray,
    t: int,
    x: FloatArray,
    j: int,
    phi: FloatArray,
) -> None:
    """Fill ``phi`` for target ``j`` given held deviations ``x`` (one per input
    slot), reading the pre-state at minute ``t``."""
    d = len(scale)
    y0 = history_at(history, stamps, t, j)
    slopes = np.zeros(NS)
    for m in range(NS):
        yb = history_at(history, stamps, t - int(SLOPES[m]), j)
        if np.isfinite(y0) and np.isfinite(yb):
            slopes[m] = max(-30.0, min(30.0, (y0 - yb) / scale[j]))
    phi[0] = 1.0
    for m in range(NS):
        phi[1 + m] = slopes[m]
    offset = 1 + NS
    for i in range(d):
        xi = x[i] if binary[i] else 0.0
        phi[offset + i] = xi
        for m in range(NS):
            phi[offset + (1 + m) * d + i] = xi * slopes[m]


def step(
    history: FloatArray,
    ages: FloatArray,
    stamps: IntArray,
    last: FloatArray,
    scale: FloatArray,
    binary: BoolArray,
    t: int,
    lags: IntArray,
    state: ResponseState,
    forget: float,
) -> None:
    """Call once per minute after the ensemble wrote minute ``t``'s history row.

    Learns every matured (switch minute, lag, target) pair; pure bookkeeping
    otherwise. Labels only when the target actually reported at minute ``t``
    (fresh ages), so held/estimated values never become labels.
    """
    d = len(last)
    ring = len(state.stamps)
    slot = t % ring
    prior_slot = (t - 1) % ring
    # cumulative held binary levels; unobserved counts as 0 (masked below by
    # finiteness at e-1)
    switched = False
    for i in range(d):
        level = last[i] if (binary[i] and np.isfinite(last[i])) else 0.0
        prior = (
            state.held_levels[prior_slot, i]
            if (t > 0 and state.stamps[prior_slot] == t - 1)
            else 0.0
        )
        state.held_levels[slot, i] = prior + level
        if binary[i] and t > 0 and state.stamps[prior_slot] == t - 1:
            u0 = history_at(history, stamps, t - 1, i)
            if np.isfinite(u0) and np.isfinite(last[i]) and last[i] != u0:
                switched = True
    state.switched[slot] = switched
    state.stamps[slot] = t
    phi = np.zeros(n_features(d))
    x = np.zeros(d)
    for lag in range(len(lags)):
        k = int(lags[lag])
        switch_minute = t - k + 1
        if switch_minute < 1:
            continue
        switch_slot = switch_minute % ring
        if state.stamps[switch_slot] != switch_minute or not state.switched[switch_slot]:
            continue
        pre_slot = (switch_minute - 1) % ring
        if state.stamps[pre_slot] != switch_minute - 1:
            continue
        for i in range(d):
            x[i] = 0.0
            if not binary[i]:
                continue
            u0 = history_at(history, stamps, switch_minute - 1, i)
            if not np.isfinite(u0):
                continue
            x[i] = (state.held_levels[slot, i] - state.held_levels[pre_slot, i]) / k - u0
        for j in range(d):
            if binary[j]:
                continue
            if ages[t % len(stamps), j] != 0:
                continue  # only actual reports are labels
            y0 = history_at(history, stamps, switch_minute - 1, j)
            y1 = last[j]
            if not (np.isfinite(y0) and np.isfinite(y1)):
                continue
            features(history, stamps, scale, binary, switch_minute - 1, x, j, phi)
            rls_step(
                state.weights[j, lag],
                state.precision[j, lag],
                phi,
                max(-30.0, min(30.0, (y1 - y0) / scale[j])),
                forget,
                error_clip=20.0,
            )
            state.counts[j, lag] += 1


def issue(
    history: FloatArray,
    stamps: IntArray,
    last: FloatArray,
    scale: FloatArray,
    binary: BoolArray,
    t: int,
    hold: FloatArray,
    state: ResponseState,
    lags: IntArray,
    out: FloatArray,
) -> None:
    """Pure issue of the raw response head.

    ``out[j, lag]`` = forecast of target ``j`` at ``t + lags[l]`` with binary
    inputs held at ``hold`` (nan = unchanged); NaN where unsupported. The
    coupled layer's ``predict_from`` adds interpolation of the unswitched
    dynamic forecast on top of this.
    """
    d = len(last)
    phi = np.zeros(n_features(d))
    x = np.zeros(d)
    for i in range(d):
        if binary[i] and np.isfinite(hold[i]) and np.isfinite(last[i]):
            x[i] = hold[i] - last[i]
    for j in range(d):
        for lag in range(len(lags)):
            out[j, lag] = np.nan
        if binary[j] or not np.isfinite(last[j]):
            continue
        features(history, stamps, scale, binary, t, x, j, phi)
        for lag in range(len(lags)):
            out[j, lag] = last[j] + scale[j] * max(
                -30.0, min(30.0, dot(state.weights[j, lag], phi))
            )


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


def effect(
    history: FloatArray,
    stamps: IntArray,
    scale: FloatArray,
    binary: BoolArray,
    t0: int,
    x: FloatArray,
    j: int,
    weights: FloatArray,
    phi: FloatArray,
) -> float:
    """Input-dependent part of the fitted change of target ``j`` (in target
    units) for held deviations ``x``, with the pre-state read at minute ``t0``."""
    features(history, stamps, scale, binary, t0, x, j, phi)
    value = 0.0
    for q in range(1 + NS, len(phi)):
        value += weights[q] * phi[q]
    return scale[j] * max(-30.0, min(30.0, value))


def realized_x(
    held_levels: FloatArray,
    ring_stamps: IntArray,
    history: FloatArray,
    stamps: IntArray,
    binary: BoolArray,
    t0: int,
    t: int,
    cur: FloatArray,
    x: FloatArray,
) -> bool:
    """``x_i`` = mean of binary input ``i`` over ``(t0, t]`` minus its level at
    ``t0``, where the minute-``t`` value comes from ``cur`` (not yet in the
    held-level ring). False when the window is unavailable."""
    ring = len(ring_stamps)
    span = t - t0
    if span < 1 or t0 < 0:
        return False
    slot0 = t0 % ring
    slot1 = (t - 1) % ring
    if ring_stamps[slot0] != t0 or (span > 1 and ring_stamps[slot1] != t - 1):
        return False
    for i in range(len(x)):
        x[i] = 0.0
        if not binary[i]:
            continue
        u0 = history_at(history, stamps, t0, i)
        if not np.isfinite(u0):
            continue
        c = cur[i] if np.isfinite(cur[i]) else u0
        prior = held_levels[slot1, i] if span > 1 else held_levels[slot0, i]
        base_level = held_levels[slot0, i]
        x[i] = ((prior - base_level) + c) / span - u0
    return True


def adjust(
    history: FloatArray,
    stamps: IntArray,
    scale: FloatArray,
    binary: BoolArray,
    horizons: IntArray,
    horizon_lags: IntArray,
    t: int,
    cur: FloatArray,
    state: ResponseState,
    adj: FloatArray,
) -> None:
    """Realised input effect removed from arm labels.

    ``adj[h, j]`` = fitted input effect on target ``j`` over
    ``(t - horizons[h], t]``; 0 where unknown. ``horizon_lags`` maps each
    horizon index onto :data:`LAGS`. The effect only applies once the head has
    seen 50 labels at that lag, so the model is trusted before label surgery.
    """
    d = len(scale)
    phi = np.zeros(n_features(d))
    x = np.zeros(d)
    weights = state.weights
    counts = state.counts
    for h in range(len(horizons)):
        t0 = t - int(horizons[h])
        for j in range(d):
            adj[h, j] = 0.0
        if not realized_x(state.held_levels, state.stamps, history, stamps, binary, t0, t, cur, x):
            continue
        for j in range(d):
            if binary[j] or counts[j, int(horizon_lags[h])] < _LABEL_TRUST:
                continue
            adj[h, j] = effect(
                history,
                stamps,
                scale,
                binary,
                t0,
                x,
                j,
                weights[j, int(horizon_lags[h])],
                phi,
            )
