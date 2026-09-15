"""Coupled correction layer for ECHO.

The ensemble layer forecasts every channel independently, from what each
channel itself did. This module adds ECHO's C: a coupled correction that looks
at all channels together. After the ensemble has issued its own per-channel
candidate, a context of order statistics over every channel's current levels
(the pooled context) conditions an online ridge head on the possible
cross-channel structure; the same context is where the robust admission layer
quarantines implausible packets before the ensemble ever sees them.

At issue time each target gets a risk-weighted blend between its own ensemble
candidate and the coupled prediction, with an optional movement gate that
pulls long-horizon blends toward the last anchor when little of the realised
movement matches what a switch would explain.

What-if support (``predict_from`` / ``time_to``): a pure, unlearned query
against the trained state - held binary inputs drive the response head (which
learned, from real switches, what each input does to every real target at 12
lags); everything else follows the trained dynamic forecast. Nothing is copied
and nothing is learned by these queries.

The pooled context is ``NPOOL + capacity`` wide, so its length always follows
the slot capacity; checkpoints that predate capacity-following contexts load
with the zero slots past capacity trimmed.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt
from numpy.lib.npyio import NpzFile

from echo import _fast as _acceleration
from echo import whatif as wi
from echo._numeric import dot, rls_step
from echo.ensemble import STATE_FIELDS as BASE_FIELDS
from echo.ensemble import EnsembleForecaster, EnsembleState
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


def n_context(d: int) -> int:
    """Width of the pooled context vector for ``d`` channels."""
    return NPOOL + d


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
)
"""Canonical field order used for checkpointing."""

# Checkpoint array keys for the coupled layer: identical to the field names
# except the two learned tensors, which the lab writer called W and P.
CHECKPOINT_KEYS: dict[str, str] = {
    name: ("W" if name == "weights" else "P" if name == "precision" else name)
    for name in STATE_FIELDS
}
# The lab writer (coupled4g v6-v8) used singular names for two tensors.
LEGACY_CHECKPOINT_KEYS: dict[str, str] = {**CHECKPOINT_KEYS, "contexts": "context", "counts": "count"}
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
    "precision": 1,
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
}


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
    precision: FloatArray  # (H, d, F, F) their RLS precision (init 10.0)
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
    move_ratio: FloatArray  # (d,) EWMA of realised-to-forecast movement ratio
    anchor_ring: FloatArray  # (B, d) ensemble last value at context write time


def allocate_state(d: int, H: int, B: int) -> CoupledState:
    """Allocate a fresh coupled state for ``d`` channels, ``H`` horizons and a
    ``B``-minute issued-prediction ring."""
    F = n_context(d)
    precision = np.zeros((H, d, F, F))
    for h in range(H):
        for j in range(d):
            for k in range(F):
                precision[h, j, k, k] = 10.0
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


def admit(raw: FloatArray, binary: BoolArray, state: CoupledState) -> FloatArray:
    """Robust admission gate.

    Binary channels must report 0 or 1 (otherwise the packet counts as
    clipped); real channels spend their first 20 reports in an explicit
    startup quarantine (unsupported, never imputed), then form a trusted
    reference ring whose robust radius rejects or clips each further report.
    Rejected packets never update the trusted reference and there is no
    automatic reset: a long genuine discontinuity can be quarantined for as
    long as it stays implausible. Returns the admitted vector (nan where
    unsupported)."""
    out = np.full(len(raw), np.nan)
    for j in range(len(raw)):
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
            state.seed_buffer[j, int(state.seed_count[j])] = v
            state.seed_count[j] += 1
            if state.seed_count[j] < 21:
                state.quarantined[j] += 1
                continue
            med = float(np.median(state.seed_buffer[j]))
            mad = float(np.median(np.abs(state.seed_buffer[j] - med)))
            state.reference_scale[j] = max(0.05 * abs(med), 0.1)
            radius = max(6.0 * mad, 1e-6 * max(1.0, abs(med)))
            for k in range(21):
                if abs(state.seed_buffer[j, k] - med) <= radius:
                    slot = int(state.trusted_count[j]) % 63
                    state.trusted_buffer[j, slot] = state.seed_buffer[j, k]
                    state.trusted_count[j] += 1
            state.buffer[j, :] = med
            out[j] = med
            continue
        n = min(63, int(state.trusted_count[j]))
        window = state.trusted_buffer[j, :n]
        loc = float(np.median(window))
        mad = float(np.median(np.abs(window - loc)))
        radius = max(12.0 * mad, 4.0 * state.reference_scale[j], 1e-9)
        if abs(v - loc) > radius:
            state.rejected_extreme[j] += 1
            state.clipped[j] += 1
            continue
        slot = int(state.trusted_count[j]) % 7
        state.buffer[j, slot] = v
        med = float(np.median(state.buffer[j]))
        mad = float(np.median(np.abs(state.buffer[j] - med)))
        radius = 6.0 * mad + 1e-6 * max(1.0, abs(med))
        clipped_value = max(med - radius, min(med + radius, v))
        if clipped_value != v:
            state.clipped[j] += 1
        state.trusted_buffer[j, int(state.trusted_count[j]) % 63] = v
        state.trusted_count[j] += 1
        out[j] = clipped_value
    return out


def pool(t: int, base: EnsembleState, binary: BoolArray) -> FloatArray:
    """Pooled cross-channel context at minute ``t``.

    Order statistics of every live channel's normalised level and its level
    against six lagged readings, plus binary mean-level/activity and real
    level/global summaries, then one normalised current level per slot (0 for
    silent or unregistered slots). Capacity-bounded, schema-agnostic.
    """
    history = base.history
    stamps = base.stamps
    last = base.last
    first = base.first
    scale = base.scale
    d = len(last)
    lags = (10, 20, 40, 120, 240, 480)
    high = np.zeros(7)
    low = np.zeros(7)
    for j in range(d):
        if not np.isfinite(last[j]):
            continue
        x = np.zeros(7)
        x[0] = np.tanh((last[j] - first[j]) / scale[j])
        for k in range(6):
            at = t - lags[k]
            v = last[j]
            ring = at % len(stamps)
            if at >= 0 and stamps[ring] == at and np.isfinite(history[ring, j]):
                v = history[ring, j]
            x[k + 1] = np.tanh((last[j] - v) / scale[j])
        for k in range(7):
            high[k] = max(high[k], x[k])
            low[k] = min(low[k], x[k])
    ans = np.zeros(NPOOL + d)
    ans[:7] = high
    ans[7:14] = low
    # level context: binary mean level & activity; real hi/lo/mean level and
    # day-ago deviation
    nb = 0
    bsum = 0.0
    bact = 0.0
    nr = 0
    lhi = -1.0
    llo = 1.0
    lsum = 0.0
    dhi = -1.0
    dlo = 1.0
    dsum = 0.0
    for j in range(d):
        if not np.isfinite(last[j]):
            continue
        if binary[j]:
            nb += 1
            bsum += last[j]
            at = t - 120
            ring = at % len(stamps)
            v = last[j]
            if at >= 0 and stamps[ring] == at and np.isfinite(history[ring, j]):
                v = history[ring, j]
            bact += abs(last[j] - v)
        else:
            nr += 1
            level = np.tanh((last[j] - first[j]) / scale[j])
            lhi = max(lhi, level)
            llo = min(llo, level)
            lsum += level
            at = t - 1440
            ring = at % len(stamps)
            v = last[j]
            if at >= 0 and stamps[ring] == at and np.isfinite(history[ring, j]):
                v = history[ring, j]
            deviation = np.tanh((last[j] - v) / scale[j])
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
            ans[NPOOL + j] = np.tanh((last[j] - first[j]) / scale[j])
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
    phi = np.zeros((1 + wi.NS) * (1 + d))
    x = np.zeros(d)
    last = base.last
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
            wi.features(base.history, base.stamps, scale, binary, t, x, j, phi)
            for lag in range(len(wi.LAGS)):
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
    resp: wi.WhatIfState,
    horizon_lags: IntArray,
    resp_forget: float,
    lam: float = 0.0,
    fast_decay: float = 0.0,
    gate_alpha: float = 0.0,
    adjust_labels: bool = False,
) -> FloatArray:
    """One coupled minute: admission, matured coupled labels at their origins,
    ensemble step (gate off: admission already handled it), pooled context,
    then issue the coupled predictions and the risk-weighted blend.

    ``budget`` is the per-channel coupled correction budget as a fraction of
    the channel scale. ``gate_alpha`` >= 0 enables the movement gate (0
    disables). With ``adjust_labels`` the realised held-input effect is
    removed from every arm's label before use (the arms learn the state with
    inputs held). Returns ``state.current`` (row 0 base candidates, row 1 the
    blended value)."""
    safe = admit(raw, binary, state)
    adj = np.zeros((len(hs), len(raw)))
    if adjust_labels:
        wi.adjust(
            base.history,
            base.stamps,
            base.scale,
            binary,
            hs,
            horizon_lags,
            t,
            safe,
            resp,
            adj,
        )
    for h in range(len(hs)):
        origin = t - int(hs[h])
        ring = origin % len(state.stamps)
        if origin < 0 or state.stamps[ring] != origin:
            continue
        for j in range(len(raw)):
            base_value = state.bases[ring, h, j]
            bound = state.bounds[ring, j]
            if not np.isfinite(safe[j]) or not np.isfinite(base_value) or bound <= 0:
                continue
            y = safe[j] - adj[h, j]
            if h == _FAST_HORIZON and gate_alpha > 0.0:
                predicted = state.issued[ring, _FAST_HORIZON, j]
                anchor_then = state.anchor_ring[ring, j]
                if (
                    np.isfinite(predicted)
                    and np.isfinite(anchor_then)
                    and abs(predicted - anchor_then) > 1e-6
                ):
                    ratio = min(2.0, abs(y - anchor_then) / abs(predicted - anchor_then))
                    state.move_ratio[j] += gate_alpha * (ratio - state.move_ratio[j])
            alpha = 1.0 - np.exp(-max(1.0, t - state.clock[h, j]) / decay)
            sample = np.array([abs(y - base_value), abs(y - state.issued[ring, h, j])])
            if state.counts[h, j] == 0:
                state.risk[h, j] = sample
            else:
                state.risk[h, j] += alpha * (sample - state.risk[h, j])
            state.counts[h, j] += 1
            state.clock[h, j] = t
            update(
                state.weights[h, j],
                state.precision[h, j],
                state.contexts[ring],
                (y - base_value) / bound,
                float(np.exp(-np.log(2.0) / half)),
            )
            state.labels[h, j] += 1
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
    x = pool(t, base, binary)
    ring = t % len(state.stamps)
    state.contexts[ring] = x
    state.stamps[ring] = t
    state.current[:] = np.nan
    state.anchor_ring[ring] = base.last
    for j in range(len(raw)):
        bound = budget * base.scale[j]
        state.bounds[ring, j] = bound
        for h in range(len(hs)):
            candidate = base.current[11, h, j]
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
            state.current[1, h, j] = candidate + blend * (coupled_prediction - candidate)
            if gate_alpha > 0.0 and h >= 3 and np.isfinite(base.last[j]):
                gate = min(1.0, float(state.move_ratio[j]))
                state.current[1, h, j] = base.last[j] + gate * (
                    state.current[1, h, j] - base.last[j]
                )
    wi.step(
        base.history,
        base.ages,
        base.stamps,
        base.last,
        base.scale,
        binary,
        t,
        wi.LAGS,
        resp,
        resp_forget,
    )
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
        budget: float = 0.1,
        lam: float = 0.0,
        fast_decay: float = 0.0,
        gate_alpha: float = 0.0,
        adjust_labels: bool = False,
        backend: str = "auto",
    ) -> None:
        if not np.isfinite(budget) or budget < 0:
            raise ValueError("invalid budget")
        # remove the realised input effect from the arms' labels (see model-lab notes)
        self.adjust_labels = bool(adjust_labels)
        self.backend = _acceleration.resolve(backend)
        self.base = EnsembleForecaster(capacity=capacity, gate=False, backend=self.backend)
        self.extra = allocate_state(
            capacity, len(self.base.horizons), int(max(self.base.horizons)) + 1
        )
        self.budget = float(budget)
        self.lam = float(lam)
        self.fast_decay = float(fast_decay)
        self.gate_alpha = float(gate_alpha)
        # held-input response head: learns what a step in any binary input does
        # to every real channel
        self.resp = wi.allocate_state(capacity, len(wi.LAGS), 0.1)
        self.resp_forget = float(np.exp(-np.log(2.0) / 4000.0))
        # model horizon -> response lag index
        horizons = self.base.horizons
        if not all(int(h) in {int(v) for v in wi.LAGS} for h in horizons):
            raise ValueError("base horizons must be a subset of the response lags")
        self.hl = np.array([int(np.flatnonzero(h == wi.LAGS)[0]) for h in horizons], dtype=np.int64)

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
        if int(timestamp) != timestamp or (
            b.timestamp is not None and timestamp != b.timestamp + 1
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
        )
        b.note_observation(int(timestamp))

    def predict(self, delta_t: float, arm: str = "coupled") -> dict[str, float | None]:
        """Per-channel forecast ``delta_t`` minutes ahead.

        ``arm='coupled'`` (default) blends the ensemble candidate with the
        coupled correction as learned; ``arm='base'`` returns the pure
        ensemble candidate. Channels with no accepted value yet map to ``None``."""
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
        return {
            k: (
                None
                if not np.isfinite(s.last[j])
                else float(
                    np.interp(
                        h,
                        knots,
                        np.concatenate((np.array([float(s.last[j])]), self.extra.current[a, :, j])),
                    )
                )
            )
            for k, j in b.registry.items()
        }

    def predict_from(
        self,
        hold: dict[str, int | float],
        response: bool = False,  # noqa: A002 - upstream parameter name
    ) -> dict[str, list[tuple[int, float]] | None]:
        """Pure counterfactual.

        Paths for every real channel if the binary inputs in ``hold`` (name ->
        0/1) are held at those values from the next minute on; other inputs
        keep their current value. Returns ``{name: [(minutes, value), ...]}``
        with the current anchor at minute 0. Nothing is learned or copied.
        With an empty hold this is the model's own forecast (inputs held where
        they are). ``response=True`` forces the switch-response path even when
        the hold does not move an input."""
        b = self.base
        if b.timestamp is None:
            raise ValueError("model has no state yet")
        hold_vector = np.full(len(b.binary), np.nan)
        for k, v in hold.items():
            if k not in b.registry:
                raise KeyError(k)
            j = b.registry[k]
            if not b.binary[j] or v not in (0, 1, 0.0, 1.0):
                raise ValueError("hold values must be 0/1 on binary channels")
            hold_vector[j] = float(v)
        out = np.empty((len(b.binary), len(wi.LAGS)))
        issue_impl = _acceleration.issue_from if self.backend == "numba" else issue_from
        issue_impl(
            b.state,
            b.binary,
            b.horizons,
            self.resp,
            b.count - 1,
            hold_vector,
            self.extra.current,
            out,
            bool(response),
        )
        return {
            k: (
                None
                if not np.isfinite(b.state.last[j]) or b.binary[j]
                else [(0, float(b.state.last[j]))]
                + [(int(wi.LAGS[i]), float(out[j, i])) for i in range(len(wi.LAGS))]
            )
            for k, j in b.registry.items()
        }

    def time_to(
        self,
        hold: dict[str, int | float],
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
        """Unregister ``name``; clears that channel's coupled and response heads
        exactly, leaving every other channel's learning untouched."""
        j = self.registry[name]
        self.base.retire(name)
        fresh = allocate_state(
            len(self.base.binary), len(self.base.horizons), int(max(self.base.horizons)) + 1
        )
        arrays = state_arrays(self.extra)
        fresh_arrays = state_arrays(fresh)
        for field_name, axis in _CHANNEL_AXIS.items():
            source = fresh_arrays[field_name]
            current = arrays[field_name]
            selector: list[slice | int] = [slice(None)] * current.ndim
            selector[axis] = j
            current[tuple(selector)] = source[tuple(selector)]
        self.extra.stamps[:] = -1
        fresh_response = wi.allocate_state(len(self.base.binary), len(wi.LAGS), 0.1)
        self.resp.weights[j] = fresh_response.weights[j]
        self.resp.precision[j] = fresh_response.precision[j]
        self.resp.counts[j] = fresh_response.counts[j]

    @property
    def state_bytes(self) -> int:
        """Total bytes of held state (base ensemble + coupled + response)."""
        extras = sum(x.nbytes for x in state_arrays(self.extra).values())
        responses = sum(x.nbytes for x in wi.state_arrays(self.resp).values())
        return int(self.base.state_bytes + extras + responses)

    # ---- checkpoints --------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Write an ``echo.coupled`` format-version-1 checkpoint (compressed
        npz: metadata JSON plus ``ens_``/``cpl_``/``rsp_`` prefixed arrays)."""
        b = self.base
        meta: dict[str, Any] = dict(
            format="echo.coupled",
            format_version=1,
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
        arrays.update(
            {f"rsp_{RESP_LEGACY_KEYS[k]}": v for k, v in wi.state_arrays(self.resp).items()}
        )
        payload: dict[str, Any] = {"metadata": np.array(json.dumps(meta)), "binary": b.binary}
        payload.update(arrays)
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("wb") as f:
            np.savez_compressed(f, **payload)

    @classmethod
    def load(cls, path: str | Path) -> CoupledForecaster:
        """Load a checkpoint written by :meth:`save`, or a legacy ``coupled4g``
        v6/v7/v8 checkpoint from the original lab stack."""
        with np.load(path, allow_pickle=False) as z:
            meta = cast(dict[str, Any], json.loads(str(z["metadata"])))
            tag = meta.get("format")
            version = meta.get("format_version")
            if tag == "echo.coupled" and version == 1:
                prefix = ("ens_", "cpl_", "rsp_")
            elif tag == "coupled4g" and version in (6, 7, 8):
                prefix = ("b_", "e_", "r_")
            else:
                raise ValueError("explicit migration required")
            m = cls(
                meta["config"]["capacity"],
                float(meta["budget"]),
                float(meta.get("lam", 0.0)),
                float(meta.get("fast_decay", 0.0)),
                float(meta.get("gate_alpha", 0.0)),
                bool(meta.get("adjust_labels", False)),
            )
            b = m.base
            base_keys = {name: base_checkpoint_key(name) for name in BASE_FIELDS}
            base_state = _rebuild_group(
                z, prefix[0], BASE_FIELDS, base_state_arrays(b.state), base_keys, EnsembleState
            )
            m.extra = _rebuild_group(
                z,
                prefix[1],
                STATE_FIELDS,
                state_arrays(m.extra),
                LEGACY_CHECKPOINT_KEYS if tag == "coupled4g" else CHECKPOINT_KEYS,
                CoupledState,
                legacy_squeeze=True,
            )
            # coupled4g before v8 carried no what-if head (or one with fewer lags): start it fresh.
            if tag != "coupled4g" or version >= 8:
                m.resp = _rebuild_group(
                    z,
                    prefix[2],
                    wi.STATE_FIELDS,
                    wi.state_arrays(m.resp),
                    RESP_LEGACY_KEYS,
                    wi.WhatIfState,
                )
            config = cast(dict[str, Any], meta["config"])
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
    legacy_squeeze: bool = False,
) -> StateT:
    """Rebuild one state structure from checkpoint arrays after validation."""
    rebuilt: dict[str, npt.NDArray[Any]] = {}
    for name in field_names:
        a = np.asarray(z[f"{prefix}{keys[name]}"]).copy()
        ref = references[name]
        if (
            legacy_squeeze
            and name in ("contexts", "weights", "precision")
            and a.shape != ref.shape
            and a.shape[-1] == 54
            and ref.shape[-1] < 54
        ):
            # legacy checkpoints preceded the capacity-following context width:
            # slots past capacity were always zero
            f = ref.shape[-1]
            a = a[..., :f] if name != "precision" else a[..., :f, :f]
        if a.shape != ref.shape or a.dtype != ref.dtype:
            raise ValueError(f"invalid tensor {name}")
        rebuilt[name] = a
    return build(**rebuilt)
