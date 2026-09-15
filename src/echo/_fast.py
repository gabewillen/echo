"""Optional numba fast path for ECHO (fused full-step kernels).

Design contract:

- Import-time optional: this module is importable without numba installed
  (`njit is None`); :func:`resolve` maps `"auto"` onto whichever backend exists.
- One njit call per minute per layer: the fused kernels mirror the numpy
  kernels in :mod:`echo.ensemble`, :mod:`echo.coupled` and :mod:`echo.response`
  operation for operation, and receive state as plain tuples of the canonical
  field order (see :data:`echo.ensemble.STATE_FIELDS` et al.), so mutations
  flow back through the very same array objects.
- Bit-parity discipline inside njit: no ``np.dot``/``@``/``np.matmul`` (BLAS
  reassociates under thread scheduling - the documented lab flake), explicit
  column-accumulated mat-vec and python-ordered scalar dots instead; no
  ``np.clip`` (manual clamps); medians match numpy's value-unique order
  statistics. Elementwise updates use the same association order as the numpy
  kernels. Scalar transcendental calls (``tanh``/``exp``) are library-level
  ulp-equivalent, verified within FP tolerance by the differential suite.
- Not covered by basedpyright strict (numba ships no stubs); behavior is
  pinned by :mod:`tests.test_backends` and ``scripts/equivalence_check.py``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:  # annotations only; runtime imports stay lazy to avoid cycles
    from echo.coupled import CoupledState
    from echo.ensemble import EnsembleState
    from echo.response import ResponseState

try:  # pragma: no cover - import path exercised in environments without numba
    from numba import njit
except ImportError:  # pragma: no cover
    njit = None

_PRECISION_CAP = 1e30
_DIAG_CAP = 1000.0
_LABEL_TRUST = 50
_FAST_HORIZON = 2  # horizon index (40 min at defaults) acting as the fast reference
_LAGS_CONST = np.array([5, 10, 15, 20, 30, 40, 60, 90, 120, 180, 240, 480], dtype=np.int64)
"""Numba-side constant twin of echo.response.LAGS (same values, same order)."""

# Type aliases reused for readability; numba specializes on runtime types.
F = np.float64


def available() -> bool:
    """Whether the numba backend can be used in this environment."""
    return njit is not None


def resolve(backend: str) -> str:
    """Resolve a requested backend name to what actually runs.

    ``auto`` picks numba when installed, else numpy. Requesting ``numba``
    without numba installed is an error (install ``echo[numba]``).
    """
    if backend == "auto":
        return "numba" if available() else "numpy"
    if backend not in ("numba", "numpy"):
        raise ValueError("backend must be one of 'auto', 'numba', 'numpy'")
    if backend == "numba" and not available():
        raise ValueError("numba backend requested but numba is not installed; install echo[numba]")
    return backend


if njit is not None:  # all kernels below compile lazily on first call
    # ---- shared numeric kernels (mirrors of echo._numeric) --------------

    @njit(cache=True)
    def _dot(w, x):  # sequential accumulation, python order
        total = 0.0
        for i in range(len(x)):
            total += w[i] * x[i]
        return total

    @njit(cache=True)
    def _matvec(P, x):  # column accumulation: px[a] ascends in b, like the numpy kernel
        f = x.shape[0]
        px = np.zeros(f)
        for b in range(f):
            xb = x[b]
            for a in range(f):
                px[a] += xb * P[a, b]
        return px

    @njit(cache=True)
    def _diag_cap(P):  # row-then-column scaling per ascending row, as in numpy
        f = P.shape[0]
        for i in range(f):
            if P[i, i] > _DIAG_CAP:
                ratio = np.sqrt(_DIAG_CAP / P[i, i])
                for b in range(f):
                    P[i, b] *= ratio
                for a in range(f):
                    P[a, i] *= ratio

    @njit(cache=True)
    def _rls_k(w, P, x, y, forget, error_clip):
        f = x.shape[0]
        px = _matvec(P, x)
        den = 1.0
        for a in range(f):
            den += x[a] * px[a]
        if den < 1e-12:
            den = 1e-12
        error = y - _dot(w, x)
        if error_clip == error_clip:  # NaN sentinel disables clipping
            if error > error_clip:
                error = error_clip
            elif error < -error_clip:
                error = -error_clip
        for a in range(f):
            w[a] += px[a] * (error / den)
        for a in range(f):
            for b in range(f):
                offdiag = px[a] * px[b] / den
                v = (P[a, b] - offdiag) / forget
                if v > _PRECISION_CAP:
                    v = _PRECISION_CAP
                elif v < -_PRECISION_CAP:
                    v = -_PRECISION_CAP
                P[a, b] = v
        _diag_cap(P)

    @njit(cache=True)
    def _nlms(w, x, y, lr):
        f = x.shape[0]
        error = y - _dot(w, x)
        if error > 20.0:
            error = 20.0
        elif error < -20.0:
            error = -20.0
        den = 1.0 + _dot(x, x)
        num = lr * error
        for q in range(f):
            w[q] += (num * x[q]) / den

    # ---- ring readers / seasonal helpers (mirrors of echo.ensemble) -----

    @njit(cache=True)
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

    @njit(cache=True)
    def _day_weights(history, stamps, scale, t):
        dist = np.full(6, np.nan)
        span = stamps.shape[0]
        for k in range(6):
            b = t - (k + 1) * 1440
            if b < 0 or stamps[b % span] != b:
                continue
            total = 0.0
            n = 0
            for c in range(scale.shape[0]):
                xn = _hv(history, stamps, t, c, np.nan)
                xb = _hv(history, stamps, b, c, np.nan)
                if not (np.isfinite(xn) and np.isfinite(xb)):
                    continue
                d = abs(xn - xb) / scale[c]
                if d > 4.0:
                    d = 4.0
                total += d
                n += 1
                for lag in (60, 120, 240, 480):
                    pn = _hv(history, stamps, t - lag, c, xn)
                    pb = _hv(history, stamps, b - lag, c, xb)
                    d2 = abs((xn - pn) - (xb - pb)) / scale[c]
                    if d2 > 4.0:
                        d2 = 4.0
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

    @njit(cache=True)
    def _analog(history, stamps, t, j, horizon, anchor, weights):
        num = 0.0
        den = 0.0
        best_v = 0.0
        best_w = -1.0
        for k in range(6):
            w = weights[k]
            if w <= 0.0:
                continue
            b = t - (k + 1) * 1440
            u = _hv(history, stamps, b, j, np.nan)
            v = _hv(history, stamps, b + horizon, j, np.nan)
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

    @njit(cache=True)
    def _seasons(history, stamps, t, j, horizon, anchor):
        vals = np.empty(7)
        bases = np.empty(7)
        n = 0
        for days in range(1, 8):
            k = t + horizon - days * 1440
            b = t - days * 1440
            v = _hv(history, stamps, k, j, np.nan)
            u = _hv(history, stamps, b, j, np.nan)
            if np.isfinite(v) and np.isfinite(u):
                vals[n] = v
                bases[n] = u
                n += 1
        day = _hv(history, stamps, t + horizon - 1440, j, anchor)
        base = _hv(history, stamps, t - 1440, j, anchor)
        median = anchor
        mbase = anchor
        if n > 0:
            median = np.median(vals[:n].copy())
            mbase = np.median(bases[:n].copy())
        return day, median, anchor + day - base, anchor + median - mbase, base, mbase, n / 7.0

    @njit(cache=True)
    def _context(
        history, ages, stamps, t, j, width, stride, first, scale, horizon, fourier, day_w, day_conf
    ):
        anchor = _hv(history, stamps, t, j, np.nan)
        nx = np.zeros(width + 1)
        dx = np.zeros(2 * width + 2)
        ex = np.zeros(24)
        sx = np.zeros(15)
        if not np.isfinite(anchor):
            return nx, dx, ex, sx, 0.0, 0.0, False
        win = np.empty(width)
        for q in range(width):
            past = _hv(history, stamps, t - (width - 1 - q) * stride, j, anchor)
            win[q] = (past - first) / scale
        for q in range(width):  # bounded encoding, a disclosed numerical guard
            if win[q] > 30.0:
                win[q] = 30.0
            elif win[q] < -30.0:
                win[q] = -30.0
        anchored_mean = (anchor - first) / scale
        total = 0.0
        for q in range(width):
            total += win[q]
        mean = total / width
        for q in range(width):
            nx[q] = win[q] - anchored_mean
        nx[width] = 1.0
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
        day, med, dc, mc, _base, mbase, _support = _seasons(history, stamps, t, j, horizon, anchor)
        sx[0] = 1.0
        lags = (10, 40, 120, 480, 1440)
        for q in range(5):
            sx[1 + q] = (anchor - _hv(history, stamps, t - lags[q], j, anchor)) / scale
        sx[6] = (day - anchor) / scale
        sx[7] = (med - anchor) / scale
        sx[8] = (dc - anchor) / scale
        sx[9] = (mc - anchor) / scale
        sx[10] = (anchor - mbase) / scale
        age = ages[t % stamps.shape[0], j]
        sx[11] = min(1.0, max(0.0, age) / 480.0)
        if not np.isfinite(age):
            sx[11] = 1.0
        analog_change, analog_best = _analog(history, stamps, t, j, horizon, anchor, day_w)
        sx[12] = analog_change / scale
        sx[13] = analog_best / scale
        sx[14] = day_conf
        for q in range(1, 15):
            if sx[q] > 30.0:
                sx[q] = 30.0
            elif sx[q] < -30.0:
                sx[q] = -30.0
        return nx, dx, ex, sx, anchor, first + scale * mean, True

    # ---- fused ensemble step (mirror of echo.ensemble.step) --------------

    @njit(cache=True)
    def _ensemble_fused(
        s_tuple,
        raw,
        t,
        binary,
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
        ) = s_tuple
        d = last.shape[0]
        h_count = hs.shape[0]
        issued_span = issued.shape[0]
        accepted = np.zeros(d, np.bool_)
        for j in range(d):
            v = raw[j]
            if not np.isfinite(v):
                continue
            packet_buffer[j, packets[j] % 9] = v
            packets[j] += 1
            n = min(9, packets[j])
            vals = packet_buffer[j, :n].copy()
            med = np.median(vals)
            mad = np.median(np.abs(vals - med))
            limit = max(20.0 * 1.4826 * mad, 4.0 * abs(med), 1e-9)
            if gate and not binary[j] and n >= 5 and abs(v - med) > limit:
                rejections[j] += 1
                continue
            accepted[j] = True
            if not np.isfinite(last[j]):
                first[j] = v
                scale[j] = max(0.05 * abs(v), 0.1)
        for h in range(h_count):
            origin = t - hs[h]
            if origin < 0:
                continue
            dwo, cfo = _day_weights(history, stamps, scale, origin)
            for j in range(d):
                if not accepted[j]:
                    continue
                nx, dx, ex, sx, anchor, mean, valid = _context(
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
                )
                if not valid:
                    continue
                actual = raw[j] - adj[h, j]
                reference = risk_time[h, j]
                decay = fast_decay if (fast_decay > 0.0 and h == 2) else risk_decay
                alpha = 1.0 - np.exp(-max(1.0, t - reference) / decay)
                issued_row = issued[origin % issued_span, h, j]
                for k in range(11):
                    p = issued_row[k]
                    if not np.isfinite(p):
                        p = anchor
                    loss = abs(actual - p)
                    if risk_count[h, j] == 0:
                        risk[h, j, k] = loss
                    else:
                        risk[h, j, k] += (loss - risk[h, j, k]) * alpha
                risk_count[h, j] += 1
                risk_time[h, j] = t
                _nlms(n_weights[h, j], nx, (actual - anchor) / scale[j], lr)
                _nlms(d_weights[h, j], dx, (actual - first[j]) / scale[j], lr)
                _rls_k(
                    e_weights[h, j], e_inverse[h, j], ex, (actual - mean) / scale[j], 1.0, np.nan
                )
                _rls_k(
                    a_weights[h, j],
                    a_inverse[h, j],
                    sx,
                    (actual - anchor) / scale[j],
                    np.exp(-np.log(2.0) / half_life),
                    20.0,
                )
                _rls_k(
                    c_weights[h, j],
                    c_inverse[h, j],
                    sx,
                    (actual - anchor) / scale[j],
                    1.0,
                    20.0,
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
        slot = t % stamps.shape[0]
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
        dwt, cft = _day_weights(history, stamps, scale, t)
        for j in range(d):
            if not np.isfinite(last[j]):
                continue
            anchor = last[j]
            span_lim = high[j] - low[j]
            if scale[j] > span_lim:
                span_lim = scale[j]
            for h in range(h_count):
                nx, dx, ex, sx, _anc, mean, _valid = _context(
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
                )
                day, med, dc, mc, _b, _mb, _sp = _seasons(history, stamps, t, j, hs[h], anchor)
                pred = np.empty(11)
                pred[0] = anchor
                pred[1] = day
                pred[2] = med
                pred[3] = anchor + scale[j] * _dot(n_weights[h, j], nx)
                pred[4] = first[j] + scale[j] * _dot(d_weights[h, j], dx)
                pred[5] = mean + scale[j] * _dot(e_weights[h, j], ex)
                pred[6] = anchor + scale[j] * _dot(a_weights[h, j], sx)
                pred[7] = anchor + scale[j] * _dot(c_weights[h, j], sx)
                pred[8] = dc
                pred[9] = mc
                pred[10] = anchor + scale[j] * sx[12]
                for k in range(11):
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
                    current[k, h, j] = pred[k]
                    issued[t % issued_span, h, j, k] = pred[k]
                estimate = anchor
                if risk_count[h, j] > 0:
                    profile = risk[h, j].copy()
                    if lam > 0.0 and h > 2 and risk_count[2, j] > 0:
                        b_hot = np.min(risk[h, j])
                        if b_hot < 1e-12:
                            b_hot = 1e-12
                        b_fast = np.min(risk[2, j])
                        if b_fast < 1e-12:
                            b_fast = 1e-12
                        for k in range(11):
                            profile[k] = b_hot * (
                                (1.0 - lam) * risk[h, j, k] / b_hot + lam * risk[2, j, k] / b_fast
                            )
                    best = np.min(profile)
                    temperature = max(0.10 * best, 0.001 * scale[j], 1e-10)
                    num = 0.0
                    den = 0.0
                    for k in range(11):
                        w = np.exp(max(-50.0, -(profile[k] - best) / temperature))
                        num += w * pred[k]
                        den += w
                    estimate = num / den
                current[11, h, j] = estimate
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
    ) -> npt.NDArray[np.float32]:
        """Numba twin of :func:`echo.ensemble.step` (same signature, same order)."""
        from echo.ensemble import state_arrays

        return _ensemble_fused(
            tuple(state_arrays(s).values()),
            raw,
            t,
            binary,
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
        )

    # ---- response head (mirror of echo.response) --------------------------

    @njit(cache=True)
    def _rp_features(history, stamps, scale, binary, t, x, j, phi):
        d = scale.shape[0]
        y0 = _hv(history, stamps, t, j, np.nan)
        slopes = np.zeros(3)
        for m in range(3):
            window = (3, 10, 30)[m]
            yb = _hv(history, stamps, t - window, j, np.nan)
            if np.isfinite(y0) and np.isfinite(yb):
                v = (y0 - yb) / scale[j]
                if v > 30.0:
                    v = 30.0
                elif v < -30.0:
                    v = -30.0
                slopes[m] = v
        phi[0] = 1.0
        for m in range(3):
            phi[1 + m] = slopes[m]
        offset = 1 + 3
        for i in range(d):
            xi = x[i] if binary[i] else 0.0
            phi[offset + i] = xi
            for m in range(3):
                phi[offset + (1 + m) * d + i] = xi * slopes[m]

    @njit(cache=True)
    def _rp_step(resp_tuple, history, ages, stamps, last, scale, binary, t, lags, forget):
        weights, precision, counts, held_levels, switched, rstamp = resp_tuple
        d = last.shape[0]
        ring = rstamp.shape[0]
        slot = t % ring
        prior_slot = (t - 1) % ring
        sw = False
        for i in range(d):
            if binary[i]:
                level = last[i]
                if not np.isfinite(level):
                    level = 0.0
            else:
                level = 0.0
            prior = held_levels[prior_slot, i] if (t > 0 and rstamp[prior_slot] == t - 1) else 0.0
            held_levels[slot, i] = prior + level
            if binary[i] and t > 0 and rstamp[prior_slot] == t - 1:
                u0 = _hv(history, stamps, t - 1, i, np.nan)
                if np.isfinite(u0) and np.isfinite(last[i]) and last[i] != u0:
                    sw = True
        switched[slot] = sw
        rstamp[slot] = t
        f_count = (1 + 3) * (1 + d)
        phi = np.zeros(f_count)
        x = np.zeros(d)
        for lag in range(lags.shape[0]):
            k = lags[lag]
            switch_minute = t - k + 1
            if switch_minute < 1:
                continue
            switch_slot = switch_minute % ring
            if rstamp[switch_slot] != switch_minute or not switched[switch_slot]:
                continue
            pre_slot = (switch_minute - 1) % ring
            if rstamp[pre_slot] != switch_minute - 1:
                continue
            for i in range(d):
                x[i] = 0.0
                if not binary[i]:
                    continue
                u0 = _hv(history, stamps, switch_minute - 1, i, np.nan)
                if not np.isfinite(u0):
                    continue
                x[i] = (held_levels[slot, i] - held_levels[pre_slot, i]) / k - u0
            for j in range(d):
                if binary[j]:
                    continue
                if ages[t % stamps.shape[0], j] != 0:
                    continue  # only actual reports are labels
                y0 = _hv(history, stamps, switch_minute - 1, j, np.nan)
                y1 = last[j]
                if not (np.isfinite(y0) and np.isfinite(y1)):
                    continue
                _rp_features(history, stamps, scale, binary, switch_minute - 1, x, j, phi)
                label = (y1 - y0) / scale[j]
                if label > 30.0:
                    label = 30.0
                elif label < -30.0:
                    label = -30.0
                _rls_k(weights[j, lag], precision[j, lag], phi, label, forget, 20.0)
                counts[j, lag] += 1

    @njit(cache=True)
    def _rp_realized_x(held_levels, ring_stamps, history, stamps, binary, t0, t, cur, x):
        ring = ring_stamps.shape[0]
        span = t - t0
        if span < 1 or t0 < 0:
            return False
        slot0 = t0 % ring
        slot1 = (t - 1) % ring
        if ring_stamps[slot0] != t0:
            return False
        if span > 1 and ring_stamps[slot1] != t - 1:
            return False
        for i in range(x.shape[0]):
            x[i] = 0.0
            if not binary[i]:
                continue
            u0 = _hv(history, stamps, t0, i, np.nan)
            if not np.isfinite(u0):
                continue
            c = cur[i] if np.isfinite(cur[i]) else u0
            prior = held_levels[slot1, i] if span > 1 else held_levels[slot0, i]
            x[i] = ((prior - held_levels[slot0, i]) + c) / span - u0
        return True

    @njit(cache=True)
    def _rp_effect(history, stamps, scale, binary, t0, x, j, w_row, phi):
        _rp_features(history, stamps, scale, binary, t0, x, j, phi)
        value = 0.0
        for q in range(1 + 3, phi.shape[0]):
            value += w_row[q] * phi[q]
        v = scale[j] * value
        if v > 30.0:
            v = 30.0
        elif v < -30.0:
            v = -30.0
        return v

    @njit(cache=True)
    def _rp_adjust(resp_tuple, history, stamps, scale, binary, horizons, horizon_lags, t, cur, adj):
        weights, precision, counts, held_levels, switched, rstamp = resp_tuple
        d = scale.shape[0]
        phi = np.zeros((1 + 3) * (1 + d))
        x = np.zeros(d)
        for h in range(horizons.shape[0]):
            t0 = t - horizons[h]
            for j in range(d):
                adj[h, j] = 0.0
            if not _rp_realized_x(held_levels, rstamp, history, stamps, binary, t0, t, cur, x):
                continue
            lag = horizon_lags[h]
            for j in range(d):
                if binary[j]:
                    continue
                if counts[j, lag] < _LABEL_TRUST:
                    continue
                adj[h, j] = _rp_effect(
                    history, stamps, scale, binary, t0, x, j, weights[j, lag], phi
                )

    # ---- coupled layer (mirror of echo.coupled kernels) --------------------

    @njit(cache=True)
    def _admit(cpl_tuple, raw, binary):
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
        ) = cpl_tuple
        out = np.full(raw.shape[0], np.nan)
        for j in range(raw.shape[0]):
            v = raw[j]
            if not np.isfinite(v):
                continue
            if binary[j]:
                if v == 0.0 or v == 1.0:
                    out[j] = v
                else:
                    clipped[j] += 1
                continue
            raw_count[j] += 1
            if seed_count[j] < 21:
                seed_buffer[j, seed_count[j]] = v
                seed_count[j] += 1
                if seed_count[j] < 21:
                    quarantined[j] += 1
                    continue
                med = np.median(seed_buffer[j])
                mad = np.median(np.abs(seed_buffer[j] - med))
                reference_scale[j] = max(0.05 * abs(med), 0.1)
                radius = max(6.0 * mad, 1e-6 * max(1.0, abs(med)))
                for k in range(21):
                    if abs(seed_buffer[j, k] - med) <= radius:
                        trusted_buffer[j, trusted_count[j] % 63] = seed_buffer[j, k]
                        trusted_count[j] += 1
                for q in range(7):
                    buffer_[j, q] = med
                out[j] = med
                continue
            n = min(63, trusted_count[j])
            window = trusted_buffer[j, :n].copy()
            loc = np.median(window)
            mad = np.median(np.abs(window - loc))
            radius = max(12.0 * mad, 4.0 * reference_scale[j], 1e-9)
            if abs(v - loc) > radius:
                rejected_extreme[j] += 1
                clipped[j] += 1
                continue
            buffer_[j, trusted_count[j] % 7] = v
            med = np.median(buffer_[j])
            mad = np.median(np.abs(buffer_[j] - med))
            radius = 6.0 * mad + 1e-6 * max(1.0, abs(med))
            admitted = max(med - radius, min(med + radius, v))
            if admitted != v:
                clipped[j] += 1
            trusted_buffer[j, trusted_count[j] % 63] = v
            trusted_count[j] += 1
            out[j] = admitted
        return out

    @njit(cache=True)
    def _pool(t, base_tuple, binary):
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
            _pb,
            _pkts,
            _rej,
            _n,
            _d_w,
            _e_w,
            _e_p,
            _a_w,
            _a_p,
            _c_w,
            _c_p,
            _issued,
            _risk,
            _rc,
            _rt,
            _cur,
            _labels,
        ) = base_tuple
        d = last.shape[0]
        lags = (10, 20, 40, 120, 240, 480)
        high_f = np.zeros(7)
        low_f = np.zeros(7)
        for j in range(d):
            if not np.isfinite(last[j]):
                continue
            x = np.zeros(7)
            x[0] = np.tanh((last[j] - first[j]) / scale[j])
            for k in range(6):
                at = t - lags[k]
                v = last[j]
                at_ring = at % stamps.shape[0]
                if at >= 0 and stamps[at_ring] == at and np.isfinite(history[at_ring, j]):
                    v = history[at_ring, j]
                x[k + 1] = np.tanh((last[j] - v) / scale[j])
            for k in range(7):
                if x[k] > high_f[k]:
                    high_f[k] = x[k]
                if x[k] < low_f[k]:
                    low_f[k] = x[k]
        ans = np.zeros(22 + d)
        ans[:7] = high_f
        ans[7:14] = low_f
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
                at_ring = at % stamps.shape[0]
                v = last[j]
                if at >= 0 and stamps[at_ring] == at and np.isfinite(history[at_ring, j]):
                    v = history[at_ring, j]
                bact += abs(last[j] - v)
            else:
                nr += 1
                level = np.tanh((last[j] - first[j]) / scale[j])
                if level > lhi:
                    lhi = level
                if level < llo:
                    llo = level
                lsum += level
                at = t - 1440
                at_ring = at % stamps.shape[0]
                v = last[j]
                if at >= 0 and stamps[at_ring] == at and np.isfinite(history[at_ring, j]):
                    v = history[at_ring, j]
                deviation = np.tanh((last[j] - v) / scale[j])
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
                ans[22 + j] = np.tanh((last[j] - first[j]) / scale[j])
        return ans

    @njit(cache=True)
    def _update(w, P, x, y, forget):
        _rls_k(w, P, x, y, forget, 1.0)
        level = 0.0
        for a in range(w.shape[0]):
            av = w[a]
            if av < 0.0:
                av = -av
            level += av
        if level > 6.0:
            for a in range(w.shape[0]):
                w[a] *= 6.0 / level

    @njit(cache=True)
    def _coupled_fused(
        base_tuple,
        cpl_tuple,
        resp_tuple,
        raw,
        t,
        binary,
        hs,
        width,
        stride,
        lr,
        half,
        decay,
        fourier,
        budget,
        horizon_lags,
        resp_forget,
        lam,
        fast_decay,
        gate_alpha,
        adjust_labels,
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
        ) = cpl_tuple
        safe = _admit(cpl_tuple, raw, binary)
        adj = np.zeros((hs.shape[0], raw.shape[0]))
        if adjust_labels:
            _rp_adjust(
                resp_tuple,
                base_tuple[0],
                base_tuple[2],
                base_tuple[6],
                binary,
                hs,
                horizon_lags,
                t,
                safe,
                adj,
            )
        for h in range(hs.shape[0]):
            origin = t - hs[h]
            ring = origin % stamps.shape[0]
            if origin < 0 or stamps[ring] != origin:
                continue
            for j in range(raw.shape[0]):
                base_value = bases[ring, h, j]
                bound = bounds[ring, j]
                if not np.isfinite(safe[j]) or not np.isfinite(base_value) or bound <= 0:
                    continue
                y = safe[j] - adj[h, j]
                if h == _FAST_HORIZON and gate_alpha > 0.0:
                    predicted = issued[ring, _FAST_HORIZON, j]
                    anchor_then = anchor_ring[ring, j]
                    if (
                        np.isfinite(predicted)
                        and np.isfinite(anchor_then)
                        and abs(predicted - anchor_then) > 1e-6
                    ):
                        ratio = abs(y - anchor_then) / abs(predicted - anchor_then)
                        if ratio > 2.0:
                            ratio = 2.0
                        move_ratio[j] += gate_alpha * (ratio - move_ratio[j])
                alpha = 1.0 - np.exp(-max(1.0, t - clock[h, j]) / decay)
                v0 = abs(y - base_value)
                v1 = abs(y - issued[ring, h, j])
                if counts[h, j] == 0:
                    risk[h, j, 0] = v0
                    risk[h, j, 1] = v1
                else:
                    risk[h, j, 0] += alpha * (v0 - risk[h, j, 0])
                    risk[h, j, 1] += alpha * (v1 - risk[h, j, 1])
                counts[h, j] += 1
                clock[h, j] = t
                _update(
                    weights[h, j],
                    precision[h, j],
                    contexts[ring],
                    (y - base_value) / bound,
                    np.exp(-np.log(2.0) / half),
                )
                labels[h, j] += 1
        _ensemble_fused(
            base_tuple,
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
            adj,
            lam,
            fast_decay,
        )
        x = _pool(t, base_tuple, binary)
        ring = t % stamps.shape[0]
        for q in range(x.shape[0]):
            contexts[ring, q] = x[q]
        stamps[ring] = t
        anchor_cur = current
        for h in range(anchor_cur.shape[1]):
            for j in range(anchor_cur.shape[2]):
                anchor_cur[0, h, j] = np.nan
                anchor_cur[1, h, j] = np.nan
        for j in range(raw.shape[0]):
            anchor_ring[ring, j] = base_tuple[3][j]
        for j in range(raw.shape[0]):
            bound = budget * base_tuple[6][j]
            bounds[ring, j] = bound
            for h in range(hs.shape[0]):
                candidate = base_tuple[24][11, h, j]
                bases[ring, h, j] = candidate
                if not np.isfinite(candidate):
                    continue
                capped = _dot(weights[h, j], x)
                if capped > 1.0:
                    capped = 1.0
                elif capped < -1.0:
                    capped = -1.0
                coupled_prediction = candidate + bound * capped
                if binary[j]:
                    if coupled_prediction > 1.0:
                        coupled_prediction = 1.0
                    elif coupled_prediction < 0.0:
                        coupled_prediction = 0.0
                issued[ring, h, j] = coupled_prediction
                blend = 0.0
                if counts[h, j] > 0:
                    temp = max(0.1 * risk[h, j, 0], 0.001 * base_tuple[6][j], 1e-9)
                    v = (risk[h, j, 0] - risk[h, j, 1]) / temp
                    if v > 30.0:
                        v = 30.0
                    elif v < -30.0:
                        v = -30.0
                    blend = 1.0 / (1.0 + np.exp(-v))
                current[0, h, j] = candidate
                current[1, h, j] = candidate + blend * (coupled_prediction - candidate)
                if gate_alpha > 0.0 and h >= 3 and np.isfinite(base_tuple[3][j]):
                    g = move_ratio[j]
                    if g > 1.0:
                        g = 1.0
                    current[1, h, j] = base_tuple[3][j] + g * (current[1, h, j] - base_tuple[3][j])
        _rp_step(
            resp_tuple,
            base_tuple[0],
            base_tuple[1],
            base_tuple[2],
            base_tuple[3],
            base_tuple[6],
            binary,
            t,
            _LAGS_CONST,
            resp_forget,
        )
        return current

    @njit(cache=True)
    def _issue_from(base_tuple, resp_tuple, binary, hs, t, hold, current, out, force_response):
        weights = resp_tuple[0]
        d = binary.shape[0]
        phi = np.zeros((1 + 3) * (1 + d))
        x = np.zeros(d)
        last = base_tuple[3]
        scale = base_tuple[6]
        moved = force_response
        for i in range(d):
            if binary[i] and np.isfinite(hold[i]) and np.isfinite(last[i]) and hold[i] != last[i]:
                x[i] = hold[i] - last[i]
                moved = True
        for j in range(d):
            for lag in range(12):
                out[j, lag] = np.nan
            if binary[j] or not np.isfinite(last[j]):
                continue
            if moved:
                _rp_features(base_tuple[0], base_tuple[2], scale, binary, t, x, j, phi)
                for lag in range(12):
                    vdot = _dot(weights[j, lag], phi)
                    if vdot > 30.0:
                        vdot = 30.0
                    elif vdot < -30.0:
                        vdot = -30.0
                    out[j, lag] = last[j] + scale[j] * vdot
                continue
            for lag in range(12):
                k = _LAGS_CONST[lag]
                dynamic = last[j]
                if k >= hs[-1]:
                    dynamic = current[1, hs.shape[0] - 1, j]
                else:
                    lo = 0.0
                    value_lo = last[j]
                    for h in range(hs.shape[0]):
                        if k <= hs[h]:
                            dynamic = value_lo + (current[1, h, j] - value_lo) * (k - lo) / (
                                hs[h] - lo
                            )
                            break
                        lo = float(hs[h])
                        value_lo = current[1, h, j]
                if np.isfinite(dynamic):
                    out[j, lag] = dynamic
                else:
                    out[j, lag] = last[j]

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
        resp: ResponseState,
        horizon_lags: npt.NDArray[np.int64],
        resp_forget: float,
        lam: float = 0.0,
        fast_decay: float = 0.0,
        gate_alpha: float = 0.0,
        adjust_labels: bool = False,
    ) -> npt.NDArray[np.float64]:
        from echo import response as rp
        from echo.coupled import state_arrays as coupled_arrays
        from echo.ensemble import state_arrays as base_arrays

        return _coupled_fused(
            tuple(base_arrays(base).values()),
            tuple(coupled_arrays(state).values()),
            tuple(rp.state_arrays(resp).values()),
            raw,
            t,
            binary,
            hs,
            width,
            stride,
            lr,
            half,
            decay,
            fourier,
            budget,
            horizon_lags,
            resp_forget,
            lam,
            fast_decay,
            gate_alpha,
            adjust_labels,
        )

    def issue_from(
        base: EnsembleState,
        binary: npt.NDArray[np.bool_],
        hs: npt.NDArray[np.int64],
        resp: ResponseState,
        t: int,
        hold: npt.NDArray[np.float64],
        current: npt.NDArray[np.float64],
        out: npt.NDArray[np.float64],
        force_response: bool = False,
    ) -> None:
        from echo import response as rp
        from echo.ensemble import state_arrays as base_arrays

        return _issue_from(
            tuple(base_arrays(base).values()),
            tuple(rp.state_arrays(resp).values()),
            binary,
            hs,
            t,
            hold,
            current,
            out,
            force_response,
        )

else:  # pragma: no cover - exercised only when numba is absent

    def _unavailable(*args, **kwargs):  # pragma: no cover
        raise ValueError("numba is not installed; install echo[numba] to use this backend")

    ensemble_step = _unavailable  # type: ignore[assignment]
    coupled_step = _unavailable  # type: ignore[assignment]
    issue_from = _unavailable  # type: ignore[assignment]
