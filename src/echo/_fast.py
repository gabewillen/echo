"""Optional numba fast path for ECHO (fused full-step kernels).

Design contract:

- Import-time optional: this module is importable without numba installed
  (`njit is None`); :func:`resolve` maps `"auto"` onto whichever backend exists.
- One njit call per minute per layer: the fused kernels mirror the numpy
  kernels in :mod:`echo.ensemble`, :mod:`echo.coupled` and :mod:`echo.whatif`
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

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:  # annotations only; runtime imports stay lazy to avoid cycles
    from echo.coupled import CoupledState
    from echo.ensemble import EnsembleState
    from echo.fusion import FusionState
    from echo.whatif import WhatIfState

try:  # pragma: no cover - import path exercised in environments without numba
    from numba import njit
except ImportError:  # pragma: no cover
    njit = None

_PRECISION_CAP = 1e30
_DIAG_CAP = 1000.0
_LABEL_TRUST = 50
_FAST_HORIZON = 2  # horizon index (40 min at defaults) acting as the fast reference
_AR_HALF_LIFE = 2880.0
_INPUT_OFFSET = 10  # 1 + NS(3) + NCTX(6)
_LAGS_CONST = np.array([5, 10, 15, 20, 30, 40, 60, 90, 120, 180, 240, 480], dtype=np.int64)
"""Numba-side constant twin of echo.whatif.LAGS (same values, same order)."""
_SHRINK_GRID = np.array([0.0, 0.25, 0.5, 0.75, 1.0, 1.15], dtype=np.float64)
"""Numba-side constant twin of echo.coupled._SHRINK_GRID."""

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
    def _dot(w, x):  # sequential accumulation, python order, exact-zero skip
        total = 0.0
        for i in range(len(x)):
            xi = x[i]
            if xi != 0.0:
                total += w[i] * xi
        return total

    @njit(cache=True)
    def _matvec(P, x):  # column accumulation: px[a] ascends in b, skipping exact zeros
        f = x.shape[0]
        px = np.zeros(f)
        for b in range(f):
            xb = x[b]
            if xb != 0.0:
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
            xa = x[a]
            if xa != 0.0:
                den += xa * px[a]
        if den < 1e-12:
            den = 1e-12
        error = y - _dot(w, x)
        if error_clip == error_clip:  # NaN sentinel disables clipping
            if error > error_clip:
                error = error_clip
            elif error < -error_clip:
                error = -error_clip
        step_scale = error / den
        for a in range(f):
            w[a] += px[a] * step_scale
        for a in range(f):
            pa = px[a]
            if pa == 0.0:
                if forget != 1.0:
                    for b in range(f):
                        P[a, b] = P[a, b] / forget
            else:
                for b in range(f):
                    P[a, b] = (P[a, b] - pa * px[b] / den) / forget
        _diag_cap(P)
        for a in range(f):
            for b in range(f):
                v = P[a, b]
                if v > _PRECISION_CAP:
                    P[a, b] = _PRECISION_CAP
                elif v < -_PRECISION_CAP:
                    P[a, b] = -_PRECISION_CAP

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
    def _eff_stride(period, width, base_stride):
        if period == 1440:
            return base_stride
        s = (period + width // 2) // width
        return s if s >= 1 else 1

    @njit(cache=True)
    def _scale_decay(period, base_val, floor_val):
        if period == 1440:
            return base_val
        v = base_val * (period / 1440.0)
        return v if v >= floor_val else floor_val

    @njit(cache=True)
    def _day_weights(history, stamps, scale, binary, t, period):
        has_real = False
        for c in range(scale.shape[0]):
            if not binary[c]:
                has_real = True
                break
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
            for c in range(scale.shape[0]):
                if has_real and binary[c]:
                    continue
                xn = _hv(history, stamps, t, c, np.nan)
                xb = _hv(history, stamps, b, c, np.nan)
                if not (np.isfinite(xn) and np.isfinite(xb)):
                    continue
                d = abs(xn - xb) / scale[c]
                if d > 4.0:
                    d = 4.0
                total += d
                n += 1
                for lag in shape_lags:
                    pn = _hv(history, stamps, t - lag, c, xn)
                    pb = _hv(history, stamps, b - lag, c, xb)
                    d2 = abs((xn - pn) - (xb - pb)) / scale[c]
                    if d2 > 4.0:
                        d2 = 4.0
                    total += d2
                    n += 1
            if n == 0 and has_real:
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
                    for lag in shape_lags:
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

    @njit(cache=True)
    def _seasons(history, stamps, t, j, horizon, anchor, period):
        rem = horizon % period
        vals = np.empty(7)
        bases = np.empty(7)
        n = 0
        for days in range(1, 8):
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
            median = np.median(vals[:n].copy())
            mbase = np.median(bases[:n].copy())
        return day, median, anchor + day - base, anchor + median - mbase, base, mbase, n / 7.0

    @njit(cache=True)
    def _ar_features(history, stamps, t, j, scale, anchor):
        ax = np.zeros(9)
        ax[0] = 1.0
        lags = (1, 2, 3, 5, 10, 20, 40, 60)
        for q in range(8):
            v = (anchor - _hv(history, stamps, t - lags[q], j, anchor)) / scale
            if v > 30.0:
                v = 30.0
            elif v < -30.0:
                v = -30.0
            ax[1 + q] = v
        return ax

    @njit(cache=True)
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
        ax = np.zeros(9)
        dx = np.zeros(2 * width + 2)
        ex = np.zeros(24)
        sx = np.zeros(18)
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
        for q in range(1, 18):
            if sx[q] > 30.0:
                sx[q] = 30.0
            elif sx[q] < -30.0:
                sx[q] = -30.0
        return ax, dx, ex, sx, anchor, first + scale * mean, True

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
        ) = s_tuple
        d = last.shape[0]
        h_count = hs.shape[0]
        span = stamps.shape[0]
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
            dw_p_o = -1
            dwo = np.zeros(6)
            cfo = 0.0
            max_stale = max(float(hs[h]), 180.0)
            for j in range(d):
                if not accepted[j]:
                    continue
                orig_age = ages[origin % span, j]
                if not np.isfinite(orig_age) or orig_age > max_stale:
                    continue
                pj = period[j]
                if pj != dw_p_o:
                    dwo, cfo = _day_weights(history, stamps, scale, binary, origin, pj)
                    dw_p_o = pj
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
                base_decay = fast_decay if (fast_decay > 0.0 and h == 2) else risk_decay
                decay = _scale_decay(pj, base_decay, 24.0)
                if 4.0 * h_val > decay:
                    decay = 4.0 * h_val
                dt_risk = max(1.0, t - reference)
                max_dt = 0.1 * decay
                if dt_risk > max_dt:
                    dt_risk = max_dt
                alpha = 1.0 - np.exp(-dt_risk / decay)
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
                ar_hl = _scale_decay(pj, _AR_HALF_LIFE, 96.0)
                if 8.0 * h_val > ar_hl:
                    ar_hl = 8.0 * h_val
                hl = _scale_decay(pj, half_life, 480.0)
                if 16.0 * h_val > hl:
                    hl = 16.0 * h_val
                forget_ar_j = np.exp(-np.log(2.0) / ar_hl)
                forget_half_j = np.exp(-np.log(2.0) / hl)
                _rls_k(
                    n_weights[h, j],
                    n_inverse[h, j],
                    ax,
                    (actual - anchor) / scale[j],
                    forget_ar_j,
                    20.0,
                )
                _nlms(d_weights[h, j], dx, (actual - first[j]) / scale[j], lr)
                _rls_k(
                    e_weights[h, j], e_inverse[h, j], ex, (actual - mean) / scale[j], 1.0, np.nan
                )
                _rls_k(
                    a_weights[h, j],
                    a_inverse[h, j],
                    sx,
                    (actual - anchor) / scale[j],
                    forget_half_j,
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
        dwt = np.zeros(6)
        cft = 0.0
        for j in range(d):
            if not np.isfinite(last[j]):
                continue
            pj = period[j]
            if pj != dw_p_t:
                dwt, cft = _day_weights(history, stamps, scale, binary, t, pj)
                dw_p_t = pj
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
                pred = np.empty(11)
                pred[0] = anchor
                pred[1] = day
                pred[2] = med
                pred[3] = anchor + scale[j] * _dot(n_weights[h, j], ax)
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

    # ---- response head (mirror of echo.whatif) --------------------------

    @njit(cache=True)
    def _rp_med7_change(history, stamps, t, j, lag_k, scale_j, period):
        rem = lag_k % period
        if rem == 0:
            return 0.0
        vals = np.empty(7)
        n = 0
        for days in range(1, 8):
            u = _hv(history, stamps, t - days * period, j, np.nan)
            v = _hv(history, stamps, t - days * period + rem, j, np.nan)
            if np.isfinite(u) and np.isfinite(v):
                vals[n] = (v - u) / scale_j
                n += 1
        if n == 0:
            return 0.0
        m = np.median(vals[:n].copy())
        if m > 30.0:
            m = 30.0
        elif m < -30.0:
            m = -30.0
        return m

    @njit(cache=True)
    def _rp_features(history, stamps, first, scale, binary, t, lag_k, x, j, phi, period):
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

        # Causal diurnal baseline and target relative level
        rem = lag_k % period
        dc = 0.0
        if rem > 0:
            yb_d = _hv(history, stamps, t - period, j, np.nan)
            yv_d = _hv(history, stamps, t - period + rem, j, np.nan)
            if np.isfinite(yb_d) and np.isfinite(yv_d):
                dc = (yv_d - yb_d) / scale[j]
                if dc > 30.0:
                    dc = 30.0
                elif dc < -30.0:
                    dc = -30.0
        phi[4] = dc
        phi[5] = _rp_med7_change(history, stamps, t, j, lag_k, scale[j], period)
        phi[6] = np.arcsinh((y0 - first[j]) / scale[j]) / 3.0 if np.isfinite(y0) else 0.0

        # Global pre-switch state
        n_bin = 0
        bin_sum = 0.0
        n_real = 0
        real_hi = -10.0
        real_lo = 10.0
        for c in range(d):
            vc = _hv(history, stamps, t, c, np.nan)
            if not np.isfinite(vc):
                continue
            if binary[c]:
                n_bin += 1
                bin_sum += vc
            else:
                n_real += 1
                z = np.arcsinh((vc - first[c]) / scale[c]) / 3.0
                if z > real_hi:
                    real_hi = z
                if z < real_lo:
                    real_lo = z
        phi[7] = (bin_sum / n_bin) if n_bin > 0 else 0.0
        phi[8] = real_hi if n_real > 0 else 0.0
        phi[9] = real_lo if n_real > 0 else 0.0

        offset = _INPUT_OFFSET
        for i in range(d):
            xi = x[i] if binary[i] else 0.0
            phi[offset + i] = xi
            for m in range(3):
                phi[offset + (1 + m) * d + i] = xi * slopes[m]

    @njit(cache=True)
    def _rp_step(
        resp_tuple, history, ages, stamps, last, first, scale, binary, t, lags, forget, periods
    ):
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
        f_count = _INPUT_OFFSET + 4 * d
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
                _rp_features(
                    history,
                    stamps,
                    first,
                    scale,
                    binary,
                    switch_minute - 1,
                    k,
                    x,
                    j,
                    phi,
                    periods[j],
                )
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
    def _rp_effect(history, stamps, first, scale, binary, t0, lag_k, x, j, w_row, phi, period):
        _rp_features(history, stamps, first, scale, binary, t0, lag_k, x, j, phi, period)
        value = 0.0
        for q in range(_INPUT_OFFSET, phi.shape[0]):
            value += w_row[q] * phi[q]
        if value > 30.0:
            value = 30.0
        elif value < -30.0:
            value = -30.0
        return scale[j] * value

    @njit(cache=True)
    def _rp_adjust(
        resp_tuple,
        history,
        stamps,
        first,
        scale,
        binary,
        horizons,
        horizon_lags,
        t,
        cur,
        adj,
        periods,
    ):
        weights, precision, counts, held_levels, switched, rstamp = resp_tuple
        d = scale.shape[0]
        phi = np.zeros(_INPUT_OFFSET + 4 * d)
        x = np.zeros(d)
        for h in range(horizons.shape[0]):
            t0 = t - horizons[h]
            for j in range(d):
                adj[h, j] = 0.0
            if not _rp_realized_x(held_levels, rstamp, history, stamps, binary, t0, t, cur, x):
                continue
            lag = horizon_lags[h]
            lag_k = horizons[h]
            for j in range(d):
                if binary[j]:
                    continue
                if counts[j, lag] < _LABEL_TRUST:
                    continue
                adj[h, j] = _rp_effect(
                    history,
                    stamps,
                    first,
                    scale,
                    binary,
                    t0,
                    lag_k,
                    x,
                    j,
                    weights[j, lag],
                    phi,
                    periods[j],
                )

    # ---- coupled layer (mirror of echo.coupled kernels) --------------------

    @njit(cache=True)
    def _softmin_grid(prof, scale_j):
        best_g = prof[0]
        for gi in range(1, _SHRINK_GRID.shape[0]):
            if prof[gi] < best_g:
                best_g = prof[gi]
        if prof[4] <= 1.01 * best_g or prof[5] <= 1.001 * best_g:
            return 1.0
        temp_g = max(0.08 * best_g, 0.001 * scale_j, 1e-10)
        gn = 0.0
        gd = 0.0
        for gi in range(_SHRINK_GRID.shape[0]):
            wg = np.exp(max(-50.0, -(prof[gi] - best_g) / temp_g))
            gn += wg * _SHRINK_GRID[gi]
            gd += wg
        return gn / gd

    @njit(cache=True)
    def _admit(cpl_tuple, raw, binary, t, base_tuple, fus_tuple, use_fusion):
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
        ) = cpl_tuple
        first = base_tuple[5]
        scale = base_tuple[6]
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
        bin_switched = np.zeros(d, np.bool_)

        for j in range(d):
            v = raw[j]
            if binary[j]:
                if np.isfinite(v) and (v == 0.0 or v == 1.0) and use_fusion and t >= 0:
                    for lag in (1, 2):
                        at = t - lag
                        if at >= 0:
                            sl = at % 16
                            if (
                                fus_ring_stamps[sl] == at
                                and np.isfinite(fus_ring[sl, j])
                                and fus_ring[sl, j] != v
                            ):
                                bin_switched[j] = True
                                break
                continue
            if seed_count[j] >= 21 and trusted_count[j] > 0:
                n = min(63, trusted_count[j])
                window = trusted_buffer[j, :n].copy()
                loc = np.median(window)
                mad63 = np.median(np.abs(window - loc))
                ref_scale = reference_scale[j]
                spd_phys = (
                    step_speed[j] * scale[j]
                    if (use_fusion and step_speed[j] > 0.0 and scale[j] > 0.0)
                    else 0.0
                )
                radius = max(12.0 * mad63, 4.0 * ref_scale, 8.0 * spd_phys, 1e-9)
                absurd_cap = max(1000.0 * ref_scale, 50.0 * max(abs(loc), 10.0))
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

        eq_lin_cap = 200.0 / 3.0
        phi_e = np.zeros(d + 1)
        for j in range(d):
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
                sc = seed_count[j]
                seed_buffer[j, sc] = v
                sc += 1
                seed_count[j] = sc
                if sc < 7:
                    quarantined[j] += 1
                    continue
                sub = seed_buffer[j, :sc].copy()
                med = np.median(sub)
                mad = np.median(np.abs(sub - med))
                scale0 = max(0.05 * abs(med), 0.1)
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
                reference_scale[j] = max(scale0, 1.5 * mad)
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

            eq_strong = False
            eq_mod = False
            if (
                use_fusion
                and (rejected or abs(v - loc) > max(3.0 * mad63, 0.15 * ref_scale))
                and abs(v - loc) <= absurd_cap
                and eq_labels[j] >= 60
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
                        if k == j or binary[k]:
                            continue
                        if not (np.isfinite(first[k]) and scale[k] > 0.0):
                            continue
                        lv = raw[k] if clean_in[k] else xhat[k]
                        if clean_in[k]:
                            n_clean += 1
                        if np.isfinite(lv):
                            ze = ((lv - first[k]) / scale[k]) / 3.0
                            if ze > eq_lin_cap:
                                ze = eq_lin_cap
                            elif ze < -eq_lin_cap:
                                ze = -eq_lin_cap
                            phi_e[1 + k] = ze
                    if n_clean >= 1:
                        se = _dot(eq_weights[j], phi_e)
                        if se > eq_lin_cap:
                            se = eq_lin_cap
                        elif se < -eq_lin_cap:
                            se = -eq_lin_cap
                        z_eq = first[j] + scale[j] * (se * 3.0)
                        eq_mae_phys = 3.0 * scale[j] * eq_err[j]
                        jump_v = abs(v - loc)
                        err_eq = abs(v - z_eq)
                        eq_move = abs(z_eq - loc)
                        if (
                            eq_skill >= 0.65
                            and err_eq <= max(0.5 * radius, 4.0 * eq_mae_phys)
                            and eq_move >= 0.5 * jump_v
                        ):
                            eq_strong = True
                        if err_eq <= max(radius, 5.0 * eq_mae_phys, 0.35 * jump_v) and (
                            eq_move >= 0.30 * jump_v
                        ):
                            eq_mod = True

            if rejected:
                if abs(v - loc) > absurd_cap:
                    pending_count[j] = 0
                    rejected_extreme[j] += 1
                    clipped[j] += 1
                    continue
                corroborated = False
                for k in range(d):
                    if k != j and (bin_switched[k] or peer_shift[k]):
                        corroborated = True
                        break
                req_streak = 1 if eq_strong else (2 if (eq_mod or corroborated) else 5)
                pc = pending_count[j]
                if pc > 0:
                    p0 = pending_buffer[j, 0]
                    prev_p = pending_buffer[j, pc - 1]
                    same_side = (v - loc) * (p0 - loc) > 0.0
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
                p_med = np.median(p_win)
                p_mad = np.median(np.abs(p_win - p_med))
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
                new_scale = max(ref_scale, 0.05 * abs(p_med), 0.1 * jump)
                reference_scale[j] = new_scale
                pending_count[j] = 0
                out[j] = v
                continue

            pending_count[j] = 0
            new_ref = max(ref_scale, 0.05 * abs(v), 1.5 * mad63)
            if new_ref > ref_scale:
                ref_scale = new_ref
                reference_scale[j] = ref_scale
            buffer_[j, trusted_count[j] % 7] = v
            med = np.median(buffer_[j])
            mad = np.median(np.abs(buffer_[j] - med))
            r_clip = max(6.0 * mad, 3.0 * mad63, 0.15 * ref_scale, 4.0 * spd_phys)
            if (age >= 7 or eq_strong) and abs(v - med) > r_clip:
                for q in range(7):
                    buffer_[j, q] = v
                admitted = v
            else:
                admitted = max(med - r_clip, min(med + r_clip, v))
                if admitted != v:
                    clipped[j] += 1
            trusted_buffer[j, trusted_count[j] % 63] = v
            trusted_count[j] += 1
            out[j] = admitted
        return out

    @njit(cache=True)
    def _fusion_step(fus_tuple, safe, t, binary, first, scale, low, high):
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
        ) = fus_tuple
        d = safe.shape[0]
        nf_r = 2 * d + 2
        own_pos = nf_r - 1
        nf_e = d + 1
        forget_r = np.exp(-np.log(2.0) / 4320.0)
        forget_e = np.exp(-np.log(2.0) / 10080.0)
        min_damp = 0.002
        base_eq_pull = 0.006
        eq_pull_max = 0.35
        static_pull_max = 0.92
        bin_act_guard = 0.04
        ref_step_frac = 0.006
        skill_boost_lo = 0.78
        max_rate_scale = 0.15
        max_rate_cap = 50.0
        eq_lin_cap = 200.0 / 3.0
        speed_alpha = 0.02
        mean_alpha = 0.002
        eq_stat_alpha = 0.02
        pos_lo_tight = 0.22
        pos_hi_tight = 0.78
        pos_blend_span = 0.18
        min_bound_mult = 0.02
        shadow_horizon = 30
        shadow_min_age = 5
        shadow_warm = 60
        shadow_alpha = 0.005
        shadow_full_skill = 0.20

        live = np.empty(d, dtype=np.float64)
        fresh_real = np.zeros(d, dtype=np.bool_)
        n_fresh_real = 0
        n_live_real = 0
        for j in range(d):
            v = safe[j]
            if np.isfinite(v) and not np.isfinite(xhat[j]):
                xhat[j] = v
                last_obs[j] = v
                last_time[j] = t
            live[j] = v if np.isfinite(v) else xhat[j]
            if not binary[j] and np.isfinite(live[j]):
                n_live_real += 1
                is_fresh = np.isfinite(v) or (last_time[j] >= 0 and (t - last_time[j]) <= 90)
                fresh_real[j] = is_fresh
                if is_fresh:
                    n_fresh_real += 1

        prev_t = t - 10
        prev_slot = prev_t % 16
        has_prev = prev_t >= 0 and ring_stamps[prev_slot] == prev_t
        z_all = np.zeros(d, dtype=np.float64)
        ze_all = np.zeros(d, dtype=np.float64)
        dz_all = np.zeros(d, dtype=np.float64)
        blag_all = np.zeros(d, dtype=np.float64)
        for j in range(d):
            lv = live[j]
            if binary[j]:
                bsum = 0.0
                bcnt = 0
                for lag in range(4, 13):
                    at = t - lag
                    if at >= 0:
                        sl = at % 16
                        if ring_stamps[sl] == at and np.isfinite(ring[sl, j]):
                            bsum += ring[sl, j]
                            bcnt += 1
                blag_all[j] = (bsum / bcnt) if bcnt > 0 else (lv if np.isfinite(lv) else 0.0)
            elif np.isfinite(lv) and np.isfinite(first[j]) and scale[j] > 0.0:
                u_j = (lv - first[j]) / scale[j]
                z_all[j] = np.arcsinh(u_j) / 3.0
                ze = u_j / 3.0
                if ze > eq_lin_cap:
                    ze = eq_lin_cap
                elif ze < -eq_lin_cap:
                    ze = -eq_lin_cap
                ze_all[j] = ze
                if has_prev and np.isfinite(ring[prev_slot, j]):
                    dz_all[j] = np.arcsinh((lv - ring[prev_slot, j]) / scale[j])

        phi_r = np.zeros(nf_r, dtype=np.float64)
        phi_e = np.zeros(nf_e, dtype=np.float64)
        avg_phi = np.empty(nf_r, dtype=np.float64)

        for j in range(d):
            v = safe[j]
            if binary[j]:
                if np.isfinite(v):
                    xhat[j] = v
                    last_obs[j] = v
                    last_time[j] = t
                continue
            if not np.isfinite(xhat[j]) or not np.isfinite(first[j]) or scale[j] <= 0.0:
                continue

            sc_j = scale[j]
            fi_j = first[j]
            xh_j = xhat[j]
            has_lohi = np.isfinite(low[j]) and np.isfinite(high[j])
            rng_j = (high[j] - low[j]) if has_lohi else 0.0
            span_j = rng_j if rng_j > sc_j else sc_j

            rate_cap_n = 3.5 * step_speed[j]
            if rate_cap_n < max_rate_scale:
                rate_cap_n = max_rate_scale
            max_span_cap = 0.5 * (span_j / sc_j)
            if max_span_cap < max_rate_scale:
                max_span_cap = max_rate_scale
            if rate_cap_n > max_span_cap:
                rate_cap_n = max_span_cap
            if rate_cap_n > max_rate_cap:
                rate_cap_n = max_rate_cap

            phi_r[0] = 1.0
            phi_e[0] = 1.0
            for k in range(d):
                if k == j or not np.isfinite(live[k]):
                    phi_r[1 + k] = 0.0
                    phi_r[1 + d + k] = 0.0
                    phi_e[1 + k] = 0.0
                    continue
                lv = live[k]
                if binary[k]:
                    phi_r[1 + k] = lv
                    phi_r[1 + d + k] = blag_all[k]
                    phi_e[1 + k] = 0.0
                else:
                    if np.isfinite(first[k]) and scale[k] > 0.0:
                        sc_k = scale[k]
                        fi_k = first[k]
                        if (
                            abs(fi_k - fi_j) <= 10.0 * sc_j
                            and sc_k <= 5.0 * sc_j
                            and sc_j <= 5.0 * sc_k
                        ):
                            phi_r[1 + k] = np.arcsinh((lv - xh_j) / sc_j) / 3.0
                        else:
                            phi_r[1 + k] = z_all[k]
                    else:
                        phi_r[1 + k] = 0.0
                    phi_r[1 + d + k] = dz_all[k]
                    phi_e[1 + k] = ze_all[k]
            phi_r[own_pos] = np.arcsinh((xh_j - fi_j) / sc_j) / 3.0

            rate = 0.0
            if rate_labels[j] >= 60:
                acc = 0.0
                for k in range(nf_r):
                    wk = rate_weights[j, k]
                    if k == own_pos and wk > -min_damp:
                        wk = -min_damp
                    acc += wk * phi_r[k]
                rate = acc * sc_j
                cap = rate_cap_n * sc_j
                if rate > cap:
                    rate = cap
                elif rate < -cap:
                    rate = -cap

            n_fresh_other = n_fresh_real - (1 if fresh_real[j] else 0)
            z_eq = xh_j
            has_eq = False
            pred_e = 0.0
            if eq_labels[j] >= 60 and n_fresh_other >= 1:
                se = _dot(eq_weights[j], phi_e)
                if se > eq_lin_cap:
                    se = eq_lin_cap
                elif se < -eq_lin_cap:
                    se = -eq_lin_cap
                pred_e = se
                z_eq = fi_j + sc_j * (se * 3.0)
                has_eq = True

            for k in range(nf_r):
                phi_acc[j, k] += phi_r[k]
            dt_acc[j] += 1

            lo_mult = 1.0
            hi_mult = 1.0
            if has_lohi and rng_j > 0.0 and rate_labels[j] >= 60 and np.isfinite(obs_mean[j]):
                pos = (obs_mean[j] - low[j]) / rng_j
                if pos < 0.0:
                    pos = 0.0
                elif pos > 1.0:
                    pos = 1.0
                lo_mult = (pos - pos_lo_tight) / pos_blend_span
                if lo_mult < min_bound_mult:
                    lo_mult = min_bound_mult
                elif lo_mult > 1.0:
                    lo_mult = 1.0
                hi_mult = (pos_hi_tight - pos) / pos_blend_span
                if hi_mult < min_bound_mult:
                    hi_mult = min_bound_mult
                elif hi_mult > 1.0:
                    hi_mult = 1.0
            lo_b = low[j] - 4.0 * sc_j * lo_mult if np.isfinite(low[j]) else xh_j - 4.0 * sc_j
            hi_b = high[j] + 4.0 * sc_j * hi_mult if np.isfinite(high[j]) else xh_j + 4.0 * sc_j

            eq_pull = 0.0
            if has_eq:
                if z_eq < lo_b:
                    z_eq = lo_b
                elif z_eq > hi_b:
                    z_eq = hi_b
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
                speed_ratio = step_frac / ref_step_frac
                if speed_ratio < 1.0:
                    speed_ratio = 1.0
                cadence_pull = base_eq_pull * speed_ratio * eq_skill
                n_other_real = n_live_real - 1
                fresh_frac = (n_fresh_other / n_other_real) if n_other_real > 0 else 1.0
                high_skill = (eq_skill - skill_boost_lo) / (1.0 - skill_boost_lo)
                if high_skill < 0.0:
                    high_skill = 0.0
                skill_pull = (
                    base_eq_pull * eq_skill
                    + 0.22 * high_skill * high_skill * fresh_frac * fresh_frac
                )
                eq_pull = cadence_pull if cadence_pull > skill_pull else skill_pull
                if eq_pull > eq_pull_max:
                    eq_pull = eq_pull_max
                bin_w = 0.0
                real_w = 0.0
                for k in range(d):
                    if binary[k]:
                        bin_w += abs(rate_weights[j, 1 + k]) + abs(rate_weights[j, 1 + d + k])
                    elif k != j:
                        real_w += abs(rate_weights[j, 1 + k]) + abs(rate_weights[j, 1 + d + k])
                tot_w = bin_w + real_w
                bin_frac = (bin_w / tot_w) if tot_w > 1e-9 else 0.0
                unactuated = 1.0 - bin_frac / bin_act_guard
                if unactuated > 0.0 and eq_skill > 0.55:
                    if unactuated > 1.0:
                        unactuated = 1.0
                    eq_hi = (eq_skill - 0.55) / 0.35
                    if eq_hi > 1.0:
                        eq_hi = 1.0
                    eq_adv = 0.0
                    if shadow_count[j] >= shadow_warm and shadow_err[j] > 1e-9:
                        eq_mae_phys = 3.0 * sc_j * eq_err[j]
                        adv = 1.0 - eq_mae_phys / shadow_err[j]
                        if adv > 0.0:
                            eq_adv = 1.0 if adv > 1.0 else adv
                    static_pull = (
                        unactuated
                        * (fresh_frac * fresh_frac)
                        * (0.90 * eq_hi * eq_hi + 0.35 * eq_adv * eq_skill)
                    )
                    if static_pull > static_pull_max:
                        static_pull = static_pull_max
                    if static_pull > eq_pull:
                        eq_pull = static_pull

            if np.isfinite(v):
                if rate_labels[j] >= 60:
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
                                if wk > -min_damp:
                                    wk = -min_damp
                                sh_acc += wk * (np.arcsinh((sh_j - fi_j) / sc_j) / 3.0)
                            elif 1 <= k <= d:
                                ck = k - 1
                                if (
                                    ck != j
                                    and not binary[ck]
                                    and np.isfinite(live[ck])
                                    and np.isfinite(first[ck])
                                    and scale[ck] > 0.0
                                    and abs(first[ck] - fi_j) <= 10.0 * sc_j
                                    and scale[ck] <= 5.0 * sc_j
                                    and sc_j <= 5.0 * scale[ck]
                                ):
                                    sh_acc += wk * (np.arcsinh((live[ck] - sh_j) / sc_j) / 3.0)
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
                        sh_nx = sh_j + sh_rate
                        if has_eq and eq_pull > 0.0:
                            sh_nx += eq_pull * (z_eq - sh_nx)
                        if sh_nx < lo_b:
                            sh_nx = lo_b
                        elif sh_nx > hi_b:
                            sh_nx = hi_b
                        if sh_age >= shadow_min_age:
                            err_s = abs(sh_nx - v)
                            frz_s = abs(sh_a - v)
                            if shadow_count[j] == 0:
                                shadow_err[j] = err_s
                                shadow_frz[j] = frz_s
                            else:
                                shadow_err[j] = (1.0 - shadow_alpha) * shadow_err[
                                    j
                                ] + shadow_alpha * err_s
                                shadow_frz[j] = (1.0 - shadow_alpha) * shadow_frz[
                                    j
                                ] + shadow_alpha * frz_s
                            shadow_count[j] += 1
                        if sh_age >= shadow_horizon:
                            shadow_xhat[j] = v
                            shadow_anchor[j] = v
                            shadow_age[j] = 1
                        else:
                            shadow_xhat[j] = sh_nx
                            shadow_age[j] = sh_age + 1
                if np.isfinite(obs_mean[j]):
                    obs_mean[j] = (1.0 - mean_alpha) * obs_mean[j] + mean_alpha * v
                else:
                    obs_mean[j] = v
                dt = dt_acc[j]
                if 1 <= dt <= 60 and np.isfinite(last_obs[j]):
                    avg_rate_n = ((v - last_obs[j]) / dt) / sc_j
                    spd_sample = abs(avg_rate_n)
                    if spd_sample > max_span_cap:
                        spd_sample = max_span_cap
                    if spd_sample > max_rate_cap:
                        spd_sample = max_rate_cap
                    if step_speed[j] <= 0.0:
                        step_speed[j] = spd_sample
                    else:
                        step_speed[j] = (1.0 - speed_alpha) * step_speed[
                            j
                        ] + speed_alpha * spd_sample
                    if abs(avg_rate_n) <= rate_cap_n:
                        inv_dt = 1.0 / dt
                        for k in range(nf_r):
                            avg_phi[k] = phi_acc[j, k] * inv_dt
                        _rls_k(
                            rate_weights[j],
                            rate_precision[j],
                            avg_phi,
                            avg_rate_n,
                            forget_r,
                            rate_cap_n,
                        )
                        if rate_weights[j, own_pos] > -min_damp:
                            rate_weights[j, own_pos] = -min_damp
                        rate_labels[j] += 1
                if t % 5 == 0 and n_fresh_other >= 1:
                    tgt_e = ((v - fi_j) / sc_j) / 3.0
                    if tgt_e > eq_lin_cap:
                        tgt_e = eq_lin_cap
                    elif tgt_e < -eq_lin_cap:
                        tgt_e = -eq_lin_cap
                    if eq_labels[j] >= 10:
                        pre_e = pred_e if has_eq else _dot(eq_weights[j], phi_e)
                        if pre_e > eq_lin_cap:
                            pre_e = eq_lin_cap
                        elif pre_e < -eq_lin_cap:
                            pre_e = -eq_lin_cap
                        err_e = abs(tgt_e - pre_e)
                        mean_e = ((obs_mean[j] - fi_j) / sc_j) / 3.0
                        mad_e = abs(tgt_e - mean_e)
                        if eq_mad[j] <= 0.0:
                            eq_err[j] = err_e
                            eq_mad[j] = mad_e
                        else:
                            eq_err[j] = (1.0 - eq_stat_alpha) * eq_err[j] + eq_stat_alpha * err_e
                            eq_mad[j] = (1.0 - eq_stat_alpha) * eq_mad[j] + eq_stat_alpha * mad_e
                    eq_clip = 0.5 * (span_j / sc_j) / 3.0
                    if eq_clip < 1.0:
                        eq_clip = 1.0
                    elif eq_clip > 30.0:
                        eq_clip = 30.0
                    _rls_k(eq_weights[j], eq_precision[j], phi_e, tgt_e, forget_e, eq_clip)
                    eq_labels[j] += 1
                xhat[j] = v
                last_obs[j] = v
                last_time[j] = t
                for k in range(nf_r):
                    phi_acc[j, k] = 0.0
                dt_acc[j] = 0
            else:
                trust = 1.0
                if shadow_count[j] >= shadow_warm:
                    sh_frz = shadow_frz[j]
                    sh_trust = 0.0
                    if sh_frz > 1e-9:
                        sh_skill = 1.0 - shadow_err[j] / sh_frz
                        if sh_skill > 0.0:
                            sh_trust = (
                                1.0
                                if sh_skill >= shadow_full_skill
                                else (sh_skill / shadow_full_skill)
                            )
                    eq_trust = 0.0
                    if has_eq and eq_mad[j] > 1e-6:
                        eq_sk_now = 1.0 - eq_err[j] / eq_mad[j]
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
                xhat[j] = nx
                shadow_age[j] = 0
                if dt_acc[j] > 60:
                    for k in range(nf_r):
                        phi_acc[j, k] = 0.0

        slot = t % 16
        for j in range(d):
            ring[slot, j] = xhat[j]
        ring_stamps[slot] = t

    @njit(cache=True)
    def _fusion_rollout(
        fus_tuple,
        t_now,
        binary,
        last,
        first,
        scale,
        low,
        high,
        hold_mask,
        hold_traj,
        lags,
        out,
    ):
        (
            xhat,
            rate_weights,
            _rate_precision,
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
        ) = fus_tuple
        d = binary.shape[0]
        nf_r = 2 * d + 2
        own_pos = nf_r - 1
        nf_e = d + 1
        max_lag = lags[lags.shape[0] - 1]
        min_damp = 0.002
        base_eq_pull = 0.006
        eq_pull_max = 0.35
        static_pull_max = 0.92
        bin_act_guard = 0.04
        ref_step_frac = 0.006
        skill_boost_lo = 0.78
        max_rate_scale = 0.15
        max_rate_cap = 50.0
        eq_lin_cap = 200.0 / 3.0
        pos_lo_tight = 0.22
        pos_hi_tight = 0.78
        pos_blend_span = 0.18
        min_bound_mult = 0.02
        shadow_warm = 60
        shadow_full_skill = 0.20

        sim_xhat = np.empty(d, dtype=np.float64)
        for j in range(d):
            sim_xhat[j] = xhat[j] if np.isfinite(xhat[j]) else last[j]
        sim_ring = ring.copy()
        sim_stamps = ring_stamps.copy()

        for j in range(d):
            for li in range(lags.shape[0]):
                out[j, li] = np.nan

        n_live_real = 0
        for j in range(d):
            if not binary[j] and (np.isfinite(sim_xhat[j]) or hold_mask[j]):
                n_live_real += 1

        lo_b = np.zeros(d, dtype=np.float64)
        hi_b = np.zeros(d, dtype=np.float64)
        rate_cap_n = np.full(d, max_rate_scale, dtype=np.float64)
        eq_pull_arr = np.zeros(d, dtype=np.float64)
        trust_arr = np.ones(d, dtype=np.float64)
        has_rate_arr = np.zeros(d, dtype=np.bool_)
        has_eq_arr = np.zeros(d, dtype=np.bool_)

        for j in range(d):
            if (
                binary[j]
                or not np.isfinite(sim_xhat[j])
                or not np.isfinite(first[j])
                or scale[j] <= 0.0
            ):
                continue
            sc_j = scale[j]
            xh_j = sim_xhat[j]
            has_lohi = np.isfinite(low[j]) and np.isfinite(high[j])
            rng_j = (high[j] - low[j]) if has_lohi else 0.0
            span_j = rng_j if rng_j > sc_j else sc_j

            rc = 3.5 * step_speed[j]
            if rc < max_rate_scale:
                rc = max_rate_scale
            max_span_cap = 0.5 * (span_j / sc_j)
            if max_span_cap < max_rate_scale:
                max_span_cap = max_rate_scale
            if rc > max_span_cap:
                rc = max_span_cap
            if rc > max_rate_cap:
                rc = max_rate_cap
            rate_cap_n[j] = rc

            lo_mult = 1.0
            hi_mult = 1.0
            if has_lohi and rng_j > 0.0 and rate_labels[j] >= 60 and np.isfinite(obs_mean[j]):
                pos = (obs_mean[j] - low[j]) / rng_j
                if pos < 0.0:
                    pos = 0.0
                elif pos > 1.0:
                    pos = 1.0
                lo_mult = (pos - pos_lo_tight) / pos_blend_span
                if lo_mult < min_bound_mult:
                    lo_mult = min_bound_mult
                elif lo_mult > 1.0:
                    lo_mult = 1.0
                hi_mult = (pos_hi_tight - pos) / pos_blend_span
                if hi_mult < min_bound_mult:
                    hi_mult = min_bound_mult
                elif hi_mult > 1.0:
                    hi_mult = 1.0
            lo_b[j] = low[j] - 4.0 * sc_j * lo_mult if np.isfinite(low[j]) else xh_j - 4.0 * sc_j
            hi_b[j] = high[j] + 4.0 * sc_j * hi_mult if np.isfinite(high[j]) else xh_j + 4.0 * sc_j

            has_rate_arr[j] = rate_labels[j] >= 60
            has_eq_j = eq_labels[j] >= 60 and (n_live_real - 1) >= 1
            has_eq_arr[j] = has_eq_j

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
                speed_ratio = step_frac / ref_step_frac
                if speed_ratio < 1.0:
                    speed_ratio = 1.0
                cadence_pull = base_eq_pull * speed_ratio * eq_skill
                high_skill = (eq_skill - skill_boost_lo) / (1.0 - skill_boost_lo)
                if high_skill < 0.0:
                    high_skill = 0.0
                skill_pull = base_eq_pull * eq_skill + 0.22 * high_skill * high_skill
                eq_pull = cadence_pull if cadence_pull > skill_pull else skill_pull
                if eq_pull > eq_pull_max:
                    eq_pull = eq_pull_max
                bin_w = 0.0
                real_w = 0.0
                for k in range(d):
                    if binary[k]:
                        bin_w += abs(rate_weights[j, 1 + k]) + abs(rate_weights[j, 1 + d + k])
                    elif k != j:
                        real_w += abs(rate_weights[j, 1 + k]) + abs(rate_weights[j, 1 + d + k])
                tot_w = bin_w + real_w
                bin_frac = (bin_w / tot_w) if tot_w > 1e-9 else 0.0
                unactuated = 1.0 - bin_frac / bin_act_guard
                if unactuated > 0.0 and eq_skill > 0.55:
                    if unactuated > 1.0:
                        unactuated = 1.0
                    eq_hi = (eq_skill - 0.55) / 0.35
                    if eq_hi > 1.0:
                        eq_hi = 1.0
                    eq_adv = 0.0
                    if shadow_count[j] >= shadow_warm and shadow_err[j] > 1e-9:
                        eq_mae_phys = 3.0 * sc_j * eq_err[j]
                        adv = 1.0 - eq_mae_phys / shadow_err[j]
                        if adv > 0.0:
                            eq_adv = 1.0 if adv > 1.0 else adv
                    static_pull = unactuated * (0.90 * eq_hi * eq_hi + 0.35 * eq_adv * eq_skill)
                    if static_pull > static_pull_max:
                        static_pull = static_pull_max
                    if static_pull > eq_pull:
                        eq_pull = static_pull
                eq_pull_arr[j] = eq_pull

            trust = 1.0
            if shadow_count[j] >= shadow_warm:
                sh_frz = shadow_frz[j]
                sh_trust = 0.0
                if sh_frz > 1e-9:
                    sh_skill = 1.0 - shadow_err[j] / sh_frz
                    if sh_skill > 0.0:
                        sh_trust = (
                            1.0 if sh_skill >= shadow_full_skill else (sh_skill / shadow_full_skill)
                        )
                eq_trust = 0.0
                if has_eq_j and eq_mad[j] > 1e-6:
                    eq_sk_now = 1.0 - eq_err[j] / eq_mad[j]
                    if eq_sk_now > 0.58:
                        eq_trust = 1.0 if eq_sk_now >= 0.70 else ((eq_sk_now - 0.58) / 0.12)
                trust = sh_trust if sh_trust > eq_trust else eq_trust
            trust_arr[j] = trust

        z_all = np.zeros(d, dtype=np.float64)
        ze_all = np.zeros(d, dtype=np.float64)
        dz_all = np.zeros(d, dtype=np.float64)
        blag_all = np.zeros(d, dtype=np.float64)
        phi_r = np.zeros(nf_r, dtype=np.float64)
        phi_e = np.zeros(nf_e, dtype=np.float64)
        next_xhat = np.empty(d, dtype=np.float64)

        lag_ptr = 0
        n_lags = lags.shape[0]
        for step_i in range(1, max_lag + 1):
            sim_t = t_now + step_i
            for j in range(d):
                if hold_mask[j]:
                    sim_xhat[j] = hold_traj[step_i - 1, j]

            prev_t = sim_t - 10
            prev_slot = prev_t % 16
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
                    for lag_b in range(4, 13):
                        at = sim_t - lag_b
                        if at >= 0:
                            sl = at % 16
                            if sim_stamps[sl] == at and np.isfinite(sim_ring[sl, j]):
                                bsum += sim_ring[sl, j]
                                bcnt += 1
                    blag_all[j] = (bsum / bcnt) if bcnt > 0 else (lv if np.isfinite(lv) else 0.0)
                elif np.isfinite(lv) and np.isfinite(first[j]) and scale[j] > 0.0:
                    u_j = (lv - first[j]) / scale[j]
                    z_all[j] = np.arcsinh(u_j) / 3.0
                    ze = u_j / 3.0
                    if ze > eq_lin_cap:
                        ze = eq_lin_cap
                    elif ze < -eq_lin_cap:
                        ze = -eq_lin_cap
                    ze_all[j] = ze
                    if has_prev and np.isfinite(sim_ring[prev_slot, j]):
                        dz_all[j] = np.arcsinh((lv - sim_ring[prev_slot, j]) / scale[j])

            for j in range(d):
                next_xhat[j] = sim_xhat[j]
                if binary[j] or hold_mask[j] or not np.isfinite(sim_xhat[j]):
                    continue
                if not (has_rate_arr[j] or has_eq_arr[j]):
                    continue
                sc_j = scale[j]
                fi_j = first[j]
                xh_j = sim_xhat[j]
                phi_r[0] = 1.0
                phi_e[0] = 1.0
                for k in range(d):
                    if k == j or not np.isfinite(sim_xhat[k]):
                        phi_r[1 + k] = 0.0
                        phi_r[1 + d + k] = 0.0
                        phi_e[1 + k] = 0.0
                        continue
                    lv = sim_xhat[k]
                    if binary[k]:
                        phi_r[1 + k] = lv
                        phi_r[1 + d + k] = blag_all[k]
                        phi_e[1 + k] = 0.0
                    else:
                        if np.isfinite(first[k]) and scale[k] > 0.0:
                            sc_k = scale[k]
                            fi_k = first[k]
                            if (
                                abs(fi_k - fi_j) <= 10.0 * sc_j
                                and sc_k <= 5.0 * sc_j
                                and sc_j <= 5.0 * sc_k
                            ):
                                phi_r[1 + k] = np.arcsinh((lv - xh_j) / sc_j) / 3.0
                            else:
                                phi_r[1 + k] = z_all[k]
                        else:
                            phi_r[1 + k] = 0.0
                        phi_r[1 + d + k] = dz_all[k]
                        phi_e[1 + k] = ze_all[k]
                phi_r[own_pos] = np.arcsinh((xh_j - fi_j) / sc_j) / 3.0

                rate = 0.0
                if has_rate_arr[j]:
                    acc = 0.0
                    for k in range(nf_r):
                        wk = rate_weights[j, k]
                        if k == own_pos and wk > -min_damp:
                            wk = -min_damp
                        acc += wk * phi_r[k]
                    rate = acc * sc_j
                    cap = rate_cap_n[j] * sc_j
                    if rate > cap:
                        rate = cap
                    elif rate < -cap:
                        rate = -cap

                nx = xh_j + trust_arr[j] * rate
                if has_eq_arr[j] and eq_pull_arr[j] > 0.0 and trust_arr[j] > 0.0:
                    se = _dot(eq_weights[j], phi_e)
                    if se > eq_lin_cap:
                        se = eq_lin_cap
                    elif se < -eq_lin_cap:
                        se = -eq_lin_cap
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

            for j in range(d):
                sim_xhat[j] = next_xhat[j]
            sl_w = sim_t % 16
            for j in range(d):
                sim_ring[sl_w, j] = sim_xhat[j]
            sim_stamps[sl_w] = sim_t

            if lag_ptr < n_lags and step_i == lags[lag_ptr]:
                for j in range(d):
                    if not binary[j] and np.isfinite(sim_xhat[j]):
                        out[j, lag_ptr] = sim_xhat[j]
                lag_ptr += 1

    @njit(cache=True)
    def _pool(t, base_tuple, binary, ewma_fast, ewma_slow):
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
                    (high_b[j] - low_b[j])
                    if (np.isfinite(low_b[j]) and np.isfinite(high_b[j]))
                    else 0.0
                )
                eff_scales[j] = scale[j] if scale[j] >= 0.15 * sp_j else 0.15 * sp_j
        high_f = np.zeros(7)
        low_f = np.zeros(7)
        for j in range(d):
            if not np.isfinite(last[j]):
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
                x[0] = np.arcsinh((last[j] - first[j]) / es) / 3.0
            for k in range(6):
                at = t - lags[k]
                v = last[j]
                at_ring = at % span
                if at >= 0 and stamps[at_ring] == at and np.isfinite(history[at_ring, j]):
                    v = history[at_ring, j]
                if binary[j]:
                    x[k + 1] = np.tanh((last[j] - v) / es)
                else:
                    x[k + 1] = np.arcsinh((last[j] - v) / es) / 3.0
            for k in range(7):
                if x[k] > high_f[k]:
                    high_f[k] = x[k]
                if x[k] < low_f[k]:
                    low_f[k] = x[k]
        ans = np.zeros(22 + 2 * d)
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
            if not np.isfinite(last[j]):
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
                level = np.arcsinh((last[j] - first[j]) / es) / 3.0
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
                deviation = np.arcsinh((last[j] - v) / es) / 3.0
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
                    ans[22 + j] = 2.0 * last[j] - 1.0
                else:
                    ans[22 + j] = np.arcsinh((last[j] - first[j]) / eff_scales[j]) / 3.0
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
                ans[22 + d + j] = (2.0 * (acc / cnt) - 1.0) if cnt > 0 else (2.0 * last[j] - 1.0)
            elif np.isfinite(ewma_fast[j]) and np.isfinite(ewma_slow[j]):
                es = eff_scales[j]
                fast_m = np.arcsinh((last[j] - ewma_fast[j]) / es)
                slow_m = np.arcsinh((last[j] - ewma_slow[j]) / es)
                ans[22 + d + j] = 0.5 * fast_m + 0.5 * slow_m
            else:
                at = t - 15
                v = last[j]
                if at >= 0:
                    r = at % span
                    if stamps[r] == at and np.isfinite(history[r, j]):
                        v = history[r, j]
                ans[22 + d + j] = np.arcsinh((last[j] - v) / eff_scales[j])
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

    _EMPTY_RESP_TUPLE = (
        np.empty((0, 0, 0), dtype=np.float64),
        np.empty((0, 0, 0, 0), dtype=np.float64),
        np.empty((0, 0), dtype=np.int64),
        np.empty((0, 0), dtype=np.float64),
        np.empty(0, dtype=np.bool_),
        np.empty(0, dtype=np.int64),
    )

    @njit(cache=True)
    def _coupled_fused(
        base_tuple,
        cpl_tuple,
        resp_tuple,
        use_resp,
        fus_tuple,
        use_fusion,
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
            gate_mae,
            gate_count,
            gate_clock,
            blended_ring,
            pending_buffer,
            pending_count,
            ewma_fast,
            ewma_slow,
        ) = cpl_tuple
        safe = _admit(cpl_tuple, raw, binary, t, base_tuple, fus_tuple, use_fusion)
        adj = np.zeros((hs.shape[0], raw.shape[0]))
        if adjust_labels and use_resp:
            _rp_adjust(
                resp_tuple,
                base_tuple[0],
                base_tuple[2],
                base_tuple[5],
                base_tuple[6],
                binary,
                hs,
                horizon_lags,
                t,
                safe,
                adj,
                base_tuple[27],
            )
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
            px = np.zeros(f_ctx)
            has_proj = False
            den = 1.0
            forget_sum = 0.0
            n_upd = 0
            for j in range(raw.shape[0]):
                base_value = bases[ring, h, j]
                bound = bounds[ring, j]
                if not np.isfinite(safe[j]) or not np.isfinite(base_value) or bound <= 0:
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
                        dp = predicted - anchor_then
                        dt_g = max(1.0, t - gate_clock[h, j])
                        if dt_g > 60.0:
                            dt_g = 60.0
                        ga = 1.0 - np.exp(-dt_g / g_decay_j)
                        for gi in range(_SHRINK_GRID.shape[0]):
                            loss = abs(y - (anchor_then + _SHRINK_GRID[gi] * dp))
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
                if not has_proj:
                    px = _matvec(precision[h], x_ctx)
                    den = 1.0
                    for a in range(f_ctx):
                        xa = x_ctx[a]
                        if xa != 0.0:
                            den += xa * px[a]
                    if den < 1e-12:
                        den = 1e-12
                    has_proj = True
                w = weights[h, j]
                err = (y - base_value) / bound - _dot(w, x_ctx)
                if err > 1.0:
                    err = 1.0
                elif err < -1.0:
                    err = -1.0
                step_scale = err / den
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
                for a in range(f_ctx):
                    pa = px[a]
                    if pa == 0.0:
                        if forget_h != 1.0:
                            for b in range(f_ctx):
                                Ph[a, b] = Ph[a, b] / forget_h
                    else:
                        for b in range(f_ctx):
                            Ph[a, b] = (Ph[a, b] - pa * px[b] / den) / forget_h
                _diag_cap(Ph)
                for a in range(f_ctx):
                    for b in range(f_ctx):
                        v = Ph[a, b]
                        if v > _PRECISION_CAP:
                            Ph[a, b] = _PRECISION_CAP
                        elif v < -_PRECISION_CAP:
                            Ph[a, b] = -_PRECISION_CAP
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
        base_last = base_tuple[3]
        base_scale = base_tuple[6]
        base_low = base_tuple[7]
        base_high = base_tuple[8]
        base_current = base_tuple[25]
        for j in range(raw.shape[0]):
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
                    ewma_fast[j] += af * (v_l - ewma_fast[j])
                    ewma_slow[j] += as_ * (v_l - ewma_slow[j])
        x = _pool(t, base_tuple, binary, ewma_fast, ewma_slow)
        ring = t % stamps.shape[0]
        for q in range(x.shape[0]):
            contexts[ring, q] = x[q]
        stamps[ring] = t
        for h in range(current.shape[1]):
            for j in range(current.shape[2]):
                current[0, h, j] = np.nan
                current[1, h, j] = np.nan
        for j in range(raw.shape[0]):
            anchor_ring[ring, j] = base_last[j]

        g_house = np.ones(hs.shape[0])
        if gate_alpha > 0.0:
            start_h = _FAST_HORIZON if hs.shape[0] > _FAST_HORIZON else hs.shape[0]
            for h in range(start_h, hs.shape[0]):
                vals = np.empty(raw.shape[0])
                cnt_g = 0
                for c in range(raw.shape[0]):
                    if not binary[c] and np.isfinite(base_last[c]) and gate_count[h, c] > 0:
                        gv = _softmin_grid(gate_mae[h, c], base_scale[c])
                        vals[cnt_g] = 1.0 if gv > 1.0 else gv
                        cnt_g += 1
                if cnt_g > 0:
                    g_house[h] = np.median(vals[:cnt_g].copy())

        for j in range(raw.shape[0]):
            if binary[j]:
                bound = budget * base_scale[j]
            else:
                span_j = (
                    (base_high[j] - base_low[j])
                    if (np.isfinite(base_low[j]) and np.isfinite(base_high[j]))
                    else 0.0
                )
                bs = base_scale[j] if base_scale[j] >= 0.12 * span_j else 0.12 * span_j
                bound = budget * bs
            bounds[ring, j] = bound
            for h in range(hs.shape[0]):
                candidate = base_current[11, h, j]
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
                    temp = max(0.1 * risk[h, j, 0], 0.001 * base_scale[j], 1e-9)
                    v = (risk[h, j, 0] - risk[h, j, 1]) / temp
                    if v > 30.0:
                        v = 30.0
                    elif v < -30.0:
                        v = -30.0
                    blend = 1.0 / (1.0 + np.exp(-v))
                current[0, h, j] = candidate
                blended = candidate + blend * (coupled_prediction - candidate)
                blended_ring[ring, h, j] = blended
                if (
                    gate_alpha > 0.0
                    and h >= 3
                    and np.isfinite(base_last[j])
                    and gate_count[h, j] > 0
                ):
                    gv = _softmin_grid(gate_mae[h, j], base_scale[j])
                    g_own = 1.0 if gv > 1.0 else gv
                    gh = g_house[h]
                    g = (0.5 * g_own + 0.5 * gh) if gh < 0.65 else g_own
                    if (
                        hs.shape[0] > _FAST_HORIZON
                        and hs[_FAST_HORIZON] < base_period[j] // 2
                        and gate_count[_FAST_HORIZON, j] > 0
                    ):
                        gvf = _softmin_grid(gate_mae[_FAST_HORIZON, j], base_scale[j])
                        g_fast = 1.0 if gvf > 1.0 else gvf
                        g_f = 0.5 * g_fast + 0.5 * g_house[_FAST_HORIZON]
                        if g_f < 0.55 and g_f < g:
                            g = g_f
                    blended = base_last[j] + g * (blended - base_last[j])
                current[1, h, j] = blended
        if use_resp:
            _rp_step(
                resp_tuple,
                base_tuple[0],
                base_tuple[1],
                base_tuple[2],
                base_tuple[3],
                base_tuple[5],
                base_tuple[6],
                binary,
                t,
                _LAGS_CONST,
                resp_forget,
                base_tuple[27],
            )
        if use_fusion:
            _fusion_step(
                fus_tuple,
                safe,
                t,
                binary,
                base_tuple[5],
                base_tuple[6],
                base_tuple[7],
                base_tuple[8],
            )
        return current

    @njit(cache=True)
    def _issue_from(base_tuple, resp_tuple, binary, hs, t, hold, current, out, force_response):
        weights = resp_tuple[0]
        d = binary.shape[0]
        phi = np.zeros(_INPUT_OFFSET + 4 * d)
        x = np.zeros(d)
        last = base_tuple[3]
        first = base_tuple[5]
        scale = base_tuple[6]
        period = base_tuple[27]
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
                for lag in range(12):
                    _rp_features(
                        base_tuple[0],
                        base_tuple[2],
                        first,
                        scale,
                        binary,
                        t,
                        _LAGS_CONST[lag],
                        x,
                        j,
                        phi,
                        period[j],
                    )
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
        resp: WhatIfState | None,
        horizon_lags: npt.NDArray[np.int64],
        resp_forget: float,
        lam: float = 0.0,
        fast_decay: float = 0.0,
        gate_alpha: float = 0.0,
        adjust_labels: bool = False,
        fusion: FusionState | None = None,
    ) -> npt.NDArray[np.float64]:
        from echo import fusion as fs
        from echo import whatif as wi
        from echo.coupled import state_arrays as coupled_arrays
        from echo.ensemble import state_arrays as base_arrays

        use_resp = resp is not None
        resp_tuple = (
            tuple(wi.state_arrays(resp).values()) if resp is not None else _EMPTY_RESP_TUPLE
        )
        use_fusion = fusion is not None
        fus_state = fusion if fusion is not None else fs.allocate_state(len(raw))
        return _coupled_fused(
            tuple(base_arrays(base).values()),
            tuple(coupled_arrays(state).values()),
            resp_tuple,
            use_resp,
            tuple(fs.state_arrays(fus_state).values()),
            use_fusion,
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
        resp: WhatIfState,
        t: int,
        hold: npt.NDArray[np.float64],
        current: npt.NDArray[np.float64],
        out: npt.NDArray[np.float64],
        force_response: bool = False,
    ) -> None:
        from echo import whatif as wi
        from echo.ensemble import state_arrays as base_arrays

        return _issue_from(
            tuple(base_arrays(base).values()),
            tuple(wi.state_arrays(resp).values()),
            binary,
            hs,
            t,
            hold,
            current,
            out,
            force_response,
        )

    def fusion_rollout(
        fusion: FusionState,
        t_now: int,
        binary: npt.NDArray[np.bool_],
        last: npt.NDArray[np.float64],
        first: npt.NDArray[np.float64],
        scale: npt.NDArray[np.float64],
        low: npt.NDArray[np.float64],
        high: npt.NDArray[np.float64],
        hold_mask: npt.NDArray[np.bool_],
        hold_traj: npt.NDArray[np.float64],
        lags: npt.NDArray[np.int64],
        out: npt.NDArray[np.float64],
    ) -> None:
        from echo import fusion as fs

        _fusion_rollout(
            tuple(fs.state_arrays(fusion).values()),
            t_now,
            binary,
            last,
            first,
            scale,
            low,
            high,
            hold_mask,
            hold_traj,
            lags,
            out,
        )

else:  # pragma: no cover - exercised only when numba is absent

    def _unavailable(*args, **kwargs):  # pragma: no cover
        raise ValueError("numba is not installed; install echo[numba] to use this backend")

    ensemble_step = _unavailable  # type: ignore[assignment]
    coupled_step = _unavailable  # type: ignore[assignment]
    issue_from = _unavailable  # type: ignore[assignment]
    fusion_rollout = _unavailable  # type: ignore[assignment]
