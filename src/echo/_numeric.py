"""Shared numeric kernels used by the ECHO state modules.

Helper functions that three stateful modules (ensemble, response, coupled) all
need. Kept dependency-free and deterministic: pure numpy, no I/O, no clocks.

Accumulation order matters: the RLS kernels must accumulate products in plain
ascending index order, exactly like the reference lab kernels' scalar loops.
BLAS-backed ``@``/``np.dot`` reassociate under threading, and the online
precision state has a documented denominator edge (``1 + x . (P x)`` can land
within a hair of the floor) where a one-ulp difference amplifies into
qualitatively different learning. The helpers below preserve per-component
order bit-for-bit with the reference; elementwise updates need no such care.
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt

FloatingArray = npt.NDArray[np.floating]
"""Any floating dtype; the kernels are dtype-agnostic on the target axis."""

_PRECISION_CAP = 1e30
"""Hard ceiling on any RLS precision entry: keeps runaway states finite.

Disclosed numerical guard: the lab's diagonal cap bounds each row/column
scale, but off-diagonal entries can still ramp when the denominator lands on
its floor. The clip is a no-op in normal operation - healthy state stays
orders of magnitude below.
"""


_HYPOT_LO = 1e-150
_HYPOT_HI = 1e150
"""Range in which ``a*a + b*b`` cannot overflow or lose its operands to underflow."""


def safe_hypot(a: float, b: float) -> float:
    """``sqrt(a*a + b*b)`` without intermediate overflow/underflow, bit-identical to the
    Numba and C++20 twins. Inside ``[_HYPOT_LO, _HYPOT_HI]`` it is the plain expression;
    outside it the operands are scaled by the larger magnitude first. ``math.hypot`` is not
    used because libm implementations differ in the last bit."""
    aa = abs(a)
    bb = abs(b)
    m = aa if aa > bb else bb
    if m > _HYPOT_LO and m < _HYPOT_HI:
        return math.sqrt(a * a + b * b)
    if m == 0.0 or not math.isfinite(m):
        return math.sqrt(a * a + b * b)
    ra = a / m
    rb = b / m
    return m * math.sqrt(ra * ra + rb * rb)


def knot_interp(
    delta_t: float, knots: FloatingArray, origin: float, values: FloatingArray
) -> float:
    """Piecewise-linear value at ``delta_t`` over knots ``(0, *knots)`` with values
    ``(origin, *values)``, for ``0 <= delta_t <= knots[-1]``.

    Fixed IEEE operation order, identical to the C++20 port. ``np.interp`` is not used
    because its ``slope * (x - x0) + y0`` may or may not be fused into an FMA depending
    on how numpy was built, which makes its last bit platform-dependent.
    """
    if delta_t == 0.0:
        return origin
    prev_t = 0.0
    prev_v = origin
    result = origin
    for i in range(len(knots)):
        k_t = float(knots[i])
        k_v = float(values[i])
        if delta_t <= k_t:
            frac = (delta_t - prev_t) / (k_t - prev_t)
            return prev_v + frac * (k_v - prev_v)
        prev_t = k_t
        prev_v = k_v
        result = k_v
    return result


def dot(weights: FloatingArray, features: FloatingArray) -> float:
    """Field-ordered dot product with ascending sequential accumulation."""
    total = 0.0
    for i in range(len(features)):
        fi = features[i]
        if fi != 0.0:
            total += weights[i] * fi
    return total


def matvec_rows(precision: FloatingArray, features: FloatingArray) -> npt.NDArray[np.float64]:
    """``P @ x`` with each row accumulating over ``x`` in ascending order,
    matching the reference kernels' ``px[a] += P[a, b] * x[b]`` loops.

    Implemented as ascending column accumulation, skipping exact-zero features
    (bit-identical to adding 0.0) without a python double loop over F^2."""
    projection: npt.NDArray[np.float64] = np.zeros(len(features), dtype=np.float64)
    for b in range(len(features)):
        fb = features[b]
        if fb != 0.0:
            projection += fb * precision[:, b]
    return projection


def shrink_precision_diagonal(precision: FloatingArray, cap: float = 1000.0) -> None:
    """Bound the RLS optimizer state after unexcited intervals.

    Scales the ``i``-th row and column so the diagonal never exceeds ``cap``.
    Bounded optimizer state is a disclosed numerical guard: no physical
    covariance claim is made.
    """
    diagonal = np.diag(precision)
    for i in np.flatnonzero(diagonal > cap):
        ratio = np.sqrt(cap / diagonal[i])
        precision[i, :] *= ratio
        precision[:, i] *= ratio


def rls_project(
    precision: FloatingArray,
    features: FloatingArray,
) -> tuple[npt.NDArray[np.float64], float]:
    """Compute shared RLS projection ``P @ x`` and denominator ``1 + x . (P x)``."""
    projection = matvec_rows(precision, features)
    den = 1.0
    for i in range(len(features)):
        fi = features[i]
        if fi != 0.0:
            den += fi * projection[i]
    return projection, max(den, 1e-12)


def rls_update_precision(
    precision: FloatingArray,
    projection: FloatingArray,
    den: float,
    forget: float,
) -> None:
    """Apply one bounded rank-1 RLS precision downdate + forgetting step in place."""
    precision[...] = (precision - np.outer(projection, projection) / den) / forget
    shrink_precision_diagonal(precision)
    np.clip(precision, -_PRECISION_CAP, _PRECISION_CAP, out=precision)


def rls_step(
    weights: FloatingArray,
    precision: FloatingArray,
    features: FloatingArray,
    target: float,
    forget: float,
    error_clip: float | None = None,
    learn_weight: float = 1.0,
) -> None:
    """One recursive-least-squares update, in place.

    ``error_clip`` bounds the innovation (``None`` leaves it unbounded, the
    ensemble ELF path). ``forget`` is the per-update forgetting factor (1.0
    keeps all past samples at full weight). ``learn_weight`` in ``[0, 1]``
    scales the observation weight (``0`` skips the update; ``1`` is standard
    RLS bit-for-bit).

    The optimizer state stays bounded after every update: the diagonal cap
    keeps each row/column scale finite, and the whole-matrix clip keeps
    off-diagonal entries from running away when the denominator lands on its
    floor. The clip is a no-op in normal operation.
    """
    if not (learn_weight > 0.0):  # NaN-safe: NaN or <= 0 skips the update
        return
    if learn_weight >= 1.0:
        projection, den = rls_project(precision, features)
        error = target - dot(weights, features)
        if error_clip is not None:
            error = max(-error_clip, min(error_clip, error))
        weights += projection * (error / den)
        rls_update_precision(precision, projection, den, forget)
        return
    projection = matvec_rows(precision, features)
    q = 0.0
    for i in range(len(features)):
        fi = features[i]
        if fi != 0.0:
            q += fi * projection[i]
    den = max(1.0 + learn_weight * q, 1e-12)
    error = target - dot(weights, features)
    if error_clip is not None:
        error = max(-error_clip, min(error_clip, error))
    weights += projection * (learn_weight * error / den)
    eff_forget = 1.0 - learn_weight * (1.0 - forget)
    precision[...] = (
        precision - np.outer(projection, projection) * (learn_weight / den)
    ) / eff_forget
    shrink_precision_diagonal(precision)
    np.clip(precision, -_PRECISION_CAP, _PRECISION_CAP, out=precision)
