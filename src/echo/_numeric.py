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
from collections.abc import Iterable, Iterator, Mapping, Sized
from fractions import Fraction
from typing import SupportsFloat, cast

import numpy as np
import numpy.typing as npt

from echo._fusion_config import (
    PRECISION_DIAGONAL_CAP,
    REFERENCE_SCALE_FLOOR,
    REFERENCE_SCALE_FRACTION,
)

FloatingArray = npt.NDArray[np.floating]
"""Any floating dtype; the kernels are dtype-agnostic on the target axis."""

_RISK_NORMALIZATION_FLOOR = 1e-12
MIN_GATE_PACKETS = 5
RLS_DENOMINATOR_FLOOR = 1e-12
F32_MAX = float(np.finfo(np.float32).max)
F32_TINY = float(np.finfo(np.float32).tiny)
F64_MAX = float(np.finfo(np.float64).max)
F64_TINY = float(np.finfo(np.float64).tiny)
_F64_MAX_EXP = math.frexp(F64_MAX)[1]
_INTERPOLATION_CANCELLATION = math.sqrt(math.ulp(1.0))
"""A residual this small relative to its anchor can lose half the significant bits."""

# Each signed group number occupies one field of the packed int64 word.
# Historical rows omit the blend, which exists only in the current forecast.
ISSUED_ARMS = 11
SCALE_BITS = 5
SCALE_MASK = (1 << SCALE_BITS) - 1
SCALE_SIGN = 1 << (SCALE_BITS - 1)
SCALE_EXPONENT_STEP = 64
ISSUED_SCALE_MASK = (1 << (ISSUED_ARMS * SCALE_BITS)) - 1
CURRENT_SCALE_MASK = (1 << ((ISSUED_ARMS + 1) * SCALE_BITS)) - 1
_F32_MIN_EXP = math.frexp(F32_TINY)[1]
_TOP_MANTISSA = math.ldexp(F32_MAX, -SCALE_EXPONENT_STEP)
LEARNING_LIMIT = math.sqrt(F64_MAX)
"""Reserve half the float64 exponent range for products in learner updates.

The bounded features, precision entries and reciprocal denominator (at most
1e12) leave ample room even after accumulating a signed 64-bit tick count.
"""
WEIGHT_LIMIT = F64_MAX**0.75
"""Reserve a quarter of the exponent range for feature products and sums.

Even at the precision and innovation ceilings, a 24-coordinate Fourier
projection with width below 2**63 has magnitude below 1e45. The largest
update is therefore below 1e212 and all 2**63 updates fit below this limit.
"""


def require_mapping(*, value: object, field: str) -> None:
    """Reject malformed containers before inspecting their entries."""
    if not isinstance(value, Mapping):
        raise TypeError(f"{field} must be a mapping")


def checked_length(*, value: Sized, field: str, limit: int) -> int:
    """Check the declared size before iterating or allocating for a collection."""
    try:
        size = len(value)
    except (TypeError, OverflowError) as exc:
        raise ValueError(f"invalid {field} length") from exc
    if size > limit:
        raise ValueError(f"{field} length exceeds {limit}")
    return size


def checked_items[T](
    *, value: Iterable[T], field: str, count: int, exact: bool = True
) -> Iterator[T]:
    """Reject a sequence that yields more or fewer elements than its checked length."""
    used = 0
    for item in value:
        if used == count:
            raise ValueError(f"{field} exceeds its checked length")
        used += 1
        yield item
    if exact and used != count:
        raise ValueError(f"{field} shorter than its checked length")


def checked_choice(
    *,
    value: object,
    choices: tuple[str, ...],
    message: str,
    exception_type: type[ValueError] | type[KeyError] = ValueError,
) -> str:
    """Compare the text of a string scalar without invoking array or subclass equality."""
    if isinstance(value, str):
        name = str.__str__(value)
        if name in choices:
            return name
    raise exception_type(message)


def checked_horizon(value: object) -> float:
    """Accept nonnegative finite offsets, including zero-dimensional numeric arrays."""
    try:
        offset = checked_real(value=value, field="horizon", allow_bool=False)
    except ValueError as exc:
        raise ValueError("unsupported horizon") from exc
    if not math.isfinite(offset) or offset < 0.0:
        raise ValueError("unsupported horizon")
    return offset


def checked_bool(*, value: object, field: str) -> bool:
    """Accept only Python and NumPy Boolean scalars, without testing arbitrary truthiness."""
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{field} must be a boolean")
    # The scalar check makes NumPy's dtype parameter irrelevant to conversion.
    return bool(cast(object, value))


def checked_real(value: object, field: str, *, allow_bool: bool = True) -> float:
    """Convert a real scalar, including binary flags. Callers check the allowed range."""
    if isinstance(value, np.ndarray):
        # The element dtype remains unknown until checked at this boundary.
        array = cast(npt.NDArray[np.generic], value)
        if array.ndim != 0 or array.dtype.kind not in "biuf":
            raise ValueError(f"invalid {field}: expected a real scalar")
        value = array[()]
    if not allow_bool and isinstance(value, (bool, np.bool_)):
        raise ValueError(f"invalid {field}: expected a non-Boolean number")
    # NumPy durations are integers by inheritance. Converting complex values
    # directly can discard the imaginary component with only a warning.
    if isinstance(value, np.timedelta64) or not isinstance(
        value, (int, float, np.integer, np.floating, np.bool_)
    ):
        raise ValueError(f"invalid {field}: expected a real scalar")
    try:
        # Every accepted NumPy scalar implements __float__, regardless of dtype width.
        return float(cast(SupportsFloat, value))
    except OverflowError as exc:
        raise ValueError(f"invalid {field}: outside float64 range") from exc


def checked_threshold(*, value: object, field: str) -> float:
    """Keep integer levels exact when comparing them with float64 forecasts."""
    threshold = checked_real(value=value, field=field)
    if not math.isfinite(threshold):
        raise ValueError("invalid query")
    if isinstance(value, np.ndarray):
        # checked_real established that this is a zero-dimensional real array.
        value = cast(npt.NDArray[np.generic], value)[()]
    return value.__index__() if isinstance(value, (int, np.integer)) else threshold


def mixed_risk(
    profile: npt.NDArray[np.float64], fast: npt.NDArray[np.float64], lam: float
) -> float:
    """Blend two relative risks into a scratch profile and return its scale factor.

    At the best fast arm the blend is at most F64_MAX. Temperature is at
    most 0.1 * F64_MAX, so the log-weight floor of -50 makes any score above
    6 * F64_MAX equivalent. Divide all scores and temperature by eight to
    preserve those distinctions without rounding ordinary values differently.
    """
    factor = 0.125
    hot_min = max(float(np.min(profile)), _RISK_NORMALIZATION_FLOOR)
    fast_min = max(float(np.min(fast)), _RISK_NORMALIZATION_FLOOR)
    for k in range(len(profile)):
        own = (1.0 - lam) * float(profile[k])
        other = float(fast[k])
        weighted = lam * other
        relative = weighted / fast_min
        score = (factor * hot_min) * (own / hot_min + relative)
        if not math.isfinite(score) or (
            other > 0.0 and (weighted < F64_TINY or relative < F64_TINY)
        ):
            # The quotient can overflow or underflow before multiplication
            # by hot_min restores its range. Combine binary exponents first.
            share, es = math.frexp(lam)
            risk, er = math.frexp(other)
            hot, eh = math.frexp(factor * hot_min)
            base, eb = math.frexp(fast_min)
            fraction, shift = math.frexp(share * risk * hot / base)
            exponent = es + er + eh - eb + shift
            if fraction > 0.0 and exponent > _F64_MAX_EXP:
                score = F64_MAX
            else:
                score = min(F64_MAX, factor * own + math.ldexp(fraction, exponent))
        profile[k] = score
    return factor


def scale_forecasts(values: npt.NDArray[np.float64]) -> int:
    """Fit up to twelve forecasts into float32 with independent power-of-two units.

    Five bits per arm encode a signed shift in groups of 64 binary exponents.
    The range -15..15 covers all finite float64 inputs including subnormals.
    Zero keeps ordinary float32 rounding. The spare code -16 is invalid.
    """
    if len(values) > ISSUED_ARMS + 1:
        raise ValueError("at most twelve arm values can be encoded")
    code = 0
    for k in range(len(values)):
        value = float(values[k])
        magnitude = abs(value)
        if magnitude == 0.0 or F32_TINY <= magnitude <= F32_MAX:
            continue
        if not math.isfinite(value):
            raise ValueError("forecast must be finite")
        exponent = math.frexp(magnitude)[1]
        base = SCALE_EXPONENT_STEP if magnitude > F32_MAX else _F32_MIN_EXP
        shift = (exponent - base) // SCALE_EXPONENT_STEP
        scaled = math.ldexp(value, -SCALE_EXPONENT_STEP * shift)
        # Rounding the largest finite double up to a power of two would decode
        # to 2**1024. Use the adjacent lower float32 significand instead.
        if shift == SCALE_SIGN - 1 and abs(scaled) > _TOP_MANTISSA:
            scaled = math.copysign(_TOP_MANTISSA, scaled)
        values[k] = scaled
        code |= (shift & SCALE_MASK) << (SCALE_BITS * k)
    return code


def unscale_forecast(value: float, code: int, arm: int) -> float:
    """Recover a physical-unit forecast from a compact issue row."""
    if not code:
        return value
    if arm < 0 or arm > ISSUED_ARMS:
        raise ValueError("invalid forecast arm")
    shift = (code >> (SCALE_BITS * arm)) & SCALE_MASK
    if shift >= SCALE_SIGN:
        shift -= 1 << SCALE_BITS
    return math.ldexp(value, SCALE_EXPONENT_STEP * shift) if shift else value


def valid_forecast_scales(
    *,
    values: npt.NDArray[np.float32],
    codes: npt.NDArray[np.int64],
    arm: int,
    binary: npt.NDArray[np.bool_],
) -> bool:
    """Check that each scaled significand can represent a finite forecast."""
    shifts = (codes >> (arm * SCALE_BITS)) & SCALE_MASK
    scaled = shifts != 0
    if not np.any(scaled):
        return True
    if np.any(shifts == SCALE_SIGN) or np.any((shifts > 0) & (shifts < SCALE_SIGN) & binary):
        return False
    groups = shifts[scaled]
    groups[groups >= SCALE_SIGN] -= 1 << SCALE_BITS
    stored = np.abs(values[scaled].astype(np.float64))
    # Include the endpoints, since float32 rounding can reach a power of two.
    # At the float64 subnormal limit a unit must preserve every stored bit.
    exponents = SCALE_EXPONENT_STEP * groups
    with np.errstate(over="ignore", under="ignore"):
        decoded = np.ldexp(stored, exponents)
        exact = np.ldexp(decoded, -exponents) == stored
    valid = np.where(
        groups > 0,
        (stored >= 2.0 ** (SCALE_EXPONENT_STEP - 1))
        & (stored <= 2.0 ** (2 * SCALE_EXPONENT_STEP - 1))
        & (decoded >= F32_MAX),
        (stored >= F32_TINY)
        & (stored <= math.ldexp(F32_TINY, SCALE_EXPONENT_STEP))
        & (decoded <= F32_TINY),
    )
    return bool(np.all(valid & exact & np.isfinite(decoded) & (decoded > 0)))


def sample_median(values: npt.NDArray[np.float64], center: float | None = None) -> float:
    """Median of a short nonempty sample, even when two central values sum to infinity."""
    if center is None:
        ordered = np.sort(values)
    else:
        ordered = np.empty(len(values))
        for k in range(len(values)):
            ordered[k] = min(F64_MAX, abs(float(values[k]) - center))
        ordered.sort()
    mid = len(values) // 2
    hi = float(ordered[mid])
    if len(values) % 2:
        return hi
    lo = float(ordered[mid - 1])
    if abs(hi) > F64_MAX / 2 or abs(lo) > F64_MAX / 2:
        return 0.5 * lo + 0.5 * hi
    return 0.5 * (lo + hi)


def seasonal_change(anchor: float, level: float, base: float) -> float:
    """Preserve the normal addition order unless its intermediate sum overflows."""
    total = anchor + level
    result = total - base if math.isfinite(total) else anchor + (level - base)
    return min(F64_MAX, max(-F64_MAX, result))


def observation_scale(value: float) -> float:
    """Initial scale for a finite admitted reading or a robust seed location."""
    return max(REFERENCE_SCALE_FRACTION * abs(float(value)), REFERENCE_SCALE_FLOOR)


def normalized_delta(value: float, reference: float, scale: float) -> float:
    """Scale before subtracting only when an opposite-sign difference overflows."""
    value, reference, scale = float(value), float(reference), float(scale)
    delta = value - reference
    result = delta / scale if math.isfinite(delta) else value / scale - reference / scale
    return min(F64_MAX, max(-F64_MAX, result))


def normalized_rate(value: float, reference: float, dt: int, scale: float) -> float:
    """Divide a displacement by elapsed time then scale, preserving ordinary rounding."""
    change = value - reference
    if math.isfinite(change):
        return (change / dt) / scale
    return (value / scale - reference / scale) / dt


def scaled_delta(value: float, reference: float, factor: float) -> float:
    """Apply a multiplier to a difference that may exceed the float64 range."""
    value, reference = float(value), float(reference)
    delta = value - reference
    result = factor * delta if math.isfinite(delta) else factor * value - factor * reference
    return min(F64_MAX, max(-F64_MAX, result))


def physical_value(reference: float, scale: float, offset: float) -> float:
    """Retain cancellation with the reference when the scaled offset alone overflows."""
    reference, scale, offset = float(reference), float(scale), float(offset)
    delta = scale * offset
    value = reference + delta if math.isfinite(delta) else (reference / scale + offset) * scale
    return min(F64_MAX, max(-F64_MAX, value))


def equilibrium_support(
    value: float,
    location: float,
    equilibrium: float,
    skill: float,
    radius: float,
    scale: float,
    error: float,
) -> tuple[bool, bool]:
    """Compare peer agreement and movement in common units, including sign reversals."""
    # Halving all distances preserves both tests when a full jump would overflow.
    if max(abs(value), abs(location), abs(equilibrium)) > F64_MAX / 2:
        value *= 0.5
        location *= 0.5
        equilibrium *= 0.5
        radius *= 0.5
        scale *= 0.5
    mae = 3.0 * scale * error
    jump = abs(value - location)
    residual = abs(value - equilibrium)
    movement = abs(equilibrium - location)
    strong = skill >= 0.65 and residual <= max(0.5 * radius, 4.0 * mae) and movement >= 0.5 * jump
    moderate = residual <= max(radius, 5.0 * mae, 0.35 * jump) and movement >= 0.30 * jump
    return strong, moderate


PRECISION_CAP = 1e30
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


def midpoint(low: float, high: float) -> float:
    """Average finite endpoints without overflowing a same-sign sum."""
    total = low + high
    return 0.5 * total if math.isfinite(total) else 0.5 * low + 0.5 * high


def linear_value(start: float, end: float, fraction: float) -> float:
    """Interpolate an interval, preserving each endpoint and the usual operation order."""
    start, end = float(start), float(end)
    if fraction == 0.0:
        return start
    if fraction == 1.0:
        return end
    delta = end - start
    if math.isfinite(delta):
        return start + fraction * delta
    # Opposite-sign endpoints can be further apart than the largest float.
    return (1.0 - fraction) * start + fraction * end


def exponential_tail(*, start: float, limit: float, elapsed: float, tau: float) -> float:
    """Rise from a nonnegative knot to its upper limit without losing a small first step."""
    return linear_value(start=start, end=limit, fraction=-math.expm1(-elapsed / tau))


def brackets_level(start: float, end: float, level: float, sign: float) -> bool:
    """Witness a directional crossing between adjacent samples, excluding gaps."""
    return (
        math.isfinite(start)
        and math.isfinite(end)
        and (start < level <= end if sign > 0 else start > level >= end)
    )


def crossing_fraction(start: float, end: float, level: float) -> float:
    """Locate an attained level in a nonconstant segment, scaling only if needed."""
    delta = end - start
    if math.isfinite(delta):
        return (level - start) / delta
    return (0.5 * level - 0.5 * start) / (0.5 * end - 0.5 * start)


def _exact_segment(*, x: float, x0: float, x1: float, y0: float, y1: float) -> float:
    """Interpolate a finite segment with just one rounding, including mixed int/float data."""
    ratio = (Fraction(x) - Fraction(x0)) / (Fraction(x1) - Fraction(x0))
    return float(Fraction(y0) + (Fraction(y1) - Fraction(y0)) * ratio)


def crossing_time(*, level: float, start: float, end: float, t0: float, t1: float) -> float:
    """Keep integer coordinates exact in the single segment witnessing a crossing."""
    if isinstance(level, int) or isinstance(start, int) or isinstance(t0, int):
        return _exact_segment(x=level, x0=start, x1=end, y0=t0, y1=t1)
    return segment_value(x=level, x0=start, x1=end, y0=t0, y1=t1)


def segment_value(*, x: float, x0: float, x1: float, y0: float, y1: float) -> float:
    """Interpolate an ordinate on a nonconstant, possibly descending x interval.

    A subnormal fraction can lose significant bits before multiplication by
    a large output span. Overflowing spans and cancellation near a zero of
    the segment can also obscure a finite result.
    Keep the ordinary divide, multiply, add order and round just the final
    ordinate for exceptional finite segments.
    """
    if x == x0:
        return y0
    if x == x1:
        return y1
    fraction = crossing_fraction(start=x0, end=x1, level=x)
    result = linear_value(start=y0, end=y1, fraction=fraction)
    if (
        fraction < F64_TINY
        or fraction == 1.0
        or not math.isfinite(x1 - x0)
        or not math.isfinite(y1 - y0)
        or (y0 != 0.0 and abs(result) <= _INTERPOLATION_CANCELLATION * abs(y0))
    ) and all(math.isfinite(v) for v in (x, x0, x1, y0, y1)):
        return _exact_segment(x=x, x0=x0, x1=x1, y0=y0, y1=y1)
    return result


def knot_interp(
    delta_t: float, knots: FloatingArray, origin: float, values: FloatingArray
) -> float:
    """Piecewise-linear value at ``delta_t`` over knots ``(0, *knots)`` with values
    ``(origin, *values)``, for ``0 <= delta_t <= knots[-1]``.

    Fixed IEEE operation order for interior points. ``np.interp`` is not used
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
        if delta_t == k_t:
            return k_v
        if delta_t < k_t:
            return segment_value(x=delta_t, x0=prev_t, x1=k_t, y0=prev_v, y1=k_v)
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


def shrink_precision_diagonal(
    precision: FloatingArray, cap: float = PRECISION_DIAGONAL_CAP
) -> None:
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


def rls_quad(
    precision: FloatingArray,
    features: FloatingArray,
) -> tuple[npt.NDArray[np.float64], float]:
    """Compute shared RLS projection ``P @ x`` and quadratic leverage ``x . (P x)``."""
    projection = matvec_rows(precision, features)
    q = 0.0
    for i in range(len(features)):
        fi = features[i]
        if fi != 0.0:
            q += fi * projection[i]
    return projection, q


def rls_project(
    precision: FloatingArray,
    features: FloatingArray,
) -> tuple[npt.NDArray[np.float64], float]:
    """Compute shared RLS projection ``P @ x`` and denominator ``1 + x . (P x)``."""
    projection, q = rls_quad(precision=precision, features=features)
    return projection, max(1.0 + q, RLS_DENOMINATOR_FLOOR)


def rls_update_precision(
    precision: FloatingArray,
    projection: FloatingArray,
    q: float,
    forget: float,
    learn_weight: float = 1.0,
) -> None:
    """Apply one bounded rank-1 Kulhavý (1987) directional-forgetting RLS precision update.

    Forgets strictly along the excited direction ``x`` (leaving the nullspace
    ``P x = 0`` untouched) so unexcited columns never suffer covariance windup.
    """
    w = 1.0 if learn_weight >= 1.0 else learn_weight
    eff_forget = forget if w >= 1.0 else (1.0 - w * (1.0 - forget))
    if q > RLS_DENOMINATOR_FLOOR and math.isfinite(q):
        den = max(eff_forget + w * q, RLS_DENOMINATOR_FLOOR)
        if math.isfinite(den):
            alpha = (w - (1.0 - eff_forget) / q) / den
            if alpha != 0.0 and math.isfinite(alpha) and bool(np.all(np.isfinite(projection))):
                precision -= np.outer(projection, projection) * alpha
    shrink_precision_diagonal(precision)
    np.clip(precision, -PRECISION_CAP, PRECISION_CAP, out=precision)


def rls_step(
    weights: FloatingArray,
    precision: FloatingArray,
    features: FloatingArray,
    target: float,
    forget: float,
    error_clip: float | None = None,
    learn_weight: float = 1.0,
) -> None:
    """One recursive-least-squares update with Kulhavý (1987) directional forgetting, in place.

    ``error_clip`` bounds the innovation (``None`` leaves it unbounded).
    ``forget`` is the per-update forgetting factor (1.0
    keeps all past samples at full weight). ``learn_weight`` in ``[0, 1]``
    scales the observation weight (``0`` skips the update; ``1`` is full-weight
    directional RLS).

    The optimizer state stays bounded after every update: the diagonal cap
    keeps each row/column scale finite, and the whole-matrix clip keeps
    off-diagonal entries from running away when the denominator lands on its
    floor. The clip is a no-op in normal operation.
    """
    if not (learn_weight > 0.0):  # NaN-safe: NaN or <= 0 skips the update
        return
    w = 1.0 if learn_weight >= 1.0 else learn_weight
    eff_forget = forget if w >= 1.0 else (1.0 - w * (1.0 - forget))
    projection, q = rls_quad(precision=precision, features=features)
    den = max(eff_forget + w * q, RLS_DENOMINATOR_FLOOR)
    error = target - dot(weights=weights, features=features)
    if error_clip is not None:
        error = max(-error_clip, min(error_clip, error))
    weights += projection * ((w * error) / den)
    rls_update_precision(
        precision=precision,
        projection=projection,
        q=q,
        forget=forget,
        learn_weight=w,
    )
