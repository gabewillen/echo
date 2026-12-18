"""Optional pre-admission screening for quantized numeric state channels."""

from __future__ import annotations

import math
import sys
from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from echo._fusion_config import (
    BIN_LAG_HI,
    BIN_LAG_LO,
    CTRL_NOVELTY_HOLD,
    DIST_PRED_RATE_TOL,
    DIST_SCALE_FLOOR,
    MIN_BOUND_MULT,
    MIN_DAMP,
    POS_BLEND_SPAN,
    POS_HI_TIGHT,
    POS_LO_TIGHT,
    RING_SPAN,
    ROLE_CONTROL,
    ROLE_EXOGENOUS,
    ROLE_STATE,
    SHADOW_HORIZON,
    SHADOW_SIGMA_SCALE,
    SHADOW_WARM,
    VEL_LAG,
    WARM_LABELS,
)
from echo._numeric import F64_MAX, normalized_delta
from echo.ensemble import EnsembleForecaster, EnsembleState, IntArray, UInt8Array, can_drive
from echo.fusion import (
    FusionState,
    control_novelty,
    n_rate_features,
)

FloatArray = npt.NDArray[np.float64]

# Estimate resolution periodically, using only accepted reports from the history ring.
_HISTORY = 512
_REFRESH = 128
_MIN_GRID_REPORTS = 96
_MIN_FLAT = 64
_PLATEAU_LOOKBACK = 256
_PEER_WINDOW = 8
_MIN_MOVE_STEPS = 2.5
_REST_RADIUS_STEPS = 0.125  # Allow a quarter-step band around a peer's resting level.
_MAX_JITTER_SPAN_STEPS = 1.0  # Symmetric half-step noise can span a whole step.
_MIN_COVERAGE = 0.8
_MIN_PEER_SUPPORT = 0.9  # fraction of the history supporting a peer vote
_PHASE_STEPS = 5
_GRID_TOL = 1e-6
_DRIFT_LIMIT = 0.25 - _GRID_TOL  # fraction of a learned channel step per tick
# Subtract the readings and the accumulated offset, then compare phases.
_PHASE_ROUNDING_ULPS = 4
_MAX_GRID_DIVISOR = 8  # Maximum candidate increments in a lower-quartile move.
# Beyond this many steps, floating point spacing can exceed the grid tolerance.
_MAX_GRID_STEPS = _GRID_TOL / sys.float_info.epsilon
_SUM_HEADROOM = float(2 * _HISTORY)
_GUARD_COLUMNS = 4
_QUANTUM, _LAST_HELD, _OFFSET, _MISSED = range(_GUARD_COLUMNS)
_EXCITED_FLAT_MIN = 5  # consecutive fresh 1-step repeat intervals for control-verified flatline
_EXCITED_CTRL_Z_MIN = 6.0  # minimum RLS control-weight z-statistic (matches fusion trust gate)
_EXCITED_CTRL_SHARE = (
    0.25  # minimum direct control share of predicted displacement (allows cascaded state coupling)
)
_EXCITED_SIGN_AGREE = 0.8  # minimum fraction of repeat steps agreeing in predicted rate sign
_EXCITED_QUANT_MULT = 2.0  # minimum predicted displacement in native quantization steps
_EXCITED_Z_CRIT = 3.5  # minimum cumulative displacement in calibrated innovation standard errors
_EXCITED_SHADOW_MULT = 2.0  # horizon-scaled shadow-error floor multiplier


def _units(*, peak: float) -> float:
    """Use binary units that leave room for signed differences and history sums."""
    if peak > sys.float_info.max / _SUM_HEADROOM:
        return _SUM_HEADROOM
    if 0.0 < peak < sys.float_info.min:
        return sys.float_info.min
    return 1.0


def _grid_steps(*, changes: FloatArray, q: float) -> FloatArray | None:
    """Decline a grid when a move is too large to resolve its fractional part."""
    if q <= 0.0 or float(np.max(np.abs(changes))) / q > _MAX_GRID_STEPS:
        return None
    return changes / q


def _phase_steps(*, values: FloatArray, q: float, offset: float = 0.0) -> FloatArray | None:
    units = _units(peak=max(float(np.max(np.abs(values))), q))
    return _grid_steps(changes=np.diff(values / units) - offset / units, q=q / units)


def _resolution(values: FloatArray) -> float:
    """Require both repeat readings and frequent moves on one measurement grid."""
    if len(values) < _MIN_GRID_REPORTS:
        return 0.0
    units = _units(peak=float(np.max(np.abs(values))))
    changes = np.abs(np.diff(values / units))
    steps = changes[changes > 0.0]
    if len(steps) < 12 or len(changes) - len(steps) < _PHASE_STEPS:
        return 0.0
    # A typical move may cover several native increments. Test small divisors
    # of an observed lower-quartile move, requiring direct one-step evidence.
    rank = len(steps) // 4
    typical = float(np.partition(steps, rank)[rank])
    for divisor in range(1, _MAX_GRID_DIVISOR + 1):
        q = typical / divisor
        ratios = _grid_steps(changes=steps, q=q)
        if ratios is None:
            return 0.0
        if np.count_nonzero(np.abs(ratios - 1.0) < _GRID_TOL) < _PHASE_STEPS:
            continue
        on_grid = np.abs(ratios - np.rint(ratios)) < _GRID_TOL
        if np.count_nonzero(on_grid) >= 0.9 * len(steps):
            native = q * units
            return native if math.isfinite(native) else 0.0
    return 0.0


def _smoothed_direction(
    *,
    x: FloatArray,
    y: FloatArray,
    xy: float,
    levels: FloatArray,
    reported: float,
    times: npt.NDArray[np.intp],
    width: int,
) -> int:
    """Confirm movement across two recent intervals despite noisy individual reports."""
    # The endpoints are means. Fit and measure the historical error on the
    # same time scale, retaining the original association's sign and strength.
    # Each pair is simultaneous. Only average pairs spanning a dense interval,
    # so a short omission does not invalidate an entire calibration history.
    duration = times[width - 1 :] - times[: 1 - width] + 1
    dense = width >= _MIN_COVERAGE * duration
    if np.count_nonzero(dense) < _MIN_FLAT:
        return 0
    window = np.full(shape=width, fill_value=1.0 / width)
    x_mean = np.convolve(a=x, v=window, mode="valid")[dense]
    y_mean = np.convolve(a=y, v=window, mode="valid")[dense]
    x0, y0 = float(x_mean.mean()), float(y_mean.mean())
    x_mean -= x0
    y_mean -= y0
    xx = x_mean @ x_mean
    cross = x_mean @ y_mean
    if xx <= 0 or cross * xy <= 0 or cross**2 < 0.36 * xx * (y_mean @ y_mean):
        return 0
    slope = float(cross / xx)
    residual = y_mean - x_mean * slope
    # Test each estimate against the historical error of one mean. Both
    # recent intervals must disagree with the reading, so a noisy first
    # interval or a single excursion cannot establish a flatline.
    threshold = max(_MIN_MOVE_STEPS, 2.0 * math.sqrt(float(residual @ residual) / len(residual)))
    first, previous, latest = (levels - x0) * slope + y0
    if min(previous, latest) >= max(first, reported) + threshold:
        return 1
    if max(previous, latest) <= min(first, reported) - threshold:
        return -1
    return 0


def _peer_direction(
    *,
    x: FloatArray,
    target: FloatArray,
    recent: FloatArray,
    reported: float,
    times: npt.NDArray[np.intp],
    prolonged: bool,
) -> int:
    """Project a peer's move into target steps, allowing either sign of association."""
    xx = x @ x
    xy = x @ target
    yy = target @ target
    if xx <= 0 or yy <= 0 or xy**2 < 0.36 * xx * yy:
        return 0
    slope = float(xy / xx)
    before = float(recent[:_PEER_WINDOW].mean())
    after = float(recent[-_PEER_WINDOW:].mean())
    move = (after - before) * slope
    residual = target - x * slope
    residual_rms = math.sqrt(float(residual @ residual) / len(residual))
    # A move compares means of several reports, whose noise is smaller than
    # the single-report residual. A marginal vote needs earlier motion from
    # at least one agreeing peer before it can establish a fault.
    threshold = max(_MIN_MOVE_STEPS, 0.9 * residual_rms)
    sensitive_vote = 0
    if abs(move) >= threshold:
        carried = float((recent[-2 * _PEER_WINDOW : -_PEER_WINDOW].mean() - before) * slope)
        sustained = carried * move > 0 and abs(carried) >= max(
            0.5 * _MIN_MOVE_STEPS, 0.4 * abs(move)
        )
        # The established high-separation vote retains its own route. For a
        # mixed vote, only a peer with sustained motion can anchor a weaker one.
        if abs(move) >= max(_MIN_MOVE_STEPS, 2.0 * residual_rms):
            strength = 4 if sustained else 3
        elif sustained and abs(move) >= max(_MIN_MOVE_STEPS, 1.2 * residual_rms):
            strength = 2
        else:
            strength = 1
        vote = strength if move > 0 else -strength
        if strength >= 3:
            return vote
        sensitive_vote = vote

    if abs(move) >= _MIN_MOVE_STEPS:
        # A prior long dwell need not rule out a fault when two separate
        # intervals show the same motion and the earlier mean also disagrees.
        # A broad loss of activity can indicate a real rest.
        normal_rate = np.count_nonzero(np.diff(x)) / (len(x) - 1)
        recent_rate = np.count_nonzero(np.diff(recent)) / (len(recent) - 1)
        prior = float(recent[:-_PEER_WINDOW].mean()) * slope - reported
        previous = float(recent[-2 * _PEER_WINDOW : -_PEER_WINDOW].mean())
        carried = (previous - before) * slope
        # Averaging attenuates independent noise by the square root of the
        # window size. Both moves must clear that noise floor in target steps.
        noise_floor = max(_MIN_MOVE_STEPS, residual_rms / math.sqrt(_PEER_WINDOW))
        confirmed = min(abs(move), abs(carried)) >= noise_floor and carried * move > 0
        if (
            (prolonged or confirmed)
            and recent_rate >= 0.5 * normal_rate
            and abs(prior) >= 1
            and prior * move > 0
        ):
            strength = 4 if abs(sensitive_vote) == 2 else 3
            return strength if move > 0 else -strength
        # On exceptional runs retain the original positive association.
        # A sudden excursion needs support from the preceding interval.
        abrupt = abs((after - previous) * slope)
        if (
            prolonged
            and xy > 0
            and recent_rate >= 0.25 * normal_rate
            and ((abs(carried) >= 1.0 and carried * move > 0) or abrupt <= _MIN_MOVE_STEPS)
        ):
            strength = 4 if abs(sensitive_vote) == 2 else 3
            return strength if move > 0 else -strength

    # Two long intervals can show sustained movement when individual
    # reports and even short averages are dominated by jitter.
    for width in (_PEER_WINDOW, _MIN_FLAT // 2):
        if len(recent) < 3 * width:
            break
        levels = np.array(
            [recent[:width].mean(), recent[-2 * width : -width].mean(), recent[-width:].mean()]
        )
        direction = _smoothed_direction(
            x=x, y=target, xy=float(xy), levels=levels, reported=reported, times=times, width=width
        )
        if direction:
            return (4 if sensitive_vote == 2 * direction else 3) * direction
    return sensitive_vote


def _peer_corroboration(
    *,
    x: FloatArray,
    target: FloatArray,
    recent: FloatArray,
    reported: float,
    prolonged: bool,
    strong: bool,
    drift: bool = False,
) -> int:
    """Use a longer peer interval to support, but never establish, a vote."""
    width = _MIN_FLAT // 2
    if len(recent) < 3 * width:
        return 0
    if not prolonged and len(recent) < 2 * _MIN_FLAT:
        # A past comparable dwell makes a short new trend uninformative.
        return 0
    if prolonged and not drift and len(recent) > 2 * _MIN_FLAT:
        # An old level offset can be a genuine resting bias. Once the hold
        # spans two full minimum plateaus, use movement evidence instead.
        return 0
    if drift and len(recent) < 5 * width:
        # Slow drift needs more history than a level departure: five separate
        # intervals keep one transient excursion from supplying both votes.
        return 0
    xx = x @ x
    xy = x @ target
    yy = target @ target
    if xx <= 0 or yy <= 0 or xy**2 < 0.36 * xx * yy:
        return 0
    slope = float(xy / xx)
    residual = target - x * slope
    rms = math.sqrt(float(residual @ residual) / len(residual))
    noise_floor = max(1.0, rms / math.sqrt(width))
    first = float(recent[:width].mean()) * slope
    latest = float(recent[-width:].mean()) * slope
    shift = latest - first
    level = latest - reported
    # After an unusually long plateau, require a departure from the held
    # level. One peer's strong short-window vote needs a full historical
    # residual of separation; the other needs a long-mean deviation. A
    # separately corroborated drift can use a smaller strong-peer departure.
    # Comparable prior dwells call for a sustained change across the plateau.
    level_mode = prolonged and (strong or not drift)
    evidence = level if level_mode else shift
    other = shift if level_mode else level
    threshold = noise_floor
    if prolonged and strong:
        threshold = max(noise_floor, (1.5 if drift else 2.5) * rms)
    if level_mode and strong and not drift:
        # A level-based strong vote must begin on the same side of the held
        # report. A late excursion from a matched initial level is ambiguous.
        initial = first - reported
        if evidence >= threshold and initial < noise_floor:
            return 0
        if evidence <= -threshold and initial > -noise_floor:
            return 0
    if drift and prolonged and not strong:
        # This fallback is for a slow peer still crossing the held level.
        # Once it is already displaced in the vote's direction, require the
        # level-based path to establish independent support instead.
        if evidence > 0 and other > 0:
            return 0
        if evidence < 0 and other < 0:
            return 0
    if evidence >= threshold and other > -noise_floor:
        return 1
    if evidence <= -threshold and other < noise_floor:
        return -1
    return 0


def _rest_radius(*, peer: FloatArray, target: FloatArray, q: float) -> float:
    """Estimate the peer's typical response to one target step from paired reports."""
    # Pair low target levels with high ones, retaining the simultaneous peer
    # reading at each level. Quantized peers need not change on the same tick.
    # Both histories are in safe units. Keep each pair once and require at
    # least one target step so tiny differences cannot inflate the estimate.
    order = np.argsort(a=target, stable=True)
    levels = target[order]
    steps = (levels[::-1] - levels) / q
    moving = steps >= 1.0
    if not np.any(moving):
        return 0.0
    responses = peer[order]
    gains = (responses[::-1] - responses)[moving] / steps[moving]
    return _REST_RADIUS_STEPS * abs(float(np.median(gains)))


def _jitter_span(*, radius: float) -> float:
    """Allow one target increment plus the peer calibration tolerance."""
    return _MAX_JITTER_SPAN_STEPS * (radius / _REST_RADIUS_STEPS) + radius


def _rest_trim(*, count: int) -> int:
    """Reserve a full window at each tail so one departure cannot set its own limit."""
    return max(_PEER_WINDOW, count - math.ceil(_MIN_PEER_SUPPORT * count))


def _rest_core(*, reports: FloatArray, radius: float) -> FloatArray:
    """Separate a short lag or isolated spike from the ordinary spread.

    Check for a sustained shift on the original time axis, before dropping
    any samples. A peer can lag at a boundary while also carrying jitter.
    """
    count = len(reports)
    if count <= 2 * _PEER_WINDOW:
        return reports
    middle = count // 2
    trim = _rest_trim(count=count)
    ordered = np.sort(reports)
    low, high = float(ordered[trim]), float(ordered[-1 - trim])
    half_step = 0.5 * (radius / _REST_RADIUS_STEPS)
    # A one-step departure can carry another half-step of ordinary jitter.
    # A brief excursion farther away can be a lagged response to a prior level.
    # Keep recurrent excursions in the reference range even if they are too
    # sparse to reach the central quantiles. They can coexist with an edge lag.
    distance = np.maximum(ordered[_PEER_WINDOW] - reports, reports - ordered[-1 - _PEER_WINDOW])
    outlier = distance > _jitter_span(radius=radius) + half_step
    edge_lag = bool(outlier[0] or outlier[-1])
    ordinary = np.maximum(low - reports, reports - high) <= half_step + radius
    offset = np.abs(reports - ordered[middle])
    if high - low <= half_step and np.count_nonzero(offset <= radius) > middle:
        # With a dominant resting level, an extreme separated from its nearest
        # neighbor by more than a whole resting band has no independent support.
        if ordered[1] - ordered[0] > 2 * radius:
            outlier |= reports == ordered[0]
        if ordered[-1] - ordered[-2] > 2 * radius:
            outlier |= reports == ordered[-1]
        # A distant boundary level is distinct from adjacent half-step
        # jitter. Allow the calibrated noise band at that transition. An
        # isolated spike inside the rest still needs a closer return.
        ordinary = offset <= half_step + radius if edge_lag else offset < half_step
    if 0 < np.count_nonzero(outlier) < _PEER_WINDOW:
        near = np.flatnonzero(ordinary)
        if np.all(np.diff(near, prepend=-1, append=count) <= _PEER_WINDOW):
            return reports[~outlier]
    return reports


def _balanced_rest(*, centered: FloatArray, radius: float) -> bool:
    """Require a common central level across every overlapping peer window."""
    windows = np.lib.stride_tricks.sliding_window_view(x=centered, window_shape=_PEER_WINDOW)
    # Opposing excursions can cancel within each window even when individual
    # measurements span many steps. Medians also tolerate an unpaired pulse.
    # One complete window at a new level must still stand out at either edge.
    diameter = 2 * radius
    return float(np.ptp(windows.mean(axis=1))) <= diameter or (
        float(np.ptp(np.median(windows, axis=1))) <= diameter
    )


def _jittered_rest(*, reports: FloatArray, radius: float) -> bool:
    """Distinguish bounded measurement noise from a sustained change in level."""
    if radius <= 0.0:
        return False
    reports = _rest_core(reports=reports, radius=radius)
    if len(reports) <= 2 * _PEER_WINDOW:
        return False
    # The midpoint also centers two alternating quantization levels.
    trim = _rest_trim(count=len(reports))
    upper = len(reports) - trim - 1
    middle = len(reports) // 2
    # Reserve one complete departure on each side when looking for recurring
    # excursions. A percentage trim alone can hide both tails of a sparse cycle.
    right = len(reports) - _PEER_WINDOW - 1
    ordered = np.partition(reports, (_PEER_WINDOW, trim, middle, upper, right))
    low = float(ordered[trim])
    span = float(ordered[upper]) - low
    max_span = _jitter_span(radius=radius)
    centered = (reports - low) - span / 2
    if float(ordered[right]) - float(ordered[_PEER_WINDOW]) > max_span:
        return _balanced_rest(centered=centered, radius=radius)
    compact = float(np.ptp(reports)) <= max_span
    jumps = np.abs(np.diff(centered))
    # At this rate even a complete window of motion fits inside the
    # resting tolerance. A slow wave need not reverse during the dwell.
    if compact and float(np.max(jumps)) * _PEER_WINDOW <= radius:
        return True
    # A step near the trough of a slow oscillation can land inside its
    # ordinary range. Look for an exceptional jump that separates two
    # entire adjacent windows, so an isolated spike cannot veto the rest.
    jump_limit = float(np.partition(jumps, upper - 1)[upper - 1]) + radius
    for edge in np.flatnonzero(jumps > jump_limit) + 1:
        if edge < _PEER_WINDOW or len(reports) - edge < _PEER_WINDOW:
            continue
        before = centered[edge - _PEER_WINDOW : edge]
        after = centered[edge : edge + _PEER_WINDOW]
        if before.min() - after.max() > radius or after.min() - before.max() > radius:
            return False
    # Bursts around a dominant resting level can disappear from the trimmed
    # tails. Require a return to the ordinary band inside every window.
    if compact:
        stable = np.abs(reports - ordered[middle]) <= radius
        if np.count_nonzero(stable) > middle:
            near = np.flatnonzero(stable | ((reports >= low) & (reports <= ordered[upper])))
            gaps = np.diff(near, prepend=-1, append=len(reports))
            if np.all(gaps <= _PEER_WINDOW):
                return True
    # For dense noise, require every window mean to stay near the empirical
    # envelope. Limit the influence of an isolated spike.
    band = span / 2 + radius
    bounded = np.clip(centered, -2 * band, 2 * band)
    kernel = np.full(shape=_PEER_WINDOW, fill_value=1.0 / _PEER_WINDOW)
    means = np.convolve(a=bounded, v=kernel, mode="valid")
    return bool(np.all(np.abs(means) <= band))


def _rested(
    *, s: EnsembleState, peer: int, slots: npt.NDArray[np.intp], units: float, radius: float
) -> bool:
    """Allow sub-step noise and isolated excursions during a prior plateau."""
    reports = s.history[slots[s.ages[slots, peer] == 0], peer] / units
    if len(reports) < _PEER_WINDOW or len(reports) < _MIN_COVERAGE * len(slots):
        return False
    # Use an observed median without averaging extreme values. A rare deviation
    # can occur anywhere, even on the first or last report of a common rest.
    middle = len(reports) // 2
    level = np.partition(reports, middle)[middle]
    stable = np.flatnonzero(np.abs(reports - level) <= radius)
    if len(stable) >= _MIN_PEER_SUPPORT * len(reports):
        gaps = np.diff(stable, prepend=-1, append=len(reports))
        if np.all(gaps <= _PEER_WINDOW):
            return True
    return _jittered_rest(reports=reports, radius=radius)


def _paired_coverage(*, common: npt.NDArray[np.bool_]) -> bool:
    """Require broad overlap, allowing regular short omissions across a dense history."""
    count = np.count_nonzero(common)
    if count >= _MIN_PEER_SUPPORT * len(common):
        return True
    if count < _MIN_COVERAGE * len(common):
        return False
    # A slower peer can still support the full history. Require dense pairs
    # in most local windows so a sustained outage cannot qualify this way.
    window = np.ones(shape=_PEER_WINDOW, dtype=np.intp)
    counts = np.convolve(a=common, v=window, mode="valid")
    dense = counts >= _MIN_COVERAGE * _PEER_WINDOW
    return bool(np.count_nonzero(dense) >= _MIN_PEER_SUPPORT * len(dense))


def _flatline_due(*, s: EnsembleState, t: int, peers: npt.NDArray[np.intp]) -> bool:
    """Retry a missed vote when a participant has two consecutive reports again."""
    scheduled = t - t % _PEER_WINDOW
    if t == scheduled:
        return True
    # Both the current and previous ticks must be present to vote. Reconsider
    # only on a return to that cadence, and only if a gap affected the check.
    span = len(s.ages)
    returning = (s.ages[(t - 2) % span, peers] != 0) & (s.last_time[peers] == t - 1)
    if not np.any(returning):
        return False
    return bool(
        np.any(s.ages[scheduled % span, peers]) or np.any(s.ages[(scheduled - 1) % span, peers])
    )


class _Plateau(NamedTuple):
    recent: IntArray
    slots: IntArray
    values: FloatArray
    level: float
    step: float
    prior_dwells: list[IntArray]
    prolonged: bool


def _plateau(*, s: EnsembleState, j: int, t: int, value: float) -> _Plateau | None:
    """Check the target's own cadence and history before considering peer votes."""
    span = len(s.history)
    recent = np.arange(max(0, t - _PLATEAU_LOOKBACK), t) % span
    # Brief reporting gaps provide no evidence either way. Count only actual
    # repeats and discard a run once reporting becomes sparse or stops.
    changed = np.flatnonzero((s.history[recent, j] != value) | (s.ages[recent, j] > _PHASE_STEPS))
    plateau = recent[int(changed[-1]) + 1 :] if len(changed) else recent
    fresh = np.count_nonzero(s.ages[plateau, j] == 0)
    start = t - len(plateau)
    if fresh < _MIN_FLAT or fresh < _MIN_COVERAGE * len(plateau) or start < _REFRESH:
        return None

    slots = np.arange(max(0, start - _HISTORY), start) % span
    slots = slots[s.ages[slots, j] == 0]
    y: FloatArray = s.history[slots, j]
    if len(y) < _REFRESH:
        return None
    units = _units(peak=max(float(np.max(np.abs(y))), abs(value)))
    y = y / units
    value /= units
    steps = np.abs(np.diff(y))
    nonzero = steps[steps > 0]
    # Rate before this run should predict at least a dozen changes during it.
    if len(nonzero) < 16 or len(nonzero) * fresh < 12 * len(steps):
        return None
    # A comparable dwell can indicate recurring saturation or sample-and-hold.
    # Let peers that also rested throughout those dwells distinguish the two.
    edges = np.r_[0, np.flatnonzero(steps) + 1, len(y)]
    runs = np.diff(edges)
    # Include comparable prior dwells (>= 75% of the current plateau) so a
    # coarse quantized register slightly exceeding a recent benign dwell still
    # requires peers to have rested during that prior dwell.
    prior_dwells = [slots[edges[i] : edges[i + 1]] for i in np.flatnonzero(4 * runs >= 3 * fresh)]
    q = float(np.median(nonzero))
    spread = float(np.ptp(y))
    if spread < 4 * q or max(spread, abs(value - float(y[0]))) / q > _MAX_GRID_STEPS:
        return None
    prolonged = bool(fresh >= 4 * int(runs.max()))
    return _Plateau(
        recent=plateau,
        slots=slots,
        values=y,
        level=value,
        step=q,
        prior_dwells=prior_dwells,
        prolonged=prolonged,
    )


def _flatline(
    s: EnsembleState,
    j: int,
    t: int,
    peers: npt.NDArray[np.intp],
    value: float,
) -> bool:
    """Confirm a long plateau against the channel's cadence and co-moving peers."""
    evidence = _plateau(s=s, j=j, t=t, value=value)
    if evidence is None:
        return False
    plateau, slots, y, value, q, prior_dwells, prolonged = evidence
    span = len(s.history)
    up = down = weak_up = weak_down = drift_up = drift_down = 0
    established_up = established_down = sustained_up = sustained_down = 0
    anchored_up = anchored_down = drift_anchored_up = drift_anchored_down = 0
    for k in peers:
        if k == j or s.last_time[k] != t - 1:
            continue
        common = s.ages[slots, k] == 0
        if not _paired_coverage(common=common):
            continue
        paired = slots[common]
        x = s.history[paired, k]
        recent_slots = plateau[s.ages[plateau, k] == 0]
        if len(recent_slots) < _MIN_COVERAGE * len(plateau):
            continue
        observed = s.history[recent_slots, k]
        units = _units(peak=max(float(np.max(np.abs(x))), float(np.max(np.abs(observed)))))
        x = x / units
        if prior_dwells:
            radius = _rest_radius(peer=x, target=y[common], q=q)
            if not all(
                _rested(s=s, peer=int(k), slots=dwell, units=units, radius=radius)
                for dwell in prior_dwells
            ):
                continue
        scale = float(np.ptp(x))
        peer_center = float(x.mean())
        recent_peer = observed / units - peer_center
        if scale <= 0 or float(np.max(np.abs(recent_peer))) / scale > _MAX_GRID_STEPS:
            continue
        center = float(y[common].mean())
        normalized_x = (x - peer_center) / scale
        normalized_target = (y[common] - center) / q
        normalized_recent = recent_peer / scale
        normalized_reported = (value - center) / q
        direction = _peer_direction(
            x=normalized_x,
            target=normalized_target,
            recent=normalized_recent,
            reported=normalized_reported,
            times=(paired - paired[0]) % span,
            prolonged=prolonged,
        )
        up += direction > 0
        down += direction < 0
        established_up += direction >= 3
        established_down += direction <= -3
        sustained_up += direction in (2, 4)
        sustained_down += direction in (-2, -4)
        corroboration = _peer_corroboration(
            x=normalized_x,
            target=normalized_target,
            recent=normalized_recent,
            reported=normalized_reported,
            prolonged=prolonged,
            strong=bool(direction),
        )
        weak_up += corroboration > 0
        weak_down += corroboration < 0
        anchored_up += direction >= 2 and corroboration > 0
        anchored_down += direction <= -2 and corroboration < 0
        if prolonged:
            drift_support = _peer_corroboration(
                x=normalized_x,
                target=normalized_target,
                recent=normalized_recent,
                reported=normalized_reported,
                prolonged=True,
                strong=bool(direction),
                drift=True,
            )
            drift_up += drift_support > 0
            drift_down += drift_support < 0
            drift_anchored_up += direction >= 2 and drift_support > 0
            drift_anchored_down += direction <= -2 and drift_support < 0
    # Neutral peers cannot cancel two agreeing estimates. Opposing votes can.
    return (
        (up >= 2 and up > down and (established_up >= 2 or sustained_up >= 1))
        or (down >= 2 and down > up and (established_down >= 2 or sustained_down >= 1))
    ) or (
        (anchored_up >= 1 and down == 0 and weak_up >= 2 and weak_down == 0)
        or (anchored_down >= 1 and up == 0 and weak_down >= 2 and weak_up == 0)
        or (drift_anchored_up >= 1 and down == 0 and drift_up >= 2 and drift_down == 0)
        or (drift_anchored_down >= 1 and up == 0 and drift_down >= 2 and drift_up == 0)
    )


def _grid_supported(*, s: EnsembleState, j: int, now: int, latest: int, q: float) -> bool:
    """Could a past refresh have learned this grid from accepted reports?

    A hold or frozen learning can preserve an earlier grid. Check candidate
    refreshes backwards, stopping where the ring no longer contains enough
    evidence to reconstruct the sample. Retired slots lose their counts too.
    """
    accepted = int(s.packets[j]) - int(s.rejections[j])
    if accepted < _MIN_GRID_REPORTS or q > float(s.high[j]) - float(s.low[j]):
        return False
    span = len(s.ages)
    end = now + 1
    oldest = max(0, end - span)
    for refresh in range(latest - latest % _REFRESH, 0, -_REFRESH):
        # The refresh runs before admission of the report at that tick.
        later = np.arange(max(refresh, oldest), end) % span
        accepted -= int(np.count_nonzero(s.ages[later, j] == 0))
        if accepted < _MIN_GRID_REPORTS:
            return False
        start = max(0, refresh - _HISTORY)
        slots = np.arange(max(start, oldest), refresh) % span
        values = s.history[slots, j][s.ages[slots, j] == 0]
        if start < oldest and accepted > len(values):
            # Some accepted reports have left the ring. Their levels are unknown.
            return True
        # Match the live estimator when very small changes round to zero.
        with np.errstate(under="ignore"):
            if _resolution(values=values) == q:
                return True
        end = refresh
    return False


def _consistent_phase(*, values: FloatArray, q: float, offset: float) -> FloatArray | None:
    """Return native increments only if each transition carries the offset."""
    steps = _phase_steps(values=values, q=q, offset=offset)
    if steps is None or np.any(np.abs(steps - np.rint(steps)) > _GRID_TOL):
        return None
    return steps


def _drift_pattern(*, steps: FloatArray) -> bool:
    """Require a native hold and a jump after the offset begins."""
    return bool(np.any(np.abs(steps) < 0.5) and np.any(np.abs(steps[1:]) > 0.5))


def _phase_error(*, anchor: float, held: float, q: float, offset: float, elapsed: int) -> float:
    """Distance from the expected phase in native increments."""
    # Reduce the readings separately so a wide subtraction cannot erase
    # the smaller reading. Accumulate the offset in steps to avoid overflow.
    phase = math.remainder(held, q) / q - math.remainder(anchor, q) / q
    return abs(math.remainder(phase - elapsed * (offset / q), 1.0))


def _drift_aligned(
    *, anchor: float, held: float, q: float, offset: float, elapsed: int, limit: float = math.inf
) -> bool:
    """Compare accumulated drift modulo the learned step without overflowing."""
    # Each continuation permits one grid tolerance. Elapsed ticks bound the
    # number of continuations even when intermediate reports were missing.
    scale = max(abs(anchor), abs(held), q) / q
    tolerance = (elapsed - 1) * _GRID_TOL + elapsed * _PHASE_ROUNDING_ULPS * math.ulp(scale)
    tolerance = min(tolerance, limit)
    if tolerance >= 0.5:
        # Every phase lies within half a step of the nearest grid point.
        return True
    error = _phase_error(anchor=anchor, held=held, q=q, offset=offset, elapsed=elapsed)
    return error <= tolerance


def _control_leverage_verified(
    *,
    s: EnsembleState,
    fusion: FusionState,
    roles: UInt8Array,
    j: int,
    input_mask: npt.NDArray[np.bool_] | None = None,
) -> bool:
    """True when at least one control channel has statistically verified rate leverage on ``j``."""
    d = len(roles)
    sc_j = float(s.scale[j])
    if not (sc_j > 0.0 and np.isfinite(s.first[j])):
        return False
    p0 = float(fusion.rate_precision[j, 1 + j, 1 + j])
    if not (p0 > 1e-12):
        return False
    sh_base = (
        float(fusion.shadow_noise[j])
        if float(fusion.shadow_noise[j]) > 0.0
        else float(fusion.shadow_err[j])
    )
    sh_rate = (SHADOW_SIGMA_SCALE * sh_base) / sc_j
    ds_n = (float(fusion.dist_scale[j]) / sc_j) if int(fusion.dist_count[j]) > 0 else 0.0
    sig_n = max(float(fusion.step_speed[j]), ds_n, sh_rate, DIST_SCALE_FLOOR)
    z2_sum = 0.0
    for k in range(d):
        if (
            k != j
            and int(roles[k]) == ROLE_CONTROL
            and can_drive(src_role=ROLE_CONTROL, dst_role=ROLE_STATE)
            and (input_mask is None or bool(input_mask[j, k]))
        ):
            for col in (1 + k, 1 + d + k):
                p_c = float(fusion.rate_precision[j, col, col])
                if p_c > 1e-12 and p_c < 0.75 * p0:
                    z_c = abs(float(fusion.rate_weights[j, col])) / (sig_n * math.sqrt(p_c))
                    z2_sum += z_c * z_c
    return math.sqrt(z2_sum) >= _EXCITED_CTRL_Z_MIN


def _channel_feature_scales(
    *, s: EnsembleState, roles: UInt8Array, binary: npt.NDArray[np.bool_]
) -> tuple[FloatArray, FloatArray]:
    """Per-channel rate feature scale and asinh knee matching :func:`echo.fusion.step`."""
    d = len(roles)
    feat_scale = np.ones(d, dtype=np.float64)
    asinh_knee = np.ones(d, dtype=np.float64)
    for k in range(d):
        if binary[k] or not (np.isfinite(s.first[k]) and s.scale[k] > 0.0):
            continue
        sc_raw = float(s.scale[k])
        fi_raw = float(s.first[k])
        rk = int(roles[k])
        has_lohi = np.isfinite(s.low[k]) and np.isfinite(s.high[k])
        if rk == ROLE_CONTROL:
            cand = min(F64_MAX, float(s.high[k]) - float(s.low[k])) if has_lohi else 0.0
            feat_scale[k] = cand if cand > sc_raw else sc_raw
        elif rk == ROLE_EXOGENOUS:
            cand = min(F64_MAX, float(s.high[k]) - float(s.low[k])) / 3.0 if has_lohi else 0.0
            feat_scale[k] = cand if cand > sc_raw else sc_raw
        else:
            fs_k = sc_raw
            knee_k = 1.0
            if has_lohi:
                dev_hi = min(F64_MAX, abs(float(s.high[k]) - fi_raw))
                dev_lo = min(F64_MAX, abs(fi_raw - float(s.low[k])))
                max_dev = dev_hi if dev_hi > dev_lo else dev_lo
                ratio = max_dev / sc_raw
                if ratio > 10.5:
                    ramp_mult = 1.0 + (ratio - 10.5) / 3.0
                    cap_mult = ratio / 6.0
                    fs_mult = cap_mult if cap_mult < ramp_mult else ramp_mult
                    fs_k = sc_raw * fs_mult
                    cand_knee = 2.0 * fs_mult - 1.0
                    knee_k = 3.0 if cand_knee > 3.0 else cand_knee
            feat_scale[k] = fs_k
            asinh_knee[k] = knee_k
    return feat_scale, asinh_knee


def _value_at(
    *,
    s: EnsembleState,
    fusion: FusionState,
    raw: FloatArray,
    t: int,
    tau: int,
    c: int,
) -> float:
    """Return channel ``c``'s live value at tick ``tau`` (``tau <= t``) or ``nan``."""
    if tau < 0:
        return float("nan")
    if tau == t:
        return float(raw[c]) if np.isfinite(raw[c]) else float(fusion.xhat[c])
    rslot = tau % RING_SPAN
    if int(fusion.ring_stamps[rslot]) == tau and np.isfinite(fusion.ring[rslot, c]):
        return float(fusion.ring[rslot, c])
    span = len(s.history)
    if t - tau < span:
        hslot = tau % span
        if int(s.stamps[hslot]) == tau and np.isfinite(s.history[hslot, c]):
            return float(s.history[hslot, c])
    return float("nan")


def _safety_bounds(
    *, s: EnsembleState, fusion: FusionState, j: int, anchor: float
) -> tuple[float, float]:
    """Asymmetric physical safety bounds matching :func:`echo.fusion.step`."""
    sc_j = float(s.scale[j])
    has_lohi = np.isfinite(s.low[j]) and np.isfinite(s.high[j])
    rng_j = (float(s.high[j]) - float(s.low[j])) if has_lohi else 0.0
    lo_mult = 1.0
    hi_mult = 1.0
    if (
        has_lohi
        and rng_j > 0.0
        and int(fusion.rate_labels[j]) >= WARM_LABELS
        and np.isfinite(fusion.obs_mean[j])
    ):
        pos = (float(fusion.obs_mean[j]) - float(s.low[j])) / rng_j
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
    lo_b = float(s.low[j]) - 4.0 * sc_j * lo_mult if np.isfinite(s.low[j]) else anchor - 4.0 * sc_j
    hi_b = (
        float(s.high[j]) + 4.0 * sc_j * hi_mult if np.isfinite(s.high[j]) else anchor + 4.0 * sc_j
    )
    return lo_b, hi_b


def _excited_flatline(
    *,
    s: EnsembleState,
    fusion: FusionState,
    roles: UInt8Array,
    binary: npt.NDArray[np.bool_],
    raw: FloatArray,
    j: int,
    t: int,
    value: float,
    q: float,
    input_mask: npt.NDArray[np.bool_] | None = None,
) -> float | None:
    """Fast control-verified flatline check when verified controls predict clear motion.

    Returns the cumulative model-predicted displacement accumulated over the ``k - 1``
    preceding stuck ticks (``[t - k + 1, t - 1]``) so onset can un-pin ``fusion.xhat[j]``
    before tick ``t``'s silent step, or ``None`` when no excited flatline is established.
    """
    if (
        int(fusion.rate_labels[j]) < WARM_LABELS
        or int(fusion.shadow_count[j]) < SHADOW_WARM
        or int(fusion.dist_count[j]) <= 0
    ):
        return None
    sc_j = float(s.scale[j])
    fi_j = float(s.first[j])
    if not (sc_j > 0.0 and np.isfinite(fi_j)):
        return None

    span = len(s.history)
    max_k = min(t, RING_SPAN - 2)
    if max_k < _EXCITED_FLAT_MIN:
        return None
    k_run = 0
    for m in range(1, max_k + 1):
        slot = (t - m) % span
        if s.ages[slot, j] == 0 and s.history[slot, j] == value:
            k_run = m
        else:
            break
    if k_run < _EXCITED_FLAT_MIN:
        return None
    if not _control_leverage_verified(
        s=s, fusion=fusion, roles=roles, j=j, input_mask=input_mask
    ):
        return None

    d = len(roles)
    nf_r = n_rate_features(d)
    own_pos = nf_r - 1
    feat_scale, asinh_knee = _channel_feature_scales(s=s, roles=roles, binary=binary)
    fs_j = float(feat_scale[j])
    knee_j = float(asinh_knee[j])
    w_j = fusion.rate_weights[j]
    avg_phi = np.zeros(nf_r, dtype=np.float64)
    step_rates: list[float] = []
    dx_pred = 0.0
    dx_ctrl = 0.0
    own_feat = (knee_j / 3.0) * math.asinh(
        normalized_delta(value=value, reference=fi_j, scale=fs_j) / knee_j
    )

    for tau in range(t - k_run + 1, t + 1):
        phi_r = np.zeros(nf_r, dtype=np.float64)
        phi_r[0] = 1.0
        for c in range(d):
            rc = int(roles[c])
            if (
                c == j
                or not can_drive(src_role=rc, dst_role=ROLE_STATE)
                or (input_mask is not None and not bool(input_mask[j, c]))
            ):
                continue
            lv = _value_at(s=s, fusion=fusion, raw=raw, t=t, tau=tau, c=c)
            if not math.isfinite(lv):
                continue
            if binary[c]:
                phi_r[1 + c] = lv
                bsum = 0.0
                bcnt = 0
                for lag in range(BIN_LAG_LO, BIN_LAG_HI + 1):
                    blv = _value_at(s=s, fusion=fusion, raw=raw, t=t, tau=tau - lag, c=c)
                    if math.isfinite(blv):
                        bsum += blv
                        bcnt += 1
                phi_r[1 + d + c] = (bsum / bcnt) if bcnt > 0 else lv
            elif np.isfinite(s.first[c]) and s.scale[c] > 0.0:
                fs_c = float(feat_scale[c])
                fi_c = float(s.first[c])
                prev_lv = _value_at(s=s, fusion=fusion, raw=raw, t=t, tau=tau - VEL_LAG, c=c)
                if rc == ROLE_CONTROL:
                    phi_r[1 + c] = 3.0 * math.asinh(
                        normalized_delta(value=lv, reference=fi_c, scale=fs_c) / 3.0
                    )
                    if math.isfinite(prev_lv):
                        phi_r[1 + d + c] = math.asinh(
                            normalized_delta(value=lv, reference=prev_lv, scale=fs_c)
                        )
                else:
                    ps_c = fs_c if rc == ROLE_EXOGENOUS else float(s.scale[c])
                    if (
                        abs(fi_c - fi_j) <= 10.0 * sc_j
                        and ps_c <= 5.0 * sc_j
                        and sc_j <= 5.0 * ps_c
                    ):
                        phi_r[1 + c] = (
                            math.asinh(normalized_delta(value=lv, reference=value, scale=sc_j))
                            / 3.0
                        )
                    else:
                        knee_c = float(asinh_knee[c])
                        phi_r[1 + c] = (knee_c / 3.0) * math.asinh(
                            normalized_delta(value=lv, reference=fi_c, scale=fs_c) / knee_c
                        )
                    if math.isfinite(prev_lv):
                        phi_r[1 + d + c] = math.asinh(
                            normalized_delta(value=lv, reference=prev_lv, scale=fs_c)
                        )
        phi_r[own_pos] = own_feat
        avg_phi += phi_r

        acc_all = 0.0
        for kk in range(nf_r):
            wk = float(w_j[kk])
            if kk == own_pos and wk > -MIN_DAMP:
                wk = -MIN_DAMP
            acc_all += wk * float(phi_r[kk])
        acc_ctrl = 0.0
        for c in range(d):
            if (
                c != j
                and int(roles[c]) == ROLE_CONTROL
                and can_drive(src_role=ROLE_CONTROL, dst_role=ROLE_STATE)
                and (input_mask is None or bool(input_mask[j, c]))
            ):
                acc_ctrl += float(w_j[1 + c]) * float(phi_r[1 + c])
                acc_ctrl += float(w_j[1 + d + c]) * float(phi_r[1 + d + c])
        r_hat = acc_all * sc_j
        step_rates.append(r_hat)
        dx_pred += r_hat
        dx_ctrl += acc_ctrl * sc_j

    avg_phi /= float(k_run)
    r_u = control_novelty(
        precision=fusion.rate_precision[j],
        avg_phi=avg_phi,
        binary=binary,
        roles=roles,
        obs_mean=fusion.obs_mean,
        first=s.first,
        scale=s.scale,
        feat_scale=feat_scale,
        asinh_knee=asinh_knee,
        rj=ROLE_STATE,
        j=j,
        d=d,
        nf_r=nf_r,
        input_mask=input_mask,
    )
    if r_u > CTRL_NOVELTY_HOLD:
        return None

    # 1. Unidirectional active control drive
    if dx_pred == 0.0 or dx_pred * dx_ctrl <= 0.0:
        return None
    if abs(dx_ctrl) < _EXCITED_CTRL_SHARE * abs(dx_pred):
        return None
    agree = sum(1 for r_step in step_rates if r_step * dx_pred > 0.0)
    if agree < math.ceil(_EXCITED_SIGN_AGREE * k_run):
        return None

    # 2. Quantization clearance
    if q > 0.0 and abs(dx_pred) < _EXCITED_QUANT_MULT * q:
        return None

    # 3. Statistical significance against calibrated innovation scale and shadow MAE
    sigma0 = max(float(fusion.dist_scale[j]), DIST_SCALE_FLOOR * sc_j)
    shadow_tol = (
        _EXCITED_SHADOW_MULT * (float(k_run) / SHADOW_HORIZON) * float(fusion.shadow_err[j])
    )
    thresh = max(_EXCITED_Z_CRIT * math.sqrt(float(k_run)) * sigma0, shadow_tol)
    if (1.0 - DIST_PRED_RATE_TOL) * abs(dx_pred) < thresh:
        return None

    # 4. Saturation / rail exclusion
    rail_tol = q if q > 0.0 else sigma0
    if np.isfinite(s.high[j]) and dx_pred > 0.0 and value >= float(s.high[j]) - rail_tol:
        return None
    if np.isfinite(s.low[j]) and dx_pred < 0.0 and value <= float(s.low[j]) + rail_tol:
        return None
    # Return displacement accumulated across the k - 1 preceding stuck ticks so
    # fusion.step() adds tick t's silent step on top without double-counting.
    return float(sum(step_rates[:-1]))


def _excited_flatline_supported(
    *,
    s: EnsembleState,
    fusion: FusionState,
    roles: UInt8Array,
    j: int,
    onset: int,
    held: float,
    oldest: int,
    input_mask: npt.NDArray[np.bool_] | None = None,
) -> bool:
    """Validate retained evidence for a fast control-verified flatline hold at ``onset``."""
    if (
        onset < _REFRESH
        or int(fusion.rate_labels[j]) < WARM_LABELS
        or int(fusion.shadow_count[j]) < SHADOW_WARM
        or int(fusion.dist_count[j]) <= 0
        or not _control_leverage_verified(
            s=s, fusion=fusion, roles=roles, j=j, input_mask=input_mask
        )
    ):
        return False
    span = len(s.ages)
    start = max(oldest, onset - _EXCITED_FLAT_MIN)
    if start >= onset:
        return True
    recent = np.arange(start, onset) % span
    if oldest <= onset - _EXCITED_FLAT_MIN and len(recent) < _EXCITED_FLAT_MIN:
        return False
    return bool(np.all(s.history[recent, j] == held) and np.all(s.ages[recent, j] == 0))


def _hold_supported(
    *,
    s: EnsembleState,
    j: int,
    now: int,
    onset: int,
    q: float,
    held: float,
    offset: float,
    missed: int,
    fusion: FusionState | None = None,
    roles: UInt8Array | None = None,
    input_mask: npt.NDArray[np.bool_] | None = None,
) -> bool:
    """Check retained evidence at the first withheld tick, independent of today's peers."""
    span = len(s.ages)
    oldest = max(0, now + 1 - span)
    if offset == 0.0:
        if held != s.last[j]:
            return False
        if q > 0.0 and onset >= _REFRESH + _MIN_FLAT:
            if oldest <= max(0, onset - _PLATEAU_LOOKBACK - _HISTORY):
                if _plateau(s=s, j=j, t=onset, value=held) is not None:
                    return True
            else:
                # Earlier cadence may have expired. Any retained part of the minimum
                # plateau still has to agree with the held level.
                recent = np.arange(max(oldest, onset - _MIN_FLAT), onset) % span
                if bool(
                    np.all(s.history[recent, j] == held)
                    and np.all(s.ages[recent, j] <= _PHASE_STEPS)
                ):
                    return True
        if fusion is not None and roles is not None:
            return _excited_flatline_supported(
                s=s,
                fusion=fusion,
                roles=roles,
                j=j,
                onset=onset,
                held=held,
                oldest=oldest,
                input_mask=input_mask,
            )
        return False

    slots = np.arange(max(oldest, onset - _PHASE_STEPS), onset) % span
    if np.any(s.ages[slots, j] != 0):
        return False
    values = s.history[slots, j]
    first = now - missed == onset
    if first:
        delta = held - float(s.last[j])
        if not math.isfinite(delta) or math.remainder(delta, q) != offset:
            return False
        values = np.append(arr=values, values=held)
    elif not _drift_aligned(
        anchor=float(s.last[j]),
        held=held,
        q=q,
        offset=offset,
        elapsed=now - missed - onset + 1,
    ):
        return False
    # Each continuing hold replaces the original rejected value. The stored
    # offset still applies to the accepted transitions that preceded onset.
    if len(values) < 2:
        return True
    steps = _consistent_phase(values=values, q=q, offset=offset)
    return steps is not None and (not first or _drift_pattern(steps=steps))


class ObservationGuard:
    """Native resolution, most recent hold, drift and missed ticks per slot."""

    def __init__(self, capacity: int) -> None:
        self.state = np.zeros((capacity, _GUARD_COLUMNS))
        self.state[:, _LAST_HELD] = np.nan

    def grown(self, capacity: int) -> ObservationGuard:
        new = ObservationGuard(capacity=capacity)
        new.state[: len(self.state)] = self.state
        return new

    def restore(
        self,
        *,
        state: FloatArray,
        base: EnsembleForecaster,
        last_time: IntArray,
        fusion: FusionState | None = None,
        input_mask: npt.NDArray[np.bool_] | None = None,
    ) -> None:
        """Validate the optional guard against the restored observation clock and slots."""
        if state.dtype != self.state.dtype or state.shape != self.state.shape:
            raise ValueError("invalid observation guard state")
        q, held, offset, missed = state.T
        if (
            not np.isfinite(q).all()
            or np.any(q < 0)
            or np.isinf(held).any()
            or not np.isfinite(offset).all()
            or any(
                not _GRID_TOL * float(q[j]) < abs(float(offset[j])) < _DRIFT_LIMIT * float(q[j])
                for j in np.flatnonzero(offset)
            )
            or np.any(np.isfinite(held) & (offset != 0) & (q <= 0))
            or np.any(np.isnan(held) & ((offset != 0) | (missed != 0)))
            or not np.isin(missed, np.arange(_PHASE_STEPS + 1)).all()
        ):
            raise ValueError("invalid observation guard state")
        registered = set(base.registry.values())
        roles = base.roles
        binary = base.binary
        now = base.count - 1
        for j in np.flatnonzero((q > 0) | np.isfinite(held)):
            # Only a previously observed, eligible slot can have a learned grid or hold.
            last = int(last_time[j])
            active = math.isfinite(float(held[j]))
            onset = last + 1
            if (
                j not in registered
                or binary[j]
                or roles[j] != ROLE_STATE
                or base.timestamp is None
                or now < _REFRESH
                or not 0 <= last <= now
                or not np.isfinite(base.state.last[j])
                or base.state.last_time[j] != last
                or base.state.ages[now % len(base.state.ages), j] != now - last
                or (
                    float(q[j]) > 0.0
                    and not _grid_supported(
                        s=base.state,
                        j=int(j),
                        now=now,
                        latest=onset if active else now,
                        q=float(q[j]),
                    )
                )
            ):
                raise ValueError("invalid observation guard slot")
            if active:
                # The live screen allows subnormal phase increments to round to zero.
                with np.errstate(under="ignore"):
                    if now - last <= missed[j] or not _hold_supported(
                        s=base.state,
                        j=int(j),
                        now=now,
                        onset=onset,
                        q=float(q[j]),
                        held=float(held[j]),
                        offset=float(offset[j]),
                        missed=int(missed[j]),
                        fusion=fusion,
                        roles=roles,
                        input_mask=input_mask,
                    ):
                        raise ValueError("invalid observation guard hold")
        self.state[:] = state

    def clear(self, j: int) -> None:
        self.state[j] = (0.0, np.nan, 0.0, 0.0)

    def fault(self, j: int) -> str | None:
        if np.isnan(self.state[j, _LAST_HELD]) or self.state[j, _MISSED] > 0:
            return None
        return "flatline" if self.state[j, _OFFSET] == 0.0 else "drift"

    def screen(
        self,
        raw: FloatArray,
        t: int,
        s: EnsembleState,
        roles: UInt8Array,
        binary: npt.NDArray[np.bool_],
        learn_weights: FloatArray | None,
        fusion: FusionState | None = None,
        input_mask: npt.NDArray[np.bool_] | None = None,
        guard_while_frozen: bool = False,
    ) -> None:
        """Treat confirmed suspect measurements as omissions for this tick."""
        if t < _REFRESH:
            return
        eligible = (roles == ROLE_STATE) & ~binary
        refresh_eligible = eligible if learn_weights is None else (eligible & (learn_weights > 0))
        if learn_weights is not None and not guard_while_frozen:
            eligible &= learn_weights > 0
        present = np.isfinite(raw)
        peers = np.flatnonzero(eligible & present)
        span = len(s.history)
        active = np.isfinite(self.state[:, _LAST_HELD])
        if t % _REFRESH == 0:
            # The refresh uses previous accepted reports. It must work even
            # when the current packet is missing at every refresh boundary.
            slots = np.arange(max(0, t - _HISTORY), t) % span
            for j in np.flatnonzero(refresh_eligible & ~active & (s.last_time >= 0)):
                values = s.history[slots, j][s.ages[slots, j] == 0]
                q = float(self.state[j, _QUANTUM])
                if q > 0 and len(values) > _PHASE_STEPS:
                    # Keep the old grid while a consistent phase shift is in progress.
                    # Replacing just one peer's grid could hide common movement.
                    recent = _phase_steps(values=values[-(_PHASE_STEPS + 1) :], q=q)
                    if recent is not None:
                        phase = recent - np.rint(recent)
                        if abs(float(phase[-1])) > _GRID_TOL and np.ptp(phase) <= _GRID_TOL:
                            continue
                self.state[j, _QUANTUM] = _resolution(values=values)
        # Compute all decisions before editing raw, independent of channel order.
        check_flatlines = len(peers) >= 3 and _flatline_due(s=s, t=t, peers=peers)
        held: dict[int, float] = {}
        reanchor: dict[int, float] = {}
        drifting: set[int] = set()
        for slot in peers:
            j = int(slot)
            v = float(raw[j])
            q, last, offset, missed = (float(x) for x in self.state[j])
            if math.isfinite(last):
                if offset == 0.0:
                    if v == last:
                        held[j] = 0.0
                elif math.ulp(v) >= q:
                    # A report too coarse to encode a native step stays
                    # withheld, but cannot corroborate a peer or set phase.
                    held[j] = offset
                else:
                    # A gap advances the expected phase but still permits
                    # just one report's deviation from the last known phase.
                    if math.ulp(last) < q:
                        error = _phase_error(
                            anchor=last, held=v, q=q, offset=offset, elapsed=int(missed) + 1
                        )
                        if error > _GRID_TOL:
                            continue
                    # Require checkpoint alignment as well. Reduced phases
                    # cost at most one tolerance per tick including onset,
                    # even when a large common origin inflates the ULP bound.
                    elapsed = t - int(s.last_time[j])
                    if _drift_aligned(
                        anchor=float(s.last[j]),
                        held=v,
                        q=q,
                        offset=offset,
                        elapsed=elapsed,
                        limit=elapsed * _GRID_TOL,
                    ):
                        held[j] = offset
                        drifting.add(j)
                continue

            if s.last_time[j] != t - 1:
                continue
            diff = v - float(s.last[j])
            if not math.isfinite(diff):
                continue
            if diff == 0:
                if (
                    q > 0.0
                    and check_flatlines
                    and s.history[(t - _MIN_FLAT) % span, j] == v
                    and _flatline(s=s, j=j, t=t, peers=peers, value=v)
                ):
                    held[j] = 0.0
                elif fusion is not None:
                    dx_hist = _excited_flatline(
                        s=s,
                        fusion=fusion,
                        roles=roles,
                        binary=binary,
                        raw=raw,
                        j=j,
                        t=t,
                        value=v,
                        q=q,
                        input_mask=input_mask,
                    )
                    if dx_hist is not None:
                        held[j] = 0.0
                        reanchor[j] = dx_hist
                continue

            if q <= 0.0:
                continue

            offset = math.remainder(diff, q)
            if abs(offset) <= _GRID_TOL * q:
                continue
            slots = np.arange(t - _PHASE_STEPS, t) % span
            if np.any(s.ages[slots, j] != 0):
                continue
            values = np.append(arr=s.history[slots, j], values=v)
            steps = _consistent_phase(values=values, q=q, offset=offset)
            if steps is None:
                continue
            # Require both a native hold and a native jump after the offset
            # starts. A single level change followed by a smooth ramp is valid.
            # Coordinated movement can have different gains and signs. Even a
            # larger offset on a peer casts doubt on an isolated report fault.
            drifting.add(j)
            if abs(offset) < q * _DRIFT_LIMIT and _drift_pattern(steps=steps):
                held[j] = offset
        # Missing reports clear the public status. Keep the pattern briefly
        # so a channel still drifting on return cannot seed a new live anchor.
        pending = eligible & ~present & active & (self.state[:, _MISSED] < _PHASE_STEPS)
        self.state[pending, _MISSED] += 1
        self.state[~pending, _LAST_HELD:] = (np.nan, 0.0, 0.0)
        for j, offset in held.items():
            if len(drifting) > 1 and j in drifting:
                continue
            held_val = float(raw[j])
            self.state[j, _LAST_HELD] = held_val
            self.state[j, _OFFSET] = offset
            if fusion is not None and j in reanchor:
                lo_b, hi_b = _safety_bounds(s=s, fusion=fusion, j=j, anchor=held_val)
                unpinned = held_val + reanchor[j]
                if math.isfinite(unpinned):
                    if unpinned < lo_b:
                        unpinned = lo_b
                    elif unpinned > hi_b:
                        unpinned = hi_b
                    fusion.xhat[j] = unpinned
            raw[j] = np.nan
