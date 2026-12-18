#pragma once

// Optional pre-admission screening for quantized numeric state channels.
// Zero-heap, freestanding C++20 port of echo._observations.ObservationGuard.
// Attached via optional pointer so MCU builds without observation_guard incur zero RAM overhead.

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

#include "echo/concepts.hpp"
#include "echo/config.hpp"
#include "echo/fusion.hpp"
#include "echo/numeric.hpp"
#include "echo/storage.hpp"

namespace echo::observations {

inline constexpr std::int64_t kHistory = 512;
inline constexpr std::int64_t kRefresh = 128;
inline constexpr std::size_t kMinGridReports = 96u;
inline constexpr std::size_t kMinFlat = 64u;
inline constexpr std::int64_t kPlateauLookback = 256;
inline constexpr std::size_t kPeerWindow = 8u;
inline constexpr double kMinMoveSteps = 2.5;
inline constexpr double kRestRadiusSteps = 0.125;
inline constexpr double kMaxJitterSpanSteps = 1.0;
inline constexpr double kMinCoverage = 0.8;
inline constexpr double kMinPeerSupport = 0.9;
inline constexpr std::size_t kPhaseSteps = 5u;
inline constexpr double kGridTol = 1e-6;
inline constexpr double kDriftLimit = 0.25 - kGridTol;
inline constexpr double kPhaseRoundingUlps = 4.0;
inline constexpr int kMaxGridDivisor = 8;
inline constexpr double kMaxGridSteps = kGridTol / std::numeric_limits<double>::epsilon();
inline constexpr double kSumHeadroom = static_cast<double>(2 * kHistory);
inline constexpr std::size_t kExcitedFlatMin = 5u;
inline constexpr double kExcitedCtrlZMin = 6.0;
inline constexpr double kExcitedCtrlShare = 0.25;
inline constexpr double kExcitedSignAgree = 0.8;
inline constexpr double kExcitedQuantMult = 2.0;
inline constexpr double kExcitedZCrit = 3.5;
inline constexpr double kExcitedShadowMult = 2.0;

enum class ObservationFault : std::uint8_t {
    None = 0,
    Flatline = 1,
    Drift = 2,
};

template <auto Cfg>
struct ObservationGuardState {
    static constexpr std::size_t D = Cfg.capacity;
    // Covers kHistory (512) + kPlateauLookback (256) + kPhaseSteps (5) with power-of-two wrap.
    static constexpr std::size_t kAgeSpan = 1024u;

    std::array<double, D> quantum;
    std::array<double, D> last_held;
    std::array<double, D> offset;
    std::array<std::int32_t, D> missed;
    std::array<std::array<std::uint16_t, D>, kAgeSpan> ages;

    void clear_slot(std::size_t j) noexcept {
        quantum[j] = 0.0;
        last_held[j] = numeric::kNan;
        offset[j] = 0.0;
        missed[j] = 0;
        for (std::size_t s = 0u; s < kAgeSpan; ++s) {
            ages[s][j] = kAgeNan;
        }
    }

    void init() noexcept {
        for (std::size_t j = 0u; j < D; ++j) {
            clear_slot(j);
        }
    }

    [[nodiscard]] ObservationFault fault(std::size_t j) const noexcept {
        if (!numeric::is_finite(last_held[j]) || missed[j] > 0) {
            return ObservationFault::None;
        }
        return (offset[j] == 0.0) ? ObservationFault::Flatline : ObservationFault::Drift;
    }

    [[nodiscard]] std::uint16_t age_at(std::int64_t tick, std::size_t j) const noexcept {
        return ages[static_cast<std::size_t>(tick) & (kAgeSpan - 1u)][j];
    }

    void record_ages(std::int64_t t, const EnsembleHot<Cfg>& ens) noexcept {
        const std::size_t sl = static_cast<std::size_t>(t) & (kAgeSpan - 1u);
        for (std::size_t j = 0u; j < D; ++j) {
            if (numeric::is_finite(ens.last[j])) {
                const std::int64_t age_i = t - static_cast<std::int64_t>(ens.last_time[j]);
                const std::uint16_t age_u16 =
                    (age_i <= 0)
                        ? 0u
                        : ((age_i >= static_cast<std::int64_t>(kAgeMax))
                               ? kAgeMax
                               : static_cast<std::uint16_t>(age_i));
                ages[sl][j] = age_u16;
            } else {
                ages[sl][j] = kAgeNan;
            }
        }
    }
};

namespace detail {

[[nodiscard]] inline double ulp_d(double x) noexcept {
    const double ax = std::fabs(x);
    if (!numeric::is_finite(ax)) return ax;
    if (ax == numeric::kF64Max) {
        return ax - std::nextafter(ax, 0.0);
    }
    return std::nextafter(ax, numeric::kInf) - ax;
}

// In-place heapsort (zero heap, zero recursion, O(n log n) worst case).
inline void heapsort(double* a, std::size_t n) noexcept {
    if (n < 2u) return;
    auto sift_down = [&](std::size_t root, std::size_t end) noexcept {
        while (true) {
            const std::size_t left = 2u * root + 1u;
            if (left >= end) break;
            std::size_t swap_idx = root;
            if (a[swap_idx] < a[left]) swap_idx = left;
            const std::size_t right = left + 1u;
            if (right < end && a[swap_idx] < a[right]) swap_idx = right;
            if (swap_idx == root) break;
            const double tmp = a[root];
            a[root] = a[swap_idx];
            a[swap_idx] = tmp;
            root = swap_idx;
        }
    };
    for (std::size_t start = n / 2u; start-- > 0u;) {
        sift_down(start, n);
    }
    for (std::size_t end = n; end > 1u; --end) {
        const double tmp = a[0];
        a[0] = a[end - 1u];
        a[end - 1u] = tmp;
        sift_down(0u, end - 1u);
    }
}

// Stable argsort via heapsort with index tie-breaking (O(n log n), zero heap).
inline void stable_argsort(const double* vals, std::size_t* order, std::size_t n) noexcept {
    for (std::size_t i = 0u; i < n; ++i) order[i] = i;
    if (n < 2u) return;
    auto less_idx = [&](std::size_t ia, std::size_t ib) noexcept -> bool {
        if (vals[ia] < vals[ib]) return true;
        if (vals[ia] > vals[ib]) return false;
        return ia < ib;
    };
    auto sift_down = [&](std::size_t root, std::size_t end) noexcept {
        while (true) {
            const std::size_t left = 2u * root + 1u;
            if (left >= end) break;
            std::size_t swap_idx = root;
            if (less_idx(order[swap_idx], order[left])) swap_idx = left;
            const std::size_t right = left + 1u;
            if (right < end && less_idx(order[swap_idx], order[right])) swap_idx = right;
            if (swap_idx == root) break;
            const std::size_t tmp = order[root];
            order[root] = order[swap_idx];
            order[swap_idx] = tmp;
            root = swap_idx;
        }
    };
    for (std::size_t start = n / 2u; start-- > 0u;) {
        sift_down(start, n);
    }
    for (std::size_t end = n; end > 1u; --end) {
        const std::size_t tmp = order[0];
        order[0] = order[end - 1u];
        order[end - 1u] = tmp;
        sift_down(0u, end - 1u);
    }
}

[[nodiscard]] inline double median_of_sorted(const double* sorted, std::size_t n) noexcept {
    const std::size_t mid = n / 2u;
    if ((n & 1u) != 0u) return sorted[mid];
    return 0.5 * (sorted[mid - 1u] + sorted[mid]);
}

[[nodiscard]] inline double units_for(double peak) noexcept {
    if (peak > numeric::kF64Max / kSumHeadroom) return kSumHeadroom;
    if (peak > 0.0 && peak < numeric::kF64Tiny) return numeric::kF64Tiny;
    return 1.0;
}

[[nodiscard]] inline bool grid_steps(
    const double* changes,
    std::size_t n,
    double q,
    double* out_ratios
) noexcept {
    if (!(q > 0.0) || n == 0u) return false;
    double max_abs = 0.0;
    for (std::size_t i = 0u; i < n; ++i) {
        const double a = std::fabs(changes[i]);
        if (a > max_abs) max_abs = a;
    }
    if (max_abs / q > kMaxGridSteps) return false;
    for (std::size_t i = 0u; i < n; ++i) {
        out_ratios[i] = changes[i] / q;
    }
    return true;
}

[[nodiscard]] inline bool phase_steps(
    const double* values,
    std::size_t n,
    double q,
    double offset,
    double* out_steps
) noexcept {
    if (n < 2u) return false;
    double peak = q;
    for (std::size_t i = 0u; i < n; ++i) {
        const double a = std::fabs(values[i]);
        if (a > peak) peak = a;
    }
    const double units = units_for(peak);
    const double off_u = offset / units;
    std::array<double, 512> changes{};
    const std::size_t m = n - 1u;
    for (std::size_t i = 0u; i < m; ++i) {
        changes[i] = (values[i + 1u] / units - values[i] / units) - off_u;
    }
    return grid_steps(changes.data(), m, q / units, out_steps);
}

[[nodiscard]] inline double resolution(const double* values, std::size_t n) noexcept {
    if (n < kMinGridReports) return 0.0;
    double peak = 0.0;
    for (std::size_t i = 0u; i < n; ++i) {
        const double a = std::fabs(values[i]);
        if (a > peak) peak = a;
    }
    const double units = units_for(peak);
    std::array<double, 512> steps{};
    std::size_t n_steps = 0u;
    const std::size_t m = n - 1u;
    for (std::size_t i = 0u; i < m; ++i) {
        const double ch = std::fabs(values[i + 1u] / units - values[i] / units);
        if (ch > 0.0) steps[n_steps++] = ch;
    }
    if (n_steps < 12u || (m - n_steps) < kPhaseSteps) return 0.0;
    std::array<double, 512> sorted_steps{};
    for (std::size_t i = 0u; i < n_steps; ++i) sorted_steps[i] = steps[i];
    heapsort(sorted_steps.data(), n_steps);
    const double typical = sorted_steps[n_steps / 4u];

    std::array<double, 512> ratios{};
    for (int divisor = 1; divisor <= kMaxGridDivisor; ++divisor) {
        const double q = typical / static_cast<double>(divisor);
        if (!grid_steps(steps.data(), n_steps, q, ratios.data())) {
            return 0.0;
        }
        std::size_t unit_hits = 0u;
        std::size_t grid_hits = 0u;
        for (std::size_t i = 0u; i < n_steps; ++i) {
            const double r = ratios[i];
            if (std::fabs(r - 1.0) < kGridTol) ++unit_hits;
            if (std::fabs(r - std::rint(r)) < kGridTol) ++grid_hits;
        }
        if (unit_hits < kPhaseSteps) continue;
        if (static_cast<double>(grid_hits) >= 0.9 * static_cast<double>(n_steps)) {
            const double native = q * units;
            return numeric::is_finite(native) ? native : 0.0;
        }
    }
    return 0.0;
}

[[nodiscard]] inline bool consistent_phase(
    const double* values,
    std::size_t n,
    double q,
    double offset,
    double* out_steps
) noexcept {
    if (!phase_steps(values, n, q, offset, out_steps)) return false;
    const std::size_t m = n - 1u;
    for (std::size_t i = 0u; i < m; ++i) {
        if (std::fabs(out_steps[i] - std::rint(out_steps[i])) > kGridTol) return false;
    }
    return true;
}

[[nodiscard]] inline bool drift_pattern(const double* steps, std::size_t m) noexcept {
    bool has_hold = false;
    bool has_jump = false;
    for (std::size_t i = 0u; i < m; ++i) {
        if (std::fabs(steps[i]) < 0.5) has_hold = true;
        if (i >= 1u && std::fabs(steps[i]) > 0.5) has_jump = true;
    }
    return has_hold && has_jump;
}

[[nodiscard]] inline double phase_error(
    double anchor,
    double held,
    double q,
    double offset,
    std::int64_t elapsed
) noexcept {
    const double phase = std::remainder(held, q) / q - std::remainder(anchor, q) / q;
    return std::fabs(std::remainder(phase - static_cast<double>(elapsed) * (offset / q), 1.0));
}

[[nodiscard]] inline bool drift_aligned(
    double anchor,
    double held,
    double q,
    double offset,
    std::int64_t elapsed,
    double limit = numeric::kInf
) noexcept {
    const double peak = numeric::max_d(numeric::max_d(std::fabs(anchor), std::fabs(held)), q);
    const double scale = peak / q;
    double tol = static_cast<double>(elapsed - 1) * kGridTol +
                 static_cast<double>(elapsed) * kPhaseRoundingUlps * ulp_d(scale);
    if (limit < tol) tol = limit;
    if (tol >= 0.5) return true;
    return phase_error(anchor, held, q, offset, elapsed) <= tol;
}

[[nodiscard]] inline int smoothed_direction(
    const double* x,
    const double* y,
    std::size_t n,
    double xy,
    const std::array<double, 3>& levels,
    double reported,
    const std::int64_t* times,
    std::size_t width
) noexcept {
    if (n < width) return 0;
    const std::size_t nw = n - width + 1u;
    std::array<double, 512> x_mean{};
    std::array<double, 512> y_mean{};
    std::size_t nd = 0u;
    const double inv_w = 1.0 / static_cast<double>(width);
    for (std::size_t i = 0u; i < nw; ++i) {
        const std::int64_t duration = times[i + width - 1u] - times[i] + 1;
        if (static_cast<double>(width) >= kMinCoverage * static_cast<double>(duration)) {
            double sx = 0.0;
            double sy = 0.0;
            for (std::size_t k = 0u; k < width; ++k) {
                sx += x[i + k];
                sy += y[i + k];
            }
            x_mean[nd] = sx * inv_w;
            y_mean[nd] = sy * inv_w;
            ++nd;
        }
    }
    if (nd < kMinFlat) return 0;
    double x0 = 0.0;
    double y0 = 0.0;
    for (std::size_t i = 0u; i < nd; ++i) {
        x0 += x_mean[i];
        y0 += y_mean[i];
    }
    x0 /= static_cast<double>(nd);
    y0 /= static_cast<double>(nd);
    double xx = 0.0;
    double cross = 0.0;
    double yy = 0.0;
    for (std::size_t i = 0u; i < nd; ++i) {
        x_mean[i] -= x0;
        y_mean[i] -= y0;
        xx += x_mean[i] * x_mean[i];
        cross += x_mean[i] * y_mean[i];
        yy += y_mean[i] * y_mean[i];
    }
    if (xx <= 0.0 || cross * xy <= 0.0 || cross * cross < 0.36 * xx * yy) return 0;
    const double slope = cross / xx;
    double r2 = 0.0;
    for (std::size_t i = 0u; i < nd; ++i) {
        const double r = y_mean[i] - x_mean[i] * slope;
        r2 += r * r;
    }
    const double threshold = numeric::max_d(kMinMoveSteps, 2.0 * std::sqrt(r2 / static_cast<double>(nd)));
    const double first = (levels[0] - x0) * slope + y0;
    const double previous = (levels[1] - x0) * slope + y0;
    const double latest = (levels[2] - x0) * slope + y0;
    if (numeric::min_d(previous, latest) >= numeric::max_d(first, reported) + threshold) return 1;
    if (numeric::max_d(previous, latest) <= numeric::min_d(first, reported) - threshold) return -1;
    return 0;
}

[[nodiscard]] inline double mean_slice(const double* a, std::size_t start, std::size_t end) noexcept {
    double s = 0.0;
    for (std::size_t i = start; i < end; ++i) s += a[i];
    return s / static_cast<double>(end - start);
}

[[nodiscard]] inline int peer_direction(
    const double* x,
    const double* target,
    std::size_t n,
    const double* recent,
    std::size_t nr,
    double reported,
    const std::int64_t* times,
    bool prolonged
) noexcept {
    double xx = 0.0;
    double xy = 0.0;
    double yy = 0.0;
    for (std::size_t i = 0u; i < n; ++i) {
        xx += x[i] * x[i];
        xy += x[i] * target[i];
        yy += target[i] * target[i];
    }
    if (xx <= 0.0 || yy <= 0.0 || xy * xy < 0.36 * xx * yy) return 0;
    const double slope = xy / xx;
    const double before = mean_slice(recent, 0u, kPeerWindow);
    const double after = mean_slice(recent, nr - kPeerWindow, nr);
    const double move = (after - before) * slope;
    double r2 = 0.0;
    for (std::size_t i = 0u; i < n; ++i) {
        const double r = target[i] - x[i] * slope;
        r2 += r * r;
    }
    const double residual_rms = std::sqrt(r2 / static_cast<double>(n));
    const double threshold = numeric::max_d(kMinMoveSteps, 0.9 * residual_rms);
    int sensitive_vote = 0;
    if (std::fabs(move) >= threshold) {
        const double carried =
            (mean_slice(recent, nr - 2u * kPeerWindow, nr - kPeerWindow) - before) * slope;
        const bool sustained =
            (carried * move > 0.0) &&
            (std::fabs(carried) >= numeric::max_d(0.5 * kMinMoveSteps, 0.4 * std::fabs(move)));
        int strength = 1;
        if (std::fabs(move) >= numeric::max_d(kMinMoveSteps, 2.0 * residual_rms)) {
            strength = sustained ? 4 : 3;
        } else if (sustained && std::fabs(move) >= numeric::max_d(kMinMoveSteps, 1.2 * residual_rms)) {
            strength = 2;
        }
        const int vote = (move > 0.0) ? strength : -strength;
        if (strength >= 3) return vote;
        sensitive_vote = vote;
    }

    if (std::fabs(move) >= kMinMoveSteps) {
        std::size_t nz_x = 0u;
        for (std::size_t i = 0u; i + 1u < n; ++i) {
            if (x[i + 1u] != x[i]) ++nz_x;
        }
        std::size_t nz_r = 0u;
        for (std::size_t i = 0u; i + 1u < nr; ++i) {
            if (recent[i + 1u] != recent[i]) ++nz_r;
        }
        const double normal_rate = static_cast<double>(nz_x) / static_cast<double>(n - 1u);
        const double recent_rate = static_cast<double>(nz_r) / static_cast<double>(nr - 1u);
        const double prior = mean_slice(recent, 0u, nr - kPeerWindow) * slope - reported;
        const double previous = mean_slice(recent, nr - 2u * kPeerWindow, nr - kPeerWindow);
        const double carried = (previous - before) * slope;
        const double noise_floor =
            numeric::max_d(kMinMoveSteps, residual_rms / std::sqrt(static_cast<double>(kPeerWindow)));
        const bool confirmed =
            (numeric::min_d(std::fabs(move), std::fabs(carried)) >= noise_floor) &&
            (carried * move > 0.0);
        if ((prolonged || confirmed) &&
            recent_rate >= 0.5 * normal_rate &&
            std::fabs(prior) >= 1.0 &&
            prior * move > 0.0) {
            const int strength = (std::abs(sensitive_vote) == 2) ? 4 : 3;
            return (move > 0.0) ? strength : -strength;
        }
        const double abrupt = std::fabs((after - previous) * slope);
        if (prolonged &&
            xy > 0.0 &&
            recent_rate >= 0.25 * normal_rate &&
            ((std::fabs(carried) >= 1.0 && carried * move > 0.0) || abrupt <= kMinMoveSteps)) {
            const int strength = (std::abs(sensitive_vote) == 2) ? 4 : 3;
            return (move > 0.0) ? strength : -strength;
        }
    }

    constexpr std::array<std::size_t, 2> kWidths = {kPeerWindow, kMinFlat / 2u};
    for (const std::size_t width : kWidths) {
        if (nr < 3u * width) break;
        const std::array<double, 3> levels = {
            mean_slice(recent, 0u, width),
            mean_slice(recent, nr - 2u * width, nr - width),
            mean_slice(recent, nr - width, nr),
        };
        const int dir = smoothed_direction(x, target, n, xy, levels, reported, times, width);
        if (dir != 0) {
            return ((sensitive_vote == 2 * dir) ? 4 : 3) * dir;
        }
    }
    return sensitive_vote;
}

[[nodiscard]] inline int peer_corroboration(
    const double* x,
    const double* target,
    std::size_t n,
    const double* recent,
    std::size_t nr,
    double reported,
    bool prolonged,
    bool strong,
    bool drift = false
) noexcept {
    constexpr std::size_t width = kMinFlat / 2u;
    if (nr < 3u * width) return 0;
    if (!prolonged && nr < 2u * kMinFlat) return 0;
    if (prolonged && !drift && nr > 2u * kMinFlat) return 0;
    if (drift && nr < 5u * width) return 0;
    double xx = 0.0;
    double xy = 0.0;
    double yy = 0.0;
    for (std::size_t i = 0u; i < n; ++i) {
        xx += x[i] * x[i];
        xy += x[i] * target[i];
        yy += target[i] * target[i];
    }
    if (xx <= 0.0 || yy <= 0.0 || xy * xy < 0.36 * xx * yy) return 0;
    const double slope = xy / xx;
    double r2 = 0.0;
    for (std::size_t i = 0u; i < n; ++i) {
        const double r = target[i] - x[i] * slope;
        r2 += r * r;
    }
    const double rms = std::sqrt(r2 / static_cast<double>(n));
    const double noise_floor = numeric::max_d(1.0, rms / std::sqrt(static_cast<double>(width)));
    const double first = mean_slice(recent, 0u, width) * slope;
    const double latest = mean_slice(recent, nr - width, nr) * slope;
    const double shift = latest - first;
    const double level = latest - reported;
    const bool level_mode = prolonged && (strong || !drift);
    const double evidence = level_mode ? level : shift;
    const double other = level_mode ? shift : level;
    double threshold = noise_floor;
    if (prolonged && strong) {
        threshold = numeric::max_d(noise_floor, (drift ? 1.5 : 2.5) * rms);
    }
    if (level_mode && strong && !drift) {
        const double initial = first - reported;
        if (evidence >= threshold && initial < noise_floor) return 0;
        if (evidence <= -threshold && initial > -noise_floor) return 0;
    }
    if (drift && prolonged && !strong) {
        if (evidence > 0.0 && other > 0.0) return 0;
        if (evidence < 0.0 && other < 0.0) return 0;
    }
    if (evidence >= threshold && other > -noise_floor) return 1;
    if (evidence <= -threshold && other < noise_floor) return -1;
    return 0;
}

[[nodiscard]] inline double rest_radius(
    const double* peer,
    const double* target,
    std::size_t n,
    double q
) noexcept {
    std::array<std::size_t, 512> order{};
    stable_argsort(target, order.data(), n);
    std::array<double, 512> gains{};
    std::size_t ng = 0u;
    for (std::size_t i = 0u; i < n; ++i) {
        const std::size_t lo_i = order[i];
        const std::size_t hi_i = order[n - 1u - i];
        const double steps = (target[hi_i] - target[lo_i]) / q;
        if (steps >= 1.0) {
            gains[ng++] = (peer[hi_i] - peer[lo_i]) / steps;
        }
    }
    if (ng == 0u) return 0.0;
    heapsort(gains.data(), ng);
    return kRestRadiusSteps * std::fabs(median_of_sorted(gains.data(), ng));
}

[[nodiscard]] inline double jitter_span(double radius) noexcept {
    return kMaxJitterSpanSteps * (radius / kRestRadiusSteps) + radius;
}

[[nodiscard]] inline std::size_t rest_trim(std::size_t count) noexcept {
    const std::size_t keep =
        static_cast<std::size_t>(std::ceil(kMinPeerSupport * static_cast<double>(count)));
    const std::size_t rem = (count > keep) ? (count - keep) : 0u;
    return (rem > kPeerWindow) ? rem : kPeerWindow;
}

[[nodiscard]] inline std::size_t rest_core(
    const double* reports,
    std::size_t count,
    double radius,
    double* out_core
) noexcept {
    if (count <= 2u * kPeerWindow) {
        for (std::size_t i = 0u; i < count; ++i) out_core[i] = reports[i];
        return count;
    }
    const std::size_t middle = count / 2u;
    const std::size_t trim = rest_trim(count);
    std::array<double, 512> ordered{};
    for (std::size_t i = 0u; i < count; ++i) ordered[i] = reports[i];
    heapsort(ordered.data(), count);
    const double low = ordered[trim];
    const double high = ordered[count - 1u - trim];
    const double half_step = 0.5 * (radius / kRestRadiusSteps);
    const double out_limit = jitter_span(radius) + half_step;

    std::array<bool, 512> outlier{};
    for (std::size_t i = 0u; i < count; ++i) {
        const double dist = numeric::max_d(
            ordered[kPeerWindow] - reports[i], reports[i] - ordered[count - 1u - kPeerWindow]
        );
        outlier[i] = dist > out_limit;
    }
    const bool edge_lag = outlier[0] || outlier[count - 1u];

    std::size_t near_mid = 0u;
    for (std::size_t i = 0u; i < count; ++i) {
        if (std::fabs(reports[i] - ordered[middle]) <= radius) ++near_mid;
    }
    const bool dom_rest = (high - low <= half_step) && (near_mid > middle);
    if (dom_rest) {
        if (ordered[1] - ordered[0] > 2.0 * radius) {
            for (std::size_t i = 0u; i < count; ++i) {
                if (reports[i] == ordered[0]) outlier[i] = true;
            }
        }
        if (ordered[count - 1u] - ordered[count - 2u] > 2.0 * radius) {
            for (std::size_t i = 0u; i < count; ++i) {
                if (reports[i] == ordered[count - 1u]) outlier[i] = true;
            }
        }
    }

    std::size_t n_out = 0u;
    for (std::size_t i = 0u; i < count; ++i) {
        if (outlier[i]) ++n_out;
    }
    if (n_out > 0u && n_out < kPeerWindow) {
        std::int64_t prev_near = -1;
        bool gaps_ok = true;
        for (std::size_t i = 0u; i < count; ++i) {
            bool ord = false;
            if (dom_rest) {
                const double off = std::fabs(reports[i] - ordered[middle]);
                ord = edge_lag ? (off <= half_step + radius) : (off < half_step);
            } else {
                ord = numeric::max_d(low - reports[i], reports[i] - high) <= (half_step + radius);
            }
            if (ord) {
                if (static_cast<std::int64_t>(i) - prev_near > static_cast<std::int64_t>(kPeerWindow)) {
                    gaps_ok = false;
                    break;
                }
                prev_near = static_cast<std::int64_t>(i);
            }
        }
        if (gaps_ok &&
            static_cast<std::int64_t>(count) - prev_near <= static_cast<std::int64_t>(kPeerWindow)) {
            std::size_t m = 0u;
            for (std::size_t i = 0u; i < count; ++i) {
                if (!outlier[i]) out_core[m++] = reports[i];
            }
            return m;
        }
    }
    for (std::size_t i = 0u; i < count; ++i) out_core[i] = reports[i];
    return count;
}

[[nodiscard]] inline bool balanced_rest(
    const double* centered,
    std::size_t n,
    double radius
) noexcept {
    const std::size_t nw = n - kPeerWindow + 1u;
    double mean_lo = numeric::kInf;
    double mean_hi = -numeric::kInf;
    double med_lo = numeric::kInf;
    double med_hi = -numeric::kInf;
    std::array<double, kPeerWindow> win{};
    for (std::size_t i = 0u; i < nw; ++i) {
        double sum = 0.0;
        for (std::size_t k = 0u; k < kPeerWindow; ++k) {
            win[k] = centered[i + k];
            sum += win[k];
        }
        const double m = sum / static_cast<double>(kPeerWindow);
        if (m < mean_lo) mean_lo = m;
        if (m > mean_hi) mean_hi = m;
        const double md = numeric::median_inplace(win.data(), kPeerWindow);
        if (md < med_lo) med_lo = md;
        if (md > med_hi) med_hi = md;
    }
    const double diameter = 2.0 * radius;
    return (mean_hi - mean_lo <= diameter) || (med_hi - med_lo <= diameter);
}

[[nodiscard]] inline bool jittered_rest(
    const double* raw_reports,
    std::size_t raw_n,
    double radius
) noexcept {
    if (!(radius > 0.0)) return false;
    std::array<double, 512> reports{};
    const std::size_t n = rest_core(raw_reports, raw_n, radius, reports.data());
    if (n <= 2u * kPeerWindow) return false;
    const std::size_t trim = rest_trim(n);
    const std::size_t upper = n - trim - 1u;
    const std::size_t middle = n / 2u;
    const std::size_t right = n - kPeerWindow - 1u;

    std::array<double, 512> ordered{};
    for (std::size_t i = 0u; i < n; ++i) ordered[i] = reports[i];
    heapsort(ordered.data(), n);
    const double low = ordered[trim];
    const double span = ordered[upper] - low;
    const double max_span = jitter_span(radius);

    std::array<double, 512> centered{};
    for (std::size_t i = 0u; i < n; ++i) {
        centered[i] = (reports[i] - low) - 0.5 * span;
    }
    if (ordered[right] - ordered[kPeerWindow] > max_span) {
        return balanced_rest(centered.data(), n, radius);
    }
    const bool compact = (ordered[n - 1u] - ordered[0]) <= max_span;

    std::array<double, 512> jumps{};
    double max_jump = 0.0;
    for (std::size_t i = 0u; i + 1u < n; ++i) {
        const double j = std::fabs(centered[i + 1u] - centered[i]);
        jumps[i] = j;
        if (j > max_jump) max_jump = j;
    }
    if (compact && max_jump * static_cast<double>(kPeerWindow) <= radius) {
        return true;
    }
    std::array<double, 512> sorted_jumps{};
    for (std::size_t i = 0u; i + 1u < n; ++i) sorted_jumps[i] = jumps[i];
    heapsort(sorted_jumps.data(), n - 1u);
    const double jump_limit = sorted_jumps[upper - 1u] + radius;
    for (std::size_t i = 0u; i + 1u < n; ++i) {
        if (jumps[i] > jump_limit) {
            const std::size_t edge = i + 1u;
            if (edge < kPeerWindow || (n - edge) < kPeerWindow) continue;
            double b_min = numeric::kInf, b_max = -numeric::kInf;
            double a_min = numeric::kInf, a_max = -numeric::kInf;
            for (std::size_t k = edge - kPeerWindow; k < edge; ++k) {
                if (centered[k] < b_min) b_min = centered[k];
                if (centered[k] > b_max) b_max = centered[k];
            }
            for (std::size_t k = edge; k < edge + kPeerWindow; ++k) {
                if (centered[k] < a_min) a_min = centered[k];
                if (centered[k] > a_max) a_max = centered[k];
            }
            if (b_min - a_max > radius || a_min - b_max > radius) return false;
        }
    }

    if (compact) {
        std::size_t stable_cnt = 0u;
        for (std::size_t i = 0u; i < n; ++i) {
            if (std::fabs(reports[i] - ordered[middle]) <= radius) ++stable_cnt;
        }
        if (stable_cnt > middle) {
            std::int64_t prev_near = -1;
            bool gaps_ok = true;
            for (std::size_t i = 0u; i < n; ++i) {
                const bool is_near =
                    (std::fabs(reports[i] - ordered[middle]) <= radius) ||
                    (reports[i] >= low && reports[i] <= ordered[upper]);
                if (is_near) {
                    if (static_cast<std::int64_t>(i) - prev_near > static_cast<std::int64_t>(kPeerWindow)) {
                        gaps_ok = false;
                        break;
                    }
                    prev_near = static_cast<std::int64_t>(i);
                }
            }
            if (gaps_ok &&
                static_cast<std::int64_t>(n) - prev_near <= static_cast<std::int64_t>(kPeerWindow)) {
                return true;
            }
        }
    }

    const double band = 0.5 * span + radius;
    const double inv_w = 1.0 / static_cast<double>(kPeerWindow);
    const std::size_t nw = n - kPeerWindow + 1u;
    for (std::size_t i = 0u; i < nw; ++i) {
        double sum = 0.0;
        for (std::size_t k = 0u; k < kPeerWindow; ++k) {
            sum += numeric::clamp_d(centered[i + k], -2.0 * band, 2.0 * band);
        }
        if (std::fabs(sum * inv_w) > band) return false;
    }
    return true;
}

template <auto Cfg, HistoryStore<Cfg.capacity> StoreT>
[[nodiscard]] inline bool rested(
    const ObservationGuardState<Cfg>& guard,
    const StoreT& hist,
    std::size_t peer,
    const std::int64_t* ticks,
    std::size_t n_ticks,
    double units,
    double radius
) noexcept {
    std::array<double, 512> reports{};
    std::size_t nr = 0u;
    for (std::size_t i = 0u; i < n_ticks; ++i) {
        if (guard.age_at(ticks[i], peer) == 0u) {
            reports[nr++] = hist.read(ticks[i], peer) / units;
        }
    }
    if (nr < kPeerWindow || static_cast<double>(nr) < kMinCoverage * static_cast<double>(n_ticks)) {
        return false;
    }
    std::array<double, 512> ordered{};
    for (std::size_t i = 0u; i < nr; ++i) ordered[i] = reports[i];
    heapsort(ordered.data(), nr);
    const double level = ordered[nr / 2u];

    std::size_t stable_cnt = 0u;
    std::int64_t prev_st = -1;
    bool gaps_ok = true;
    for (std::size_t i = 0u; i < nr; ++i) {
        if (std::fabs(reports[i] - level) <= radius) {
            ++stable_cnt;
            if (static_cast<std::int64_t>(i) - prev_st > static_cast<std::int64_t>(kPeerWindow)) {
                gaps_ok = false;
            }
            prev_st = static_cast<std::int64_t>(i);
        }
    }
    if (static_cast<double>(stable_cnt) >= kMinPeerSupport * static_cast<double>(nr) &&
        gaps_ok &&
        static_cast<std::int64_t>(nr) - prev_st <= static_cast<std::int64_t>(kPeerWindow)) {
        return true;
    }
    return jittered_rest(reports.data(), nr, radius);
}

[[nodiscard]] inline bool paired_coverage(const bool* common, std::size_t n) noexcept {
    std::size_t count = 0u;
    for (std::size_t i = 0u; i < n; ++i) {
        if (common[i]) ++count;
    }
    if (static_cast<double>(count) >= kMinPeerSupport * static_cast<double>(n)) return true;
    if (static_cast<double>(count) < kMinCoverage * static_cast<double>(n)) return false;
    if (n < kPeerWindow) return false;
    const std::size_t nw = n - kPeerWindow + 1u;
    std::size_t dense = 0u;
    std::size_t win_sum = 0u;
    for (std::size_t k = 0u; k < kPeerWindow; ++k) win_sum += common[k] ? 1u : 0u;
    if (static_cast<double>(win_sum) >= kMinCoverage * static_cast<double>(kPeerWindow)) ++dense;
    for (std::size_t i = 1u; i < nw; ++i) {
        win_sum -= common[i - 1u] ? 1u : 0u;
        win_sum += common[i + kPeerWindow - 1u] ? 1u : 0u;
        if (static_cast<double>(win_sum) >= kMinCoverage * static_cast<double>(kPeerWindow)) ++dense;
    }
    return static_cast<double>(dense) >= kMinPeerSupport * static_cast<double>(nw);
}

template <auto Cfg>
[[nodiscard]] inline bool flatline_due(
    const ObservationGuardState<Cfg>& guard,
    const EnsembleHot<Cfg>& ens,
    std::int64_t t,
    const std::size_t* peers,
    std::size_t n_peers
) noexcept {
    const std::int64_t scheduled = t - (t % static_cast<std::int64_t>(kPeerWindow));
    if (t == scheduled) return true;
    bool any_returning = false;
    for (std::size_t i = 0u; i < n_peers; ++i) {
        const std::size_t p = peers[i];
        if (t >= 2 && guard.age_at(t - 2, p) != 0u &&
            static_cast<std::int64_t>(ens.last_time[p]) == t - 1) {
            any_returning = true;
            break;
        }
    }
    if (!any_returning) return false;
    for (std::size_t i = 0u; i < n_peers; ++i) {
        const std::size_t p = peers[i];
        if (guard.age_at(scheduled, p) != 0u ||
            (scheduled >= 1 && guard.age_at(scheduled - 1, p) != 0u)) {
            return true;
        }
    }
    return false;
}

template <auto Cfg>
[[nodiscard]] inline bool control_leverage_verified(
    const EnsembleHot<Cfg>& ens,
    const FusionHot<Cfg>& fus,
    std::size_t j,
    std::uint8_t rj
) noexcept {
    constexpr std::size_t D = Cfg.capacity;
    const double sc_j = ens.scale[j];
    if (!(sc_j > 0.0) || !numeric::is_finite(ens.first[j])) return false;
    const double p0 = fus.rate_precision[rj].at_upper(1u + j, 1u + j);
    if (!(p0 > 1e-12)) return false;
    const double sh_base = (fus.shadow_noise[rj] > 0.0) ? fus.shadow_noise[rj] : fus.shadow_err[rj];
    const double sh_rate = (fusion::kShadowSigmaScale * sh_base) / sc_j;
    const double ds_n = (fus.dist_count[rj] > 0) ? (fus.dist_scale[rj] / sc_j) : 0.0;
    double sig_n = fus.step_speed[rj];
    if (ds_n > sig_n) sig_n = ds_n;
    if (sh_rate > sig_n) sig_n = sh_rate;
    if (fusion::kDistScaleFloor > sig_n) sig_n = fusion::kDistScaleFloor;
    double z2_sum = 0.0;
    for (std::size_t k = 0u; k < D; ++k) {
        if (k != j && ens.role(k) == ChannelRole::Control &&
            can_drive(ChannelRole::Control, ChannelRole::State) &&
            fus.allows_input(j, k)) {
            const std::array<std::size_t, 2> cols = {1u + k, 1u + D + k};
            for (const std::size_t col : cols) {
                const double p_c = fus.rate_precision[rj].at_upper(col, col);
                if (p_c > 1e-12 && p_c < 0.75 * p0) {
                    const double z_c = std::fabs(fus.rate_weights[rj][col]) / (sig_n * std::sqrt(p_c));
                    z2_sum += z_c * z_c;
                }
            }
        }
    }
    return std::sqrt(z2_sum) >= kExcitedCtrlZMin;
}

template <auto Cfg, HistoryStore<Cfg.capacity> StoreT>
[[nodiscard]] inline double value_at(
    const StoreT& hist,
    const FusionHot<Cfg>& fus,
    std::span<const double, Cfg.capacity> raw,
    std::int64_t t,
    std::int64_t tau,
    std::size_t c
) noexcept {
    constexpr std::size_t RING = Cfg.fusion_ring_span;
    if (tau < 0) return numeric::kNan;
    if (tau == t) return numeric::is_finite(raw[c]) ? raw[c] : fus.xhat[c];
    const std::size_t rslot = static_cast<std::size_t>(tau) % RING;
    if (fus.ring_stamps[rslot] == tau && numeric::is_finite(fus.ring[rslot][c])) {
        return fus.ring[rslot][c];
    }
    if (hist.has_tick(tau)) {
        const double v = hist.read(tau, c);
        if (numeric::is_finite(v)) return v;
    }
    return numeric::kNan;
}

template <auto Cfg>
inline void safety_bounds(
    const EnsembleHot<Cfg>& ens,
    const FusionHot<Cfg>& fus,
    std::size_t j,
    std::uint8_t rj,
    double anchor,
    double& out_lo,
    double& out_hi
) noexcept {
    const double sc_j = ens.scale[j];
    const bool has_lohi = numeric::is_finite(ens.low[j]) && numeric::is_finite(ens.high[j]);
    const double rng_j = has_lohi ? (ens.high[j] - ens.low[j]) : 0.0;
    double lo_mult = 1.0;
    double hi_mult = 1.0;
    if (has_lohi && rng_j > 0.0 && fus.rate_labels[rj] >= fusion::kWarmLabels &&
        numeric::is_finite(fus.obs_mean[rj])) {
        const double pos = numeric::clamp_d((fus.obs_mean[rj] - ens.low[j]) / rng_j, 0.0, 1.0);
        lo_mult = numeric::clamp_d(
            (pos - fusion::kPosLoTight) / fusion::kPosBlendSpan, fusion::kMinBoundMult, 1.0
        );
        hi_mult = numeric::clamp_d(
            (fusion::kPosHiTight - pos) / fusion::kPosBlendSpan, fusion::kMinBoundMult, 1.0
        );
    }
    out_lo = numeric::is_finite(ens.low[j]) ? (ens.low[j] - 4.0 * sc_j * lo_mult) : (anchor - 4.0 * sc_j);
    out_hi = numeric::is_finite(ens.high[j]) ? (ens.high[j] + 4.0 * sc_j * hi_mult) : (anchor + 4.0 * sc_j);
}

template <auto Cfg, HistoryStore<Cfg.capacity> StoreT>
[[nodiscard]] inline bool excited_flatline(
    const ObservationGuardState<Cfg>& guard,
    const EnsembleHot<Cfg>& ens,
    const FusionHot<Cfg>& fus,
    const StoreT& hist,
    std::span<const double, Cfg.capacity> raw,
    std::size_t j,
    std::uint8_t rj,
    std::int64_t t,
    double value,
    double q,
    double& out_dx_hist
) noexcept {
    constexpr std::size_t D = Cfg.capacity;
    constexpr std::size_t NF_R = Cfg.fusion_rate_features();
    constexpr std::size_t OWN_POS = NF_R - 1u;
    constexpr std::size_t RING = Cfg.fusion_ring_span;

    if (fus.rate_labels[rj] < fusion::kWarmLabels ||
        fus.shadow_count[rj] < fusion::kShadowWarm ||
        fus.dist_count[rj] <= 0) {
        return false;
    }
    const double sc_j = ens.scale[j];
    const double fi_j = ens.first[j];
    if (!(sc_j > 0.0) || !numeric::is_finite(fi_j)) return false;

    const std::int64_t max_k = (t < static_cast<std::int64_t>(RING) - 2)
                                   ? t
                                   : (static_cast<std::int64_t>(RING) - 2);
    if (max_k < static_cast<std::int64_t>(kExcitedFlatMin)) return false;

    std::size_t k_run = 0u;
    for (std::int64_t m = 1; m <= max_k; ++m) {
        if (guard.age_at(t - m, j) == 0u && hist.read(t - m, j) == value) {
            k_run = static_cast<std::size_t>(m);
        } else {
            break;
        }
    }
    if (k_run < kExcitedFlatMin) return false;
    if (!control_leverage_verified<Cfg>(ens, fus, j, rj)) return false;

    std::array<double, D> feat_scale{};
    std::array<double, D> asinh_knee{};
    fusion::compute_channel_feature_scales<Cfg>(ens, feat_scale, asinh_knee);
    const double fs_j = feat_scale[j];
    const double knee_j = asinh_knee[j];
    const double own_feat =
        (knee_j / 3.0) * std::asinh(numeric::normalized_delta(value, fi_j, fs_j) / knee_j);

    std::array<double, NF_R> avg_phi{};
    std::array<double, RING> step_rates{};
    std::size_t n_rates = 0u;
    double dx_pred = 0.0;
    double dx_ctrl = 0.0;

    for (std::int64_t tau = t - static_cast<std::int64_t>(k_run) + 1; tau <= t; ++tau) {
        std::array<double, NF_R> phi_r{};
        phi_r[0] = 1.0;
        for (std::size_t c = 0u; c < D; ++c) {
            const ChannelRole rc = ens.role(c);
            if (c == j || !can_drive(rc, ChannelRole::State) || !fus.allows_input(j, c)) continue;
            const double lv = value_at<Cfg>(hist, fus, raw, t, tau, c);
            if (!numeric::is_finite(lv)) continue;
            if (ens.is_binary(c)) {
                phi_r[1u + c] = lv;
                double bsum = 0.0;
                std::size_t bcnt = 0u;
                for (std::int64_t lag = fusion::kBinLagLo; lag <= fusion::kBinLagHi; ++lag) {
                    const double blv = value_at<Cfg>(hist, fus, raw, t, tau - lag, c);
                    if (numeric::is_finite(blv)) {
                        bsum += blv;
                        ++bcnt;
                    }
                }
                phi_r[1u + D + c] = (bcnt > 0u) ? (bsum / static_cast<double>(bcnt)) : lv;
            } else if (numeric::is_finite(ens.first[c]) && ens.scale[c] > 0.0) {
                const double fs_c = feat_scale[c];
                const double fi_c = ens.first[c];
                const double prev_lv = value_at<Cfg>(hist, fus, raw, t, tau - fusion::kVelLag, c);
                if (rc == ChannelRole::Control) {
                    phi_r[1u + c] = 3.0 * std::asinh(numeric::normalized_delta(lv, fi_c, fs_c) / 3.0);
                    if (numeric::is_finite(prev_lv)) {
                        phi_r[1u + D + c] = std::asinh(numeric::normalized_delta(lv, prev_lv, fs_c));
                    }
                } else {
                    const double ps_c = (rc == ChannelRole::Exogenous) ? fs_c : ens.scale[c];
                    if (std::fabs(fi_c - fi_j) <= 10.0 * sc_j &&
                        ps_c <= 5.0 * sc_j &&
                        sc_j <= 5.0 * ps_c) {
                        phi_r[1u + c] = std::asinh(numeric::normalized_delta(lv, value, sc_j)) / 3.0;
                    } else {
                        const double knee_c = asinh_knee[c];
                        phi_r[1u + c] =
                            (knee_c / 3.0) * std::asinh(numeric::normalized_delta(lv, fi_c, fs_c) / knee_c);
                    }
                    if (numeric::is_finite(prev_lv)) {
                        phi_r[1u + D + c] = std::asinh(numeric::normalized_delta(lv, prev_lv, fs_c));
                    }
                }
            }
        }
        phi_r[OWN_POS] = own_feat;
        for (std::size_t kk = 0u; kk < NF_R; ++kk) avg_phi[kk] += phi_r[kk];

        double acc_all = 0.0;
        for (std::size_t kk = 0u; kk < NF_R; ++kk) {
            double wk = fus.rate_weights[rj][kk];
            if (kk == OWN_POS && wk > -fusion::kMinDamp) wk = -fusion::kMinDamp;
            acc_all += wk * phi_r[kk];
        }
        double acc_ctrl = 0.0;
        for (std::size_t c = 0u; c < D; ++c) {
            if (c != j && ens.role(c) == ChannelRole::Control &&
                can_drive(ChannelRole::Control, ChannelRole::State) &&
                fus.allows_input(j, c)) {
                acc_ctrl += fus.rate_weights[rj][1u + c] * phi_r[1u + c];
                acc_ctrl += fus.rate_weights[rj][1u + D + c] * phi_r[1u + D + c];
            }
        }
        const double r_hat = acc_all * sc_j;
        step_rates[n_rates++] = r_hat;
        dx_pred += r_hat;
        dx_ctrl += acc_ctrl * sc_j;
    }

    const double inv_k = 1.0 / static_cast<double>(k_run);
    for (std::size_t kk = 0u; kk < NF_R; ++kk) avg_phi[kk] *= inv_k;
    const double r_u = fusion::control_novelty<Cfg>(
        fus, ens, avg_phi, feat_scale, asinh_knee, j, rj, ChannelRole::State
    );
    if (r_u > fusion::kCtrlNoveltyHold) return false;

    if (dx_pred == 0.0 || dx_pred * dx_ctrl <= 0.0) return false;
    if (std::fabs(dx_ctrl) < kExcitedCtrlShare * std::fabs(dx_pred)) return false;

    std::size_t agree = 0u;
    for (std::size_t i = 0u; i < n_rates; ++i) {
        if (step_rates[i] * dx_pred > 0.0) ++agree;
    }
    const std::size_t min_agree =
        static_cast<std::size_t>(std::ceil(kExcitedSignAgree * static_cast<double>(k_run)));
    if (agree < min_agree) return false;

    if (q > 0.0 && std::fabs(dx_pred) < kExcitedQuantMult * q) return false;

    const double sigma0 = numeric::max_d(fus.dist_scale[rj], fusion::kDistScaleFloor * sc_j);
    const double shadow_tol =
        kExcitedShadowMult *
        (static_cast<double>(k_run) / static_cast<double>(fusion::kShadowHorizon)) *
        fus.shadow_err[rj];
    const double thresh =
        numeric::max_d(kExcitedZCrit * std::sqrt(static_cast<double>(k_run)) * sigma0, shadow_tol);
    if ((1.0 - fusion::kDistPredRateTol) * std::fabs(dx_pred) < thresh) return false;

    const double rail_tol = (q > 0.0) ? q : sigma0;
    if (numeric::is_finite(ens.high[j]) && dx_pred > 0.0 && value >= ens.high[j] - rail_tol) {
        return false;
    }
    if (numeric::is_finite(ens.low[j]) && dx_pred < 0.0 && value <= ens.low[j] + rail_tol) {
        return false;
    }

    double sum_prev = 0.0;
    for (std::size_t i = 0u; i + 1u < n_rates; ++i) sum_prev += step_rates[i];
    out_dx_hist = sum_prev;
    return true;
}

template <auto Cfg, HistoryStore<Cfg.capacity> StoreT>
[[nodiscard]] inline bool flatline(
    const ObservationGuardState<Cfg>& guard,
    const EnsembleHot<Cfg>& ens,
    const StoreT& hist,
    std::size_t j,
    std::int64_t t,
    const std::size_t* peers,
    std::size_t n_peers,
    double value
) noexcept {
    // 1. Plateau evidence
    const std::int64_t win_start = (t > kPlateauLookback) ? (t - kPlateauLookback) : 0;
    std::int64_t plateau_start = win_start;
    for (std::int64_t tk = t - 1; tk >= win_start; --tk) {
        if (hist.read(tk, j) != value || guard.age_at(tk, j) > kPhaseSteps) {
            plateau_start = tk + 1;
            break;
        }
    }
    const std::size_t plateau_len = static_cast<std::size_t>(t - plateau_start);
    std::size_t fresh = 0u;
    for (std::int64_t tk = plateau_start; tk < t; ++tk) {
        if (guard.age_at(tk, j) == 0u) ++fresh;
    }
    if (fresh < kMinFlat ||
        static_cast<double>(fresh) < kMinCoverage * static_cast<double>(plateau_len) ||
        plateau_start < kRefresh) {
        return false;
    }

    const std::int64_t hist_start = (plateau_start > kHistory) ? (plateau_start - kHistory) : 0;
    std::array<std::int64_t, 512> slots{};
    std::array<double, 512> y{};
    std::size_t ny = 0u;
    double peak_y = std::fabs(value);
    for (std::int64_t tk = hist_start; tk < plateau_start; ++tk) {
        if (guard.age_at(tk, j) == 0u) {
            const double v = hist.read(tk, j);
            slots[ny] = tk;
            y[ny] = v;
            const double av = std::fabs(v);
            if (av > peak_y) peak_y = av;
            ++ny;
        }
    }
    if (ny < static_cast<std::size_t>(kRefresh)) return false;

    const double units_y = units_for(peak_y);
    double y_lo = numeric::kInf;
    double y_hi = -numeric::kInf;
    for (std::size_t i = 0u; i < ny; ++i) {
        y[i] /= units_y;
        if (y[i] < y_lo) y_lo = y[i];
        if (y[i] > y_hi) y_hi = y[i];
    }
    const double level = value / units_y;

    std::array<double, 512> nonzero_steps{};
    std::size_t n_nz = 0u;
    // Prior dwell segments (start_idx, len) inside slots[0..ny-1]
    struct DwellRange {
        std::size_t start;
        std::size_t len;
    };
    std::array<DwellRange, 16> prior_dwells{};
    std::size_t n_dwells = 0u;
    std::size_t max_run = 0u;
    std::size_t run_start = 0u;
    for (std::size_t i = 0u; i + 1u < ny; ++i) {
        const double st = std::fabs(y[i + 1u] - y[i]);
        if (st > 0.0) {
            nonzero_steps[n_nz++] = st;
            const std::size_t rlen = (i + 1u) - run_start;
            if (rlen > max_run) max_run = rlen;
            if (rlen * 4u >= fresh * 3u && n_dwells < prior_dwells.size()) {
                prior_dwells[n_dwells++] = {run_start, rlen};
            }
            run_start = i + 1u;
        }
    }
    {
        const std::size_t rlen = ny - run_start;
        if (rlen > max_run) max_run = rlen;
        if (rlen * 4u >= fresh * 3u && n_dwells < prior_dwells.size()) {
            prior_dwells[n_dwells++] = {run_start, rlen};
        }
    }
    if (n_nz < 16u || n_nz * fresh < 12u * (ny - 1u)) return false;

    heapsort(nonzero_steps.data(), n_nz);
    const double q = median_of_sorted(nonzero_steps.data(), n_nz);
    const double spread = y_hi - y_lo;
    if (spread < 4.0 * q ||
        numeric::max_d(spread, std::fabs(level - y[0])) / q > kMaxGridSteps) {
        return false;
    }
    const bool prolonged = (fresh >= 4u * max_run);

    // 2. Peer voting
    int up = 0, down = 0, weak_up = 0, weak_down = 0, drift_up = 0, drift_down = 0;
    int established_up = 0, established_down = 0, sustained_up = 0, sustained_down = 0;
    int anchored_up = 0, anchored_down = 0, drift_anchored_up = 0, drift_anchored_down = 0;

    std::array<bool, 512> common{};
    std::array<double, 512> x{};
    std::array<double, 512> y_common{};
    std::array<std::int64_t, 512> times{};
    std::array<double, 256> observed{};

    for (std::size_t pi = 0u; pi < n_peers; ++pi) {
        const std::size_t k = peers[pi];
        if (k == j || static_cast<std::int64_t>(ens.last_time[k]) != t - 1) continue;
        for (std::size_t i = 0u; i < ny; ++i) {
            common[i] = (guard.age_at(slots[i], k) == 0u);
        }
        if (!paired_coverage(common.data(), ny)) continue;

        std::size_t nr = 0u;
        double peak_x = 0.0;
        for (std::int64_t tk = plateau_start; tk < t; ++tk) {
            if (guard.age_at(tk, k) == 0u) {
                const double vk = hist.read(tk, k);
                observed[nr++] = vk;
                const double av = std::fabs(vk);
                if (av > peak_x) peak_x = av;
            }
        }
        if (static_cast<double>(nr) < kMinCoverage * static_cast<double>(plateau_len)) continue;

        std::size_t np = 0u;
        std::int64_t t0_paired = 0;
        for (std::size_t i = 0u; i < ny; ++i) {
            if (common[i]) {
                if (np == 0u) t0_paired = slots[i];
                const double vk = hist.read(slots[i], k);
                x[np] = vk;
                y_common[np] = y[i];
                times[np] = slots[i] - t0_paired;
                const double av = std::fabs(vk);
                if (av > peak_x) peak_x = av;
                ++np;
            }
        }
        const double units_x = units_for(peak_x);
        for (std::size_t i = 0u; i < np; ++i) x[i] /= units_x;

        if (n_dwells > 0u) {
            const double radius = rest_radius(x.data(), y_common.data(), np, q);
            bool all_rested = true;
            for (std::size_t di = 0u; di < n_dwells; ++di) {
                if (!rested<Cfg>(
                        guard, hist, k, slots.data() + prior_dwells[di].start,
                        prior_dwells[di].len, units_x, radius)) {
                    all_rested = false;
                    break;
                }
            }
            if (!all_rested) continue;
        }

        double x_lo = x[0], x_hi = x[0], x_sum = 0.0, yc_sum = 0.0;
        for (std::size_t i = 0u; i < np; ++i) {
            if (x[i] < x_lo) x_lo = x[i];
            if (x[i] > x_hi) x_hi = x[i];
            x_sum += x[i];
            yc_sum += y_common[i];
        }
        const double scale_x = x_hi - x_lo;
        const double peer_center = x_sum / static_cast<double>(np);
        const double center_y = yc_sum / static_cast<double>(np);

        double max_rp = 0.0;
        std::array<double, 256> norm_recent{};
        for (std::size_t i = 0u; i < nr; ++i) {
            const double rp = observed[i] / units_x - peer_center;
            const double arp = std::fabs(rp);
            if (arp > max_rp) max_rp = arp;
            norm_recent[i] = rp;
        }
        if (!(scale_x > 0.0) || max_rp / scale_x > kMaxGridSteps) continue;

        for (std::size_t i = 0u; i < np; ++i) {
            x[i] = (x[i] - peer_center) / scale_x;
            y_common[i] = (y_common[i] - center_y) / q;
        }
        for (std::size_t i = 0u; i < nr; ++i) {
            norm_recent[i] /= scale_x;
        }
        const double norm_reported = (level - center_y) / q;

        const int dir = peer_direction(
            x.data(), y_common.data(), np, norm_recent.data(), nr, norm_reported, times.data(), prolonged
        );
        if (dir > 0) ++up;
        if (dir < 0) ++down;
        if (dir >= 3) ++established_up;
        if (dir <= -3) ++established_down;
        if (dir == 2 || dir == 4) ++sustained_up;
        if (dir == -2 || dir == -4) ++sustained_down;

        const int corr = peer_corroboration(
            x.data(), y_common.data(), np, norm_recent.data(), nr, norm_reported, prolonged, dir != 0, false
        );
        if (corr > 0) ++weak_up;
        if (corr < 0) ++weak_down;
        if (dir >= 2 && corr > 0) ++anchored_up;
        if (dir <= -2 && corr < 0) ++anchored_down;

        if (prolonged) {
            const int ds = peer_corroboration(
                x.data(), y_common.data(), np, norm_recent.data(), nr, norm_reported, true, dir != 0, true
            );
            if (ds > 0) ++drift_up;
            if (ds < 0) ++drift_down;
            if (dir >= 2 && ds > 0) ++drift_anchored_up;
            if (dir <= -2 && ds < 0) ++drift_anchored_down;
        }
    }

    return ((up >= 2 && up > down && (established_up >= 2 || sustained_up >= 1)) ||
            (down >= 2 && down > up && (established_down >= 2 || sustained_down >= 1))) ||
           ((anchored_up >= 1 && down == 0 && weak_up >= 2 && weak_down == 0) ||
            (anchored_down >= 1 && up == 0 && weak_down >= 2 && weak_up == 0) ||
            (drift_anchored_up >= 1 && down == 0 && drift_up >= 2 && drift_down == 0) ||
            (drift_anchored_down >= 1 && up == 0 && drift_down >= 2 && drift_up == 0));
}

} // namespace detail

template <auto Cfg, HistoryStore<Cfg.capacity> StoreT>
inline void screen(
    ObservationGuardState<Cfg>& guard,
    std::span<double, Cfg.capacity> raw,
    std::int64_t t,
    const EnsembleHot<Cfg>& ens,
    const StoreT& hist,
    const double* learn_weights,
    FusionHot<Cfg>* fus = nullptr,
    bool guard_while_frozen = false
) noexcept {
    constexpr std::size_t D = Cfg.capacity;
    if (t < kRefresh) return;

    std::array<bool, D> eligible{};
    std::array<bool, D> refresh_eligible{};
    std::array<bool, D> present{};
    std::array<bool, D> active{};
    std::array<std::size_t, D> peers{};
    std::size_t n_peers = 0u;
    for (std::size_t j = 0u; j < D; ++j) {
        bool el = ens.is_registered(j) && !ens.is_binary(j) && (ens.role(j) == ChannelRole::State);
        const bool ref_el = el && (learn_weights == nullptr || learn_weights[j] > 0.0);
        if (el && !guard_while_frozen && learn_weights != nullptr && !(learn_weights[j] > 0.0)) {
            el = false;
        }
        eligible[j] = el;
        refresh_eligible[j] = ref_el;
        present[j] = numeric::is_finite(raw[j]);
        active[j] = numeric::is_finite(guard.last_held[j]);
        if (el && present[j]) peers[n_peers++] = j;
    }

    if ((t % kRefresh) == 0) {
        const std::int64_t start = (t > kHistory) ? (t - kHistory) : 0;
        std::array<double, 512> values{};
        std::array<double, kPhaseSteps + 1u> recent_steps{};
        for (std::size_t j = 0u; j < D; ++j) {
            if (!refresh_eligible[j] || active[j] || !numeric::is_finite(ens.last[j])) continue;
            std::size_t nv = 0u;
            for (std::int64_t tk = start; tk < t; ++tk) {
                if (guard.age_at(tk, j) == 0u) {
                    values[nv++] = hist.read(tk, j);
                }
            }
            const double q = guard.quantum[j];
            if (q > 0.0 && nv > kPhaseSteps) {
                if (detail::phase_steps(
                        values.data() + (nv - (kPhaseSteps + 1u)),
                        kPhaseSteps + 1u,
                        q,
                        0.0,
                        recent_steps.data())) {
                    double p_lo = numeric::kInf;
                    double p_hi = -numeric::kInf;
                    double p_last = 0.0;
                    for (std::size_t i = 0u; i < kPhaseSteps; ++i) {
                        const double ph = recent_steps[i] - std::rint(recent_steps[i]);
                        if (ph < p_lo) p_lo = ph;
                        if (ph > p_hi) p_hi = ph;
                        p_last = ph;
                    }
                    if (std::fabs(p_last) > kGridTol && (p_hi - p_lo) <= kGridTol) {
                        continue;
                    }
                }
            }
            guard.quantum[j] = detail::resolution(values.data(), nv);
        }
    }

    const bool check_flatlines =
        (n_peers >= 3u) && detail::flatline_due<Cfg>(guard, ens, t, peers.data(), n_peers);

    std::array<bool, D> is_held{};
    std::array<double, D> held_offset{};
    std::array<bool, D> has_reanchor{};
    std::array<double, D> reanchor_dx{};
    std::array<bool, D> drifting{};
    std::size_t n_drifting = 0u;

    for (std::size_t pi = 0u; pi < n_peers; ++pi) {
        const std::size_t j = peers[pi];
        const double v = raw[j];
        const double q = guard.quantum[j];
        const double last = guard.last_held[j];
        const double off = guard.offset[j];
        const std::int32_t missed = guard.missed[j];

        if (numeric::is_finite(last)) {
            if (off == 0.0) {
                if (v == last) {
                    is_held[j] = true;
                    held_offset[j] = 0.0;
                }
            } else if (detail::ulp_d(v) >= q) {
                is_held[j] = true;
                held_offset[j] = off;
            } else {
                if (detail::ulp_d(last) < q) {
                    const double err = detail::phase_error(
                        last, v, q, off, static_cast<std::int64_t>(missed) + 1
                    );
                    if (err > kGridTol) continue;
                }
                const std::int64_t elapsed = t - static_cast<std::int64_t>(ens.last_time[j]);
                if (detail::drift_aligned(
                        ens.last[j], v, q, off, elapsed, static_cast<double>(elapsed) * kGridTol)) {
                    is_held[j] = true;
                    held_offset[j] = off;
                    if (!drifting[j]) {
                        drifting[j] = true;
                        ++n_drifting;
                    }
                }
            }
            continue;
        }

        if (!numeric::is_finite(ens.last[j]) || static_cast<std::int64_t>(ens.last_time[j]) != t - 1) {
            continue;
        }
        const double diff = v - ens.last[j];
        if (!numeric::is_finite(diff)) continue;

        if (diff == 0.0) {
            if (q > 0.0 &&
                check_flatlines &&
                t >= static_cast<std::int64_t>(kMinFlat) &&
                hist.read(t - static_cast<std::int64_t>(kMinFlat), j) == v &&
                detail::flatline<Cfg>(guard, ens, hist, j, t, peers.data(), n_peers, v)) {
                is_held[j] = true;
                held_offset[j] = 0.0;
            } else if (fus != nullptr) {
                const std::uint8_t rj = ens.real_slot(j);
                double dx_hist = 0.0;
                if (rj != kInvalidSlot &&
                    detail::excited_flatline<Cfg>(
                        guard, ens, *fus, hist, std::span<const double, D>(raw), j, rj, t, v, q, dx_hist)) {
                    is_held[j] = true;
                    held_offset[j] = 0.0;
                    has_reanchor[j] = true;
                    reanchor_dx[j] = dx_hist;
                }
            }
            continue;
        }

        if (!(q > 0.0)) continue;

        const double cand_off = std::remainder(diff, q);
        if (std::fabs(cand_off) <= kGridTol * q) continue;
        if (t < static_cast<std::int64_t>(kPhaseSteps)) continue;

        bool all_fresh = true;
        std::array<double, kPhaseSteps + 1u> vals{};
        for (std::size_t i = 0u; i < kPhaseSteps; ++i) {
            const std::int64_t tk = t - static_cast<std::int64_t>(kPhaseSteps) + static_cast<std::int64_t>(i);
            if (guard.age_at(tk, j) != 0u) {
                all_fresh = false;
                break;
            }
            vals[i] = hist.read(tk, j);
        }
        if (!all_fresh) continue;
        vals[kPhaseSteps] = v;

        std::array<double, kPhaseSteps> steps{};
        if (!detail::consistent_phase(vals.data(), kPhaseSteps + 1u, q, cand_off, steps.data())) {
            continue;
        }
        if (!drifting[j]) {
            drifting[j] = true;
            ++n_drifting;
        }
        if (std::fabs(cand_off) < q * kDriftLimit && detail::drift_pattern(steps.data(), kPhaseSteps)) {
            is_held[j] = true;
            held_offset[j] = cand_off;
        }
    }

    for (std::size_t j = 0u; j < D; ++j) {
        const bool pending = eligible[j] && !present[j] && active[j] &&
                             (guard.missed[j] < static_cast<std::int32_t>(kPhaseSteps));
        if (pending) {
            guard.missed[j] += 1;
        } else {
            guard.last_held[j] = numeric::kNan;
            guard.offset[j] = 0.0;
            guard.missed[j] = 0;
        }
    }

    for (std::size_t j = 0u; j < D; ++j) {
        if (!is_held[j]) continue;
        if (n_drifting > 1u && drifting[j]) continue;
        const double held_val = raw[j];
        guard.last_held[j] = held_val;
        guard.offset[j] = held_offset[j];
        if (fus != nullptr && has_reanchor[j]) {
            const std::uint8_t rj = ens.real_slot(j);
            if (rj != kInvalidSlot) {
                double lo_b = 0.0, hi_b = 0.0;
                detail::safety_bounds<Cfg>(ens, *fus, j, rj, held_val, lo_b, hi_b);
                const double unpinned = held_val + reanchor_dx[j];
                if (numeric::is_finite(unpinned)) {
                    fus->xhat[j] = numeric::clamp_d(unpinned, lo_b, hi_b);
                }
            }
        }
        raw[j] = numeric::kNan;
    }
}

} // namespace echo::observations
