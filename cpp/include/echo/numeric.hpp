#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

namespace echo::numeric {

inline constexpr double kPrecisionCap = 1e30;
inline constexpr double kDiagCap = 1000.0;
inline constexpr double kRlsDenominatorFloor = 1e-12;
inline constexpr double kRiskNormalizationFloor = 1e-12;
inline constexpr double kF32Max = static_cast<double>(std::numeric_limits<float>::max());
inline constexpr double kF32Tiny = static_cast<double>(std::numeric_limits<float>::min());
inline constexpr double kF64Max = std::numeric_limits<double>::max();
inline constexpr double kF64Tiny = std::numeric_limits<double>::min();
inline constexpr int kF64MaxExp = 1024;
inline constexpr int kF32MinExp = -125;
inline constexpr double kInterpCancellation = 0x1.0p-26;
inline constexpr double kLearningLimit = 0x1.fffffffffffffp+511;
inline constexpr double kTopMantissa = 0x1.fffffe0000000p+63;
inline constexpr std::size_t kIssuedArms = 11u;
inline constexpr int kScaleBits = 5;
inline constexpr int kScaleMask = (1 << kScaleBits) - 1;
inline constexpr int kScaleSign = 1 << (kScaleBits - 1);
inline constexpr int kScaleExponentStep = 64;
inline constexpr std::int64_t kIssuedScaleMask = (1LL << (kIssuedArms * kScaleBits)) - 1LL;
inline constexpr std::int64_t kCurrentScaleMask = (1LL << ((kIssuedArms + 1u) * kScaleBits)) - 1LL;
inline constexpr double kReferenceScaleFloor = 0.1;
inline constexpr double kReferenceScaleFraction = 0.05;
inline constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
inline constexpr double kInf = std::numeric_limits<double>::infinity();

[[nodiscard]] inline constexpr double min_d(double a, double b) noexcept {
    return b < a ? b : a;
}

[[nodiscard]] inline constexpr double max_d(double a, double b) noexcept {
    return b > a ? b : a;
}

[[nodiscard]] inline constexpr double clamp_d(double v, double lo, double hi) noexcept {
    return v < lo ? lo : (v > hi ? hi : v);
}

[[nodiscard]] inline bool is_finite(double v) noexcept {
    return std::isfinite(v);
}

[[nodiscard]] inline bool is_finite_f32(float v) noexcept {
    return std::isfinite(v);
}

// sqrt(a*a + b*b) without intermediate overflow/underflow; bit-identical to the Python
// and Numba twins (plain expression inside [1e-150, 1e150], scaled by the larger magnitude
// outside it). std::hypot is not used because libm implementations differ in the last bit.
[[nodiscard]] inline double safe_hypot(double a, double b) noexcept {
    const double aa = std::fabs(a);
    const double bb = std::fabs(b);
    const double m = aa > bb ? aa : bb;
    if (m > 1e-150 && m < 1e150) return std::sqrt(a * a + b * b);
    if (m == 0.0 || !std::isfinite(m)) return std::sqrt(a * a + b * b);
    const double ra = a / m;
    const double rb = b / m;
    return m * std::sqrt(ra * ra + rb * rb);
}

[[nodiscard]] inline double observation_scale(double value) noexcept {
    return max_d(kReferenceScaleFraction * std::fabs(value), kReferenceScaleFloor);
}

[[nodiscard]] inline double normalized_delta(double value, double reference, double scale) noexcept {
    const double delta = value - reference;
    const double result = is_finite(delta) ? (delta / scale) : (value / scale - reference / scale);
    return clamp_d(result, -kF64Max, kF64Max);
}

[[nodiscard]] inline double normalized_rate(
    double value,
    double reference,
    std::int64_t dt,
    double scale
) noexcept {
    const double dtf = static_cast<double>(dt);
    const double change = value - reference;
    if (is_finite(change)) {
        return (change / dtf) / scale;
    }
    return (value / scale - reference / scale) / dtf;
}

[[nodiscard]] inline double scaled_delta(double value, double reference, double factor) noexcept {
    const double delta = value - reference;
    const double result = is_finite(delta) ? (factor * delta) : (factor * value - factor * reference);
    return clamp_d(result, -kF64Max, kF64Max);
}

[[nodiscard]] inline double physical_value(double reference, double scale, double offset) noexcept {
    const double delta = scale * offset;
    const double value = is_finite(delta) ? (reference + delta) : ((reference / scale + offset) * scale);
    return clamp_d(value, -kF64Max, kF64Max);
}

inline void equilibrium_support(
    double value,
    double location,
    double equilibrium,
    double skill,
    double radius,
    double scale,
    double error,
    bool& out_strong,
    bool& out_moderate
) noexcept {
    const double peak = max_d(max_d(std::fabs(value), std::fabs(location)), std::fabs(equilibrium));
    if (peak > kF64Max * 0.5) {
        value *= 0.5;
        location *= 0.5;
        equilibrium *= 0.5;
        radius *= 0.5;
        scale *= 0.5;
    }
    const double mae = 3.0 * scale * error;
    const double jump = std::fabs(value - location);
    const double residual = std::fabs(value - equilibrium);
    const double movement = std::fabs(equilibrium - location);
    out_strong = (skill >= 0.65) &&
                 (residual <= max_d(0.5 * radius, 4.0 * mae)) &&
                 (movement >= 0.5 * jump);
    out_moderate = (residual <= max_d(max_d(radius, 5.0 * mae), 0.35 * jump)) &&
                   (movement >= 0.30 * jump);
}

[[nodiscard]] inline double midpoint(double low, double high) noexcept {
    const double total = low + high;
    return is_finite(total) ? (0.5 * total) : (0.5 * low + 0.5 * high);
}

[[nodiscard]] inline double linear_value(double start, double end, double fraction) noexcept {
    if (fraction == 0.0) return start;
    if (fraction == 1.0) return end;
    const double delta = end - start;
    if (is_finite(delta)) return start + fraction * delta;
    return (1.0 - fraction) * start + fraction * end;
}

[[nodiscard]] inline double exponential_tail(
    double start,
    double limit,
    double elapsed,
    double tau
) noexcept {
    return linear_value(start, limit, -std::expm1(-elapsed / tau));
}

[[nodiscard]] inline bool brackets_level(
    double start,
    double end,
    double level,
    double sign
) noexcept {
    return is_finite(start) && is_finite(end) &&
           ((sign > 0.0) ? (start < level && level <= end) : (start > level && level >= end));
}

[[nodiscard]] inline double crossing_fraction(double start, double end, double level) noexcept {
    const double delta = end - start;
    if (is_finite(delta)) return (level - start) / delta;
    return (0.5 * level - 0.5 * start) / (0.5 * end - 0.5 * start);
}

namespace detail {

struct DoubleDouble {
    double hi;
    double lo;
};

[[nodiscard]] inline DoubleDouble two_sum(double a, double b) noexcept {
    const double s = a + b;
    const double bb = s - a;
    const double e = (a - (s - bb)) + (b - bb);
    return {s, e};
}

[[nodiscard]] inline DoubleDouble two_prod(double a, double b) noexcept {
    constexpr double kSplit = 134217729.0; // 2^27 + 1 (Veltkamp split, -ffp-contract=off safe)
    const double ca = kSplit * a;
    const double a_hi = ca - (ca - a);
    const double a_lo = a - a_hi;
    const double cb = kSplit * b;
    const double b_hi = cb - (cb - b);
    const double b_lo = b - b_hi;
    const double p = a * b;
    const double err = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo;
    return {p, err};
}

[[nodiscard]] inline DoubleDouble dd_add(DoubleDouble a, DoubleDouble b) noexcept {
    const DoubleDouble s = two_sum(a.hi, b.hi);
    const DoubleDouble t = two_sum(a.lo, b.lo);
    const DoubleDouble c = two_sum(s.hi, s.lo + t.hi);
    return two_sum(c.hi, c.lo + t.lo);
}

[[nodiscard]] inline DoubleDouble dd_mul(DoubleDouble a, DoubleDouble b) noexcept {
    const DoubleDouble p = two_prod(a.hi, b.hi);
    const double err = p.lo + (a.hi * b.lo + a.lo * b.hi);
    return two_sum(p.hi, err);
}

[[nodiscard]] inline DoubleDouble dd_div(DoubleDouble a, DoubleDouble b) noexcept {
    const double q1 = a.hi / b.hi;
    const DoubleDouble p1 = dd_mul({q1, 0.0}, b);
    const DoubleDouble r1 = dd_add(a, {-p1.hi, -p1.lo});
    const double q2 = r1.hi / b.hi;
    const DoubleDouble p2 = dd_mul({q2, 0.0}, b);
    const DoubleDouble r2 = dd_add(r1, {-p2.hi, -p2.lo});
    const double q3 = r2.hi / b.hi;
    const DoubleDouble s = two_sum(q1, q2);
    return two_sum(s.hi, s.lo + q3);
}

// High-precision scaled segment interpolation for exceptional finite intervals
// (overflowing spans, subnormal fractions, or near-zero cancellation).
[[nodiscard]] inline double exact_segment_dd(
    double x,
    double x0,
    double x1,
    double y0,
    double y1
) noexcept {
    int ex = 0;
    const double x_peak = max_d(max_d(std::fabs(x), std::fabs(x0)), std::fabs(x1));
    if (x_peak > 0.0) (void)std::frexp(x_peak, &ex);
    const int sx = -ex;
    const double xs = std::ldexp(x, sx);
    const double x0s = std::ldexp(x0, sx);
    const double x1s = std::ldexp(x1, sx);

    int ey = 0;
    const double y_peak = max_d(std::fabs(y0), std::fabs(y1));
    if (y_peak > 0.0) (void)std::frexp(y_peak, &ey);
    const int sy = -ey;
    const double y0s = std::ldexp(y0, sy);
    const double y1s = std::ldexp(y1, sy);

    const DoubleDouble num = two_sum(xs, -x0s);
    const DoubleDouble den = two_sum(x1s, -x0s);
    const DoubleDouble ratio = dd_div(num, den);
    const DoubleDouble dy = two_sum(y1s, -y0s);
    const DoubleDouble out_s = dd_add({y0s, 0.0}, dd_mul(dy, ratio));
    return std::ldexp(out_s.hi + out_s.lo, -sy);
}

[[nodiscard]] inline int floor_div(int a, int b) noexcept {
    int q = a / b;
    const int r = a % b;
    if (r != 0 && ((r < 0) != (b < 0))) --q;
    return q;
}

} // namespace detail

[[nodiscard]] inline double segment_value(
    double x,
    double x0,
    double x1,
    double y0,
    double y1
) noexcept {
    if (x == x0) return y0;
    if (x == x1) return y1;
    const double fraction = crossing_fraction(x0, x1, x);
    const double result = linear_value(y0, y1, fraction);
    if ((fraction < kF64Tiny ||
         fraction == 1.0 ||
         !is_finite(x1 - x0) ||
         !is_finite(y1 - y0) ||
         (y0 != 0.0 && std::fabs(result) <= kInterpCancellation * std::fabs(y0))) &&
        is_finite(x) && is_finite(x0) && is_finite(x1) && is_finite(y0) && is_finite(y1)) {
        return detail::exact_segment_dd(x, x0, x1, y0, y1);
    }
    return result;
}

// Exact compensated sum of N finite doubles (Shewchuk grow-expansion, matching Python math.fsum).
template <std::size_t N>
[[nodiscard]] inline double fsum_fixed(const std::array<double, N>& terms) noexcept {
    std::array<double, N> partials{};
    std::size_t count = 0u;
    for (std::size_t k = 0u; k < N; ++k) {
        double x = terms[k];
        std::size_t i = 0u;
        for (std::size_t j = 0u; j < count; ++j) {
            double y = partials[j];
            if (std::fabs(x) < std::fabs(y)) {
                const double tmp = x;
                x = y;
                y = tmp;
            }
            const detail::DoubleDouble s = detail::two_sum(x, y);
            if (s.lo != 0.0) {
                partials[i++] = s.lo;
            }
            x = s.hi;
        }
        partials[i++] = x;
        count = i;
    }
    double total = 0.0;
    for (std::size_t j = 0u; j < count; ++j) {
        total += partials[j];
    }
    return total;
}

[[nodiscard]] inline double seasonal_change(double anchor, double level, double base) noexcept {
    const double total = anchor + level;
    const double result = is_finite(total) ? (total - base) : (anchor + (level - base));
    return clamp_d(result, -kF64Max, kF64Max);
}

template <std::size_t N>
[[nodiscard]] inline double mixed_risk(
    std::array<double, N>& profile,
    const std::array<double, N>& fast,
    double lam
) noexcept {
    constexpr double factor = 0.125;
    double hot_min = profile[0];
    double fast_min = fast[0];
    for (std::size_t k = 1u; k < N; ++k) {
        if (profile[k] < hot_min) hot_min = profile[k];
        if (fast[k] < fast_min) fast_min = fast[k];
    }
    if (hot_min < kRiskNormalizationFloor) hot_min = kRiskNormalizationFloor;
    if (fast_min < kRiskNormalizationFloor) fast_min = kRiskNormalizationFloor;

    for (std::size_t k = 0u; k < N; ++k) {
        const double own = (1.0 - lam) * profile[k];
        const double other = fast[k];
        const double weighted = lam * other;
        const double relative = weighted / fast_min;
        double score = (factor * hot_min) * (own / hot_min + relative);
        if (!is_finite(score) || (other > 0.0 && (weighted < kF64Tiny || relative < kF64Tiny))) {
            int es = 0, er = 0, eh = 0, eb = 0, shift = 0;
            const double share = std::frexp(lam, &es);
            const double risk = std::frexp(other, &er);
            const double hot = std::frexp(factor * hot_min, &eh);
            const double base = std::frexp(fast_min, &eb);
            const double fraction = std::frexp(share * risk * hot / base, &shift);
            const int exponent = es + er + eh - eb + shift;
            if (fraction > 0.0 && exponent > kF64MaxExp) {
                score = kF64Max;
            } else {
                score = min_d(kF64Max, factor * own + std::ldexp(fraction, exponent));
            }
        }
        profile[k] = score;
    }
    return factor;
}

[[nodiscard]] inline std::int64_t scale_forecasts(double* values, std::size_t n) noexcept {
    std::int64_t code = 0;
    const std::size_t limit = (n <= kIssuedArms + 1u) ? n : (kIssuedArms + 1u);
    for (std::size_t k = 0u; k < limit; ++k) {
        const double value = values[k];
        const double magnitude = std::fabs(value);
        if (magnitude == 0.0 || (magnitude >= kF32Tiny && magnitude <= kF32Max)) {
            continue;
        }
        if (!is_finite(value)) {
            continue;
        }
        int exponent = 0;
        (void)std::frexp(magnitude, &exponent);
        const int base = (magnitude > kF32Max) ? kScaleExponentStep : kF32MinExp;
        const int shift = detail::floor_div(exponent - base, kScaleExponentStep);
        double scaled = std::ldexp(value, -kScaleExponentStep * shift);
        if (shift == kScaleSign - 1 && std::fabs(scaled) > kTopMantissa) {
            scaled = std::copysign(kTopMantissa, scaled);
        }
        values[k] = scaled;
        code |= static_cast<std::int64_t>(shift & kScaleMask) << (kScaleBits * static_cast<int>(k));
    }
    return code;
}

[[nodiscard]] inline double unscale_forecast(
    double value,
    std::int64_t code,
    std::size_t arm
) noexcept {
    if (code == 0 || arm > kIssuedArms) return value;
    int shift = static_cast<int>(
        (static_cast<std::uint64_t>(code) >> (kScaleBits * static_cast<int>(arm))) &
        static_cast<std::uint64_t>(kScaleMask)
    );
    if (shift >= kScaleSign) shift -= (1 << kScaleBits);
    return (shift != 0) ? std::ldexp(value, kScaleExponentStep * shift) : value;
}

// Validate one float32 forecast entry against its packed scale code.
[[nodiscard]] inline bool valid_forecast_scale(
    float stored_f32,
    std::int64_t code,
    std::size_t arm,
    bool is_binary
) noexcept {
    if (code == 0) return true;
    const int raw_shift = static_cast<int>(
        (static_cast<std::uint64_t>(code) >> (kScaleBits * static_cast<int>(arm))) &
        static_cast<std::uint64_t>(kScaleMask)
    );
    if (raw_shift == 0) return true;
    if (raw_shift == kScaleSign) return false;
    if (raw_shift > 0 && raw_shift < kScaleSign && is_binary) return false;
    const int group = (raw_shift >= kScaleSign) ? (raw_shift - (1 << kScaleBits)) : raw_shift;
    const double stored = std::fabs(static_cast<double>(stored_f32));
    const int exp = kScaleExponentStep * group;
    const double decoded = std::ldexp(stored, exp);
    if (!is_finite(decoded) || !(decoded > 0.0)) return false;
    if (std::ldexp(decoded, -exp) != stored) return false;
    if (group > 0) {
        return stored >= 0x1.0p+63 && stored <= 0x1.0p+127 && decoded >= kF32Max;
    }
    return stored >= kF32Tiny && stored <= std::ldexp(kF32Tiny, kScaleExponentStep) &&
           decoded <= kF32Tiny;
}

// Round-half-to-even matching Python's built-in round(float).
[[nodiscard]] inline std::int64_t round_half_to_even(double x) noexcept {
    const double f = std::floor(x);
    const double diff = x - f;
    if (diff < 0.5) return static_cast<std::int64_t>(f);
    if (diff > 0.5) return static_cast<std::int64_t>(f) + 1;
    const auto fi = static_cast<std::int64_t>(f);
    return (fi & 1LL) == 0LL ? fi : (fi + 1LL);
}

// Field-ordered dot product with ascending sequential accumulation (exact match to _numeric.py).
[[nodiscard]] inline double dot(
    std::span<const double> weights,
    std::span<const double> features
) noexcept {
    double total = 0.0;
    const std::size_t n = features.size();
    for (std::size_t i = 0; i < n; ++i) {
        const double fi = features[i];
        if (fi != 0.0) {
            total += weights[i] * fi;
        }
    }
    return total;
}

template <std::size_t N>
[[nodiscard]] inline double dot_fixed(
    const double* weights,
    const double* features
) noexcept {
    double total = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
        const double fi = features[i];
        if (fi != 0.0) {
            total += weights[i] * fi;
        }
    }
    return total;
}

// Packed upper-triangular symmetric N x N matrix.
// Row r stores columns c in [r, N) contiguously starting at row_offset(r).
// Trivially copyable, zero heap, 48-50% smaller than dense N x N.
template <std::size_t N>
struct SymMatrix {
    static constexpr std::size_t dim = N;
    static constexpr std::size_t packed_size = (N * (N + 1u)) / 2u;

    std::array<double, packed_size> data{};

    static constexpr std::size_t row_offset(std::size_t r) noexcept {
        return r * N - (r * (r - 1u)) / 2u;
    }

    static constexpr std::size_t upper_index(std::size_t r, std::size_t c) noexcept {
        return row_offset(r) + (c - r);
    }

    [[nodiscard]] constexpr double& at_upper(std::size_t r, std::size_t c) noexcept {
        return data[upper_index(r, c)];
    }

    [[nodiscard]] constexpr double at_upper(std::size_t r, std::size_t c) const noexcept {
        return data[upper_index(r, c)];
    }

    [[nodiscard]] constexpr double get(std::size_t r, std::size_t c) const noexcept {
        return (r <= c) ? at_upper(r, c) : at_upper(c, r);
    }

    constexpr void set_identity(double diag_val) noexcept {
        for (std::size_t k = 0; k < packed_size; ++k) {
            data[k] = 0.0;
        }
        for (std::size_t i = 0; i < N; ++i) {
            at_upper(i, i) = diag_val;
        }
    }

    constexpr void zero_row_col(std::size_t col, double diag_val) noexcept {
        for (std::size_t r = 0; r < col; ++r) {
            at_upper(r, col) = 0.0;
        }
        const std::size_t base = row_offset(col);
        data[base] = diag_val;
        for (std::size_t c = col + 1u; c < N; ++c) {
            data[base + (c - col)] = 0.0;
        }
    }

    // P @ x with each row accumulating over b in ascending index order,
    // matching _numeric.py matvec_rows bit-for-bit.
    void matvec_rows(const double* x, double* proj) const noexcept {
        for (std::size_t a = 0; a < N; ++a) {
            proj[a] = 0.0;
        }
        for (std::size_t b = 0; b < N; ++b) {
            const double fb = x[b];
            if (fb != 0.0) {
                for (std::size_t a = 0; a < b; ++a) {
                    proj[a] += fb * at_upper(a, b);
                }
                const double* row_b = data.data() + row_offset(b);
                for (std::size_t a = b; a < N; ++a) {
                    proj[a] += fb * row_b[a - b];
                }
            }
        }
    }

    // Shared RLS projection P @ x and quadratic leverage x . (P x).
    [[nodiscard]] double rls_quad(const double* x, double* proj) const noexcept {
        matvec_rows(x, proj);
        double q = 0.0;
        for (std::size_t i = 0; i < N; ++i) {
            const double fi = x[i];
            if (fi != 0.0) {
                q += fi * proj[i];
            }
        }
        return q;
    }

    // Shared RLS projection P @ x and denominator max(1 + x . (P x), 1e-12).
    [[nodiscard]] double rls_project(const double* x, double* proj) const noexcept {
        const double q = rls_quad(x, proj);
        const double den = 1.0 + q;
        return den > 1e-12 ? den : 1e-12;
    }

    // Quadratic leverage x^T @ P @ x skipping exact zeros (matching fusion.py _quad_form).
    [[nodiscard]] double quad_form(const double* x) const noexcept {
        std::array<double, N> px{};
        matvec_rows(x, px.data());
        double total = 0.0;
        for (std::size_t i = 0; i < N; ++i) {
            const double fi = x[i];
            if (fi != 0.0) {
                total += fi * px[i];
            }
        }
        return total;
    }

    // Bound precision diagonal <= cap (scaling both row i and col i by sqrt(cap / P(i,i))).
    void shrink_diagonal(double cap = kDiagCap) noexcept {
        for (std::size_t i = 0; i < N; ++i) {
            const double d_ii = at_upper(i, i);
            if (d_ii > cap) {
                const double ratio = std::sqrt(cap / d_ii);
                for (std::size_t k = 0; k < i; ++k) {
                    at_upper(k, i) *= ratio;
                }
                double& diag = at_upper(i, i);
                diag *= ratio;
                diag *= ratio;
                const std::size_t base = row_offset(i);
                for (std::size_t k = i + 1u; k < N; ++k) {
                    data[base + (k - i)] *= ratio;
                }
            }
        }
    }

    // Bounded rank-1 Kulhavy (1987) directional-forgetting RLS precision update + diagonal shrink + clip.
    void rls_update_precision(
        const double* proj,
        double q,
        double forget,
        double learn_weight = 1.0
    ) noexcept {
        const double w = (learn_weight >= 1.0) ? 1.0 : learn_weight;
        const double eff_forget = (w >= 1.0) ? forget : (1.0 - w * (1.0 - forget));
        if (q > kRlsDenominatorFloor && is_finite(q)) {
            const double raw_den = eff_forget + w * q;
            const double den = raw_den > kRlsDenominatorFloor ? raw_den : kRlsDenominatorFloor;
            if (is_finite(den)) {
                const double alpha = (w - (1.0 - eff_forget) / q) / den;
                if (alpha != 0.0 && is_finite(alpha)) {
                    bool all_fin = true;
                    for (std::size_t i = 0; i < N; ++i) {
                        if (!is_finite(proj[i])) {
                            all_fin = false;
                            break;
                        }
                    }
                    if (all_fin) {
                        for (std::size_t r = 0; r < N; ++r) {
                            const double pr = proj[r];
                            if (pr != 0.0) {
                                double* row_r = data.data() + row_offset(r);
                                for (std::size_t c = r; c < N; ++c) {
                                    const double pc = proj[c];
                                    if (pc != 0.0) {
                                        row_r[c - r] -= (pr * pc) * alpha;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        shrink_diagonal(kDiagCap);
        for (std::size_t k = 0; k < packed_size; ++k) {
            data[k] = clamp_d(data[k], -kPrecisionCap, kPrecisionCap);
        }
    }
};

// One recursive-least-squares update in place with Kulhavy (1987) directional forgetting
// (weighted when 0 < learn_weight < 1; no-op at learn_weight <= 0.0 or NaN).
template <std::size_t N>
inline void rls_step(
    double* weights,
    SymMatrix<N>& precision,
    const double* features,
    double target,
    double forget,
    bool has_error_clip,
    double error_clip = 20.0,
    double learn_weight = 1.0
) noexcept {
    if (!(learn_weight > 0.0)) {
        return;
    }
    const double w = (learn_weight >= 1.0) ? 1.0 : learn_weight;
    const double eff_forget = (w >= 1.0) ? forget : (1.0 - w * (1.0 - forget));
    std::array<double, N> proj{};
    const double q = precision.rls_quad(features, proj.data());
    const double raw_den = eff_forget + w * q;
    const double den = raw_den > kRlsDenominatorFloor ? raw_den : kRlsDenominatorFloor;
    double error = target - dot_fixed<N>(weights, features);
    if (has_error_clip) {
        error = clamp_d(error, -error_clip, error_clip);
    }
    const double step_scale = (w * error) / den;
    for (std::size_t i = 0; i < N; ++i) {
        weights[i] += proj[i] * step_scale;
    }
    precision.rls_update_precision(proj.data(), q, forget, w);
}

// One normalized-least-mean-squares update in place (ensemble DLinear arm).
template <std::size_t N>
inline void nlms(
    double* weights,
    const double* features,
    double y,
    double lr
) noexcept {
    double error = y - dot_fixed<N>(weights, features);
    error = clamp_d(error, -20.0, 20.0);
    const double den = 1.0 + dot_fixed<N>(features, features);
    const double coef = min_d(lr, kLearningLimit) * error;
    for (std::size_t i = 0; i < N; ++i) {
        weights[i] += coef * features[i] / den;
    }
}

// Insertion sort for small fixed-capacity windows (N <= 64): zero heap, tiny code size.
inline void insertion_sort(double* arr, std::size_t n) noexcept {
    for (std::size_t i = 1; i < n; ++i) {
        const double key = arr[i];
        std::size_t j = i;
        while (j > 0 && arr[j - 1u] > key) {
            arr[j] = arr[j - 1u];
            --j;
        }
        arr[j] = key;
    }
}

// Median of an array in place (modifies arr). Precondition: n >= 1.
[[nodiscard]] inline double median_inplace(double* arr, std::size_t n) noexcept {
    insertion_sort(arr, n);
    const std::size_t mid = n / 2u;
    const double hi = arr[mid];
    if ((n & 1u) != 0u) {
        return hi;
    }
    const double lo = arr[mid - 1u];
    if (std::fabs(hi) > kF64Max * 0.5 || std::fabs(lo) > kF64Max * 0.5) {
        return 0.5 * lo + 0.5 * hi;
    }
    return 0.5 * (lo + hi);
}

// Median and MAD of up to MaxN samples without modifying input (zero heap).
template <std::size_t MaxN>
inline void median_and_mad(
    const double* src,
    std::size_t n,
    double& out_med,
    double& out_mad
) noexcept {
    std::array<double, MaxN> tmp{};
    for (std::size_t i = 0; i < n; ++i) {
        tmp[i] = src[i];
    }
    out_med = median_inplace(tmp.data(), n);
    for (std::size_t i = 0; i < n; ++i) {
        tmp[i] = min_d(kF64Max, std::fabs(src[i] - out_med));
    }
    out_mad = median_inplace(tmp.data(), n);
}

} // namespace echo::numeric
