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
inline constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
inline constexpr double kInf = std::numeric_limits<double>::infinity();

[[nodiscard]] inline constexpr double min_d(double a, double b) noexcept {
    return a < b ? a : b;
}

[[nodiscard]] inline constexpr double max_d(double a, double b) noexcept {
    return a > b ? a : b;
}

[[nodiscard]] inline constexpr double clamp_d(double v, double lo, double hi) noexcept {
    return v < lo ? lo : (v > hi ? hi : v);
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

[[nodiscard]] inline bool is_finite(double v) noexcept {
    return std::isfinite(v);
}

[[nodiscard]] inline bool is_finite_f32(float v) noexcept {
    return std::isfinite(v);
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

    // Shared RLS projection P @ x and denominator max(1 + x . (P x), 1e-12).
    [[nodiscard]] double rls_project(const double* x, double* proj) const noexcept {
        matvec_rows(x, proj);
        double den = 1.0;
        for (std::size_t i = 0; i < N; ++i) {
            const double fi = x[i];
            if (fi != 0.0) {
                den += fi * proj[i];
            }
        }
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

    // Bounded rank-1 RLS precision downdate + forgetting + diagonal shrink + hard clip.
    void rls_update_precision(const double* proj, double den, double forget) noexcept {
        for (std::size_t r = 0; r < N; ++r) {
            const double pr = proj[r];
            double* row_r = data.data() + row_offset(r);
            for (std::size_t c = r; c < N; ++c) {
                row_r[c - r] = (row_r[c - r] - (pr * proj[c]) / den) / forget;
            }
        }
        shrink_diagonal(kDiagCap);
        for (std::size_t k = 0; k < packed_size; ++k) {
            data[k] = clamp_d(data[k], -kPrecisionCap, kPrecisionCap);
        }
    }

    // Weighted rank-1 RLS precision downdate + scaled forgetting (0 < learn_weight < 1).
    void rls_update_precision_weighted(
        const double* proj,
        double den,
        double forget,
        double learn_weight
    ) noexcept {
        const double eff_forget = 1.0 - learn_weight * (1.0 - forget);
        const double scale = learn_weight / den;
        for (std::size_t r = 0; r < N; ++r) {
            const double pr = proj[r];
            double* row_r = data.data() + row_offset(r);
            for (std::size_t c = r; c < N; ++c) {
                row_r[c - r] = (row_r[c - r] - (pr * proj[c]) * scale) / eff_forget;
            }
        }
        shrink_diagonal(kDiagCap);
        for (std::size_t k = 0; k < packed_size; ++k) {
            data[k] = clamp_d(data[k], -kPrecisionCap, kPrecisionCap);
        }
    }
};

// One recursive-least-squares update in place (weighted when 0 < learn_weight < 1;
// bit-identical fast path at learn_weight >= 1.0; no-op at learn_weight <= 0.0).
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
    if (learn_weight <= 0.0) {
        return;
    }
    std::array<double, N> proj{};
    if (learn_weight >= 1.0) {
        const double den = precision.rls_project(features, proj.data());
        double error = target - dot_fixed<N>(weights, features);
        if (has_error_clip) {
            error = clamp_d(error, -error_clip, error_clip);
        }
        const double step_scale = error / den;
        for (std::size_t i = 0; i < N; ++i) {
            weights[i] += proj[i] * step_scale;
        }
        precision.rls_update_precision(proj.data(), den, forget);
        return;
    }
    precision.matvec_rows(features, proj.data());
    double q = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
        const double fi = features[i];
        if (fi != 0.0) {
            q += fi * proj[i];
        }
    }
    const double raw_den = 1.0 + learn_weight * q;
    const double den = raw_den > 1e-12 ? raw_den : 1e-12;
    double error = target - dot_fixed<N>(weights, features);
    if (has_error_clip) {
        error = clamp_d(error, -error_clip, error_clip);
    }
    const double step_scale = learn_weight * error / den;
    for (std::size_t i = 0; i < N; ++i) {
        weights[i] += proj[i] * step_scale;
    }
    precision.rls_update_precision_weighted(proj.data(), den, forget, learn_weight);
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
    const double coef = lr * error;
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
    if ((n & 1u) != 0u) {
        return arr[mid];
    }
    return 0.5 * (arr[mid - 1u] + arr[mid]);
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
        tmp[i] = std::fabs(src[i] - out_med);
    }
    out_mad = median_inplace(tmp.data(), n);
}

} // namespace echo::numeric
