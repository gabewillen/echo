#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>

#include "echo/concepts.hpp"
#include "echo/numeric.hpp"

namespace echo {

inline constexpr double kPi = 3.141592653589793238462643383279502884;

// Reusable transient workspace for detect_period() (~258 KB for MaxN=4800).
// Can live on stack/SRAM/PSRAM/shared scratch overlay and be reused across channels.
template <std::size_t MaxN = 4800, std::size_t MaxP = 1440>
struct PeriodScratch {
    static constexpr std::size_t max_n = MaxN;
    static constexpr std::size_t max_p = MaxP;
    static constexpr std::size_t max_l = static_cast<std::size_t>((26u * MaxP) / 10u); // 3744

    static constexpr std::size_t calc_max_nfft() noexcept {
        std::size_t n = 1;
        while (n < 2u * MaxN) n <<= 1u;
        return n;
    }
    static constexpr std::size_t max_nfft = calc_max_nfft(); // 16384 for MaxN=4800

    std::array<double, max_nfft> fft_buf{};     // 128 KB (in-place real FFT)
    std::array<double, MaxN> y{};               // 38.4 KB (interpolated signal)
    std::array<double, MaxN + 1u> cs{};         // 38.4 KB (cumulative sum of squares)
    std::array<double, max_l + 1u> r_buf{};     // 30.0 KB (autocorrelation)
    std::array<double, MaxP + 1u> sc_lvl{};     // 11.5 KB (level comb scores)
    std::array<double, MaxP + 1u> sc_d5{};      // 11.5 KB (diff-5 comb scores)
};

static_assert(std::is_trivially_copyable_v<PeriodScratch<>>);

// Zero-dependency freestanding radix-2 real FFT using N/2-point complex Cooley-Tukey.
// Packed spectrum layout matches CMSIS-DSP arm_rfft_fast_f64:
//   buf[0] = Re(X[0]), buf[1] = Re(X[N/2]), buf[2k] = Re(X[k]), buf[2k+1] = Im(X[k]).
struct BuiltinRadix2Fft {
    static void complex_fft_inplace(double* data, std::size_t m, bool inverse) noexcept {
        // Bit-reversal permutation over m complex elements (2*m doubles).
        std::size_t j = 0;
        for (std::size_t i = 1; i < m; ++i) {
            std::size_t bit = m >> 1u;
            while ((j & bit) != 0u) {
                j ^= bit;
                bit >>= 1u;
            }
            j ^= bit;
            if (i < j) {
                const double tr = data[2u * i];
                const double ti = data[2u * i + 1u];
                data[2u * i] = data[2u * j];
                data[2u * i + 1u] = data[2u * j + 1u];
                data[2u * j] = tr;
                data[2u * j + 1u] = ti;
            }
        }

        const double sign = inverse ? 1.0 : -1.0;
        for (std::size_t len = 2; len <= m; len <<= 1u) {
            const std::size_t half = len >> 1u;
            const double ang = sign * (2.0 * kPi / static_cast<double>(len));
            const double wlen_r = std::cos(ang);
            const double wlen_i = std::sin(ang);
            for (std::size_t i = 0; i < m; i += len) {
                double wr = 1.0;
                double wi = 0.0;
                for (std::size_t k = 0; k < half; ++k) {
                    const std::size_t u = 2u * (i + k);
                    const std::size_t v = 2u * (i + k + half);
                    const double vr = data[v] * wr - data[v + 1u] * wi;
                    const double vi = data[v] * wi + data[v + 1u] * wr;
                    const double ur = data[u];
                    const double ui = data[u + 1u];
                    data[u] = ur + vr;
                    data[u + 1u] = ui + vi;
                    data[v] = ur - vr;
                    data[v + 1u] = ui - vi;
                    // Recurrence with exact trig refresh every 64 steps to prevent drift
                    if (((k + 1u) & 63u) == 0u) {
                        const double theta = ang * static_cast<double>(k + 1u);
                        wr = std::cos(theta);
                        wi = std::sin(theta);
                    } else {
                        const double next_wr = wr * wlen_r - wi * wlen_i;
                        wi = wr * wlen_i + wi * wlen_r;
                        wr = next_wr;
                    }
                }
            }
        }

        if (inverse) {
            const double inv_m = 1.0 / static_cast<double>(m);
            for (std::size_t i = 0; i < 2u * m; ++i) {
                data[i] *= inv_m;
            }
        }
    }

    void rfft_inplace(std::span<double> buf, std::size_t nfft) const noexcept {
        if (nfft < 4u) return;
        const std::size_t m = nfft >> 1u;
        double* d = buf.data();
        complex_fft_inplace(d, m, false);

        const double z0_r = d[0];
        const double z0_i = d[1];
        d[0] = z0_r + z0_i; // X[0]
        d[1] = z0_r - z0_i; // X[N/2]

        const std::size_t half_m = m >> 1u;
        const double base_ang = 2.0 * kPi / static_cast<double>(nfft);
        for (std::size_t k = 1; k < half_m; ++k) {
            const std::size_t mk = m - k;
            const double ar = d[2u * k];
            const double ai = d[2u * k + 1u];
            const double br = d[2u * mk];
            const double bi = -d[2u * mk + 1u]; // conj(Z[m - k])

            const double er = 0.5 * (ar + br);
            const double ei = 0.5 * (ai + bi);
            const double or_ = 0.5 * (ai - bi);
            const double oi = -0.5 * (ar - br);

            const double theta = base_ang * static_cast<double>(k);
            const double wr = std::cos(theta);
            const double wi = -std::sin(theta);

            const double tr = wr * or_ - wi * oi;
            const double ti = wr * oi + wi * or_;

            d[2u * k] = er + tr;
            d[2u * k + 1u] = ei + ti;
            d[2u * mk] = er - tr;
            d[2u * mk + 1u] = -(ei - ti);
        }
        // k == m / 2
        d[2u * half_m + 1u] = -d[2u * half_m + 1u];
    }

    void irfft_inplace(std::span<double> buf, std::size_t nfft) const noexcept {
        if (nfft < 4u) return;
        const std::size_t m = nfft >> 1u;
        double* d = buf.data();

        const double x0 = d[0];
        const double xm = d[1];
        d[0] = 0.5 * (x0 + xm);
        d[1] = 0.5 * (x0 - xm);

        const std::size_t half_m = m >> 1u;
        const double base_ang = 2.0 * kPi / static_cast<double>(nfft);
        for (std::size_t k = 1; k < half_m; ++k) {
            const std::size_t mk = m - k;
            const double ar = d[2u * k];
            const double ai = d[2u * k + 1u];
            const double br = d[2u * mk];
            const double bi = -d[2u * mk + 1u]; // conj(X[m - k])

            const double er = 0.5 * (ar + br);
            const double ei = 0.5 * (ai + bi);
            const double dr = 0.5 * (ar - br);
            const double di = 0.5 * (ai - bi);

            const double theta = base_ang * static_cast<double>(k);
            const double wr = std::cos(theta);
            const double wi = std::sin(theta);

            const double or_ = wr * dr - wi * di;
            const double oi = wr * di + wi * dr;

            // Z[k] = E + i * O = (er - oi, ei + or_)
            // Z[m-k] = conj(E - i * O) = (er + oi, -ei + or_)
            d[2u * k] = er - oi;
            d[2u * k + 1u] = ei + or_;
            d[2u * mk] = er + oi;
            d[2u * mk + 1u] = -ei + or_;
        }
        // k == m / 2
        d[2u * half_m + 1u] = -d[2u * half_m + 1u];

        complex_fft_inplace(d, m, true);
    }
};

static_assert(FftBackend<BuiltinRadix2Fft>);

struct PeriodEstimate {
    std::uint16_t period = 1440;
    double score = 0.0;
};

namespace detail {

inline void compute_comb(
    const double* r,
    std::size_t lm,
    std::size_t p_lo,
    std::size_t p_hi,
    double* sc_out
) noexcept {
    for (std::size_t p = 0; p <= p_hi; ++p) sc_out[p] = 0.0;
    const std::size_t hi_p = (p_hi < (2u * lm) / 5u) ? p_hi : ((2u * lm) / 5u);
    for (std::size_t p = p_lo; p <= hi_p; ++p) {
        if (r[p] < r[p - 1u] || r[p] < r[p + 1u]) continue;
        const std::size_t half = p / 2u;
        if (r[p] <= 0.20 || r[2u * p] <= 0.08 || r[2u * p] > r[p] + 0.12) continue;
        double s_sum = 0.0;
        std::size_t m_cnt = 0;
        for (std::size_t mult = 1; mult < 6u; ++mult) {
            const std::size_t pk = mult * p;
            const std::size_t hi = pk + half;
            if (hi > lm) break;
            const std::size_t lo = pk - half;
            s_sum += r[pk] - 0.5 * (r[lo] + r[hi]);
            ++m_cnt;
        }
        if (m_cnt >= 2u) {
            sc_out[p] = s_sum / static_cast<double>(m_cnt);
        }
    }
}

} // namespace detail

// Exact port of echo.ensemble.detect_period(x, min_p=12, max_p=1440).
template <std::size_t MaxN = 4800, std::size_t MaxP = 1440, FftBackend FftT = BuiltinRadix2Fft>
[[nodiscard]] inline PeriodEstimate detect_period(
    std::span<const double> x,
    PeriodScratch<MaxN, MaxP>& scratch,
    const FftT& fft = BuiltinRadix2Fft{},
    std::size_t min_p = 12,
    std::size_t max_p = 1440
) noexcept {
    const std::size_t n = x.size();
    // min_p < 2 would read r[p - 1] at p == 0 and divide by zero in the divisor reduction.
    if (n == 0 || n > MaxN || max_p > MaxP || min_p < 2u || min_p > max_p) {
        return {1440u, 0.0};
    }

    std::size_t n_fin = 0;
    std::size_t first_fin = n;
    double max_abs = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        if (numeric::is_finite(x[i])) {
            if (first_fin == n) first_fin = i;
            const double av = std::fabs(x[i]);
            if (av > max_abs) max_abs = av;
            ++n_fin;
        }
    }
    const std::size_t min_fin = (4u * min_p > 240u) ? (4u * min_p) : 240u;
    if (n_fin < min_fin) {
        return {1440u, 0.0};
    }

    // Keep four powers of the signal plus window lengths inside float64 exponent range.
    constexpr int kPeriodExponent = numeric::kF64MaxExp / 8;
    int exponent = 0;
    if (max_abs > 0.0) (void)std::frexp(max_abs, &exponent);
    const bool rescale = exponent > kPeriodExponent;
    const int scale_shift = kPeriodExponent - exponent;
    const double scaled_first = rescale ? std::ldexp(x[first_fin], scale_shift) : 0.0;
    auto sample_at = [&](std::size_t idx) noexcept -> double {
        return rescale ? (std::ldexp(x[idx], scale_shift) - scaled_first) : x[idx];
    };

    // Linear interpolation matching np.interp(idx, idx[fin], samples)
    double* y = scratch.y.data();
    const double y_first = sample_at(first_fin);
    for (std::size_t i = 0; i <= first_fin; ++i) {
        y[i] = y_first;
    }
    std::size_t prev_fin = first_fin;
    double y_prev = y_first;
    for (std::size_t i = first_fin + 1u; i < n; ++i) {
        if (numeric::is_finite(x[i])) {
            const double yi = sample_at(i);
            y[i] = yi;
            if (i > prev_fin + 1u) {
                const double dy = yi - y_prev;
                const double span_i = static_cast<double>(i - prev_fin);
                for (std::size_t k = prev_fin + 1u; k < i; ++k) {
                    y[k] = y_prev + dy * (static_cast<double>(k - prev_fin) / span_i);
                }
            }
            prev_fin = i;
            y_prev = yi;
        }
    }
    for (std::size_t i = prev_fin + 1u; i < n; ++i) {
        y[i] = y_prev;
    }

    // Linear detrending
    const double mean_idx = 0.5 * static_cast<double>(n - 1u);
    double sum_y = 0.0;
    for (std::size_t i = 0; i < n; ++i) sum_y += y[i];
    const double mean_y = sum_y / static_cast<double>(n);

    double dt = 0.0;
    double num_slope = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double tc = static_cast<double>(i) - mean_idx;
        dt += tc * tc;
        num_slope += tc * (y[i] - mean_y);
    }
    const double slope = (dt > 0.0) ? (num_slope / dt) : 0.0;

    // Store z temporarily in scratch.cs[0..n-1] before compute_acf (no: compute_acf writes cs!).
    // Instead, compute_acf copies sig into fft_buf BEFORE writing cs!
    // Wait: we still need y for d5 after r_lvl! So put z in scratch.cs[0..n-1],
    // wait: compute_acf reads sig into fft_buf first, then writes cs[0..m] using sig!
    // So if sig aliases cs, cs would overwrite sig!
    // Solution: write z into fft_buf[0..n-1] first? No, compute_acf needs sig for cs[i+1]=cs[i]+sig[i]*sig[i].
    // Easy! Compute d5 BEFORE overwriting y, OR compute cs for z right here while building z?
    // Even cleaner: build d5 into r_buf? No, d5 has length n-5 <= 4795 > 3745.
    // Wait: we can run _acf on z AFTER storing d5? No, both need n doubles.
    // Look at fft_buf: fft_buf has size 16384! And we only need sig[0..n-1] to compute cs BEFORE rfft_inplace!
    // YES!! Look:
    //   1. Fill fft_buf[0..n-1] = z[i] (and zero-pad n..nfft-1)
    //   2. Compute cs[0..n] directly from fft_buf[0..n-1] BEFORE calling rfft_inplace!
    //   3. Call rfft_inplace, power spectrum, irfft_inplace!
    //   4. Divide fft_buf[lag] by sqrt(max(cs[n-lag]*(cs[n]-cs[lag]), 1e-24))!
    // Zero extra memory, y stays intact for d5!

    const std::size_t margin_n = (16u > n / 5u) ? 16u : (n / 5u);
    if (n <= margin_n) return {1440u, 0.0};
    const std::size_t cap_l = static_cast<std::size_t>(2.6 * static_cast<double>(max_p));
    const std::size_t l_max = (cap_l < (n - margin_n)) ? cap_l : (n - margin_n);
    const std::size_t p_hi = (max_p < (2u * l_max) / 5u) ? max_p : ((2u * l_max) / 5u);
    if (p_hi < min_p) {
        return {1440u, 0.0};
    }

    auto run_acf_from_fft_buf = [&](std::size_t m, std::size_t lm) noexcept {
        std::size_t nfft = 1;
        while (nfft < 2u * m) nfft <<= 1u;
        double* fb = scratch.fft_buf.data();
        double* cs = scratch.cs.data();
        double* rb = scratch.r_buf.data();
        if (nfft > PeriodScratch<MaxN, MaxP>::max_nfft) {
            for (std::size_t k = 0; k <= lm; ++k) rb[k] = 0.0;
            return;
        }
        cs[0] = 0.0;
        for (std::size_t i = 0; i < m; ++i) {
            cs[i + 1u] = cs[i] + fb[i] * fb[i];
        }
        for (std::size_t i = m; i < nfft; ++i) fb[i] = 0.0;

        std::span<double> view(fb, nfft);
        fft.rfft_inplace(view, nfft);
        fb[0] = fb[0] * fb[0];
        fb[1] = fb[1] * fb[1];
        for (std::size_t k = 1; k < (nfft >> 1u); ++k) {
            const double re = fb[2u * k];
            const double im = fb[2u * k + 1u];
            fb[2u * k] = re * re + im * im;
            fb[2u * k + 1u] = 0.0;
        }
        fft.irfft_inplace(view, nfft);

        if (fb[0] <= 1e-12) {
            for (std::size_t k = 0; k <= lm; ++k) rb[k] = 0.0;
            return;
        }
        const double total_e = cs[m];
        for (std::size_t lag = 0; lag <= lm; ++lag) {
            const double denom_sq = numeric::max_d(cs[m - lag] * (total_e - cs[lag]), 1e-24);
            rb[lag] = fb[lag] / std::sqrt(denom_sq);
        }
    };

    // 1. Level ACF on detrended z
    for (std::size_t i = 0; i < n; ++i) {
        const double tc = static_cast<double>(i) - mean_idx;
        scratch.fft_buf[i] = (y[i] - mean_y) - slope * tc;
    }
    run_acf_from_fft_buf(n, l_max);
    detail::compute_comb(scratch.r_buf.data(), l_max, min_p, p_hi, scratch.sc_lvl.data());

    // 2. Diff-5 ACF
    constexpr std::size_t w = 5;
    for (std::size_t p = 0; p <= p_hi; ++p) scratch.sc_d5[p] = 0.0;
    if (n > w) {
        const std::size_t md = n - w;
        const std::size_t margin_d = (16u > md / 5u) ? 16u : (md / 5u);
        if (md > margin_d) {
            const std::size_t l_max_d = (l_max < (md - margin_d)) ? l_max : (md - margin_d);
            if (l_max_d >= 90u) {
                double sum_d5 = 0.0;
                for (std::size_t i = 0; i < md; ++i) {
                    const double dv = y[i + w] - y[i];
                    scratch.fft_buf[i] = dv;
                    sum_d5 += dv;
                }
                const double mean_d5 = sum_d5 / static_cast<double>(md);
                for (std::size_t i = 0; i < md; ++i) {
                    scratch.fft_buf[i] -= mean_d5;
                }
                run_acf_from_fft_buf(md, l_max_d);
                const std::size_t p_lo_d5 = (min_p > 36u) ? min_p : 36u;
                detail::compute_comb(scratch.r_buf.data(), l_max_d, p_lo_d5, p_hi, scratch.sc_d5.data());
            }
        }
    }

    // Merge scores & find argmax
    std::size_t best_p = 0;
    double best_sc = -1.0;
    for (std::size_t p = 0; p <= p_hi; ++p) {
        const double sc = numeric::max_d(scratch.sc_lvl[p], scratch.sc_d5[p]);
        scratch.sc_lvl[p] = sc;
        if (sc > best_sc) {
            best_sc = sc;
            best_p = p;
        }
    }
    if (best_sc < 0.30) {
        return {1440u, best_sc};
    }

    // Fundamental divisor reduction (cancelling odd harmonics)
    std::size_t chosen = best_p;
    const std::size_t max_div = best_p / min_p;
    for (std::size_t div = max_div; div > 1u; --div) {
        const std::int64_t cand_i = numeric::round_half_to_even(
            static_cast<double>(best_p) / static_cast<double>(div)
        );
        if (cand_i < static_cast<std::int64_t>(min_p)) continue;
        const std::size_t cand = static_cast<std::size_t>(cand_i);
        const std::size_t lo_c = (cand > min_p + 2u) ? (cand - 2u) : min_p;
        const std::size_t hi_c = (cand + 2u < p_hi) ? (cand + 2u) : p_hi;
        std::size_t sub_p = lo_c;
        double sub_best = scratch.sc_lvl[lo_c];
        for (std::size_t p = lo_c + 1u; p <= hi_c; ++p) {
            if (scratch.sc_lvl[p] > sub_best) {
                sub_best = scratch.sc_lvl[p];
                sub_p = p;
            }
        }
        const double thresh = numeric::max_d(0.30, 0.40 * best_sc);
        if (scratch.sc_lvl[sub_p] >= thresh) {
            chosen = sub_p;
            break;
        }
    }
    return {static_cast<std::uint16_t>(chosen), scratch.sc_lvl[chosen]};
}

} // namespace echo
