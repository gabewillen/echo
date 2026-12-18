#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>

#include "echo/concepts.hpp"
#include "echo/config.hpp"
#include "echo/fft.hpp"
#include "echo/numeric.hpp"
#include "echo/storage.hpp"

namespace echo::ensemble {

inline constexpr std::array<std::uint16_t, 8> kArLags = {1, 2, 3, 5, 10, 20, 40, 60};
inline constexpr double kArHalfLife = 2880.0;

[[nodiscard]] inline constexpr std::size_t effective_stride(
    std::uint16_t period,
    std::size_t width,
    std::size_t base_stride
) noexcept {
    if (period == 1440u) return base_stride;
    const std::size_t s = (static_cast<std::size_t>(period) + width / 2u) / width;
    return s > 1u ? s : 1u;
}

[[nodiscard]] inline constexpr double scale_decay(
    std::uint16_t period,
    double base_val,
    double floor_val
) noexcept {
    if (period == 1440u) return base_val;
    const double scaled = base_val * (static_cast<double>(period) / 1440.0);
    return scaled > floor_val ? scaled : floor_val;
}

// Horizon index closest in log-space to max(1.0, period / 36.0).
// Comparing max(x / target, target / x) is mathematically equivalent to
// |log(x) - log(target)| while staying 100% constexpr in C++20.
template <std::size_t NumHorizons>
[[nodiscard]] inline constexpr std::size_t fast_horizon_index(
    const std::array<std::uint16_t, NumHorizons>& hs,
    std::uint16_t period = 1440u
) noexcept {
    static_assert(NumHorizons >= 1u, "horizons must be non-empty");
    const double raw_target = static_cast<double>(period) / 36.0;
    const double target = (raw_target > 1.0) ? raw_target : 1.0;
    auto log_ratio = [target](std::uint16_t h) noexcept -> double {
        const double x = (static_cast<double>(h) > 1.0) ? static_cast<double>(h) : 1.0;
        return (x >= target) ? (x / target) : (target / x);
    };
    std::size_t best_i = 0u;
    double best_r = log_ratio(hs[0]);
    for (std::size_t i = 1u; i < NumHorizons; ++i) {
        const double r = log_ratio(hs[i]);
        if (r < best_r) {
            best_r = r;
            best_i = i;
        }
    }
    return best_i;
}

template <std::size_t Capacity, HistoryStore<Capacity> StoreT>
[[nodiscard]] inline double history_value(
    const StoreT& hist,
    std::int64_t index,
    std::size_t j,
    double fallback
) noexcept {
    if (index < 0) return fallback;
    const double v = hist.read(index, j);
    return numeric::is_finite(v) ? v : fallback;
}

struct PhaseMedianResult {
    double median;
    double support;
};

template <std::size_t Capacity, HistoryStore<Capacity> StoreT>
[[nodiscard]] inline PhaseMedianResult seasonal_phase_median(
    const StoreT& hist,
    std::int64_t t_now,
    std::size_t j,
    std::int64_t rem,
    std::int64_t period
) noexcept {
    std::array<double, 7> vals{};
    std::size_t n = 0;
    for (std::int64_t days = 1; days <= 7; ++days) {
        const std::int64_t k = (rem > 0) ? (t_now + rem - days * period) : (t_now - days * period);
        const double v = history_value<Capacity>(hist, k, j, numeric::kNan);
        if (numeric::is_finite(v)) {
            vals[n++] = v;
        }
    }
    if (n == 0u) {
        return {numeric::kNan, 0.0};
    }
    return {numeric::median_inplace(vals.data(), n), static_cast<double>(n) / 7.0};
}

template <std::size_t Capacity, HistoryStore<Capacity> StoreT>
[[nodiscard]] inline double target_base_at_rem(
    const StoreT& hist,
    std::int64_t t_now,
    std::size_t j,
    std::int64_t rem,
    std::int64_t period,
    double mu_j
) noexcept {
    const auto pm = seasonal_phase_median<Capacity>(hist, t_now, j, rem, period);
    if (!numeric::is_finite(pm.median)) {
        return mu_j;
    }
    constexpr double kFullWeightCycles = 3.0;
    const double cycles = numeric::min_d(kFullWeightCycles, pm.support * 7.0);
    return numeric::segment_value(cycles, 0.0, kFullWeightCycles, mu_j, pm.median);
}

template <std::size_t Capacity, HistoryStore<Capacity> StoreT>
[[nodiscard]] inline double extrapolate_prediction(
    const StoreT& hist,
    std::int64_t t_now,
    std::size_t j,
    double h,
    double h_max,
    double p_max,
    std::uint16_t period,
    double mu_j,
    bool is_binary
) noexcept {
    const std::int64_t p = static_cast<std::int64_t>(period);
    auto phase_rem_i = [p](std::int64_t tick) noexcept -> std::int64_t {
        const std::int64_t r = tick % p;
        return (r < 0) ? (r + p) : r;
    };
    const std::int64_t h_max_i = static_cast<std::int64_t>(h_max);
    const double tb_max = target_base_at_rem<Capacity>(hist, t_now, j, phase_rem_i(h_max_i), p, mu_j);

    double anchor = tb_max;
    double other = tb_max;
    double distance = 0.0;
    if (h < 9e15) {
        const std::int64_t nearest = numeric::round_half_to_even(h);
        const double nearest_d = static_cast<double>(nearest);
        anchor = (nearest_d == h_max)
                     ? tb_max
                     : target_base_at_rem<Capacity>(hist, t_now, j, phase_rem_i(nearest), p, mu_j);
        distance = std::fabs(h - nearest_d);
        if (distance > 0.0) {
            const std::int64_t other_tick = nearest + ((h > nearest_d) ? 1 : -1);
            other = target_base_at_rem<Capacity>(hist, t_now, j, phase_rem_i(other_tick), p, mu_j);
        } else {
            other = anchor;
        }
    } else {
        const double f_rem = std::fmod(h, static_cast<double>(p));
        const std::int64_t rem = (f_rem >= 0.0) ? static_cast<std::int64_t>(f_rem) : 0;
        anchor = target_base_at_rem<Capacity>(hist, t_now, j, rem, p, mu_j);
        other = anchor;
        distance = 0.0;
    }

    const double tau_p = numeric::max_d(static_cast<double>(period), h_max);
    const double elapsed = (h - h_max) / tau_p;
    constexpr double kLn2 = 0.693147180559945309417232121458176568;
    double pred = 0.0;
    if (elapsed <= kLn2) {
        const double change = numeric::scaled_delta(tb_max, p_max, -std::expm1(-elapsed));
        const double phase = numeric::scaled_delta(other, anchor, distance);
        const std::array<double, 5> terms = {anchor, -tb_max, phase, p_max, change};
        pred = numeric::fsum_fixed(terms);
        if (!numeric::is_finite(pred)) {
            const std::array<double, 5> scaled = {
                anchor * 0.125, -tb_max * 0.125, phase * 0.125, p_max * 0.125, change * 0.125
            };
            pred = 8.0 * numeric::fsum_fixed(scaled);
        }
        pred = numeric::clamp_d(pred, -numeric::kF64Max, numeric::kF64Max);
    } else {
        const double tb_h = numeric::segment_value(distance, 0.0, 1.0, anchor, other);
        const double decay = std::exp(-elapsed);
        const double anomaly = p_max - tb_max;
        if (numeric::is_finite(anomaly)) {
            pred = numeric::clamp_d(tb_h + decay * anomaly, -numeric::kF64Max, numeric::kF64Max);
        } else {
            pred = numeric::seasonal_change(tb_h, decay * p_max, decay * tb_max);
        }
    }
    if (is_binary) {
        pred = numeric::clamp_d(pred, 0.0, 1.0);
    }
    return pred;
}

struct DayWeightsResult {
    std::array<double, 6> weights{};
    double conf = 0.0;
};

template <auto Cfg, HistoryStore<Cfg.capacity> StoreT>
[[nodiscard]] inline DayWeightsResult day_weights(
    const StoreT& hist,
    const EnsembleHot<Cfg>& s,
    std::int64_t t,
    std::uint16_t period,
    ChannelRole target_role = ChannelRole::State
) noexcept {
    constexpr std::size_t D = Cfg.capacity;
    const bool exo_only = (target_role == ChannelRole::Exogenous);
    const bool allow_sink_fallback = (target_role == ChannelRole::Sink);
    const std::int64_t p = static_cast<std::int64_t>(period);
    const std::array<std::int64_t, 4> shape_lags = {
        (p / 24 > 1) ? (p / 24) : 1,
        (p / 12 > 2) ? (p / 12) : 2,
        (p / 6 > 4) ? (p / 6) : 4,
        (p / 3 > 8) ? (p / 3) : 8,
    };

    std::array<double, 6> dist{};
    for (auto& v : dist) v = numeric::kNan;

    for (std::size_t k = 0; k < 6u; ++k) {
        const std::int64_t b = t - static_cast<std::int64_t>(k + 1u) * p;
        if (b < 0 || !hist.has_tick(b)) continue;

        double total = 0.0;
        std::size_t n = 0;
        for (std::size_t c = 0; c < D; ++c) {
            const ChannelRole rc = s.role(c);
            const bool is_bin_c = s.is_binary(c);
            if (exo_only) {
                if (rc != ChannelRole::Exogenous || is_bin_c) continue;
            } else {
                if ((rc != ChannelRole::State && rc != ChannelRole::Exogenous) || is_bin_c) {
                    continue;
                }
            }
            const double xn = history_value<D>(hist, t, c, numeric::kNan);
            const double xb = history_value<D>(hist, b, c, numeric::kNan);
            if (!numeric::is_finite(xn) || !numeric::is_finite(xb)) continue;
            total += numeric::min_d(4.0, std::fabs(xn - xb) / s.scale[c]);
            ++n;
            for (const std::int64_t lag : shape_lags) {
                const double pn = history_value<D>(hist, t - lag, c, xn);
                const double pb = history_value<D>(hist, b - lag, c, xb);
                total += numeric::min_d(4.0, std::fabs((xn - pn) - (xb - pb)) / s.scale[c]);
                ++n;
            }
        }
        if (n == 0u) {
            for (std::size_t c = 0; c < D; ++c) {
                const ChannelRole rc = s.role(c);
                if (exo_only) {
                    if (rc != ChannelRole::Exogenous) continue;
                } else if (rc == ChannelRole::Sink) {
                    continue;
                }
                const double xn = history_value<D>(hist, t, c, numeric::kNan);
                const double xb = history_value<D>(hist, b, c, numeric::kNan);
                if (!numeric::is_finite(xn) || !numeric::is_finite(xb)) continue;
                total += numeric::min_d(4.0, std::fabs(xn - xb) / s.scale[c]);
                ++n;
                for (const std::int64_t lag : shape_lags) {
                    const double pn = history_value<D>(hist, t - lag, c, xn);
                    const double pb = history_value<D>(hist, b - lag, c, xb);
                    total += numeric::min_d(4.0, std::fabs((xn - pn) - (xb - pb)) / s.scale[c]);
                    ++n;
                }
            }
        }
        if (n == 0u && allow_sink_fallback) {
            for (std::size_t c = 0; c < D; ++c) {
                const double xn = history_value<D>(hist, t, c, numeric::kNan);
                const double xb = history_value<D>(hist, b, c, numeric::kNan);
                if (!numeric::is_finite(xn) || !numeric::is_finite(xb)) continue;
                total += numeric::min_d(4.0, std::fabs(xn - xb) / s.scale[c]);
                ++n;
                for (const std::int64_t lag : shape_lags) {
                    const double pn = history_value<D>(hist, t - lag, c, xn);
                    const double pb = history_value<D>(hist, b - lag, c, xb);
                    total += numeric::min_d(4.0, std::fabs((xn - pn) - (xb - pb)) / s.scale[c]);
                    ++n;
                }
            }
        }
        if (n > 0u) {
            dist[k] = total / static_cast<double>(n);
        }
    }

    DayWeightsResult res{};
    std::array<double, 6> live{};
    std::size_t n_live = 0;
    double sum_live = 0.0;
    double best = numeric::kInf;
    for (std::size_t k = 0; k < 6u; ++k) {
        if (numeric::is_finite(dist[k])) {
            live[n_live++] = dist[k];
            sum_live += dist[k];
            if (dist[k] < best) best = dist[k];
        }
    }
    if (n_live > 0u) {
        const double med = numeric::median_inplace(live.data(), n_live);
        const double tau = numeric::max_d(med, 1e-6);
        for (std::size_t k = 0; k < 6u; ++k) {
            if (numeric::is_finite(dist[k])) {
                res.weights[k] = std::exp(-(dist[k] - best) / tau);
            }
        }
        const double mean_live = sum_live / static_cast<double>(n_live);
        res.conf = 1.0 - best / numeric::max_d(mean_live, 1e-9);
    }
    return res;
}

struct AnalogResult {
    double weighted = 0.0;
    double best = 0.0;
};

template <std::size_t Capacity, HistoryStore<Capacity> StoreT>
[[nodiscard]] inline AnalogResult analog(
    const StoreT& hist,
    std::int64_t t,
    std::size_t j,
    std::uint16_t horizon,
    const std::array<double, 6>& weights,
    std::uint16_t period
) noexcept {
    const std::int64_t p = static_cast<std::int64_t>(period);
    const std::int64_t rem = static_cast<std::int64_t>(horizon) % p;
    if (rem == 0) return {0.0, 0.0};

    double num = 0.0;
    double den = 0.0;
    double best_v = 0.0;
    double best_w = -1.0;
    for (std::size_t k = 0; k < 6u; ++k) {
        const double w = weights[k];
        if (w <= 0.0) continue;
        const std::int64_t b = t - static_cast<std::int64_t>(k + 1u) * p;
        const double u = history_value<Capacity>(hist, b, j, numeric::kNan);
        const double v = history_value<Capacity>(hist, b + rem, j, numeric::kNan);
        if (!numeric::is_finite(u) || !numeric::is_finite(v)) continue;
        num += w * (v - u);
        den += w;
        if (w > best_w) {
            best_w = w;
            best_v = v - u;
        }
    }
    if (den <= 0.0) return {0.0, 0.0};
    return {num / den, best_v};
}

struct SeasonsResult {
    double day;
    double median;
    double day_change;
    double median_change;
    double base;
    double mbase;
    double support;
};

template <std::size_t Capacity, HistoryStore<Capacity> StoreT>
[[nodiscard]] inline SeasonsResult seasons(
    const StoreT& hist,
    std::int64_t t,
    std::size_t j,
    std::uint16_t horizon,
    double anchor,
    std::uint16_t period
) noexcept {
    const std::int64_t p = static_cast<std::int64_t>(period);
    const std::int64_t rem = static_cast<std::int64_t>(horizon) % p;
    std::array<double, 7> vals{};
    std::array<double, 7> bases{};
    std::size_t n = 0;
    for (std::int64_t days = 1; days <= 7; ++days) {
        const std::int64_t b = t - days * p;
        const std::int64_t k = (rem > 0) ? (t + rem - days * p) : b;
        const double v = history_value<Capacity>(hist, k, j, numeric::kNan);
        const double u = history_value<Capacity>(hist, b, j, numeric::kNan);
        if (numeric::is_finite(v) && numeric::is_finite(u)) {
            vals[n] = v;
            bases[n] = u;
            ++n;
        }
    }
    const std::int64_t day_idx = (rem > 0) ? (t + rem - p) : (t - p);
    const double day = history_value<Capacity>(hist, day_idx, j, anchor);
    const double base = history_value<Capacity>(hist, t - p, j, anchor);
    double med = anchor;
    double mbase = anchor;
    if (n > 0u) {
        med = numeric::median_inplace(vals.data(), n);
        mbase = numeric::median_inplace(bases.data(), n);
    }
    return {
        day,
        med,
        numeric::seasonal_change(anchor, day, base),
        numeric::seasonal_change(anchor, med, mbase),
        base,
        mbase,
        static_cast<double>(n) / 7.0,
    };
}

// Horizon-invariant part of context() — hoisted out of the `for h` loop at issue time!
template <auto Cfg>
struct InvariantContext {
    std::array<double, Cfg.ar_features> ax{};
    std::array<double, Cfg.d_features()> dx{};
    std::array<double, Cfg.elf_features> ex{};
    std::array<double, Cfg.s_features> sx_base{}; // slots 0..5, 11, 14..17 pre-filled & clipped
    double anchor = 0.0;
    double mean_val = 0.0;
    bool valid = false;
};

template <auto Cfg, HistoryStore<Cfg.capacity> StoreT>
[[nodiscard]] inline InvariantContext<Cfg> build_invariant_context(
    const StoreT& hist,
    const EnsembleHot<Cfg>& s,
    const EnsembleRings<Cfg>& rings,
    std::int64_t t,
    std::size_t j,
    double day_conf,
    std::uint16_t period
) noexcept {
    constexpr std::size_t D = Cfg.capacity;
    constexpr std::size_t W = Cfg.width;

    InvariantContext<Cfg> ctx{};
    const double anchor = history_value<D>(hist, t, j, numeric::kNan);
    if (!numeric::is_finite(anchor)) {
        return ctx;
    }
    ctx.valid = true;
    ctx.anchor = anchor;

    const double first_j = s.first[j];
    const double scale_j = s.scale[j];

    // 1. AR features
    ctx.ax[0] = 1.0;
    for (std::size_t q = 0; q < kArLags.size(); ++q) {
        const double past = history_value<D>(hist, t - static_cast<std::int64_t>(kArLags[q]), j, anchor);
        ctx.ax[1u + q] = numeric::clamp_d((anchor - past) / scale_j, -30.0, 30.0);
    }

    // 2. Windowed DLinear & ELF features
    const std::size_t eff_stride = effective_stride(period, W, Cfg.stride);
    std::array<double, W> win{};
    for (std::size_t q = 0; q < W; ++q) {
        const std::int64_t idx =
            t - static_cast<std::int64_t>((W - 1u - q) * eff_stride);
        const double past = history_value<D>(hist, idx, j, anchor);
        win[q] = numeric::clamp_d((past - first_j) / scale_j, -30.0, 30.0);
    }

    // Sequential mean accumulation (matching ensemble.py lines 723-726 bit-for-bit)
    double total = 0.0;
    for (std::size_t q = 0; q < W; ++q) total += win[q];
    const double mean = total / static_cast<double>(W);
    ctx.mean_val = numeric::physical_value(first_j, scale_j, mean);

    // DLinear moving-average decomposition (kernel size 25, endpoint padding)
    std::array<double, W + 1u> prefix{};
    prefix[0] = 0.0;
    for (std::size_t q = 0; q < W; ++q) {
        prefix[q + 1u] = prefix[q] + win[q];
    }
    for (std::size_t q = 0; q < W; ++q) {
        const int left = static_cast<int>(q) - 12;
        const int right = static_cast<int>(q) + 12;
        const std::size_t hi = (right + 1 < static_cast<int>(W)) ? static_cast<std::size_t>(right + 1) : W;
        const std::size_t lo = (left > 0) ? static_cast<std::size_t>(left) : 0u;
        double smoothed = prefix[hi] - prefix[lo];
        if (left < 0) smoothed += static_cast<double>(-left) * win[0];
        if (right >= static_cast<int>(W)) {
            smoothed += static_cast<double>(right - static_cast<int>(W) + 1) * win[W - 1u];
        }
        const double trend = smoothed / 25.0;
        ctx.dx[q] = win[q] - trend;
        ctx.dx[W + q] = trend;
    }
    ctx.dx[2u * W] = 1.0;
    ctx.dx[2u * W + 1u] = 1.0;

    // ELF masked orthogonal Fourier coordinates (ascending q accumulation)
    for (std::size_t f = 0; f < Cfg.elf_features; ++f) ctx.ex[f] = 0.0;
    for (std::size_t q = 0; q < W; ++q) {
        const double centered = win[q] - mean;
        for (std::size_t f = 0; f < Cfg.elf_features; ++f) {
            ctx.ex[f] += centered * s.fourier[f][q];
        }
    }

    // 3. Horizon-invariant seasonal/analog features
    ctx.sx_base[0] = 1.0;
    std::array<std::int64_t, 5> sx_lags{};
    if (period == 1440u) {
        sx_lags = {10, 40, 120, 480, 1440};
    } else {
        const std::int64_t p = static_cast<std::int64_t>(period);
        auto sc_lag = [&](std::int64_t mult, std::int64_t floor_v) noexcept {
            const std::int64_t v = (mult * p + 720) / 1440;
            return v > floor_v ? v : floor_v;
        };
        sx_lags = {
            sc_lag(10, 1),
            sc_lag(40, 2),
            sc_lag(120, 4),
            sc_lag(480, 8),
            p,
        };
    }
    for (std::size_t q = 0; q < 5u; ++q) {
        const double past = history_value<D>(hist, t - sx_lags[q], j, anchor);
        ctx.sx_base[1u + q] = numeric::clamp_d((anchor - past) / scale_j, -30.0, 30.0);
    }

    const std::uint16_t raw_age = rings.age_at(t, j);
    const double age_feat =
        (raw_age != kAgeNan) ? numeric::min_d(1.0, static_cast<double>(raw_age) / 480.0) : 1.0;
    ctx.sx_base[11] = numeric::clamp_d(age_feat, -30.0, 30.0);
    ctx.sx_base[14] = numeric::clamp_d(day_conf, -30.0, 30.0);

    constexpr std::array<std::int64_t, 3> short_lags = {3, 5, 20};
    for (std::size_t q = 0; q < 3u; ++q) {
        const double past = history_value<D>(hist, t - short_lags[q], j, anchor);
        ctx.sx_base[15u + q] = numeric::clamp_d((anchor - past) / scale_j, -30.0, 30.0);
    }
    return ctx;
}

template <auto Cfg, HistoryStore<Cfg.capacity> StoreT>
inline SeasonsResult fill_horizon_sx(
    const StoreT& hist,
    const InvariantContext<Cfg>& inv,
    std::int64_t t,
    std::size_t j,
    double scale_j,
    std::uint16_t horizon,
    const std::array<double, 6>& day_w,
    std::uint16_t period,
    std::array<double, Cfg.s_features>& sx_out
) noexcept {
    constexpr std::size_t D = Cfg.capacity;
    sx_out = inv.sx_base;
    const SeasonsResult sr = seasons<D>(hist, t, j, horizon, inv.anchor, period);
    const AnalogResult ar = analog<D>(hist, t, j, horizon, day_w, period);
    sx_out[6] = numeric::clamp_d((sr.day - inv.anchor) / scale_j, -30.0, 30.0);
    sx_out[7] = numeric::clamp_d((sr.median - inv.anchor) / scale_j, -30.0, 30.0);
    sx_out[8] = numeric::clamp_d((sr.day_change - inv.anchor) / scale_j, -30.0, 30.0);
    sx_out[9] = numeric::clamp_d((sr.median_change - inv.anchor) / scale_j, -30.0, 30.0);
    sx_out[10] = numeric::clamp_d((inv.anchor - sr.mbase) / scale_j, -30.0, 30.0);
    sx_out[12] = numeric::clamp_d(ar.weighted / scale_j, -30.0, 30.0);
    sx_out[13] = numeric::clamp_d(ar.best / scale_j, -30.0, 30.0);
    return sr;
}

// Period refresh matching echo.ensemble.refresh_periods() verbatim.
// Returns bitmask of channels whose cadence changed substantially (|new_p - old_p| > 3).
template <auto Cfg, HistoryStore<Cfg.capacity> StoreT, FftBackend FftT = BuiltinRadix2Fft>
[[nodiscard]] inline std::uint64_t refresh_periods(
    std::int64_t t,
    EnsembleHot<Cfg>& s,
    EnsembleRings<Cfg>& rings,
    const StoreT& hist,
    PeriodScratch<>& scratch,
    bool share_consensus,
    const FftT& fft = BuiltinRadix2Fft{},
    const double* learn_weights = nullptr
) noexcept {
    constexpr std::size_t D = Cfg.capacity;
    constexpr std::size_t H = Cfg.num_horizons;
    constexpr std::size_t W = Cfg.width;

    if (t < 720 || !(t == 720 || t == 1440 || t == 2880 || t == 4800 || (t > 4800 && (t % 2880) == 0))) {
        return 0ull;
    }

    const std::size_t span = hist.span();
    std::size_t win_n = static_cast<std::size_t>(t);
    if (win_n > 4800u) win_n = 4800u;
    if (win_n > span) win_n = span;
    const std::int64_t start = t - static_cast<std::int64_t>(win_n);

    std::array<std::uint16_t, D> cand_p{};
    std::array<double, D> cand_sc{};
    for (std::size_t j = 0; j < D; ++j) {
        cand_p[j] = 1440u;
        cand_sc[j] = 0.0;
    }

    struct StrongHit {
        std::uint16_t p;
        double sc;
    };
    auto best_period_consensus = [](const std::array<StrongHit, D>& hits,
                                    std::size_t n_hits,
                                    std::size_t active_n,
                                    std::uint16_t& out_p,
                                    double& out_sc) noexcept -> bool {
        if (n_hits == 0u) {
            out_p = 1440u;
            out_sc = 0.0;
            return false;
        }
        const std::size_t quorum = (active_n >= 3u) ? 2u : 1u;
        std::uint16_t best_cluster_p = 1440u;
        double best_cluster_sc = 0.0;
        std::size_t best_cluster_sz = 0;
        std::array<double, D> member_ps{};
        for (std::size_t a = 0; a < n_hits; ++a) {
            const int p_anchor = static_cast<int>(hits[a].p);
            std::size_t m_cnt = 0;
            double sc_sum = 0.0;
            for (std::size_t b = 0; b < n_hits; ++b) {
                const int diff = static_cast<int>(hits[b].p) - p_anchor;
                if (diff >= -3 && diff <= 3) {
                    member_ps[m_cnt++] = static_cast<double>(hits[b].p);
                    sc_sum += hits[b].sc;
                }
            }
            if (m_cnt >= quorum) {
                const double mean_sc = sc_sum / static_cast<double>(m_cnt);
                if (m_cnt > best_cluster_sz ||
                    (m_cnt == best_cluster_sz && mean_sc > best_cluster_sc)) {
                    best_cluster_sz = m_cnt;
                    best_cluster_sc = mean_sc;
                    const double med_p = numeric::median_inplace(member_ps.data(), m_cnt);
                    best_cluster_p = static_cast<std::uint16_t>(numeric::round_half_to_even(med_p));
                }
            }
        }
        if (best_cluster_sz >= quorum) {
            out_p = best_cluster_p;
            out_sc = best_cluster_sc;
            return true;
        }
        out_p = 1440u;
        out_sc = 0.0;
        return false;
    };

    std::array<StrongHit, D> hits_exo{};
    std::array<StrongHit, D> hits_state{};
    std::array<StrongHit, D> hits_sink{};
    std::size_t n_exo = 0;
    std::size_t n_state = 0;
    std::size_t n_sink = 0;
    std::size_t active_exo = 0;
    std::size_t active_state = 0;
    std::size_t active_sink = 0;

    for (std::size_t j = 0; j < D; ++j) {
        const ChannelRole rj = s.role(j);
        if (s.is_binary(j) || rj == ChannelRole::Control || !numeric::is_finite(s.last[j])) {
            continue;
        }
        std::span<double> series(scratch.fft_buf.data(), win_n);
        (void)hist.read_channel_window(start, win_n, j, series);
        const PeriodEstimate est = detect_period(
            std::span<const double>(series.data(), win_n), scratch, fft
        );
        cand_p[j] = est.period;
        cand_sc[j] = est.score;
        ++active_sink;
        if (rj == ChannelRole::Exogenous) {
            ++active_exo;
            ++active_state;
        } else if (rj == ChannelRole::State) {
            ++active_state;
        }
        if (est.score >= 0.40) {
            const StrongHit hit{est.period, est.score};
            hits_sink[n_sink++] = hit;
            if (rj == ChannelRole::Exogenous) {
                hits_exo[n_exo++] = hit;
                hits_state[n_state++] = hit;
            } else if (rj == ChannelRole::State) {
                hits_state[n_state++] = hit;
            }
        }
    }

    // Multi-channel consensus stays strictly causally isolated:
    // - exogenous uses only exogenous
    // - state uses state + exogenous (never sink)
    // - sink may use state + exogenous + sink
    if (share_consensus) {
        std::uint16_t exo_p = 1440u, st_p = 1440u, sk_p = 1440u;
        double exo_sc = 0.0, st_sc = 0.0, sk_sc = 0.0;
        const bool has_exo_c = best_period_consensus(hits_exo, n_exo, active_exo, exo_p, exo_sc);
        const bool has_st_c = best_period_consensus(hits_state, n_state, active_state, st_p, st_sc);
        const bool has_sk_c = best_period_consensus(hits_sink, n_sink, active_sink, sk_p, sk_sc);
        for (std::size_t j = 0; j < D; ++j) {
            const ChannelRole rj = s.role(j);
            if (s.is_binary(j) || rj == ChannelRole::Control || !numeric::is_finite(s.last[j])) {
                continue;
            }
            if (cand_sc[j] >= 0.30) continue;
            if (rj == ChannelRole::Exogenous && has_exo_c) {
                cand_p[j] = exo_p;
                cand_sc[j] = 0.8 * exo_sc;
            } else if (rj == ChannelRole::State && has_st_c) {
                cand_p[j] = st_p;
                cand_sc[j] = 0.8 * st_sc;
            } else if (rj == ChannelRole::Sink && has_sk_c) {
                cand_p[j] = sk_p;
                cand_sc[j] = 0.8 * sk_sc;
            }
        }
    }

    std::uint64_t changed_mask = 0ull;
    const double inv_r = numeric::min_d(numeric::kPrecisionCap, 1.0 / Cfg.ridge);
    const double inv_w = 1.0 / static_cast<double>(W);
    for (std::size_t j = 0; j < D; ++j) {
        const ChannelRole rj = s.role(j);
        if (s.is_binary(j) || rj == ChannelRole::Control || !numeric::is_finite(s.last[j])) {
            continue;
        }
        // Frozen channels (learn weight 0 or NaN) keep period, score and learners untouched.
        if (learn_weights != nullptr && !(learn_weights[j] > 0.0)) continue;
        if (cand_sc[j] < 0.30) continue;
        const int old_p = static_cast<int>(s.period[j]);
        const double old_sc = s.period_score[j];
        const int new_p = static_cast<int>(cand_p[j]);
        const double new_sc = cand_sc[j];
        if (new_p == old_p) {
            if (new_sc > old_sc) s.period_score[j] = new_sc;
            continue;
        }
        if (old_p != 1440 && new_p > old_p) {
            const std::int64_t mult = numeric::round_half_to_even(
                static_cast<double>(new_p) / static_cast<double>(old_p)
            );
            const std::int64_t tol_m = (4 > mult * 2) ? 4 : (mult * 2);
            const std::int64_t diff_m = static_cast<std::int64_t>(new_p) - mult * static_cast<std::int64_t>(old_p);
            if (mult >= 2 && (diff_m >= -tol_m && diff_m <= tol_m)) {
                continue;
            }
        }
        const int abs_diff = (new_p >= old_p) ? (new_p - old_p) : (old_p - new_p);
        if (old_p == 1440 || abs_diff <= 3 || new_sc > old_sc + 0.25) {
            s.period[j] = static_cast<std::uint16_t>(new_p);
            s.period_score[j] = new_sc;
            if (abs_diff > 3) {
                changed_mask |= (1ull << j);
                for (std::size_t h = 0; h < H; ++h) {
                    for (std::size_t q = 0; q < 2u * W; ++q) s.dlinear_weights[h][j][q] = inv_w;
                    s.dlinear_weights[h][j][2u * W] = 0.0;
                    s.dlinear_weights[h][j][2u * W + 1u] = 0.0;

                    for (std::size_t q = 0; q < Cfg.elf_features; ++q) s.elf_weights[h][j][q] = 0.0;
                    s.elf_precision[h][j].set_identity(inv_r);

                    for (std::size_t q = 0; q < Cfg.s_features; ++q) {
                        s.analog_weights[h][j][q] = 0.0;
                        s.cumulative_weights[h][j][q] = 0.0;
                    }
                    s.analog_precision[h][j].set_identity(inv_r);
                    s.cumulative_precision[h][j].set_identity(inv_r);

                    for (std::size_t k = 0; k < Cfg.issued_arms; ++k) s.risk[h][j][k] = 0.0;
                    s.risk_count[h][j] = 0;
                }
                rings.clear_channel_issued(j);
            }
        }
    }
    return changed_mask;
}

// One integer-minute ensemble step (exact match to echo.ensemble.step).
template <auto Cfg, HistoryStore<Cfg.capacity> StoreT>
inline void step(
    std::span<const double, Cfg.capacity> raw,
    std::int64_t t,
    bool gate,
    EnsembleHot<Cfg>& s,
    EnsembleRings<Cfg>& rings,
    StoreT& hist,
    const double* learn_weights = nullptr
) noexcept {
    constexpr std::size_t D = Cfg.capacity;
    constexpr std::size_t H = Cfg.num_horizons;
    constexpr std::size_t IA = Cfg.issued_arms;
    constexpr std::size_t fast_idx = fast_horizon_index(Cfg.horizons);
    constexpr double ln2 = 0.693147180559945309417232121458176568;

    if (t > 0) {
        for (std::size_t h = 0; h < H; ++h) {
            for (std::size_t j = 0; j < D; ++j) {
                rings.issued_scale_at(h, t - 1, j) &= numeric::kIssuedScaleMask;
            }
        }
    }

    std::array<bool, D> accepted{};
    for (std::size_t j = 0; j < D; ++j) {
        const double v = raw[j];
        if (!numeric::is_finite(v)) continue;
        s.packet_buffer[j][static_cast<std::size_t>(s.packets[j]) % 9u] = v;
        s.packets[j] += 1;
        const std::size_t n = (s.packets[j] < 9) ? static_cast<std::size_t>(s.packets[j]) : 9u;
        double med = 0.0;
        double mad = 0.0;
        numeric::median_and_mad<9>(s.packet_buffer[j].data(), n, med, mad);
        const double limit = numeric::max_d(
            numeric::max_d(20.0 * 1.4826 * mad, 4.0 * std::fabs(med)),
            1e-9
        );
        const ChannelRole rj = s.role(j);
        if (gate && !s.is_binary(j) &&
            rj != ChannelRole::Control && rj != ChannelRole::Sink &&
            n >= 5u && std::fabs(v - med) > limit) {
            s.rejections[j] += 1;
            continue;
        }
        accepted[j] = true;
        if (!numeric::is_finite(s.last[j])) {
            s.first[j] = v;
            s.scale[j] = numeric::observation_scale(v);
        }
    }

    struct DwEntry {
        std::uint16_t period;
        ChannelRole mode;
        DayWeightsResult dw;
    };

    auto dw_mode_for = [](ChannelRole r) noexcept -> ChannelRole {
        if (r == ChannelRole::Exogenous) return ChannelRole::Exogenous;
        if (r == ChannelRole::Sink) return ChannelRole::Sink;
        return ChannelRole::State;
    };

    // Phase 1: Mature labels at origin = t - hs[h] (before writing tick t!)
    for (std::size_t h = 0; h < H; ++h) {
        const std::uint16_t horizon = Cfg.horizons[h];
        const std::int64_t origin = t - static_cast<std::int64_t>(horizon);
        if (origin < 0) continue;

        std::array<DwEntry, D> dw_cache{};
        std::size_t dw_len = 0;
        const double h_val = static_cast<double>(horizon);
        const double max_stale = numeric::max_d(h_val, 180.0);

        for (std::size_t j = 0; j < D; ++j) {
            if (!accepted[j]) continue;
            const double lw_j = (learn_weights == nullptr) ? 1.0 : learn_weights[j];
            if (!(lw_j > 0.0)) continue; // 0 or NaN: frozen (matches Python)
            const std::uint16_t orig_age = rings.age_at(origin, j);
            if (orig_age == kAgeNan || static_cast<double>(orig_age) > max_stale) continue;

            const std::uint16_t pj = s.period[j];
            const ChannelRole mode_j = dw_mode_for(s.role(j));
            std::size_t dw_idx = dw_len;
            for (std::size_t i = 0; i < dw_len; ++i) {
                if (dw_cache[i].period == pj && dw_cache[i].mode == mode_j) {
                    dw_idx = i;
                    break;
                }
            }
            if (dw_idx == dw_len) {
                dw_cache[dw_len] = {pj, mode_j, day_weights<Cfg>(hist, s, origin, pj, mode_j)};
                ++dw_len;
            }
            const DayWeightsResult& dwo = dw_cache[dw_idx].dw;

            const InvariantContext<Cfg> inv =
                build_invariant_context<Cfg>(hist, s, rings, origin, j, dwo.conf, pj);
            if (!inv.valid) continue;

            std::array<double, Cfg.s_features> sx{};
            (void)fill_horizon_sx<Cfg>(hist, inv, origin, j, s.scale[j], horizon, dwo.weights, pj, sx);

            const double actual = raw[j];
            const double reference = s.risk_time[h][j];
            const double base_decay =
                (Cfg.fast_decay > 0.0 && h == fast_idx) ? Cfg.fast_decay : Cfg.risk_decay;
            const double decay = numeric::max_d(scale_decay(pj, base_decay, 24.0), 4.0 * h_val);
            const double dt_risk = numeric::min_d(
                numeric::max_d(1.0, static_cast<double>(t) - reference),
                0.1 * decay
            );
            double alpha = 1.0 - std::exp(-dt_risk / decay);
            if (lw_j < 1.0) alpha *= lw_j;
            const float* issued_row = rings.issued_ptr(h, origin, j);
            const std::int64_t code = rings.issued_scale_at(h, origin, j);
            for (std::size_t k = 0; k < IA; ++k) {
                double p = static_cast<double>(issued_row[k]);
                if (code != 0) p = numeric::unscale_forecast(p, code, k);
                if (!numeric::is_finite(p)) p = inv.anchor;
                const double loss = numeric::min_d(numeric::kF64Max, std::fabs(actual - p));
                if (s.risk_count[h][j] == 0) {
                    s.risk[h][j][k] = loss;
                } else {
                    s.risk[h][j][k] += (loss - s.risk[h][j][k]) * alpha;
                }
            }
            s.risk_count[h][j] += 1;
            s.risk_time[h][j] = static_cast<double>(t);

            const double ar_hl = numeric::max_d(scale_decay(pj, kArHalfLife, 96.0), 8.0 * h_val);
            const double hl = numeric::max_d(scale_decay(pj, Cfg.half_life, 480.0), 16.0 * h_val);
            const double forget_ar_j = std::exp(-ln2 / ar_hl);
            const double forget_half_j = std::exp(-ln2 / hl);
            const double residual = numeric::normalized_delta(actual, inv.anchor, s.scale[j]);

            numeric::rls_step<Cfg.ar_features>(
                s.nlinear_weights[h][j].data(),
                s.nlinear_precision[h][j],
                inv.ax.data(),
                residual,
                forget_ar_j,
                true,
                20.0,
                lw_j
            );
            numeric::nlms<Cfg.d_features()>(
                s.dlinear_weights[h][j].data(),
                inv.dx.data(),
                numeric::normalized_delta(actual, s.first[j], s.scale[j]),
                (lw_j >= 1.0) ? Cfg.learning_rate : (Cfg.learning_rate * lw_j)
            );
            numeric::rls_step<Cfg.elf_features>(
                s.elf_weights[h][j].data(),
                s.elf_precision[h][j],
                inv.ex.data(),
                numeric::normalized_delta(actual, inv.mean_val, s.scale[j]),
                1.0,
                true,
                numeric::kLearningLimit,
                lw_j
            );
            numeric::rls_step<Cfg.s_features>(
                s.analog_weights[h][j].data(),
                s.analog_precision[h][j],
                sx.data(),
                residual,
                forget_half_j,
                true,
                20.0,
                lw_j
            );
            numeric::rls_step<Cfg.s_features>(
                s.cumulative_weights[h][j].data(),
                s.cumulative_precision[h][j],
                sx.data(),
                residual,
                1.0,
                true,
                20.0,
                lw_j
            );
            s.labels[h][j] += 1;
        }
    }

    // Phase 2: Commit accepted observations and write tick t to history & age ring
    for (std::size_t j = 0; j < D; ++j) {
        if (accepted[j]) {
            s.last[j] = raw[j];
            s.last_time[j] = static_cast<double>(t);
            if (raw[j] < s.low[j]) s.low[j] = raw[j];
            if (raw[j] > s.high[j]) s.high[j] = raw[j];
        }
    }
    hist.write_row(t, std::span<const double, D>(s.last));
    for (std::size_t j = 0; j < D; ++j) {
        if (numeric::is_finite(s.last[j])) {
            const std::int64_t age_i = t - static_cast<std::int64_t>(s.last_time[j]);
            const std::uint16_t age_u16 =
                (age_i <= 0)
                    ? 0u
                    : ((age_i >= static_cast<std::int64_t>(kAgeMax)) ? kAgeMax
                                                                      : static_cast<std::uint16_t>(age_i));
            rings.set_age(t, j, age_u16);
        } else {
            rings.set_age(t, j, kAgeNan);
        }
    }

    // Phase 3: Issue forecasts for tick t (hoisting horizon-invariant context!)
    const float nan32 = static_cast<float>(numeric::kNan);
    for (std::size_t a = 0; a < Cfg.total_arms; ++a) {
        for (std::size_t h = 0; h < H; ++h) {
            for (std::size_t j = 0; j < D; ++j) {
                s.current[a][h][j] = nan32;
            }
        }
    }

    std::array<DwEntry, D> dw_cache_t{};
    std::size_t dw_t_len = 0;

    for (std::size_t j = 0; j < D; ++j) {
        if (!numeric::is_finite(s.last[j])) continue;
        const std::uint16_t pj = s.period[j];
        const ChannelRole mode_j = dw_mode_for(s.role(j));
        std::size_t dw_idx = dw_t_len;
        for (std::size_t i = 0; i < dw_t_len; ++i) {
            if (dw_cache_t[i].period == pj && dw_cache_t[i].mode == mode_j) {
                dw_idx = i;
                break;
            }
        }
        if (dw_idx == dw_t_len) {
            dw_cache_t[dw_t_len] = {pj, mode_j, day_weights<Cfg>(hist, s, t, pj, mode_j)};
            ++dw_t_len;
        }
        const DayWeightsResult& dwt = dw_cache_t[dw_idx].dw;
        const double anchor = s.last[j];
        const double span_lim = numeric::max_d(s.high[j] - s.low[j], s.scale[j]);
        const bool is_bin = s.is_binary(j);

        // Hoist ax/dx/ex/mean/invariant-sx ONCE per channel across all H horizons!
        const InvariantContext<Cfg> inv =
            build_invariant_context<Cfg>(hist, s, rings, t, j, dwt.conf, pj);

        for (std::size_t h = 0; h < H; ++h) {
            const std::uint16_t horizon = Cfg.horizons[h];
            std::array<double, Cfg.s_features> sx{};
            const SeasonsResult sr = fill_horizon_sx<Cfg>(
                hist, inv, t, j, s.scale[j], horizon, dwt.weights, pj, sx
            );

            std::array<double, IA + 1u> pred{};
            pred[0] = anchor;
            pred[1] = sr.day;
            pred[2] = sr.median;
            pred[3] = numeric::physical_value(
                anchor,
                s.scale[j],
                numeric::dot_fixed<Cfg.ar_features>(s.nlinear_weights[h][j].data(), inv.ax.data())
            );
            pred[4] = numeric::physical_value(
                s.first[j],
                s.scale[j],
                numeric::dot_fixed<Cfg.d_features()>(s.dlinear_weights[h][j].data(), inv.dx.data())
            );
            pred[5] = numeric::physical_value(
                inv.mean_val,
                s.scale[j],
                numeric::dot_fixed<Cfg.elf_features>(s.elf_weights[h][j].data(), inv.ex.data())
            );
            pred[6] = numeric::physical_value(
                anchor,
                s.scale[j],
                numeric::dot_fixed<Cfg.s_features>(s.analog_weights[h][j].data(), sx.data())
            );
            pred[7] = numeric::physical_value(
                anchor,
                s.scale[j],
                numeric::dot_fixed<Cfg.s_features>(s.cumulative_weights[h][j].data(), sx.data())
            );
            pred[8] = sr.day_change;
            pred[9] = sr.median_change;
            pred[10] = numeric::physical_value(anchor, s.scale[j], sx[12]);

            for (std::size_t k = 0; k < IA; ++k) {
                if (is_bin) {
                    pred[k] = numeric::clamp_d(pred[k], 0.0, 1.0);
                } else if (k >= 3u) {
                    pred[k] = numeric::clamp_d(pred[k], anchor - 2.0 * span_lim, anchor + 2.0 * span_lim);
                }
            }

            double estimate = anchor;
            if (s.risk_count[h][j] > 0) {
                std::array<double, IA> profile = s.risk[h][j];
                double factor = 1.0;
                if (Cfg.lam > 0.0 && h > fast_idx && s.risk_count[fast_idx][j] > 0) {
                    factor = numeric::mixed_risk(profile, s.risk[fast_idx][j], Cfg.lam);
                }
                double best = profile[0];
                for (std::size_t k = 1; k < IA; ++k) {
                    if (profile[k] < best) best = profile[k];
                }
                const double temperature = numeric::max_d(
                    numeric::max_d(0.10 * best, factor * 0.001 * s.scale[j]),
                    factor * 1e-10
                );
                const double max_gap = 50.0 * temperature;
                const bool rescale = numeric::max_d(std::fabs(anchor), span_lim) > numeric::kF64Max / 64.0;
                double num = 0.0;
                double den = 0.0;
                for (std::size_t k = 0; k < IA; ++k) {
                    const double excess = profile[k] - best;
                    const double log_w = (excess > max_gap) ? -50.0 : (-excess / temperature);
                    double w = std::exp(log_w);
                    if (rescale) w *= 0.0625;
                    num += w * pred[k];
                    den += w;
                }
                estimate = num / den;
                if (rescale) {
                    estimate = numeric::clamp_d(estimate, -numeric::kF64Max, numeric::kF64Max);
                }
            }
            pred[IA] = estimate;
            const std::int64_t code = numeric::scale_forecasts(pred.data(), IA + 1u);
            rings.issued_scale_at(h, t, j) = code;
            float* issued_dst = rings.issued_ptr(h, t, j);
            for (std::size_t k = 0; k < IA; ++k) {
                const float pf = static_cast<float>(pred[k]);
                s.current[k][h][j] = pf;
                issued_dst[k] = pf;
            }
            s.current[IA][h][j] = static_cast<float>(pred[IA]);
        }
    }
}

// Standalone non-owning EnsembleForecaster (for pure ensemble workloads & parity tests).
template <
    auto Cfg,
    HistoryStore<Cfg.capacity> HistoryStoreT = RamHistoryStore<Cfg>,
    FftBackend FftT = BuiltinRadix2Fft
>
class EnsembleForecaster {
public:
    static constexpr std::size_t D = Cfg.capacity;
    static constexpr std::size_t H = Cfg.num_horizons;
    static constexpr std::size_t TA = Cfg.total_arms;

    EnsembleForecaster(
        EnsembleHot<Cfg>& hot,
        EnsembleRings<Cfg>& rings,
        HistoryStoreT history,
        PeriodScratch<>* scratch = nullptr,
        FftT fft = {}
    ) noexcept
        : hot_(&hot), rings_(&rings), history_(history), scratch_(scratch), fft_(fft) {}

    void init() noexcept {
        hot_->init();
        rings_->init();
        history_.reset();
    }

    Status register_channel(std::size_t slot, ChannelKind kind = ChannelKind::Real) noexcept {
        return register_channel(slot, kind, default_role_for_kind(kind));
    }

    Status register_channel(std::size_t slot, ChannelKind kind, ChannelRole role) noexcept {
        if (slot >= D) return Status::InvalidSlot;
        if (static_cast<std::uint8_t>(role) > 3u) return Status::InvalidArgument;
        const bool want_bin = (kind == ChannelKind::Binary);
        if constexpr (Cfg.static_schema) {
            return (Cfg.static_is_binary(slot) == want_bin && Cfg.static_role(slot) == role)
                       ? Status::Ok
                       : Status::StaticSchemaImmutable;
        } else {
            const bool already = ((hot_->registered_mask >> slot) & 1ull) != 0ull;
            if (already) {
                const bool cur_bin = ((hot_->binary_mask >> slot) & 1ull) != 0ull;
                return (cur_bin == want_bin && hot_->roles[slot] == role)
                           ? Status::Ok
                           : Status::SlotAlreadyRegistered;
            }
            hot_->registered_mask |= (1ull << slot);
            hot_->roles[slot] = role;
            hot_->schema_generation += 1u;
            if (want_bin) {
                hot_->binary_mask |= (1ull << slot);
                hot_->real_slot_map[slot] = kInvalidSlot;
            } else {
                hot_->binary_mask &= ~(1ull << slot);
                hot_->real_slot_map[slot] = 0; // unused in standalone ensemble
            }
            return Status::Ok;
        }
    }

    Status retire(std::size_t slot) noexcept {
        if constexpr (Cfg.static_schema) {
            return Status::StaticSchemaImmutable;
        } else {
            if (slot >= D || !hot_->is_registered(slot)) return Status::SlotNotRegistered;
            hot_->registered_mask &= ~(1ull << slot);
            hot_->binary_mask &= ~(1ull << slot);
            hot_->real_slot_map[slot] = kInvalidSlot;
            hot_->roles[slot] = ChannelRole::State;
            hot_->schema_generation += 1u;
            hot_->reset_channel(slot);
            rings_->clear_channel(slot);
            history_.clear_channel(slot);
            return Status::Ok;
        }
    }

    Status observe(
        std::int64_t timestamp,
        std::span<const double, D> observations,
        PeriodScratch<>* scratch_override = nullptr
    ) noexcept {
        if (hot_->has_timestamp != 0 && timestamp != hot_->timestamp + 1) {
            return Status::InvalidTimestamp;
        }
        std::array<double, D> row{};
        for (std::size_t j = 0; j < D; ++j) {
            const double v = observations[j];
            if (!numeric::is_finite(v)) {
                row[j] = numeric::kNan;
                continue;
            }
            if (!hot_->is_registered(j)) {
                return Status::SlotNotRegistered;
            }
            if (hot_->is_binary(j) && v != 0.0 && v != 1.0) {
                return Status::InvalidArgument;
            }
            row[j] = v;
        }
        PeriodScratch<>* sc = (scratch_override != nullptr) ? scratch_override : scratch_;
        if (sc != nullptr) {
            (void)refresh_periods<Cfg>(hot_->count, *hot_, *rings_, history_, *sc, false, fft_);
        }
        step<Cfg>(std::span<const double, D>(row), hot_->count, Cfg.ensemble_gate, *hot_, *rings_, history_);
        hot_->timestamp = timestamp;
        hot_->has_timestamp = 1;
        hot_->count += 1;
        return Status::Ok;
    }

    [[nodiscard]] Status predict(
        double delta_t,
        std::span<double, D> out,
        Arm arm = Arm::Candidate
    ) const noexcept {
        if (!numeric::is_finite(delta_t) || delta_t < 0.0) {
            return Status::UnsupportedHorizon;
        }
        const std::size_t a = static_cast<std::size_t>(arm);
        if (a >= TA) return Status::InvalidArgument; // matches Python ValueError("unsupported arm")
        const double h_max = static_cast<double>(Cfg.max_horizon());
        const std::int64_t t_now = hot_->count - 1;
        auto decoded_current = [&](std::size_t h, std::size_t j) noexcept -> double {
            const double raw_v = static_cast<double>(hot_->current[a][h][j]);
            if (t_now < 0) return raw_v;
            const std::int64_t code = rings_->issued_scale_at(h, t_now, j);
            return (code != 0) ? numeric::unscale_forecast(raw_v, code, a) : raw_v;
        };
        if (delta_t <= h_max) {
            for (std::size_t j = 0; j < D; ++j) {
                if (!hot_->is_registered(j) || !numeric::is_finite(hot_->last[j])) {
                    out[j] = numeric::kNan;
                    continue;
                }
                if (delta_t == 0.0) {
                    out[j] = hot_->last[j];
                    continue;
                }
                double prev_t = 0.0;
                double prev_v = hot_->last[j];
                double result = prev_v;
                for (std::size_t h = 0; h < H; ++h) {
                    const double ht = static_cast<double>(Cfg.horizons[h]);
                    const double hv = decoded_current(h, j);
                    if (delta_t == ht) {
                        result = hv;
                        break;
                    }
                    if (delta_t < ht) {
                        result = numeric::segment_value(delta_t, prev_t, ht, prev_v, hv);
                        break;
                    }
                    prev_t = ht;
                    prev_v = hv;
                    result = hv;
                }
                out[j] = result;
            }
            return Status::Ok;
        }

        for (std::size_t j = 0; j < D; ++j) {
            if (!hot_->is_registered(j) || !numeric::is_finite(hot_->last[j])) {
                out[j] = numeric::kNan;
                continue;
            }
            const double raw_last = hot_->last[j];
            if (a == 0u) {
                out[j] = raw_last;
                continue;
            }
            double p_max = decoded_current(H - 1u, j);
            if (!numeric::is_finite(p_max)) {
                p_max = raw_last;
            }
            const double mu_j =
                (numeric::is_finite(hot_->low[j]) && numeric::is_finite(hot_->high[j]))
                    ? numeric::midpoint(hot_->low[j], hot_->high[j])
                    : raw_last;
            out[j] = extrapolate_prediction<D>(
                history_, t_now, j, delta_t, h_max, p_max, hot_->period[j], mu_j, hot_->is_binary(j)
            );
        }
        return Status::Ok;
    }

    [[nodiscard]] ThresholdResult time_to_threshold(
        std::size_t slot,
        double value,
        Direction direction = Direction::Above,
        Arm arm = Arm::Candidate
    ) const noexcept {
        ThresholdResult res{};
        // Out-of-range arm (or slot) yields the default result; the C ABI reports InvalidArgument.
        if (static_cast<std::size_t>(arm) >= TA) return res;
        if (slot >= D || !hot_->is_registered(slot) || !numeric::is_finite(value)) {
            return res;
        }
        double prev = hot_->last[slot];
        if (!numeric::is_finite(prev)) {
            res.status = ThresholdStatus::NeverObserved;
            return res;
        }
        const double sign = (direction == Direction::Above) ? 1.0 : -1.0;
        if (sign * prev >= sign * value) {
            res.status = ThresholdStatus::AlreadyReached;
            res.minutes = 0.0;
            return res;
        }
        double old_t = 0.0;
        const std::size_t a = static_cast<std::size_t>(arm);
        const std::int64_t t_now = hot_->count - 1;
        for (std::size_t h = 0; h < H; ++h) {
            const double ht = static_cast<double>(Cfg.horizons[h]);
            double p = static_cast<double>(hot_->current[a][h][slot]);
            if (t_now >= 0) {
                const std::int64_t code = rings_->issued_scale_at(h, t_now, slot);
                if (code != 0) p = numeric::unscale_forecast(p, code, a);
            }
            if (sign * p >= sign * value) {
                res.status = ThresholdStatus::Crossing;
                res.minutes = numeric::segment_value(value, prev, p, old_t, ht);
                return res;
            }
            prev = p;
            old_t = ht;
        }
        res.status = ThresholdStatus::NoCrossing;
        res.censor_minutes = static_cast<std::uint32_t>(Cfg.max_horizon());
        return res;
    }

    [[nodiscard]] const EnsembleHot<Cfg>& hot() const noexcept { return *hot_; }
    [[nodiscard]] EnsembleHot<Cfg>& hot() noexcept { return *hot_; }
    [[nodiscard]] const EnsembleRings<Cfg>& rings() const noexcept { return *rings_; }
    [[nodiscard]] EnsembleRings<Cfg>& rings() noexcept { return *rings_; }
    [[nodiscard]] const HistoryStoreT& history() const noexcept { return history_; }
    [[nodiscard]] HistoryStoreT& history() noexcept { return history_; }

private:
    EnsembleHot<Cfg>* hot_;
    EnsembleRings<Cfg>* rings_;
    [[no_unique_address]] HistoryStoreT history_;
    PeriodScratch<>* scratch_;
    [[no_unique_address]] FftT fft_;
};

} // namespace echo::ensemble
