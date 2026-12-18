#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>

#include "echo/concepts.hpp"
#include "echo/config.hpp"
#include "echo/ensemble.hpp"
#include "echo/fft.hpp"
#include "echo/fusion.hpp"
#include "echo/numeric.hpp"
#include "echo/observations.hpp"
#include "echo/storage.hpp"

namespace echo::coupled {

inline constexpr std::array<double, 6> kShrinkGrid = {0.0, 0.25, 0.5, 0.75, 1.0, 1.15};
inline constexpr double kControlSwitchFloor = 1e-6;
inline constexpr double kControlSwitchFraction = 0.05;
inline constexpr double kNoScaleThreshold = 1e-9;
inline constexpr double kNoScaleRejectionGain = 1000.0;
inline constexpr double kNoScaleRejectionFloor = 500.0;
inline constexpr double kRejectionDataGain = 30.0;
inline constexpr double kRejectionReferenceGain = 40.0;
inline constexpr double kRejectionMadGain = 60.0;
inline constexpr double kRejectionSpeedGain = 100.0;
inline constexpr double kReferenceMadGain = 1.5;
inline constexpr double kReferenceScaleFraction = 0.05;
inline constexpr double kRampStepGain = 1.35;
inline constexpr double kRampClipGain = 1.5;
inline constexpr double kBlendRiskFraction = 0.1;
inline constexpr double kBlendScaleFraction = 0.001;
inline constexpr double kBlendTemperatureFloor = 1e-9;
inline constexpr double kBlendLogitLimit = 30.0;
inline constexpr double kMaxSinkSeed = 1e12;
inline constexpr double kMinAdmissionRadius = 1e-9;

template <std::size_t F>
inline void shrink_weights(std::array<double, F>& weights, double cap = 6.0) noexcept {
    double level = 0.0;
    for (std::size_t a = 0; a < F; ++a) {
        const double v = weights[a];
        level += (v >= 0.0) ? v : -v;
    }
    if (level > cap) {
        const double scale = cap / level;
        for (std::size_t a = 0; a < F; ++a) {
            weights[a] *= scale;
        }
    }
}

[[nodiscard]] inline double softmin_grid(
    const std::array<double, 6>& profile,
    double scale_j
) noexcept {
    double best = profile[0];
    for (std::size_t gi = 1; gi < 6u; ++gi) {
        if (profile[gi] < best) best = profile[gi];
    }
    if (profile[4] <= 1.01 * best || profile[5] <= 1.001 * best) {
        return 1.0;
    }
    const double temp = numeric::max_d(numeric::max_d(0.08 * best, 0.001 * scale_j), 1e-10);
    double num = 0.0;
    double den = 0.0;
    for (std::size_t gi = 0; gi < 6u; ++gi) {
        const double w = std::exp(numeric::max_d(-50.0, -(profile[gi] - best) / temp));
        num += w * kShrinkGrid[gi];
        den += w;
    }
    return num / den;
}

template <auto Cfg>
inline std::array<double, Cfg.capacity> admit(
    std::span<const double, Cfg.capacity> raw,
    std::int64_t t,
    const EnsembleHot<Cfg>& base,
    CoupledHot<Cfg>& state,
    const FusionHot<Cfg>& fus
) noexcept {
    constexpr std::size_t D = Cfg.capacity;
    constexpr std::size_t RING = Cfg.fusion_ring_span;
    constexpr double eq_lin_cap = fusion::kEqLinCap;

    std::array<double, D> out{};
    for (auto& v : out) v = numeric::kNan;

    // Pre-pass: trusted summaries and peer transition flags
    std::array<double, D> locs{};
    for (auto& v : locs) v = numeric::kNan;
    std::array<double, D> mads{};
    std::array<double, D> radii{};
    std::array<double, D> absurds{};
    std::array<double, D> spds{};
    std::array<bool, D> clean_in{};
    std::array<bool, D> peer_shift{};
    std::array<bool, D> ctrl_switched{};

    for (std::size_t j = 0; j < D; ++j) {
        const double v = raw[j];
        const ChannelRole rj_role = base.role(j);
        if (base.is_binary(j)) {
            if (numeric::is_finite(v) && (v == 0.0 || v == 1.0) && t >= 0) {
                const std::int64_t max_lag = (rj_role == ChannelRole::Control) ? 12 : 2;
                for (std::int64_t lag = 1; lag <= max_lag; ++lag) {
                    const std::int64_t at = t - lag;
                    if (at >= 0) {
                        const std::size_t sl = static_cast<std::size_t>(at) % RING;
                        if (fus.ring_stamps[sl] == at &&
                            numeric::is_finite(fus.ring[sl][j]) &&
                            fus.ring[sl][j] != v) {
                            if (rj_role == ChannelRole::Control) {
                                ctrl_switched[j] = true;
                            } else {
                                peer_shift[j] = true;
                            }
                            break;
                        }
                    }
                }
            }
            continue;
        }
        if (rj_role == ChannelRole::Control) {
            if (numeric::is_finite(v) && t >= 0) {
                double span_c = 0.0;
                if (numeric::is_finite(base.low[j]) && numeric::is_finite(base.high[j])) {
                    span_c = numeric::max_d(base.high[j] - base.low[j], base.scale[j]);
                } else if (base.scale[j] > 0.0) {
                    span_c = base.scale[j];
                }
                const double thresh = numeric::max_d(1e-6, 0.05 * span_c);
                for (std::int64_t lag = 1; lag <= 12; ++lag) {
                    const std::int64_t at = t - lag;
                    if (at >= 0) {
                        const std::size_t sl = static_cast<std::size_t>(at) % RING;
                        if (fus.ring_stamps[sl] == at &&
                            numeric::is_finite(fus.ring[sl][j]) &&
                            std::fabs(v - fus.ring[sl][j]) > thresh) {
                            ctrl_switched[j] = true;
                            break;
                        }
                    }
                }
            }
            continue;
        }
        if (state.seed_count[j] >= 21 && state.trusted_count[j] > 0) {
            const std::size_t n = (state.trusted_count[j] < 63)
                                      ? static_cast<std::size_t>(state.trusted_count[j])
                                      : 63u;
            double loc = 0.0;
            double mad63 = 0.0;
            numeric::median_and_mad<63>(state.trusted_buffer[j].data(), n, loc, mad63);
            const double ref_scale = state.reference_scale[j];
            const std::uint8_t rj = base.real_slot(j);
            const double spd_phys =
                (rj != kInvalidSlot && fus.step_speed[rj] > 0.0 && base.scale[j] > 0.0)
                    ? numeric::min_d(numeric::kF64Max, fus.step_speed[rj] * base.scale[j])
                    : 0.0;
            const double radius = numeric::max_d(
                numeric::max_d(12.0 * mad63, 4.0 * ref_scale),
                numeric::max_d(8.0 * spd_phys, kMinAdmissionRadius)
            );
            const double obs_span =
                (numeric::is_finite(base.low[j]) && numeric::is_finite(base.high[j]))
                    ? (base.high[j] - base.low[j])
                    : 0.0;
            const double data_scale = numeric::max_d(
                numeric::max_d(obs_span, 2.0 * mad63),
                numeric::max_d(std::fabs(loc), 2.0 * spd_phys)
            );
            double absurd_cap = 0.0;
            if (data_scale <= kNoScaleThreshold) {
                absurd_cap = numeric::max_d(kNoScaleRejectionGain * ref_scale, kNoScaleRejectionFloor);
            } else {
                absurd_cap = numeric::max_d(
                    numeric::max_d(kRejectionDataGain * data_scale, kRejectionReferenceGain * ref_scale),
                    numeric::max_d(kRejectionMadGain * mad63, kRejectionSpeedGain * spd_phys)
                );
            }
            locs[j] = loc;
            mads[j] = mad63;
            radii[j] = radius;
            absurds[j] = absurd_cap;
            spds[j] = spd_phys;
            if (numeric::is_finite(v)) {
                const double dv = std::fabs(v - loc);
                if (dv <= radius) clean_in[j] = true;
                const double shift_thr = numeric::max_d(
                    numeric::max_d(4.0 * mad63, 0.5 * ref_scale),
                    3.0 * spd_phys
                );
                if (dv <= absurd_cap && dv > shift_thr) peer_shift[j] = true;
            }
        }
    }

    for (std::size_t j = 0; j < D; ++j) {
        const double v = raw[j];
        if (!numeric::is_finite(v)) continue;
        const ChannelRole role_j = base.role(j);
        if (base.is_binary(j)) {
            if (v == 0.0 || v == 1.0) {
                out[j] = v;
            } else {
                state.clipped[j] += 1;
            }
            continue;
        }
        state.raw_count[j] += 1;
        if (role_j == ChannelRole::Control) {
            out[j] = v;
            continue;
        }
        if (role_j == ChannelRole::Sink) {
            if (state.seed_count[j] < 21) {
                if (std::fabs(v) > kMaxSinkSeed) {
                    state.rejected_extreme[j] += 1;
                    state.clipped[j] += 1;
                    continue;
                }
                state.seed_buffer[j][0] = v;
                state.seed_count[j] = 21;
                state.reference_scale[j] = numeric::observation_scale(v);
                state.trusted_buffer[j][0] = v;
                state.trusted_count[j] = 1;
                for (std::size_t q = 0; q < 7u; ++q) state.buffer[j][q] = v;
                out[j] = v;
                continue;
            }
            const double loc = locs[j];
            const double absurd_cap = absurds[j];
            if (std::fabs(v - loc) > absurd_cap) {
                state.pending_count[j] = 0;
                state.rejected_extreme[j] += 1;
                state.clipped[j] += 1;
                continue;
            }
            state.pending_count[j] = 0;
            const double ref_scale = state.reference_scale[j];
            const double mad63 = mads[j];
            const double new_ref = numeric::min_d(
                numeric::kF64Max,
                numeric::max_d(
                    numeric::max_d(ref_scale, kReferenceScaleFraction * std::fabs(v)),
                    kReferenceMadGain * mad63
                )
            );
            if (new_ref > ref_scale) {
                state.reference_scale[j] = new_ref;
            }
            state.buffer[j][static_cast<std::size_t>(state.trusted_count[j]) % 7u] = v;
            state.trusted_buffer[j][static_cast<std::size_t>(state.trusted_count[j]) % 63u] = v;
            state.trusted_count[j] += 1;
            out[j] = v;
            continue;
        }
        if (state.seed_count[j] < 21) {
            std::size_t sc = static_cast<std::size_t>(state.seed_count[j]);
            state.seed_buffer[j][sc] = v;
            ++sc;
            state.seed_count[j] = static_cast<std::int64_t>(sc);
            if (sc < 7u) {
                state.quarantined[j] += 1;
                continue;
            }
            double med = 0.0;
            double mad = 0.0;
            numeric::median_and_mad<21>(state.seed_buffer[j].data(), sc, med, mad);
            const double scale0 = numeric::observation_scale(med);
            const double tol = numeric::max_d(6.0 * mad, 1e-6 * numeric::max_d(1.0, std::fabs(med)));
            bool early_ok = false;
            if (sc < 21u) {
                std::size_t n_in = 0;
                for (std::size_t k = 0; k < sc; ++k) {
                    if (std::fabs(state.seed_buffer[j][k] - med) <= tol) ++n_in;
                }
                early_ok = (n_in == sc) &&
                           (mad <= 0.25 * scale0) &&
                           (std::fabs(v - med) <= numeric::max_d(6.0 * mad, 0.25 * scale0));
                if (!early_ok) {
                    state.quarantined[j] += 1;
                    continue;
                }
            }
            state.reference_scale[j] = numeric::min_d(
                numeric::kF64Max, numeric::max_d(scale0, kReferenceMadGain * mad)
            );
            for (std::size_t k = 0; k < sc; ++k) {
                if (std::fabs(state.seed_buffer[j][k] - med) <= tol) {
                    const std::size_t slot = static_cast<std::size_t>(state.trusted_count[j]) % 63u;
                    state.trusted_buffer[j][slot] = state.seed_buffer[j][k];
                    state.trusted_count[j] += 1;
                }
            }
            state.seed_count[j] = 21;
            const double init_val = early_ok ? v : med;
            for (std::size_t q = 0; q < 7u; ++q) state.buffer[j][q] = init_val;
            out[j] = init_val;
            continue;
        }

        const double loc = locs[j];
        const double mad63 = mads[j];
        double ref_scale = state.reference_scale[j];
        const double radius = radii[j];
        const double absurd_cap = absurds[j];
        const double spd_phys = spds[j];
        const std::int64_t age = (t >= 0 && fus.last_time[j] >= 0) ? (t - fus.last_time[j]) : 0;

        bool rejected = false;
        if (age >= 5) {
            const double gap_allow =
                numeric::min_d(6.0, 0.5 * std::sqrt(static_cast<double>(age) / 15.0)) *
                numeric::max_d(ref_scale, 2.0 * spd_phys);
            double dist = std::fabs(v - loc);
            if (numeric::is_finite(fus.xhat[j])) {
                dist = numeric::min_d(dist, std::fabs(v - fus.xhat[j]));
            }
            rejected = dist > (radius + gap_allow);
        } else {
            rejected = std::fabs(v - loc) > radius;
        }

        bool corroborated = false;
        for (std::size_t k = 0; k < D; ++k) {
            if (k != j && can_drive(base.role(k), role_j) && fus.allows_input(j, k) &&
                (ctrl_switched[k] || peer_shift[k])) {
                corroborated = true;
                break;
            }
        }

        if (rejected &&
            std::fabs(v - loc) <= absurd_cap &&
            corroborated &&
            numeric::is_finite(base.low[j]) &&
            numeric::is_finite(base.high[j]) &&
            v >= (base.low[j] - ref_scale) &&
            v <= (base.high[j] + ref_scale) &&
            numeric::is_finite(fus.xhat[j]) &&
            std::fabs(v - fus.xhat[j]) <= radius) {
            rejected = false;
        }

        // Cross-channel equilibrium corroboration from clean peers only
        bool eq_strong = false;
        bool eq_mod = false;
        const std::uint8_t rj = base.real_slot(j);
        if (rj != kInvalidSlot &&
            (rejected || std::fabs(v - loc) > numeric::max_d(3.0 * mad63, 0.15 * ref_scale)) &&
            std::fabs(v - loc) <= absurd_cap &&
            fus.eq_labels[rj] >= 60 &&
            fus.eq_mad[rj] > 1e-6 &&
            numeric::is_finite(base.first[j]) &&
            base.scale[j] > 0.0) {
            const double eq_skill = 1.0 - fus.eq_err[rj] / fus.eq_mad[rj];
            if (eq_skill >= 0.45) {
                std::array<double, Cfg.fusion_eq_features()> phi_e{};
                phi_e[0] = 1.0;
                std::size_t n_clean = 0;
                for (std::size_t k = 0; k < D; ++k) {
                    const ChannelRole role_k = base.role(k);
                    if (k == j || base.is_binary(k) || role_k == ChannelRole::Control ||
                        !can_drive(role_k, role_j) || !fus.allows_input(j, k)) {
                        continue;
                    }
                    if (!numeric::is_finite(base.first[k]) || base.scale[k] <= 0.0) continue;
                    const double lv = clean_in[k] ? raw[k] : fus.xhat[k];
                    if (clean_in[k]) ++n_clean;
                    if (numeric::is_finite(lv)) {
                        const double ze =
                            numeric::normalized_delta(lv, base.first[k], base.scale[k]) / 3.0;
                        phi_e[1u + k] = numeric::clamp_d(ze, -eq_lin_cap, eq_lin_cap);
                    }
                }
                if (n_clean >= 1u) {
                    const double se = numeric::clamp_d(
                        numeric::dot_fixed<Cfg.fusion_eq_features()>(
                            fus.eq_weights[rj].data(), phi_e.data()
                        ),
                        -eq_lin_cap,
                        eq_lin_cap
                    );
                    const double z_eq = numeric::physical_value(base.first[j], base.scale[j], se * 3.0);
                    numeric::equilibrium_support(
                        v, loc, z_eq, eq_skill, radius, base.scale[j], fus.eq_err[rj], eq_strong, eq_mod
                    );
                }
            }
        }

        if (rejected) {
            if (std::fabs(v - loc) > absurd_cap) {
                state.pending_count[j] = 0;
                state.rejected_extreme[j] += 1;
                state.clipped[j] += 1;
                continue;
            }
            const std::size_t req_streak = eq_strong ? 1u : ((eq_mod || corroborated) ? 2u : 5u);
            std::size_t pc = static_cast<std::size_t>(state.pending_count[j]);
            if (pc > 0u) {
                const double p0 = state.pending_buffer[j][0];
                const double prev_p = state.pending_buffer[j][pc - 1u];
                const bool same_side = (v > loc && p0 > loc) || (v < loc && p0 < loc);
                const bool step_ok =
                    std::fabs(v - prev_p) <= numeric::max_d(0.75 * std::fabs(v - loc), 4.0 * ref_scale);
                if (!same_side || !step_ok) pc = 0;
            }
            state.pending_buffer[j][pc] = v;
            ++pc;
            if (pc < req_streak) {
                state.pending_count[j] = static_cast<std::int64_t>(pc);
                state.rejected_extreme[j] += 1;
                state.clipped[j] += 1;
                continue;
            }
            double p_med = 0.0;
            double p_mad = 0.0;
            numeric::median_and_mad<5>(state.pending_buffer[j].data(), pc, p_med, p_mad);
            const double jump = std::fabs(p_med - loc);
            if (pc >= 2u && p_mad > numeric::max_d(0.5 * jump, 4.0 * ref_scale)) {
                for (std::size_t q = 0; q + 1u < pc; ++q) {
                    state.pending_buffer[j][q] = state.pending_buffer[j][q + 1u];
                }
                state.pending_count[j] = static_cast<std::int64_t>(pc - 1u);
                state.rejected_extreme[j] += 1;
                state.clipped[j] += 1;
                continue;
            }
            for (std::size_t q = 0; q < pc; ++q) {
                state.trusted_buffer[j][q] = state.pending_buffer[j][q];
            }
            state.trusted_count[j] = static_cast<std::int64_t>(pc);
            for (std::size_t q = 0; q < 7u; ++q) state.buffer[j][q] = v;
            state.reference_scale[j] = numeric::max_d(
                numeric::max_d(ref_scale, kReferenceScaleFraction * std::fabs(p_med)),
                std::fabs(numeric::scaled_delta(p_med, loc, 0.1))
            );
            state.pending_count[j] = 0;
            out[j] = v;
            continue;
        }

        state.pending_count[j] = 0;
        const double new_ref = numeric::min_d(
            numeric::kF64Max,
            numeric::max_d(
                numeric::max_d(ref_scale, kReferenceScaleFraction * std::fabs(v)),
                kReferenceMadGain * mad63
            )
        );
        if (new_ref > ref_scale) {
            ref_scale = new_ref;
            state.reference_scale[j] = ref_scale;
        }
        const std::int64_t tc = state.trusted_count[j];
        const std::size_t slot = static_cast<std::size_t>(tc) % 7u;
        state.buffer[j][slot] = v;
        double med = 0.0;
        double mad = 0.0;
        numeric::median_and_mad<7>(state.buffer[j].data(), 7u, med, mad);
        const double r_clip = numeric::max_d(
            numeric::max_d(6.0 * mad, 3.0 * mad63),
            numeric::max_d(0.15 * ref_scale, 4.0 * spd_phys)
        );
        bool ramp_ok = false;
        if (std::fabs(v - med) > r_clip && corroborated && age <= 2 && tc >= 2) {
            const double prev1 = state.trusted_buffer[j][static_cast<std::size_t>(tc - 1) % 63u];
            const double prev2 = state.trusted_buffer[j][static_cast<std::size_t>(tc - 2) % 63u];
            if (numeric::is_finite(prev1) && numeric::is_finite(prev2)) {
                const double step1 = v - prev1;
                const double step0 = prev1 - prev2;
                if (((step1 > 0.0 && step0 > 0.0) || (step1 < 0.0 && step0 < 0.0)) &&
                    std::fabs(step0) > 0.5 * r_clip &&
                    std::fabs(step1) <=
                        numeric::max_d(kRampStepGain * std::fabs(step0), kRampClipGain * r_clip)) {
                    ramp_ok = true;
                } else if (((prev1 > med && v > med) || (prev1 < med && v < med)) &&
                           std::fabs(prev1 - med) > r_clip &&
                           std::fabs(step1) <= r_clip) {
                    ramp_ok = true;
                }
            }
        }
        double clipped_value = v;
        if ((age >= 7 || eq_strong || ramp_ok) && std::fabs(v - med) > r_clip) {
            for (std::size_t q = 0; q < 7u; ++q) state.buffer[j][q] = v;
            clipped_value = v;
        } else {
            clipped_value = numeric::clamp_d(v, med - r_clip, med + r_clip);
            if (clipped_value != v) state.clipped[j] += 1;
        }
        state.trusted_buffer[j][static_cast<std::size_t>(tc) % 63u] = v;
        state.trusted_count[j] = tc + 1;
        out[j] = clipped_value;
    }
    return out;
}

template <auto Cfg, HistoryStore<Cfg.capacity> StoreT>
[[nodiscard]] inline std::array<double, Cfg.context_width()> pool(
    std::int64_t t,
    const EnsembleHot<Cfg>& base,
    const CoupledHot<Cfg>& state,
    const StoreT& hist
) noexcept {
    constexpr std::size_t D = Cfg.capacity;
    constexpr std::size_t NPOOL = Cfg.npool;
    constexpr std::size_t F = Cfg.context_width();

    std::array<double, D> eff_scales{};
    for (std::size_t j = 0; j < D; ++j) {
        if (base.is_binary(j)) {
            eff_scales[j] = base.scale[j];
        } else {
            const double sp_j = (numeric::is_finite(base.low[j]) && numeric::is_finite(base.high[j]))
                                    ? numeric::scaled_delta(base.high[j], base.low[j], 0.15)
                                    : 0.0;
            eff_scales[j] = numeric::max_d(base.scale[j], sp_j);
        }
    }

    std::array<double, 7> high{};
    std::array<double, 7> low{};
    for (std::size_t j = 0; j < D; ++j) {
        if (!numeric::is_finite(base.last[j]) || base.role(j) == ChannelRole::Sink) continue;
        const std::int64_t pj = static_cast<std::int64_t>(base.period[j]);
        std::array<std::int64_t, 6> lags{};
        if (pj == 1440) {
            lags = {10, 20, 40, 120, 240, 480};
        } else {
            auto sc = [&](std::int64_t mult, std::int64_t fl) noexcept {
                const std::int64_t v = (mult * pj + 720) / 1440;
                return v > fl ? v : fl;
            };
            lags = {sc(10, 1), sc(20, 2), sc(40, 4), sc(120, 8), sc(240, 12), sc(480, 18)};
        }
        const double es = eff_scales[j];
        std::array<double, 7> x{};
        if (base.is_binary(j)) {
            x[0] = std::tanh((base.last[j] - base.first[j]) / es);
        } else {
            x[0] = std::asinh(numeric::normalized_delta(base.last[j], base.first[j], es)) / 3.0;
        }
        for (std::size_t k = 0; k < 6u; ++k) {
            const double v = ensemble::history_value<D>(hist, t - lags[k], j, base.last[j]);
            if (base.is_binary(j)) {
                x[k + 1u] = std::tanh((base.last[j] - v) / es);
            } else {
                x[k + 1u] = std::asinh(numeric::normalized_delta(base.last[j], v, es)) / 3.0;
            }
        }
        for (std::size_t k = 0; k < 7u; ++k) {
            if (x[k] > high[k]) high[k] = x[k];
            if (x[k] < low[k]) low[k] = x[k];
        }
    }

    std::array<double, F> ans{};
    for (std::size_t k = 0; k < 7u; ++k) {
        ans[k] = high[k];
        ans[7u + k] = low[k];
    }

    std::size_t nb = 0;
    double bsum = 0.0;
    double bact = 0.0;
    std::size_t nr = 0;
    double lhi = -10.0;
    double llo = 10.0;
    double lsum = 0.0;
    double dhi = -10.0;
    double dlo = 10.0;
    double dsum = 0.0;

    for (std::size_t j = 0; j < D; ++j) {
        if (!numeric::is_finite(base.last[j]) || base.role(j) == ChannelRole::Sink) continue;
        if (base.is_binary(j)) {
            ++nb;
            bsum += base.last[j];
            const double v = ensemble::history_value<D>(hist, t - 120, j, base.last[j]);
            bact += std::fabs(base.last[j] - v);
        } else {
            ++nr;
            const double es = eff_scales[j];
            const double level =
                std::asinh(numeric::normalized_delta(base.last[j], base.first[j], es)) / 3.0;
            if (level > lhi) lhi = level;
            if (level < llo) llo = level;
            lsum += level;
            const double v =
                ensemble::history_value<D>(hist, t - static_cast<std::int64_t>(base.period[j]), j, base.last[j]);
            const double deviation =
                std::asinh(numeric::normalized_delta(base.last[j], v, es)) / 3.0;
            if (deviation > dhi) dhi = deviation;
            if (deviation < dlo) dlo = deviation;
            dsum += deviation;
        }
    }
    if (nb > 0u) {
        ans[14] = bsum / static_cast<double>(nb);
        ans[15] = bact / static_cast<double>(nb);
    }
    if (nr > 0u) {
        ans[16] = lhi;
        ans[17] = llo;
        ans[18] = lsum / static_cast<double>(nr);
        ans[19] = dhi;
        ans[20] = dlo;
        ans[21] = dsum / static_cast<double>(nr);
    }

    for (std::size_t j = 0; j < D; ++j) {
        if (!numeric::is_finite(base.last[j])) continue;
        if (base.is_binary(j)) {
            ans[NPOOL + j] = 2.0 * base.last[j] - 1.0;
        } else {
            ans[NPOOL + j] =
                std::asinh(numeric::normalized_delta(base.last[j], base.first[j], eff_scales[j])) / 3.0;
        }
    }

    constexpr std::array<std::int64_t, 8> bin_lags = {1, 3, 5, 10, 15, 20, 25, 30};
    for (std::size_t j = 0; j < D; ++j) {
        if (!numeric::is_finite(base.last[j])) continue;
        if (base.is_binary(j)) {
            double acc = 0.0;
            std::size_t cnt = 0;
            for (const std::int64_t lag : bin_lags) {
                const double hv = ensemble::history_value<D>(hist, t - lag, j, numeric::kNan);
                if (numeric::is_finite(hv)) {
                    acc += hv;
                    ++cnt;
                }
            }
            ans[NPOOL + D + j] = (cnt > 0u) ? (2.0 * (acc / static_cast<double>(cnt)) - 1.0)
                                            : (2.0 * base.last[j] - 1.0);
        } else if (numeric::is_finite(state.ewma_fast[j]) && numeric::is_finite(state.ewma_slow[j])) {
            const double es = eff_scales[j];
            const double fast_m =
                std::asinh(numeric::normalized_delta(base.last[j], state.ewma_fast[j], es));
            const double slow_m =
                std::asinh(numeric::normalized_delta(base.last[j], state.ewma_slow[j], es));
            ans[NPOOL + D + j] = 0.5 * fast_m + 0.5 * slow_m;
        } else {
            const double v = ensemble::history_value<D>(hist, t - 15, j, base.last[j]);
            ans[NPOOL + D + j] =
                std::asinh(numeric::normalized_delta(base.last[j], v, eff_scales[j]));
        }
    }
    return ans;
}

template <auto Cfg, HistoryStore<Cfg.capacity> StoreT>
inline void step(
    std::span<const double, Cfg.capacity> raw,
    std::int64_t t,
    HotState<Cfg>& hot,
    HorizonRings<Cfg>& rings,
    StoreT& hist,
    const double* learn_weights = nullptr
) noexcept {
    constexpr std::size_t D = Cfg.capacity;
    constexpr std::size_t H = Cfg.num_horizons;
    constexpr std::size_t B = Cfg.buckets();
    constexpr std::size_t F = Cfg.context_width();
    constexpr std::size_t NPOOL = Cfg.npool;
    constexpr double ln2 = 0.693147180559945309417232121458176568;

    auto& base = hot.ens;
    auto& state = hot.cpl;
    auto& fus = hot.fus;

    bool has_sink = false;
    bool has_exo = false;
    for (std::size_t j = 0; j < D; ++j) {
        const ChannelRole rj = base.role(j);
        if (rj == ChannelRole::Sink) has_sink = true;
        if (rj == ChannelRole::Exogenous) has_exo = true;
    }

    const std::array<double, D> safe = admit<Cfg>(raw, t, base, state, fus);

    bool use_eff_lw = (learn_weights != nullptr);
    if (!use_eff_lw) {
        for (std::size_t j = 0; j < D; ++j) {
            const std::uint8_t rj = base.real_slot(j);
            if (rj != kInvalidSlot && fus.dist_prob[rj] > 0.5) {
                use_eff_lw = true;
                break;
            }
        }
    }
    std::array<double, D> eff_lw_buf{};
    if (use_eff_lw) {
        for (std::size_t j = 0; j < D; ++j) {
            double w = (learn_weights == nullptr) ? 1.0 : learn_weights[j];
            const std::uint8_t rj = base.real_slot(j);
            if (rj != kInvalidSlot) {
                w *= fusion::disturbance_learning_weight(fus.dist_prob[rj]);
            }
            eff_lw_buf[j] = w;
        }
    }
    const double* eff_lw = use_eff_lw ? eff_lw_buf.data() : nullptr;

    const double g_decay_base = (Cfg.gate_alpha > 0.0) ? (72.0 / Cfg.gate_alpha) : 720.0;

    // Phase 1: Mature coupled labels at origin = t - hs[h] (before ensemble_step writes tick t!)
    for (std::size_t h = 0; h < H; ++h) {
        const std::uint16_t horizon = Cfg.horizons[h];
        const std::int64_t origin = t - static_cast<std::int64_t>(horizon);
        // Replaces cpl.stamps[ring] == origin: valid iff origin >= valid_since && origin < t && (t-1-origin) < B
        if (origin < state.valid_since || origin >= t ||
            (t - 1 - origin) >= static_cast<std::int64_t>(B)) {
            continue;
        }
        const std::size_t ring = static_cast<std::size_t>(origin) % B;
        const double h_val = static_cast<double>(horizon);
        const double max_stale = numeric::max_d(h_val, 180.0);
        const auto& x_ctx = rings.cpl.contexts[ring];

        std::array<double, F> x_phys_buf{};
        const double* x_phys_ptr = x_ctx.data();
        if (has_sink) {
            x_phys_buf = x_ctx;
            for (std::size_t k = 0; k < D; ++k) {
                if (base.role(k) == ChannelRole::Sink) {
                    x_phys_buf[NPOOL + k] = 0.0;
                    x_phys_buf[NPOOL + D + k] = 0.0;
                }
            }
            x_phys_ptr = x_phys_buf.data();
        }

        std::array<double, F> x_exo{};
        if (has_exo) {
            for (std::size_t k = 0; k < D; ++k) {
                if (base.role(k) == ChannelRole::Exogenous) {
                    x_exo[NPOOL + k] = x_ctx[NPOOL + k];
                    x_exo[NPOOL + D + k] = x_ctx[NPOOL + D + k];
                }
            }
        }

        std::array<double, F> projection{};
        bool has_proj = false;
        double q_phys = 0.0;
        double den = 1.0;
        std::array<double, F> proj_sink{};
        bool has_proj_sink = false;
        double den_sink = 1.0;
        double den_exo = -1.0;
        double forget_sum = 0.0;
        std::size_t n_upd = 0;

        for (std::size_t j = 0; j < D; ++j) {
            const double base_value = rings.cpl.base_at(h, origin, j);
            const double bound = rings.cpl.bounds[ring][j];
            if (!numeric::is_finite(safe[j]) || !numeric::is_finite(base_value) || bound <= 0.0) {
                continue;
            }
            const double lw_j = (eff_lw == nullptr) ? 1.0 : eff_lw[j];
            if (!(lw_j > 0.0)) continue; // 0 or NaN: frozen (matches Python)
            const std::uint16_t orig_age = rings.ens.age_at(origin, j);
            if (orig_age == kAgeNan || static_cast<double>(orig_age) > max_stale) {
                continue;
            }
            const double y = safe[j];
            const std::uint16_t pj = base.period[j];
            const double g_decay_j = numeric::max_d(ensemble::scale_decay(pj, g_decay_base, 24.0), 6.0 * h_val);
            const double decay_j = numeric::max_d(ensemble::scale_decay(pj, Cfg.risk_decay, 24.0), 4.0 * h_val);
            const double half_j = numeric::max_d(ensemble::scale_decay(pj, Cfg.half_life, 480.0), 16.0 * h_val);
            const double forget_half_j = std::exp(-ln2 / half_j);

            if (Cfg.gate_alpha > 0.0) {
                const double predicted = rings.cpl.blended_at(h, origin, j);
                // Replaces cpl.anchor_ring[ring, j]: identical to history[origin, j]!
                const double anchor_then = hist.read(origin, j);
                if (numeric::is_finite(predicted) && numeric::is_finite(anchor_then)) {
                    const double dt_g = numeric::min_d(
                        60.0,
                        numeric::max_d(1.0, static_cast<double>(t) - state.gate_clock[h][j])
                    );
                    double ga = 1.0 - std::exp(-dt_g / g_decay_j);
                    if (lw_j < 1.0) ga *= lw_j;
                    for (std::size_t gi = 0; gi < 6u; ++gi) {
                        const double estimate =
                            numeric::linear_value(anchor_then, predicted, kShrinkGrid[gi]);
                        const double loss = numeric::min_d(numeric::kF64Max, std::fabs(y - estimate));
                        if (state.gate_count[h][j] == 0) {
                            state.gate_mae[h][j][gi] = loss;
                        } else {
                            state.gate_mae[h][j][gi] += ga * (loss - state.gate_mae[h][j][gi]);
                        }
                    }
                    state.gate_count[h][j] += 1;
                    state.gate_clock[h][j] = static_cast<double>(t);
                }
            }

            const double dt_c = numeric::min_d(
                numeric::max_d(1.0, static_cast<double>(t) - state.clock[h][j]),
                0.1 * decay_j
            );
            double alpha = 1.0 - std::exp(-dt_c / decay_j);
            if (lw_j < 1.0) alpha *= lw_j;
            const double s0 = numeric::min_d(numeric::kF64Max, std::fabs(y - base_value));
            const double s1 =
                numeric::min_d(numeric::kF64Max, std::fabs(y - rings.cpl.issued_at(h, origin, j)));
            if (state.counts[h][j] == 0) {
                state.risk[h][j][0] = s0;
                state.risk[h][j][1] = s1;
            } else {
                state.risk[h][j][0] += alpha * (s0 - state.risk[h][j][0]);
                state.risk[h][j][1] += alpha * (s1 - state.risk[h][j][1]);
            }
            state.counts[h][j] += 1;
            state.clock[h][j] = static_cast<double>(t);

            const ChannelRole role_j = base.role(j);
            if (role_j == ChannelRole::Exogenous) {
                if (den_exo < 0.0) {
                    den_exo = 1.0 + CoupledHot<Cfg>::kPrecInit *
                                        numeric::dot_fixed<F>(x_exo.data(), x_exo.data());
                }
                double error = numeric::normalized_delta(y, base_value, bound) -
                               numeric::dot_fixed<F>(state.weights[h][j].data(), x_exo.data());
                error = numeric::clamp_d(error, -1.0, 1.0);
                double step_s = CoupledHot<Cfg>::kPrecInit * (error / den_exo);
                if (lw_j < 1.0) step_s *= lw_j;
                for (std::size_t f = 0; f < F; ++f) {
                    state.weights[h][j][f] += x_exo[f] * step_s;
                }
                shrink_weights<F>(state.weights[h][j]);
                state.labels[h][j] += 1;
            } else if (role_j == ChannelRole::Sink) {
                if (!has_proj_sink) {
                    if (!has_proj) {
                        q_phys = state.precision[h].rls_quad(x_phys_ptr, projection.data());
                        const double raw_den = 1.0 + q_phys;
                        den = raw_den > numeric::kRlsDenominatorFloor ? raw_den
                                                                      : numeric::kRlsDenominatorFloor;
                        has_proj = true;
                    }
                    proj_sink = projection;
                    den_sink = den;
                    for (std::size_t k = 0; k < D; ++k) {
                        if (base.role(k) == ChannelRole::Sink) {
                            const std::array<std::size_t, 2> scols = {NPOOL + k, NPOOL + D + k};
                            for (const std::size_t col : scols) {
                                const double xc = x_ctx[col];
                                proj_sink[col] = CoupledHot<Cfg>::kPrecInit * xc;
                                den_sink += CoupledHot<Cfg>::kPrecInit * xc * xc;
                            }
                        }
                    }
                    has_proj_sink = true;
                }
                double error = numeric::normalized_delta(y, base_value, bound) -
                               numeric::dot_fixed<F>(state.weights[h][j].data(), x_ctx.data());
                error = numeric::clamp_d(error, -1.0, 1.0);
                double step_s = error / den_sink;
                if (lw_j < 1.0) step_s *= lw_j;
                for (std::size_t f = 0; f < F; ++f) {
                    state.weights[h][j][f] += proj_sink[f] * step_s;
                }
                shrink_weights<F>(state.weights[h][j]);
                state.labels[h][j] += 1;
            } else {
                if (!has_proj) {
                    q_phys = state.precision[h].rls_quad(x_phys_ptr, projection.data());
                    const double raw_den = 1.0 + q_phys;
                    den = raw_den > numeric::kRlsDenominatorFloor ? raw_den
                                                                  : numeric::kRlsDenominatorFloor;
                    has_proj = true;
                }
                double error = numeric::normalized_delta(y, base_value, bound) -
                               numeric::dot_fixed<F>(state.weights[h][j].data(), x_phys_ptr);
                error = numeric::clamp_d(error, -1.0, 1.0);
                double step_s = error / den;
                if (lw_j < 1.0) step_s *= lw_j;
                for (std::size_t f = 0; f < F; ++f) {
                    state.weights[h][j][f] += projection[f] * step_s;
                }
                shrink_weights<F>(state.weights[h][j]);
                forget_sum += forget_half_j;
                ++n_upd;
                state.labels[h][j] += 1;
            }
        }
        if (n_upd > 0u && has_proj) {
            state.precision[h].rls_update_precision(
                projection.data(), q_phys, forget_sum / static_cast<double>(n_upd)
            );
        }
    }

    // Phase 2: Ensemble step (gate = false; admission already handled outlier gating)
    ensemble::step<Cfg>(std::span<const double, D>(safe), t, false, base, rings.ens, hist, eff_lw);

    // Phase 3: Multi-scale momentum EWMAs
    for (std::size_t j = 0; j < D; ++j) {
        if (!base.is_binary(j) && numeric::is_finite(base.last[j])) {
            const double v_l = base.last[j];
            const double pj = static_cast<double>(base.period[j]);
            const double tau_f = numeric::max_d(2.0, numeric::min_d(5.0, pj / 48.0));
            const double tau_s = numeric::max_d(10.0, numeric::min_d(30.0, pj / 12.0));
            const double af = 1.0 - std::exp(-1.0 / tau_f);
            const double as_ = 1.0 - std::exp(-1.0 / tau_s);
            if (!numeric::is_finite(state.ewma_fast[j])) {
                state.ewma_fast[j] = v_l;
                state.ewma_slow[j] = v_l;
            } else {
                state.ewma_fast[j] = numeric::linear_value(state.ewma_fast[j], v_l, af);
                state.ewma_slow[j] = numeric::linear_value(state.ewma_slow[j], v_l, as_);
            }
        }
    }

    // Phase 4: Pooled context & coupled issuance
    const std::array<double, F> x = pool<Cfg>(t, base, state, hist);
    std::array<double, F> x_phys_now_buf{};
    const double* x_phys_now_ptr = x.data();
    if (has_sink) {
        x_phys_now_buf = x;
        for (std::size_t k = 0; k < D; ++k) {
            if (base.role(k) == ChannelRole::Sink) {
                x_phys_now_buf[NPOOL + k] = 0.0;
                x_phys_now_buf[NPOOL + D + k] = 0.0;
            }
        }
        x_phys_now_ptr = x_phys_now_buf.data();
    }
    std::array<double, F> x_exo_now{};
    if (has_exo) {
        for (std::size_t k = 0; k < D; ++k) {
            if (base.role(k) == ChannelRole::Exogenous) {
                x_exo_now[NPOOL + k] = x[NPOOL + k];
                x_exo_now[NPOOL + D + k] = x[NPOOL + D + k];
            }
        }
    }

    const std::size_t ring = static_cast<std::size_t>(t) % B;
    rings.cpl.contexts[ring] = x;

    for (std::size_t a = 0; a < 2u; ++a) {
        for (std::size_t h = 0; h < H; ++h) {
            for (std::size_t j = 0; j < D; ++j) {
                state.current[a][h][j] = numeric::kNan;
            }
        }
    }

    // House-wide median shrinkage consensus across active ROLE_STATE channels
    constexpr std::size_t fast_idx = ensemble::fast_horizon_index(Cfg.horizons);
    std::array<double, H> g_house{};
    for (std::size_t h = 0; h < H; ++h) g_house[h] = 1.0;
    if (Cfg.gate_alpha > 0.0) {
        for (std::size_t h = fast_idx; h < H; ++h) {
            std::array<double, D> vals{};
            std::size_t cnt_g = 0;
            for (std::size_t c = 0; c < D; ++c) {
                if (!base.is_binary(c) && base.role(c) == ChannelRole::State &&
                    numeric::is_finite(base.last[c]) && state.gate_count[h][c] > 0) {
                    vals[cnt_g++] = numeric::min_d(1.0, softmin_grid(state.gate_mae[h][c], base.scale[c]));
                }
            }
            if (cnt_g > 0u) {
                g_house[h] = numeric::median_inplace(vals.data(), cnt_g);
            }
        }
    }

    for (std::size_t j = 0; j < D; ++j) {
        double bound = 0.0;
        if (base.is_binary(j)) {
            bound = numeric::min_d(numeric::kF64Max, Cfg.budget * base.scale[j]);
        } else {
            const double scaled_span =
                (numeric::is_finite(base.low[j]) && numeric::is_finite(base.high[j]))
                    ? numeric::scaled_delta(base.high[j], base.low[j], 0.12)
                    : 0.0;
            bound = numeric::min_d(numeric::kF64Max, Cfg.budget * numeric::max_d(base.scale[j], scaled_span));
        }
        rings.cpl.bounds[ring][j] = bound;

        const ChannelRole role_j = base.role(j);
        const double* x_j_ptr =
            (role_j == ChannelRole::Exogenous)
                ? x_exo_now.data()
                : ((role_j == ChannelRole::Sink) ? x.data() : x_phys_now_ptr);

        for (std::size_t h = 0; h < H; ++h) {
            const std::int64_t code = rings.ens.issued_scale_at(h, t, j);
            const double candidate = numeric::unscale_forecast(
                static_cast<double>(base.current[11][h][j]), code, numeric::kIssuedArms
            );
            rings.cpl.base_at(h, t, j) = candidate;
            if (!numeric::is_finite(candidate)) continue;

            const double correction = numeric::clamp_d(
                numeric::dot_fixed<F>(state.weights[h][j].data(), x_j_ptr), -1.0, 1.0
            );
            double coupled_prediction = numeric::physical_value(candidate, bound, correction);
            if (base.is_binary(j)) {
                coupled_prediction = numeric::clamp_d(coupled_prediction, 0.0, 1.0);
            }
            rings.cpl.issued_at(h, t, j) = coupled_prediction;

            double blend = 0.0;
            if (state.counts[h][j] > 0) {
                const double r0 = state.risk[h][j][0];
                const double r1 = state.risk[h][j][1];
                const double temp = numeric::max_d(
                    numeric::max_d(kBlendRiskFraction * r0, kBlendScaleFraction * base.scale[j]),
                    kBlendTemperatureFloor
                );
                const double v = numeric::clamp_d((r0 - r1) / temp, -kBlendLogitLimit, kBlendLogitLimit);
                blend = 1.0 / (1.0 + std::exp(-v));
            }
            state.current[0][h][j] = candidate;
            double blended = numeric::linear_value(candidate, coupled_prediction, blend);
            rings.cpl.blended_at(h, t, j) = blended;

            if (Cfg.gate_alpha > 0.0 && h > fast_idx && numeric::is_finite(base.last[j]) &&
                state.gate_count[h][j] > 0) {
                const double g_own = numeric::min_d(1.0, softmin_grid(state.gate_mae[h][j], base.scale[j]));
                double g = g_own;
                if (role_j == ChannelRole::Exogenous || role_j == ChannelRole::Sink) {
                    if (Cfg.horizons[fast_idx] < (base.period[j] / 2u) &&
                        state.gate_count[fast_idx][j] > 0) {
                        const double g_f = numeric::min_d(
                            1.0, softmin_grid(state.gate_mae[fast_idx][j], base.scale[j])
                        );
                        if (g_f < 0.55 && g_f < g) g = g_f;
                    }
                } else {
                    const double gh = g_house[h];
                    g = (gh < 0.65) ? (0.5 * g_own + 0.5 * gh) : g_own;
                    if (Cfg.horizons[fast_idx] < (base.period[j] / 2u) &&
                        state.gate_count[fast_idx][j] > 0) {
                        const double g_f =
                            0.5 * numeric::min_d(
                                      1.0, softmin_grid(state.gate_mae[fast_idx][j], base.scale[j])
                                  ) +
                            0.5 * g_house[fast_idx];
                        if (g_f < 0.55 && g_f < g) g = g_f;
                    }
                }
                blended = numeric::linear_value(base.last[j], blended, g);
            }
            state.current[1][h][j] = blended;
        }
    }

    // Phase 5: Cross-channel state fusion (receives caller's learn_weights; applies its own disturbance gate)
    fusion::step<Cfg>(std::span<const double, D>(safe), t, base, fus, learn_weights);

    // Record final post-gate + fused forecast curve into forecast_ring for public residuals.
    for (std::size_t j = 0; j < D; ++j) {
        const double last_j = base.last[j];
        const double fused_j = fus.xhat[j];
        const double anchor =
            (!base.is_binary(j) && numeric::is_finite(fused_j)) ? fused_j : last_j;
        rings.cpl.forecast_anchor_at(t, j) = anchor;
        const double shift = anchor - last_j;
        const bool shift_inf = std::isinf(shift);
        for (std::size_t h = 0; h < H; ++h) {
            const double val = state.current[1][h][j];
            double shifted = shift_inf ? ((val - last_j) + anchor) : (val + shift);
            if (numeric::is_finite(shifted)) {
                shifted = numeric::clamp_d(shifted, -numeric::kF64Max, numeric::kF64Max);
            } else if (std::isinf(shifted)) {
                shifted = (shifted > 0.0) ? numeric::kF64Max : -numeric::kF64Max;
            }
            rings.cpl.forecast_knot_at(h, t, j) = shifted;
        }
    }
}

// ============================================================================
// Non-owning CoupledForecaster Handle Over User-Placed Arenas
// ============================================================================

template <
    auto Cfg,
    HistoryStore<Cfg.capacity> HistoryStoreT = RamHistoryStore<Cfg>,
    FftBackend FftT = BuiltinRadix2Fft
>
class CoupledForecaster {
public:
    static constexpr auto config = Cfg;
    static constexpr std::size_t D = Cfg.capacity;
    static constexpr std::size_t H = Cfg.num_horizons;
    static constexpr std::size_t B = Cfg.buckets();
    static constexpr std::size_t NPOOL = Cfg.npool;

    CoupledForecaster(
        HotState<Cfg>& hot,
        HorizonRings<Cfg>& rings,
        HistoryStoreT history,
        PeriodScratch<>* scratch = nullptr,
        FftT fft = {},
        observations::ObservationGuardState<Cfg>* guard = nullptr
    ) noexcept
        : hot_(&hot),
          rings_(&rings),
          history_(history),
          scratch_(scratch),
          fft_(fft),
          guard_(guard) {}

    void init() noexcept {
        hot_->init();
        rings_->init();
        history_.reset();
        if (guard_ != nullptr) {
            guard_->init();
        }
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
            auto& ens = hot_->ens;
            const bool already = ((ens.registered_mask >> slot) & 1ull) != 0ull;
            if (already) {
                const bool cur_bin = ((ens.binary_mask >> slot) & 1ull) != 0ull;
                return (cur_bin == want_bin && ens.roles[slot] == role)
                           ? Status::Ok
                           : Status::SlotAlreadyRegistered;
            }
            if (want_bin) {
                ens.registered_mask |= (1ull << slot);
                ens.binary_mask |= (1ull << slot);
                ens.real_slot_map[slot] = kInvalidSlot;
                ens.roles[slot] = role;
                ens.schema_generation += 1u;
                return Status::Ok;
            }
            // Find first unused real slot in 0 .. Cfg.max_real - 1
            std::uint8_t chosen = kInvalidSlot;
            for (std::size_t r = 0; r < Cfg.max_real; ++r) {
                bool in_use = false;
                for (std::size_t j = 0; j < D; ++j) {
                    if (ens.is_registered(j) && !ens.is_binary(j) && ens.real_slot_map[j] == r) {
                        in_use = true;
                        break;
                    }
                }
                if (!in_use) {
                    chosen = static_cast<std::uint8_t>(r);
                    break;
                }
            }
            if (chosen == kInvalidSlot) return Status::RealCapacityExhausted;
            ens.registered_mask |= (1ull << slot);
            ens.binary_mask &= ~(1ull << slot);
            ens.real_slot_map[slot] = chosen;
            ens.roles[slot] = role;
            ens.schema_generation += 1u;
            return Status::Ok;
        }
    }

    Status set_inputs(std::size_t target_slot, std::uint64_t source_mask) noexcept {
        if (target_slot >= D) return Status::InvalidSlot;
        auto& ens = hot_->ens;
        if (!ens.is_registered(target_slot)) return Status::SlotNotRegistered;
        auto& fus = hot_->fus;
        fus.input_restricted_mask |= (1ull << target_slot);
        fus.allowed_inputs[target_slot] = source_mask & echo::detail::full_mask<D>();
        ens.schema_generation += 1u;
        return Status::Ok;
    }

    Status clear_inputs(std::size_t target_slot) noexcept {
        if (target_slot >= D) return Status::InvalidSlot;
        auto& ens = hot_->ens;
        if (!ens.is_registered(target_slot)) return Status::SlotNotRegistered;
        auto& fus = hot_->fus;
        fus.input_restricted_mask &= ~(1ull << target_slot);
        fus.allowed_inputs[target_slot] = 0ull;
        ens.schema_generation += 1u;
        return Status::Ok;
    }

    Status retire(std::size_t slot) noexcept {
        if constexpr (Cfg.static_schema) {
            return Status::StaticSchemaImmutable;
        } else {
            auto& ens = hot_->ens;
            auto& cpl = hot_->cpl;
            auto& fus = hot_->fus;
            if (slot >= D || !ens.is_registered(slot)) return Status::SlotNotRegistered;

            const std::uint8_t r_row = ens.real_slot_map[slot];
            ens.registered_mask &= ~(1ull << slot);
            ens.binary_mask &= ~(1ull << slot);
            ens.real_slot_map[slot] = kInvalidSlot;
            ens.roles[slot] = ChannelRole::State;
            ens.schema_generation += 1u;

            ens.reset_channel(slot);
            rings_->ens.clear_channel(slot);
            history_.clear_channel(slot);
            if (guard_ != nullptr) {
                guard_->clear_slot(slot);
            }

            cpl.reset_channel(slot);
            rings_->cpl.clear_channel(slot);
            const std::array<std::size_t, 2> cols = {NPOOL + slot, NPOOL + D + slot};
            for (std::size_t h = 0; h < H; ++h) {
                for (const std::size_t col : cols) {
                    for (std::size_t j = 0; j < D; ++j) {
                        cpl.weights[h][j][col] = 0.0;
                    }
                    cpl.precision[h].zero_row_col(col, CoupledHot<Cfg>::kPrecInit);
                }
            }
            // Equivalent to self.extra.stamps[:] = -1
            cpl.valid_since = ens.count;

            fusion::retire_slot<Cfg>(fus, slot, r_row);
            return Status::Ok;
        }
    }

    Status observe(
        std::int64_t timestamp,
        std::span<const double, D> observations,
        PeriodScratch<>* scratch_override = nullptr
    ) noexcept {
        return observe_impl(timestamp, observations, nullptr, scratch_override);
    }

    Status observe(
        std::int64_t timestamp,
        std::span<const double, D> observations,
        PeriodScratch<>* scratch_override,
        std::span<const double, D> learn_weights
    ) noexcept {
        for (std::size_t j = 0; j < D; ++j) {
            const double w = learn_weights[j];
            if (!numeric::is_finite(w) || w < 0.0 || w > 1.0) {
                return Status::InvalidArgument;
            }
        }
        return observe_impl(timestamp, observations, learn_weights.data(), scratch_override);
    }

    void observation_faults(
        std::span<observations::ObservationFault, D> out
    ) const noexcept {
        for (std::size_t j = 0; j < D; ++j) {
            out[j] = observations::ObservationFault::None;
        }
        if (guard_ == nullptr) return;
        const auto& ens = hot_->ens;
        for (std::size_t j = 0; j < D; ++j) {
            if (ens.is_registered(j)) {
                out[j] = guard_->fault(j);
            }
        }
    }

    void disturbances(std::span<DisturbanceEstimate, D> out) const noexcept {
        const auto& ens = hot_->ens;
        const auto& fus = hot_->fus;
        for (std::size_t j = 0; j < D; ++j) {
            out[j] = DisturbanceEstimate{};
            if (!ens.is_registered(j) || ens.is_binary(j) ||
                ens.role(j) != ChannelRole::State) {
                continue;
            }
            const std::uint8_t rj = ens.real_slot(j);
            if (rj == kInvalidSlot || fus.dist_count[rj] <= 0) {
                continue;
            }
            const double p = fus.dist_prob[rj];
            out[j] = DisturbanceEstimate{
                .valid = true,
                .probability = p,
                .drift = fus.dist_drift[rj],
                .active = p >= 0.5,
                .innovation_scale = fus.dist_scale[rj],
            };
        }
    }

    [[nodiscard]] double fused_anchor(std::size_t j) const noexcept {
        const auto& ens = hot_->ens;
        const auto& fus = hot_->fus;
        if (!ens.is_binary(j) && numeric::is_finite(fus.xhat[j])) {
            return fus.xhat[j];
        }
        return ens.last[j];
    }

    [[nodiscard]] Status predict(
        double delta_t,
        std::span<double, D> out,
        CoupledArm arm = CoupledArm::Coupled
    ) const noexcept {
        if (!numeric::is_finite(delta_t) || delta_t < 0.0) {
            return Status::UnsupportedHorizon;
        }
        const std::size_t a = static_cast<std::size_t>(arm);
        const auto& ens = hot_->ens;
        const auto& cpl = hot_->cpl;
        const auto& fus = hot_->fus;
        const double h_max = static_cast<double>(Cfg.max_horizon());

        if (delta_t <= h_max) {
            for (std::size_t j = 0; j < D; ++j) {
                if (!ens.is_registered(j) || !numeric::is_finite(ens.last[j])) {
                    out[j] = numeric::kNan;
                    continue;
                }
                const double raw_last = ens.last[j];
                const double anchor = (a == 1u) ? fused_anchor(j) : raw_last;
                const double shift = (a == 1u) ? (anchor - raw_last) : 0.0;
                const bool shift_inf = (a == 1u) && std::isinf(shift);
                if (delta_t == 0.0) {
                    out[j] = anchor;
                    continue;
                }
                double prev_t = 0.0;
                double prev_v = anchor;
                double result = anchor;
                for (std::size_t h = 0; h < H; ++h) {
                    const double ht = static_cast<double>(Cfg.horizons[h]);
                    double hv = cpl.current[a][h][j];
                    if (a == 1u) {
                        hv = shift_inf ? ((hv - raw_last) + anchor) : (hv + shift);
                        if (numeric::is_finite(hv)) {
                            hv = numeric::clamp_d(hv, -numeric::kF64Max, numeric::kF64Max);
                        } else if (std::isinf(hv)) {
                            hv = (hv > 0.0) ? numeric::kF64Max : -numeric::kF64Max;
                        }
                    }
                    if (delta_t <= ht) {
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

        const std::int64_t t_now = ens.count - 1;
        for (std::size_t j = 0; j < D; ++j) {
            if (!ens.is_registered(j) || !numeric::is_finite(ens.last[j])) {
                out[j] = numeric::kNan;
                continue;
            }
            const double raw_last = ens.last[j];
            const double p_raw = cpl.current[a][H - 1u][j];
            double p_max = raw_last;
            if (a == 1u) {
                const double anchor = fused_anchor(j);
                const double shift = anchor - raw_last;
                if (numeric::is_finite(p_raw)) {
                    double shifted = std::isinf(shift) ? ((p_raw - raw_last) + anchor) : (p_raw + shift);
                    if (numeric::is_finite(shifted)) {
                        shifted = numeric::clamp_d(shifted, -numeric::kF64Max, numeric::kF64Max);
                    } else if (std::isinf(shifted)) {
                        shifted = (shifted > 0.0) ? numeric::kF64Max : -numeric::kF64Max;
                    }
                    p_max = shifted;
                } else {
                    p_max = anchor;
                }
            } else {
                p_max = numeric::is_finite(p_raw) ? p_raw : raw_last;
            }
            double mu_j = raw_last;
            const std::uint8_t rj = ens.real_slot(j);
            if (!ens.is_binary(j) && rj != kInvalidSlot && numeric::is_finite(fus.obs_mean[rj])) {
                mu_j = fus.obs_mean[rj];
            } else if (numeric::is_finite(ens.low[j]) && numeric::is_finite(ens.high[j])) {
                mu_j = numeric::midpoint(ens.low[j], ens.high[j]);
            }
            out[j] = ensemble::extrapolate_prediction<D>(
                history_, t_now, j, delta_t, h_max, p_max, ens.period[j], mu_j, ens.is_binary(j)
            );
        }
        return Status::Ok;
    }

    [[nodiscard]] Status error(
        double delta_t,
        std::span<ForecastError, D> out,
        CoupledArm arm = CoupledArm::Coupled
    ) const noexcept {
        if (!numeric::is_finite(delta_t) || delta_t < 0.0) {
            return Status::UnsupportedHorizon;
        }
        for (std::size_t j = 0; j < D; ++j) out[j] = ForecastError{};

        const auto& ens = hot_->ens;
        const auto& fus = hot_->fus;
        const std::int64_t t_now = ens.count - 1;
        if (t_now < 0) return Status::Ok;

        const double h_max = static_cast<double>(Cfg.max_horizon());
        if (delta_t > h_max) {
            const std::size_t last_hi = H - 1u;
            for (std::size_t j = 0; j < D; ++j) {
                if (!ens.is_registered(j) || !numeric::is_finite(ens.last[j])) continue;
                bool ok_max = false;
                const double u_max = horizon_mae(last_hi, j, arm, ok_max);
                if (!ok_max) continue;
                const double sigma_inf = channel_dispersion_for(j);
                const double u_inf = (sigma_inf > u_max) ? sigma_inf : u_max;
                const double tau_u = numeric::max_d(static_cast<double>(ens.period[j]), h_max);
                const double unc = numeric::exponential_tail(u_max, u_inf, delta_t - h_max, tau_u);
                out[j] = {true, false, numeric::kNan, unc, numeric::kNan};
            }
            return Status::Ok;
        }

        std::size_t hi_idx = 0;
        while (hi_idx + 1u < H && delta_t > static_cast<double>(Cfg.horizons[hi_idx])) {
            ++hi_idx;
        }
        const std::int64_t step_h = numeric::round_half_to_even(delta_t);
        const std::int64_t origin = t_now - step_h;
        // Retirement invalidates shared learning contexts; surviving channels keep their curves.
        const bool origin_valid =
            origin >= 0 &&
            origin <= t_now &&
            history_.has_tick(origin) &&
            (t_now - origin) < static_cast<std::int64_t>(B);
        const double max_stale = numeric::max_d(static_cast<double>(step_h), 180.0);

        for (std::size_t j = 0; j < D; ++j) {
            if (!ens.is_registered(j) || !numeric::is_finite(ens.last[j])) continue;
            const bool is_fresh = (static_cast<std::int64_t>(ens.last_time[j]) == t_now);

            if (delta_t == 0.0) {
                if (is_fresh) {
                    out[j] = {true, true, 0.0, 0.0, 0.0};
                } else if (ens.is_binary(j) || ens.role(j) == ChannelRole::Control) {
                    out[j] = {true, false, numeric::kNan, 0.0, numeric::kNan};
                } else {
                    const std::uint8_t rj = ens.real_slot(j);
                    if (rj != kInvalidSlot && fus.shadow_count[rj] > 0 &&
                        numeric::is_finite(fus.shadow_err[rj])) {
                        out[j] = {true, false, numeric::kNan, fus.shadow_err[rj], numeric::kNan};
                    }
                }
                continue;
            }

            const int lo_h_idx = static_cast<int>(hi_idx) - 1;
            const double k_lo = (hi_idx > 0u) ? static_cast<double>(Cfg.horizons[hi_idx - 1u]) : 0.0;
            const double k_hi = static_cast<double>(Cfg.horizons[hi_idx]);
            bool ok_lo = true;
            const double u_lo = (hi_idx > 0u) ? horizon_mae(hi_idx - 1u, j, arm, ok_lo) : 0.0;
            bool ok_hi = false;
            const double u_hi = horizon_mae(hi_idx, j, arm, ok_hi);
            if (!ok_lo || !ok_hi) continue;
            const double uncertainty = numeric::segment_value(delta_t, k_lo, k_hi, u_lo, u_hi);

            ForecastError fe{};
            fe.valid = true;
            fe.uncertainty = uncertainty;
            if (is_fresh && origin_valid) {
                const std::uint16_t orig_age = rings_->ens.age_at(origin, j);
                if (orig_age != kAgeNan && static_cast<double>(orig_age) <= max_stale) {
                    const double v_lo =
                        (arm == CoupledArm::Base)
                            ? ((lo_h_idx < 0)
                                   ? history_.read(origin, j)
                                   : rings_->cpl.base_at(static_cast<std::size_t>(lo_h_idx), origin, j))
                            : ((lo_h_idx < 0)
                                   ? rings_->cpl.forecast_anchor_at(origin, j)
                                   : rings_->cpl.forecast_knot_at(
                                         static_cast<std::size_t>(lo_h_idx), origin, j
                                     ));
                    const double v_hi = (arm == CoupledArm::Base)
                                            ? rings_->cpl.base_at(hi_idx, origin, j)
                                            : rings_->cpl.forecast_knot_at(hi_idx, origin, j);
                    if (numeric::is_finite(v_lo) && numeric::is_finite(v_hi)) {
                        const double y_hat = numeric::segment_value(delta_t, k_lo, k_hi, v_lo, v_hi);
                        const double residual = numeric::scaled_delta(ens.last[j], y_hat, 1.0);
                        const double denom = numeric::max_d(
                            numeric::max_d(uncertainty, 1e-6 * ens.scale[j]),
                            1e-9
                        );
                        fe.has_residual = true;
                        fe.residual = residual;
                        fe.z_score = numeric::normalized_delta(residual, 0.0, denom);
                    }
                }
            }
            out[j] = fe;
        }
        return Status::Ok;
    }

    [[nodiscard]] Status skill(
        double delta_t,
        std::span<double, D> out,
        CoupledArm arm = CoupledArm::Coupled
    ) const noexcept {
        if (!numeric::is_finite(delta_t) || delta_t < 0.0) {
            return Status::UnsupportedHorizon;
        }
        for (std::size_t j = 0; j < D; ++j) out[j] = numeric::kNan;

        const auto& ens = hot_->ens;
        const auto& fus = hot_->fus;
        const std::int64_t t_now = ens.count - 1;
        if (t_now < 0) return Status::Ok;

        if (delta_t == 0.0) {
            for (std::size_t j = 0; j < D; ++j) {
                if (!ens.is_registered(j) || !numeric::is_finite(ens.last[j])) continue;
                if (static_cast<std::int64_t>(ens.last_time[j]) == t_now) {
                    out[j] = 1.0;
                } else if (ens.is_binary(j) || ens.role(j) == ChannelRole::Control) {
                    out[j] = numeric::kNan;
                } else {
                    const std::uint8_t rj = ens.real_slot(j);
                    if (rj != kInvalidSlot && fus.shadow_count[rj] > 0 &&
                        numeric::is_finite(fus.shadow_err[rj]) && fus.shadow_frz[rj] > 1e-9) {
                        out[j] = numeric::max_d(
                            -numeric::kF64Max, 1.0 - fus.shadow_err[rj] / fus.shadow_frz[rj]
                        );
                    }
                }
            }
            return Status::Ok;
        }

        const double h_max = static_cast<double>(Cfg.max_horizon());
        std::size_t hi_idx = 0u;
        while (hi_idx + 1u < H && delta_t > static_cast<double>(Cfg.horizons[hi_idx])) {
            ++hi_idx;
        }

        std::array<double, H> env{};
        for (std::size_t j = 0; j < D; ++j) {
            if (!ens.is_registered(j) || !numeric::is_finite(ens.last[j])) continue;
            const double sigma_inf = channel_dispersion_for(j);
            if (delta_t <= h_max) {
                if (!persist_envelope(j, hi_idx, env)) continue;
                const double k_lo = (hi_idx > 0u) ? static_cast<double>(Cfg.horizons[hi_idx - 1u]) : 0.0;
                const double k_hi = static_cast<double>(Cfg.horizons[hi_idx]);
                bool ok_lo = true;
                const double u_lo = (hi_idx > 0u) ? horizon_mae(hi_idx - 1u, j, arm, ok_lo) : 0.0;
                bool ok_hi = false;
                const double u_hi = horizon_mae(hi_idx, j, arm, ok_hi);
                if (!ok_lo || !ok_hi) continue;
                const double u_mod = numeric::segment_value(delta_t, k_lo, k_hi, u_lo, u_hi);
                const double u_pers = numeric::segment_value(
                    delta_t, k_lo, k_hi, (hi_idx > 0u) ? env[hi_idx - 1u] : 0.0, env[hi_idx]
                );
                const double u_base = (u_pers < sigma_inf) ? u_pers : sigma_inf;
                out[j] = (u_base <= 1e-12)
                             ? 0.0
                             : numeric::max_d(-numeric::kF64Max, 1.0 - u_mod / u_base);
            } else {
                const std::size_t last_hi = H - 1u;
                bool ok_max = false;
                const double u_max = horizon_mae(last_hi, j, arm, ok_max);
                if (!ok_max || !persist_envelope(j, last_hi, env)) continue;
                const double b_max = (env[last_hi] < sigma_inf) ? env[last_hi] : sigma_inf;
                const double tau_u = numeric::max_d(static_cast<double>(ens.period[j]), h_max);
                const double u_inf = (sigma_inf > u_max) ? sigma_inf : u_max;
                const double u_mod =
                    numeric::exponential_tail(u_max, u_inf, delta_t - h_max, tau_u);
                const double u_base =
                    numeric::exponential_tail(b_max, sigma_inf, delta_t - h_max, tau_u);
                out[j] = (u_base <= 1e-12)
                             ? 0.0
                             : numeric::max_d(-numeric::kF64Max, 1.0 - u_mod / u_base);
            }
        }
        return Status::Ok;
    }

    [[nodiscard]] Status effective_horizon(
        std::span<double, D> out,
        double min_skill = 0.1,
        CoupledArm arm = CoupledArm::Coupled
    ) const noexcept {
        if (!numeric::is_finite(min_skill) || min_skill <= 0.0 || min_skill >= 1.0) {
            return Status::InvalidArgument;
        }
        for (std::size_t j = 0; j < D; ++j) out[j] = numeric::kNan;

        const auto& ens = hot_->ens;
        const std::int64_t t_now = ens.count - 1;
        if (t_now < 0) return Status::Ok;

        const double h_max = static_cast<double>(Cfg.max_horizon());
        const double c_target = 1.0 - min_skill;

        std::array<double, H> u_knots{};
        std::array<double, H> p_knots{};

        for (std::size_t j = 0; j < D; ++j) {
            if (!ens.is_registered(j) || !numeric::is_finite(ens.last[j])) continue;
            std::size_t n_knots = 0u;
            double running_p = 0.0;
            for (std::size_t hi = 0; hi < H; ++hi) {
                bool ok_h = false;
                const double u_h = horizon_mae(hi, j, arm, ok_h);
                if (!ok_h || ens.risk_count[hi][j] <= 0) break;
                const double rp = ens.risk[hi][j][0];
                if (rp > running_p) running_p = rp;
                u_knots[n_knots] = u_h;
                p_knots[n_knots] = running_p;
                ++n_knots;
            }
            if (n_knots == 0u) continue;

            const double sigma_inf = channel_dispersion_for(j);
            int last_ok = -1;
            for (std::size_t hi = 0; hi < n_knots; ++hi) {
                const double b_hi = (p_knots[hi] < sigma_inf) ? p_knots[hi] : sigma_inf;
                const double sk_hi = (b_hi <= 1e-12) ? 0.0 : (1.0 - u_knots[hi] / b_hi);
                if (sk_hi >= min_skill) {
                    last_ok = static_cast<int>(hi);
                }
            }

            if (last_ok < 0) {
                out[j] = 0.0;
                continue;
            }

            const std::size_t ok_idx = static_cast<std::size_t>(last_ok);
            if (ok_idx + 1u == n_knots) {
                if (n_knots < H) {
                    out[j] = static_cast<double>(Cfg.horizons[ok_idx]);
                    continue;
                }
                const double u_max = u_knots[H - 1u];
                const double b_max = (p_knots[H - 1u] < sigma_inf) ? p_knots[H - 1u] : sigma_inf;
                if (u_max >= sigma_inf || b_max <= u_max) {
                    out[j] = h_max;
                    continue;
                }
                const double denom_e =
                    numeric::min_d(sigma_inf, (b_max - u_max) + min_skill * (sigma_inf - b_max));
                const double numerator = min_skill * sigma_inf;
                double log_ratio = 0.0;
                if (numerator < numeric::kF64Tiny) {
                    log_ratio = std::log(min_skill) + std::log(sigma_inf) - std::log(denom_e);
                } else if (numerator < 0.5 * denom_e) {
                    log_ratio = std::log(numerator / denom_e);
                } else {
                    const double excess = (b_max - u_max) - min_skill * b_max;
                    log_ratio = -std::log1p(numeric::max_d(0.0, excess) / numerator);
                }
                const double tau_u = numeric::max_d(static_cast<double>(ens.period[j]), h_max);
                out[j] = h_max - tau_u * numeric::min_d(0.0, log_ratio);
                continue;
            }

            const double t_lo = static_cast<double>(Cfg.horizons[ok_idx]);
            const double u_lo = u_knots[ok_idx];
            const double p_lo = p_knots[ok_idx];
            const double b_lo = (p_lo < sigma_inf) ? p_lo : sigma_inf;
            const double t_hi = static_cast<double>(Cfg.horizons[ok_idx + 1u]);
            const double u_hi = u_knots[ok_idx + 1u];
            const double p_hi = p_knots[ok_idx + 1u];
            const double b_hi = (p_hi < sigma_inf) ? p_hi : sigma_inf;

            double f_lo = u_lo - c_target * b_lo;
            if (f_lo > 0.0) f_lo = 0.0;
            const double f_hi = u_hi - c_target * b_hi;

            double t_a = t_lo;
            double f_a = f_lo;
            double t_b = t_hi;
            double f_b = f_hi;
            if (p_lo < sigma_inf && sigma_inf < p_hi) {
                const double t_k = numeric::segment_value(sigma_inf, p_lo, p_hi, t_lo, t_hi);
                const double u_k = numeric::segment_value(sigma_inf, p_lo, p_hi, u_lo, u_hi);
                const double f_k = u_k - c_target * sigma_inf;
                if (f_k <= 0.0) {
                    t_a = t_k;
                    f_a = f_k;
                } else {
                    t_b = t_k;
                    f_b = f_k;
                }
            }
            out[j] = (f_b > f_a) ? numeric::segment_value(0.0, f_a, f_b, t_a, t_b) : t_a;
        }
        return Status::Ok;
    }

    [[nodiscard]] Status make_rollout(
        std::span<const fusion::ChannelHold, D> holds,
        fusion::RolloutCursor<Cfg>& out_cursor,
        bool include_disturbance = true
    ) const noexcept {
        return out_cursor.init(
            hot_->fus,
            hot_->ens.count - 1,
            hot_->ens.count,
            hot_->ens,
            holds,
            &hot_->cpl,
            include_disturbance
        );
    }

    [[nodiscard]] Status make_rollout(
        fusion::RolloutCursor<Cfg>& out_cursor,
        bool include_disturbance = true
    ) const noexcept {
        std::array<fusion::ChannelHold, D> empty_holds{};
        return make_rollout(
            std::span<const fusion::ChannelHold, D>(empty_holds), out_cursor, include_disturbance
        );
    }

    [[nodiscard]] Status linearize(
        std::span<const fusion::ChannelHold, D> holds,
        fusion::LinearizedDynamics<Cfg>& out,
        bool include_disturbance = true
    ) const noexcept {
        if (hot_->ens.has_timestamp == 0) return Status::NotReady;
        return fusion::linearize_dynamics<Cfg>(
            hot_->fus, hot_->ens.count - 1, hot_->ens, holds, out, include_disturbance
        );
    }

    [[nodiscard]] Status linearize(
        fusion::LinearizedDynamics<Cfg>& out,
        bool include_disturbance = true
    ) const noexcept {
        std::array<fusion::ChannelHold, D> empty_holds{};
        return linearize(
            std::span<const fusion::ChannelHold, D>(empty_holds), out, include_disturbance
        );
    }

    [[nodiscard]] Status predict_from(
        std::span<const fusion::ChannelHold, D> holds,
        std::span<RolloutPath, D> out,
        bool response = false
    ) const noexcept {
        const auto& ens = hot_->ens;
        if (ens.has_timestamp == 0) return Status::NotReady;

        bool use_rollout = response;
        for (std::size_t j = 0; j < D; ++j) {
            out[j] = RolloutPath{};
            if (holds[j].active) use_rollout = true;
        }

        if (use_rollout) {
            fusion::RolloutCursor<Cfg> cursor{};
            const Status st = make_rollout(holds, cursor);
            if (st != Status::Ok) return st;

            std::array<double, D> vals{};
            const Status st0 = cursor.eval(0.0, vals);
            if (st0 != Status::Ok) return st0;
            for (std::size_t j = 0; j < D; ++j) {
                if (!ens.is_registered(j) || ens.is_binary(j) ||
                    (!numeric::is_finite(ens.last[j]) && !holds[j].active)) {
                    continue;
                }
                out[j].valid = true;
                out[j].points[0] = {0u, vals[j]};
            }
            for (std::size_t i = 0; i < kNumDefaultRolloutLags; ++i) {
                const std::uint16_t lag_k = kDefaultRolloutLags[i];
                const Status sti = cursor.eval(static_cast<double>(lag_k), vals);
                if (sti != Status::Ok) return sti;
                for (std::size_t j = 0; j < D; ++j) {
                    if (out[j].valid) {
                        out[j].points[1u + i] = {lag_k, vals[j]};
                    }
                }
            }
            return Status::Ok;
        }

        // Empty hold with response == false: evaluate horizon-free predict at default knots
        std::array<double, D> p0{};
        (void)predict(0.0, p0, CoupledArm::Coupled);
        for (std::size_t j = 0; j < D; ++j) {
            if (!ens.is_registered(j) || !numeric::is_finite(ens.last[j]) || ens.is_binary(j)) {
                continue;
            }
            out[j].valid = true;
            out[j].points[0] = {0u, numeric::is_finite(p0[j]) ? p0[j] : ens.last[j]};
        }
        std::array<double, D> pk{};
        for (std::size_t i = 0; i < kNumDefaultRolloutLags; ++i) {
            const std::uint16_t lag_k = kDefaultRolloutLags[i];
            (void)predict(static_cast<double>(lag_k), pk, CoupledArm::Coupled);
            for (std::size_t j = 0; j < D; ++j) {
                if (out[j].valid) {
                    out[j].points[1u + i] = {
                        lag_k, numeric::is_finite(pk[j]) ? pk[j] : ens.last[j]
                    };
                }
            }
        }
        return Status::Ok;
    }

    [[nodiscard]] Status time_to(
        std::span<const fusion::ChannelHold, D> holds,
        std::size_t target_slot,
        double level,
        double& out_minutes,
        Direction direction = Direction::Below,
        bool response = false,
        std::size_t max_steps = 0u,
        double settle_eps = 1e-4
    ) const noexcept {
        if (target_slot >= D || !numeric::is_finite(level) ||
            !numeric::is_finite(settle_eps) || settle_eps < 0.0) {
            return Status::InvalidArgument;
        }
        bool use_rollout = response;
        for (std::size_t j = 0; j < D; ++j) {
            if (holds[j].active) {
                use_rollout = true;
                break;
            }
        }
        if (use_rollout) {
            fusion::RolloutCursor<Cfg> cursor{};
            const Status st = make_rollout(holds, cursor);
            if (st != Status::Ok) return st;
            return cursor.time_to(
                target_slot, level, out_minutes, direction, max_steps, settle_eps
            );
        }

        const auto& ens = hot_->ens;
        if (ens.has_timestamp == 0) return Status::NotReady;
        if (!ens.is_registered(target_slot)) return Status::SlotNotRegistered;
        if (ens.is_binary(target_slot) || !numeric::is_finite(ens.last[target_slot])) {
            out_minutes = numeric::kInf;
            return Status::Ok;
        }

        std::array<double, kNumDefaultRolloutLags + 2u> knots_t{};
        std::array<double, kNumDefaultRolloutLags + 2u> knots_y{};
        std::size_t n_knots = 0u;
        knots_t[n_knots++] = 0.0;
        for (std::size_t i = 0; i < kNumDefaultRolloutLags; ++i) {
            const std::size_t lag_k = static_cast<std::size_t>(kDefaultRolloutLags[i]);
            if (max_steps == 0u || lag_k <= max_steps) {
                knots_t[n_knots++] = static_cast<double>(lag_k);
            }
        }
        if (max_steps > 0u && knots_t[n_knots - 1u] < static_cast<double>(max_steps)) {
            knots_t[n_knots++] = static_cast<double>(max_steps);
        }

        std::array<double, D> pred{};
        for (std::size_t i = 0; i < n_knots; ++i) {
            const Status st = predict(knots_t[i], pred, CoupledArm::Coupled);
            if (st != Status::Ok) return st;
            knots_y[i] = pred[target_slot];
        }
        out_minutes = fusion::first_passage(
            std::span<const double>(knots_t.data(), n_knots),
            std::span<const double>(knots_y.data(), n_knots),
            level,
            direction
        );
        return Status::Ok;
    }

    [[nodiscard]] const HotState<Cfg>& hot() const noexcept { return *hot_; }
    [[nodiscard]] HotState<Cfg>& hot() noexcept { return *hot_; }
    [[nodiscard]] const HorizonRings<Cfg>& rings() const noexcept { return *rings_; }
    [[nodiscard]] HorizonRings<Cfg>& rings() noexcept { return *rings_; }
    [[nodiscard]] const HistoryStoreT& history() const noexcept { return history_; }
    [[nodiscard]] HistoryStoreT& history() noexcept { return history_; }
    [[nodiscard]] const observations::ObservationGuardState<Cfg>* observation_guard() const noexcept {
        return guard_;
    }
    [[nodiscard]] observations::ObservationGuardState<Cfg>* observation_guard() noexcept {
        return guard_;
    }
    void set_guard_while_frozen(bool enabled) noexcept {
        guard_while_frozen_ = enabled;
    }
    [[nodiscard]] bool guard_while_frozen() const noexcept {
        return guard_while_frozen_;
    }

private:
    Status observe_impl(
        std::int64_t timestamp,
        std::span<const double, D> observations,
        const double* learn_weights,
        PeriodScratch<>* scratch_override
    ) noexcept {
        auto& ens = hot_->ens;
        if (ens.has_timestamp != 0 && timestamp != ens.timestamp + 1) {
            return Status::InvalidTimestamp;
        }
        std::array<double, D> raw{};
        for (std::size_t j = 0; j < D; ++j) {
            const double v = observations[j];
            if (!numeric::is_finite(v)) {
                raw[j] = numeric::kNan;
                continue;
            }
            if (!ens.is_registered(j)) {
                return Status::SlotNotRegistered;
            }
            if (ens.is_binary(j) && v != 0.0 && v != 1.0) {
                return Status::InvalidArgument;
            }
            raw[j] = v;
        }

        if (guard_ != nullptr) {
            observations::screen<Cfg>(
                *guard_,
                std::span<double, D>(raw),
                ens.count,
                ens,
                history_,
                learn_weights,
                &hot_->fus,
                guard_while_frozen_
            );
        }

        bool any_learn = (learn_weights == nullptr);
        if (!any_learn) {
            for (std::size_t j = 0; j < D; ++j) {
                if (learn_weights[j] > 0.0) {
                    any_learn = true;
                    break;
                }
            }
        }

        PeriodScratch<>* sc = (scratch_override != nullptr) ? scratch_override : scratch_;
        if (sc != nullptr && any_learn) {
            const std::uint64_t changed = ensemble::refresh_periods<Cfg>(
                ens.count, ens, rings_->ens, history_, *sc, true, fft_, learn_weights
            );
            if (changed != 0ull) {
                auto& cpl = hot_->cpl;
                for (std::size_t j = 0; j < D; ++j) {
                    if (((changed >> j) & 1ull) != 0ull &&
                        (learn_weights == nullptr || learn_weights[j] > 0.0)) {
                        for (std::size_t h = 0; h < H; ++h) {
                            cpl.risk[h][j][0] = 0.0;
                            cpl.risk[h][j][1] = 0.0;
                            cpl.counts[h][j] = 0;
                            for (std::size_t g = 0; g < Cfg.shrink_grid_size; ++g) {
                                cpl.gate_mae[h][j][g] = 0.0;
                            }
                            cpl.gate_count[h][j] = 0;
                        }
                    }
                }
            }
        }

        step<Cfg>(
            std::span<const double, D>(raw), ens.count, *hot_, *rings_, history_, learn_weights
        );
        if (guard_ != nullptr) {
            guard_->record_ages(ens.count, ens);
        }
        ens.timestamp = timestamp;
        ens.has_timestamp = 1;
        ens.count += 1;
        return Status::Ok;
    }

    [[nodiscard]] double horizon_mae(
        std::size_t hi,
        std::size_t j,
        CoupledArm arm,
        bool& ok
    ) const noexcept {
        const auto& ens = hot_->ens;
        const auto& cpl = hot_->cpl;
        ok = false;
        if (arm == CoupledArm::Base) {
            if (cpl.counts[hi][j] > 0) {
                ok = true;
                return cpl.risk[hi][j][0];
            }
            if (ens.risk_count[hi][j] > 0) {
                ok = true;
                double mn = ens.risk[hi][j][0];
                for (std::size_t k = 1; k < Cfg.issued_arms; ++k) {
                    if (ens.risk[hi][j][k] < mn) mn = ens.risk[hi][j][k];
                }
                return mn;
            }
            return 0.0;
        }
        if (Cfg.gate_alpha > 0.0 && cpl.gate_count[hi][j] > 0) {
            ok = true;
            return cpl.gate_mae[hi][j][4];
        }
        if (cpl.counts[hi][j] > 0) {
            ok = true;
            const double r0 = cpl.risk[hi][j][0];
            const double r1 = cpl.risk[hi][j][1];
            const double temp = numeric::max_d(
                numeric::max_d(kBlendRiskFraction * r0, kBlendScaleFraction * ens.scale[j]),
                kBlendTemperatureFloor
            );
            const double v = numeric::clamp_d((r0 - r1) / temp, -kBlendLogitLimit, kBlendLogitLimit);
            const double blend = 1.0 / (1.0 + std::exp(-v));
            return numeric::min_d(numeric::kF64Max, (1.0 - blend) * r0 + blend * r1);
        }
        return 0.0;
    }

    [[nodiscard]] double channel_dispersion_for(std::size_t j) const noexcept {
        const auto& ens = hot_->ens;
        const auto& fus = hot_->fus;
        const std::uint8_t rj = ens.real_slot(j);
        const double eq_mad_j = (!ens.is_binary(j) && rj != kInvalidSlot) ? fus.eq_mad[rj] : 0.0;
        return fusion::channel_dispersion(
            ens.low[j], ens.high[j], ens.scale[j], ens.is_binary(j), eq_mad_j
        );
    }

    [[nodiscard]] bool persist_envelope(
        std::size_t j,
        std::size_t up_to,
        std::array<double, H>& env
    ) const noexcept {
        const auto& ens = hot_->ens;
        double running = 0.0;
        for (std::size_t hi = 0; hi <= up_to; ++hi) {
            if (ens.risk_count[hi][j] <= 0) return false;
            const double val = ens.risk[hi][j][0];
            if (val > running) running = val;
            env[hi] = running;
        }
        return true;
    }
    HotState<Cfg>* hot_;
    HorizonRings<Cfg>* rings_;
    [[no_unique_address]] HistoryStoreT history_;
    PeriodScratch<>* scratch_;
    [[no_unique_address]] FftT fft_;
    observations::ObservationGuardState<Cfg>* guard_;
    bool guard_while_frozen_ = false;
};

} // namespace echo::coupled
