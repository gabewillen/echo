#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>

#include "echo/config.hpp"
#include "echo/numeric.hpp"
#include "echo/storage.hpp"

namespace echo::fusion {

inline constexpr std::int64_t kVelLag = 10;
inline constexpr std::int64_t kBinLagLo = 4;
inline constexpr std::int64_t kBinLagHi = 12;
inline constexpr double kRateRidge = 20.0;
inline constexpr double kEqRidge = 5.0;
inline constexpr double kRateHalfLife = 4320.0;
inline constexpr double kEqHalfLife = 10080.0;
inline constexpr double kMinDamp = 0.002;
inline constexpr double kEqPull = 0.006;
inline constexpr double kEqPullMax = 0.35;
inline constexpr double kStaticPullMax = 0.92;
inline constexpr double kActGuard = 0.04;
inline constexpr double kBinActGuard = kActGuard;
inline constexpr double kRefStepFrac = 0.006;
inline constexpr double kSkillBoostLo = 0.78;
inline constexpr double kMaxRateScale = 0.15;
inline constexpr double kMaxRateCap = 50.0;
inline constexpr double kEqLinCap = 200.0 / 3.0;
inline constexpr double kSpeedAlpha = 0.02;
inline constexpr double kMeanAlpha = 0.002;
inline constexpr double kEqStatAlpha = 0.02;
inline constexpr double kPosLoTight = 0.22;
inline constexpr double kPosHiTight = 0.78;
inline constexpr double kPosBlendSpan = 0.18;
inline constexpr double kMinBoundMult = 0.02;
inline constexpr std::int64_t kWarmLabels = 60;
inline constexpr std::int64_t kFreshAge = 90;
inline constexpr std::int64_t kMaxTrainDt = 60;
inline constexpr std::int64_t kEqStride = 5;
inline constexpr std::int64_t kShadowHorizon = 30;
inline constexpr std::int64_t kShadowMinAge = 5;
inline constexpr std::int64_t kShadowWarm = 60;
inline constexpr double kShadowAlpha = 0.005;
inline constexpr double kShadowFullSkill = 0.20;
// Exact 1-step Gaussian white-noise std multiplier from short-shadow MAE averaged over
// ages kShadowMinAge..kShadowHorizon: sqrt(pi / 2) / mean(sqrt(h) for h in 5..30).
inline constexpr double kShadowSigmaScale = 0.3076007108219787;
inline constexpr std::int64_t kShadowLongHorizon = kShadowAges[kNumShadowAges - 1u];
inline constexpr double kShadowAgeAlpha = 0.05;
inline constexpr std::size_t kSettleWin = 10u;
inline constexpr std::size_t kDefaultHardMaxSteps = 100000u;
inline constexpr double kDistPStayOn = 0.95;
inline constexpr double kDistPOnset = 0.02;
inline constexpr double kDistScaleSpeedFraction = 0.25;
inline constexpr double kDistScaleCtrlFraction = 0.08;
inline constexpr double kDistScaleFloor = 1e-4;
inline constexpr double kDistScaleAlpha = 0.015;
inline constexpr double kDistScaleClip = 4.5;
inline constexpr double kDistDriftAlpha = 0.25;
inline constexpr double kDistDriftDecay = 0.80;
inline constexpr double kDistRolloutMinProb = 0.25;
inline constexpr double kDistGateLo = 0.50;
inline constexpr double kDistGateHi = 0.85;
inline constexpr double kDistCtrlNovelty = 0.60;
inline constexpr double kDistCtrlVisGain = 0.45;
inline constexpr double kDistCtrlEpiGain = 1.25;
inline constexpr double kDistPredRateTol = 0.25;   // relative tolerance on predicted rate magnitude
inline constexpr double kDistCusumSlack = 0.89;    // signed CUSUM deadzone (sigma0 units)
inline constexpr double kDistCusumZCap = 3.0;      // per-tick standardized innovation clamp
inline constexpr double kDistCusumAlarm = 10.0;    // signed CUSUM alarm threshold
inline constexpr double kDistCusumCap = 12.0;      // signed CUSUM saturation ceiling
inline constexpr double kDistBiasAlpha = 0.006;    // slow EWMA rate of the CUSUM innovation reference
inline constexpr double kDistBiasClip = 3.0;       // reference-update innovation clip (sigma0 units)
inline constexpr double kDistFlatMinEqSkill = 0.55; // minimum peer-equilibrium skill to flag flatlined sensor
inline constexpr double kDistFlatEqMult = 3.5;      // equilibrium-MAE multiple for flatline disagreement
inline constexpr double kDistFlatSpanFrac = 0.12;   // observed-span floor for flatline disagreement
inline constexpr double kCtrlPriorBudget = 2.0 / kRateRidge;
inline constexpr double kMaxEpiDamp = 0.5;
inline constexpr double kRelativeScaleFloor = 1e-9;
inline constexpr double kCtrlCapGain = 5.0;        // rate-cap multiple of summed control gains
inline constexpr double kEpiNoveltyFloor = 0.13;   // visited per-feature control novelty floor
inline constexpr double kCtrlNoveltyHold = 0.04;   // excess above which the disturbance reference stops adapting
inline constexpr double kCtrlNoveltyGain = 3.0;    // novel-control tolerance: prior-gain multiples per unit excess
inline constexpr double kExoExpandGain = 1.0;      // expanding exogenous dynamic-range tolerance multiplier
inline constexpr double kExoExpandGate = 0.30;     // velocity threshold above which rapidly expanding exo scale defers RLS features

template <std::size_t NF>
inline void control_onset(
    const numeric::SymMatrix<NF>& precision,
    const std::array<double, NF>& weights,
    std::array<double, NF>& delta,
    double p0,
    double novelty_floor,
    bool& out_relax_rate_cap,
    bool& out_mixed_onset
) noexcept {
    bool dormant = false;
    bool trained = false;
    for (std::size_t col = 0; col < NF; ++col) {
        if (delta[col] != 0.0) {
            std::size_t nnz = 0u;
            for (std::size_t r = 0; r < NF; ++r) {
                if (precision.get(col, r) != 0.0) ++nnz;
            }
            if (weights[col] == 0.0 && nnz == 1u) {
                delta[col] = 0.0;
                dormant = true;
            } else {
                trained = true;
            }
        }
    }
    if (!(dormant && trained)) {
        out_relax_rate_cap = true;
        out_mixed_onset = false;
        return;
    }
    out_relax_rate_cap = (precision.quad_form(delta.data()) / p0) > novelty_floor;
    out_mixed_onset = true;
}

// Per-feature control-direction novelty q / (p0 |phi|^2) above the visited floor.
template <std::size_t NF>
[[nodiscard]] inline double ctrl_novelty_excess(
    const numeric::SymMatrix<NF>& precision, const std::array<double, NF>& phi_ctrl, double p0
) noexcept {
    double n2 = 0.0;
    for (std::size_t kk = 1; kk + 1u < NF; ++kk) n2 += phi_ctrl[kk] * phi_ctrl[kk];
    if (n2 <= 0.0) return 0.0;
    const double q = precision.quad_form(phi_ctrl.data());
    if (q <= 0.0) return 0.0;
    return q / (p0 * n2) - kEpiNoveltyFloor;
}

// Novelty excess of the currently driving control part ``c`` of ``avg_phi`` (level and lag
// slots of every control ``drives(k)`` admits), conditioned on the rest of the operating point
// ``o`` (intercept, states, exogenous inputs): the extra rate-head leverage the controls add,
// ``(phi'P phi - o'P o) = 2 o'P c + c'P c``, relative to the own-state prior. A control never
// excited in this context adds ~its prior variance (excess ~1); a parked or routinely cycled
// control is collinear with what was learned, so the cross term cancels it (excess <= 0).
template <std::size_t NF, typename Drives>
[[nodiscard]] inline double active_ctrl_novelty(
    const numeric::SymMatrix<NF>& precision, const std::array<double, NF>& avg_phi,
    std::size_t j, std::size_t d, Drives&& drives
) noexcept {
    const double p0 = precision.at_upper(1u + j, 1u + j);
    if (!(p0 > 1e-12)) return 0.0;
    std::array<double, NF> phi_nov{};
    for (std::size_t k = 0; k < d; ++k) {
        if (drives(k)) {
            phi_nov[1u + k] = avg_phi[1u + k];
            phi_nov[1u + d + k] = avg_phi[1u + d + k];
        }
    }
    double n2 = 0.0;
    for (std::size_t kk = 1; kk + 1u < NF; ++kk) n2 += phi_nov[kk] * phi_nov[kk];
    if (n2 <= 0.0) return 0.0;
    std::array<double, NF> px{};
    precision.matvec_rows(phi_nov.data(), px.data());
    double quad = 0.0;
    double cross = 0.0;
    for (std::size_t a = 0; a < NF; ++a) {
        const double ca = phi_nov[a];
        if (ca != 0.0) {
            quad += ca * px[a];
        } else {
            const double oa = avg_phi[a];
            if (oa != 0.0) cross += oa * px[a];
        }
    }
    const double lev = 2.0 * cross + quad;
    if (lev <= 0.0) return 0.0;
    return lev / (p0 * n2) - kEpiNoveltyFloor;
}

template <auto Cfg>
[[nodiscard]] inline double inactive_binary_ctrl_novelty(
    const FusionHot<Cfg>& s,
    const EnsembleHot<Cfg>& base,
    const std::array<double, Cfg.fusion_rate_features()>& avg_phi,
    const std::array<double, Cfg.capacity>& feat_scale,
    const std::array<double, Cfg.capacity>& asinh_knee,
    std::size_t j,
    std::uint8_t rj,
    ChannelRole role_j
) noexcept {
    constexpr std::size_t D = Cfg.capacity;
    constexpr std::size_t NF = Cfg.fusion_rate_features();
    const auto& precision = s.rate_precision[rj];
    const double p0 = precision.at_upper(1u + j, 1u + j);
    if (!(p0 > 1e-12)) return 0.0;
    bool any_low = false;
    for (std::size_t k = 0; k < D; ++k) {
        if (base.is_binary(k) &&
            base.role(k) == ChannelRole::Control &&
            can_drive(ChannelRole::Control, role_j) &&
            s.allows_input(j, k) &&
            (avg_phi[1u + k] < 0.5 || avg_phi[1u + D + k] < 0.5)) {
            any_low = true;
            break;
        }
    }
    if (!any_low) return 0.0;
    std::array<double, NF> phi_bar{};
    phi_bar[0] = 1.0;
    const double fi_j = base.first[j];
    const double sc_j = base.scale[j];
    const double fs_j = feat_scale[j];
    const double ps_j = (role_j == ChannelRole::Exogenous) ? fs_j : sc_j;
    const double knee_j = asinh_knee[j];
    const double om_j = s.obs_mean[rj];
    const double ref_j = numeric::is_finite(om_j) ? om_j : fi_j;
    for (std::size_t k = 0; k < D; ++k) {
        const ChannelRole rk = base.role(k);
        if (k == j || !can_drive(rk, role_j) || !s.allows_input(j, k)) continue;
        if (rk == ChannelRole::Control) {
            phi_bar[1u + k] = avg_phi[1u + k];
            phi_bar[1u + D + k] = avg_phi[1u + D + k];
        } else if (!base.is_binary(k) && numeric::is_finite(base.first[k]) && base.scale[k] > 0.0) {
            const std::uint8_t rslot_k = base.real_slot(k);
            if (rslot_k == kInvalidSlot) continue;
            const double om_k = s.obs_mean[rslot_k];
            if (!numeric::is_finite(om_k)) continue;
            const double fi_k = base.first[k];
            const double fs_k = feat_scale[k];
            const double ps_k = (rk == ChannelRole::Exogenous) ? fs_k : base.scale[k];
            if (std::fabs(fi_k - fi_j) <= 10.0 * ps_j && ps_k <= 5.0 * ps_j && ps_j <= 5.0 * ps_k) {
                phi_bar[1u + k] =
                    std::asinh(numeric::normalized_delta(om_k, ref_j, ps_j)) / 3.0;
            } else {
                const double knee_k = asinh_knee[k];
                const double u_k = numeric::normalized_delta(om_k, fi_k, fs_k);
                phi_bar[1u + k] = (knee_k / 3.0) * std::asinh(u_k / knee_k);
            }
        }
    }
    if (numeric::is_finite(om_j) && numeric::is_finite(fi_j) && sc_j > 0.0) {
        phi_bar[NF - 1u] = (knee_j / 3.0) *
                           std::asinh(numeric::normalized_delta(om_j, fi_j, fs_j) / knee_j);
    }
    std::array<double, NF> p_bar{};
    precision.matvec_rows(phi_bar.data(), p_bar.data());
    std::array<double, NF> e_flip{};
    double n2 = 0.0;
    double best_single = 0.0;
    for (std::size_t k = 0; k < D; ++k) {
        if (base.is_binary(k) &&
            base.role(k) == ChannelRole::Control &&
            can_drive(ChannelRole::Control, role_j) &&
            s.allows_input(j, k)) {
            const double du_lvl = 1.0 - avg_phi[1u + k];
            const double du_lag = 1.0 - avg_phi[1u + D + k];
            if (du_lvl > 0.5 || du_lag > 0.5) {
                const double grad = du_lvl * p_bar[1u + k] + du_lag * p_bar[1u + D + k];
                const double p_kk = precision.at_upper(1u + k, 1u + k);
                const double q_k =
                    du_lvl * du_lvl * p_kk +
                    2.0 * du_lvl * du_lag * precision.at_upper(1u + k, 1u + D + k) +
                    du_lag * du_lag * precision.at_upper(1u + D + k, 1u + D + k);
                const double drop_k = -2.0 * grad - q_k;
                if (drop_k > 0.0 || (grad < -1e-12 && 0.35 * p0 < p_kk && p_kk < 0.999 * p0)) {
                    const double nk2 = du_lvl * du_lvl + du_lag * du_lag;
                    if (drop_k > 0.0) {
                        const double cand_k = drop_k / (p0 * nk2);
                        if (cand_k > best_single) best_single = cand_k;
                    }
                    e_flip[1u + k] = du_lvl;
                    e_flip[1u + D + k] = du_lag;
                    n2 += nk2;
                }
            }
        }
    }
    if (n2 <= 0.0) return 0.0;
    std::array<double, NF> p_flip{};
    precision.matvec_rows(e_flip.data(), p_flip.data());
    double cross = 0.0;
    double quad = 0.0;
    for (std::size_t a = 0; a < NF; ++a) {
        const double ea = e_flip[a];
        if (ea != 0.0) {
            cross += ea * p_bar[a];
            quad += ea * p_flip[a];
        }
    }
    const double drop = -2.0 * cross - quad;
    const double denom = (n2 < 2.0) ? n2 : 2.0;
    const double comb = (drop > 0.0) ? (drop / (p0 * denom)) : 0.0;
    const double best = (comb > best_single) ? comb : best_single;
    if (best <= 0.0) return 0.0;
    return best - kEpiNoveltyFloor;
}

template <auto Cfg>
[[nodiscard]] inline double control_novelty(
    const FusionHot<Cfg>& s,
    const EnsembleHot<Cfg>& base,
    const std::array<double, Cfg.fusion_rate_features()>& avg_phi,
    const std::array<double, Cfg.capacity>& feat_scale,
    const std::array<double, Cfg.capacity>& asinh_knee,
    std::size_t j,
    std::uint8_t rj,
    ChannelRole role_j
) noexcept {
    constexpr std::size_t D = Cfg.capacity;
    const double r_u = active_ctrl_novelty(
        s.rate_precision[rj], avg_phi, j, D, [&](std::size_t k) {
            return base.role(k) == ChannelRole::Control &&
                   can_drive(ChannelRole::Control, role_j) &&
                   s.allows_input(j, k);
        }
    );
    const double r_u_off = inactive_binary_ctrl_novelty<Cfg>(
        s, base, avg_phi, feat_scale, asinh_knee, j, rj, role_j
    );
    return (r_u >= r_u_off) ? r_u : r_u_off;
}

template <auto Cfg>
inline void compute_channel_feature_scales(
    const EnsembleHot<Cfg>& base,
    std::array<double, Cfg.capacity>& feat_scale,
    std::array<double, Cfg.capacity>& asinh_knee
) noexcept {
    constexpr std::size_t D = Cfg.capacity;
    feat_scale.fill(1.0);
    asinh_knee.fill(1.0);
    for (std::size_t j = 0; j < D; ++j) {
        if (base.is_binary(j) || !numeric::is_finite(base.first[j]) || !(base.scale[j] > 0.0)) {
            continue;
        }
        const double sc_raw = base.scale[j];
        const double fi_raw = base.first[j];
        const ChannelRole rk = base.role(j);
        const bool has_lohi = numeric::is_finite(base.low[j]) && numeric::is_finite(base.high[j]);
        if (rk == ChannelRole::Control) {
            const double cand = has_lohi ? numeric::min_d(numeric::kF64Max, base.high[j] - base.low[j]) : 0.0;
            feat_scale[j] = (cand > sc_raw) ? cand : sc_raw;
        } else if (rk == ChannelRole::Exogenous) {
            const double cand =
                has_lohi ? (numeric::min_d(numeric::kF64Max, base.high[j] - base.low[j]) / 3.0) : 0.0;
            feat_scale[j] = (cand > sc_raw) ? cand : sc_raw;
        } else {
            double fs_j = sc_raw;
            double knee_j = 1.0;
            if (has_lohi) {
                const double dev_hi = numeric::min_d(numeric::kF64Max, std::fabs(base.high[j] - fi_raw));
                const double dev_lo = numeric::min_d(numeric::kF64Max, std::fabs(fi_raw - base.low[j]));
                const double max_dev = (dev_hi > dev_lo) ? dev_hi : dev_lo;
                const double ratio = max_dev / sc_raw;
                if (ratio > 10.5) {
                    const double ramp_mult = 1.0 + (ratio - 10.5) / 3.0;
                    const double cap_mult = ratio / 6.0;
                    const double fs_mult = (cap_mult < ramp_mult) ? cap_mult : ramp_mult;
                    fs_j = sc_raw * fs_mult;
                    const double cand_knee = 2.0 * fs_mult - 1.0;
                    knee_j = (cand_knee > 3.0) ? 3.0 : cand_knee;
                }
            }
            feat_scale[j] = fs_j;
            asinh_knee[j] = knee_j;
        }
    }
}

[[nodiscard]] inline constexpr double disturbance_learning_weight(double p) noexcept {
    if (p <= kDistGateLo) return 1.0;
    if (p >= kDistGateHi) return 0.0;
    return (kDistGateHi - p) / (kDistGateHi - kDistGateLo);
}

template <auto Cfg>
inline void retire_slot(FusionHot<Cfg>& s, std::size_t j, std::uint8_t real_row) noexcept {
    constexpr std::size_t D = Cfg.capacity;
    constexpr std::size_t R = Cfg.real_storage_count();
    constexpr std::size_t NF_R = Cfg.fusion_rate_features();
    constexpr std::size_t NF_E = Cfg.fusion_eq_features();

    s.xhat[j] = numeric::kNan;
    for (std::size_t sl = 0; sl < Cfg.fusion_ring_span; ++sl) {
        s.ring[sl][j] = numeric::kNan;
    }
    s.last_obs[j] = numeric::kNan;
    s.last_time[j] = -1;
    s.input_restricted_mask &= ~(1ull << j);
    s.allowed_inputs[j] = 0ull;
    for (std::size_t t = 0; t < D; ++t) {
        s.allowed_inputs[t] &= ~(1ull << j);
    }

    if (real_row != kInvalidSlot && real_row < R) {
        s.reset_real_row(real_row);
    }

    // Clear retired slot's predictor columns in all real targets
    const std::array<std::size_t, 2> rcols = {1u + j, 1u + D + j};
    for (std::size_t r = 0; r < R; ++r) {
        for (const std::size_t col : rcols) {
            if (col < NF_R) {
                s.rate_weights[r][col] = 0.0;
                s.rate_precision[r].zero_row_col(col, 1.0 / kRateRidge);
                s.phi_acc[r][col] = 0.0;
            }
        }
        const std::size_t ecol = 1u + j;
        if (ecol < NF_E) {
            s.eq_weights[r][ecol] = 0.0;
            s.eq_precision[r].zero_row_col(ecol, 1.0 / kEqRidge);
        }
    }
}

template <auto Cfg>
[[nodiscard]] inline double compute_trust(
    const FusionHot<Cfg>& s,
    const EnsembleHot<Cfg>& base,
    std::size_t j,
    std::uint8_t rj,
    ChannelRole role_j,
    double sc_j,
    double span_j,
    bool has_rate,
    bool has_eq
) noexcept {
    constexpr std::size_t D = Cfg.capacity;
    if (s.shadow_count[rj] < kShadowWarm) {
        return 1.0;
    }
    const double sh_frz = s.shadow_frz[rj];
    double sh_trust = 0.0;
    if (sh_frz > 1e-9) {
        const double sh_skill = 1.0 - s.shadow_err[rj] / sh_frz;
        if (sh_skill > 0.0) {
            sh_trust = (sh_skill >= kShadowFullSkill) ? 1.0 : (sh_skill / kShadowFullSkill);
        }
    }
    double eq_trust = 0.0;
    if (has_eq && s.eq_mad[rj] > 1e-6) {
        const double eq_sk_now = 1.0 - s.eq_err[rj] / s.eq_mad[rj];
        if (eq_sk_now > 0.58) {
            eq_trust = (eq_sk_now >= 0.70) ? 1.0 : ((eq_sk_now - 0.58) / 0.12);
        }
    }
    double trust = (sh_trust > eq_trust) ? sh_trust : eq_trust;
    if (trust < 1.0 &&
        role_j == ChannelRole::State &&
        has_rate &&
        span_j > 1e-9 &&
        s.shadow_err[rj] < 0.25 * span_j) {
        const double p0 = s.rate_precision[rj].at_upper(1u + j, 1u + j);
        if (p0 > 1e-12) {
            const double sh_base = (s.shadow_noise[rj] > 0.0) ? s.shadow_noise[rj] : s.shadow_err[rj];
            const double sh_rate = (kShadowSigmaScale * sh_base) / sc_j;
            const double ds_n = (s.dist_count[rj] > 0) ? (s.dist_scale[rj] / sc_j) : 0.0;
            double sig_n = s.step_speed[rj];
            if (ds_n > sig_n) sig_n = ds_n;
            if (sh_rate > sig_n) sig_n = sh_rate;
            if (sig_n < 1e-4) sig_n = 1e-4;
            double max_z = 0.0;
            std::array<std::size_t, 2u * D> ctrl_cols{};
            std::size_t n_cc = 0u;
            for (std::size_t k = 0; k < D; ++k) {
                if (k != j &&
                    base.role(k) == ChannelRole::Control &&
                    can_drive(ChannelRole::Control, role_j) &&
                    s.allows_input(j, k)) {
                    const std::size_t c1 = 1u + k;
                    const double p_c1 = s.rate_precision[rj].at_upper(c1, c1);
                    if (p_c1 > 1e-12 && p_c1 < 0.99 * p0) {
                        ctrl_cols[n_cc++] = c1;
                        if (p_c1 < 0.5 * p0) {
                            const double z_c1 = std::fabs(s.rate_weights[rj][c1]) / (sig_n * std::sqrt(p_c1));
                            if (z_c1 > max_z) max_z = z_c1;
                        }
                    }
                    const std::size_t c2 = 1u + D + k;
                    const double p_c2 = s.rate_precision[rj].at_upper(c2, c2);
                    if (p_c2 > 1e-12 && p_c2 < 0.99 * p0) {
                        ctrl_cols[n_cc++] = c2;
                        if (p_c2 < 0.5 * p0) {
                            const double z_c2 = std::fabs(s.rate_weights[rj][c2]) / (sig_n * std::sqrt(p_c2));
                            if (z_c2 > max_z) max_z = z_c2;
                        }
                    }
                }
            }
            if (n_cc >= 2u) {
                std::array<std::size_t, 2u * D> cl_idx{};
                std::array<double, 2u * D> cl_u{};
                for (std::size_t ia = 0u; ia < n_cc; ++ia) {
                    const std::size_t ca = ctrl_cols[ia];
                    const double wa = s.rate_weights[rj][ca];
                    if (wa == 0.0) continue;
                    const double pa = s.rate_precision[rj].at_upper(ca, ca);
                    const double sqrt_pa = std::sqrt(pa);
                    cl_idx[0u] = ca;
                    const double ua = wa / pa;
                    cl_u[0u] = ua;
                    double u_max = std::fabs(ua);
                    std::size_t m_cl = 1u;
                    for (std::size_t ib = 0u; ib < n_cc; ++ib) {
                        if (ib == ia) continue;
                        const std::size_t cb = ctrl_cols[ib];
                        const double wb = s.rate_weights[rj][cb];
                        if (wb == 0.0) continue;
                        const std::size_t lo = (ca < cb) ? ca : cb;
                        const std::size_t hi = (ca < cb) ? cb : ca;
                        const double pab = s.rate_precision[rj].at_upper(lo, hi);
                        const bool same_sign = (wa > 0.0 && wb > 0.0) || (wa < 0.0 && wb < 0.0);
                        if ((same_sign && pab >= 0.0) || (!same_sign && pab <= 0.0)) continue;
                        const double pb = s.rate_precision[rj].at_upper(cb, cb);
                        if (std::fabs(pab) >= 0.15 * sqrt_pa * std::sqrt(pb)) {
                            cl_idx[m_cl] = cb;
                            const double ub = wb / pb;
                            cl_u[m_cl] = ub;
                            const double aub = std::fabs(ub);
                            if (aub > u_max) u_max = aub;
                            ++m_cl;
                        }
                    }
                    if (m_cl >= 2u && u_max > 0.0 && numeric::is_finite(u_max)) {
                        double num = 0.0;
                        double v2 = 0.0;
                        double q = 0.0;
                        for (std::size_t ii = 0u; ii < m_cl; ++ii) {
                            const std::size_t ci = cl_idx[ii];
                            const double vi = cl_u[ii] / u_max;
                            num += vi * s.rate_weights[rj][ci];
                            v2 += vi * vi;
                            q += vi * vi * s.rate_precision[rj].at_upper(ci, ci);
                            for (std::size_t ij = ii + 1u; ij < m_cl; ++ij) {
                                const std::size_t cj = cl_idx[ij];
                                const double vj = cl_u[ij] / u_max;
                                const std::size_t lo = (ci < cj) ? ci : cj;
                                const std::size_t hi = (ci < cj) ? cj : ci;
                                q += 2.0 * vi * vj * s.rate_precision[rj].at_upper(lo, hi);
                            }
                        }
                        if (q > 0.0 && numeric::is_finite(q) && numeric::is_finite(num) &&
                            q < 0.5 * p0 * v2) {
                            const double z_cl = num / (sig_n * std::sqrt(q));
                            if (z_cl > max_z) max_z = z_cl;
                        }
                    }
                }
            }
            if (max_z > 6.0) {
                double ctrl_trust = (max_z >= 8.0) ? 1.0 : ((max_z - 6.0) / 2.0);
                const double err_frac = s.shadow_err[rj] / span_j;
                if (err_frac > 0.15) {
                    ctrl_trust *= (0.25 - err_frac) / 0.10;
                }
                if (ctrl_trust > trust) trust = ctrl_trust;
            }
        }
    }
    return trust;
}

template <auto Cfg>
inline void step(
    std::span<const double, Cfg.capacity> safe,
    std::int64_t t,
    const EnsembleHot<Cfg>& base,
    FusionHot<Cfg>& s,
    const double* learn_weights = nullptr
) noexcept {
    constexpr std::size_t D = Cfg.capacity;
    constexpr std::size_t NF_R = Cfg.fusion_rate_features();
    constexpr std::size_t OWN_POS = NF_R - 1u;
    constexpr std::size_t NF_E = Cfg.fusion_eq_features();
    constexpr std::size_t RING = Cfg.fusion_ring_span;
    constexpr double ln2 = 0.693147180559945309417232121458176568;

    const double forget_r = std::exp(-ln2 / kRateHalfLife);
    const double forget_e = std::exp(-ln2 / kEqHalfLife);

    // 1. Initialize newly seen channels, re-anchor ring after long silence gaps,
    //    and build live cross-channel state
    std::array<double, D> live{};
    std::array<bool, D> fresh_real{};
    for (std::size_t j = 0; j < D; ++j) {
        const double v = safe[j];
        if (numeric::is_finite(v)) {
            if (!numeric::is_finite(s.xhat[j])) {
                s.xhat[j] = v;
                s.last_obs[j] = v;
                s.last_time[j] = t;
            } else if (s.last_time[j] >= 0 && (t - s.last_time[j]) > kVelLag) {
                // Stale silent-extrapolation ring entries would fake a velocity on return.
                const std::int64_t lt_j = s.last_time[j];
                for (std::size_t sl = 0; sl < RING; ++sl) {
                    if (s.ring_stamps[sl] > lt_j) s.ring[sl][j] = v;
                }
            }
        }
        live[j] = numeric::is_finite(v) ? v : s.xhat[j];
        if (!base.is_binary(j) && base.role(j) != ChannelRole::Control && numeric::is_finite(live[j])) {
            fresh_real[j] = numeric::is_finite(v) ||
                            (s.last_time[j] >= 0 && (t - s.last_time[j]) <= kFreshAge);
        }
    }

    // Precompute normalized levels, 10-min real velocities, and lagged binary duty cycles
    const std::int64_t prev_t = t - kVelLag;
    const std::size_t prev_slot = static_cast<std::size_t>(prev_t) % RING;
    const bool has_prev = (prev_t >= 0) && (s.ring_stamps[prev_slot] == prev_t);

    std::array<double, D> z_all{};
    std::array<double, D> ze_all{};
    std::array<double, D> dz_all{};
    std::array<double, D> blag_all{};
    std::array<double, D> feat_scale{};
    std::array<double, D> asinh_knee{};
    compute_channel_feature_scales<Cfg>(base, feat_scale, asinh_knee);
    std::array<double, D> exo_expand_ch{};
    for (std::size_t j = 0; j < D; ++j) {
        const double lv = live[j];
        if (base.is_binary(j)) {
            double bsum = 0.0;
            std::size_t bcnt = 0;
            for (std::int64_t lag = kBinLagLo; lag <= kBinLagHi; ++lag) {
                const std::int64_t at = t - lag;
                if (at >= 0) {
                    const std::size_t sl = static_cast<std::size_t>(at) % RING;
                    if (s.ring_stamps[sl] == at && numeric::is_finite(s.ring[sl][j])) {
                        bsum += s.ring[sl][j];
                        ++bcnt;
                    }
                }
            }
            blag_all[j] = (bcnt > 0u) ? (bsum / static_cast<double>(bcnt))
                                      : (numeric::is_finite(lv) ? lv : 0.0);
        } else if (numeric::is_finite(base.first[j]) && base.scale[j] > 0.0) {
            const double sc_j_raw = base.scale[j];
            const double fi_j_raw = base.first[j];
            const ChannelRole rj_feat = base.role(j);
            const bool has_lohi_j =
                numeric::is_finite(base.low[j]) && numeric::is_finite(base.high[j]);
            const double fs_j = feat_scale[j];
            const double knee_j = asinh_knee[j];
            if (numeric::is_finite(lv)) {
                if (rj_feat == ChannelRole::Control) {
                    z_all[j] = 3.0 * std::asinh(
                        numeric::normalized_delta(lv, fi_j_raw, fs_j) / 3.0
                    );
                    ze_all[j] = 0.0;
                    if (has_prev && numeric::is_finite(s.ring[prev_slot][j])) {
                        dz_all[j] = std::asinh(
                            numeric::normalized_delta(lv, s.ring[prev_slot][j], fs_j)
                        );
                    }
                } else {
                    const double u_j = numeric::normalized_delta(lv, fi_j_raw, fs_j);
                    z_all[j] = (knee_j / 3.0) * std::asinh(u_j / knee_j);
                    const double eq_sc_j = (rj_feat == ChannelRole::Exogenous) ? fs_j : sc_j_raw;
                    const double ze = numeric::normalized_delta(lv, fi_j_raw, eq_sc_j) / 3.0;
                    ze_all[j] = numeric::clamp_d(ze, -kEqLinCap, kEqLinCap);
                    if (has_prev && numeric::is_finite(s.ring[prev_slot][j])) {
                        const double dz_raw = std::asinh(
                            numeric::normalized_delta(lv, s.ring[prev_slot][j], fs_j)
                        );
                        if (rj_feat == ChannelRole::Exogenous &&
                            has_lohi_j &&
                            fs_j > sc_j_raw &&
                            ((lv >= base.high[j] && dz_raw > 0.0) ||
                             (lv <= base.low[j] && dz_raw < 0.0))) {
                            const double ad = std::fabs(dz_raw);
                            exo_expand_ch[j] = ad;
                            if (ad > kExoExpandGate) {
                                z_all[j] = 0.0;
                                dz_all[j] = 0.0;
                            } else {
                                dz_all[j] = dz_raw;
                            }
                        } else {
                            dz_all[j] = dz_raw;
                        }
                    }
                }
            }
        }
    }

    std::array<double, NF_R> phi_r{};
    std::array<double, NF_E> phi_e{};

    // 2. Update each channel
    for (std::size_t j = 0; j < D; ++j) {
        const double v = safe[j];
        const ChannelRole role_j = base.role(j);
        if (base.is_binary(j) || role_j == ChannelRole::Control) {
            if (numeric::is_finite(v)) {
                s.xhat[j] = v;
                s.last_obs[j] = v;
                s.last_time[j] = t;
            }
            continue;
        }
        if (!numeric::is_finite(s.xhat[j]) || !numeric::is_finite(base.first[j]) || base.scale[j] <= 0.0) {
            continue;
        }
        const std::uint8_t rj = base.real_slot(j);
        if (rj == kInvalidSlot) continue;

        const double sc_j = base.scale[j];
        const double fs_j = feat_scale[j];
        const double ps_j = (role_j == ChannelRole::Exogenous) ? fs_j : sc_j;
        const double knee_j = asinh_knee[j];
        const double fi_j = base.first[j];
        const double xh_j = s.xhat[j];
        const bool has_lohi = numeric::is_finite(base.low[j]) && numeric::is_finite(base.high[j]);
        const double rng_j = has_lohi ? (base.high[j] - base.low[j]) : 0.0;
        const double span_j = (rng_j > sc_j) ? rng_j : sc_j;

        bool has_ctrl_driver = false;
        double ctrl_cap_n = 0.0;
        double max_ctrl_gain = 0.0;
        for (std::size_t k = 0; k < D; ++k) {
            if (k != j &&
                base.role(k) == ChannelRole::Control &&
                can_drive(ChannelRole::Control, role_j) &&
                s.allows_input(j, k) &&
                numeric::is_finite(live[k])) {
                has_ctrl_driver = true;
                const double w1 = s.rate_weights[rj][1u + k];
                const double w2 = s.rate_weights[rj][1u + D + k];
                ctrl_cap_n += std::fabs(w1) + std::fabs(w2);
                double g_k = std::fabs(w1 + w2);
                if (std::fabs(w1) > g_k) g_k = std::fabs(w1);
                if (std::fabs(w2) > g_k) g_k = std::fabs(w2);
                if (g_k > max_ctrl_gain) max_ctrl_gain = g_k;
            }
        }
        ctrl_cap_n *= kCtrlCapGain;
        const double span_n = numeric::is_finite(span_j)
                                  ? (span_j / sc_j)
                                  : numeric::normalized_delta(base.high[j], base.low[j], sc_j);
        double max_span_cap = 0.5 * span_n;
        if (max_span_cap < kMaxRateScale) max_span_cap = kMaxRateScale;
        double speed_cap_n = 3.5 * s.step_speed[rj];
        if (speed_cap_n < kMaxRateScale) speed_cap_n = kMaxRateScale;
        if (speed_cap_n > max_span_cap) speed_cap_n = max_span_cap;
        if (speed_cap_n > kMaxRateCap) speed_cap_n = kMaxRateCap;
        double rate_cap_n = (ctrl_cap_n > speed_cap_n) ? ctrl_cap_n : speed_cap_n;
        if (rate_cap_n > max_span_cap) rate_cap_n = max_span_cap;
        if (rate_cap_n > kMaxRateCap) rate_cap_n = kMaxRateCap;

        phi_r[0] = 1.0;
        phi_e[0] = 1.0;
        std::size_t n_fresh_other = 0u;
        std::size_t n_other_real = 0u;
        for (std::size_t k = 0; k < D; ++k) {
            const ChannelRole role_k = base.role(k);
            if (k == j || !numeric::is_finite(live[k]) || !can_drive(role_k, role_j) ||
                !s.allows_input(j, k)) {
                phi_r[1u + k] = 0.0;
                phi_r[1u + D + k] = 0.0;
                phi_e[1u + k] = 0.0;
                continue;
            }
            const double lv = live[k];
            if (base.is_binary(k)) {
                phi_r[1u + k] = lv;
                phi_r[1u + D + k] = blag_all[k];
                phi_e[1u + k] = 0.0;
            } else if (role_k == ChannelRole::Control) {
                phi_r[1u + k] = z_all[k];
                phi_r[1u + D + k] = dz_all[k];
                phi_e[1u + k] = 0.0;
            } else {
                ++n_other_real;
                if (fresh_real[k]) ++n_fresh_other;
                if (numeric::is_finite(base.first[k]) && base.scale[k] > 0.0) {
                    const double ps_k =
                        (role_k == ChannelRole::Exogenous) ? feat_scale[k] : base.scale[k];
                    const double fi_k = base.first[k];
                    if (std::fabs(fi_k - fi_j) <= 10.0 * ps_j &&
                        ps_k <= 5.0 * ps_j &&
                        ps_j <= 5.0 * ps_k) {
                        phi_r[1u + k] =
                            std::asinh(numeric::normalized_delta(lv, xh_j, ps_j)) / 3.0;
                    } else {
                        phi_r[1u + k] = z_all[k];
                    }
                } else {
                    phi_r[1u + k] = 0.0;
                }
                phi_r[1u + D + k] = dz_all[k];
                phi_e[1u + k] = ze_all[k];
            }
        }
        phi_r[OWN_POS] = (knee_j / 3.0) *
                         std::asinh(numeric::normalized_delta(xh_j, fi_j, fs_j) / knee_j);

        double rate = 0.0;
        if (s.rate_labels[rj] >= kWarmLabels) {
            double acc = 0.0;
            for (std::size_t k = 0; k < NF_R; ++k) {
                double wk = s.rate_weights[rj][k];
                if (k == OWN_POS && wk > -kMinDamp) wk = -kMinDamp;
                acc += wk * phi_r[k];
            }
            rate = acc * sc_j;
            const double cap = rate_cap_n * sc_j;
            rate = numeric::clamp_d(rate, -cap, cap);
        }

        double z_eq = xh_j;
        bool has_eq = false;
        double pred_e = 0.0;
        if (s.eq_labels[rj] >= kWarmLabels && n_fresh_other >= 1u) {
            double se = numeric::dot_fixed<NF_E>(s.eq_weights[rj].data(), phi_e.data());
            se = numeric::clamp_d(se, -kEqLinCap, kEqLinCap);
            pred_e = se;
            z_eq = numeric::physical_value(fi_j, sc_j, se * 3.0);
            has_eq = true;
        }

        for (std::size_t k = 0; k < NF_R; ++k) s.phi_acc[rj][k] += phi_r[k];
        s.dt_acc[rj] += 1;

        double lo_mult = 1.0;
        double hi_mult = 1.0;
        if (has_lohi && rng_j > 0.0 && s.rate_labels[rj] >= kWarmLabels &&
            numeric::is_finite(s.obs_mean[rj])) {
            const double pos = numeric::clamp_d((s.obs_mean[rj] - base.low[j]) / rng_j, 0.0, 1.0);
            lo_mult = numeric::clamp_d((pos - kPosLoTight) / kPosBlendSpan, kMinBoundMult, 1.0);
            hi_mult = numeric::clamp_d((kPosHiTight - pos) / kPosBlendSpan, kMinBoundMult, 1.0);
        }
        const double lo_b = numeric::is_finite(base.low[j]) ? (base.low[j] - 4.0 * sc_j * lo_mult)
                                                            : (xh_j - 4.0 * sc_j);
        const double hi_b = numeric::is_finite(base.high[j]) ? (base.high[j] + 4.0 * sc_j * hi_mult)
                                                             : (xh_j + 4.0 * sc_j);

        double eq_pull = 0.0;
        double eq_skill = 0.0;
        if (has_eq) {
            z_eq = numeric::clamp_d(z_eq, lo_b, hi_b);
            if (s.eq_mad[rj] > 1e-6) {
                eq_skill = numeric::clamp_d(1.0 - s.eq_err[rj] / s.eq_mad[rj], 0.0, 1.0);
            } else if (s.eq_labels[rj] < 15) {
                eq_skill = 0.5;
            }
            const double step_frac = (s.step_speed[rj] * sc_j) / span_j;
            double speed_ratio = step_frac / kRefStepFrac;
            if (speed_ratio < 1.0) speed_ratio = 1.0;
            const double cadence_pull = kEqPull * speed_ratio * eq_skill;
            const double fresh_frac =
                (n_other_real > 0u)
                    ? (static_cast<double>(n_fresh_other) / static_cast<double>(n_other_real))
                    : 1.0;
            double high_skill = (eq_skill - kSkillBoostLo) / (1.0 - kSkillBoostLo);
            if (high_skill < 0.0) high_skill = 0.0;
            const double skill_pull =
                kEqPull * eq_skill + 0.22 * high_skill * high_skill * fresh_frac * fresh_frac;
            eq_pull = (cadence_pull > skill_pull) ? cadence_pull : skill_pull;
            if (eq_pull > kEqPullMax) eq_pull = kEqPullMax;

            double ctrl_w = 0.0;
            double other_w = 0.0;
            for (std::size_t k = 0; k < D; ++k) {
                const ChannelRole role_k = base.role(k);
                if (k == j || !can_drive(role_k, role_j) || !s.allows_input(j, k)) continue;
                const double w_mag = std::fabs(s.rate_weights[rj][1u + k]) +
                                     std::fabs(s.rate_weights[rj][1u + D + k]);
                if (role_k == ChannelRole::Control) {
                    ctrl_w += w_mag;
                } else {
                    other_w += w_mag;
                }
            }
            const double tot_w = ctrl_w + other_w;
            const double ctrl_frac = (tot_w > 1e-9) ? (ctrl_w / tot_w) : 0.0;
            double unactuated = 1.0 - ctrl_frac / kActGuard;
            if (unactuated > 0.0 && eq_skill > 0.55) {
                if (unactuated > 1.0) unactuated = 1.0;
                double eq_hi = (eq_skill - 0.55) / 0.35;
                if (eq_hi > 1.0) eq_hi = 1.0;
                double eq_adv = 0.0;
                if (s.shadow_count[rj] >= kShadowWarm && s.shadow_err[rj] > 1e-9) {
                    const double eq_mae_phys = 3.0 * sc_j * s.eq_err[rj];
                    const double adv = 1.0 - eq_mae_phys / s.shadow_err[rj];
                    if (adv > 0.0) eq_adv = (adv > 1.0) ? 1.0 : adv;
                }
                double static_pull =
                    unactuated * (fresh_frac * fresh_frac) *
                    (0.90 * eq_hi * eq_hi + 0.35 * eq_adv * eq_skill);
                if (static_pull > kStaticPullMax) static_pull = kStaticPullMax;
                if (static_pull > eq_pull) eq_pull = static_pull;
            }
        }

        if (numeric::is_finite(v)) {
            const double vf = v;
            double lw_caller = (learn_weights == nullptr) ? 1.0 : learn_weights[j];
            if (!(lw_caller > 0.0)) lw_caller = 0.0; // NaN or <= 0: frozen (matches Python)
            const std::int64_t dt = s.dt_acc[rj];
            if (dt > kMaxTrainDt) {
                s.dist_cusum_pos[rj] = 0.0;
                s.dist_cusum_neg[rj] = 0.0;
            }
            double p_new = s.dist_prob[rj];
            bool relax_rate_cap = false;
            bool mixed_onset = false;
            bool nov_hold = false;

            // Online sticky 0/1 disturbance switching filter + signed CUSUM (pre-update, zero leakage)
            if (role_j == ChannelRole::State &&
                s.rate_labels[rj] >= kWarmLabels &&
                s.shadow_count[rj] >= kShadowWarm &&
                dt >= 1 && dt <= kMaxTrainDt &&
                numeric::is_finite(s.last_obs[j])) {
                const double dtf_d = static_cast<double>(dt);
                const double avg_rate_n_d = numeric::normalized_rate(vf, s.last_obs[j], dt, sc_j);
                const double obs_rate_n = numeric::clamp_d(avg_rate_n_d, -rate_cap_n, rate_cap_n);
                std::array<double, NF_R> avg_phi_d{};
                for (std::size_t k = 0; k < NF_R; ++k) avg_phi_d[k] = s.phi_acc[rj][k] / dtf_d;
                double pred_rate_n = 0.0;
                for (std::size_t k = 0; k < NF_R; ++k) {
                    double wk = s.rate_weights[rj][k];
                    if (k == OWN_POS && wk > -kMinDamp) wk = -kMinDamp;
                    pred_rate_n += wk * avg_phi_d[k];
                }
                pred_rate_n = numeric::clamp_d(pred_rate_n, -rate_cap_n, rate_cap_n);
                const double dist_unit = (sc_j > numeric::kLearningLimit) ? sc_j : 1.0;
                const double dist_sc = sc_j / dist_unit;
                const double innov = (obs_rate_n - pred_rate_n) * dist_sc;
                const double abs_innov = std::fabs(innov);
                double scale_floor = kDistScaleSpeedFraction * s.step_speed[rj] * dist_sc;
                const double capped_ctrl_gain =
                    (max_ctrl_gain > rate_cap_n) ? rate_cap_n : max_ctrl_gain;
                const double ctrl_scale_floor =
                    kDistScaleCtrlFraction * capped_ctrl_gain * dist_sc;
                if (ctrl_scale_floor > scale_floor) scale_floor = ctrl_scale_floor;
                if (kDistScaleFloor * dist_sc > scale_floor) {
                    scale_floor = kDistScaleFloor * dist_sc;
                }
                if (s.dist_count[rj] == 0) {
                    const double init_sc = (abs_innov > scale_floor) ? abs_innov : scale_floor;
                    s.dist_scale[rj] = numeric::min_d(numeric::kF64Max, init_sc * dist_unit);
                    s.dist_count[rj] = 1;
                } else {
                    double sigma0 = s.dist_scale[rj] / dist_unit;
                    if (scale_floor > sigma0) sigma0 = scale_floor;
                    const double tol_abs = kDistPredRateTol * std::fabs(pred_rate_n * dist_sc);
                    sigma0 = numeric::safe_hypot(sigma0, tol_abs);
                    const double p_prev = s.dist_prob[rj];
                    double r_u = active_ctrl_novelty(
                        s.rate_precision[rj], avg_phi_d, j, D, [&](std::size_t k) {
                            return base.role(k) == ChannelRole::Control &&
                                   can_drive(ChannelRole::Control, role_j) &&
                                   s.allows_input(j, k);
                        }
                    );
                    if (p_prev < 0.5) {
                        const double r_u_off = inactive_binary_ctrl_novelty<Cfg>(
                            s, base, avg_phi_d, feat_scale, asinh_knee, j, rj, role_j
                        );
                        if (r_u_off > 0.0) {
                            const double r_u_off_sd = std::sqrt(r_u_off);
                            if (r_u_off_sd > r_u) r_u = r_u_off_sd;
                        }
                    }
                    if (r_u > 0.0) {
                        double ep_j = max_ctrl_gain * dist_sc;
                        const double pr_abs = std::fabs(pred_rate_n * dist_sc);
                        if (pr_abs > ep_j) ep_j = pr_abs;
                        const double sp2 = 2.0 * s.step_speed[rj] * dist_sc;
                        if (sp2 > ep_j) ep_j = sp2;
                        const double spn = 0.01 * (numeric::is_finite(span_j) ? (span_j / dist_unit)
                                                                              : (span_n * dist_sc));
                        if (spn > ep_j) ep_j = spn;
                        const double sig_nov = kCtrlNoveltyGain * ep_j * r_u;
                        sigma0 = numeric::safe_hypot(sigma0, sig_nov);
                        nov_hold = r_u > kCtrlNoveltyHold;
                    }
                    double exo_expand = 0.0;
                    for (std::size_t k = 0; k < D; ++k) {
                        if (base.role(k) == ChannelRole::Exogenous &&
                            can_drive(ChannelRole::Exogenous, role_j) &&
                            s.allows_input(j, k)) {
                            const double ad = exo_expand_ch[k];
                            if (ad > exo_expand) exo_expand = ad;
                        }
                    }
                    if (exo_expand > 0.0) {
                        double ep_e = 2.0 * s.step_speed[rj] * dist_sc;
                        const double spn_e = 0.01 * (numeric::is_finite(span_j) ? (span_j / dist_unit)
                                                                                : (span_n * dist_sc));
                        if (spn_e > ep_e) ep_e = spn_e;
                        const double sig_exo = kExoExpandGain * ep_e * exo_expand;
                        sigma0 = numeric::safe_hypot(sigma0, sig_exo);
                        if (exo_expand > kCtrlNoveltyHold) nov_hold = true;
                    }
                    if (p_prev < 0.5) {
                        const double p0 = s.rate_precision[rj].at_upper(1u + j, 1u + j);
                        if (p0 > 1e-12) {
                            std::array<double, NF_R> dphi_ctrl{};
                            double norm2 = 0.0;
                            for (std::size_t k = 0; k < D; ++k) {
                                if (base.role(k) == ChannelRole::Control &&
                                    can_drive(ChannelRole::Control, role_j) &&
                                    s.allows_input(j, k)) {
                                    const double diff_c = base.is_binary(k)
                                        ? (avg_phi_d[1u + k] - avg_phi_d[1u + D + k])
                                        : avg_phi_d[1u + D + k];
                                    if (std::fabs(diff_c) > 1e-6) {
                                        dphi_ctrl[1u + k] = diff_c;
                                        norm2 += diff_c * diff_c;
                                    }
                                }
                            }
                            if (norm2 > 1e-12) {
                                const double q_ctrl = s.rate_precision[rj].quad_form(dphi_ctrl.data());
                                if (q_ctrl > 0.0) {
                                    const double q_norm = q_ctrl / p0;
                                    const double sig_vis =
                                        kDistCtrlVisGain * s.step_speed[rj] * dist_sc * std::sqrt(q_norm);
                                    sigma0 = numeric::safe_hypot(sigma0, sig_vis);
                                    const double novelty_floor = kDistCtrlNovelty * norm2;
                                    const double excess = q_norm - novelty_floor;
                                    if (excess > 0.0) {
                                        control_onset<NF_R>(
                                            s.rate_precision[rj],
                                            s.rate_weights[rj],
                                            dphi_ctrl,
                                            p0,
                                            novelty_floor,
                                            relax_rate_cap,
                                            mixed_onset
                                        );
                                        const double novel_cap_n =
                                            (max_span_cap > kMaxRateCap) ? kMaxRateCap : max_span_cap;
                                        const double sig_epi =
                                            kDistCtrlEpiGain * dist_sc * novel_cap_n * std::sqrt(excess);
                                        sigma0 = numeric::safe_hypot(sigma0, sig_epi);
                                    }
                                }
                            }
                        }
                    }
                    // Two-sided signed CUSUM on the innovation relative to its slow reference
                    const double z_in = numeric::clamp_d(
                        (innov - s.dist_bias[rj] / dist_unit) / sigma0,
                        -kDistCusumZCap,
                        kDistCusumZCap
                    );
                    double c_pos = s.dist_cusum_pos[rj] + (z_in - kDistCusumSlack);
                    if (c_pos < 0.0) {
                        c_pos = 0.0;
                    } else if (c_pos > kDistCusumCap) {
                        c_pos = kDistCusumCap;
                    }
                    double c_neg = s.dist_cusum_neg[rj] + (-z_in - kDistCusumSlack);
                    if (c_neg < 0.0) {
                        c_neg = 0.0;
                    } else if (c_neg > kDistCusumCap) {
                        c_neg = kDistCusumCap;
                    }
                    s.dist_cusum_pos[rj] = c_pos;
                    s.dist_cusum_neg[rj] = c_neg;
                    double c_max = (c_pos >= c_neg) ? c_pos : c_neg;
                    double c_sign = (c_pos >= c_neg) ? 1.0 : -1.0;
                    bool cusum_active = c_max >= kDistCusumAlarm;

                    // Native stuck-flatline disagreement with high-skill peer equilibrium
                    bool flat_disagree = false;
                    if (dt == 1 &&
                        has_eq &&
                        eq_skill >= kDistFlatMinEqSkill &&
                        vf == s.last_obs[j] &&
                        t >= static_cast<std::int64_t>(RING) - 2) {
                        const double avf = std::fabs(vf);
                        const double tol_fl = 1e-12 * ((avf > sc_j) ? avf : sc_j);
                        bool flat_ring = true;
                        for (std::int64_t lag_fl = 1;
                             lag_fl < static_cast<std::int64_t>(RING) - 1;
                             ++lag_fl) {
                            const std::int64_t at_fl = t - lag_fl;
                            const std::size_t sl_fl = static_cast<std::size_t>(at_fl) % RING;
                            if (s.ring_stamps[sl_fl] != at_fl ||
                                !(std::fabs(s.ring[sl_fl][j] - vf) <= tol_fl)) {
                                flat_ring = false;
                                break;
                            }
                        }
                        if (flat_ring && numeric::is_finite(z_eq)) {
                            const double flat_err_n =
                                std::fabs(numeric::normalized_delta(vf, z_eq, sc_j));
                            double flat_thresh_n = kDistFlatEqMult * (3.0 * s.eq_err[rj]);
                            const double span_floor_n = kDistFlatSpanFrac * span_n;
                            if (span_floor_n > flat_thresh_n) flat_thresh_n = span_floor_n;
                            if (numeric::is_finite(flat_err_n) &&
                                numeric::is_finite(flat_thresh_n) &&
                                flat_err_n > flat_thresh_n) {
                                flat_disagree = true;
                                c_sign = (vf >= z_eq) ? 1.0 : -1.0;
                                if (c_sign > 0.0) {
                                    if (c_pos < kDistCusumAlarm) c_pos = kDistCusumAlarm;
                                    s.dist_cusum_pos[rj] = c_pos;
                                } else {
                                    if (c_neg < kDistCusumAlarm) c_neg = kDistCusumAlarm;
                                    s.dist_cusum_neg[rj] = c_neg;
                                }
                                c_max = (c_pos >= c_neg) ? c_pos : c_neg;
                                cusum_active = true;
                            }
                        }
                    }

                    // Quantization dither: the value exactly revisits a level held inside the
                    // velocity ring (older than the previous observation).
                    bool revisit = false;
                    if (vf != s.last_obs[j]) {
                        const double tol_rv = 1e-9 * sc_j;
                        for (std::int64_t lag_rv = dt + 1; lag_rv < static_cast<std::int64_t>(RING); ++lag_rv) {
                            const std::int64_t at_rv = t - lag_rv;
                            if (at_rv < 0) break;
                            const std::size_t sl_rv = static_cast<std::size_t>(at_rv % static_cast<std::int64_t>(RING));
                            if (s.ring_stamps[sl_rv] == at_rv && std::fabs(s.ring[sl_rv][j] - vf) <= tol_rv) {
                                revisit = true;
                                break;
                            }
                        }
                    }

                    const double sigma1 = 2.0 * sigma0;
                    const double p_prior = numeric::clamp_d(
                        p_prev * kDistPStayOn + (1.0 - p_prev) * kDistPOnset, 1e-6, 1.0 - 1e-6
                    );
                    double d_hat = s.dist_drift[rj] / dist_unit;
                    if (cusum_active && p_prev < 0.5 && d_hat * c_sign <= 0.0) {
                        d_hat = (innov * c_sign > 0.0) ? innov : 0.0;
                    } else if (p_prev < 0.1 && abs_innov > 2.5 * sigma0 && innov * d_hat <= 0.0) {
                        d_hat = 0.5 * innov;
                    }
                    const double ll0 = -std::log(2.0 * sigma0) - abs_innov / sigma0;
                    double ll1 = 0.0;
                    if (!cusum_active && abs_innov <= 2.2 * sigma0 && p_prev < 0.5) {
                        ll1 = -std::log(2.0 * sigma1) - abs_innov / sigma1 - 2.5;
                    } else {
                        double d_cand = 0.0;
                        bool oppose_dither = false;
                        if (p_prev >= 0.5) {
                            const double d_mag = std::fabs(d_hat);
                            if (d_mag < 1.5 * sigma0) {
                                const double d_sign =
                                    (d_hat > 0.0 || (d_hat == 0.0 && innov >= 0.0)) ? 1.0 : -1.0;
                                d_cand = d_sign * 1.5 * sigma0;
                            } else {
                                d_cand = d_hat;
                            }
                            if (!cusum_active && d_hat * innov < 0.0 &&
                                abs_innov > 1.5 * sigma0) {
                                oppose_dither = true;
                            }
                        } else if (revisit && p_prev >= 0.10) {
                            d_cand = d_hat;
                            if (!cusum_active && d_hat * innov <= 0.0) oppose_dither = true;
                        } else if (!revisit && p_prev >= 0.15 && d_hat * innov > 0.0) {
                            d_cand = d_hat;
                        } else {
                            d_cand = cusum_active ? d_hat : (0.7 * innov);
                        }
                        if (oppose_dither) {
                            ll1 = -std::log(2.0 * sigma1) - std::fabs(innov - d_cand) / sigma0;
                        } else {
                            ll1 = -std::log(2.0 * sigma1) - std::fabs(innov - d_cand) / sigma1;
                        }
                        if (p_prev < 0.5 && !cusum_active) {
                            ll1 -= 1.5;
                        }
                    }
                    double llr = ll1 - ll0;
                    if (((cusum_active && p_prev < 0.5) || flat_disagree) && llr < 1.75) {
                        llr = 1.75;
                    }
                    const double llr_hi = (p_prev < 0.5) ? 1.75 : 3.5;
                    llr = numeric::clamp_d(llr, -4.0, llr_hi);
                    const double diff = numeric::clamp_d(
                        (std::log(1.0 - p_prior) - std::log(p_prior)) - llr, -40.0, 40.0
                    );
                    p_new = 1.0 / (1.0 + std::exp(diff));
                    s.dist_prob[rj] = p_new;
                    if (p_prev >= 0.5 && p_new < 0.5) {
                        s.dist_cusum_pos[rj] = 0.0;
                        s.dist_cusum_neg[rj] = 0.0;
                    }
                    const double drift = (p_new >= 0.15)
                                             ? ((1.0 - kDistDriftAlpha) * d_hat + kDistDriftAlpha * innov)
                                             : (kDistDriftDecay * d_hat);
                    s.dist_drift[rj] =
                        numeric::clamp_d(drift * dist_unit, -numeric::kF64Max, numeric::kF64Max);
                    // Freeze the noise scale while a disturbance is believed or a CUSUM excursion
                    // builds toward alarm, so a slow ramp cannot inflate the scale and hide itself.
                    if (p_new < 0.5 && c_max < 0.5 * kDistCusumAlarm && lw_caller > 0.0) {
                        const double sc_in = (abs_innov <= kDistScaleClip * sigma0)
                                                 ? abs_innov
                                                 : (kDistScaleClip * sigma0);
                        const double cur_dist_sc = s.dist_scale[rj] / dist_unit;
                        double r_lo = vf;
                        double r_hi = vf;
                        for (std::size_t rs = 0; rs < RING; ++rs) {
                            const double rv = s.ring[rs][j];
                            if (numeric::is_finite(rv)) {
                                if (rv < r_lo) r_lo = rv;
                                if (rv > r_hi) r_hi = rv;
                            }
                        }
                        if ((r_hi - r_lo) > 0.0 || sc_in > cur_dist_sc) {
                            const double cur_sc = (1.0 - kDistScaleAlpha) * cur_dist_sc +
                                                  kDistScaleAlpha * sc_in;
                            const double next_sc = (cur_sc > scale_floor) ? cur_sc : scale_floor;
                            s.dist_scale[rj] = numeric::min_d(numeric::kF64Max, next_sc * dist_unit);
                        }
                    }
                    // Slow CUSUM reference freeze against frog-boiling slow drift
                    const double b_cur = s.dist_bias[rj] / dist_unit;
                    if (p_new < 0.5 &&
                        (c_max < 0.25 * kDistCusumAlarm || b_cur * c_sign < 0.0) &&
                        !nov_hold &&
                        lw_caller > 0.0) {
                        double b_in = innov;
                        if (b_in > kDistBiasClip * sigma0) {
                            b_in = kDistBiasClip * sigma0;
                        } else if (b_in < -kDistBiasClip * sigma0) {
                            b_in = -kDistBiasClip * sigma0;
                        }
                        double bias = (1.0 - kDistBiasAlpha) * b_cur + kDistBiasAlpha * b_in;
                        if (c_max >= 0.25 * kDistCusumAlarm && bias * c_sign > 0.0) {
                            bias = 0.0;
                        }
                        s.dist_bias[rj] =
                            numeric::clamp_d(bias * dist_unit, -numeric::kF64Max, numeric::kF64Max);
                    }
                    s.dist_count[rj] += 1;
                }
            }
            const double auto_lw = disturbance_learning_weight(p_new);
            const double eff_lw = lw_caller * auto_lw;

            // Live shadow-blackout validation before RLS update
            if (eff_lw > 0.0 && s.rate_labels[rj] >= kWarmLabels) {
                const double sh_j = s.shadow_xhat[rj];
                const double sh_a = s.shadow_anchor[rj];
                const std::int64_t sh_age = s.shadow_age[rj];
                if (!numeric::is_finite(sh_j) || !numeric::is_finite(sh_a) || sh_age <= 0) {
                    s.shadow_xhat[rj] = vf;
                    s.shadow_anchor[rj] = vf;
                    s.shadow_age[rj] = 1;
                } else {
                    double sh_acc = 0.0;
                    for (std::size_t k = 0; k < NF_R; ++k) {
                        double wk = s.rate_weights[rj][k];
                        if (k == OWN_POS) {
                            if (wk > -kMinDamp) wk = -kMinDamp;
                            sh_acc += wk * (
                                (knee_j / 3.0) *
                                std::asinh(numeric::normalized_delta(sh_j, fi_j, fs_j) / knee_j)
                            );
                        } else if (k >= 1u && k <= D) {
                            const std::size_t ck = k - 1u;
                            const ChannelRole rck = base.role(ck);
                            const double ps_ck =
                                (rck == ChannelRole::Exogenous) ? feat_scale[ck] : base.scale[ck];
                            if (ck != j &&
                                !base.is_binary(ck) &&
                                rck != ChannelRole::Control &&
                                can_drive(rck, role_j) &&
                                s.allows_input(j, ck) &&
                                numeric::is_finite(live[ck]) &&
                                numeric::is_finite(base.first[ck]) &&
                                base.scale[ck] > 0.0 &&
                                std::fabs(base.first[ck] - fi_j) <= 10.0 * ps_j &&
                                ps_ck <= 5.0 * ps_j &&
                                ps_j <= 5.0 * ps_ck) {
                                sh_acc += wk * (
                                    std::asinh(numeric::normalized_delta(live[ck], sh_j, ps_j)) / 3.0
                                );
                            } else {
                                sh_acc += wk * phi_r[k];
                            }
                        } else {
                            sh_acc += wk * phi_r[k];
                        }
                    }
                    double sh_rate = sh_acc * sc_j;
                    const double cap = rate_cap_n * sc_j;
                    sh_rate = numeric::clamp_d(sh_rate, -cap, cap);
                    double sh_nx = numeric::clamp_d(sh_j + sh_rate, -numeric::kF64Max, numeric::kF64Max);
                    if (has_eq && eq_pull > 0.0) {
                        sh_nx = numeric::linear_value(sh_nx, z_eq, eq_pull);
                    }
                    sh_nx = numeric::clamp_d(sh_nx, lo_b, hi_b);
                    if (sh_age >= kShadowMinAge) {
                        const double err_s = numeric::min_d(numeric::kF64Max, std::fabs(sh_nx - vf));
                        const double frz_s = numeric::min_d(numeric::kF64Max, std::fabs(sh_a - vf));
                        if (s.shadow_count[rj] == 0) {
                            s.shadow_err[rj] = err_s;
                            s.shadow_frz[rj] = frz_s;
                            s.shadow_noise[rj] = err_s;
                        } else {
                            s.shadow_err[rj] = (1.0 - kShadowAlpha) * s.shadow_err[rj] + kShadowAlpha * err_s;
                            s.shadow_frz[rj] = (1.0 - kShadowAlpha) * s.shadow_frz[rj] + kShadowAlpha * frz_s;
                            const double sn = s.shadow_noise[rj];
                            double err_c = err_s;
                            if (sn > 0.0 && s.shadow_count[rj] >= 10 && err_c > kDistScaleClip * sn) {
                                err_c = kDistScaleClip * sn;
                            }
                            if (sn == 0.0) {
                                s.shadow_noise[rj] = err_c;
                            } else {
                                double r_lo = vf;
                                double r_hi = vf;
                                for (std::size_t rs = 0u; rs < RING; ++rs) {
                                    const double rv = s.ring[rs][j];
                                    if (numeric::is_finite(rv)) {
                                        if (rv < r_lo) r_lo = rv;
                                        if (rv > r_hi) r_hi = rv;
                                    }
                                }
                                if ((r_hi - r_lo) > 0.0 || err_c > sn) {
                                    s.shadow_noise[rj] = (1.0 - kDistScaleAlpha) * sn + kDistScaleAlpha * err_c;
                                }
                            }
                        }
                        s.shadow_count[rj] += 1;
                    }
                    if (sh_age >= kShadowHorizon) {
                        s.shadow_xhat[rj] = vf;
                        s.shadow_anchor[rj] = vf;
                        s.shadow_age[rj] = 1;
                    } else {
                        s.shadow_xhat[rj] = sh_nx;
                        s.shadow_age[rj] = sh_age + 1;
                    }
                }
                // Purely observational multi-age shadow-blackout probe (ages 5, 15, 45, 135).
                const double shl_j = s.shadow_long_xhat[rj];
                const std::int64_t shl_age = s.shadow_long_age[rj];
                if (!numeric::is_finite(shl_j) || shl_age <= 0) {
                    s.shadow_long_xhat[rj] = vf;
                    s.shadow_long_age[rj] = 1;
                } else {
                    double shl_acc = 0.0;
                    for (std::size_t k = 0; k < NF_R; ++k) {
                        double wk = s.rate_weights[rj][k];
                        if (k == OWN_POS) {
                            if (wk > -kMinDamp) wk = -kMinDamp;
                            shl_acc += wk * (
                                (knee_j / 3.0) *
                                std::asinh(numeric::normalized_delta(shl_j, fi_j, fs_j) / knee_j)
                            );
                        } else if (k >= 1u && k <= D) {
                            const std::size_t ck = k - 1u;
                            const ChannelRole rck = base.role(ck);
                            const double ps_ck =
                                (rck == ChannelRole::Exogenous) ? feat_scale[ck] : base.scale[ck];
                            if (ck != j &&
                                !base.is_binary(ck) &&
                                rck != ChannelRole::Control &&
                                can_drive(rck, role_j) &&
                                s.allows_input(j, ck) &&
                                numeric::is_finite(live[ck]) &&
                                numeric::is_finite(base.first[ck]) &&
                                base.scale[ck] > 0.0 &&
                                std::fabs(base.first[ck] - fi_j) <= 10.0 * ps_j &&
                                ps_ck <= 5.0 * ps_j &&
                                ps_j <= 5.0 * ps_ck) {
                                shl_acc += wk * (
                                    std::asinh(numeric::normalized_delta(live[ck], shl_j, ps_j)) / 3.0
                                );
                            } else {
                                shl_acc += wk * phi_r[k];
                            }
                        } else {
                            shl_acc += wk * phi_r[k];
                        }
                    }
                    double shl_rate = shl_acc * sc_j;
                    const double cap_l = rate_cap_n * sc_j;
                    shl_rate = numeric::clamp_d(shl_rate, -cap_l, cap_l);
                    const double shl_trust =
                        compute_trust<Cfg>(s, base, j, rj, role_j, sc_j, span_j, true, has_eq);
                    double shl_nx = numeric::clamp_d(
                        shl_j + shl_trust * shl_rate, -numeric::kF64Max, numeric::kF64Max
                    );
                    if (has_eq && eq_pull > 0.0 && shl_trust > 0.0) {
                        shl_nx = numeric::linear_value(shl_nx, z_eq, shl_trust * eq_pull);
                    }
                    shl_nx = numeric::clamp_d(shl_nx, lo_b, hi_b);
                    for (std::size_t ai = 0; ai < kNumShadowAges; ++ai) {
                        if (shl_age == kShadowAges[ai]) {
                            const double err_l = numeric::min_d(numeric::kF64Max, std::fabs(shl_nx - vf));
                            if (s.shadow_age_count[rj][ai] == 0) {
                                s.shadow_age_err[rj][ai] = err_l;
                            } else {
                                s.shadow_age_err[rj][ai] =
                                    (1.0 - kShadowAgeAlpha) * s.shadow_age_err[rj][ai] +
                                    kShadowAgeAlpha * err_l;
                            }
                            s.shadow_age_count[rj][ai] += 1;
                            break;
                        }
                    }
                    if (shl_age >= kShadowLongHorizon) {
                        s.shadow_long_xhat[rj] = vf;
                        s.shadow_long_age[rj] = 1;
                    } else {
                        s.shadow_long_xhat[rj] = shl_nx;
                        s.shadow_long_age[rj] = shl_age + 1;
                    }
                }
            } else if (eff_lw <= 0.0) {
                s.shadow_age[rj] = 0;
                s.shadow_long_age[rj] = 0;
            }

            if (eff_lw > 0.0) {
                if (numeric::is_finite(s.obs_mean[rj])) {
                    s.obs_mean[rj] = (1.0 - kMeanAlpha) * s.obs_mean[rj] + kMeanAlpha * vf;
                } else {
                    s.obs_mean[rj] = vf;
                }
            }

            if (eff_lw > 0.0 && dt >= 1 && dt <= kMaxTrainDt && numeric::is_finite(s.last_obs[j])) {
                const double avg_rate_n = numeric::normalized_rate(vf, s.last_obs[j], dt, sc_j);
                double spd_sample = std::fabs(avg_rate_n);
                if (spd_sample > max_span_cap) spd_sample = max_span_cap;
                if (spd_sample > kMaxRateCap) spd_sample = kMaxRateCap;
                if (s.step_speed[rj] <= 0.0) {
                    s.step_speed[rj] = spd_sample;
                } else {
                    s.step_speed[rj] = (1.0 - kSpeedAlpha) * s.step_speed[rj] + kSpeedAlpha * spd_sample;
                }
                const double rls_cap_n =
                    (has_ctrl_driver && (relax_rate_cap || s.rate_labels[rj] < kWarmLabels))
                        ? ((max_span_cap > kMaxRateCap) ? kMaxRateCap : max_span_cap)
                        : rate_cap_n;
                if (std::fabs(avg_rate_n) <= rls_cap_n) {
                    if (mixed_onset) {
                        s.rate_precision[rj].shrink_diagonal(kCtrlPriorBudget);
                    }
                    std::array<double, NF_R> phi_avg{};
                    const double dtf = static_cast<double>(dt);
                    for (std::size_t k = 0; k < NF_R; ++k) phi_avg[k] = s.phi_acc[rj][k] / dtf;
                    numeric::rls_step<NF_R>(
                        s.rate_weights[rj].data(),
                        s.rate_precision[rj],
                        phi_avg.data(),
                        avg_rate_n,
                        forget_r,
                        true,
                        rls_cap_n,
                        eff_lw
                    );
                    if (s.rate_weights[rj][OWN_POS] > -kMinDamp) {
                        const double p_own = s.rate_precision[rj].at_upper(OWN_POS, OWN_POS);
                        if (p_own > 1.0 / kRateRidge &&
                            s.rate_precision[rj].at_upper(0u, 0u) > 1.0 / kRateRidge) {
                            const double shift = (s.rate_weights[rj][OWN_POS] + kMinDamp) / p_own;
                            for (std::size_t k = 0; k < OWN_POS; ++k) {
                                s.rate_weights[rj][k] -=
                                    shift * s.rate_precision[rj].at_upper(k, OWN_POS);
                            }
                        }
                        s.rate_weights[rj][OWN_POS] = -kMinDamp;
                    }
                    s.rate_labels[rj] += 1;
                }
            }

            if (eff_lw > 0.0 && (t % kEqStride) == 0 && n_fresh_other >= 1u) {
                const double tgt_e = numeric::clamp_d(
                    numeric::normalized_delta(vf, fi_j, sc_j) / 3.0, -kEqLinCap, kEqLinCap
                );
                if (s.eq_labels[rj] >= 10) {
                    double pre_e = has_eq ? pred_e : numeric::dot_fixed<NF_E>(s.eq_weights[rj].data(), phi_e.data());
                    pre_e = numeric::clamp_d(pre_e, -kEqLinCap, kEqLinCap);
                    const double err_e = std::fabs(tgt_e - pre_e);
                    const double mean_e = numeric::normalized_delta(s.obs_mean[rj], fi_j, sc_j) / 3.0;
                    const double mad_e = std::fabs(tgt_e - mean_e);
                    if (s.eq_mad[rj] <= 0.0) {
                        s.eq_err[rj] = err_e;
                        s.eq_mad[rj] = mad_e;
                    } else {
                        s.eq_err[rj] = (1.0 - kEqStatAlpha) * s.eq_err[rj] + kEqStatAlpha * err_e;
                        s.eq_mad[rj] = (1.0 - kEqStatAlpha) * s.eq_mad[rj] + kEqStatAlpha * mad_e;
                    }
                }
                const double eq_clip = numeric::clamp_d(0.5 * (span_j / sc_j) / 3.0, 1.0, 30.0);
                numeric::rls_step<NF_E>(
                    s.eq_weights[rj].data(),
                    s.eq_precision[rj],
                    phi_e.data(),
                    tgt_e,
                    forget_e,
                    true,
                    eq_clip,
                    eff_lw
                );
                s.eq_labels[rj] += 1;
            }

            s.xhat[j] = vf;
            s.last_obs[j] = vf;
            s.last_time[j] = t;
            for (std::size_t k = 0; k < NF_R; ++k) s.phi_acc[rj][k] = 0.0;
            s.dt_acc[rj] = 0;
        } else {
            const double trust = compute_trust<Cfg>(
                s, base, j, rj, role_j, sc_j, span_j, s.rate_labels[rj] >= kWarmLabels, has_eq
            );
            double nx = numeric::clamp_d(xh_j + trust * rate, -numeric::kF64Max, numeric::kF64Max);
            if (has_eq && eq_pull > 0.0 && trust > 0.0) {
                nx = numeric::linear_value(nx, z_eq, trust * eq_pull);
            }
            nx = numeric::clamp_d(nx, lo_b, hi_b);
            s.xhat[j] = nx;
            s.shadow_age[rj] = 0;
            s.shadow_long_age[rj] = 0;
            if (s.dt_acc[rj] > kMaxTrainDt) {
                for (std::size_t k = 0; k < NF_R; ++k) s.phi_acc[rj][k] = 0.0;
            }
        }
    }

    const std::size_t slot = static_cast<std::size_t>(t) % RING;
    s.ring[slot] = s.xhat;
    s.ring_stamps[slot] = t;
}

[[nodiscard]] inline double channel_dispersion(
    double low_j,
    double high_j,
    double scale_j,
    bool binary_j,
    double eq_mad_j = 0.0
) noexcept {
    const bool has_lohi = numeric::is_finite(low_j) && numeric::is_finite(high_j);
    double span_j = has_lohi ? (high_j - low_j) : 0.0;
    if (span_j < 0.0) span_j = 0.0;
    if (binary_j) {
        const double disp = 0.5 * numeric::min_d(1.0, span_j);
        return disp > 1e-6 ? disp : 1e-6;
    }
    const double disp_span =
        numeric::is_finite(span_j) ? (0.25 * span_j) : (0.25 * high_j - 0.25 * low_j);
    double disp_mad = 0.0;
    if (eq_mad_j > 1e-6 && scale_j > 0.0) {
        const double units = 3.0 * scale_j;
        const double mad = numeric::is_finite(units) ? (units * eq_mad_j) : (scale_j * (3.0 * eq_mad_j));
        disp_mad = numeric::min_d(numeric::kF64Max, mad);
    }
    const double disp = (disp_mad > disp_span) ? disp_mad : disp_span;
    const double floor_v = (scale_j > 0.0) ? (1e-6 * scale_j) : 1e-9;
    return disp > floor_v ? disp : floor_v;
}

// HoldSpec: holds either a constant value or a caller-provided trajectory span per channel.
struct ChannelHold {
    bool active = false;
    double scalar = 0.0;
    std::span<const double> trajectory{}; // if non-empty, step-by-step values (clamped to back())

    [[nodiscard]] double value_at(std::size_t step_zero_based) const noexcept {
        if (!trajectory.empty()) {
            const std::size_t idx =
                (step_zero_based < trajectory.size()) ? step_zero_based : (trajectory.size() - 1u);
            return trajectory[idx];
        }
        return scalar;
    }
};

// Zero-heap, noexcept, stack-allocated lazy counterfactual rollout cursor.
// Construction/init runs O(D) work with 0 simulation steps up front.
// Advances lazily on demand with no 480-step upper wall, exact 1-tick crossing
// interpolation, steady-state convergence early exit, and stale-cursor detection.
template <auto Cfg>
class RolloutCursor {
public:
    static constexpr std::size_t D = Cfg.capacity;
    static constexpr std::size_t H = Cfg.num_horizons;
    static constexpr std::size_t NF_R = Cfg.fusion_rate_features();
    static constexpr std::size_t OWN_POS = NF_R - 1u;
    static constexpr std::size_t RING = Cfg.fusion_ring_span;

    [[nodiscard]] Status init(
        const FusionHot<Cfg>& s,
        std::int64_t t_now,
        std::int64_t obs_count,
        const EnsembleHot<Cfg>& base,
        std::span<const ChannelHold, D> holds,
        const CoupledHot<Cfg>* cpl = nullptr,
        bool include_disturbance = true
    ) noexcept {
        initialized_ = false;
        if (base.has_timestamp == 0) {
            return Status::NotReady;
        }

        any_hold_ = false;
        max_seq_len_ = 0u;
        for (std::size_t j = 0; j < D; ++j) {
            holds_[j] = holds[j];
            if (!holds[j].active) continue;
            if (!base.is_registered(j)) {
                return Status::SlotNotRegistered;
            }
            any_hold_ = true;
            if (!holds[j].trajectory.empty()) {
                for (const double elem : holds[j].trajectory) {
                    if (!numeric::is_finite(elem)) return Status::InvalidArgument;
                    if (base.is_binary(j) && elem != 0.0 && elem != 1.0) {
                        return Status::InvalidArgument;
                    }
                }
                if (holds[j].trajectory.size() > max_seq_len_) {
                    max_seq_len_ = holds[j].trajectory.size();
                }
            } else {
                if (!numeric::is_finite(holds[j].scalar)) return Status::InvalidArgument;
                if (base.is_binary(j) && holds[j].scalar != 0.0 && holds[j].scalar != 1.0) {
                    return Status::InvalidArgument;
                }
                if (1u > max_seq_len_) {
                    max_seq_len_ = 1u;
                }
            }
        }

        fus_ = &s;
        base_ = &base;
        cpl_ = cpl;
        t_now_ = t_now;
        obs_count_ = obs_count;
        schema_gen_ = base.schema_generation;
        epoch_ = base.restore_epoch;
        include_disturbance_ = include_disturbance;
        hold_start_k_ = 0u;

        reset_to_origin_unchecked();

        compute_channel_feature_scales<Cfg>(base, ctrl_scale_, asinh_knee_);
        for (std::size_t j = 0; j < D; ++j) {
            std::uint64_t dmask = 0ull;
            const ChannelRole role_j = base.role(j);
            for (std::size_t k = 0; k < D; ++k) {
                if (k != j && can_drive(base.role(k), role_j) && s.allows_input(j, k)) {
                    dmask |= (1ull << k);
                }
            }
            drive_mask_[j] = dmask;
            cold_[j] = !numeric::is_finite(base.last[j]);

            const bool real_valid_j =
                !base.is_binary(j) && numeric::is_finite(base.first[j]) && base.scale[j] > 0.0;
            eq_scale_[j] = (real_valid_j && role_j == ChannelRole::Exogenous)
                               ? ctrl_scale_[j]
                               : (real_valid_j ? base.scale[j] : 1.0);
        }

        any_active_ = false;
        any_eq_ = false;
        for (std::size_t j = 0; j < D; ++j) {
            lo_b_[j] = 0.0;
            hi_b_[j] = 0.0;
            rate_cap_phys_[j] = kMaxRateScale;
            eq_step_pull_[j] = 0.0;
            trust_arr_[j] = 1.0;
            dist_drift_arr_[j] = 0.0;
            epi_sig_phys_[j] = 0.0;
            epi_damp_[j] = kMinDamp;
            epi_cap_[j] = 0.0;
            epi_prior_phys_[j] = 0.0;
            epi_p0_[j] = 0.0;
            has_rate_arr_[j] = false;
            has_eq_arr_[j] = false;
            active_[j] = false;
            do_rate_[j] = false;
            do_eq_[j] = false;
            pair_compat_mask_[j] = 0ull;

            const ChannelRole role_j = base.role(j);
            if (base.is_binary(j) || role_j == ChannelRole::Control ||
                !numeric::is_finite(sim_xhat_[j]) || !numeric::is_finite(base.first[j]) ||
                base.scale[j] <= 0.0) {
                continue;
            }
            const std::uint8_t rj = base.real_slot(j);
            if (rj == kInvalidSlot) continue;

            const double sc_j = base.scale[j];
            const double fi_j = base.first[j];
            const double xh_j = sim_xhat_[j];
            const bool has_lohi = numeric::is_finite(base.low[j]) && numeric::is_finite(base.high[j]);
            const double rng_j =
                has_lohi ? numeric::min_d(numeric::kF64Max, base.high[j] - base.low[j]) : 0.0;
            const double span_j = (rng_j > sc_j) ? rng_j : sc_j;

            const std::uint64_t dmask = drive_mask_[j];
            double ctrl_cap_n = 0.0;
            double max_ctrl_gain = 0.0;
            for (std::size_t k = 0; k < D; ++k) {
                if (((dmask >> k) & 1ull) != 0ull &&
                    base.role(k) == ChannelRole::Control &&
                    (numeric::is_finite(sim_xhat_[k]) || holds_[k].active)) {
                    const double w1 = s.rate_weights[rj][1u + k];
                    const double w2 = s.rate_weights[rj][1u + D + k];
                    ctrl_cap_n += std::fabs(w1) + std::fabs(w2);
                    double g_k = std::fabs(w1 + w2);
                    if (std::fabs(w1) > g_k) g_k = std::fabs(w1);
                    if (std::fabs(w2) > g_k) g_k = std::fabs(w2);
                    g_k *= sc_j;
                    if (g_k > max_ctrl_gain) max_ctrl_gain = g_k;
                }
            }
            ctrl_cap_n *= kCtrlCapGain;
            // Prior gain scale for unvisited-control epistemic inflation
            double ep_j = max_ctrl_gain;
            if (2.0 * s.step_speed[rj] * sc_j > ep_j) ep_j = 2.0 * s.step_speed[rj] * sc_j;
            if (0.01 * span_j > ep_j) ep_j = 0.01 * span_j;
            epi_prior_phys_[j] = numeric::min_d(numeric::kF64Max, ep_j);
            epi_p0_[j] = s.rate_precision[rj].at_upper(1u + j, 1u + j);
            const double max_span_cap = numeric::max_d(kMaxRateScale, 0.5 * (span_j / sc_j));
            const double rc = numeric::max_d(
                numeric::max_d(kMaxRateScale, 3.5 * s.step_speed[rj]), ctrl_cap_n
            );
            const double rate_cap_n = numeric::min_d(numeric::min_d(rc, max_span_cap), kMaxRateCap);
            rate_cap_phys_[j] = numeric::min_d(rate_cap_n * sc_j, numeric::kF64Max);

            double lo_mult = 1.0;
            double hi_mult = 1.0;
            if (has_lohi && rng_j > 0.0 && s.rate_labels[rj] >= kWarmLabels &&
                numeric::is_finite(s.obs_mean[rj])) {
                const double pos = numeric::clamp_d((s.obs_mean[rj] - base.low[j]) / rng_j, 0.0, 1.0);
                lo_mult = numeric::clamp_d((pos - kPosLoTight) / kPosBlendSpan, kMinBoundMult, 1.0);
                hi_mult = numeric::clamp_d((kPosHiTight - pos) / kPosBlendSpan, kMinBoundMult, 1.0);
            }
            lo_b_[j] = numeric::max_d(
                -numeric::kF64Max,
                numeric::is_finite(base.low[j]) ? (base.low[j] - 4.0 * sc_j * lo_mult)
                                                : (xh_j - 4.0 * sc_j)
            );
            hi_b_[j] = numeric::min_d(
                numeric::kF64Max,
                numeric::is_finite(base.high[j]) ? (base.high[j] + 4.0 * sc_j * hi_mult)
                                                 : (xh_j + 4.0 * sc_j)
            );

            std::size_t n_other_real_j = 0u;
            for (std::size_t k = 0; k < D; ++k) {
                if (((dmask >> k) & 1ull) != 0ull && !base.is_binary(k) &&
                    base.role(k) != ChannelRole::Control &&
                    numeric::is_finite(base.first[k]) && base.scale[k] > 0.0 &&
                    numeric::is_finite(sim_xhat_[k])) {
                    ++n_other_real_j;
                }
            }

            has_rate_arr_[j] = (s.rate_labels[rj] >= kWarmLabels);
            const bool has_eq_j = (s.eq_labels[rj] >= kWarmLabels) && (n_other_real_j >= 1u);
            has_eq_arr_[j] = has_eq_j;

            if (include_disturbance && role_j == ChannelRole::State &&
                s.dist_prob[rj] >= kDistRolloutMinProb) {
                dist_drift_arr_[j] = s.dist_prob[rj] * s.dist_drift[rj];
            }

            const double base_sig =
                numeric::max_d(kDistScaleSpeedFraction * s.step_speed[rj], kDistScaleFloor);
            const double sig_n_j =
                (s.dist_count[rj] > 0) ? numeric::max_d(s.dist_scale[rj] / sc_j, base_sig) : base_sig;
            epi_sig_phys_[j] = sc_j * sig_n_j;
            double rw_own = s.rate_weights[rj][OWN_POS];
            if (rw_own > -kMinDamp) rw_own = -kMinDamp;
            epi_damp_[j] = numeric::clamp_d(std::fabs(rw_own), kMinDamp, kMaxEpiDamp);
            const double bound_span = hi_b_[j] - lo_b_[j];
            const double half_span = numeric::is_finite(bound_span)
                                         ? (0.5 * bound_span)
                                         : (0.5 * hi_b_[j] - 0.5 * lo_b_[j]);
            epi_cap_[j] = numeric::max_d(half_span, 0.0);

            double eq_pull = 0.0;
            if (has_eq_j) {
                double eq_skill = 0.0;
                if (s.eq_mad[rj] > 1e-6) {
                    eq_skill = numeric::clamp_d(1.0 - s.eq_err[rj] / s.eq_mad[rj], 0.0, 1.0);
                } else if (s.eq_labels[rj] < 15) {
                    eq_skill = 0.5;
                }
                const double step_frac = (s.step_speed[rj] * sc_j) / span_j;
                const double speed_ratio = numeric::max_d(1.0, step_frac / kRefStepFrac);
                const double cadence_pull = kEqPull * speed_ratio * eq_skill;
                const double high_skill =
                    numeric::max_d(0.0, (eq_skill - kSkillBoostLo) / (1.0 - kSkillBoostLo));
                const double skill_pull = kEqPull * eq_skill + 0.22 * high_skill * high_skill;
                eq_pull = numeric::min_d(kEqPullMax, numeric::max_d(cadence_pull, skill_pull));

                double ctrl_w = 0.0;
                double other_w = 0.0;
                for (std::size_t k = 0; k < D; ++k) {
                    if (((dmask >> k) & 1ull) == 0ull) continue;
                    const double w_mag = std::fabs(s.rate_weights[rj][1u + k]) +
                                         std::fabs(s.rate_weights[rj][1u + D + k]);
                    if (base.role(k) == ChannelRole::Control) {
                        ctrl_w += w_mag;
                    } else {
                        other_w += w_mag;
                    }
                }
                const double tot_w = ctrl_w + other_w;
                const double ctrl_frac = (tot_w > 1e-9) ? (ctrl_w / tot_w) : 0.0;
                double unactuated = 1.0 - ctrl_frac / kActGuard;
                if (unactuated > 0.0 && eq_skill > 0.55) {
                    if (unactuated > 1.0) unactuated = 1.0;
                    const double eq_hi = numeric::min_d(1.0, (eq_skill - 0.55) / 0.35);
                    double eq_adv = 0.0;
                    if (s.shadow_count[rj] >= kShadowWarm && s.shadow_err[rj] > 1e-9) {
                        const double eq_mae_phys = 3.0 * sc_j * s.eq_err[rj];
                        const double adv = 1.0 - eq_mae_phys / s.shadow_err[rj];
                        if (adv > 0.0) eq_adv = numeric::min_d(1.0, adv);
                    }
                    const double static_pull = numeric::min_d(
                        kStaticPullMax,
                        unactuated * (0.90 * eq_hi * eq_hi + 0.35 * eq_adv * eq_skill)
                    );
                    if (static_pull > eq_pull) eq_pull = static_pull;
                }
            }

            const double trust = compute_trust<Cfg>(
                s, base, j, rj, role_j, sc_j, span_j, has_rate_arr_[j], has_eq_j
            );
            trust_arr_[j] = trust;
            eq_step_pull_[j] = trust * eq_pull;

            if (!holds_[j].active && (has_rate_arr_[j] || has_eq_arr_[j])) {
                active_[j] = true;
                any_active_ = true;
                do_rate_[j] = has_rate_arr_[j];
                do_eq_[j] = has_eq_arr_[j] && (eq_step_pull_[j] > 0.0);
                if (do_eq_[j]) any_eq_ = true;
            }

            std::uint64_t pmask = 0ull;
            const double eq_sc_j = eq_scale_[j];
            for (std::size_t k = 0; k < D; ++k) {
                if (((dmask >> k) & 1ull) != 0ull && !base.is_binary(k) &&
                    base.role(k) != ChannelRole::Control &&
                    numeric::is_finite(base.first[k]) && base.scale[k] > 0.0) {
                    const double eq_sc_k = eq_scale_[k];
                    if (std::fabs(base.first[k] - fi_j) <= 10.0 * eq_sc_j &&
                        eq_sc_k <= 5.0 * eq_sc_j &&
                        eq_sc_j <= 5.0 * eq_sc_k) {
                        pmask |= (1ull << k);
                    }
                }
            }
            pair_compat_mask_[j] = pmask;
        }

        initialized_ = true;
        return Status::Ok;
    }

    // Zero-heap O(D) exact clone keeping cur_k_ and all simulated state.
    [[nodiscard]] RolloutCursor clone() const noexcept {
        return *this;
    }

    // Rebase trajectory spans after copying an external trajectory buffer (used by C ABI clone).
    void rebase_trajectories(const double* old_base, const double* new_base) noexcept {
        if (old_base == nullptr || new_base == nullptr) return;
        for (std::size_t j = 0; j < D; ++j) {
            if (!holds_[j].trajectory.empty()) {
                const std::ptrdiff_t off = holds_[j].trajectory.data() - old_base;
                holds_[j].trajectory =
                    std::span<const double>(new_base + off, holds_[j].trajectory.size());
            }
        }
    }

    // Zero-heap O(D) branch keeping already-simulated prefix 0..cur_k_ and swapping
    // holds from step cur_k_ + 1 onward.
    [[nodiscard]] Status fork(
        std::span<const ChannelHold, D> new_holds,
        RolloutCursor& out
    ) const noexcept {
        if (!initialized_) return Status::NotReady;
        if (is_stale()) return Status::StaleCursor;

        bool new_any_hold = false;
        std::size_t new_max_seq = 0u;
        for (std::size_t j = 0; j < D; ++j) {
            if (!new_holds[j].active) continue;
            if (!base_->is_registered(j)) {
                return Status::SlotNotRegistered;
            }
            new_any_hold = true;
            if (!new_holds[j].trajectory.empty()) {
                for (const double elem : new_holds[j].trajectory) {
                    if (!numeric::is_finite(elem)) return Status::InvalidArgument;
                    if (base_->is_binary(j) && elem != 0.0 && elem != 1.0) {
                        return Status::InvalidArgument;
                    }
                }
                if (new_holds[j].trajectory.size() > new_max_seq) {
                    new_max_seq = new_holds[j].trajectory.size();
                }
            } else {
                if (!numeric::is_finite(new_holds[j].scalar)) return Status::InvalidArgument;
                if (base_->is_binary(j) && new_holds[j].scalar != 0.0 && new_holds[j].scalar != 1.0) {
                    return Status::InvalidArgument;
                }
                if (1u > new_max_seq) {
                    new_max_seq = 1u;
                }
            }
        }

        out = *this;
        out.any_hold_ = new_any_hold;
        out.max_seq_len_ = new_max_seq;
        out.hold_start_k_ = cur_k_;
        out.settle_streak_ = 0u;
        out.any_active_ = false;
        out.any_eq_ = false;
        for (std::size_t j = 0; j < D; ++j) {
            out.holds_[j] = new_holds[j];
            if (new_holds[j].active) {
                out.epi_std_[j] = 0.0;
            }
            const bool is_act = !base_->is_binary(j) &&
                                base_->role(j) != ChannelRole::Control &&
                                !new_holds[j].active &&
                                numeric::is_finite(out.sim_xhat_[j]) &&
                                (out.has_rate_arr_[j] || out.has_eq_arr_[j]);
            out.active_[j] = is_act;
            out.do_rate_[j] = is_act && out.has_rate_arr_[j];
            out.do_eq_[j] = is_act && out.has_eq_arr_[j] && (out.eq_step_pull_[j] > 0.0);
            if (is_act) out.any_active_ = true;
            if (out.do_eq_[j]) out.any_eq_ = true;
        }
        return Status::Ok;
    }

    [[nodiscard]] bool is_initialized() const noexcept { return initialized_; }

    [[nodiscard]] bool is_stale(const EnsembleHot<Cfg>& base) const noexcept {
        return !initialized_ || base.count != obs_count_ || base.schema_generation != schema_gen_ ||
               base.restore_epoch != epoch_;
    }

    [[nodiscard]] bool is_stale() const noexcept {
        return !initialized_ || base_ == nullptr || is_stale(*base_);
    }

    [[nodiscard]] std::size_t steps_simulated() const noexcept { return cur_k_; }
    [[nodiscard]] std::size_t cur_k() const noexcept { return cur_k_; }
    [[nodiscard]] const std::array<double, D>& raw_xhat() const noexcept { return sim_xhat_; }
    [[nodiscard]] const std::array<double, D>& raw_epi() const noexcept { return epi_std_; }
    [[nodiscard]] const EnsembleHot<Cfg>* base_ptr() const noexcept { return base_; }

    // Advance 1 integer tick using stored scalar/trajectory holds.
    // Returns max_{active} |dx| / max(scale, 1e-9).
    double step() noexcept {
        const std::size_t step_k = cur_k_ + 1u;
        const std::size_t rel_step = step_k - hold_start_k_;
        save_prev_before_step();
        for (std::size_t j = 0; j < D; ++j) {
            if (holds_[j].active) {
                sim_xhat_[j] = holds_[j].value_at(rel_step - 1u);
                epi_std_[j] = 0.0;
            } else if (!base_->is_binary(j) && cold_[j]) {
                sim_xhat_[j] = numeric::kNan;
            }
        }
        return step_physics(step_k);
    }

    // Advance 1 integer tick using a caller-supplied hold callable `hold_fn(rel_step, slot) -> double`
    // (1-indexed rel_step >= 1 since hold_start_k_, zero virtual dispatch, -fno-rtti -fno-exceptions).
    template <typename HoldFn>
    [[nodiscard]] Status step_with(HoldFn&& hold_fn, double* out_max_rel_delta = nullptr) noexcept {
        if (!initialized_) return Status::NotReady;
        if (is_stale()) return Status::StaleCursor;
        const std::size_t step_k = cur_k_ + 1u;
        const std::size_t rel_step = step_k - hold_start_k_;
        std::array<double, D> held_vals{};
        if (any_hold_) {
            for (std::size_t j = 0; j < D; ++j) {
                if (!holds_[j].active) continue;
                const double hv = static_cast<double>(hold_fn(rel_step, j));
                if (!numeric::is_finite(hv)) return Status::InvalidArgument;
                if (base_->is_binary(j) && hv != 0.0 && hv != 1.0) {
                    return Status::InvalidArgument;
                }
                held_vals[j] = hv;
            }
        }
        save_prev_before_step();
        for (std::size_t j = 0; j < D; ++j) {
            if (holds_[j].active) {
                sim_xhat_[j] = held_vals[j];
                epi_std_[j] = 0.0;
            } else if (!base_->is_binary(j) && cold_[j]) {
                sim_xhat_[j] = numeric::kNan;
            }
        }
        const double mrd = step_physics(step_k);
        if (out_max_rel_delta != nullptr) {
            *out_max_rel_delta = mrd;
        }
        return Status::Ok;
    }

    [[nodiscard]] Status advance_to(std::size_t target_k) noexcept {
        if (!initialized_) return Status::NotReady;
        if (is_stale()) return Status::StaleCursor;
        if (target_k > kDefaultHardMaxSteps) return Status::UnsupportedHorizon;
        while (cur_k_ < target_k) {
            (void)step();
        }
        return Status::Ok;
    }

    [[nodiscard]] Status eval(double t, std::span<double, D> out) noexcept {
        if (!initialized_) return Status::NotReady;
        if (is_stale()) return Status::StaleCursor;
        // Bounded work + no UB on double->size_t: reject t beyond the hard step ceiling.
        if (!numeric::is_finite(t) || t < 0.0 || t > static_cast<double>(kDefaultHardMaxSteps)) {
            return Status::UnsupportedHorizon;
        }

        const double k_lo_d = std::floor(t);
        const double k_hi_d = std::ceil(t);
        const std::size_t k_lo = static_cast<std::size_t>(k_lo_d);
        const std::size_t k_hi = static_cast<std::size_t>(k_hi_d);
        const double frac = t - k_lo_d;

        if (k_hi == 0u) {
            for (std::size_t j = 0; j < D; ++j) {
                out[j] = origin_value(j);
            }
            return Status::Ok;
        }

        // Exact hit on prev_xhat_ (integer t == cur_k_ - 1) without re-seeding
        if (cur_k_ >= 1u && k_hi == cur_k_ - 1u && frac == 0.0) {
            for (std::size_t j = 0; j < D; ++j) {
                if (!base_->is_registered(j) || base_->is_binary(j)) {
                    out[j] = numeric::kNan;
                } else {
                    out[j] = numeric::is_finite(prev_xhat_[j]) ? prev_xhat_[j] : numeric::kNan;
                }
            }
            return Status::Ok;
        }

        // If querying strictly before [cur_k_ - 1, cur_k_], re-seed cleanly from saved parent snapshot
        if (k_hi < cur_k_) {
            if (hold_start_k_ > 0u) {
                return Status::UnsupportedHorizon;
            }
            reset_to_origin_unchecked();
        }
        while (cur_k_ < k_hi) {
            (void)step();
        }

        for (std::size_t j = 0; j < D; ++j) {
            if (!base_->is_registered(j) || base_->is_binary(j)) {
                out[j] = numeric::kNan;
                continue;
            }
            if (k_lo == k_hi) {
                out[j] = numeric::is_finite(sim_xhat_[j]) ? sim_xhat_[j] : numeric::kNan;
            } else {
                const double v_lo = prev_xhat_[j];
                const double v_hi = sim_xhat_[j];
                if (numeric::is_finite(v_lo) && numeric::is_finite(v_hi)) {
                    out[j] = numeric::linear_value(v_lo, v_hi, frac);
                } else {
                    out[j] = numeric::kNan;
                }
            }
        }
        return Status::Ok;
    }

    [[nodiscard]] Status eval(
        const EnsembleHot<Cfg>& base,
        double t,
        std::span<double, D> out
    ) noexcept {
        if (is_stale(base)) return Status::StaleCursor;
        return eval(t, out);
    }

    // 1-tick exact linear crossing with immediate early exit + steady-state convergence.
    // max_steps == 0 means no artificial 480 wall (uses kDefaultHardMaxSteps safety ceiling).
    [[nodiscard]] Status time_to(
        std::size_t target_slot,
        double level,
        double& out_minutes,
        Direction dir = Direction::Below,
        std::size_t max_steps = 0u,
        double settle_eps = 1e-4
    ) noexcept {
        if (!initialized_) return Status::NotReady;
        if (is_stale()) return Status::StaleCursor;
        if (target_slot >= D || !base_->is_registered(target_slot) ||
            !numeric::is_finite(level) || !numeric::is_finite(settle_eps) || settle_eps < 0.0) {
            return Status::InvalidArgument;
        }

        const double sign = (dir == Direction::Above) ? 1.0 : -1.0;
        if (base_->is_binary(target_slot)) {
            out_minutes = numeric::kInf;
            return Status::Ok;
        }
        const double v0 = (hold_start_k_ == 0u) ? origin_value(target_slot) : sim_xhat_[target_slot];
        if (!numeric::is_finite(v0)) {
            out_minutes = numeric::kInf;
            return Status::Ok;
        }
        if (sign * v0 >= sign * level) {
            out_minutes = static_cast<double>(hold_start_k_ == 0u ? 0u : cur_k_);
            return Status::Ok;
        }

        if (hold_start_k_ == 0u && cur_k_ > 0u) {
            reset_to_origin_unchecked();
        }

        const std::size_t hard_limit = (max_steps == 0u) ? kDefaultHardMaxSteps : max_steps;
        const std::size_t seq_guard =
            (static_cast<std::size_t>(kBinLagHi) > max_seq_len_)
                ? static_cast<std::size_t>(kBinLagHi)
                : max_seq_len_;
        const std::size_t settle_after = hold_start_k_ + seq_guard;
        settle_streak_ = 0u;

        while (cur_k_ < hard_limit) {
            const double prev_y = (cur_k_ == 0u) ? v0 : sim_xhat_[target_slot];
            const double max_rel_delta = step();
            const double cur_y = sim_xhat_[target_slot];
            if (numeric::brackets_level(prev_y, cur_y, level, sign)) {
                out_minutes = numeric::segment_value(
                    level, prev_y, cur_y, static_cast<double>(cur_k_ - 1u), static_cast<double>(cur_k_)
                );
                return Status::Ok;
            }
            if (cur_k_ > settle_after) {
                if (max_rel_delta < settle_eps) {
                    ++settle_streak_;
                    if (settle_streak_ >= kSettleWin) {
                        out_minutes = numeric::kInf;
                        return Status::Ok;
                    }
                } else {
                    settle_streak_ = 0u;
                }
            }
        }
        out_minutes = numeric::kInf;
        return Status::Ok;
    }

    [[nodiscard]] Status time_to(
        const EnsembleHot<Cfg>& base,
        std::size_t target_slot,
        double level,
        double& out_minutes,
        Direction dir = Direction::Below,
        std::size_t max_steps = 0u,
        double settle_eps = 1e-4
    ) noexcept {
        if (is_stale(base)) return Status::StaleCursor;
        return time_to(target_slot, level, out_minutes, dir, max_steps, settle_eps);
    }

    // Callable-hold variant of time_to (zero virtual dispatch).
    template <typename HoldFn>
    [[nodiscard]] Status time_to_with(
        std::size_t target_slot,
        double level,
        double& out_minutes,
        HoldFn&& hold_fn,
        Direction dir = Direction::Below,
        std::size_t max_steps = 0u,
        double settle_eps = 1e-4
    ) noexcept {
        if (!initialized_) return Status::NotReady;
        if (is_stale()) return Status::StaleCursor;
        if (target_slot >= D || !base_->is_registered(target_slot) ||
            !numeric::is_finite(level) || !numeric::is_finite(settle_eps) || settle_eps < 0.0) {
            return Status::InvalidArgument;
        }

        const double sign = (dir == Direction::Above) ? 1.0 : -1.0;
        if (base_->is_binary(target_slot)) {
            out_minutes = numeric::kInf;
            return Status::Ok;
        }
        const double v0 = (hold_start_k_ == 0u) ? origin_value(target_slot) : sim_xhat_[target_slot];
        if (!numeric::is_finite(v0)) {
            out_minutes = numeric::kInf;
            return Status::Ok;
        }
        if (sign * v0 >= sign * level) {
            out_minutes = static_cast<double>(hold_start_k_ == 0u ? 0u : cur_k_);
            return Status::Ok;
        }

        if (hold_start_k_ == 0u && cur_k_ > 0u) {
            reset_to_origin_unchecked();
        }

        const std::size_t hard_limit = (max_steps == 0u) ? kDefaultHardMaxSteps : max_steps;
        while (cur_k_ < hard_limit) {
            const double prev_y = (cur_k_ == 0u) ? v0 : sim_xhat_[target_slot];
            const Status st = step_with(hold_fn);
            if (st != Status::Ok) return st;
            const double cur_y = sim_xhat_[target_slot];
            if (numeric::brackets_level(prev_y, cur_y, level, sign)) {
                out_minutes = numeric::segment_value(
                    level, prev_y, cur_y, static_cast<double>(cur_k_ - 1u), static_cast<double>(cur_k_)
                );
                return Status::Ok;
            }
        }
        out_minutes = numeric::kInf;
        return Status::Ok;
    }

    // Control-conditioned epistemic std along this rollout at finite t >= 0.
    [[nodiscard]] Status epistemic_uncertainty(double t, std::span<double, D> out) noexcept {
        if (!initialized_) return Status::NotReady;
        if (is_stale()) return Status::StaleCursor;
        // Bounded work + no UB on double->size_t: reject t beyond the hard step ceiling.
        if (!numeric::is_finite(t) || t < 0.0 || t > static_cast<double>(kDefaultHardMaxSteps)) {
            return Status::UnsupportedHorizon;
        }

        const double k_lo_d = std::floor(t);
        const double k_hi_d = std::ceil(t);
        const std::size_t k_lo = static_cast<std::size_t>(k_lo_d);
        const std::size_t k_hi = static_cast<std::size_t>(k_hi_d);
        const double frac = t - k_lo_d;

        if (k_hi == 0u) {
            for (std::size_t j = 0; j < D; ++j) {
                if (!base_->is_registered(j) || base_->is_binary(j)) {
                    out[j] = numeric::kNan;
                } else if (!numeric::is_finite(base_->last[j]) && !holds_[j].active) {
                    out[j] = numeric::kNan;
                } else {
                    out[j] = 0.0;
                }
            }
            return Status::Ok;
        }

        if (cur_k_ >= 1u && k_hi == cur_k_ - 1u && frac == 0.0) {
            for (std::size_t j = 0; j < D; ++j) {
                if (!base_->is_registered(j) || base_->is_binary(j)) {
                    out[j] = numeric::kNan;
                } else if (!numeric::is_finite(base_->last[j]) && !holds_[j].active) {
                    out[j] = numeric::kNan;
                } else if (holds_[j].active || base_->role(j) == ChannelRole::Control) {
                    out[j] = 0.0;
                } else {
                    out[j] = prev_epi_std_[j];
                }
            }
            return Status::Ok;
        }

        if (k_hi < cur_k_) {
            if (hold_start_k_ > 0u) {
                return Status::UnsupportedHorizon;
            }
            reset_to_origin_unchecked();
        }
        while (cur_k_ < k_hi) {
            (void)step();
        }

        for (std::size_t j = 0; j < D; ++j) {
            if (!base_->is_registered(j) || base_->is_binary(j)) {
                out[j] = numeric::kNan;
                continue;
            }
            if (!numeric::is_finite(base_->last[j]) && !holds_[j].active) {
                out[j] = numeric::kNan;
                continue;
            }
            if (holds_[j].active || base_->role(j) == ChannelRole::Control || t == 0.0) {
                out[j] = 0.0;
                continue;
            }
            if (k_lo == k_hi) {
                out[j] = epi_std_[j];
            } else {
                out[j] = numeric::linear_value(prev_epi_std_[j], epi_std_[j], frac);
            }
        }
        return Status::Ok;
    }

    [[nodiscard]] Status epistemic_uncertainty(
        const EnsembleHot<Cfg>& base,
        double t,
        std::span<double, D> out
    ) noexcept {
        if (is_stale(base)) return Status::StaleCursor;
        return epistemic_uncertainty(t, out);
    }

    // Open-loop rollout uncertainty at any finite t >= 0 combining multi-age shadow aleatoric MAE
    // (5, 15, 45, 135) with control-conditioned epistemic std in quadrature when epistemic == true.
    [[nodiscard]] Status uncertainty(
        double t,
        std::span<double, D> out,
        bool epistemic = true
    ) noexcept {
        if (!initialized_) return Status::NotReady;
        if (is_stale()) return Status::StaleCursor;
        // Bounded work + no UB on double->size_t: reject t beyond the hard step ceiling.
        if (!numeric::is_finite(t) || t < 0.0 || t > static_cast<double>(kDefaultHardMaxSteps)) {
            return Status::UnsupportedHorizon;
        }

        std::array<double, D> epi_vals{};
        const bool use_epi = epistemic && t > 0.0;
        if (use_epi) {
            const Status st = epistemic_uncertainty(t, epi_vals);
            if (st != Status::Ok) return st;
        }

        for (std::size_t j = 0; j < D; ++j) {
            if (!base_->is_registered(j) || base_->is_binary(j)) {
                out[j] = numeric::kNan;
                continue;
            }
            if (!numeric::is_finite(base_->last[j])) {
                out[j] = holds_[j].active ? 0.0 : numeric::kNan;
                continue;
            }
            if (holds_[j].active) {
                out[j] = 0.0;
                continue;
            }

            const std::uint8_t rj = base_->real_slot(j);
            const bool is_fresh = (static_cast<std::int64_t>(base_->last_time[j]) == t_now_);
            if (t == 0.0) {
                if (is_fresh) {
                    out[j] = 0.0;
                } else if (rj != kInvalidSlot && fus_->shadow_count[rj] > 0 &&
                           numeric::is_finite(fus_->shadow_err[rj])) {
                    out[j] = fus_->shadow_err[rj];
                } else {
                    out[j] = numeric::kNan;
                }
                continue;
            }

            const double u0 =
                is_fresh
                    ? 0.0
                    : ((rj != kInvalidSlot && fus_->shadow_count[rj] > 0 &&
                        numeric::is_finite(fus_->shadow_err[rj]))
                           ? fus_->shadow_err[rj]
                           : 0.0);

            std::array<double, kNumShadowAges + 1u> knots_t{};
            std::array<double, kNumShadowAges + 1u> knots_u{};
            knots_t[0] = 0.0;
            knots_u[0] = u0;
            std::size_t n_knots = 1u;
            double running = u0;

            if (rj != kInvalidSlot) {
                for (std::size_t ai = 0; ai < kNumShadowAges; ++ai) {
                    if (fus_->shadow_age_count[rj][ai] > 0 &&
                        numeric::is_finite(fus_->shadow_age_err[rj][ai])) {
                        const double val = fus_->shadow_age_err[rj][ai];
                        if (val > running) running = val;
                        knots_t[n_knots] = static_cast<double>(kShadowAges[ai]);
                        knots_u[n_knots] = running;
                        ++n_knots;
                    }
                }
            }

            double alea = numeric::kNan;
            if (n_knots == 1u) {
                if (rj != kInvalidSlot && fus_->shadow_count[rj] > 0 &&
                    numeric::is_finite(fus_->shadow_err[rj])) {
                    const double val = fus_->shadow_err[rj];
                    if (val > running) running = val;
                    knots_t[1] = static_cast<double>(kShadowHorizon);
                    knots_u[1] = running;
                    n_knots = 2u;
                } else {
                    alea = fallback_error_uncertainty(j, t);
                }
            }

            if (n_knots >= 2u) {
                const double t_last = knots_t[n_knots - 1u];
                const double u_last = knots_u[n_knots - 1u];
                if (t <= t_last) {
                    std::size_t hi_i = 1u;
                    while (hi_i + 1u < n_knots && t > knots_t[hi_i]) {
                        ++hi_i;
                    }
                    const double t0 = knots_t[hi_i - 1u];
                    const double t1 = knots_t[hi_i];
                    const double u_a = knots_u[hi_i - 1u];
                    const double u_b = knots_u[hi_i];
                    alea = numeric::segment_value(t, t0, t1, u_a, u_b);
                } else {
                    const double eq_mad_j = (rj != kInvalidSlot) ? fus_->eq_mad[rj] : 0.0;
                    const double sigma_inf =
                        channel_dispersion(base_->low[j], base_->high[j], base_->scale[j], false, eq_mad_j);
                    const double u_inf = (sigma_inf > u_last) ? sigma_inf : u_last;
                    const double tau_u = numeric::max_d(static_cast<double>(base_->period[j]), t_last);
                    alea = numeric::exponential_tail(u_last, u_inf, t - t_last, tau_u);
                }
            }

            if (!numeric::is_finite(alea)) {
                out[j] = numeric::kNan;
            } else if (use_epi && numeric::is_finite(epi_vals[j]) && epi_vals[j] > 0.0) {
                out[j] = numeric::safe_hypot(alea, epi_vals[j]);
            } else {
                out[j] = alea;
            }
        }
        return Status::Ok;
    }

    [[nodiscard]] Status uncertainty(
        const EnsembleHot<Cfg>& base,
        double t,
        std::span<double, D> out,
        bool epistemic = true
    ) noexcept {
        if (is_stale(base)) return Status::StaleCursor;
        return uncertainty(t, out, epistemic);
    }

private:
    void reset_to_origin_unchecked() noexcept {
        for (std::size_t j = 0; j < D; ++j) {
            const double x0 = numeric::is_finite(fus_->xhat[j]) ? fus_->xhat[j] : base_->last[j];
            sim_xhat_[j] = x0;
            prev_xhat_[j] = origin_value_from_x0(j, x0);
            epi_std_[j] = 0.0;
            prev_epi_std_[j] = 0.0;
        }
        sim_ring_ = fus_->ring;
        sim_stamps_ = fus_->ring_stamps;
        cur_k_ = 0u;
        hold_start_k_ = 0u;
        settle_streak_ = 0u;
    }

    [[nodiscard]] double origin_value_from_x0(std::size_t j, double x0) const noexcept {
        if (!base_->is_registered(j) || base_->is_binary(j)) {
            return numeric::kNan;
        }
        if (numeric::is_finite(x0)) {
            return x0;
        }
        if (holds_[j].active) {
            return holds_[j].value_at(0u);
        }
        return numeric::kNan;
    }

    [[nodiscard]] double origin_value(std::size_t j) const noexcept {
        const double x0 = numeric::is_finite(fus_->xhat[j]) ? fus_->xhat[j] : base_->last[j];
        return origin_value_from_x0(j, x0);
    }

    void save_prev_before_step() noexcept {
        if (cur_k_ == 0u) {
            for (std::size_t j = 0; j < D; ++j) {
                prev_xhat_[j] = origin_value_from_x0(j, sim_xhat_[j]);
                prev_epi_std_[j] = 0.0;
            }
        } else {
            prev_xhat_ = sim_xhat_;
            prev_epi_std_ = epi_std_;
        }
    }

    double step_physics(std::size_t step_k) noexcept {
        const std::int64_t sim_t = t_now_ + static_cast<std::int64_t>(step_k);
        double max_rel_delta = 0.0;

        if (any_active_) {
            const std::int64_t prev_t = sim_t - kVelLag;
            const std::size_t prev_slot = static_cast<std::size_t>(prev_t) % RING;
            const bool has_prev = (prev_t >= 0) && (sim_stamps_[prev_slot] == prev_t);

            std::array<double, D> z_all{};
            std::array<double, D> ze_all{};
            std::array<double, D> dz_all{};
            std::array<double, D> blag_all{};
            for (std::size_t j = 0; j < D; ++j) {
                const double lv = sim_xhat_[j];
                if (base_->is_binary(j)) {
                    double bsum = 0.0;
                    std::size_t bcnt = 0u;
                    for (std::int64_t lag_b = kBinLagLo; lag_b <= kBinLagHi; ++lag_b) {
                        const std::int64_t at = sim_t - lag_b;
                        if (at >= 0) {
                            const std::size_t sl = static_cast<std::size_t>(at) % RING;
                            if (sim_stamps_[sl] == at && numeric::is_finite(sim_ring_[sl][j])) {
                                bsum += sim_ring_[sl][j];
                                ++bcnt;
                            }
                        }
                    }
                    blag_all[j] = (bcnt > 0u) ? (bsum / static_cast<double>(bcnt))
                                              : (numeric::is_finite(lv) ? lv : 0.0);
                } else if (numeric::is_finite(lv) && numeric::is_finite(base_->first[j]) &&
                           base_->scale[j] > 0.0) {
                    if (base_->role(j) == ChannelRole::Control) {
                        z_all[j] = 3.0 * std::asinh(
                            numeric::normalized_delta(lv, base_->first[j], ctrl_scale_[j]) / 3.0
                        );
                        ze_all[j] = 0.0;
                        if (has_prev && numeric::is_finite(sim_ring_[prev_slot][j])) {
                            dz_all[j] = std::asinh(
                                numeric::normalized_delta(lv, sim_ring_[prev_slot][j], ctrl_scale_[j])
                            );
                        }
                    } else {
                        const double fs_j = ctrl_scale_[j];
                        const double knee_j = asinh_knee_[j];
                        const double u_j = numeric::normalized_delta(lv, base_->first[j], fs_j);
                        z_all[j] = (knee_j / 3.0) * std::asinh(u_j / knee_j);
                        const double u_eq =
                            numeric::normalized_delta(lv, base_->first[j], eq_scale_[j]);
                        ze_all[j] = numeric::clamp_d(u_eq / 3.0, -kEqLinCap, kEqLinCap);
                        if (has_prev && numeric::is_finite(sim_ring_[prev_slot][j])) {
                            dz_all[j] = std::asinh(
                                numeric::normalized_delta(lv, sim_ring_[prev_slot][j], fs_j)
                            );
                        }
                    }
                }
            }

            std::array<double, D> next_xhat = sim_xhat_;
            std::array<double, NF_R> phi_r{};
            for (std::size_t j = 0; j < D; ++j) {
                if (!active_[j]) {
                    epi_std_[j] = 0.0;
                    continue;
                }
                const std::uint8_t rj = base_->real_slot(j);
                const double sc_j = base_->scale[j];
                const double fi_j = base_->first[j];
                const double xh_j = sim_xhat_[j];
                const std::uint64_t dmask = drive_mask_[j];

                double rate = 0.0;
                if (do_rate_[j]) {
                    phi_r[0] = 1.0;
                    const std::uint64_t pmask = pair_compat_mask_[j];
                    for (std::size_t k = 0; k < D; ++k) {
                        if (((dmask >> k) & 1ull) == 0ull || !numeric::is_finite(sim_xhat_[k])) {
                            phi_r[1u + k] = 0.0;
                            phi_r[1u + D + k] = 0.0;
                            continue;
                        }
                        const double lv = sim_xhat_[k];
                        if (base_->is_binary(k)) {
                            phi_r[1u + k] = lv;
                            phi_r[1u + D + k] = blag_all[k];
                        } else if (base_->role(k) == ChannelRole::Control) {
                            phi_r[1u + k] = z_all[k];
                            phi_r[1u + D + k] = dz_all[k];
                        } else {
                            if (((pmask >> k) & 1ull) != 0ull) {
                                phi_r[1u + k] = std::asinh(
                                    numeric::normalized_delta(lv, xh_j, eq_scale_[j])
                                ) / 3.0;
                            } else if (numeric::is_finite(base_->first[k]) && base_->scale[k] > 0.0) {
                                phi_r[1u + k] = z_all[k];
                            } else {
                                phi_r[1u + k] = 0.0;
                            }
                            phi_r[1u + D + k] = dz_all[k];
                        }
                    }
                    phi_r[OWN_POS] = z_all[j];

                    // Ascending feature order (all level terms, then all lag terms), the same
                    // summation sequence as the Python reference kernels.
                    double acc = fus_->rate_weights[rj][0];
                    for (std::size_t k = 0; k < D; ++k) {
                        if (((dmask >> k) & 1ull) != 0ull) {
                            acc += fus_->rate_weights[rj][1u + k] * phi_r[1u + k];
                        }
                    }
                    for (std::size_t k = 0; k < D; ++k) {
                        if (((dmask >> k) & 1ull) != 0ull) {
                            acc += fus_->rate_weights[rj][1u + D + k] * phi_r[1u + D + k];
                        }
                    }
                    double w_own = fus_->rate_weights[rj][OWN_POS];
                    if (w_own > -kMinDamp) w_own = -kMinDamp;
                    acc += w_own * phi_r[OWN_POS];
                    rate = numeric::clamp_d(acc * sc_j, -rate_cap_phys_[j], rate_cap_phys_[j]);

                    double q_j = fus_->rate_precision[rj].quad_form(phi_r.data());
                    if (q_j < 0.0) q_j = 0.0;
                    double epi_step = epi_sig_phys_[j] * std::sqrt(q_j);
                    if (epi_p0_[j] > 1e-12) {
                        // Prior-gain-scaled inflation along rare / unvisited control directions
                        std::array<double, NF_R> phi_ctrl{};
                        bool has_ctrl_feat = false;
                        for (std::size_t k = 0; k < D; ++k) {
                            if (base_->role(k) == ChannelRole::Control) {
                                phi_ctrl[1u + k] = phi_r[1u + k];
                                phi_ctrl[1u + D + k] = phi_r[1u + D + k];
                                if (phi_r[1u + k] != 0.0 || phi_r[1u + D + k] != 0.0) {
                                    has_ctrl_feat = true;
                                }
                            }
                        }
                        if (has_ctrl_feat) {
                            const double r_u = ctrl_novelty_excess(
                                fus_->rate_precision[rj], phi_ctrl, epi_p0_[j]
                            );
                            if (r_u > 0.0) {
                                const double epi_u = epi_prior_phys_[j] * std::sqrt(r_u);
                                epi_step = numeric::safe_hypot(epi_step, epi_u);
                            }
                        }
                    }
                    epi_std_[j] = numeric::clamp_d(
                        (1.0 - epi_damp_[j]) * epi_std_[j] + trust_arr_[j] * epi_step,
                        0.0,
                        epi_cap_[j]
                    );
                } else {
                    epi_std_[j] = 0.0;
                }

                double nx = xh_j + trust_arr_[j] * rate + dist_drift_arr_[j];
                if (do_eq_[j]) {
                    double se = fus_->eq_weights[rj][0];
                    for (std::size_t k = 0; k < D; ++k) {
                        if (((dmask >> k) & 1ull) != 0ull && !base_->is_binary(k) &&
                            base_->role(k) != ChannelRole::Control &&
                            numeric::is_finite(sim_xhat_[k])) {
                            se += fus_->eq_weights[rj][1u + k] * ze_all[k];
                        }
                    }
                    se = numeric::clamp_d(se, -kEqLinCap, kEqLinCap);
                    const double z_eq = numeric::clamp_d(
                        numeric::physical_value(fi_j, sc_j, se * 3.0), lo_b_[j], hi_b_[j]
                    );
                    nx = numeric::linear_value(nx, z_eq, eq_step_pull_[j]);
                }
                const double clamped = numeric::clamp_d(nx, lo_b_[j], hi_b_[j]);
                next_xhat[j] = clamped;
                const double denom = numeric::max_d(sc_j, kRelativeScaleFloor);
                const double rel_d = std::fabs(numeric::normalized_delta(clamped, xh_j, denom));
                if (rel_d > max_rel_delta) max_rel_delta = rel_d;
            }
            sim_xhat_ = next_xhat;
        }

        const std::size_t sl_w = static_cast<std::size_t>(sim_t) % RING;
        sim_ring_[sl_w] = sim_xhat_;
        sim_stamps_[sl_w] = sim_t;
        cur_k_ = step_k;
        return max_rel_delta;
    }

    [[nodiscard]] double coupled_horizon_mae(std::size_t hi, std::size_t j, bool& ok) const noexcept {
        ok = false;
        if (cpl_ == nullptr) return 0.0;
        if (Cfg.gate_alpha > 0.0 && cpl_->gate_count[hi][j] > 0) {
            ok = true;
            return cpl_->gate_mae[hi][j][4];
        }
        if (cpl_->counts[hi][j] > 0) {
            ok = true;
            const double r0 = cpl_->risk[hi][j][0];
            const double r1 = cpl_->risk[hi][j][1];
            const double temp = numeric::max_d(
                numeric::max_d(0.1 * r0, 0.001 * base_->scale[j]),
                1e-9
            );
            const double v = numeric::clamp_d((r0 - r1) / temp, -30.0, 30.0);
            const double blend = 1.0 / (1.0 + std::exp(-v));
            return (1.0 - blend) * r0 + blend * r1;
        }
        return 0.0;
    }

    [[nodiscard]] double fallback_error_uncertainty(std::size_t j, double h) const noexcept {
        if (cpl_ == nullptr || t_now_ < 0) return numeric::kNan;
        const double h_max = static_cast<double>(Cfg.max_horizon());
        if (h > h_max) {
            bool ok_max = false;
            const double u_max = coupled_horizon_mae(H - 1u, j, ok_max);
            if (!ok_max) return numeric::kNan;
            const std::uint8_t rj = base_->real_slot(j);
            const double eq_mad_j = (rj != kInvalidSlot) ? fus_->eq_mad[rj] : 0.0;
            const double sigma_inf =
                channel_dispersion(base_->low[j], base_->high[j], base_->scale[j], false, eq_mad_j);
            const double u_inf = (sigma_inf > u_max) ? sigma_inf : u_max;
            const double tau_u = numeric::max_d(static_cast<double>(base_->period[j]), h_max);
            return numeric::exponential_tail(u_max, u_inf, h - h_max, tau_u);
        }
        if (h <= static_cast<double>(Cfg.horizons[0])) {
            bool ok_hi = false;
            const double u_hi = coupled_horizon_mae(0u, j, ok_hi);
            if (!ok_hi) return numeric::kNan;
            return numeric::segment_value(h, 0.0, static_cast<double>(Cfg.horizons[0]), 0.0, u_hi);
        }
        std::size_t hi_idx = 0u;
        while (hi_idx + 1u < H && h > static_cast<double>(Cfg.horizons[hi_idx])) {
            ++hi_idx;
        }
        bool ok_lo = false;
        bool ok_hi = false;
        const double u_lo = coupled_horizon_mae(hi_idx - 1u, j, ok_lo);
        const double u_hi = coupled_horizon_mae(hi_idx, j, ok_hi);
        if (!ok_lo || !ok_hi) return numeric::kNan;
        const double k_lo = static_cast<double>(Cfg.horizons[hi_idx - 1u]);
        const double k_hi = static_cast<double>(Cfg.horizons[hi_idx]);
        return numeric::segment_value(h, k_lo, k_hi, u_lo, u_hi);
    }

    const FusionHot<Cfg>* fus_ = nullptr;
    const EnsembleHot<Cfg>* base_ = nullptr;
    const CoupledHot<Cfg>* cpl_ = nullptr;
    std::int64_t t_now_ = 0;
    std::int64_t obs_count_ = 0;
    std::uint64_t schema_gen_ = 0;
    std::uint32_t epoch_ = 0;
    std::size_t cur_k_ = 0;
    std::size_t hold_start_k_ = 0;
    std::size_t settle_streak_ = 0;
    std::size_t max_seq_len_ = 0;

    std::array<ChannelHold, D> holds_{};
    std::array<double, D> sim_xhat_{};
    std::array<double, D> prev_xhat_{};
    std::array<double, D> epi_std_{};
    std::array<double, D> epi_prior_phys_{};
    std::array<double, D> epi_p0_{};
    std::array<double, D> prev_epi_std_{};
    std::array<std::array<double, D>, RING> sim_ring_{};
    std::array<std::int64_t, RING> sim_stamps_{};

    std::array<double, D> lo_b_{};
    std::array<double, D> hi_b_{};
    std::array<double, D> rate_cap_phys_{};
    std::array<double, D> eq_step_pull_{};
    std::array<double, D> trust_arr_{};
    std::array<double, D> ctrl_scale_{};
    std::array<double, D> eq_scale_{};
    std::array<double, D> asinh_knee_{};
    std::array<double, D> dist_drift_arr_{};
    std::array<double, D> epi_sig_phys_{};
    std::array<double, D> epi_damp_{};
    std::array<double, D> epi_cap_{};
    std::array<std::uint64_t, D> drive_mask_{};
    std::array<std::uint64_t, D> pair_compat_mask_{};
    std::array<bool, D> cold_{};
    std::array<bool, D> has_rate_arr_{};
    std::array<bool, D> has_eq_arr_{};
    std::array<bool, D> active_{};
    std::array<bool, D> do_rate_{};
    std::array<bool, D> do_eq_{};
    bool any_active_ = false;
    bool any_hold_ = false;
    bool any_eq_ = false;
    bool include_disturbance_ = true;
    bool initialized_ = false;
};

// Zero-heap batched rollout evaluating K candidate hold schedules from base_cursor at cur_k().
// - hold_masks: K * D (per-candidate) or D (shared across all K candidates), nonzero = held
// - hold_trajs: K * steps * D row-major [b * steps * D + s * D + j]
// - out_xhat:   K * (steps + 1) * D row-major [b * (steps + 1) * D + s * D + j]
// - out_epi:    empty (skip) or K * (steps + 1) * D row-major
template <auto Cfg>
[[nodiscard]] inline Status rollout_batch(
    const RolloutCursor<Cfg>& base_cursor,
    std::size_t K,
    std::span<const std::uint8_t> hold_masks,
    std::span<const double> hold_trajs,
    std::size_t steps,
    std::span<double> out_xhat,
    std::span<double> out_epi
) noexcept {
    constexpr std::size_t D = Cfg.capacity;
    if (!base_cursor.is_initialized()) return Status::NotReady;
    if (base_cursor.is_stale()) return Status::StaleCursor;
    if (K == 0u) return Status::Ok;

    // Overflow-checked size products (K * D, K * steps * D, K * (steps + 1) * D).
    constexpr std::size_t kMax = static_cast<std::size_t>(-1);
    if (steps >= kMax / D || K > kMax / ((steps + 1u) * D)) {
        return Status::InvalidArgument;
    }
    const bool shared_mask = (hold_masks.size() == D);
    if (!shared_mask && hold_masks.size() != K * D) {
        return Status::InvalidArgument;
    }
    if (hold_trajs.size() < K * steps * D) {
        return Status::InvalidArgument;
    }
    const std::size_t out_stride = (steps + 1u) * D;
    if (out_xhat.size() < K * out_stride) {
        return Status::InvalidArgument;
    }
    const bool write_epi = !out_epi.empty();
    if (write_epi && out_epi.size() < K * out_stride) {
        return Status::InvalidArgument;
    }

    const EnsembleHot<Cfg>* base = base_cursor.base_ptr();
    for (std::size_t b = 0; b < K; ++b) {
        const std::size_t mask_off = shared_mask ? 0u : (b * D);
        for (std::size_t j = 0; j < D; ++j) {
            if (hold_masks[mask_off + j] == 0u) continue;
            if (!base->is_registered(j)) return Status::SlotNotRegistered;
            for (std::size_t s = 0; s < steps; ++s) {
                const double hv = hold_trajs[(b * steps + s) * D + j];
                if (!numeric::is_finite(hv)) return Status::InvalidArgument;
                if (base->is_binary(j) && hv != 0.0 && hv != 1.0) {
                    return Status::InvalidArgument;
                }
            }
        }
    }

    RolloutCursor<Cfg> cur{};
    std::array<ChannelHold, D> holds_b{};
    for (std::size_t b = 0; b < K; ++b) {
        const std::size_t mask_off = shared_mask ? 0u : (b * D);
        for (std::size_t j = 0; j < D; ++j) {
            holds_b[j] = ChannelHold{
                .active = (hold_masks[mask_off + j] != 0u),
                .scalar = 0.0,
                .trajectory = {},
            };
        }
        const Status st_fork = base_cursor.fork(holds_b, cur);
        if (st_fork != Status::Ok) return st_fork;

        const std::size_t base_out = b * out_stride;
        const auto& x0 = cur.raw_xhat();
        const auto& e0 = cur.raw_epi();
        for (std::size_t j = 0; j < D; ++j) {
            out_xhat[base_out + j] = x0[j];
            if (write_epi) out_epi[base_out + j] = e0[j];
        }

        for (std::size_t s = 0; s < steps; ++s) {
            const Status st_step = cur.step_with([&](std::size_t, std::size_t j) noexcept -> double {
                return hold_trajs[(b * steps + s) * D + j];
            });
            if (st_step != Status::Ok) return st_step;

            const std::size_t row_out = base_out + (s + 1u) * D;
            const auto& xs = cur.raw_xhat();
            const auto& es = cur.raw_epi();
            for (std::size_t j = 0; j < D; ++j) {
                out_xhat[row_out + j] = xs[j];
                if (write_epi) out_epi[row_out + j] = es[j];
            }
        }
    }
    return Status::Ok;
}

// Analytical discrete-time local linearization x_{t+1} = A x_t + B u_t + c (zero-heap, freestanding).
template <auto Cfg>
struct LinearizedDynamics {
    static constexpr std::size_t D = Cfg.capacity;

    std::size_t n_states = 0u;
    std::size_t n_controls = 0u;
    std::array<std::size_t, D> state_slots{};
    std::array<std::size_t, D> control_slots{};
    std::array<std::array<double, D>, D> A{};
    std::array<std::array<double, D>, D> B{};
    std::array<double, D> c{};
    std::array<double, D> x0{};
    std::array<double, D> u0{};
};

[[nodiscard]] inline double feature_slope(
    double scale,
    double argument = 0.0,
    double divisor = 1.0,
    double gain = 1.0
) noexcept {
    const double factor = numeric::safe_hypot(1.0, argument);
    const double denominator = divisor * scale * factor;
    if (numeric::is_finite(denominator)) {
        return gain / denominator;
    }
    return (gain / scale) / factor / divisor;
}

template <auto Cfg>
[[nodiscard]] inline Status linearize_dynamics(
    const FusionHot<Cfg>& s,
    std::int64_t t_now,
    const EnsembleHot<Cfg>& base,
    std::span<const ChannelHold, Cfg.capacity> holds,
    LinearizedDynamics<Cfg>& out,
    bool include_disturbance = true
) noexcept {
    constexpr std::size_t D = Cfg.capacity;
    constexpr std::size_t RING = Cfg.fusion_ring_span;
    constexpr std::size_t NF_R = Cfg.fusion_rate_features();
    constexpr std::size_t OWN_POS = NF_R - 1u;

    if (base.has_timestamp == 0) return Status::NotReady;

    out = LinearizedDynamics<Cfg>{};
    std::array<double, D> x_lin{};
    for (std::size_t j = 0; j < D; ++j) {
        x_lin[j] = numeric::is_finite(s.xhat[j]) ? s.xhat[j] : base.last[j];
    }

    for (std::size_t j = 0; j < D; ++j) {
        if (!holds[j].active) continue;
        if (!base.is_registered(j)) return Status::SlotNotRegistered;
        const double fv = holds[j].scalar;
        if (!numeric::is_finite(fv)) return Status::InvalidArgument;
        if (base.is_binary(j) && (fv < 0.0 || fv > 1.0)) return Status::InvalidArgument;
        x_lin[j] = fv;
    }

    std::array<int, D> state_pos{};
    std::array<int, D> ctrl_pos{};
    state_pos.fill(-1);
    ctrl_pos.fill(-1);
    for (std::size_t j = 0; j < D; ++j) {
        if (!base.is_registered(j) || !numeric::is_finite(x_lin[j])) continue;
        const ChannelRole rj = base.role(j);
        if (!base.is_binary(j) && rj == ChannelRole::State) {
            state_pos[j] = static_cast<int>(out.n_states);
            out.state_slots[out.n_states] = j;
            out.x0[out.n_states] = x_lin[j];
            ++out.n_states;
        } else if (rj == ChannelRole::Control) {
            ctrl_pos[j] = static_cast<int>(out.n_controls);
            out.control_slots[out.n_controls] = j;
            out.u0[out.n_controls] = x_lin[j];
            ++out.n_controls;
        }
    }
    if (out.n_states == 0u) return Status::Ok;

    // Precompute channel feature scales & rollout physics parameters (identical to _init_rollout_numpy)
    std::array<double, D> ctrl_scale{};
    std::array<double, D> asinh_knee{};
    std::array<double, D> eq_scale{};
    std::array<bool, D> real_valid{};
    std::array<bool, D> real_ctrl{};
    std::array<bool, D> real_nonctrl{};
    std::array<std::uint64_t, D> drive_mask{};
    compute_channel_feature_scales<Cfg>(base, ctrl_scale, asinh_knee);
    for (std::size_t j = 0; j < D; ++j) {
        const ChannelRole rj = base.role(j);
        std::uint64_t dm = 0ull;
        for (std::size_t k = 0; k < D; ++k) {
            if (k != j && can_drive(base.role(k), rj) && s.allows_input(j, k)) dm |= (1ull << k);
        }
        drive_mask[j] = dm;
        const bool rv = !base.is_binary(j) && numeric::is_finite(base.first[j]) && base.scale[j] > 0.0;
        real_valid[j] = rv;
        real_ctrl[j] = rv && (rj == ChannelRole::Control);
        real_nonctrl[j] = rv && (rj != ChannelRole::Control);
        eq_scale[j] = (rv && rj == ChannelRole::Exogenous) ? ctrl_scale[j] : (rv ? base.scale[j] : 1.0);
    }

    const std::int64_t sim_t = t_now + 1;
    std::array<bool, D> finite_x{};
    std::array<double, D> x_clean{};
    for (std::size_t k = 0; k < D; ++k) {
        finite_x[k] = numeric::is_finite(x_lin[k]);
        x_clean[k] = finite_x[k] ? x_lin[k] : 0.0;
    }

    std::array<double, D> z_all{};
    std::array<double, D> dz_dx_z{};
    std::array<double, D> ze_all{};
    std::array<double, D> dze_dx{};
    for (std::size_t k = 0; k < D; ++k) {
        if (real_nonctrl[k] && finite_x[k]) {
            const double sc_k = ctrl_scale[k];
            const double knee_k = asinh_knee[k];
            const double u_k = numeric::normalized_delta(x_clean[k], base.first[k], sc_k);
            const double arg_k = u_k / knee_k;
            z_all[k] = (knee_k / 3.0) * std::asinh(arg_k);
            if (std::fabs(u_k) < numeric::kF64Max) {
                dz_dx_z[k] = feature_slope(sc_k, arg_k, 3.0);
            }
            const double eq_sc_k = eq_scale[k];
            const double u_eq_k = numeric::normalized_delta(x_clean[k], base.first[k], eq_sc_k);
            const double ze_raw = u_eq_k / 3.0;
            if (ze_raw > kEqLinCap) {
                ze_all[k] = kEqLinCap;
                dze_dx[k] = 0.0;
            } else if (ze_raw < -kEqLinCap) {
                ze_all[k] = -kEqLinCap;
                dze_dx[k] = 0.0;
            } else {
                ze_all[k] = ze_raw;
                dze_dx[k] = feature_slope(eq_sc_k, 0.0, 3.0);
            }
        } else if (real_ctrl[k] && finite_x[k]) {
            const double cs_k = ctrl_scale[k];
            const double u_k = numeric::normalized_delta(x_clean[k], base.first[k], cs_k);
            const double arg = u_k / 3.0;
            z_all[k] = 3.0 * std::asinh(arg);
            if (std::fabs(u_k) < numeric::kF64Max) {
                dz_dx_z[k] = feature_slope(cs_k, arg, 1.0);
            }
        }
    }

    const std::int64_t prev_t = sim_t - kVelLag;
    const std::size_t prev_slot = static_cast<std::size_t>(prev_t) % RING;
    const bool has_prev = (prev_t >= 0) && (s.ring_stamps[prev_slot] == prev_t);
    std::array<double, D> dz_all{};
    std::array<double, D> ddz_dx{};
    if (has_prev) {
        for (std::size_t k = 0; k < D; ++k) {
            if (real_valid[k] && finite_x[k] && numeric::is_finite(s.ring[prev_slot][k])) {
                const double cs_k = ctrl_scale[k];
                const double arg = numeric::normalized_delta(x_clean[k], s.ring[prev_slot][k], cs_k);
                dz_all[k] = std::asinh(arg);
                if (std::fabs(arg) < numeric::kF64Max) {
                    ddz_dx[k] = feature_slope(cs_k, arg, 1.0);
                }
            }
        }
    }

    std::array<double, D> blag_all{};
    std::array<double, D> dblag_dx{};
    for (std::size_t bi = 0; bi < D; ++bi) {
        if (!base.is_binary(bi)) continue;
        double bsum = 0.0;
        std::size_t bcnt = 0u;
        for (std::int64_t lag_b = kBinLagLo; lag_b <= kBinLagHi; ++lag_b) {
            const std::int64_t at = sim_t - lag_b;
            if (at >= 0) {
                const std::size_t sl = static_cast<std::size_t>(at) % RING;
                if (s.ring_stamps[sl] == at && numeric::is_finite(s.ring[sl][bi])) {
                    bsum += s.ring[sl][bi];
                    ++bcnt;
                }
            }
        }
        if (bcnt > 0u) {
            blag_all[bi] = bsum / static_cast<double>(bcnt);
            dblag_dx[bi] = 0.0;
        } else if (finite_x[bi]) {
            blag_all[bi] = x_clean[bi];
            dblag_dx[bi] = 1.0;
        }
    }

    // Per-state linearization
    for (std::size_t si = 0; si < out.n_states; ++si) {
        const std::size_t j = out.state_slots[si];
        const double xh_j = x_lin[j];
        const std::uint8_t rj = base.real_slot(j);
        const double sim_x0_j = numeric::is_finite(s.xhat[j]) ? s.xhat[j] : base.last[j];
        if (rj == kInvalidSlot || !numeric::is_finite(sim_x0_j) ||
            !numeric::is_finite(base.first[j]) || !(base.scale[j] > 0.0)) {
            out.A[si][si] = 1.0;
            out.c[si] = 0.0;
            continue;
        }

        const double sc_j = base.scale[j];
        const double fi_j = base.first[j];
        const std::uint64_t dmask = drive_mask[j];
        const bool has_lohi = numeric::is_finite(base.low[j]) && numeric::is_finite(base.high[j]);
        const double rng_j =
            has_lohi ? numeric::min_d(numeric::kF64Max, base.high[j] - base.low[j]) : 0.0;
        const double span_j = (rng_j > sc_j) ? rng_j : sc_j;

        double ctrl_cap_n = 0.0;
        for (std::size_t k = 0; k < D; ++k) {
            const double sim_xk = numeric::is_finite(s.xhat[k]) ? s.xhat[k] : base.last[k];
            if (((dmask >> k) & 1ull) != 0ull &&
                base.role(k) == ChannelRole::Control &&
                numeric::is_finite(sim_xk)) {
                ctrl_cap_n += std::fabs(s.rate_weights[rj][1u + k]) +
                              std::fabs(s.rate_weights[rj][1u + D + k]);
            }
        }
        ctrl_cap_n *= kCtrlCapGain;
        const double max_span_cap = numeric::max_d(kMaxRateScale, 0.5 * (span_j / sc_j));
        const double rc = numeric::max_d(
            numeric::max_d(kMaxRateScale, 3.5 * s.step_speed[rj]), ctrl_cap_n
        );
        const double rate_cap_n = numeric::min_d(numeric::min_d(rc, max_span_cap), kMaxRateCap);
        const double rate_cap_phys = numeric::min_d(rate_cap_n * sc_j, numeric::kF64Max);

        double lo_mult = 1.0;
        double hi_mult = 1.0;
        if (has_lohi && rng_j > 0.0 && s.rate_labels[rj] >= kWarmLabels &&
            numeric::is_finite(s.obs_mean[rj])) {
            const double pos = numeric::clamp_d((s.obs_mean[rj] - base.low[j]) / rng_j, 0.0, 1.0);
            lo_mult = numeric::clamp_d((pos - kPosLoTight) / kPosBlendSpan, kMinBoundMult, 1.0);
            hi_mult = numeric::clamp_d((kPosHiTight - pos) / kPosBlendSpan, kMinBoundMult, 1.0);
        }
        const double lo_b = numeric::max_d(
            -numeric::kF64Max,
            numeric::is_finite(base.low[j]) ? (base.low[j] - 4.0 * sc_j * lo_mult)
                                            : (sim_x0_j - 4.0 * sc_j)
        );
        const double hi_b = numeric::min_d(
            numeric::kF64Max,
            numeric::is_finite(base.high[j]) ? (base.high[j] + 4.0 * sc_j * hi_mult)
                                             : (sim_x0_j + 4.0 * sc_j)
        );

        std::size_t n_other_real_j = 0u;
        for (std::size_t k = 0; k < D; ++k) {
            const double sim_xk = numeric::is_finite(s.xhat[k]) ? s.xhat[k] : base.last[k];
            if (((dmask >> k) & 1ull) != 0ull && real_nonctrl[k] && numeric::is_finite(sim_xk)) {
                ++n_other_real_j;
            }
        }
        const bool has_rate_j = (s.rate_labels[rj] >= kWarmLabels);
        const bool has_eq_j = (s.eq_labels[rj] >= kWarmLabels) && (n_other_real_j >= 1u);
        if (!has_rate_j && !has_eq_j) {
            out.A[si][si] = 1.0;
            out.c[si] = 0.0;
            continue;
        }

        double eq_pull = 0.0;
        if (has_eq_j) {
            double eq_skill = 0.0;
            if (s.eq_mad[rj] > 1e-6) {
                eq_skill = numeric::clamp_d(1.0 - s.eq_err[rj] / s.eq_mad[rj], 0.0, 1.0);
            } else if (s.eq_labels[rj] < 15) {
                eq_skill = 0.5;
            }
            const double step_frac = (s.step_speed[rj] * sc_j) / span_j;
            const double speed_ratio = numeric::max_d(1.0, step_frac / kRefStepFrac);
            const double cadence_pull = kEqPull * speed_ratio * eq_skill;
            const double high_skill =
                numeric::max_d(0.0, (eq_skill - kSkillBoostLo) / (1.0 - kSkillBoostLo));
            const double skill_pull = kEqPull * eq_skill + 0.22 * high_skill * high_skill;
            eq_pull = numeric::min_d(kEqPullMax, numeric::max_d(cadence_pull, skill_pull));

            double ctrl_w = 0.0;
            double other_w = 0.0;
            for (std::size_t k = 0; k < D; ++k) {
                if (((dmask >> k) & 1ull) == 0ull) continue;
                const double w_mag = std::fabs(s.rate_weights[rj][1u + k]) +
                                     std::fabs(s.rate_weights[rj][1u + D + k]);
                if (base.role(k) == ChannelRole::Control) {
                    ctrl_w += w_mag;
                } else {
                    other_w += w_mag;
                }
            }
            const double tot_w = ctrl_w + other_w;
            const double ctrl_frac = (tot_w > 1e-9) ? (ctrl_w / tot_w) : 0.0;
            double unactuated = 1.0 - ctrl_frac / kActGuard;
            if (unactuated > 0.0 && eq_skill > 0.55) {
                if (unactuated > 1.0) unactuated = 1.0;
                const double eq_hi = numeric::min_d(1.0, (eq_skill - 0.55) / 0.35);
                double eq_adv = 0.0;
                if (s.shadow_count[rj] >= kShadowWarm && s.shadow_err[rj] > 1e-9) {
                    const double eq_mae_phys = 3.0 * sc_j * s.eq_err[rj];
                    const double adv = 1.0 - eq_mae_phys / s.shadow_err[rj];
                    if (adv > 0.0) eq_adv = numeric::min_d(1.0, adv);
                }
                const double static_pull = numeric::min_d(
                    kStaticPullMax,
                    unactuated * (0.90 * eq_hi * eq_hi + 0.35 * eq_adv * eq_skill)
                );
                if (static_pull > eq_pull) eq_pull = static_pull;
            }
        }
        const double trust_j = compute_trust<Cfg>(
            s, base, j, rj, ChannelRole::State, sc_j, span_j, has_rate_j, has_eq_j
        );
        const double alpha_eq = trust_j * eq_pull;
        const bool do_eq_j = has_eq_j && (alpha_eq > 0.0);
        const double dist_drift_j =
            (include_disturbance && s.dist_prob[rj] >= kDistRolloutMinProb)
                ? (s.dist_prob[rj] * s.dist_drift[rj])
                : 0.0;

        std::array<double, D> d_acc{};
        std::array<double, D> d_rate{};
        double rate_val = 0.0;
        if (has_rate_j) {
            double rw_own = s.rate_weights[rj][OWN_POS];
            if (rw_own > -kMinDamp) rw_own = -kMinDamp;
            double acc = s.rate_weights[rj][0] + rw_own * z_all[j];
            d_acc[j] += rw_own * dz_dx_z[j];
            const double ps_j = eq_scale[j];
            for (std::size_t k = 0; k < D; ++k) {
                if (((dmask >> k) & 1ull) == 0ull || !finite_x[k]) continue;
                const double w1 = s.rate_weights[rj][1u + k];
                const double w2 = s.rate_weights[rj][1u + D + k];
                if (base.is_binary(k)) {
                    acc += w1 * x_clean[k] + w2 * blag_all[k];
                    d_acc[k] += w1 + w2 * dblag_dx[k];
                } else {
                    const bool pair_ok =
                        real_nonctrl[j] && real_nonctrl[k] &&
                        std::fabs(base.first[k] - fi_j) <= 10.0 * ps_j &&
                        eq_scale[k] <= 5.0 * ps_j &&
                        ps_j <= 5.0 * eq_scale[k];
                    if (pair_ok) {
                        const double diff_jk = numeric::normalized_delta(x_clean[k], xh_j, ps_j);
                        acc += w1 * (std::asinh(diff_jk) / 3.0) + w2 * dz_all[k];
                        const double g_jk = (std::fabs(diff_jk) < numeric::kF64Max)
                                                ? feature_slope(ps_j, diff_jk, 3.0, w1)
                                                : 0.0;
                        d_acc[k] += g_jk + w2 * ddz_dx[k];
                        d_acc[j] -= g_jk;
                    } else {
                        acc += w1 * z_all[k] + w2 * dz_all[k];
                        d_acc[k] += w1 * dz_dx_z[k] + w2 * ddz_dx[k];
                    }
                }
            }
            const double raw_rate = acc * sc_j;
            if (raw_rate >= rate_cap_phys) {
                rate_val = rate_cap_phys;
            } else if (raw_rate <= -rate_cap_phys) {
                rate_val = -rate_cap_phys;
            } else {
                rate_val = raw_rate;
                for (std::size_t k = 0; k < D; ++k) d_rate[k] = d_acc[k] * sc_j;
            }
        }

        const double nx_pre = xh_j + trust_j * rate_val + dist_drift_j;
        std::array<double, D> d_nx{};
        for (std::size_t k = 0; k < D; ++k) d_nx[k] = trust_j * d_rate[k];
        d_nx[j] += 1.0;

        double nx_raw = nx_pre;
        if (do_eq_j) {
            double se_raw = s.eq_weights[rj][0];
            for (std::size_t k = 0; k < D; ++k) {
                if (((dmask >> k) & 1ull) != 0ull && real_nonctrl[k]) {
                    se_raw += s.eq_weights[rj][1u + k] * ze_all[k];
                }
            }
            double se = se_raw;
            std::array<double, D> d_se{};
            if (se_raw >= kEqLinCap) {
                se = kEqLinCap;
            } else if (se_raw <= -kEqLinCap) {
                se = -kEqLinCap;
            } else {
                for (std::size_t k = 0; k < D; ++k) {
                    if (((dmask >> k) & 1ull) != 0ull && real_nonctrl[k]) {
                        d_se[k] = s.eq_weights[rj][1u + k] * dze_dx[k];
                    }
                }
            }
            const double z_eq_raw = numeric::physical_value(fi_j, sc_j, se * 3.0);
            double z_eq = z_eq_raw;
            std::array<double, D> d_zeq{};
            if (z_eq_raw >= hi_b) {
                z_eq = hi_b;
            } else if (z_eq_raw <= lo_b) {
                z_eq = lo_b;
            } else {
                const double units = 3.0 * sc_j;
                const bool fin_u = numeric::is_finite(units);
                for (std::size_t k = 0; k < D; ++k) {
                    d_zeq[k] = fin_u ? (units * d_se[k]) : ((sc_j * d_se[k]) * 3.0);
                }
            }
            nx_raw = numeric::linear_value(nx_pre, z_eq, alpha_eq);
            for (std::size_t k = 0; k < D; ++k) {
                d_nx[k] = (1.0 - alpha_eq) * d_nx[k] + alpha_eq * d_zeq[k];
            }
        }

        double nx_val = nx_raw;
        if (nx_raw >= hi_b) {
            nx_val = hi_b;
            d_nx.fill(0.0);
        } else if (nx_raw <= lo_b) {
            nx_val = lo_b;
            d_nx.fill(0.0);
        }

        double lin_pred = 0.0;
        for (std::size_t sk = 0; sk < out.n_states; ++sk) {
            const double a_val = d_nx[out.state_slots[sk]];
            if (!numeric::is_finite(a_val)) return Status::InvalidArgument;
            out.A[si][sk] = a_val;
            lin_pred += a_val * out.x0[sk];
        }
        for (std::size_t uk = 0; uk < out.n_controls; ++uk) {
            const double b_val = d_nx[out.control_slots[uk]];
            if (!numeric::is_finite(b_val)) return Status::InvalidArgument;
            out.B[si][uk] = b_val;
            lin_pred += b_val * out.u0[uk];
        }
        const double c_val = nx_val - lin_pred;
        if (!numeric::is_finite(c_val)) return Status::InvalidArgument;
        out.c[si] = c_val;
    }

    return Status::Ok;
}

[[nodiscard]] inline double first_passage(
    std::span<const double> knots_t,
    std::span<const double> knots_y,
    double level,
    Direction direction
) noexcept {
    if (knots_t.empty() || knots_t.size() != knots_y.size()) return numeric::kInf;
    const double sign = (direction == Direction::Above) ? 1.0 : -1.0;
    if (numeric::is_finite(knots_y[0]) && sign * knots_y[0] >= sign * level) {
        return knots_t[0];
    }
    for (std::size_t a = 1; a < knots_t.size(); ++a) {
        const double p = knots_y[a - 1u];
        const double q = knots_y[a];
        if (numeric::brackets_level(p, q, level, sign)) {
            return numeric::segment_value(level, p, q, knots_t[a - 1u], knots_t[a]);
        }
    }
    return numeric::kInf;
}

} // namespace echo::fusion
