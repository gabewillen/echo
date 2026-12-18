#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>

#include "echo/concepts.hpp"
#include "echo/config.hpp"
#include "echo/numeric.hpp"

namespace echo {

namespace detail {

template <std::size_t Width>
[[nodiscard]] constexpr std::uint64_t full_mask() noexcept {
    static_assert(Width <= 64u, "Bitmask width must be <= 64");
    if constexpr (Width == 64u) {
        return ~0ull;
    } else {
        return (1ull << Width) - 1ull;
    }
}

} // namespace detail

// ============================================================================
// Hot State Sub-Arenas (trivially copyable POD, zero-initialized for .bss)
// ============================================================================

template <auto Cfg>
struct EnsembleHot {
    static_assert(Cfg.is_valid(), "Invalid echo::Config");

    static constexpr std::size_t D = Cfg.capacity;
    static constexpr std::size_t H = Cfg.num_horizons;
    static constexpr std::size_t W = Cfg.width;
    static constexpr std::size_t DF = Cfg.d_features();
    static constexpr std::size_t ARF = Cfg.ar_features;
    static constexpr std::size_t SF = Cfg.s_features;
    static constexpr std::size_t EF = Cfg.elf_features;
    static constexpr std::size_t IA = Cfg.issued_arms;
    static constexpr std::size_t TA = Cfg.total_arms;

    // Clock and schema metadata
    std::int64_t count;
    std::int64_t timestamp;
    std::uint8_t has_timestamp;
    std::array<std::uint8_t, 3> _pad0;
    // Live-state generation token (not part of the logical model state): bumped by init() and by
    // every successful checkpoint::deserialize() so RolloutCursors created before a restore report
    // StaleCursor. Serialized as 0 and ignored when restoring.
    std::uint32_t restore_epoch;
    std::uint64_t registered_mask;
    std::uint64_t binary_mask;
    std::uint64_t schema_generation;
    std::array<std::uint8_t, D> real_slot_map;
    std::array<ChannelRole, D> roles;

    // Precomputed orthogonal Fourier basis (24 x W), filled by init()
    std::array<std::array<double, W>, EF> fourier;

    // Per-channel running scalars & standalone outlier gate buffer
    std::array<double, D> last;
    std::array<double, D> last_time;
    std::array<double, D> first;
    std::array<double, D> scale;
    std::array<double, D> low;
    std::array<double, D> high;
    std::array<std::array<double, 9>, D> packet_buffer;
    std::array<std::int64_t, D> packets;
    std::array<std::int64_t, D> rejections;
    std::array<std::uint16_t, D> period;
    std::array<double, D> period_score;

    // Online learner weights & packed upper-triangular RLS precision matrices
    std::array<std::array<std::array<double, ARF>, D>, H> nlinear_weights;
    std::array<std::array<numeric::SymMatrix<ARF>, D>, H> nlinear_precision;

    std::array<std::array<std::array<double, DF>, D>, H> dlinear_weights;

    std::array<std::array<std::array<double, EF>, D>, H> elf_weights;
    std::array<std::array<numeric::SymMatrix<EF>, D>, H> elf_precision;

    std::array<std::array<std::array<double, SF>, D>, H> analog_weights;
    std::array<std::array<numeric::SymMatrix<SF>, D>, H> analog_precision;

    std::array<std::array<std::array<double, SF>, D>, H> cumulative_weights;
    std::array<std::array<numeric::SymMatrix<SF>, D>, H> cumulative_precision;

    // Risk tracking & current issued forecasts (float32 matching Python)
    std::array<std::array<std::array<double, IA>, D>, H> risk;
    std::array<std::array<std::int64_t, D>, H> risk_count;
    std::array<std::array<double, D>, H> risk_time;
    std::array<std::array<std::array<float, D>, H>, TA> current;
    std::array<std::array<std::int64_t, D>, H> labels;

    [[nodiscard]] constexpr bool is_binary(std::size_t j) const noexcept {
        if constexpr (Cfg.static_schema) {
            return Cfg.static_is_binary(j);
        } else {
            return ((binary_mask >> j) & 1ull) != 0ull;
        }
    }

    [[nodiscard]] constexpr bool is_registered(std::size_t j) const noexcept {
        if constexpr (Cfg.static_schema) {
            return j < D;
        } else {
            return j < D && (((registered_mask >> j) & 1ull) != 0ull);
        }
    }

    [[nodiscard]] constexpr std::uint8_t real_slot(std::size_t j) const noexcept {
        if constexpr (Cfg.static_schema) {
            return Cfg.static_real_slot(j);
        } else {
            return real_slot_map[j];
        }
    }

    [[nodiscard]] constexpr ChannelRole role(std::size_t j) const noexcept {
        if constexpr (Cfg.static_schema) {
            return Cfg.static_role(j);
        } else {
            return roles[j];
        }
    }

    [[nodiscard]] constexpr bool all_binary() const noexcept {
        if constexpr (Cfg.static_schema) {
            for (std::size_t j = 0; j < D; ++j) {
                if (!Cfg.static_is_binary(j)) return false;
            }
            return true;
        } else {
            const std::uint64_t full = detail::full_mask<D>();
            return (binary_mask & full) == full;
        }
    }

    void reset_channel(std::size_t j) noexcept {
        const double inv_r = numeric::min_d(numeric::kPrecisionCap, 1.0 / Cfg.ridge);
        const double inv_w = 1.0 / static_cast<double>(W);
        last[j] = numeric::kNan;
        last_time[j] = 0.0;
        first[j] = 0.0;
        scale[j] = 1.0;
        low[j] = numeric::kInf;
        high[j] = -numeric::kInf;
        for (std::size_t q = 0; q < 9u; ++q) packet_buffer[j][q] = numeric::kNan;
        packets[j] = 0;
        rejections[j] = 0;
        period[j] = 1440u;
        period_score[j] = 0.0;

        for (std::size_t h = 0; h < H; ++h) {
            for (std::size_t q = 0; q < ARF; ++q) nlinear_weights[h][j][q] = 0.0;
            nlinear_precision[h][j].set_identity(inv_r);

            for (std::size_t q = 0; q < 2u * W; ++q) dlinear_weights[h][j][q] = inv_w;
            dlinear_weights[h][j][2u * W] = 0.0;
            dlinear_weights[h][j][2u * W + 1u] = 0.0;

            for (std::size_t q = 0; q < EF; ++q) elf_weights[h][j][q] = 0.0;
            elf_precision[h][j].set_identity(inv_r);

            for (std::size_t q = 0; q < SF; ++q) {
                analog_weights[h][j][q] = 0.0;
                cumulative_weights[h][j][q] = 0.0;
            }
            analog_precision[h][j].set_identity(inv_r);
            cumulative_precision[h][j].set_identity(inv_r);

            for (std::size_t k = 0; k < IA; ++k) risk[h][j][k] = 0.0;
            risk_count[h][j] = 0;
            risk_time[h][j] = 0.0;
            labels[h][j] = 0;
            for (std::size_t a = 0; a < TA; ++a) {
                current[a][h][j] = static_cast<float>(numeric::kNan);
            }
        }
    }

    void init() noexcept {
        count = 0;
        timestamp = 0;
        has_timestamp = 0;
        for (auto& b : _pad0) b = 0;
        restore_epoch = restore_epoch + 1u; // invalidate cursors bound to the pre-init state
        schema_generation = 0;
        if constexpr (Cfg.static_schema) {
            registered_mask = detail::full_mask<D>();
            binary_mask = Cfg.binary_mask;
            for (std::size_t j = 0; j < D; ++j) {
                real_slot_map[j] = Cfg.static_real_slot(j);
                roles[j] = Cfg.static_role(j);
            }
        } else {
            registered_mask = 0;
            binary_mask = 0;
            for (std::size_t j = 0; j < D; ++j) {
                real_slot_map[j] = kInvalidSlot;
                roles[j] = ChannelRole::State;
            }
        }

        // Precompute orthogonal Fourier basis (12 harmonics -> 24 rows x W)
        constexpr double pi = 3.141592653589793238462643383279502884;
        const double amp = std::sqrt(2.0 / static_cast<double>(W));
        for (std::size_t k = 1; k <= 12u; ++k) {
            const std::size_t r_cos = 2u * (k - 1u);
            const std::size_t r_sin = r_cos + 1u;
            for (std::size_t q = 0; q < W; ++q) {
                const double theta =
                    2.0 * pi * static_cast<double>(k) * static_cast<double>(q) /
                    static_cast<double>(W);
                fourier[r_cos][q] = amp * std::cos(theta);
                fourier[r_sin][q] = amp * std::sin(theta);
            }
        }

        for (std::size_t j = 0; j < D; ++j) {
            reset_channel(j);
        }
    }
};

template <auto Cfg>
struct CoupledHot {
    static constexpr std::size_t D = Cfg.capacity;
    static constexpr std::size_t H = Cfg.num_horizons;
    static constexpr std::size_t F = Cfg.context_width();
    static constexpr std::size_t G = Cfg.shrink_grid_size;
    static constexpr double kPrecInit = 0.1;

    // Replaces cpl.stamps[481]: any origin < valid_since is invalidated (e.g. after retire()).
    std::int64_t valid_since;

    // Admission buffers & counters
    std::array<std::array<double, 7>, D> buffer;
    std::array<std::int64_t, D> raw_count;
    std::array<std::int64_t, D> clipped;
    std::array<std::int64_t, D> quarantined;
    std::array<std::array<double, 21>, D> seed_buffer;
    std::array<std::int64_t, D> seed_count;
    std::array<std::array<double, 63>, D> trusted_buffer;
    std::array<std::int64_t, D> trusted_count;
    std::array<double, D> reference_scale;
    std::array<std::int64_t, D> rejected_extreme;
    std::array<double, D> move_ratio;
    std::array<std::array<double, 5>, D> pending_buffer;
    std::array<std::int64_t, D> pending_count;
    std::array<double, D> ewma_fast;
    std::array<double, D> ewma_slow;

    // Coupled RLS heads (shared packed symmetric precision per horizon)
    std::array<std::array<std::array<double, F>, D>, H> weights;
    std::array<numeric::SymMatrix<F>, H> precision;

    // Coupled risk, gate MAE, and current predictions
    std::array<std::array<std::array<double, 2>, D>, H> risk;
    std::array<std::array<std::int64_t, D>, H> counts;
    std::array<std::array<double, D>, H> clock;
    std::array<std::array<std::array<double, D>, H>, 2> current;
    std::array<std::array<std::int64_t, D>, H> labels;

    std::array<std::array<std::array<double, G>, D>, H> gate_mae;
    std::array<std::array<std::int64_t, D>, H> gate_count;
    std::array<std::array<double, D>, H> gate_clock;

    void reset_channel(std::size_t j) noexcept {
        for (std::size_t q = 0; q < 7u; ++q) buffer[j][q] = numeric::kNan;
        raw_count[j] = 0;
        clipped[j] = 0;
        quarantined[j] = 0;
        for (std::size_t q = 0; q < 21u; ++q) seed_buffer[j][q] = numeric::kNan;
        seed_count[j] = 0;
        for (std::size_t q = 0; q < 63u; ++q) trusted_buffer[j][q] = numeric::kNan;
        trusted_count[j] = 0;
        reference_scale[j] = 1.0;
        rejected_extreme[j] = 0;
        move_ratio[j] = 1.0;
        for (std::size_t q = 0; q < 5u; ++q) pending_buffer[j][q] = numeric::kNan;
        pending_count[j] = 0;
        ewma_fast[j] = numeric::kNan;
        ewma_slow[j] = numeric::kNan;

        for (std::size_t h = 0; h < H; ++h) {
            for (std::size_t f = 0; f < F; ++f) weights[h][j][f] = 0.0;
            risk[h][j][0] = 0.0;
            risk[h][j][1] = 0.0;
            counts[h][j] = 0;
            clock[h][j] = 0.0;
            current[0][h][j] = numeric::kNan;
            current[1][h][j] = numeric::kNan;
            labels[h][j] = 0;
            for (std::size_t g = 0; g < G; ++g) gate_mae[h][j][g] = 0.0;
            gate_count[h][j] = 0;
            gate_clock[h][j] = 0.0;
        }
    }

    void init() noexcept {
        valid_since = 0;
        for (std::size_t h = 0; h < H; ++h) {
            precision[h].set_identity(kPrecInit);
        }
        for (std::size_t j = 0; j < D; ++j) {
            reset_channel(j);
        }
    }
};

template <auto Cfg>
struct FusionHot {
    static constexpr std::size_t D = Cfg.capacity;
    static constexpr std::size_t R = Cfg.real_storage_count();
    static constexpr std::size_t NF_R = Cfg.fusion_rate_features();
    static constexpr std::size_t NF_E = Cfg.fusion_eq_features();
    static constexpr std::size_t RING = Cfg.fusion_ring_span;
    static constexpr std::size_t SA = Cfg.shadow_ages_count;
    static constexpr double kRateRidge = 20.0;
    static constexpr double kEqRidge = 5.0;

    // All-channel state (binary + real)
    std::array<double, D> xhat;
    std::array<std::array<double, D>, RING> ring;
    std::array<std::int64_t, RING> ring_stamps;
    std::array<double, D> last_obs;
    std::array<std::int64_t, D> last_time;

    // Real-only target rows (sized to Cfg.max_real instead of Cfg.capacity!)
    std::array<std::array<double, NF_R>, R> rate_weights;
    std::array<numeric::SymMatrix<NF_R>, R> rate_precision;
    std::array<std::array<double, NF_E>, R> eq_weights;
    std::array<numeric::SymMatrix<NF_E>, R> eq_precision;
    std::array<std::array<double, NF_R>, R> phi_acc;

    std::array<std::int64_t, R> rate_labels;
    std::array<std::int64_t, R> eq_labels;
    std::array<std::int64_t, R> dt_acc;

    std::array<double, R> step_speed;
    std::array<double, R> obs_mean;
    std::array<double, R> eq_err;
    std::array<double, R> eq_mad;

    std::array<double, R> shadow_xhat;
    std::array<double, R> shadow_anchor;
    std::array<std::int64_t, R> shadow_age;
    std::array<double, R> shadow_err;
    std::array<double, R> shadow_frz;
    std::array<std::int64_t, R> shadow_count;

    // Purely observational multi-age shadow-blackout probe (ages 5, 15, 45, 135)
    std::array<double, R> shadow_long_xhat;
    std::array<std::int64_t, R> shadow_long_age;
    std::array<std::array<double, SA>, R> shadow_age_err;
    std::array<std::array<std::int64_t, SA>, R> shadow_age_count;

    // Online sticky 0/1 latent disturbance switching filter (real-indexed)
    std::array<double, R> dist_prob;
    std::array<double, R> dist_drift;
    std::array<double, R> dist_scale;
    std::array<std::int64_t, R> dist_count;
    // Signed two-sided CUSUM statistics and their slow innovation reference (format v4)
    std::array<double, R> dist_cusum_pos;
    std::array<double, R> dist_cusum_neg;
    std::array<double, R> dist_bias;
    // Huber-clipped, quiet-frozen shadow MAE for rate noise scale
    std::array<double, R> shadow_noise;

    // Optional per-target driver sparsity (bit j enables allowed_inputs[j])
    std::uint64_t input_restricted_mask;
    std::array<std::uint64_t, D> allowed_inputs;

    [[nodiscard]] constexpr bool allows_input(std::size_t target, std::size_t source) const noexcept {
        if (((input_restricted_mask >> target) & 1ull) == 0ull) {
            return true;
        }
        return ((allowed_inputs[target] >> source) & 1ull) != 0ull;
    }

    void reset_real_row(std::size_t r) noexcept {
        for (std::size_t k = 0; k < NF_R; ++k) {
            rate_weights[r][k] = 0.0;
            phi_acc[r][k] = 0.0;
        }
        rate_precision[r].set_identity(1.0 / kRateRidge);
        for (std::size_t k = 0; k < NF_E; ++k) {
            eq_weights[r][k] = 0.0;
        }
        eq_precision[r].set_identity(1.0 / kEqRidge);
        rate_labels[r] = 0;
        eq_labels[r] = 0;
        dt_acc[r] = 0;
        step_speed[r] = 0.0;
        obs_mean[r] = numeric::kNan;
        eq_err[r] = 0.0;
        eq_mad[r] = 0.0;
        shadow_xhat[r] = numeric::kNan;
        shadow_anchor[r] = numeric::kNan;
        shadow_age[r] = 0;
        shadow_err[r] = 0.0;
        shadow_frz[r] = 0.0;
        shadow_count[r] = 0;
        shadow_long_xhat[r] = numeric::kNan;
        shadow_long_age[r] = 0;
        for (std::size_t ai = 0; ai < SA; ++ai) {
            shadow_age_err[r][ai] = 0.0;
            shadow_age_count[r][ai] = 0;
        }
        dist_prob[r] = 0.0;
        dist_drift[r] = 0.0;
        dist_scale[r] = 0.0;
        dist_count[r] = 0;
        dist_cusum_pos[r] = 0.0;
        dist_cusum_neg[r] = 0.0;
        dist_bias[r] = 0.0;
        shadow_noise[r] = 0.0;
    }

    void init() noexcept {
        for (std::size_t j = 0; j < D; ++j) {
            xhat[j] = numeric::kNan;
            last_obs[j] = numeric::kNan;
            last_time[j] = -1;
            for (std::size_t s = 0; s < RING; ++s) {
                ring[s][j] = numeric::kNan;
            }
        }
        for (std::size_t s = 0; s < RING; ++s) {
            ring_stamps[s] = -1;
        }
        for (std::size_t r = 0; r < R; ++r) {
            reset_real_row(r);
        }
        input_restricted_mask = 0ull;
        for (std::size_t j = 0; j < D; ++j) {
            allowed_inputs[j] = 0ull;
        }
    }
};

// Combined hot arena for CoupledForecaster (recommended for fast internal SRAM / DTCM).
template <auto Cfg>
struct HotState {
    EnsembleHot<Cfg> ens;
    CoupledHot<Cfg> cpl;
    FusionHot<Cfg> fus;

    void init() noexcept {
        ens.init();
        cpl.init();
        fus.init();
    }
};

// ============================================================================
// Horizon Ring Arenas (cold per-step rings: SRAM or PSRAM/SDRAM)
// ============================================================================

template <auto Cfg>
struct EnsembleRings {
    static constexpr std::size_t D = Cfg.capacity;
    static constexpr std::size_t H = Cfg.num_horizons;
    static constexpr std::size_t B = Cfg.buckets();
    static constexpr std::size_t IA = Cfg.issued_arms;
    static constexpr std::size_t ISSUED_TOTAL = Cfg.issued_ring_total();
    static constexpr std::array<std::size_t, H> kIssuedOffsets = Cfg.issued_ring_offsets();

    // Compact 481 x D uint16_t age ring (sentinel kAgeNan = 0xFFFF for NaN)
    std::array<std::array<std::uint16_t, D>, B> ages;

    // Ragged per-horizon issued arms (916 x D x 11 float32 for default horizons)
    std::array<std::array<std::array<float, IA>, D>, ISSUED_TOTAL> issued;

    // Ragged per-horizon packed power-of-two forecast scales (5 bits per arm, 12 arms max)
    std::array<std::array<std::int64_t, D>, ISSUED_TOTAL> issued_scale;

    [[nodiscard]] std::uint16_t age_at(std::int64_t tick, std::size_t j) const noexcept {
        return ages[static_cast<std::size_t>(tick) % B][j];
    }

    void set_age(std::int64_t tick, std::size_t j, std::uint16_t val) noexcept {
        ages[static_cast<std::size_t>(tick) % B][j] = val;
    }

    static constexpr std::size_t issued_slot(std::size_t h, std::int64_t tick) noexcept {
        return kIssuedOffsets[h] + (static_cast<std::size_t>(tick) % Cfg.issued_ring_len(h));
    }

    [[nodiscard]] float* issued_ptr(std::size_t h, std::int64_t tick, std::size_t j) noexcept {
        return issued[issued_slot(h, tick)][j].data();
    }

    [[nodiscard]] const float* issued_ptr(std::size_t h, std::int64_t tick, std::size_t j) const noexcept {
        return issued[issued_slot(h, tick)][j].data();
    }

    [[nodiscard]] std::int64_t& issued_scale_at(std::size_t h, std::int64_t tick, std::size_t j) noexcept {
        return issued_scale[issued_slot(h, tick)][j];
    }

    [[nodiscard]] std::int64_t issued_scale_at(std::size_t h, std::int64_t tick, std::size_t j) const noexcept {
        return issued_scale[issued_slot(h, tick)][j];
    }

    void clear_channel_issued(std::size_t j) noexcept {
        const float nan32 = static_cast<float>(numeric::kNan);
        for (std::size_t s = 0; s < ISSUED_TOTAL; ++s) {
            for (std::size_t k = 0; k < IA; ++k) {
                issued[s][j][k] = nan32;
            }
            issued_scale[s][j] = 0;
        }
    }

    void clear_channel(std::size_t j) noexcept {
        for (std::size_t b = 0; b < B; ++b) {
            ages[b][j] = kAgeNan;
        }
        clear_channel_issued(j);
    }

    void init() noexcept {
        const float nan32 = static_cast<float>(numeric::kNan);
        for (std::size_t b = 0; b < B; ++b) {
            for (std::size_t j = 0; j < D; ++j) {
                ages[b][j] = kAgeNan;
            }
        }
        for (std::size_t s = 0; s < ISSUED_TOTAL; ++s) {
            for (std::size_t j = 0; j < D; ++j) {
                for (std::size_t k = 0; k < IA; ++k) {
                    issued[s][j][k] = nan32;
                }
                issued_scale[s][j] = 0;
            }
        }
    }
};

template <auto Cfg>
struct CoupledRings {
    static constexpr std::size_t D = Cfg.capacity;
    static constexpr std::size_t H = Cfg.num_horizons;
    static constexpr std::size_t B = Cfg.buckets();
    static constexpr std::size_t F = Cfg.context_width();
    static constexpr std::size_t ISSUED_TOTAL = Cfg.issued_ring_total();
    static constexpr std::size_t INTERP_TOTAL = Cfg.interp_ring_total();
    static constexpr std::array<std::size_t, H> kIssuedOffsets = Cfg.issued_ring_offsets();
    static constexpr std::array<std::size_t, H> kInterpOffsets = Cfg.interp_ring_offsets();

    // Pooled context & correction bounds ring (481 rows; no stamps, no anchor_ring!)
    std::array<std::array<double, F>, B> contexts;
    std::array<std::array<double, D>, B> bounds;

    // Ragged coupled issued ring (916 x D float64 for default horizons)
    std::array<std::array<double, D>, ISSUED_TOTAL> issued;

    // Ragged bases & blended rings (1386 x D float64 each)
    std::array<std::array<double, D>, INTERP_TOTAL> bases;
    std::array<std::array<double, D>, INTERP_TOTAL> blended;

    // Public coupled forecast curve ring for exact error(delta_t) residuals:
    // fused anchor at tick t (B x D) + post-gate shifted coupled knots (INTERP_TOTAL x D).
    std::array<std::array<double, D>, B> forecast_anchor;
    std::array<std::array<double, D>, INTERP_TOTAL> forecast_knots;

    static constexpr std::size_t issued_slot(std::size_t h, std::int64_t tick) noexcept {
        return kIssuedOffsets[h] + (static_cast<std::size_t>(tick) % Cfg.issued_ring_len(h));
    }

    static constexpr std::size_t interp_slot(std::size_t h, std::int64_t tick) noexcept {
        return kInterpOffsets[h] + (static_cast<std::size_t>(tick) % Cfg.interp_ring_len(h));
    }

    [[nodiscard]] double& issued_at(std::size_t h, std::int64_t tick, std::size_t j) noexcept {
        return issued[issued_slot(h, tick)][j];
    }
    [[nodiscard]] double issued_at(std::size_t h, std::int64_t tick, std::size_t j) const noexcept {
        return issued[issued_slot(h, tick)][j];
    }

    [[nodiscard]] double& base_at(std::size_t h, std::int64_t tick, std::size_t j) noexcept {
        return bases[interp_slot(h, tick)][j];
    }
    [[nodiscard]] double base_at(std::size_t h, std::int64_t tick, std::size_t j) const noexcept {
        return bases[interp_slot(h, tick)][j];
    }

    [[nodiscard]] double& blended_at(std::size_t h, std::int64_t tick, std::size_t j) noexcept {
        return blended[interp_slot(h, tick)][j];
    }
    [[nodiscard]] double blended_at(std::size_t h, std::int64_t tick, std::size_t j) const noexcept {
        return blended[interp_slot(h, tick)][j];
    }

    [[nodiscard]] double& forecast_anchor_at(std::int64_t tick, std::size_t j) noexcept {
        return forecast_anchor[static_cast<std::size_t>(tick) % B][j];
    }
    [[nodiscard]] double forecast_anchor_at(std::int64_t tick, std::size_t j) const noexcept {
        return forecast_anchor[static_cast<std::size_t>(tick) % B][j];
    }

    [[nodiscard]] double& forecast_knot_at(std::size_t h, std::int64_t tick, std::size_t j) noexcept {
        return forecast_knots[interp_slot(h, tick)][j];
    }
    [[nodiscard]] double forecast_knot_at(std::size_t h, std::int64_t tick, std::size_t j) const noexcept {
        return forecast_knots[interp_slot(h, tick)][j];
    }

    void clear_channel(std::size_t j) noexcept {
        for (std::size_t b = 0; b < B; ++b) {
            bounds[b][j] = 0.0;
            forecast_anchor[b][j] = numeric::kNan;
        }
        for (std::size_t s = 0; s < ISSUED_TOTAL; ++s) {
            issued[s][j] = numeric::kNan;
        }
        for (std::size_t s = 0; s < INTERP_TOTAL; ++s) {
            bases[s][j] = numeric::kNan;
            blended[s][j] = numeric::kNan;
            forecast_knots[s][j] = numeric::kNan;
        }
    }

    void init() noexcept {
        for (std::size_t b = 0; b < B; ++b) {
            for (std::size_t f = 0; f < F; ++f) contexts[b][f] = 0.0;
            for (std::size_t j = 0; j < D; ++j) {
                bounds[b][j] = 0.0;
                forecast_anchor[b][j] = numeric::kNan;
            }
        }
        for (std::size_t s = 0; s < ISSUED_TOTAL; ++s) {
            for (std::size_t j = 0; j < D; ++j) issued[s][j] = numeric::kNan;
        }
        for (std::size_t s = 0; s < INTERP_TOTAL; ++s) {
            for (std::size_t j = 0; j < D; ++j) {
                bases[s][j] = numeric::kNan;
                blended[s][j] = numeric::kNan;
                forecast_knots[s][j] = numeric::kNan;
            }
        }
    }
};

template <auto Cfg>
struct HorizonRings {
    EnsembleRings<Cfg> ens;
    CoupledRings<Cfg> cpl;

    void init() noexcept {
        ens.init();
        cpl.init();
    }
};

// ============================================================================
// 7-Day History Ring Arena & Default Zero-Overhead RamHistoryStore
// ============================================================================

template <auto Cfg>
struct HistoryRing {
    static constexpr std::size_t SPAN = Cfg.history_span();
    static constexpr std::size_t D = Cfg.capacity;

    std::int64_t written_count;
    std::array<std::array<double, D>, SPAN> data;

    void init() noexcept {
        written_count = 0;
        for (std::size_t s = 0; s < SPAN; ++s) {
            for (std::size_t j = 0; j < D; ++j) {
                data[s][j] = numeric::kNan;
            }
        }
    }
};

template <auto Cfg>
class RamHistoryStore {
public:
    static constexpr std::size_t SPAN = Cfg.history_span();
    static constexpr std::size_t D = Cfg.capacity;

    explicit constexpr RamHistoryStore(HistoryRing<Cfg>& ring) noexcept : ring_(&ring) {}

    [[nodiscard]] constexpr std::size_t span() const noexcept { return SPAN; }

    [[nodiscard]] std::int64_t written_count() const noexcept { return ring_->written_count; }

    void set_written_count(std::int64_t count) noexcept { ring_->written_count = count; }

    [[nodiscard]] bool has_tick(std::int64_t tick) const noexcept {
        const std::int64_t wc = ring_->written_count;
        return tick >= 0 && tick < wc && (wc - 1 - tick) < static_cast<std::int64_t>(SPAN);
    }

    [[nodiscard]] double read(std::int64_t tick, std::size_t ch) const noexcept {
        if (!has_tick(tick)) return numeric::kNan;
        return ring_->data[static_cast<std::size_t>(tick) % SPAN][ch];
    }

    [[nodiscard]] bool read_row(std::int64_t tick, std::span<double, D> out) const noexcept {
        if (!has_tick(tick)) {
            for (std::size_t j = 0; j < D; ++j) out[j] = numeric::kNan;
            return false;
        }
        const auto& src = ring_->data[static_cast<std::size_t>(tick) % SPAN];
        for (std::size_t j = 0; j < D; ++j) out[j] = src[j];
        return true;
    }

    [[nodiscard]] std::size_t read_channel_window(
        std::int64_t start_tick,
        std::size_t len,
        std::size_t ch,
        std::span<double> out
    ) const noexcept {
        const std::size_t n = (len < out.size()) ? len : out.size();
        for (std::size_t i = 0; i < n; ++i) {
            out[i] = read(start_tick + static_cast<std::int64_t>(i), ch);
        }
        return n;
    }

    void write_row(std::int64_t tick, std::span<const double, D> row) noexcept {
        auto& dst = ring_->data[static_cast<std::size_t>(tick) % SPAN];
        for (std::size_t j = 0; j < D; ++j) dst[j] = row[j];
        if (tick + 1 > ring_->written_count) {
            ring_->written_count = tick + 1;
        }
    }

    void clear_channel(std::size_t ch) noexcept {
        for (std::size_t s = 0; s < SPAN; ++s) {
            ring_->data[s][ch] = numeric::kNan;
        }
    }

    void reset() noexcept { ring_->init(); }

    [[nodiscard]] HistoryRing<Cfg>& ring() noexcept { return *ring_; }
    [[nodiscard]] const HistoryRing<Cfg>& ring() const noexcept { return *ring_; }

private:
    HistoryRing<Cfg>* ring_;
};

// Compile-time invariants on default configuration
static_assert(std::is_trivially_copyable_v<EnsembleHot<kDefaultConfig>>);
static_assert(std::is_trivially_copyable_v<CoupledHot<kDefaultConfig>>);
static_assert(std::is_trivially_copyable_v<FusionHot<kDefaultConfig>>);
static_assert(std::is_trivially_copyable_v<HotState<kDefaultConfig>>);
static_assert(std::is_trivially_copyable_v<EnsembleRings<kDefaultConfig>>);
static_assert(std::is_trivially_copyable_v<CoupledRings<kDefaultConfig>>);
static_assert(std::is_trivially_copyable_v<HorizonRings<kDefaultConfig>>);
static_assert(std::is_trivially_copyable_v<HistoryRing<kDefaultConfig>>);
static_assert(HistoryStore<RamHistoryStore<kDefaultConfig>, kDefaultConfig.capacity>);

} // namespace echo
