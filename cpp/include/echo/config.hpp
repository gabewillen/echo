#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace echo {

enum class ChannelKind : std::uint8_t {
    Real = 0,
    Binary = 1,
};

enum class ChannelRole : std::uint8_t {
    State = 0,
    Control = 1,
    Exogenous = 2,
    Sink = 3,
};

[[nodiscard]] inline constexpr ChannelRole default_role_for_kind(ChannelKind kind) noexcept {
    return (kind == ChannelKind::Binary) ? ChannelRole::Control : ChannelRole::State;
}

[[nodiscard]] inline constexpr bool can_drive(ChannelRole src, ChannelRole dst) noexcept {
    if (dst == ChannelRole::Control) return false;
    if (dst == ChannelRole::Exogenous) return src == ChannelRole::Exogenous;
    if (dst == ChannelRole::State) return src != ChannelRole::Sink;
    return true;
}

struct DisturbanceEstimate {
    bool valid = false;
    double probability = 0.0;
    double drift = 0.0;
    bool active = false;
    double innovation_scale = 0.0;
};

enum class Status : std::uint8_t {
    Ok = 0,
    InvalidArgument,
    InvalidTimestamp,
    InvalidSlot,
    SlotAlreadyRegistered,
    SlotNotRegistered,
    CapacityExhausted,
    RealCapacityExhausted,
    StaticSchemaImmutable,
    UnsupportedHorizon,
    NotReady,
    IoError,
    InvalidHeader,
    UnsupportedVersion,
    EndianMismatch,
    ConfigMismatch,
    CorruptCheckpoint,
    StaleCursor,
    OutOfMemory, // host-only (C ABI / owning wrappers): nothrow allocation failed
    Busy,        // host-only C ABI: forecaster still has live rollout handles
};

enum class Arm : std::uint8_t {
    FilteredPersistence = 0,
    SeasonalDay = 1,
    SeasonalMedian7 = 2,
    NLinearOnline = 3,
    DLinearOnline = 4,
    ElfMaskedOnline = 5,
    SeasonalResidualAdaptive = 6,
    SeasonalResidualCumulative = 7,
    DayChange = 8,
    Median7Change = 9,
    AnalogChange = 10,
    Candidate = 11,
};

enum class CoupledArm : std::uint8_t {
    Base = 0,
    Coupled = 1,
};

enum class Direction : std::uint8_t {
    Above = 0,
    Below = 1,
};

enum class ThresholdStatus : std::uint8_t {
    NeverObserved = 0,
    AlreadyReached = 1,
    Crossing = 2,
    NoCrossing = 3,
};

struct ThresholdResult {
    ThresholdStatus status = ThresholdStatus::NeverObserved;
    double minutes = std::numeric_limits<double>::quiet_NaN();
    std::uint32_t censor_minutes = 0;
};

struct ForecastError {
    bool valid = false;
    bool has_residual = false;
    double residual = std::numeric_limits<double>::quiet_NaN();
    double uncertainty = std::numeric_limits<double>::quiet_NaN();
    double z_score = std::numeric_limits<double>::quiet_NaN();
};

inline constexpr std::size_t kNumDefaultRolloutLags = 12;
inline constexpr std::array<std::uint16_t, kNumDefaultRolloutLags> kDefaultRolloutLags = {
    5, 10, 15, 20, 30, 40, 60, 90, 120, 180, 240, 480
};
inline constexpr std::size_t kNumRolloutLags = kNumDefaultRolloutLags;
inline constexpr std::array<std::uint16_t, kNumDefaultRolloutLags> kRolloutLags =
    kDefaultRolloutLags;

inline constexpr std::size_t kNumShadowAges = 4;
inline constexpr std::array<std::int64_t, kNumShadowAges> kShadowAges = {5, 15, 45, 135};

struct RolloutPoint {
    std::uint16_t step = 0;
    double value = std::numeric_limits<double>::quiet_NaN();
};

struct RolloutPath {
    bool valid = false;
    std::array<RolloutPoint, kNumRolloutLags + 1> points{};
};

inline constexpr std::uint16_t kAgeNan = 0xFFFFu;
inline constexpr std::uint16_t kAgeMax = 0xFFFEu;
inline constexpr std::uint8_t kInvalidSlot = 0xFFu;

template <std::size_t NumHorizons = 6>
struct Config {
    std::size_t capacity = 8;
    std::size_t max_real = 8;
    std::size_t width = 48;
    std::size_t stride = 30;
    std::size_t history_days = 7;
    std::array<std::uint16_t, NumHorizons> horizons = {10, 20, 40, 120, 240, 480};

    double learning_rate = 0.05;
    double half_life = 15360.0;
    double risk_decay = 3840.0;
    double ridge = 0.1;
    double budget = 1.0;
    double lam = 0.0;
    double fast_decay = 0.0;
    double gate_alpha = 0.1;
    bool ensemble_gate = false; // false under CoupledForecaster (admit handles gating); true for standalone Ensemble
    bool static_schema = false;
    bool has_static_roles = false;
    std::uint64_t binary_mask = 0;
    std::array<ChannelRole, 64> static_roles{};

    static constexpr std::size_t num_horizons = NumHorizons;
    static constexpr std::size_t ar_features = 9;    // 1 + 8 AR lags
    static constexpr std::size_t s_features = 18;    // 15 seasonal/analog + 3 short lags
    static constexpr std::size_t elf_features = 24;  // 12 harmonics * 2
    static constexpr std::size_t issued_arms = 11;
    static constexpr std::size_t total_arms = 12;
    static constexpr std::size_t npool = 22;
    static constexpr std::size_t shrink_grid_size = 6;
    static constexpr std::size_t fusion_ring_span = 16;
    static constexpr std::size_t shadow_ages_count = kNumShadowAges;

    constexpr bool is_valid() const noexcept {
        if (capacity < 1 || capacity > 64) return false;
        if (max_real > capacity) return false;
        if (width < 25 || stride < 1) return false;
        if (NumHorizons < 1) return false;
        if (learning_rate <= 0.0 || ridge <= 0.0 || half_life <= 0.0 || risk_decay <= 0.0) {
            return false;
        }
        if (budget < 0.0 || gate_alpha < 0.0) return false;
        for (std::size_t i = 0; i < NumHorizons; ++i) {
            if (horizons[i] == 0 || horizons[i] >= 1440) return false;
            if (i > 0 && horizons[i] <= horizons[i - 1]) return false;
        }
        if (static_schema) {
            std::size_t real_cnt = 0;
            for (std::size_t j = 0; j < capacity; ++j) {
                if (((binary_mask >> j) & 1ull) == 0ull) ++real_cnt;
                if (has_static_roles && static_cast<std::uint8_t>(static_roles[j]) > 3u) {
                    return false;
                }
            }
            if (real_cnt > max_real) return false;
        }
        return true;
    }

    constexpr std::size_t max_horizon() const noexcept {
        return static_cast<std::size_t>(horizons[NumHorizons - 1]);
    }

    constexpr std::size_t history_span() const noexcept {
        return history_days * 1440u + max_horizon() + 2u;
    }

    constexpr std::size_t buckets() const noexcept {
        return max_horizon() + 1u;
    }

    constexpr std::size_t d_features() const noexcept {
        return 2u * width + 2u;
    }

    constexpr std::size_t context_width() const noexcept {
        return npool + 2u * capacity;
    }

    constexpr std::size_t fusion_rate_features() const noexcept {
        return 2u * capacity + 2u;
    }

    constexpr std::size_t fusion_eq_features() const noexcept {
        return capacity + 1u;
    }

    constexpr std::size_t real_storage_count() const noexcept {
        return max_real > 0 ? max_real : 1u;
    }

    // Ragged ring length for horizon h in ens.issued and cpl.issued:
    // horizon[h] + 1 -> sum = 916 for default {10, 20, 40, 120, 240, 480}
    constexpr std::size_t issued_ring_len(std::size_t h) const noexcept {
        return static_cast<std::size_t>(horizons[h]) + 1u;
    }

    constexpr std::size_t issued_ring_total() const noexcept {
        std::size_t total = 0;
        for (std::size_t h = 0; h < NumHorizons; ++h) {
            total += issued_ring_len(h);
        }
        return total;
    }

    constexpr std::array<std::size_t, NumHorizons> issued_ring_offsets() const noexcept {
        std::array<std::size_t, NumHorizons> off{};
        std::size_t cur = 0;
        for (std::size_t h = 0; h < NumHorizons; ++h) {
            off[h] = cur;
            cur += issued_ring_len(h);
        }
        return off;
    }

    // Ragged ring length for horizon h in cpl.bases and cpl.blended_ring:
    // error(delta_t) interpolates between lo = h and hi = h+1 at origin = t_now - round(delta_t)
    // where round(delta_t) <= horizons[h+1], so horizon h needs horizons[h+1] + 1 slots
    // (last horizon needs horizons[H-1] + 1).
    // Sum = 21 + 41 + 121 + 241 + 481 + 481 = 1386 for default horizons!
    constexpr std::size_t interp_ring_len(std::size_t h) const noexcept {
        const std::size_t next_h = (h + 1u < NumHorizons) ? (h + 1u) : h;
        return static_cast<std::size_t>(horizons[next_h]) + 1u;
    }

    constexpr std::size_t interp_ring_total() const noexcept {
        std::size_t total = 0;
        for (std::size_t h = 0; h < NumHorizons; ++h) {
            total += interp_ring_len(h);
        }
        return total;
    }

    constexpr std::array<std::size_t, NumHorizons> interp_ring_offsets() const noexcept {
        std::array<std::size_t, NumHorizons> off{};
        std::size_t cur = 0;
        for (std::size_t h = 0; h < NumHorizons; ++h) {
            off[h] = cur;
            cur += interp_ring_len(h);
        }
        return off;
    }

    constexpr bool static_is_binary(std::size_t j) const noexcept {
        return ((binary_mask >> j) & 1ull) != 0ull;
    }

    constexpr ChannelRole static_role(std::size_t j) const noexcept {
        if (has_static_roles) {
            return static_roles[j];
        }
        return static_is_binary(j) ? ChannelRole::Control : ChannelRole::State;
    }

    constexpr std::uint8_t static_real_slot(std::size_t j) const noexcept {
        if (static_is_binary(j)) return kInvalidSlot;
        std::uint8_t r = 0;
        for (std::size_t i = 0; i < j; ++i) {
            if (!static_is_binary(i)) ++r;
        }
        return r;
    }

    constexpr std::uint64_t hash() const noexcept {
        std::uint64_t h = 14695981039346656037ull;
        auto mix_u64 = [&](std::uint64_t v) noexcept {
            for (int b = 0; b < 8; ++b) {
                h ^= (v >> (b * 8)) & 0xFFull;
                h *= 1099511628211ull;
            }
        };
        auto mix_f64 = [&](double v) noexcept {
            mix_u64(std::bit_cast<std::uint64_t>(v));
        };
        mix_u64(NumHorizons);
        mix_u64(capacity);
        mix_u64(max_real);
        mix_u64(width);
        mix_u64(stride);
        mix_u64(history_days);
        for (std::size_t i = 0; i < NumHorizons; ++i) {
            mix_u64(horizons[i]);
        }
        mix_f64(learning_rate);
        mix_f64(half_life);
        mix_f64(risk_decay);
        mix_f64(ridge);
        mix_f64(budget);
        mix_f64(lam);
        mix_f64(fast_decay);
        mix_f64(gate_alpha);
        mix_u64(ensemble_gate ? 1ull : 0ull);
        mix_u64(static_schema ? 1ull : 0ull);
        mix_u64(binary_mask);
        mix_u64(has_static_roles ? 1ull : 0ull);
        if (static_schema && has_static_roles) {
            for (std::size_t j = 0; j < capacity; ++j) {
                mix_u64(static_cast<std::uint64_t>(static_roles[j]));
            }
        }
        return h;
    }
};

// Verify Config<6> is a valid C++20 structural type for NTTP use.
inline constexpr Config<6> kDefaultConfig{};
static_assert(kDefaultConfig.is_valid());
static_assert(kDefaultConfig.history_span() == 10562u);
static_assert(kDefaultConfig.buckets() == 481u);
static_assert(kDefaultConfig.issued_ring_total() == 916u);
static_assert(kDefaultConfig.interp_ring_total() == 1386u);

} // namespace echo
