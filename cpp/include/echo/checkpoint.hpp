#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <type_traits>

#include "echo/concepts.hpp"
#include "echo/config.hpp"
#include "echo/coupled.hpp"
#include "echo/storage.hpp"

// Checkpoint integrity model
// --------------------------
// The trailing IEEE CRC32 detects accidental corruption (bit flips, torn or truncated writes).
// It is NOT tamper protection: anyone can recompute it. deserialize() therefore also validates
// every index / mask / role / period / count invariant of the restored state (see
// detail::validate_*) so that even a CRC-consistent crafted checkpoint cannot drive out-of-bounds
// accesses, and it is atomic: a verify-only first pass runs before anything is written, so on any
// failure the live forecaster and its history are left untouched. Checkpoints from untrusted
// sources still need an authenticated channel (e.g. an HMAC / signature over the whole stream).

namespace echo::checkpoint {

inline constexpr std::array<std::uint8_t, 4> kMagic = {'E', 'C', 'H', 'O'};
// v5: EnsembleRings gained issued_scale; CoupledRings gained forecast_anchor / forecast_knots;
// flags bit 2 (4u) indicates trailing ObservationGuardState<Cfg>.
inline constexpr std::uint32_t kFormatVersion = 5u;
inline constexpr std::size_t kChunkBytes = 256u;
// Largest diurnal period detect_period() can return (and the reset value).
inline constexpr std::uint16_t kMaxPeriod = 1440u;
inline constexpr std::uint16_t kMinPeriod = 2u;

// Zero-table IEEE 802.3 CRC32 (compact flash footprint for MCUs, no 1 KB lookup table).
class Crc32 {
public:
    constexpr void update(std::span<const std::byte> data) noexcept {
        for (const std::byte b : data) {
            crc_ ^= static_cast<std::uint32_t>(b);
            for (int bit = 0; bit < 8; ++bit) {
                const std::uint32_t mask = -(crc_ & 1u);
                crc_ = (crc_ >> 1u) ^ (0xEDB88320u & mask);
            }
        }
    }

    [[nodiscard]] constexpr std::uint32_t finalize() const noexcept {
        return crc_ ^ 0xFFFFFFFFu;
    }

private:
    std::uint32_t crc_ = 0xFFFFFFFFu;
};

struct Header {
    std::array<std::uint8_t, 4> magic;
    std::uint32_t format_version;
    std::uint32_t flags;
    std::uint32_t reserved;
    std::uint64_t config_hash;
    std::uint64_t payload_bytes;
};

static_assert(sizeof(Header) == 32u);
static_assert(std::is_trivially_copyable_v<Header>);

namespace detail {

[[nodiscard]] constexpr std::uint32_t current_flags(
    bool static_schema,
    bool has_guard = false
) noexcept {
    std::uint32_t f = 0u;
    if constexpr (std::endian::native == std::endian::little) {
        f |= 1u;
    }
    if (static_schema) {
        f |= 2u;
    }
    if (has_guard) {
        f |= 4u;
    }
    return f;
}

template <auto Cfg>
[[nodiscard]] constexpr std::uint64_t fixed_payload_bytes(bool has_guard = false) noexcept {
    return static_cast<std::uint64_t>(sizeof(HotState<Cfg>)) +
           static_cast<std::uint64_t>(sizeof(HorizonRings<Cfg>)) +
           (has_guard ? static_cast<std::uint64_t>(sizeof(observations::ObservationGuardState<Cfg>))
                      : 0ull) +
           static_cast<std::uint64_t>(sizeof(std::int64_t)) +
           static_cast<std::uint64_t>(sizeof(std::uint64_t));
}

template <auto Cfg>
[[nodiscard]] constexpr Status check_header(const Header& hdr, bool has_guard = false) noexcept {
    if (hdr.magic != kMagic) {
        return Status::InvalidHeader;
    }
    if (hdr.format_version != kFormatVersion) {
        return Status::UnsupportedVersion;
    }
    if ((hdr.flags & 1u) != (current_flags(Cfg.static_schema, has_guard) & 1u)) {
        return Status::EndianMismatch;
    }
    if (hdr.config_hash != Cfg.hash() || hdr.flags != current_flags(Cfg.static_schema, has_guard)) {
        return Status::ConfigMismatch;
    }
    if (hdr.payload_bytes < fixed_payload_bytes<Cfg>(has_guard)) {
        return Status::CorruptCheckpoint;
    }
    return Status::Ok;
}

template <ByteWriter WriterT>
[[nodiscard]] inline bool write_chunked(
    WriterT& writer,
    Crc32& crc,
    const std::byte* ptr,
    std::size_t total_bytes
) noexcept {
    std::size_t off = 0;
    while (off < total_bytes) {
        const std::size_t n =
            (total_bytes - off < kChunkBytes) ? (total_bytes - off) : kChunkBytes;
        const std::span<const std::byte> chunk(ptr + off, n);
        if (!writer.write(chunk)) return false;
        crc.update(chunk);
        off += n;
    }
    return true;
}

struct NoScan {
    constexpr void operator()(std::size_t, std::span<const std::byte>) const noexcept {}
};

// Streams `total_bytes` through the CRC in kChunkBytes chunks, calling scan(offset, chunk) on
// each. `ptr == nullptr` discards the bytes (verify-only pass) via a small stack buffer.
template <ByteReader ReaderT, typename ScanFn = NoScan>
[[nodiscard]] inline bool read_chunked(
    ReaderT& reader,
    Crc32& crc,
    std::byte* ptr,
    std::size_t total_bytes,
    ScanFn&& scan = ScanFn{}
) noexcept {
    std::array<std::byte, kChunkBytes> scratch{};
    std::size_t off = 0;
    while (off < total_bytes) {
        const std::size_t n =
            (total_bytes - off < kChunkBytes) ? (total_bytes - off) : kChunkBytes;
        const std::span<std::byte> chunk((ptr != nullptr) ? (ptr + off) : scratch.data(), n);
        if (!reader.read(chunk)) return false;
        const std::span<const std::byte> cchunk(chunk.data(), chunk.size());
        crc.update(cchunk);
        scan(off, cchunk);
        off += n;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Streaming HotState invariant validation (zero staging: HotState is 200 KB - 1 MB).
// ---------------------------------------------------------------------------

// Per-element integer range rule over a contiguous array field of the HotState byte image.
struct IntRule {
    std::size_t offset;
    std::size_t count;
    std::uint8_t width; // 1, 2 or 8 bytes
    bool is_signed;
    std::int64_t lo;
    std::int64_t hi;
};

// Per-element finite floating-point range rule over a contiguous double array field.
struct RealRule {
    std::size_t offset;
    std::size_t count;
    double lo;
    double hi;
};

// Byte range of the HotState image copied into the small cross-field summary.
struct Capture {
    std::size_t src_offset;
    std::size_t size;
    std::size_t dst_offset;
};

template <auto Cfg>
struct HotSummary {
    static constexpr std::size_t D = Cfg.capacity;
    std::int64_t count;
    std::int64_t valid_since;
    std::uint64_t registered_mask;
    std::uint64_t binary_mask;
    std::array<std::uint8_t, D> real_slot_map;
    std::array<std::uint8_t, D> roles;
};

template <auto Cfg>
struct HotLayout {
    using HS = HotState<Cfg>;
    using E = EnsembleHot<Cfg>;
    using C = CoupledHot<Cfg>;
    using F = FusionHot<Cfg>;
    using S = HotSummary<Cfg>;
    static_assert(std::is_standard_layout_v<HS>, "HotState must be standard-layout for checkpointing");
    static_assert(std::is_standard_layout_v<S>);
    static_assert(sizeof(ChannelRole) == 1u);

    static constexpr std::int64_t kI64Max = std::numeric_limits<std::int64_t>::max();
    static constexpr std::int64_t kI64Min = std::numeric_limits<std::int64_t>::min();
    static constexpr std::size_t kEns = offsetof(HS, ens);
    static constexpr std::size_t kCpl = offsetof(HS, cpl);
    static constexpr std::size_t kFus = offsetof(HS, fus);
    static constexpr std::size_t kEpochOffset = kEns + offsetof(E, restore_epoch);

#define ECHO_CKPT_RULE(BASE, TYPE, FIELD, ELEM, SIGNED, LO, HI)                                    \
    IntRule {                                                                                      \
        (BASE) + offsetof(TYPE, FIELD), sizeof(TYPE::FIELD) / sizeof(ELEM),                        \
            static_cast<std::uint8_t>(sizeof(ELEM)), (SIGNED), (LO), (HI)                          \
    }

    static constexpr std::array<IntRule, 30> kRules = {{
        // Ensemble clock / schema / per-channel counters
        ECHO_CKPT_RULE(kEns, E, count, std::int64_t, true, 0, kI64Max - 1),
        ECHO_CKPT_RULE(kEns, E, timestamp, std::int64_t, true, kI64Min, kI64Max - 1),
        ECHO_CKPT_RULE(kEns, E, has_timestamp, std::uint8_t, false, 0, 1),
        ECHO_CKPT_RULE(kEns, E, roles, std::uint8_t, false, 0, 3),
        ECHO_CKPT_RULE(kEns, E, period, std::uint16_t, false, kMinPeriod, kMaxPeriod),
        ECHO_CKPT_RULE(kEns, E, packets, std::int64_t, true, 0, kI64Max),
        ECHO_CKPT_RULE(kEns, E, rejections, std::int64_t, true, 0, kI64Max),
        ECHO_CKPT_RULE(kEns, E, risk_count, std::int64_t, true, 0, kI64Max),
        ECHO_CKPT_RULE(kEns, E, labels, std::int64_t, true, 0, kI64Max),
        // Coupled admission buffers (seed/pending counts index fixed-size buffers)
        ECHO_CKPT_RULE(kCpl, C, valid_since, std::int64_t, true, 0, kI64Max),
        ECHO_CKPT_RULE(kCpl, C, raw_count, std::int64_t, true, 0, kI64Max),
        ECHO_CKPT_RULE(kCpl, C, clipped, std::int64_t, true, 0, kI64Max),
        ECHO_CKPT_RULE(kCpl, C, quarantined, std::int64_t, true, 0, kI64Max),
        ECHO_CKPT_RULE(kCpl, C, seed_count, std::int64_t, true, 0, 21),
        ECHO_CKPT_RULE(kCpl, C, trusted_count, std::int64_t, true, 0, kI64Max),
        ECHO_CKPT_RULE(kCpl, C, rejected_extreme, std::int64_t, true, 0, kI64Max),
        ECHO_CKPT_RULE(kCpl, C, pending_count, std::int64_t, true, 0, 4),
        ECHO_CKPT_RULE(kCpl, C, counts, std::int64_t, true, 0, kI64Max),
        ECHO_CKPT_RULE(kCpl, C, labels, std::int64_t, true, 0, kI64Max),
        ECHO_CKPT_RULE(kCpl, C, gate_count, std::int64_t, true, 0, kI64Max),
        // Fusion stamps and real-row counters
        ECHO_CKPT_RULE(kFus, F, ring_stamps, std::int64_t, true, -1, kI64Max),
        ECHO_CKPT_RULE(kFus, F, last_time, std::int64_t, true, -1, kI64Max),
        ECHO_CKPT_RULE(kFus, F, rate_labels, std::int64_t, true, 0, kI64Max),
        ECHO_CKPT_RULE(kFus, F, eq_labels, std::int64_t, true, 0, kI64Max),
        ECHO_CKPT_RULE(kFus, F, dt_acc, std::int64_t, true, 0, kI64Max),
        ECHO_CKPT_RULE(kFus, F, shadow_age, std::int64_t, true, 0, kI64Max),
        ECHO_CKPT_RULE(kFus, F, shadow_count, std::int64_t, true, 0, kI64Max),
        ECHO_CKPT_RULE(kFus, F, shadow_long_age, std::int64_t, true, 0, kI64Max),
        ECHO_CKPT_RULE(kFus, F, shadow_age_count, std::int64_t, true, 0, kI64Max),
        ECHO_CKPT_RULE(kFus, F, dist_count, std::int64_t, true, 0, kI64Max),
    }};
#undef ECHO_CKPT_RULE

    // Signed CUSUM statistics are finite and within [0, kDistCusumCap]; their reference is finite;
    // shadow_noise is finite and non-negative.
    static constexpr double kRealMax = std::numeric_limits<double>::max();
    static constexpr std::array<RealRule, 4> kRealRules = {{
        {kFus + offsetof(F, dist_cusum_pos), sizeof(F::dist_cusum_pos) / sizeof(double), 0.0, fusion::kDistCusumCap},
        {kFus + offsetof(F, dist_cusum_neg), sizeof(F::dist_cusum_neg) / sizeof(double), 0.0, fusion::kDistCusumCap},
        {kFus + offsetof(F, dist_bias), sizeof(F::dist_bias) / sizeof(double), -kRealMax, kRealMax},
        {kFus + offsetof(F, shadow_noise), sizeof(F::shadow_noise) / sizeof(double), 0.0, kRealMax},
    }};

    static constexpr std::array<Capture, 6> kCaptures = {{
        {kEns + offsetof(E, count), sizeof(E::count), offsetof(S, count)},
        {kCpl + offsetof(C, valid_since), sizeof(C::valid_since), offsetof(S, valid_since)},
        {kEns + offsetof(E, registered_mask), sizeof(E::registered_mask), offsetof(S, registered_mask)},
        {kEns + offsetof(E, binary_mask), sizeof(E::binary_mask), offsetof(S, binary_mask)},
        {kEns + offsetof(E, real_slot_map), sizeof(E::real_slot_map), offsetof(S, real_slot_map)},
        {kEns + offsetof(E, roles), sizeof(E::roles), offsetof(S, roles)},
    }};

    // Elements are naturally aligned inside the HotState image and chunks start at multiples of
    // kChunkBytes, so no element ever straddles a chunk boundary.
    static_assert(kChunkBytes % 8u == 0u);
    static constexpr bool rules_aligned() noexcept {
        for (const IntRule& r : kRules) {
            if (r.offset % r.width != 0u) return false;
        }
        for (const RealRule& r : kRealRules) {
            if (r.offset % sizeof(double) != 0u) return false;
        }
        return true;
    }
    static_assert(rules_aligned());
};

[[nodiscard]] inline std::int64_t load_int(const std::byte* p, std::uint8_t width, bool is_signed) noexcept {
    switch (width) {
        case 1u: {
            std::uint8_t v = 0;
            std::memcpy(&v, p, 1u);
            return static_cast<std::int64_t>(v);
        }
        case 2u: {
            std::uint16_t v = 0;
            std::memcpy(&v, p, 2u);
            return static_cast<std::int64_t>(v);
        }
        default: {
            if (is_signed) {
                std::int64_t v = 0;
                std::memcpy(&v, p, 8u);
                return v;
            }
            std::uint64_t v = 0;
            std::memcpy(&v, p, 8u);
            return (v > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()))
                       ? std::numeric_limits<std::int64_t>::min()
                       : static_cast<std::int64_t>(v);
        }
    }
}

// Streaming scanner applied to each HotState chunk (verify pass and apply pass alike).
template <auto Cfg>
class HotValidator {
public:
    using L = HotLayout<Cfg>;
    static constexpr std::size_t D = Cfg.capacity;
    static constexpr std::size_t R = Cfg.real_storage_count();

    void operator()(std::size_t chunk_off, std::span<const std::byte> chunk) noexcept {
        const std::size_t c0 = chunk_off;
        const std::size_t c1 = chunk_off + chunk.size();
        for (const IntRule& r : L::kRules) {
            const std::size_t f0 = r.offset;
            const std::size_t f1 = r.offset + r.count * r.width;
            const std::size_t lo = (c0 > f0) ? c0 : f0;
            const std::size_t hi = (c1 < f1) ? c1 : f1;
            if (lo >= hi) continue;
            std::size_t e = f0 + ((lo - f0 + r.width - 1u) / r.width) * r.width;
            for (; e + r.width <= hi; e += r.width) {
                const std::int64_t v = load_int(chunk.data() + (e - c0), r.width, r.is_signed);
                if (v < r.lo || v > r.hi) ok_ = false;
            }
        }
        for (const RealRule& r : L::kRealRules) {
            const std::size_t f0 = r.offset;
            const std::size_t f1 = r.offset + r.count * sizeof(double);
            const std::size_t lo = (c0 > f0) ? c0 : f0;
            const std::size_t hi = (c1 < f1) ? c1 : f1;
            if (lo >= hi) continue;
            std::size_t e = f0 + ((lo - f0 + sizeof(double) - 1u) / sizeof(double)) * sizeof(double);
            for (; e + sizeof(double) <= hi; e += sizeof(double)) {
                double v = 0.0;
                std::memcpy(&v, chunk.data() + (e - c0), sizeof(double));
                // NaN fails both comparisons; +/-inf exceed the finite bounds.
                if (!(v >= r.lo && v <= r.hi)) ok_ = false;
            }
        }
        auto* dst = reinterpret_cast<std::byte*>(&summary_);
        for (const Capture& c : L::kCaptures) {
            const std::size_t f0 = c.src_offset;
            const std::size_t f1 = c.src_offset + c.size;
            const std::size_t lo = (c0 > f0) ? c0 : f0;
            const std::size_t hi = (c1 < f1) ? c1 : f1;
            if (lo >= hi) continue;
            std::memcpy(dst + c.dst_offset + (lo - f0), chunk.data() + (lo - c0), hi - lo);
        }
    }

    // Cross-field invariants, evaluated after the whole HotState image has streamed past.
    [[nodiscard]] bool finish(std::int64_t written_count) const noexcept {
        if (!ok_) return false;
        const HotSummary<Cfg>& s = summary_;
        if (s.valid_since > s.count) return false;
        if (written_count != s.count) return false;
        const std::uint64_t full = echo::detail::full_mask<D>();
        if constexpr (Cfg.static_schema) {
            if (s.registered_mask != full || s.binary_mask != Cfg.binary_mask) return false;
            for (std::size_t j = 0; j < D; ++j) {
                if (s.real_slot_map[j] != Cfg.static_real_slot(j)) return false;
                if (s.roles[j] != static_cast<std::uint8_t>(Cfg.static_role(j))) return false;
            }
            return true;
        } else {
            if ((s.registered_mask & ~full) != 0ull) return false;
            if ((s.binary_mask & ~s.registered_mask) != 0ull) return false;
            std::array<bool, R> used{};
            for (std::size_t j = 0; j < D; ++j) {
                const bool reg = ((s.registered_mask >> j) & 1ull) != 0ull;
                const bool bin = ((s.binary_mask >> j) & 1ull) != 0ull;
                const std::uint8_t slot = s.real_slot_map[j];
                if (reg && !bin) {
                    if (slot >= R || used[slot]) return false;
                    used[slot] = true;
                } else if (slot != kInvalidSlot) {
                    return false;
                }
            }
            return true;
        }
    }

private:
    HotSummary<Cfg> summary_{};
    bool ok_ = true;
};

template <auto Cfg, ByteReader ReaderT>
[[nodiscard]] inline Status read_header(
    ReaderT& reader,
    Crc32& crc,
    Header& hdr,
    bool has_guard = false
) noexcept {
    if (!read_chunked(reader, crc, reinterpret_cast<std::byte*>(&hdr), sizeof(hdr))) {
        return Status::IoError;
    }
    return check_header<Cfg>(hdr, has_guard);
}

template <ByteReader ReaderT>
[[nodiscard]] inline bool read_counts(
    ReaderT& reader,
    Crc32& crc,
    std::int64_t& wc,
    std::uint64_t& live_rows
) noexcept {
    return read_chunked(reader, crc, reinterpret_cast<std::byte*>(&wc), sizeof(wc)) &&
           read_chunked(reader, crc, reinterpret_cast<std::byte*>(&live_rows), sizeof(live_rows));
}

template <auto Cfg>
[[nodiscard]] constexpr bool counts_consistent(
    const Header& hdr,
    std::int64_t wc,
    std::uint64_t live_rows,
    std::size_t span,
    bool has_guard = false
) noexcept {
    constexpr std::size_t D = Cfg.capacity;
    if (wc < 0) return false;
    // serialize() always writes exactly the min(wc, span) most recent rows.
    const std::uint64_t expect_rows =
        (static_cast<std::uint64_t>(wc) < static_cast<std::uint64_t>(span))
            ? static_cast<std::uint64_t>(wc)
            : static_cast<std::uint64_t>(span);
    if (live_rows != expect_rows) return false;
    const std::uint64_t expected_payload =
        fixed_payload_bytes<Cfg>(has_guard) +
        live_rows * static_cast<std::uint64_t>(D * sizeof(double));
    return expected_payload == hdr.payload_bytes;
}

template <ByteReader ReaderT>
[[nodiscard]] inline Status read_and_check_crc(ReaderT& reader, const Crc32& crc) noexcept {
    std::uint32_t stored_crc = 0u;
    if (!reader.read(std::span<std::byte>(reinterpret_cast<std::byte*>(&stored_crc), sizeof(stored_crc)))) {
        return Status::IoError;
    }
    return (stored_crc == crc.finalize()) ? Status::Ok : Status::CorruptCheckpoint;
}

// Pass 1: stream the entire checkpoint, writing nothing; verify header, length, CRC32 and every
// HotState invariant. Returns the CRC so pass 2 can confirm it re-read identical bytes.
template <auto Cfg, ByteReader ReaderT>
[[nodiscard]] inline Status verify_stream(
    ReaderT& reader,
    std::size_t span,
    bool has_guard,
    std::uint32_t& out_crc
) noexcept {
    constexpr std::size_t D = Cfg.capacity;
    Header hdr{};
    Crc32 crc{};
    const Status hs = read_header<Cfg>(reader, crc, hdr, has_guard);
    if (hs != Status::Ok) return hs;

    HotValidator<Cfg> validator{};
    if (!read_chunked(reader, crc, nullptr, sizeof(HotState<Cfg>), validator)) {
        return Status::IoError;
    }
    if (!read_chunked(reader, crc, nullptr, sizeof(HorizonRings<Cfg>))) {
        return Status::IoError;
    }
    if (has_guard &&
        !read_chunked(reader, crc, nullptr, sizeof(observations::ObservationGuardState<Cfg>))) {
        return Status::IoError;
    }
    std::int64_t wc = 0;
    std::uint64_t live_rows = 0;
    if (!read_counts(reader, crc, wc, live_rows)) {
        return Status::IoError;
    }
    if (!counts_consistent<Cfg>(hdr, wc, live_rows, span, has_guard)) {
        return Status::CorruptCheckpoint;
    }
    for (std::uint64_t i = 0; i < live_rows; ++i) {
        if (!read_chunked(reader, crc, nullptr, D * sizeof(double))) {
            return Status::IoError;
        }
    }
    const Status cs = read_and_check_crc(reader, crc);
    if (cs != Status::Ok) return cs;
    if (!validator.finish(wc)) {
        return Status::CorruptCheckpoint;
    }
    out_crc = crc.finalize();
    return Status::Ok;
}

} // namespace detail

// Streaming, zero-staging-buffer checkpoint serialization for CoupledForecaster.
// Streams HotState, HorizonRings, and all live history rows from any HistoryStore,
// framed by a config-hashed Header and trailing IEEE CRC32 (error detection only, see top).
template <auto Cfg, HistoryStore<Cfg.capacity> HistoryStoreT, FftBackend FftT, ByteWriter WriterT>
[[nodiscard]] inline Status serialize(
    const coupled::CoupledForecaster<Cfg, HistoryStoreT, FftT>& forecaster,
    WriterT& writer
) noexcept {
    constexpr std::size_t D = Cfg.capacity;
    using L = detail::HotLayout<Cfg>;
    const auto& hist = forecaster.history();
    const std::int64_t wc = hist.written_count();
    const std::size_t span = hist.span();
    const std::int64_t first_tick =
        (wc > static_cast<std::int64_t>(span)) ? (wc - static_cast<std::int64_t>(span)) : 0;
    const std::size_t live_rows =
        (wc > first_tick) ? static_cast<std::size_t>(wc - first_tick) : 0u;

    const bool has_guard = (forecaster.observation_guard() != nullptr);
    const std::uint64_t payload_bytes =
        detail::fixed_payload_bytes<Cfg>(has_guard) +
        static_cast<std::uint64_t>(live_rows) * static_cast<std::uint64_t>(D * sizeof(double));

    Header hdr{};
    hdr.magic = kMagic;
    hdr.format_version = kFormatVersion;
    hdr.flags = detail::current_flags(Cfg.static_schema, has_guard);
    hdr.reserved = 0u;
    hdr.config_hash = Cfg.hash();
    hdr.payload_bytes = payload_bytes;

    Crc32 crc{};
    if (!detail::write_chunked(writer, crc, reinterpret_cast<const std::byte*>(&hdr), sizeof(hdr))) {
        return Status::IoError;
    }
    // HotState image with the live-only restore_epoch token written as 0 (deterministic bytes).
    const auto* hot_bytes = reinterpret_cast<const std::byte*>(&forecaster.hot());
    constexpr std::size_t kEpochOff = L::kEpochOffset;
    constexpr std::size_t kEpochSize = sizeof(std::uint32_t);
    const std::array<std::byte, kEpochSize> zero_epoch{};
    if (!detail::write_chunked(writer, crc, hot_bytes, kEpochOff) ||
        !detail::write_chunked(writer, crc, zero_epoch.data(), kEpochSize) ||
        !detail::write_chunked(
            writer, crc, hot_bytes + kEpochOff + kEpochSize,
            sizeof(HotState<Cfg>) - kEpochOff - kEpochSize
        )) {
        return Status::IoError;
    }
    if (!detail::write_chunked(
            writer, crc, reinterpret_cast<const std::byte*>(&forecaster.rings()), sizeof(HorizonRings<Cfg>)
        )) {
        return Status::IoError;
    }
    if (has_guard &&
        !detail::write_chunked(
            writer,
            crc,
            reinterpret_cast<const std::byte*>(forecaster.observation_guard()),
            sizeof(observations::ObservationGuardState<Cfg>)
        )) {
        return Status::IoError;
    }
    const std::uint64_t live_rows_u64 = static_cast<std::uint64_t>(live_rows);
    if (!detail::write_chunked(writer, crc, reinterpret_cast<const std::byte*>(&wc), sizeof(wc)) ||
        !detail::write_chunked(
            writer, crc, reinterpret_cast<const std::byte*>(&live_rows_u64), sizeof(live_rows_u64)
        )) {
        return Status::IoError;
    }

    std::array<double, D> row_buf{};
    for (std::size_t i = 0; i < live_rows; ++i) {
        const std::int64_t tick = first_tick + static_cast<std::int64_t>(i);
        // Every live tick must be readable; a failing store (e.g. FRAM read error) aborts the save.
        if (!hist.read_row(tick, std::span<double, D>(row_buf))) {
            return Status::IoError;
        }
        if (!detail::write_chunked(
                writer, crc, reinterpret_cast<const std::byte*>(row_buf.data()), D * sizeof(double)
            )) {
            return Status::IoError;
        }
    }

    const std::uint32_t final_crc = crc.finalize();
    if (!writer.write(std::span<const std::byte>(
            reinterpret_cast<const std::byte*>(&final_crc), sizeof(final_crc)
        ))) {
        return Status::IoError;
    }
    return Status::Ok;
}

// Atomic, streaming, zero-staging-buffer checkpoint restore.
//
// Pass 1 (verify only) streams the whole checkpoint without writing anything: header, config
// hash, payload length, row counts, IEEE CRC32 and every HotState index/mask/role/period/count
// invariant. Any failure returns its Status (IoError on truncation, CorruptCheckpoint on bad
// CRC or invariants, ...) with the live forecaster AND its history store untouched.
// Pass 2 rewinds the reader and applies the same bytes, re-checking CRC and invariants. Should the
// reader yield different bytes on the second pass (a broken RewindableByteReader), the forecaster
// is re-init()ed (state lost, never half-restored) and the error is returned.
// On success restore_epoch is bumped so every pre-existing RolloutCursor reports StaleCursor.
template <auto Cfg, HistoryStore<Cfg.capacity> HistoryStoreT, FftBackend FftT, RewindableByteReader ReaderT>
[[nodiscard]] inline Status deserialize(
    coupled::CoupledForecaster<Cfg, HistoryStoreT, FftT>& forecaster,
    ReaderT& reader
) noexcept {
    constexpr std::size_t D = Cfg.capacity;

    const bool has_guard = (forecaster.observation_guard() != nullptr);

    // ---- Pass 1: verify (no writes) ----
    std::uint32_t verified_crc = 0u;
    {
        const Status st = detail::verify_stream<Cfg>(
            reader, forecaster.history().span(), has_guard, verified_crc
        );
        if (st != Status::Ok) return st;
    }
    if (!reader.rewind()) {
        return Status::IoError;
    }

    // ---- Pass 2: apply ----
    const std::uint32_t live_epoch = forecaster.hot().ens.restore_epoch;
    auto fail = [&](Status st) noexcept {
        forecaster.init();
        forecaster.hot().ens.restore_epoch = live_epoch + 2u;
        return st;
    };

    Header hdr{};
    Crc32 crc{};
    {
        const Status hs = detail::read_header<Cfg>(reader, crc, hdr, has_guard);
        if (hs != Status::Ok) return hs; // nothing written yet
    }
    detail::HotValidator<Cfg> validator{};
    if (!detail::read_chunked(
            reader, crc, reinterpret_cast<std::byte*>(&forecaster.hot()), sizeof(HotState<Cfg>), validator
        )) {
        return fail(Status::IoError);
    }
    if (!detail::read_chunked(
            reader, crc, reinterpret_cast<std::byte*>(&forecaster.rings()), sizeof(HorizonRings<Cfg>)
        )) {
        return fail(Status::IoError);
    }
    if (has_guard &&
        !detail::read_chunked(
            reader,
            crc,
            reinterpret_cast<std::byte*>(forecaster.observation_guard()),
            sizeof(observations::ObservationGuardState<Cfg>)
        )) {
        return fail(Status::IoError);
    }
    std::int64_t wc = 0;
    std::uint64_t live_rows_u64 = 0;
    if (!detail::read_counts(reader, crc, wc, live_rows_u64)) {
        return fail(Status::IoError);
    }
    auto& hist = forecaster.history();
    if (!detail::counts_consistent<Cfg>(hdr, wc, live_rows_u64, hist.span(), has_guard) ||
        !validator.finish(wc)) {
        return fail(Status::CorruptCheckpoint);
    }

    hist.reset();
    const std::int64_t first_tick = wc - static_cast<std::int64_t>(live_rows_u64);
    std::array<double, D> row_buf{};
    for (std::uint64_t i = 0; i < live_rows_u64; ++i) {
        if (!detail::read_chunked(
                reader, crc, reinterpret_cast<std::byte*>(row_buf.data()), D * sizeof(double)
            )) {
            return fail(Status::IoError);
        }
        hist.write_row(
            first_tick + static_cast<std::int64_t>(i),
            std::span<const double, D>(row_buf)
        );
    }
    hist.set_written_count(wc);

    const Status cs = detail::read_and_check_crc(reader, crc);
    if (cs != Status::Ok) return fail(cs);
    if (crc.finalize() != verified_crc) return fail(Status::CorruptCheckpoint);

    forecaster.hot().ens.restore_epoch = live_epoch + 1u;
    return Status::Ok;
}

} // namespace echo::checkpoint
