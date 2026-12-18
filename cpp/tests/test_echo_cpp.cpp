#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <span>
#include <type_traits>

#include "echo/echo.hpp"

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                   \
            ++g_failures;                                                                          \
        }                                                                                          \
    } while (0)

#define CHECK_NEAR(a, b, tol)                                                                      \
    do {                                                                                           \
        const double _a = (a);                                                                     \
        const double _b = (b);                                                                     \
        if (!std::isfinite(_a) || !std::isfinite(_b) || std::fabs(_a - _b) > (tol)) {              \
            std::fprintf(                                                                          \
                stderr, "FAIL %s:%d: |%.12g - %.12g| > %.12g\n", __FILE__, __LINE__, _a, _b,       \
                static_cast<double>(tol)                                                           \
            );                                                                                     \
            ++g_failures;                                                                          \
        }                                                                                          \
    } while (0)

// ============================================================================
// Compile-time checks (trivially copyable POD arenas, concepts, constexpr layout)
// ============================================================================

inline constexpr echo::Config<6> kCfg4{.capacity = 4, .max_real = 4};
inline constexpr echo::Config<6> kCfg4Static{
    .capacity = 4,
    .max_real = 2,
    .static_schema = true,
    .binary_mask = 0b1010ull, // slots 1, 3 are binary; slots 0, 2 are real
};
inline constexpr echo::Config<3> kCfgCustomH{
    .capacity = 4,
    .max_real = 4,
    .horizons = {5, 15, 60},
};
inline constexpr echo::Config<6> kCfg8{.capacity = 8, .max_real = 8};
inline constexpr echo::Config<6> kCfg16{.capacity = 16, .max_real = 16};
inline constexpr echo::Config<6> kCfg32{.capacity = 32, .max_real = 32};
inline constexpr echo::Config<6> kCfg64{.capacity = 64, .max_real = 64};
inline constexpr echo::Config<6> kCfg64Static{
    .capacity = 64,
    .max_real = 0,
    .static_schema = true,
    .binary_mask = ~0ull,
};

inline constexpr echo::Config<6> kCfg4StaticRoles{
    .capacity = 4,
    .max_real = 3,
    .static_schema = true,
    .has_static_roles = true,
    .binary_mask = 0b0010ull,
    .static_roles = {
        echo::ChannelRole::State,
        echo::ChannelRole::Control,
        echo::ChannelRole::Exogenous,
        echo::ChannelRole::Sink,
    },
};

static_assert(kCfg4.is_valid());
static_assert(kCfg4Static.is_valid());
static_assert(kCfg4StaticRoles.is_valid());
static_assert(kCfg4Static.static_role(0) == echo::ChannelRole::State);
static_assert(kCfg4Static.static_role(1) == echo::ChannelRole::Control);
static_assert(kCfg4StaticRoles.static_role(2) == echo::ChannelRole::Exogenous);
static_assert(kCfg4StaticRoles.static_role(3) == echo::ChannelRole::Sink);
static_assert(!echo::can_drive(echo::ChannelRole::Sink, echo::ChannelRole::State));
static_assert(!echo::can_drive(echo::ChannelRole::Control, echo::ChannelRole::Exogenous));
static_assert(!echo::can_drive(echo::ChannelRole::State, echo::ChannelRole::Exogenous));
static_assert(echo::can_drive(echo::ChannelRole::Exogenous, echo::ChannelRole::Exogenous));
static_assert(echo::can_drive(echo::ChannelRole::Control, echo::ChannelRole::State));
static_assert(echo::can_drive(echo::ChannelRole::State, echo::ChannelRole::Sink));
static_assert(!echo::can_drive(echo::ChannelRole::State, echo::ChannelRole::Control));
static_assert(std::is_trivially_copyable_v<echo::HotState<kCfg4StaticRoles>>);
static_assert(kCfgCustomH.is_valid());
static_assert(echo::ensemble::fast_horizon_index(echo::kDefaultConfig.horizons) == 2u);
static_assert(echo::ensemble::fast_horizon_index(kCfgCustomH.horizons) == 2u);
static_assert(kCfg8.is_valid());
static_assert(kCfg16.is_valid());
static_assert(kCfg64.is_valid());
static_assert(kCfg64Static.is_valid());
static_assert(kCfg4Static.static_is_binary(0) == false);
static_assert(kCfg4Static.static_is_binary(1) == true);
static_assert(kCfg4Static.static_is_binary(2) == false);
static_assert(kCfg4Static.static_is_binary(3) == true);
static_assert(kCfg4Static.static_real_slot(0) == 0u);
static_assert(kCfg4Static.static_real_slot(1) == echo::kInvalidSlot);
static_assert(kCfg4Static.static_real_slot(2) == 1u);
static_assert(kCfg4Static.static_real_slot(3) == echo::kInvalidSlot);

static_assert(std::is_trivially_copyable_v<echo::HotState<kCfg4>>);
static_assert(std::is_trivially_copyable_v<echo::HorizonRings<kCfg4>>);
static_assert(std::is_trivially_copyable_v<echo::HistoryRing<kCfg4>>);
static_assert(std::is_trivially_copyable_v<echo::HotState<kCfg4Static>>);
static_assert(std::is_trivially_copyable_v<echo::HotState<kCfg8>>);
static_assert(std::is_trivially_copyable_v<echo::HotState<kCfg16>>);
static_assert(std::is_trivially_copyable_v<echo::HotState<kCfg64>>);
static_assert(std::is_trivially_copyable_v<echo::HotState<kCfg64Static>>);
static_assert(&echo::EnsembleHot<kCfg64>::all_binary != nullptr);
static_assert(&echo::EnsembleHot<kCfg64>::init != nullptr);
static_assert(&echo::EnsembleHot<kCfg64Static>::all_binary != nullptr);
static_assert(&echo::EnsembleHot<kCfg64Static>::init != nullptr);
static_assert(echo::detail::full_mask<0>() == 0ull);
static_assert(echo::detail::full_mask<4>() == 0xFull);
static_assert(echo::detail::full_mask<64>() == ~0ull);
static_assert(std::is_trivially_copyable_v<echo::PeriodScratch<>>);
static_assert(sizeof(echo::HotState<kCfg4Static>) < sizeof(echo::HotState<kCfg4>));

// ============================================================================
// Custom non-RAM HistoryStore (simulating paged SPI FRAM / NOR Flash block store)
// ============================================================================

template <auto Cfg>
class SimulatedFramHistoryStore {
public:
    static constexpr std::size_t SPAN = Cfg.history_span();
    static constexpr std::size_t D = Cfg.capacity;
    static constexpr std::size_t ROW_BYTES = D * sizeof(double);

    explicit SimulatedFramHistoryStore(std::byte* backing_bytes) noexcept
        : backing_(backing_bytes) {}

    [[nodiscard]] constexpr std::size_t span() const noexcept { return SPAN; }
    [[nodiscard]] std::int64_t written_count() const noexcept { return written_count_; }
    void set_written_count(std::int64_t count) noexcept { written_count_ = count; }

    [[nodiscard]] bool has_tick(std::int64_t tick) const noexcept {
        return tick >= 0 && tick < written_count_ &&
               (written_count_ - 1 - tick) < static_cast<std::int64_t>(SPAN);
    }

    [[nodiscard]] double read(std::int64_t tick, std::size_t ch) const noexcept {
        if (!has_tick(tick)) return echo::numeric::kNan;
        ++read_ops_;
        const std::size_t slot = static_cast<std::size_t>(tick) % SPAN;
        double val = 0.0;
        std::memcpy(&val, backing_ + slot * ROW_BYTES + ch * sizeof(double), sizeof(double));
        return val;
    }

    [[nodiscard]] bool read_row(std::int64_t tick, std::span<double, D> out) const noexcept {
        if (!has_tick(tick)) {
            for (std::size_t j = 0; j < D; ++j) out[j] = echo::numeric::kNan;
            return false;
        }
        ++read_ops_;
        const std::size_t slot = static_cast<std::size_t>(tick) % SPAN;
        std::memcpy(out.data(), backing_ + slot * ROW_BYTES, ROW_BYTES);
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
        ++write_ops_;
        const std::size_t slot = static_cast<std::size_t>(tick) % SPAN;
        std::memcpy(backing_ + slot * ROW_BYTES, row.data(), ROW_BYTES);
        if (tick + 1 > written_count_) written_count_ = tick + 1;
    }

    void clear_channel(std::size_t ch) noexcept {
        const double nan_v = echo::numeric::kNan;
        for (std::size_t s = 0; s < SPAN; ++s) {
            std::memcpy(backing_ + s * ROW_BYTES + ch * sizeof(double), &nan_v, sizeof(double));
        }
    }

    void reset() noexcept {
        written_count_ = 0;
        const double nan_v = echo::numeric::kNan;
        for (std::size_t s = 0; s < SPAN; ++s) {
            for (std::size_t j = 0; j < D; ++j) {
                std::memcpy(backing_ + s * ROW_BYTES + j * sizeof(double), &nan_v, sizeof(double));
            }
        }
    }

    [[nodiscard]] std::uint64_t read_ops() const noexcept { return read_ops_; }
    [[nodiscard]] std::uint64_t write_ops() const noexcept { return write_ops_; }

private:
    std::byte* backing_;
    std::int64_t written_count_ = 0;
    mutable std::uint64_t read_ops_ = 0;
    std::uint64_t write_ops_ = 0;
};

static_assert(echo::HistoryStore<SimulatedFramHistoryStore<kCfg4Static>, kCfg4Static.capacity>);

// ============================================================================
// Streaming in-memory ByteWriter / ByteReader for checkpoint testing
// ============================================================================

struct BufferWriter {
    std::byte* buf;
    std::size_t cap;
    std::size_t pos = 0;

    bool write(std::span<const std::byte> data) noexcept {
        if (pos + data.size() > cap) return false;
        std::memcpy(buf + pos, data.data(), data.size());
        pos += data.size();
        return true;
    }
};

struct BufferReader {
    const std::byte* buf;
    std::size_t len;
    std::size_t pos = 0;

    bool read(std::span<std::byte> data) noexcept {
        if (pos + data.size() > len) return false;
        std::memcpy(data.data(), buf + pos, data.size());
        pos += data.size();
        return true;
    }

    bool rewind() noexcept {
        pos = 0;
        return true;
    }
};

static_assert(echo::ByteWriter<BufferWriter>);
static_assert(echo::ByteReader<BufferReader>);

// Static zero-initialized arenas (just like MCU .bss placement)
echo::HotState<kCfg4> g_hot4;
echo::HorizonRings<kCfg4> g_rings4;
echo::HistoryRing<kCfg4> g_hist4;

echo::HotState<kCfg4> g_hot4_b;
echo::HorizonRings<kCfg4> g_rings4_b;
echo::HistoryRing<kCfg4> g_hist4_b;

echo::HotState<kCfg4Static> g_hot4s;
echo::HorizonRings<kCfg4Static> g_rings4s;
std::array<std::byte, kCfg4Static.history_span() * kCfg4Static.capacity * sizeof(double)> g_fram_bytes;

echo::HotState<kCfgCustomH> g_hot_ch;
echo::HorizonRings<kCfgCustomH> g_rings_ch;
echo::HistoryRing<kCfgCustomH> g_hist_ch;

echo::EnsembleHot<kCfgCustomH> g_ens_ch;
echo::EnsembleRings<kCfgCustomH> g_ens_rings_ch;
echo::HistoryRing<kCfgCustomH> g_ens_hist_ch;

echo::PeriodScratch<> g_scratch;
std::array<std::byte, 2u * 1024u * 1024u> g_ckpt_buf;

echo::HotState<kCfg16> g_hot16;
echo::HorizonRings<kCfg16> g_rings16;
echo::HistoryRing<kCfg16> g_hist16;

echo::HotState<kCfg32> g_hot32;
echo::HorizonRings<kCfg32> g_rings32;
echo::HistoryRing<kCfg32> g_hist32;

void test_sym_matrix_and_rls() {
    echo::numeric::SymMatrix<4> P{};
    P.set_identity(10.0);
    std::array<double, 4> w{0.0, 0.0, 0.0, 0.0};
    std::array<double, 4> x{1.0, 2.0, -1.0, 0.5};
    std::array<double, 4> proj{};
    const double den = P.rls_project(x.data(), proj.data());
    CHECK_NEAR(proj[0], 10.0, 1e-12);
    CHECK_NEAR(proj[1], 20.0, 1e-12);
    CHECK_NEAR(proj[2], -10.0, 1e-12);
    CHECK_NEAR(proj[3], 5.0, 1e-12);
    CHECK_NEAR(den, 1.0 + 10.0 * (1.0 + 4.0 + 1.0 + 0.25), 1e-12);

    echo::numeric::rls_step<4>(w.data(), P, x.data(), 3.0, 0.99, true, 20.0);
    // Symmetry check
    for (std::size_t r = 0; r < 4; ++r) {
        for (std::size_t c = 0; c < 4; ++c) {
            CHECK_NEAR(P.get(r, c), P.get(c, r), 1e-15);
        }
    }
    // Diagonal shrink check
    P.set_identity(2000.0);
    P.at_upper(0, 1) = 100.0;
    P.shrink_diagonal(1000.0);
    CHECK_NEAR(P.get(0, 0), 1000.0, 1e-10);
    CHECK_NEAR(P.get(1, 1), 1000.0, 1e-10);
    CHECK_NEAR(P.get(0, 1), 50.0, 1e-10);
}

void test_fft_and_detect_period() {
    // 1. Round-trip rfft -> irfft exactness
    constexpr std::size_t N = 256;
    std::array<double, N> orig{};
    std::array<double, N> buf{};
    for (std::size_t i = 0; i < N; ++i) {
        orig[i] = std::sin(2.0 * echo::kPi * 7.0 * static_cast<double>(i) / static_cast<double>(N)) +
                  0.5 * std::cos(2.0 * echo::kPi * 19.0 * static_cast<double>(i) / static_cast<double>(N));
        buf[i] = orig[i];
    }
    echo::BuiltinRadix2Fft fft{};
    fft.rfft_inplace(buf, N);
    fft.irfft_inplace(buf, N);
    for (std::size_t i = 0; i < N; ++i) {
        CHECK_NEAR(buf[i], orig[i], 1e-12);
    }

    // 2. Period detection on synthetic 96-step periodic signal with linear drift + NaNs
    std::array<double, 720> sig{};
    for (std::size_t i = 0; i < sig.size(); ++i) {
        sig[i] = 50.0 + 0.01 * static_cast<double>(i) +
                 4.0 * std::sin(2.0 * echo::kPi * static_cast<double>(i) / 96.0);
    }
    sig[100] = echo::numeric::kNan;
    sig[101] = echo::numeric::kNan;
    const auto est = echo::detect_period(std::span<const double>(sig), g_scratch, fft);
    CHECK(est.period >= 95u && est.period <= 97u);
    CHECK(est.score > 0.7);
}

void test_static_schema_and_fram_store() {
    SimulatedFramHistoryStore<kCfg4Static> fram(g_fram_bytes.data());
    echo::coupled::CoupledForecaster<kCfg4Static, SimulatedFramHistoryStore<kCfg4Static>> model(
        g_hot4s, g_rings4s, fram, &g_scratch
    );
    model.init();

    // Static schema rejects mismatched kind or retire()
    CHECK(model.register_channel(0, echo::ChannelKind::Real) == echo::Status::Ok);
    CHECK(model.register_channel(1, echo::ChannelKind::Binary) == echo::Status::Ok);
    CHECK(model.register_channel(1, echo::ChannelKind::Real) == echo::Status::StaticSchemaImmutable);
    CHECK(model.retire(0) == echo::Status::StaticSchemaImmutable);

    double x0 = 70.0;
    double x2 = 65.0;
    for (std::int64_t t = 0; t < 200; ++t) {
        const double u1 = static_cast<double>((t / 20) % 2);
        const double u3 = static_cast<double>((t / 35) % 2);
        x0 += (u1 > 0.5 ? 0.05 : -0.04);
        x2 += 0.02 * std::sin(static_cast<double>(t) / 25.0);
        const std::array<double, 4> obs = {x0, u1, x2, u3};
        CHECK(model.observe(t, obs) == echo::Status::Ok);
    }
    CHECK(model.history().write_ops() == 200u);
    CHECK(model.history().read_ops() > 1000u);

    std::array<double, 4> pred{};
    CHECK(model.predict(40.0, pred, echo::CoupledArm::Coupled) == echo::Status::Ok);
    CHECK(std::isfinite(pred[0]) && std::isfinite(pred[2]));

    // Counterfactual predict_from & time_to
    std::array<echo::fusion::ChannelHold, 4> holds{};
    holds[1] = {.active = true, .scalar = 1.0};
    std::array<echo::RolloutPath, 4> paths{};
    CHECK(model.predict_from(holds, paths, false) == echo::Status::Ok);
    CHECK(paths[0].valid && paths[2].valid && !paths[1].valid && !paths[3].valid);

    double mins = 0.0;
    CHECK(model.time_to(holds, 0, x0 + 0.5, mins, echo::Direction::Above) == echo::Status::Ok);
    CHECK(mins >= 0.0);
}

void test_runtime_schema_retire_and_checkpoint() {
    echo::coupled::CoupledForecaster<kCfg4> m1(
        g_hot4, g_rings4, echo::RamHistoryStore<kCfg4>(g_hist4), &g_scratch
    );
    m1.init();
    CHECK(m1.register_channel(0, echo::ChannelKind::Real) == echo::Status::Ok);
    CHECK(m1.register_channel(1, echo::ChannelKind::Binary) == echo::Status::Ok);
    CHECK(m1.register_channel(2, echo::ChannelKind::Real) == echo::Status::Ok);

    double x = 70.0;
    double y = 68.0;
    for (std::int64_t t = 0; t < 180; ++t) {
        const double u = static_cast<double>((t / 15) % 2);
        x += (u > 0.5 ? 0.06 : -0.05);
        y += 0.03 * std::cos(static_cast<double>(t) / 30.0);
        const std::array<double, 4> obs = {x, u, y, echo::numeric::kNan};
        CHECK(m1.observe(t, obs) == echo::Status::Ok);
    }

    // Streaming checkpoint round-trip
    BufferWriter writer{g_ckpt_buf.data(), g_ckpt_buf.size(), 0};
    CHECK(echo::checkpoint::serialize(m1, writer) == echo::Status::Ok);
    CHECK(writer.pos > 64u);

    echo::coupled::CoupledForecaster<kCfg4> m2(
        g_hot4_b, g_rings4_b, echo::RamHistoryStore<kCfg4>(g_hist4_b), &g_scratch
    );
    m2.init();
    BufferReader reader{g_ckpt_buf.data(), writer.pos, 0};
    CHECK(echo::checkpoint::deserialize(m2, reader) == echo::Status::Ok);
    CHECK(reader.pos == writer.pos);

    // Predictions must match bit-for-bit before and after additional ticks
    for (double dt : {0.0, 10.0, 40.0, 240.0}) {
        std::array<double, 4> p1{}, p2{};
        CHECK(m1.predict(dt, p1) == echo::Status::Ok);
        CHECK(m2.predict(dt, p2) == echo::Status::Ok);
        CHECK_NEAR(p1[0], p2[0], 0.0);
        CHECK_NEAR(p1[2], p2[2], 0.0);
    }
    for (std::int64_t t = 180; t < 210; ++t) {
        const double u = static_cast<double>((t / 15) % 2);
        x += (u > 0.5 ? 0.06 : -0.05);
        y += 0.03 * std::cos(static_cast<double>(t) / 30.0);
        const std::array<double, 4> obs = {x, u, y, echo::numeric::kNan};
        CHECK(m1.observe(t, obs) == echo::Status::Ok);
        CHECK(m2.observe(t, obs) == echo::Status::Ok);
    }
    std::array<double, 4> p1{}, p2{};
    CHECK(m1.predict(40.0, p1) == echo::Status::Ok);
    CHECK(m2.predict(40.0, p2) == echo::Status::Ok);
    CHECK_NEAR(p1[0], p2[0], 0.0);
    CHECK_NEAR(p1[2], p2[2], 0.0);

    // Corruption detection: flip a bit in payload
    g_ckpt_buf[writer.pos / 2u] ^= std::byte{0x01};
    BufferReader bad_reader{g_ckpt_buf.data(), writer.pos, 0};
    CHECK(echo::checkpoint::deserialize(m2, bad_reader) == echo::Status::CorruptCheckpoint);

    // Retire slot 2 and re-register as binary: surviving channel keeps its public forecast curve
    // (residual remains valid), while the retired slot is cleared.
    CHECK(m1.retire(2) == echo::Status::Ok);
    CHECK(m1.register_channel(2, echo::ChannelKind::Binary) == echo::Status::Ok);
    std::array<echo::ForecastError, 4> errs{};
    CHECK(m1.error(20.0, errs) == echo::Status::Ok);
    CHECK(errs[0].valid && errs[0].has_residual);
    CHECK(!errs[2].valid && !errs[2].has_residual);
}

echo::EnsembleHot<kCfg64> g_ens64;
echo::EnsembleHot<kCfg64Static> g_ens64_static;

void test_capacity_64_masks() {
    g_ens64.init();
    CHECK(g_ens64.registered_mask == 0ull);
    CHECK(!g_ens64.all_binary());
    g_ens64.binary_mask = ~0ull;
    CHECK(g_ens64.all_binary());
    g_ens64.binary_mask &= ~(1ull << 63);
    CHECK(!g_ens64.all_binary());

    g_ens64_static.init();
    CHECK(g_ens64_static.registered_mask == ~0ull);
    CHECK(g_ens64_static.all_binary());
    CHECK(g_ens64_static.is_registered(63));
    CHECK(g_ens64_static.is_binary(63));
}

void test_anytime_rollout_cursor_and_skill() {
    echo::coupled::CoupledForecaster<kCfg4> m(
        g_hot4, g_rings4, echo::RamHistoryStore<kCfg4>(g_hist4), &g_scratch
    );
    m.init();
    CHECK(m.register_channel(0, echo::ChannelKind::Real) == echo::Status::Ok);
    CHECK(m.register_channel(1, echo::ChannelKind::Real) == echo::Status::Ok);
    CHECK(m.register_channel(2, echo::ChannelKind::Binary) == echo::Status::Ok);

    double theta = 68.0;
    for (std::int64_t t = 0; t < 420; ++t) {
        const double omega = 42.0 + 10.0 * std::sin(2.0 * echo::kPi * static_cast<double>(t) / 96.0);
        const double kappa = static_cast<double>((t / 20) % 2);
        theta += 0.07 * kappa + 0.005 * (omega - theta);
        const std::array<double, 4> obs = {theta, omega, kappa, echo::numeric::kNan};
        CHECK(m.observe(t, obs) == echo::Status::Ok);
    }

    // 1. Lazy RolloutCursor: 0 steps up front, fractional eval, t > 480, out-of-order re-seed
    std::array<echo::fusion::ChannelHold, 4> holds{};
    holds[2] = {.active = true, .scalar = 1.0};
    holds[1] = {.active = true, .scalar = 50.0};

    echo::fusion::RolloutCursor<kCfg4> cursor{};
    CHECK(m.make_rollout(holds, cursor) == echo::Status::Ok);
    CHECK(cursor.steps_simulated() == 0u);
    CHECK(!cursor.is_stale(m.hot().ens));

    std::array<double, 4> v0{};
    CHECK(cursor.eval(0.0, v0) == echo::Status::Ok);
    CHECK(cursor.steps_simulated() == 0u);
    CHECK(std::isfinite(v0[0]) && std::isnan(v0[2]));

    std::array<double, 4> v12_4{}, v12{}, v13{};
    CHECK(cursor.eval(12.4, v12_4) == echo::Status::Ok);
    CHECK(cursor.steps_simulated() == 13u);
    CHECK(cursor.eval(12.0, v12) == echo::Status::Ok);
    CHECK(cursor.eval(13.0, v13) == echo::Status::Ok);
    CHECK(cursor.steps_simulated() == 13u); // prev_xhat_ and sim_xhat_ hit without re-stepping
    CHECK_NEAR(v12_4[0], v12[0] + 0.4 * (v13[0] - v12[0]), 1e-12);

    // Past old 480-step wall: t = 1000 and t = 1500.5
    std::array<double, 4> v1000{}, v1500_5{}, v1500{}, v1501{};
    CHECK(cursor.eval(1000.0, v1000) == echo::Status::Ok);
    CHECK(cursor.steps_simulated() == 1000u);
    CHECK(std::isfinite(v1000[0]));
    CHECK(cursor.eval(1500.5, v1500_5) == echo::Status::Ok);
    CHECK(cursor.steps_simulated() == 1501u);
    CHECK(cursor.eval(1500.0, v1500) == echo::Status::Ok);
    CHECK(cursor.eval(1501.0, v1501) == echo::Status::Ok);
    CHECK_NEAR(v1500_5[0], 0.5 * (v1500[0] + v1501[0]), 1e-12);

    // Out-of-order earlier query cleanly re-seeds from parent snapshot with zero heap
    std::array<double, 4> v12_4_again{};
    CHECK(cursor.eval(12.4, v12_4_again) == echo::Status::Ok);
    CHECK_NEAR(v12_4_again[0], v12_4[0], 1e-12);

    // Negative / NaN time rejected
    CHECK(cursor.eval(-1.0, v0) == echo::Status::UnsupportedHorizon);
    CHECK(cursor.eval(echo::numeric::kNan, v0) == echo::Status::UnsupportedHorizon);

    // 2. time_to: early exit, exact 1-tick interpolation, steady-state inf, max_steps guard
    echo::fusion::RolloutCursor<kCfg4> cur_tt{};
    CHECK(m.make_rollout(holds, cur_tt) == echo::Status::Ok);
    double eta0 = -1.0;
    CHECK(cur_tt.time_to(0, v0[0], eta0, echo::Direction::Above) == echo::Status::Ok);
    CHECK_NEAR(eta0, 0.0, 0.0);
    CHECK(cur_tt.steps_simulated() == 0u);

    const double target_lvl = v0[0] + 0.35;
    double eta = 0.0;
    CHECK(cur_tt.time_to(0, target_lvl, eta, echo::Direction::Above) == echo::Status::Ok);
    CHECK(std::isfinite(eta) && eta > 0.0 && eta < 60.0);
    const std::size_t k_hi = static_cast<std::size_t>(std::ceil(eta));
    CHECK(cur_tt.steps_simulated() == k_hi);
    std::array<double, 4> v_at_eta{};
    CHECK(cur_tt.eval(eta, v_at_eta) == echo::Status::Ok);
    CHECK_NEAR(v_at_eta[0], target_lvl, 1e-12);

    // Steady-state convergence returns +inf naturally without hitting 100000
    std::array<echo::fusion::ChannelHold, 4> holds_off{};
    holds_off[2] = {.active = true, .scalar = 0.0};
    holds_off[1] = {.active = true, .scalar = 40.0};
    echo::fusion::RolloutCursor<kCfg4> cur_inf{};
    CHECK(m.make_rollout(holds_off, cur_inf) == echo::Status::Ok);
    double eta_inf = 0.0;
    CHECK(cur_inf.time_to(0, v0[0] + 50.0, eta_inf, echo::Direction::Above) == echo::Status::Ok);
    CHECK(std::isinf(eta_inf) && eta_inf > 0.0);
    CHECK(cur_inf.steps_simulated() > 12u && cur_inf.steps_simulated() < 10000u);

    // max_steps safety guard
    echo::fusion::RolloutCursor<kCfg4> cur_cap{};
    CHECK(m.make_rollout(holds, cur_cap) == echo::Status::Ok);
    double eta_cap = 0.0;
    CHECK(cur_cap.time_to(0, v0[0] + 50.0, eta_cap, echo::Direction::Above, 25u) == echo::Status::Ok);
    CHECK(std::isinf(eta_cap));
    CHECK(cur_cap.steps_simulated() == 25u);

    // 3. Callable hold (step_with & time_to_with, zero virtual dispatch)
    echo::fusion::RolloutCursor<kCfg4> cur_fn{};
    CHECK(m.make_rollout(holds, cur_fn) == echo::Status::Ok);
    for (std::size_t step = 0; step < 20u; ++step) {
        CHECK(cur_fn.step_with([](std::size_t k, std::size_t j) noexcept -> double {
            if (j == 2u) return (k <= 10u) ? 1.0 : 0.0;
            return 45.0 + 0.2 * static_cast<double>(k);
        }) == echo::Status::Ok);
    }
    CHECK(cur_fn.steps_simulated() == 20u);
    std::array<double, 4> v_fn{};
    CHECK(cur_fn.eval(20.0, v_fn) == echo::Status::Ok);
    CHECK_NEAR(v_fn[1], 49.0, 1e-12);

    // Invalid binary value from callable returns InvalidArgument
    CHECK(cur_fn.step_with([](std::size_t, std::size_t j) noexcept -> double {
        return (j == 2u) ? 0.5 : 45.0;
    }) == echo::Status::InvalidArgument);

    // 4. Multi-age shadow uncertainty monotonic growth (aleatoric + quadrature epistemic)
    std::array<double, 4> u0{}, u15{}, u135{}, u1000{}, u15_epi{}, e15{};
    CHECK(cursor.uncertainty(0.0, u0, false) == echo::Status::Ok);
    CHECK(cursor.uncertainty(15.0, u15, false) == echo::Status::Ok);
    CHECK(cursor.uncertainty(135.0, u135, false) == echo::Status::Ok);
    CHECK(cursor.uncertainty(1000.0, u1000, false) == echo::Status::Ok);
    CHECK(cursor.epistemic_uncertainty(15.0, e15) == echo::Status::Ok);
    CHECK(cursor.uncertainty(15.0, u15_epi, true) == echo::Status::Ok);
    CHECK_NEAR(u0[0], 0.0, 0.0);
    CHECK_NEAR(u15[1], 0.0, 0.0); // held channel has 0 uncertainty
    CHECK_NEAR(e15[1], 0.0, 0.0);
    CHECK(std::isfinite(e15[0]) && e15[0] >= 0.0);
    CHECK_NEAR(u15_epi[0], std::hypot(u15[0], e15[0]), 1e-12);
    CHECK(std::isfinite(u15[0]) && std::isfinite(u135[0]) && std::isfinite(u1000[0]));
    CHECK(u0[0] <= u15[0] + 1e-12);
    CHECK(u15[0] <= u135[0] + 1e-12);
    CHECK(u135[0] <= u1000[0] + 1e-12);

    // 5. Horizon-free predict(>480), error(>480), skill, effective_horizon
    std::array<double, 4> p480{}, p480_eps{}, p1000{};
    CHECK(m.predict(480.0, p480) == echo::Status::Ok);
    CHECK(m.predict(480.0001, p480_eps) == echo::Status::Ok);
    CHECK(m.predict(1000.0, p1000) == echo::Status::Ok);
    CHECK_NEAR(p480[0], p480_eps[0], 1e-2);
    CHECK(std::isfinite(p1000[0]) && std::isfinite(p1000[1]));
    CHECK(p1000[2] >= 0.0 && p1000[2] <= 1.0); // binary clamped

    std::array<echo::ForecastError, 4> e480{}, e1000{}, e5000{};
    CHECK(m.error(480.0, e480) == echo::Status::Ok);
    CHECK(m.error(1000.0, e1000) == echo::Status::Ok);
    CHECK(m.error(5000.0, e5000) == echo::Status::Ok);
    if (e480[0].valid) {
        CHECK(e1000[0].valid && !e1000[0].has_residual);
        CHECK(e5000[0].valid && !e5000[0].has_residual);
        CHECK(e1000[0].uncertainty >= e480[0].uncertainty - 1e-12);
        CHECK(e5000[0].uncertainty >= e1000[0].uncertainty - 1e-12);
    }

    std::array<double, 4> sk0{}, sk40{}, sk1000{}, eh{};
    CHECK(m.skill(0.0, sk0) == echo::Status::Ok);
    CHECK_NEAR(sk0[0], 1.0, 0.0);
    CHECK(m.skill(40.0, sk40) == echo::Status::Ok);
    CHECK(std::isfinite(sk40[0]));
    CHECK(m.skill(1000.0, sk1000) == echo::Status::Ok);
    CHECK(m.effective_horizon(eh, 0.1) == echo::Status::Ok);
    CHECK(std::isfinite(eh[0]) && eh[0] >= 0.0);
    CHECK(m.effective_horizon(eh, 0.0) == echo::Status::InvalidArgument);
    CHECK(m.effective_horizon(eh, 1.0) == echo::Status::InvalidArgument);

    // 6. Stale cursor detection after observe() and after retire()
    const std::array<double, 4> next_obs = {theta + 0.02, 42.0, 1.0, echo::numeric::kNan};
    CHECK(m.observe(420, next_obs) == echo::Status::Ok);
    CHECK(cursor.is_stale(m.hot().ens));
    CHECK(cursor.eval(10.0, v0) == echo::Status::StaleCursor);
    CHECK(cursor.time_to(0, 75.0, eta, echo::Direction::Above) == echo::Status::StaleCursor);
    CHECK(cursor.uncertainty(10.0, u15) == echo::Status::StaleCursor);

    echo::fusion::RolloutCursor<kCfg4> cur_ret{};
    CHECK(m.make_rollout(holds, cur_ret) == echo::Status::Ok);
    CHECK(m.retire(1) == echo::Status::Ok);
    CHECK(cur_ret.is_stale(m.hot().ens));
    CHECK(cur_ret.eval(5.0, v0) == echo::Status::StaleCursor);
}

void test_custom_short_horizons() {
    echo::coupled::CoupledForecaster<kCfgCustomH> mc(
        g_hot_ch, g_rings_ch, echo::RamHistoryStore<kCfgCustomH>(g_hist_ch), &g_scratch
    );
    mc.init();
    CHECK(mc.register_channel(0, echo::ChannelKind::Real) == echo::Status::Ok);
    CHECK(mc.register_channel(1, echo::ChannelKind::Binary) == echo::Status::Ok);

    echo::ensemble::EnsembleForecaster<kCfgCustomH> me(
        g_ens_ch, g_ens_rings_ch, echo::RamHistoryStore<kCfgCustomH>(g_ens_hist_ch), &g_scratch
    );
    me.init();
    CHECK(me.register_channel(0, echo::ChannelKind::Real) == echo::Status::Ok);
    CHECK(me.register_channel(1, echo::ChannelKind::Binary) == echo::Status::Ok);

    for (std::int64_t t = 0; t < 200; ++t) {
        const double x = 70.0 + 3.0 * std::sin(2.0 * echo::kPi * static_cast<double>(t) / 48.0);
        const double u = static_cast<double>((t / 12) % 2);
        const std::array<double, 4> obs = {x, u, echo::numeric::kNan, echo::numeric::kNan};
        CHECK(mc.observe(t, obs) == echo::Status::Ok);
        CHECK(me.observe(t, obs) == echo::Status::Ok);
    }

    // Both coupled and ensemble predict cleanly inside [0, 60] AND past max_horizon=60!
    std::array<double, 4> pc60{}, pc300{}, pe60{}, pe300{};
    CHECK(mc.predict(60.0, pc60) == echo::Status::Ok);
    CHECK(mc.predict(300.0, pc300) == echo::Status::Ok);
    CHECK(me.predict(60.0, pe60) == echo::Status::Ok);
    CHECK(me.predict(300.0, pe300) == echo::Status::Ok);
    CHECK(std::isfinite(pc60[0]) && std::isfinite(pc300[0]));
    CHECK(std::isfinite(pe60[0]) && std::isfinite(pe300[0]));

    std::array<echo::ForecastError, 4> ec300{};
    CHECK(mc.error(300.0, ec300) == echo::Status::Ok);
    CHECK(ec300[0].valid && !ec300[0].has_residual && std::isfinite(ec300[0].uncertainty));

    std::array<double, 4> sk{}, eh{};
    CHECK(mc.skill(120.0, sk) == echo::Status::Ok);
    CHECK(std::isfinite(sk[0]));
    CHECK(mc.effective_horizon(eh, 0.1) == echo::Status::Ok);
    CHECK(std::isfinite(eh[0]) && eh[0] >= 0.0);
}

void test_causal_roles_isolation_and_real_control() {
    echo::coupled::CoupledForecaster<kCfg4> m1(
        g_hot4, g_rings4, echo::RamHistoryStore<kCfg4>(g_hist4), &g_scratch
    );
    echo::coupled::CoupledForecaster<kCfg4> m2(
        g_hot4_b, g_rings4_b, echo::RamHistoryStore<kCfg4>(g_hist4_b), &g_scratch
    );
    m1.init();
    m2.init();

    // Slot 0: State, Slot 1: real modulating Control, Slot 2: Exogenous, Slot 3: Sink
    for (auto* m : {&m1, &m2}) {
        CHECK(m->register_channel(0, echo::ChannelKind::Real, echo::ChannelRole::State) == echo::Status::Ok);
        CHECK(m->register_channel(1, echo::ChannelKind::Real, echo::ChannelRole::Control) == echo::Status::Ok);
        CHECK(m->register_channel(2, echo::ChannelKind::Real, echo::ChannelRole::Exogenous) == echo::Status::Ok);
        CHECK(m->register_channel(3, echo::ChannelKind::Real, echo::ChannelRole::Sink) == echo::Status::Ok);
    }

    // Real control and sink admit immediately at tick 0 (zero startup quarantine)
    const std::array<double, 4> obs0 = {70.0, 0.25, 45.0, 68.0};
    CHECK(m1.observe(0, obs0) == echo::Status::Ok);
    CHECK(m2.observe(0, std::array<double, 4>{70.0, 0.25, 45.0, 120.0}) == echo::Status::Ok);
    std::array<double, 4> p0{};
    CHECK(m1.predict(0.0, p0) == echo::Status::Ok);
    CHECK(std::isnan(p0[0])); // State still in startup quarantine
    CHECK_NEAR(p0[1], 0.25, 1e-12); // Real Control admitted immediately
    CHECK_NEAR(p0[3], 68.0, 1e-12); // Sink admitted immediately

    // Feed 260 ticks with identical State/Control/Exogenous and wildly diverging Sink
    double theta = 70.0;
    for (std::int64_t t = 1; t < 260; ++t) {
        const double iota = ((t / 20) % 2 == 0) ? 0.1 : 0.9;
        const double omega = 42.0 + 10.0 * std::sin(2.0 * echo::kPi * static_cast<double>(t) / 144.0);
        theta += 0.08 * iota + 0.004 * (omega - theta);
        const double sink1 = 65.0 + 0.2 * (theta - 70.0);
        const double sink2 = (t == 150) ? 1e15 : (200.0 + 30.0 * std::sin(static_cast<double>(t) / 7.0));
        CHECK(m1.observe(t, std::array<double, 4>{theta, iota, omega, sink1}) == echo::Status::Ok);
        CHECK(m2.observe(t, std::array<double, 4>{theta, iota, omega, sink2}) == echo::Status::Ok);
    }
    // Sink absurd sentinel 1e15 must have been rejected
    CHECK(m2.hot().cpl.rejected_extreme[3] >= 1);

    // Zero sink -> state/exogenous/control leak (exact bit-for-bit equality!)
    for (double dt : {0.0, 10.0, 40.0, 240.0}) {
        std::array<double, 4> p1{}, p2{};
        CHECK(m1.predict(dt, p1, echo::CoupledArm::Coupled) == echo::Status::Ok);
        CHECK(m2.predict(dt, p2, echo::CoupledArm::Coupled) == echo::Status::Ok);
        CHECK_NEAR(p1[0], p2[0], 0.0);
        CHECK_NEAR(p1[1], p2[1], 0.0);
        CHECK_NEAR(p1[2], p2[2], 0.0);
    }

    // Zero control -> exogenous feedback in rollout, while modulating real control drives state
    std::array<echo::fusion::ChannelHold, 4> h_lo{}, h_hi{};
    h_lo[1] = {.active = true, .scalar = 0.0};
    h_hi[1] = {.active = true, .scalar = 1.0};
    echo::fusion::RolloutCursor<kCfg4> c_lo{}, c_hi{};
    CHECK(m1.make_rollout(h_lo, c_lo) == echo::Status::Ok);
    CHECK(m1.make_rollout(h_hi, c_hi) == echo::Status::Ok);
    std::array<double, 4> v_lo{}, v_hi{};
    CHECK(c_lo.eval(60.0, v_lo) == echo::Status::Ok);
    CHECK(c_hi.eval(60.0, v_hi) == echo::Status::Ok);
    CHECK_NEAR(v_lo[2], v_hi[2], 0.0); // Exogenous completely invariant to control!
    CHECK(v_hi[0] > v_lo[0] + 0.5);    // State strongly responds to modulating real control!
}

void test_rollout_clone_fork_batch_and_epistemic() {
    echo::coupled::CoupledForecaster<kCfg4> m(
        g_hot4, g_rings4, echo::RamHistoryStore<kCfg4>(g_hist4), &g_scratch
    );
    m.init();
    CHECK(m.register_channel(0, echo::ChannelKind::Real, echo::ChannelRole::State) == echo::Status::Ok);
    CHECK(m.register_channel(1, echo::ChannelKind::Real, echo::ChannelRole::Control) == echo::Status::Ok);
    CHECK(m.register_channel(2, echo::ChannelKind::Real, echo::ChannelRole::Exogenous) == echo::Status::Ok);

    // Train with iota staying in [0.0, 0.2] so iota = 1.0 is genuinely out-of-distribution
    double theta = 70.0;
    for (std::int64_t t = 0; t < 300; ++t) {
        const double iota = ((t / 15) % 2 == 0) ? 0.0 : 0.2;
        const double omega = 45.0 + 8.0 * std::sin(2.0 * echo::kPi * static_cast<double>(t) / 120.0);
        theta += 0.10 * iota + 0.005 * (omega - theta);
        CHECK(m.observe(t, std::array<double, 4>{theta, iota, omega, echo::numeric::kNan}) == echo::Status::Ok);
    }

    // 1. clone() and fork() preserve already-simulated prefix and match full piecewise trajectory
    std::array<echo::fusion::ChannelHold, 4> h0{}, h1{};
    h0[1] = {.active = true, .scalar = 0.0};
    h1[1] = {.active = true, .scalar = 0.8};
    echo::fusion::RolloutCursor<kCfg4> base_cur{};
    CHECK(m.make_rollout(h0, base_cur) == echo::Status::Ok);
    CHECK(base_cur.advance_to(10u) == echo::Status::Ok);
    CHECK(base_cur.steps_simulated() == 10u);

    auto cloned = base_cur.clone();
    CHECK(cloned.steps_simulated() == 10u);
    std::array<double, 4> v_base30{}, v_clone30{};
    CHECK(cloned.eval(30.0, v_clone30) == echo::Status::Ok);

    echo::fusion::RolloutCursor<kCfg4> forked{};
    CHECK(base_cur.fork(h1, forked) == echo::Status::Ok);
    CHECK(forked.steps_simulated() == 10u);
    CHECK(base_cur.eval(30.0, v_base30) == echo::Status::Ok);
    CHECK_NEAR(v_base30[0], v_clone30[0], 0.0);

    std::array<double, 4> v_fork30{};
    CHECK(forked.eval(30.0, v_fork30) == echo::Status::Ok);

    // Compare forked against a fresh piecewise trajectory [0.0 x 10, 0.8 x 20]
    std::array<double, 30> pw_traj{};
    for (std::size_t i = 0; i < 10u; ++i) pw_traj[i] = 0.0;
    for (std::size_t i = 10u; i < 30u; ++i) pw_traj[i] = 0.8;
    std::array<echo::fusion::ChannelHold, 4> h_pw{};
    h_pw[1] = {.active = true, .scalar = 0.0, .trajectory = pw_traj};
    echo::fusion::RolloutCursor<kCfg4> pw_cur{};
    CHECK(m.make_rollout(h_pw, pw_cur) == echo::Status::Ok);
    std::array<double, 4> v_pw30{};
    CHECK(pw_cur.eval(30.0, v_pw30) == echo::Status::Ok);
    CHECK_NEAR(v_fork30[0], v_pw30[0], 1e-12);

    // 2. rollout_batch matches individual fork() cursors bit-for-bit on xhat and epi
    constexpr std::size_t K = 3u;
    constexpr std::size_t STEPS = 20u;
    constexpr std::size_t D = 4u;
    std::array<std::uint8_t, D> shared_mask = {0, 1, 0, 0};
    std::array<double, K * STEPS * D> trajs{};
    const std::array<double, K> levels = {0.0, 0.2, 1.0};
    for (std::size_t b = 0; b < K; ++b) {
        for (std::size_t s = 0; s < STEPS; ++s) {
            trajs[(b * STEPS + s) * D + 1u] = levels[b];
        }
    }
    std::array<double, K * (STEPS + 1u) * D> out_xhat{};
    std::array<double, K * (STEPS + 1u) * D> out_epi{};

    echo::fusion::RolloutCursor<kCfg4> root_cur{};
    CHECK(m.make_rollout(root_cur) == echo::Status::Ok);
    CHECK(echo::fusion::rollout_batch(
        root_cur, K, shared_mask, trajs, STEPS, out_xhat, out_epi
    ) == echo::Status::Ok);

    for (std::size_t b = 0; b < K; ++b) {
        std::array<echo::fusion::ChannelHold, 4> hb{};
        hb[1] = {.active = true, .scalar = levels[b]};
        echo::fusion::RolloutCursor<kCfg4> single{};
        CHECK(m.make_rollout(hb, single) == echo::Status::Ok);
        std::array<double, 4> vx{}, ve{};
        CHECK(single.eval(static_cast<double>(STEPS), vx) == echo::Status::Ok);
        CHECK(single.epistemic_uncertainty(static_cast<double>(STEPS), ve) == echo::Status::Ok);
        const std::size_t off = (b * (STEPS + 1u) + STEPS) * D;
        CHECK_NEAR(out_xhat[off + 0u], vx[0], 0.0);
        CHECK_NEAR(out_epi[off + 0u], ve[0], 0.0);
    }

    // 3. Control-conditioned epistemic uncertainty: unvisited iota=1.0 > visited iota=0.1
    const double epi_visited = out_epi[(0u * (STEPS + 1u) + STEPS) * D + 0u];
    const double epi_unvisited = out_epi[(2u * (STEPS + 1u) + STEPS) * D + 0u];
    CHECK(epi_unvisited > epi_visited * 1.5);
}

void test_disturbance_inference_and_learning_gating() {
    echo::coupled::CoupledForecaster<kCfg4> m(
        g_hot4, g_rings4, echo::RamHistoryStore<kCfg4>(g_hist4), &g_scratch
    );
    m.init();
    CHECK(m.register_channel(0, echo::ChannelKind::Real, echo::ChannelRole::State) == echo::Status::Ok);
    CHECK(m.register_channel(1, echo::ChannelKind::Binary, echo::ChannelRole::Control) == echo::Status::Ok);
    CHECK(m.register_channel(2, echo::ChannelKind::Real, echo::ChannelRole::Exogenous) == echo::Status::Ok);

    double theta = 70.0;
    for (std::int64_t t = 0; t < 260; ++t) {
        const double kappa = static_cast<double>((t / 20) % 2);
        const double omega = 45.0 + 4.0 * std::sin(2.0 * echo::kPi * static_cast<double>(t) / 144.0);
        theta += 0.08 * kappa + 0.003 * (omega - theta);
        CHECK(m.observe(t, std::array<double, 4>{theta, kappa, omega, echo::numeric::kNan}) == echo::Status::Ok);
    }

    std::array<echo::DisturbanceEstimate, 4> d_clean{};
    m.disturbances(d_clean);
    CHECK(d_clean[0].valid);
    CHECK(!d_clean[0].active);
    CHECK(d_clean[0].probability < 0.25);
    CHECK(!d_clean[1].valid); // binary control
    CHECK(!d_clean[2].valid); // exogenous

    // Inject persistent unmodeled negative drift (e.g. open window)
    for (std::int64_t t = 260; t < 290; ++t) {
        const double kappa = static_cast<double>((t / 20) % 2);
        const double omega = 45.0 + 4.0 * std::sin(2.0 * echo::kPi * static_cast<double>(t) / 144.0);
        theta += 0.08 * kappa + 0.003 * (omega - theta) - 0.18;
        CHECK(m.observe(t, std::array<double, 4>{theta, kappa, omega, echo::numeric::kNan}) == echo::Status::Ok);
    }

    std::array<echo::DisturbanceEstimate, 4> d_dist{};
    m.disturbances(d_dist);
    CHECK(d_dist[0].valid && d_dist[0].active);
    CHECK(d_dist[0].probability >= 0.5);
    CHECK(d_dist[0].drift < -0.05);

    // Rollout with include_disturbance=true propagates negative drift vs include_disturbance=false
    std::array<echo::fusion::ChannelHold, 4> holds{};
    holds[1] = {.active = true, .scalar = 0.0};
    echo::fusion::RolloutCursor<kCfg4> cur_with{}, cur_without{};
    CHECK(m.make_rollout(holds, cur_with, true) == echo::Status::Ok);
    CHECK(m.make_rollout(holds, cur_without, false) == echo::Status::Ok);
    std::array<double, 4> v_with{}, v_without{};
    CHECK(cur_with.eval(20.0, v_with) == echo::Status::Ok);
    CHECK(cur_without.eval(20.0, v_without) == echo::Status::Ok);
    CHECK(v_with[0] < v_without[0] - 0.5);

    // Explicit learn_weights=0 freezes all weights while updating xhat/last
    const auto saved_rate_w = m.hot().fus.rate_weights[0];
    const auto saved_eq_w = m.hot().fus.eq_weights[0];
    const auto saved_cpl_w = m.hot().cpl.weights[0][0];
    const std::array<double, 4> zero_lw = {0.0, 0.0, 0.0, 0.0};
    const double next_theta = theta - 0.2;
    CHECK(m.observe(290, std::array<double, 4>{next_theta, 0.0, 45.0, echo::numeric::kNan}, nullptr, zero_lw) == echo::Status::Ok);
    CHECK_NEAR(m.hot().fus.xhat[0], next_theta, 1e-12);
    for (std::size_t k = 0; k < saved_rate_w.size(); ++k) {
        CHECK_NEAR(m.hot().fus.rate_weights[0][k], saved_rate_w[k], 0.0);
    }
    for (std::size_t k = 0; k < saved_eq_w.size(); ++k) {
        CHECK_NEAR(m.hot().fus.eq_weights[0][k], saved_eq_w[k], 0.0);
    }
    for (std::size_t k = 0; k < saved_cpl_w.size(); ++k) {
        CHECK_NEAR(m.hot().cpl.weights[0][0][k], saved_cpl_w[k], 0.0);
    }
}

// Novelty excess of the active control direction (d = 2, rate features = 2d + 2): a direction
// at prior-level variance is fully novel, a learned one falls below the visited floor, and no
// admitted control means no novelty.
void test_active_ctrl_novelty_excess() {
    // bias, x level, ctrl level, x lag, ctrl lag, trailing feature
    const std::array<double, 6> phi{1.0, 0.3, 1.0, 0.1, 1.0, 0.0};
    auto ctrl = [](std::size_t k) { return k == 1u; };
    auto none = [](std::size_t) { return false; };
    echo::numeric::SymMatrix<6> prior{};
    prior.set_identity(0.05);
    CHECK_NEAR(echo::fusion::active_ctrl_novelty(prior, phi, 0, 2, ctrl), 1.0 - echo::fusion::kEpiNoveltyFloor, 1e-15);
    CHECK_NEAR(echo::fusion::active_ctrl_novelty(prior, phi, 0, 2, none), 0.0, 0.0);
    echo::numeric::SymMatrix<6> learned{};
    learned.set_identity(0.05);
    learned.at_upper(2, 2) = 0.05 * 0.05;
    learned.at_upper(4, 4) = 0.05 * 0.05;
    CHECK(echo::fusion::active_ctrl_novelty(learned, phi, 0, 2, ctrl) < echo::fusion::kCtrlNoveltyHold);
    // Parked control: its slots are individually uncertain (prior variance) but collinear with
    // the intercept, so the operating point (intercept + control) is learned. Eigenvalues of the
    // {bias, ctrl level, ctrl lag} block are 0.05 and 0.05 +/- sqrt(2) * 0.03 (positive definite).
    echo::numeric::SymMatrix<6> parked{};
    parked.set_identity(0.05);
    parked.at_upper(0, 2) = -0.03;
    parked.at_upper(0, 4) = -0.03;
    CHECK(echo::fusion::active_ctrl_novelty(parked, phi, 0, 2, ctrl) == 0.0);
}

// A never-excited control ``b`` with negative gain engages together with a shared control ``s``
// (previously credited only alongside the positive-gain ``a``) after an exogenous level shift.
// While the active control direction's rate-head variance is near its prior its effect is model
// error to be learned, so neither state channel may freeze its RLS head.
void test_novel_control_regime_change_keeps_learning() {
    echo::coupled::CoupledForecaster<kCfg16> m(
        g_hot16, g_rings16, echo::RamHistoryStore<kCfg16>(g_hist16), &g_scratch
    );
    m.init();
    CHECK(m.register_channel(0, echo::ChannelKind::Real, echo::ChannelRole::State) == echo::Status::Ok);
    CHECK(m.register_channel(1, echo::ChannelKind::Real, echo::ChannelRole::State) == echo::Status::Ok);
    CHECK(m.register_channel(2, echo::ChannelKind::Real, echo::ChannelRole::Exogenous) == echo::Status::Ok);
    for (std::size_t c = 3; c < 6u; ++c) {
        CHECK(m.register_channel(c, echo::ChannelKind::Binary, echo::ChannelRole::Control) == echo::Status::Ok);
    }
    double x = 20.0;
    double y = 20.0;
    auto feed = [&](std::int64_t t, bool a, bool b, double base) {
        const double tf = static_cast<double>(t);
        const double s = (a || b) ? 1.0 : 0.0;
        const double e = base + 3.0 * std::sin(2.0 * echo::kPi * tf / 1440.0);
        const double target = (s > 0.0) ? x + (a ? 40.0 : 0.0) - (b ? 40.0 : 0.0) : x;
        y += (target - y) / 4.0 + 0.02 * std::sin(1.3 * tf);
        x += 0.05 * s * (y - x) + 0.004 * (e - x) + 0.005 * std::sin(0.7 * tf);
        std::array<double, 16> row{};
        row.fill(echo::numeric::kNan);
        row[0] = x;
        row[1] = y;
        row[2] = e;
        row[3] = a ? 1.0 : 0.0;
        row[4] = b ? 1.0 : 0.0;
        row[5] = s;
        CHECK(m.observe(t, row) == echo::Status::Ok);
    };
    bool on = false;
    for (std::int64_t t = 0; t < 4000; ++t) {
        if (!on && x < 19.5) {
            on = true;
        } else if (on && x > 21.0) {
            on = false;
        }
        feed(t, on, false, 10.0);
    }
    x = 30.0;
    y = 30.0;
    on = false;
    int frozen = 0;
    double peak_p = 0.0;
    std::array<echo::DisturbanceEstimate, 16> dist{};
    for (std::int64_t k = 0; k < 1440; ++k) {
        if (!on && x > 29.5) {
            on = true;
        } else if (on && x < 28.0) {
            on = false;
        }
        feed(4000 + k, false, on, 40.0);
        m.disturbances(dist);
        for (std::size_t i = 0; i < 2u; ++i) {
            if (echo::fusion::disturbance_learning_weight(dist[i].probability) < 0.99) ++frozen;
            if (dist[i].probability > peak_p) peak_p = dist[i].probability;
        }
    }
    CHECK(frozen <= 4);
    CHECK(peak_p < 0.85);
}

// A real control steps 0 -> 60 once and then stays parked: its level is collinear with the
// rate-head intercept, so it is part of the learned operating point and must not widen the
// innovation band or hold the CUSUM reference. A drift on ``x`` after 2000 parked ticks is
// flagged within a few ticks and stays flagged.
void test_parked_control_fault_detected() {
    echo::coupled::CoupledForecaster<kCfg16> m(
        g_hot16, g_rings16, echo::RamHistoryStore<kCfg16>(g_hist16), &g_scratch
    );
    m.init();
    CHECK(m.register_channel(0, echo::ChannelKind::Real, echo::ChannelRole::State) == echo::Status::Ok);
    CHECK(m.register_channel(1, echo::ChannelKind::Real, echo::ChannelRole::Exogenous) == echo::Status::Ok);
    CHECK(m.register_channel(2, echo::ChannelKind::Real, echo::ChannelRole::Control) == echo::Status::Ok);
    double x = 50.0;
    const std::int64_t fault_at = 2030;
    std::int64_t first = -1;
    int active = 0;
    std::array<echo::DisturbanceEstimate, 16> dist{};
    for (std::int64_t t = 0; t < fault_at + 180; ++t) {
        const double tf = static_cast<double>(t);
        const double e = 30.0 + 5.0 * std::sin(2.0 * echo::kPi * tf / 1440.0);
        const double u = (t < 30) ? 0.0 : 60.0;
        x += 0.01 * (e - x) + 0.002 * u + 0.02 * std::sin(1.7 * tf);
        if (t >= fault_at) x += 0.12;
        std::array<double, 16> row{};
        row.fill(echo::numeric::kNan);
        row[0] = x;
        row[1] = e;
        row[2] = u;
        CHECK(m.observe(t, row) == echo::Status::Ok);
        if (t >= fault_at) {
            m.disturbances(dist);
            if (dist[0].active) {
                ++active;
                if (first < 0) first = t - fault_at;
            }
        }
    }
    CHECK(first >= 0 && first <= 5);
    CHECK(active >= 150);
}

void test_disturbance_steady_collinear_controls() {
    echo::coupled::CoupledForecaster<kCfg16> m(
        g_hot16, g_rings16, echo::RamHistoryStore<kCfg16>(g_hist16), &g_scratch
    );
    m.init();
    for (std::size_t i = 0; i < 5u; ++i) {
        CHECK(m.register_channel(i, echo::ChannelKind::Real, echo::ChannelRole::State) == echo::Status::Ok);
    }
    CHECK(m.register_channel(5u, echo::ChannelKind::Real, echo::ChannelRole::Exogenous) == echo::Status::Ok);
    for (std::size_t c = 0; c < 6u; ++c) {
        CHECK(m.register_channel(6u + c, echo::ChannelKind::Binary, echo::ChannelRole::Control) == echo::Status::Ok);
    }
    CHECK(m.register_channel(12u, echo::ChannelKind::Binary, echo::ChannelRole::Control) == echo::Status::Ok);

    std::array<double, 5> states{62.0, 62.5, 63.0, 63.5, 64.0};
    auto step = [&](std::int64_t t, double drift0, double c_spare) {
        const double ambient = 45.0 + 8.0 * std::sin(2.0 * echo::kPi * static_cast<double>(t) / 180.0);
        for (std::size_t i = 0; i < 5u; ++i) {
            states[i] += 0.10 + 0.006 * (ambient - states[i]);
        }
        states[0] += drift0;
        std::array<double, 16> row{};
        row.fill(echo::numeric::kNan);
        for (std::size_t i = 0; i < 5u; ++i) row[i] = states[i];
        row[5] = ambient;
        for (std::size_t c = 0; c < 6u; ++c) row[6u + c] = 1.0;
        row[12] = c_spare;
        CHECK(m.observe(t, row) == echo::Status::Ok);
    };

    std::int64_t t = 0;
    for (; t < 1000; ++t) step(t, 0.0, 0.0);

    std::array<echo::DisturbanceEstimate, 16> dist{};
    m.disturbances(dist);
    for (std::size_t i = 0; i < 5u; ++i) {
        CHECK(dist[i].valid && !dist[i].active && dist[i].probability < 0.20);
    }

    // Localized sustained drift on s0 under 6 steady collinear 1.0 controls
    std::remove_cvref_t<decltype(m.hot().fus.rate_weights[0])> frozen_rw{};
    bool has_frozen = false;
    int detected_in = -1;
    for (int k = 0; k < 40; ++k, ++t) {
        step(t, -0.18, 0.0);
        m.disturbances(dist);
        if (detected_in < 0 && dist[0].active) detected_in = k + 1;
        if (k == 15 && dist[0].probability >= 0.85) {
            frozen_rw = m.hot().fus.rate_weights[0];
            has_frozen = true;
        }
    }
    CHECK(detected_in > 0 && detected_in <= 10);
    CHECK(dist[0].active && dist[0].probability >= 0.85 && dist[0].drift < -0.08);
    CHECK(has_frozen);
    if (has_frozen) {
        for (std::size_t k = 0; k < frozen_rw.size(); ++k) {
            CHECK_NEAR(m.hot().fus.rate_weights[0][k], frozen_rw[k], 0.0);
        }
    }

    // Smooth recovery after disturbance ends
    for (int k = 0; k < 35; ++k, ++t) step(t, 0.0, 0.0);
    m.disturbances(dist);
    CHECK(!dist[0].active && dist[0].probability < 0.15);

    // Novel 0 -> 1 control jump on c_spare: no false alarm and RLS learns effect
    for (int k = 0; k < 30; ++k, ++t) {
        step(t, 0.12, 1.0);
        m.disturbances(dist);
        CHECK(!dist[0].active);
    }
    const double w_spare = m.hot().fus.rate_weights[0][1u + 12u] +
                           m.hot().fus.rate_weights[0][1u + 16u + 12u];
    CHECK(w_spare > 0.015);
}

void test_disturbance_27ch_cycling_controls_post_cycle() {
    echo::coupled::CoupledForecaster<kCfg32> m(
        g_hot32, g_rings32, echo::RamHistoryStore<kCfg32>(g_hist32), &g_scratch
    );
    m.init();
    // 27 active channels: 5 states + 2 exogenous + 8 binary controls + 7 continuous controls + 5 sinks
    for (std::size_t i = 0; i < 5u; ++i) {
        CHECK(m.register_channel(i, echo::ChannelKind::Real, echo::ChannelRole::State) == echo::Status::Ok);
    }
    CHECK(m.register_channel(5u, echo::ChannelKind::Real, echo::ChannelRole::Exogenous) == echo::Status::Ok);
    CHECK(m.register_channel(6u, echo::ChannelKind::Real, echo::ChannelRole::Exogenous) == echo::Status::Ok);
    for (std::size_t i = 7u; i < 15u; ++i) {
        CHECK(m.register_channel(i, echo::ChannelKind::Binary, echo::ChannelRole::Control) == echo::Status::Ok);
    }
    for (std::size_t i = 15u; i < 22u; ++i) {
        CHECK(m.register_channel(i, echo::ChannelKind::Real, echo::ChannelRole::Control) == echo::Status::Ok);
    }
    for (std::size_t i = 22u; i < 27u; ++i) {
        CHECK(m.register_channel(i, echo::ChannelKind::Real, echo::ChannelRole::Sink) == echo::Status::Ok);
    }

    std::array<double, 5> states{66.0, 66.2, 66.4, 66.6, 66.8};
    std::uint64_t rng_state = 272727ull;
    auto next_noise = [&]() noexcept -> double {
        // Simple deterministic zero-mean triangular noise in ~[-0.012, +0.012]
        rng_state = rng_state * 6364136223846793005ull + 1442695040888963407ull;
        const double u1 = static_cast<double>((rng_state >> 33) & 0x7FFFFFFFull) / 2147483648.0;
        rng_state = rng_state * 6364136223846793005ull + 1442695040888963407ull;
        const double u2 = static_cast<double>((rng_state >> 33) & 0x7FFFFFFFull) / 2147483648.0;
        return 0.012 * (u1 - u2);
    };

    auto step = [&](std::int64_t t, int h1, int h2, int chi, const std::array<int, 5>& open_m, double drift0) {
        const double omega = 35.0 + 4.0 * std::sin(2.0 * echo::kPi * static_cast<double>(t) / 240.0);
        const double drive = std::max(0.0, std::sin(2.0 * echo::kPi * static_cast<double>(t) / 360.0));
        int n_open = 0;
        for (int v : open_m) n_open += v;
        const double duct_open = chi ? (static_cast<double>(n_open) / 5.0) : 0.0;
        const double iota = 65.0 * static_cast<double>(h1) + 35.0 * static_cast<double>(h2);
        for (std::size_t i = 0; i < 5u; ++i) {
            const double af_i = (chi && n_open > 0) ? (static_cast<double>(open_m[i]) / static_cast<double>(n_open)) : 0.0;
            const double q_plant = (0.14 * static_cast<double>(h1) + 0.06 * static_cast<double>(h2)) * af_i;
            states[i] += 0.004 * (omega - states[i]) + 0.005 * drive + q_plant + (i == 0u ? drift0 : 0.0) + next_noise();
        }
        std::array<double, 32> row{};
        row.fill(echo::numeric::kNan);
        for (std::size_t i = 0; i < 5u; ++i) row[i] = states[i];
        row[5] = omega;
        row[6] = drive;
        row[7] = static_cast<double>(h1);
        row[8] = static_cast<double>(h2);
        row[9] = static_cast<double>(chi);
        for (std::size_t i = 0; i < 5u; ++i) row[10u + i] = static_cast<double>(open_m[i]);
        row[15] = duct_open;
        for (std::size_t i = 0; i < 5u; ++i) {
            row[16u + i] = (chi && n_open > 0) ? (static_cast<double>(open_m[i]) / static_cast<double>(n_open)) : 0.0;
        }
        row[21] = iota;
        for (std::size_t i = 0; i < 5u; ++i) row[22u + i] = 66.0;
        CHECK(m.observe(t, row) == echo::Status::Ok);
    };

    const std::array<int, 5> all_open{1, 1, 1, 1, 1};
    std::int64_t t = 0;
    for (; t < 610; ++t) {
        const int on = (t % 20 < 10) ? 1 : 0;
        const int cyc = static_cast<int>(t / 20);
        const int h2_on = (on && (cyc % 3 == 0)) ? 1 : 0;
        std::array<int, 5> open_m = all_open;
        if (on) {
            for (std::size_t i = 0; i < 5u; ++i) {
                open_m[i] = (((static_cast<int>(i) + cyc) % 2 == 0) || i == 0u) ? 1 : 0;
            }
        }
        step(t, on, h2_on, on, open_m, 0.0);
    }
    // Control cycle just ended -> residual blag/dz active
    step(t++, 0, 0, 0, all_open, 0.0);

    std::array<echo::DisturbanceEstimate, 32> dist{};
    m.disturbances(dist);
    CHECK(dist[0].valid && !dist[0].active);
    const double base_scale = dist[0].innovation_scale;
    CHECK(base_scale > 0.003);

    const double drift = -10.0 * base_scale;
    int detected_in = -1;
    std::remove_cvref_t<decltype(m.hot().fus.rate_weights[0])> frozen_rw{};
    bool has_frozen = false;
    for (int k = 0; k < 30; ++k, ++t) {
        step(t, 0, 0, 0, all_open, drift);
        m.disturbances(dist);
        if (detected_in < 0 && dist[0].active) detected_in = k + 1;
        if (k == 10 && dist[0].probability >= 0.85) {
            frozen_rw = m.hot().fus.rate_weights[0];
            has_frozen = true;
        }
    }
    CHECK(detected_in > 0 && detected_in <= 5);
    CHECK(dist[0].active && dist[0].probability >= 0.85);
    CHECK_NEAR(echo::fusion::disturbance_learning_weight(dist[0].probability), 0.0, 0.0);
    CHECK(has_frozen);
    if (has_frozen) {
        for (std::size_t k = 0; k < frozen_rw.size(); ++k) {
            CHECK_NEAR(m.hot().fus.rate_weights[0][k], frozen_rw[k], 0.0);
        }
    }
    for (std::size_t i = 1u; i < 5u; ++i) {
        CHECK(dist[i].valid && !dist[i].active);
    }

    // Disturbance ends -> clears cleanly
    for (int k = 0; k < 30; ++k, ++t) {
        step(t, 0, 0, 0, all_open, 0.0);
    }
    m.disturbances(dist);
    CHECK(!dist[0].active && dist[0].probability < 0.15);
}

void test_zero_initialized_exogenous_dynamic_range_scaling() {
    echo::coupled::CoupledForecaster<kCfg16> m(
        g_hot16, g_rings16, echo::RamHistoryStore<kCfg16>(g_hist16), &g_scratch
    );
    m.init();
    CHECK(m.register_channel(0u, echo::ChannelKind::Real, echo::ChannelRole::State) == echo::Status::Ok);
    CHECK(m.register_channel(1u, echo::ChannelKind::Binary, echo::ChannelRole::Control) == echo::Status::Ok);
    CHECK(m.register_channel(2u, echo::ChannelKind::Real, echo::ChannelRole::Exogenous) == echo::Status::Ok);
    CHECK(m.register_channel(3u, echo::ChannelKind::Real, echo::ChannelRole::Exogenous) == echo::Status::Ok);
    CHECK(m.register_channel(4u, echo::ChannelKind::Real, echo::ChannelRole::Exogenous) == echo::Status::Ok);

    double y = 0.35;
    for (std::int64_t t = 0; t < 960; ++t) {
        const int duty = (t >= 460 && t <= 580) ? 16 : 10;
        const int u = (t % 20 < duty) ? 1 : 0;
        y += 0.45 * ((u ? 0.35 : 0.0) - y);
        double phase = 0.0;
        if (t >= 300 && t <= 660) {
            phase = std::max(0.0, std::sin(echo::kPi * static_cast<double>(t - 300) / 360.0));
        }
        std::array<double, 16> row{};
        row.fill(echo::numeric::kNan);
        row[0] = y;
        row[1] = static_cast<double>(u);
        row[2] = 200.0 * phase;
        row[3] = 180.0 * phase;
        row[4] = 2.0 * phase * phase;
        CHECK(m.observe(t, row) == echo::Status::Ok);
    }

    CHECK_NEAR(m.hot().ens.scale[2], 0.1, 1e-12);
    CHECK_NEAR(m.hot().ens.scale[4], 0.1, 1e-12);

    std::array<double, 480> exo_a_f{};
    std::array<double, 480> exo_c_f{};
    for (std::size_t s = 0; s < 480u; ++s) {
        const double p = std::max(0.0, std::sin(echo::kPi * static_cast<double>(s) / 480.0));
        exo_a_f[s] = 500.0 * p;
        exo_c_f[s] = 6.0 * p * p;
    }

    std::array<echo::fusion::ChannelHold, 16> h_ramp{};
    h_ramp[1] = echo::fusion::ChannelHold{.active = true, .scalar = 1.0};
    h_ramp[2] = echo::fusion::ChannelHold{.active = true, .trajectory = exo_a_f};
    h_ramp[3] = echo::fusion::ChannelHold{.active = true, .scalar = 0.0};
    h_ramp[4] = echo::fusion::ChannelHold{.active = true, .trajectory = exo_c_f};

    std::array<echo::fusion::ChannelHold, 16> h_zero{};
    h_zero[1] = echo::fusion::ChannelHold{.active = true, .scalar = 1.0};
    h_zero[2] = echo::fusion::ChannelHold{.active = true, .scalar = 0.0};
    h_zero[3] = echo::fusion::ChannelHold{.active = true, .scalar = 0.0};
    h_zero[4] = echo::fusion::ChannelHold{.active = true, .scalar = 0.0};

    echo::fusion::RolloutCursor<kCfg16> cur_ramp{};
    echo::fusion::RolloutCursor<kCfg16> cur_zero{};
    CHECK(m.make_rollout(h_ramp, cur_ramp) == echo::Status::Ok);
    CHECK(m.make_rollout(h_zero, cur_zero) == echo::Status::Ok);

    const std::array<double, 6> steps{10.0, 60.0, 120.0, 240.0, 360.0, 480.0};
    double max_dev = 0.0;
    for (const double s : steps) {
        std::array<double, 16> vr{};
        std::array<double, 16> vz{};
        CHECK(cur_ramp.eval(s, vr) == echo::Status::Ok);
        CHECK(cur_zero.eval(s, vz) == echo::Status::Ok);
        CHECK(vr[0] >= 0.25 && vr[0] <= 0.40);
        const double dev = std::fabs(vr[0] - vz[0]);
        if (dev > max_dev) max_dev = dev;
    }
    CHECK(max_dev < 0.05);
}

void test_fast_actuated_and_scale_invariant_absurd_cap() {
    echo::coupled::CoupledForecaster<kCfg16> m(
        g_hot16, g_rings16, echo::RamHistoryStore<kCfg16>(g_hist16), &g_scratch
    );
    m.init();
    CHECK(m.register_channel(0u, echo::ChannelKind::Real, echo::ChannelRole::State) == echo::Status::Ok);
    CHECK(m.register_channel(1u, echo::ChannelKind::Real, echo::ChannelRole::State) == echo::Status::Ok);
    CHECK(m.register_channel(2u, echo::ChannelKind::Real, echo::ChannelRole::State) == echo::Status::Ok);
    CHECK(m.register_channel(3u, echo::ChannelKind::Real, echo::ChannelRole::Exogenous) == echo::Status::Ok);
    CHECK(m.register_channel(4u, echo::ChannelKind::Binary, echo::ChannelRole::Control) == echo::Status::Ok);

    double slow = 68.0;
    double fast = 68.0;
    constexpr std::array<double, 12> kRamp = {0.5, 1.0, 2.0, 4.0, 8.0, 15.0, 25.0, 50.0, 100.0, 200.0, 400.0, 800.0};
    for (std::int64_t t = 0; t < 1100; ++t) {
        const double u = (t < 700 && (t % 80) < 16) ? 1.0 : 0.0;
        fast += 0.35 * ((u > 0.5 ? 116.0 : slow) - fast);
        slow += 0.015 * (fast - slow) + 0.003 * (65.0 - slow);
        const double small_v =
            (t >= 250 && t < 290)
                ? (80.0 + static_cast<double>(t % 10))
                : (0.45 + 0.30 * std::sin(2.0 * echo::kPi * static_cast<double>(t) / 30.0));
        double zero_v = 0.0;
        if (t >= 350) {
            const std::size_t idx = static_cast<std::size_t>((t - 350) / 6);
            zero_v = kRamp[idx < kRamp.size() ? idx : (kRamp.size() - 1u)];
        }
        std::array<double, 16> row{};
        row.fill(echo::numeric::kNan);
        row[0] = slow;
        row[1] = fast;
        row[2] = small_v;
        row[3] = zero_v;
        row[4] = u;
        CHECK(m.observe(t, row) == echo::Status::Ok);
    }

    // Scale-invariant absurd_cap kept small_sig unpoisoned and allowed zero_ramp to 800
    CHECK(m.hot().ens.high[2] < 1.0);
    CHECK(m.hot().fus.xhat[2] < 1.0);
    CHECK(m.hot().cpl.rejected_extreme[2] >= 40);
    CHECK_NEAR(m.hot().fus.xhat[3], 800.0, 1e-6);

    // Fast actuated channel stays responsive in rollout after 400-tick idle stretch
    std::array<echo::fusion::ChannelHold, 16> h_on{};
    h_on[4] = echo::fusion::ChannelHold{.active = true, .scalar = 1.0};
    std::array<echo::fusion::ChannelHold, 16> h_off{};
    h_off[4] = echo::fusion::ChannelHold{.active = true, .scalar = 0.0};
    echo::fusion::RolloutCursor<kCfg16> c_on{};
    echo::fusion::RolloutCursor<kCfg16> c_off{};
    CHECK(m.make_rollout(h_on, c_on) == echo::Status::Ok);
    CHECK(m.make_rollout(h_off, c_off) == echo::Status::Ok);
    std::array<double, 16> out_on{};
    std::array<double, 16> out_off{};
    CHECK(c_on.eval(20.0, out_on) == echo::Status::Ok);
    CHECK(c_off.eval(20.0, out_off) == echo::Status::Ok);
    CHECK(out_on[1] - out_off[1] > 20.0);
}

void test_actuated_channel_fixes_native() {
    echo::coupled::CoupledForecaster<kCfg16> m(
        g_hot16, g_rings16, echo::RamHistoryStore<kCfg16>(g_hist16), &g_scratch
    );
    m.init();
    CHECK(m.register_channel(0u, echo::ChannelKind::Real, echo::ChannelRole::State) == echo::Status::Ok);
    CHECK(m.register_channel(1u, echo::ChannelKind::Real, echo::ChannelRole::State) == echo::Status::Ok);
    CHECK(m.register_channel(2u, echo::ChannelKind::Real, echo::ChannelRole::State) == echo::Status::Ok);
    CHECK(m.register_channel(3u, echo::ChannelKind::Binary, echo::ChannelRole::Control) == echo::Status::Ok);
    CHECK(m.register_channel(4u, echo::ChannelKind::Binary, echo::ChannelRole::Control) == echo::Status::Ok);

    double fast = 68.0;
    double rw = 50.0;
    std::uint64_t rng = 987654321ull;
    auto next_step = [&]() noexcept -> double {
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        const double u1 = static_cast<double>((rng >> 33) & 0x7FFFFFFFull) / 2147483648.0;
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        const double u2 = static_cast<double>((rng >> 33) & 0x7FFFFFFFull) / 2147483648.0;
        return 0.6 * (u1 - u2);
    };

    for (std::int64_t t = 0; t < 800; ++t) {
        const double u1 = (t < 500 && (t % 60) < 15) ? 1.0 : 0.0;
        fast += 0.35 * ((u1 > 0.5 ? 116.0 : 68.0) - fast);
        const std::int64_t p = t % 20;
        double duty_sp = (p == 0 || p == 10) ? 0.425 : (p < 10 ? 0.85 : 0.0);
        if (t >= 200 && t < 210) {
            duty_sp = 75.0 + 25.0 * static_cast<double>(t - 200) / 9.0;
        }
        if (t < 500) rw += next_step();
        std::array<double, 16> row{};
        row.fill(echo::numeric::kNan);
        row[0] = fast;
        row[1] = duty_sp;
        row[2] = rw;
        row[3] = u1;
        row[4] = 0.0;
        CHECK(m.observe(t, row) == echo::Status::Ok);
    }

    // 1. Duty-cycled [0.0, 0.85] channel rejected 100% of 75..100 glitches
    CHECK(m.hot().ens.high[1] <= 0.85 + 1e-12);
    CHECK(m.hot().cpl.rejected_extreme[1] >= 10);

    // 2. Quiet-stretch uncoupled random walk stayed shrunk (ctrl_trust == 0)
    std::array<echo::fusion::ChannelHold, 16> h_on{};
    h_on[3] = echo::fusion::ChannelHold{.active = true, .scalar = 1.0};
    h_on[4] = echo::fusion::ChannelHold{.active = true, .scalar = 0.0};
    std::array<echo::fusion::ChannelHold, 16> h_off{};
    h_off[3] = echo::fusion::ChannelHold{.active = true, .scalar = 0.0};
    h_off[4] = echo::fusion::ChannelHold{.active = true, .scalar = 0.0};
    echo::fusion::RolloutCursor<kCfg16> c_on{};
    echo::fusion::RolloutCursor<kCfg16> c_off{};
    CHECK(m.make_rollout(h_on, c_on) == echo::Status::Ok);
    CHECK(m.make_rollout(h_off, c_off) == echo::Status::Ok);
    std::array<double, 16> out_on{};
    std::array<double, 16> out_off{};
    CHECK(c_on.eval(30.0, out_on) == echo::Status::Ok);
    CHECK(c_off.eval(30.0, out_off) == echo::Status::Ok);
    CHECK(std::fabs(out_on[2] - out_off[2]) < 1e-6);

    // 3. Novel control activation after 300 idle ticks stays below disturbance onset and learns u2
    std::array<echo::DisturbanceEstimate, 16> dist{};
    for (int k = 0; k < 15; ++k) {
        fast += 0.35 * (130.0 - fast);
        std::array<double, 16> row{};
        row.fill(echo::numeric::kNan);
        row[0] = fast;
        row[1] = 0.0;
        row[2] = rw;
        row[3] = 0.0;
        row[4] = 1.0;
        CHECK(m.observe(800 + k, row) == echo::Status::Ok);
        m.disturbances(dist);
        CHECK(dist[0].valid && dist[0].probability < 0.5);
    }
    const double w_u2 = m.hot().fus.rate_weights[0][1u + 4u] +
                        m.hot().fus.rate_weights[0][1u + 16u + 4u];
    CHECK(w_u2 > 0.35);

    // 4. Moderate 1-tick spike inside [low, high] during active ramp is clipped
    for (int k = 0; k < 120; ++k) {
        fast += 0.35 * (68.0 - fast);
        std::array<double, 16> row{};
        row.fill(echo::numeric::kNan);
        row[0] = fast;
        row[1] = 0.0;
        row[2] = rw;
        row[3] = 0.0;
        row[4] = 0.0;
        CHECK(m.observe(815 + k, row) == echo::Status::Ok);
    }
    fast += 0.35 * (116.0 - fast);
    {
        std::array<double, 16> row{};
        row.fill(echo::numeric::kNan);
        row[0] = fast;
        row[1] = 0.0;
        row[2] = rw;
        row[3] = 1.0;
        row[4] = 0.0;
        CHECK(m.observe(935, row) == echo::Status::Ok);
    }
    const std::int64_t clip_before = m.hot().cpl.clipped[0];
    {
        std::array<double, 16> row{};
        row.fill(echo::numeric::kNan);
        row[0] = 116.0;
        row[1] = 0.0;
        row[2] = rw;
        row[3] = 1.0;
        row[4] = 0.0;
        CHECK(m.observe(936, row) == echo::Status::Ok);
    }
    CHECK(m.hot().cpl.clipped[0] == clip_before + 1);
    CHECK(m.hot().fus.xhat[0] < 110.0);
}

void print_arena_sizes() {
    std::printf("\nArena sizeof table (bytes):\n");
    std::printf(
        "  d=4  (max_real=4): HotState=%zu, HorizonRings=%zu, HistoryRing=%zu, PeriodScratch=%zu, RolloutCursor=%zu\n",
        sizeof(echo::HotState<kCfg4>),
        sizeof(echo::HorizonRings<kCfg4>),
        sizeof(echo::HistoryRing<kCfg4>),
        sizeof(echo::PeriodScratch<>),
        sizeof(echo::fusion::RolloutCursor<kCfg4>)
    );
    std::printf(
        "  d=4  (static 2R+2B): HotState=%zu, HorizonRings=%zu, HistoryRing=%zu, RolloutCursor=%zu\n",
        sizeof(echo::HotState<kCfg4Static>),
        sizeof(echo::HorizonRings<kCfg4Static>),
        sizeof(echo::HistoryRing<kCfg4Static>),
        sizeof(echo::fusion::RolloutCursor<kCfg4Static>)
    );
    std::printf(
        "  d=8  (max_real=8): HotState=%zu, HorizonRings=%zu, HistoryRing=%zu, PeriodScratch=%zu, RolloutCursor=%zu\n",
        sizeof(echo::HotState<kCfg8>),
        sizeof(echo::HorizonRings<kCfg8>),
        sizeof(echo::HistoryRing<kCfg8>),
        sizeof(echo::PeriodScratch<>),
        sizeof(echo::fusion::RolloutCursor<kCfg8>)
    );
    std::printf(
        "  d=16 (max_real=16): HotState=%zu, HorizonRings=%zu, HistoryRing=%zu, PeriodScratch=%zu, RolloutCursor=%zu\n",
        sizeof(echo::HotState<kCfg16>),
        sizeof(echo::HorizonRings<kCfg16>),
        sizeof(echo::HistoryRing<kCfg16>),
        sizeof(echo::PeriodScratch<>),
        sizeof(echo::fusion::RolloutCursor<kCfg16>)
    );
}

} // namespace

// signed CUSUM onset assist, episode-end reset, post-gap ring re-anchoring, and the
// v4 checkpoint carrying the CUSUM state (v3 images are rejected: the payload is a raw image).
void test_cusum_reanchor_and_v4_checkpoint() {
    echo::coupled::CoupledForecaster<kCfg4> m(
        g_hot4, g_rings4, echo::RamHistoryStore<kCfg4>(g_hist4), &g_scratch
    );
    m.init();
    CHECK(m.register_channel(0, echo::ChannelKind::Real, echo::ChannelRole::State) == echo::Status::Ok);
    CHECK(m.register_channel(1, echo::ChannelKind::Binary, echo::ChannelRole::Control) == echo::Status::Ok);
    CHECK(m.register_channel(2, echo::ChannelKind::Real, echo::ChannelRole::Exogenous) == echo::Status::Ok);
    const std::uint8_t r0 = m.hot().ens.real_slot_map[0];

    double theta = 70.0;
    auto feed = [&](std::int64_t t, double drift) {
        const double kappa = static_cast<double>((t / 20) % 2);
        const double omega = 45.0 + 4.0 * std::sin(2.0 * echo::kPi * static_cast<double>(t) / 144.0);
        theta += 0.08 * kappa + 0.003 * (omega - theta) + drift + 0.002 * std::sin(0.7 * static_cast<double>(t));
        CHECK(m.observe(t, std::array<double, 4>{theta, kappa, omega, echo::numeric::kNan}) == echo::Status::Ok);
    };
    for (std::int64_t t = 0; t < 300; ++t) feed(t, 0.0);
    // Sustained drift: the CUSUM accumulates and the posterior turns on
    bool saw_alarm = false;
    for (std::int64_t t = 300; t < 340; ++t) {
        feed(t, -0.18);
        const double c = m.hot().fus.dist_cusum_neg[r0];
        CHECK(c >= 0.0 && c <= echo::fusion::kDistCusumCap);
        if (c >= echo::fusion::kDistCusumAlarm) saw_alarm = true;
    }
    CHECK(saw_alarm);
    CHECK(m.hot().fus.dist_prob[r0] >= 0.5);
    // Recovery: the episode ends, the CUSUM restarts, and the posterior clears
    for (std::int64_t t = 340; t < 400; ++t) feed(t, 0.0);
    CHECK(m.hot().fus.dist_prob[r0] < 0.15);
    CHECK(m.hot().fus.dist_cusum_neg[r0] < echo::fusion::kDistCusumAlarm);

    // v4 round-trip preserves the CUSUM state bit-for-bit
    BufferWriter writer{g_ckpt_buf.data(), g_ckpt_buf.size(), 0};
    CHECK(echo::checkpoint::serialize(m, writer) == echo::Status::Ok);
    echo::coupled::CoupledForecaster<kCfg4> m2(
        g_hot4_b, g_rings4_b, echo::RamHistoryStore<kCfg4>(g_hist4_b), &g_scratch
    );
    m2.init();
    BufferReader reader{g_ckpt_buf.data(), writer.pos, 0};
    CHECK(echo::checkpoint::deserialize(m2, reader) == echo::Status::Ok);
    CHECK_NEAR(m2.hot().fus.dist_cusum_pos[r0], m.hot().fus.dist_cusum_pos[r0], 0.0);
    CHECK_NEAR(m2.hot().fus.dist_cusum_neg[r0], m.hot().fus.dist_cusum_neg[r0], 0.0);
    CHECK_NEAR(m2.hot().fus.dist_bias[r0], m.hot().fus.dist_bias[r0], 0.0);
    // A v3 header is refused (pre-CUSUM raw image layout)
    std::uint32_t v3 = 3u;
    std::memcpy(g_ckpt_buf.data() + offsetof(echo::checkpoint::Header, format_version), &v3, sizeof(v3));
    BufferReader v3_reader{g_ckpt_buf.data(), writer.pos, 0};
    CHECK(echo::checkpoint::deserialize(m2, v3_reader) == echo::Status::UnsupportedVersion);
    // A CRC-consistent image with an invalid CUSUM statistic (negative, non-finite or above
    // the saturation cap) or a non-finite reference is rejected; the cap itself is accepted.
    constexpr double kInf = echo::numeric::kInf;
    constexpr double kCap = echo::fusion::kDistCusumCap;
    auto& fus_w = g_hot4.fus;
    struct BadCase {
        double* field;
        double value;
        echo::Status expect;
    };
    const BadCase cases[] = {
        {&fus_w.dist_cusum_pos[r0], -1.0, echo::Status::CorruptCheckpoint},
        {&fus_w.dist_cusum_pos[r0], echo::numeric::kNan, echo::Status::CorruptCheckpoint},
        {&fus_w.dist_cusum_pos[r0], kInf, echo::Status::CorruptCheckpoint},
        {&fus_w.dist_cusum_pos[r0], kCap + 1.0, echo::Status::CorruptCheckpoint},
        {&fus_w.dist_cusum_pos[r0], kCap, echo::Status::Ok},
        {&fus_w.dist_cusum_neg[r0], -0.5, echo::Status::CorruptCheckpoint},
        {&fus_w.dist_cusum_neg[r0], echo::numeric::kNan, echo::Status::CorruptCheckpoint},
        {&fus_w.dist_cusum_neg[r0], 1e6, echo::Status::CorruptCheckpoint},
        {&fus_w.dist_bias[r0], echo::numeric::kNan, echo::Status::CorruptCheckpoint},
        {&fus_w.dist_bias[r0], kInf, echo::Status::CorruptCheckpoint},
        {&fus_w.dist_bias[r0], -kInf, echo::Status::CorruptCheckpoint},
        {&fus_w.dist_bias[r0], -3.5, echo::Status::Ok},
    };
    for (const BadCase& c : cases) {
        const double saved = *c.field;
        *c.field = c.value;
        BufferWriter bad_writer{g_ckpt_buf.data(), g_ckpt_buf.size(), 0};
        CHECK(echo::checkpoint::serialize(m, bad_writer) == echo::Status::Ok);
        *c.field = saved;
        BufferReader bad_reader{g_ckpt_buf.data(), bad_writer.pos, 0};
        CHECK(echo::checkpoint::deserialize(m2, bad_reader) == c.expect);
    }

    // Build a non-zero CUSUM so the post-gap reset below is observable
    for (std::int64_t t = 400; t < 404; ++t) feed(t, -0.05);
    CHECK(m.hot().fus.dist_cusum_neg[r0] > 0.0);

    // Post-gap re-anchoring: stale extrapolated ring slots take the returning value
    const std::int64_t last_seen = m.hot().fus.last_time[0];
    for (std::int64_t t = 404; t < 1120; ++t) {
        CHECK(m.observe(t, std::array<double, 4>{
            echo::numeric::kNan, echo::numeric::kNan, echo::numeric::kNan, echo::numeric::kNan
        }) == echo::Status::Ok);
    }
    const double v_back = theta;
    CHECK(m.observe(1120, std::array<double, 4>{v_back, 0.0, 45.0, echo::numeric::kNan}) == echo::Status::Ok);
    int stale = 0;
    const auto& fus = m.hot().fus;
    for (std::size_t sl = 0; sl < fus.ring_stamps.size(); ++sl) {
        if (fus.ring_stamps[sl] > last_seen && fus.ring_stamps[sl] < 1120) {
            ++stale;
            CHECK_NEAR(fus.ring[sl][0], v_back, 0.0);
        }
    }
    CHECK(stale > 0);
    CHECK_NEAR(fus.dist_cusum_pos[r0], 0.0, 0.0);
    CHECK_NEAR(fus.dist_cusum_neg[r0], 0.0, 0.0);

    // Retiring a channel clears its CUSUM row, so a re-registered slot starts clean
    for (std::int64_t t = 1121; t < 1125; ++t) feed(t, -0.05);
    CHECK(m.hot().fus.dist_cusum_neg[r0] > 0.0);
    CHECK(m.hot().fus.dist_bias[r0] != 0.0);
    CHECK(m.retire(0) == echo::Status::Ok);
    CHECK(m.register_channel(0, echo::ChannelKind::Real, echo::ChannelRole::State) == echo::Status::Ok);
    const std::uint8_t r_new = m.hot().ens.real_slot_map[0];
    CHECK_NEAR(m.hot().fus.dist_cusum_pos[r_new], 0.0, 0.0);
    CHECK_NEAR(m.hot().fus.dist_cusum_neg[r_new], 0.0, 0.0);
    CHECK_NEAR(m.hot().fus.dist_bias[r_new], 0.0, 0.0);
}

void test_safe_hypot() {
    using echo::numeric::safe_hypot;
    // Plain sqrt(a*a + b*b) inside the safe range (ordinary numerics unchanged) ...
    for (const double a : {0.5, -3.0, 1e-100, 7e149}) {
        for (const double b : {0.0, 2.25, -1e100, 1e-120}) {
            CHECK(safe_hypot(a, b) == std::sqrt(a * a + b * b));
        }
    }
    // ... and no overflow / underflow outside it.
    CHECK_NEAR(safe_hypot(3e200, 4e200) / 5e200, 1.0, 1e-15);
    CHECK_NEAR(safe_hypot(3e-200, 4e-200) / 5e-200, 1.0, 1e-15);
    CHECK(safe_hypot(0.0, 0.0) == 0.0);
    CHECK(std::isinf(safe_hypot(echo::numeric::kInf, 1.0)));
    CHECK(std::isnan(safe_hypot(echo::numeric::kNan, 0.0)));
}

echo::observations::ObservationGuardState<kCfg4> g_guard4;
echo::observations::ObservationGuardState<kCfg4> g_guard4_b;

void test_wave2_frog_boiling_and_stuck_flatline() {
    echo::coupled::CoupledForecaster<kCfg4> f(
        g_hot4, g_rings4, echo::RamHistoryStore<kCfg4>(g_hist4)
    );
    f.init();
    CHECK(f.register_channel(0, echo::ChannelKind::Real, echo::ChannelRole::State) == echo::Status::Ok);
    CHECK(f.register_channel(1, echo::ChannelKind::Real, echo::ChannelRole::State) == echo::Status::Ok);
    CHECK(f.register_channel(2, echo::ChannelKind::Real, echo::ChannelRole::Exogenous) == echo::Status::Ok);
    CHECK(f.register_channel(3, echo::ChannelKind::Binary, echo::ChannelRole::Control) == echo::Status::Ok);

    double x = 20.0;
    double y = 20.0;
    for (std::int64_t t = 0; t < 1200; ++t) {
        const double u = ((t / 30) % 2 == 0) ? 1.0 : 0.0;
        const double e = 15.0 + 4.0 * std::sin(2.0 * 3.141592653589793 * static_cast<double>(t) / 240.0);
        const double noise = 0.004 * std::sin(static_cast<double>(t) * 1.7);
        y += 0.04 * (e - y) + 0.06 * u + noise;
        x += 0.04 * (y - x) + 0.01 * (e - x) - noise;
        CHECK(f.observe(t, std::array<double, 4>{x, y, e, u}) == echo::Status::Ok);
    }

    // Copy state into second zero-heap arena for independent branch testing
    g_hot4_b = g_hot4;
    g_rings4_b = g_rings4;
    g_hist4_b = g_hist4;

    // Branch 1: slow-drift frog-boiling test
    double xd = x;
    double yd = y;
    bool drift_detected = false;
    for (std::int64_t t = 1200; t < 1500; ++t) {
        const double u = ((t / 30) % 2 == 0) ? 1.0 : 0.0;
        const double e = 15.0 + 4.0 * std::sin(2.0 * 3.141592653589793 * static_cast<double>(t) / 240.0);
        const double noise = 0.004 * std::sin(static_cast<double>(t) * 1.7);
        yd += 0.04 * (e - yd) + 0.06 * u + noise;
        xd += 0.04 * (yd - xd) + 0.01 * (e - xd) + 0.08 - noise;
        CHECK(f.observe(t, std::array<double, 4>{xd, yd, e, u}) == echo::Status::Ok);
        std::array<echo::DisturbanceEstimate, 4> dists{};
        f.disturbances(dists);
        if (dists[0].valid && dists[0].active) {
            drift_detected = true;
            break;
        }
    }
    CHECK(drift_detected);

    // Branch 2: native stuck-flatline (observation_guard = nullptr) when peers move away
    echo::coupled::CoupledForecaster<kCfg4> ff(
        g_hot4_b, g_rings4_b, echo::RamHistoryStore<kCfg4>(g_hist4_b)
    );
    const double frozen_x = x;
    double yf = y;
    bool flat_detected = false;
    for (std::int64_t t = 1200; t < 1500; ++t) {
        const double e = 30.0 + 5.0 * std::sin(2.0 * 3.141592653589793 * static_cast<double>(t) / 240.0);
        yf += 0.05 * (e - yf) + 0.08;
        CHECK(ff.observe(t, std::array<double, 4>{frozen_x, yf, e, 1.0}) == echo::Status::Ok);
        std::array<echo::DisturbanceEstimate, 4> dists{};
        ff.disturbances(dists);
        if (dists[0].valid && dists[0].active) {
            flat_detected = true;
            break;
        }
    }
    CHECK(flat_detected);
}

void test_asinh_knee_linearize_and_glitch_immunity() {
    echo::coupled::CoupledForecaster<kCfg4> f(
        g_hot4, g_rings4, echo::RamHistoryStore<kCfg4>(g_hist4)
    );
    f.init();
    CHECK(f.register_channel(0, echo::ChannelKind::Real, echo::ChannelRole::State) == echo::Status::Ok);
    CHECK(f.register_channel(1, echo::ChannelKind::Real, echo::ChannelRole::Exogenous) == echo::Status::Ok);
    CHECK(f.register_channel(2, echo::ChannelKind::Real, echo::ChannelRole::Control) == echo::Status::Ok);
    CHECK(f.register_channel(3, echo::ChannelKind::Binary, echo::ChannelRole::Control) == echo::Status::Ok);

    double x = 20.0;
    for (std::int64_t t = 0; t < 500; ++t) {
        const double e = 10.0 + 2.0 * std::sin(static_cast<double>(t) / 30.0);
        const double u = ((t / 25) % 2 == 0) ? 1.0 : 0.0;
        const double b = ((t / 40) % 2 == 0) ? 1.0 : 0.0;
        x += 0.04 * (e - x) + 0.15 * u + 0.05 * b;
        CHECK(f.observe(t, std::array<double, 4>{x, e, u, b}) == echo::Status::Ok);
    }

    // Linearize at normal operating point AND at huge control excursion (engages asinh_knee)
    echo::fusion::LinearizedDynamics<kCfg4> lin_nom{};
    CHECK(f.linearize(lin_nom, true) == echo::Status::Ok);
    CHECK(lin_nom.n_states == 1u);
    CHECK(lin_nom.n_controls == 2u);
    CHECK(lin_nom.state_slots[0] == 0u);
    CHECK(lin_nom.control_slots[0] == 2u);
    CHECK(lin_nom.control_slots[1] == 3u);
    CHECK(echo::numeric::is_finite(lin_nom.A[0][0]));
    CHECK(echo::numeric::is_finite(lin_nom.B[0][0]));
    CHECK(echo::numeric::is_finite(lin_nom.B[0][1]));
    CHECK(echo::numeric::is_finite(lin_nom.c[0]));

    // Local linearization must agree with 1-step rollout at the operating point
    echo::fusion::RolloutCursor<kCfg4> cur{};
    CHECK(f.make_rollout(cur, true) == echo::Status::Ok);
    std::array<double, 4> x1{};
    CHECK(cur.eval(1.0, x1) == echo::Status::Ok);
    const double lin_x1 =
        lin_nom.A[0][0] * lin_nom.x0[0] +
        lin_nom.B[0][0] * lin_nom.u0[0] +
        lin_nom.B[0][1] * lin_nom.u0[1] +
        lin_nom.c[0];
    CHECK_NEAR(lin_x1, x1[0], 1e-9);

    std::array<echo::fusion::ChannelHold, 4> big_holds{};
    big_holds[2] = {.active = true, .scalar = 100.0};
    echo::fusion::LinearizedDynamics<kCfg4> lin_big{};
    CHECK(f.linearize(big_holds, lin_big, false) == echo::Status::Ok);
    CHECK(echo::numeric::is_finite(lin_big.A[0][0]));
    CHECK(echo::numeric::is_finite(lin_big.B[0][0]));
    CHECK(std::fabs(lin_big.B[0][0]) < std::fabs(lin_nom.B[0][0]));

    // Sustained 100x exogenous glitch does not explode predictions
    for (std::int64_t t = 500; t < 515; ++t) {
        x += 0.04 * (10.0 - x) + 0.15;
        CHECK(f.observe(t, std::array<double, 4>{x, 1000.0, 1.0, 1.0}) == echo::Status::Ok);
    }
    std::array<double, 4> pred{};
    CHECK(f.predict(20.0, pred) == echo::Status::Ok);
    CHECK(echo::numeric::is_finite(pred[0]));
}

void test_observation_guard_and_v5_checkpoint() {
    echo::coupled::CoupledForecaster<kCfg4> f(
        g_hot4, g_rings4, echo::RamHistoryStore<kCfg4>(g_hist4), nullptr, {}, &g_guard4
    );
    f.init();
    CHECK(f.observation_guard() == &g_guard4);
    CHECK(f.register_channel(0, echo::ChannelKind::Real, echo::ChannelRole::State) == echo::Status::Ok);
    CHECK(f.register_channel(1, echo::ChannelKind::Real, echo::ChannelRole::State) == echo::Status::Ok);
    CHECK(f.register_channel(2, echo::ChannelKind::Real, echo::ChannelRole::State) == echo::Status::Ok);

    auto sample = [](std::int64_t t) noexcept {
        const std::int64_t phase = (t / 4) % 40;
        const std::int64_t tri = (phase < 40 - phase) ? phase : (40 - phase);
        const double x = 10.0 + 0.5 * static_cast<double>(tri);
        return std::array<double, 4>{x, 3.0 * x, -2.0 + 0.75 * x, echo::numeric::kNan};
    };

    for (std::int64_t t = 0; t < 320; ++t) {
        CHECK(f.observe(t, sample(t)) == echo::Status::Ok);
    }

    // Freeze x on its quantized grid while peers y and z move -> flatline fault
    const double frozen_x = sample(319)[0];
    bool flagged_flat = false;
    for (std::int64_t t = 320; t < 440; ++t) {
        auto obs = sample(t);
        obs[0] = frozen_x;
        CHECK(f.observe(t, obs) == echo::Status::Ok);
        std::array<echo::observations::ObservationFault, 4> faults{};
        f.observation_faults(faults);
        if (faults[0] == echo::observations::ObservationFault::Flatline) {
            flagged_flat = true;
            break;
        }
    }
    CHECK(flagged_flat);

    // v5 checkpoint with ObservationGuard round-trips cleanly and preserves guard state
    BufferWriter writer{g_ckpt_buf.data(), g_ckpt_buf.size(), 0};
    CHECK(echo::checkpoint::serialize(f, writer) == echo::Status::Ok);

    echo::coupled::CoupledForecaster<kCfg4> f2(
        g_hot4_b, g_rings4_b, echo::RamHistoryStore<kCfg4>(g_hist4_b), nullptr, {}, &g_guard4_b
    );
    f2.init();
    BufferReader reader{g_ckpt_buf.data(), writer.pos, 0};
    CHECK(echo::checkpoint::deserialize(f2, reader) == echo::Status::Ok);
    std::array<echo::observations::ObservationFault, 4> faults2{};
    f2.observation_faults(faults2);
    CHECK(faults2[0] == echo::observations::ObservationFault::Flatline);

    // Guard-enabled checkpoint must reject restore into a guardless forecaster (ConfigMismatch)
    echo::coupled::CoupledForecaster<kCfg4> f_noguard(
        g_hot4_b, g_rings4_b, echo::RamHistoryStore<kCfg4>(g_hist4_b)
    );
    f_noguard.init();
    BufferReader reader2{g_ckpt_buf.data(), writer.pos, 0};
    CHECK(echo::checkpoint::deserialize(f_noguard, reader2) == echo::Status::ConfigMismatch);
}

void test_extreme_float64_overflow_safety() {
    echo::coupled::CoupledForecaster<kCfg4> f(
        g_hot4, g_rings4, echo::RamHistoryStore<kCfg4>(g_hist4)
    );
    f.init();
    CHECK(f.register_channel(0, echo::ChannelKind::Real, echo::ChannelRole::State) == echo::Status::Ok);
    CHECK(f.register_channel(1, echo::ChannelKind::Real, echo::ChannelRole::State) == echo::Status::Ok);
    CHECK(f.register_channel(2, echo::ChannelKind::Real, echo::ChannelRole::Exogenous) == echo::Status::Ok);
    CHECK(f.register_channel(3, echo::ChannelKind::Binary, echo::ChannelRole::Control) == echo::Status::Ok);

    const double base_hi = 1e300;
    const double base_lo = -1e300;
    for (std::int64_t t = 0; t < 160; ++t) {
        const double s = std::sin(static_cast<double>(t) / 15.0);
        const double u = ((t / 20) % 2 == 0) ? 1.0 : 0.0;
        const double x = base_hi * (1.0 + 0.01 * s);
        const double y = base_lo * (1.0 + 0.01 * std::cos(static_cast<double>(t) / 17.0));
        const double e = base_hi * (0.5 + 0.02 * s);
        CHECK(f.observe(t, std::array<double, 4>{x, y, e, u}) == echo::Status::Ok);
    }

    for (double dt : {0.0, 10.0, 30.0, 480.0, 1000.0}) {
        std::array<double, 4> pred{};
        CHECK(f.predict(dt, pred) == echo::Status::Ok);
        CHECK(echo::numeric::is_finite(pred[0]));
        CHECK(echo::numeric::is_finite(pred[1]));
        CHECK(echo::numeric::is_finite(pred[2]));
    }
    std::array<echo::ForecastError, 4> errs{};
    CHECK(f.error(20.0, errs) == echo::Status::Ok);
    CHECK(errs[0].valid && echo::numeric::is_finite(errs[0].uncertainty));
    CHECK(errs[0].has_residual && echo::numeric::is_finite(errs[0].residual) &&
          echo::numeric::is_finite(errs[0].z_score));

    echo::fusion::RolloutCursor<kCfg4> cur{};
    CHECK(f.make_rollout(cur, true) == echo::Status::Ok);
    std::array<double, 4> rvals{};
    CHECK(cur.eval(15.0, rvals) == echo::Status::Ok);
    CHECK(echo::numeric::is_finite(rvals[0]));
    CHECK(echo::numeric::is_finite(rvals[1]));

    echo::fusion::LinearizedDynamics<kCfg4> lin{};
    CHECK(f.linearize(lin, true) == echo::Status::Ok);
    CHECK(lin.n_states == 2u);
    CHECK(echo::numeric::is_finite(lin.A[0][0]));
    CHECK(echo::numeric::is_finite(lin.c[0]));
}

void test_directional_forgetting_and_set_inputs() {
    // 1. Directional forgetting: unexcited column stays pinned at its initial prior over 1000 ticks.
    echo::numeric::SymMatrix<4> P{};
    P.set_identity(1.0);
    std::array<double, 4> w{0.0, 0.0, 0.0, 0.0};
    for (int t = 0; t < 240; ++t) {
        const double u = (t % 2 == 0) ? 1.0 : 0.0;
        const std::array<double, 4> x{1.0, u, 0.0, 0.0};
        echo::numeric::rls_step<4>(w.data(), P, x.data(), 0.05 + 0.4 * u, 0.995, true, 20.0);
    }
    const double w1_trained = w[1];
    CHECK(P.get(1, 1) < 0.05);
    CHECK_NEAR(P.get(3, 3), 1.0, 1e-15);

    for (int t = 0; t < 1000; ++t) {
        const double u2 = (t % 4 < 2) ? 1.0 : 0.0;
        const std::array<double, 4> x{1.0, 0.0, u2, 0.0};
        echo::numeric::rls_step<4>(w.data(), P, x.data(), 0.05 - 0.2 * u2, 0.995, true, 20.0);
    }
    CHECK_NEAR(P.get(3, 3), 1.0, 1e-15);
    CHECK(P.get(1, 1) < 0.06);
    CHECK_NEAR(w[1], w1_trained, 0.05 * std::fabs(w1_trained));

    // 2. Per-target set_inputs blocks collinear control on target 0 (exact 0.0 rollout change)
    //    and survives checkpoint serialization.
    static echo::HotState<kCfg8> s_hot8;
    static echo::HorizonRings<kCfg8> s_rings8;
    static echo::HistoryRing<kCfg8> s_hist8;
    echo::coupled::CoupledForecaster<kCfg8> f(
        s_hot8, s_rings8, echo::RamHistoryStore<kCfg8>(s_hist8), &g_scratch
    );
    f.init();
    // 0: y0 (state), 1: y1 (state), 2: u_shared (bin ctrl), 3: u0 (bin ctrl), 4: u1 (bin ctrl)
    CHECK(f.register_channel(0, echo::ChannelKind::Real, echo::ChannelRole::State) == echo::Status::Ok);
    CHECK(f.register_channel(1, echo::ChannelKind::Real, echo::ChannelRole::State) == echo::Status::Ok);
    CHECK(f.register_channel(2, echo::ChannelKind::Binary, echo::ChannelRole::Control) == echo::Status::Ok);
    CHECK(f.register_channel(3, echo::ChannelKind::Binary, echo::ChannelRole::Control) == echo::Status::Ok);
    CHECK(f.register_channel(4, echo::ChannelKind::Binary, echo::ChannelRole::Control) == echo::Status::Ok);
    CHECK(f.set_inputs(0, (1ull << 1) | (1ull << 3)) == echo::Status::Ok);
    CHECK(f.set_inputs(1, (1ull << 4)) == echo::Status::Ok);
    CHECK(f.set_inputs(7, 0ull) == echo::Status::SlotNotRegistered);
    CHECK(f.set_inputs(99, 0ull) == echo::Status::InvalidSlot);

    double y0 = 20.0;
    double y1 = 22.0;
    for (std::int64_t t = 0; t < 300; ++t) {
        const double u0 = (t % 30 < 12) ? 1.0 : 0.0;
        const double u1 = ((t + 10) % 28 < 10) ? 1.0 : 0.0;
        y0 += 0.25 * u0 + 0.02 * (y1 - y0) - 0.05 * (y0 - 20.0);
        y1 += 0.20 * u1 - 0.05 * (y1 - 22.0);
        std::array<double, 8> obs{};
        obs.fill(echo::numeric::kNan);
        obs[0] = y0;
        obs[1] = y1;
        obs[2] = u0; // collinear with u0
        obs[3] = u0;
        obs[4] = u1;
        CHECK(f.observe(t, obs) == echo::Status::Ok);
    }

    auto eval_y0 = [&](double u_shared, double u0, double u1) {
        std::array<echo::fusion::ChannelHold, 8> holds{};
        holds[1] = {.active = true, .scalar = y1};
        holds[2] = {.active = true, .scalar = u_shared};
        holds[3] = {.active = true, .scalar = u0};
        holds[4] = {.active = true, .scalar = u1};
        echo::fusion::RolloutCursor<kCfg8> cur{};
        CHECK(f.make_rollout(holds, cur, false) == echo::Status::Ok);
        std::array<double, 8> out{};
        CHECK(cur.eval(30.0, out) == echo::Status::Ok);
        return out[0];
    };
    const double base_v = eval_y0(0.0, 0.0, 0.0);
    const double shared_v = eval_y0(1.0, 0.0, 0.0);
    const double u1_v = eval_y0(0.0, 0.0, 1.0);
    const double u0_v = eval_y0(0.0, 1.0, 0.0);
    CHECK(shared_v - base_v == 0.0);
    CHECK(u1_v - base_v == 0.0);
    CHECK(u0_v - base_v > 0.5);

    // Checkpoint round-trip preserves input restrictions
    BufferWriter bw{g_ckpt_buf.data(), g_ckpt_buf.size()};
    CHECK(echo::checkpoint::serialize(f, bw) == echo::Status::Ok);
    f.init();
    BufferReader br{g_ckpt_buf.data(), bw.pos};
    CHECK(echo::checkpoint::deserialize(f, br) == echo::Status::Ok);
    CHECK(eval_y0(1.0, 0.0, 0.0) - eval_y0(0.0, 0.0, 0.0) == 0.0);
    CHECK(eval_y0(0.0, 1.0, 0.0) == u0_v);
}

int main() {
    test_sym_matrix_and_rls();
    test_safe_hypot();
    test_fft_and_detect_period();
    test_static_schema_and_fram_store();
    test_runtime_schema_retire_and_checkpoint();
    test_anytime_rollout_cursor_and_skill();
    test_custom_short_horizons();
    test_capacity_64_masks();
    test_causal_roles_isolation_and_real_control();
    test_rollout_clone_fork_batch_and_epistemic();
    test_disturbance_inference_and_learning_gating();
    test_disturbance_steady_collinear_controls();
    test_disturbance_27ch_cycling_controls_post_cycle();
    test_zero_initialized_exogenous_dynamic_range_scaling();
    test_fast_actuated_and_scale_invariant_absurd_cap();
    test_actuated_channel_fixes_native();
    test_cusum_reanchor_and_v4_checkpoint();
    test_active_ctrl_novelty_excess();
    test_novel_control_regime_change_keeps_learning();
    test_parked_control_fault_detected();
    test_wave2_frog_boiling_and_stuck_flatline();
    test_asinh_knee_linearize_and_glitch_immunity();
    test_observation_guard_and_v5_checkpoint();
    test_extreme_float64_overflow_safety();
    test_directional_forgetting_and_set_inputs();
    print_arena_sizes();

    if (g_failures == 0) {
        std::printf("\nALL NATIVE C++20 TESTS PASSED.\n");
        return 0;
    }
    std::fprintf(stderr, "\n%d FAILURE(S).\n", g_failures);
    return 1;
}
