// Bare-metal Cortex-M compilation and section-size verification unit.
// Compiles with:
//   arm-none-eabi-g++ -std=c++20 -O2 -fno-exceptions -fno-rtti -ffp-contract=off
//     -Wall -Wextra -Werror -c -Icpp/include -DECHO_MCU_D=4 cpp/tests/mcu_compile_check.cpp
//
// Demonstrates zero-heap, zero-RTTI, zero-exceptions user arena placement (SRAM + PSRAM/SDRAM).

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

#include "echo/echo.hpp"

#ifndef ECHO_MCU_D
#define ECHO_MCU_D 4
#endif

namespace {

inline constexpr echo::Config<6> kMcuCfg{
    .capacity = static_cast<std::size_t>(ECHO_MCU_D),
    .max_real = static_cast<std::size_t>(ECHO_MCU_D),
};

// User-controlled arena placement (all zero-initialized in .bss, zero .data flash cost)
alignas(8) echo::HotState<kMcuCfg> g_hot;
alignas(8) echo::HorizonRings<kMcuCfg> g_rings;
alignas(8) echo::HistoryRing<kMcuCfg> g_history;
alignas(8) echo::PeriodScratch<> g_scratch;

struct NullWriter {
    std::size_t bytes = 0;
    bool write(std::span<const std::byte> data) noexcept {
        bytes += data.size();
        return true;
    }
};

struct NullReader {
    bool rewind() noexcept { return true; }
    bool read(std::span<std::byte> data) noexcept {
        for (auto& b : data) b = std::byte{0};
        return true;
    }
};

} // namespace

// Exported C-callable MCU entry points so the compiler retains the full code paths in .text
extern "C" {

static auto make_forecaster() noexcept {
    return echo::coupled::CoupledForecaster<kMcuCfg>(
        g_hot, g_rings, echo::RamHistoryStore<kMcuCfg>(g_history), &g_scratch
    );
}

void echo_mcu_init() noexcept {
    auto f = make_forecaster();
    f.init();
    (void)f.register_channel(0, echo::ChannelKind::Real, echo::ChannelRole::State);
    if constexpr (kMcuCfg.capacity >= 2) {
        (void)f.register_channel(1, echo::ChannelKind::Binary, echo::ChannelRole::Control);
    }
    if constexpr (kMcuCfg.capacity >= 3) {
        (void)f.register_channel(2, echo::ChannelKind::Real, echo::ChannelRole::Exogenous);
    }
    if constexpr (kMcuCfg.capacity >= 4) {
        (void)f.register_channel(3, echo::ChannelKind::Real, echo::ChannelRole::Sink);
    }
}

int echo_mcu_tick(std::int64_t ts, const double* in_obs, double* out_pred40) noexcept {
    auto f = make_forecaster();
    std::array<double, kMcuCfg.capacity> obs{};
    for (std::size_t j = 0; j < kMcuCfg.capacity; ++j) obs[j] = in_obs[j];
    const auto st = f.observe(ts, obs);
    if (st != echo::Status::Ok) return static_cast<int>(st);
    std::array<double, kMcuCfg.capacity> pred{};
    (void)f.predict(40.0, pred, echo::CoupledArm::Coupled);
    for (std::size_t j = 0; j < kMcuCfg.capacity; ++j) out_pred40[j] = pred[j];
    return 0;
}

int echo_mcu_tick_learn(
    std::int64_t ts,
    const double* in_obs,
    const double* in_lw
) noexcept {
    auto f = make_forecaster();
    std::array<double, kMcuCfg.capacity> obs{};
    std::array<double, kMcuCfg.capacity> lw{};
    for (std::size_t j = 0; j < kMcuCfg.capacity; ++j) {
        obs[j] = in_obs[j];
        lw[j] = in_lw[j];
    }
    return static_cast<int>(f.observe(ts, obs, nullptr, lw));
}

int echo_mcu_query_error_and_rollout(double* out_unc, double* out_time) noexcept {
    auto f = make_forecaster();
    std::array<echo::ForecastError, kMcuCfg.capacity> errs{};
    (void)f.error(1000.0, errs, echo::CoupledArm::Coupled);
    *out_unc = errs[0].uncertainty;

    std::array<echo::DisturbanceEstimate, kMcuCfg.capacity> dists{};
    f.disturbances(dists);

    std::array<double, kMcuCfg.capacity> pred_far{};
    (void)f.predict(1000.0, pred_far, echo::CoupledArm::Coupled);

    std::array<double, kMcuCfg.capacity> sk{};
    (void)f.skill(40.0, sk, echo::CoupledArm::Coupled);
    std::array<double, kMcuCfg.capacity> eh{};
    (void)f.effective_horizon(eh, 0.1, echo::CoupledArm::Coupled);

    std::array<echo::fusion::ChannelHold, kMcuCfg.capacity> holds{};
    if constexpr (kMcuCfg.capacity >= 2) {
        holds[1] = {.active = true, .scalar = 1.0};
    }
    echo::fusion::LinearizedDynamics<kMcuCfg> lin{};
    const auto lin_st = f.linearize(holds, lin, true);
    const double lin_acc = (lin_st == echo::Status::Ok && lin.n_states > 0u) ? lin.c[0] : 0.0;

    echo::fusion::RolloutCursor<kMcuCfg> cursor{};
    if (f.make_rollout(holds, cursor, true) == echo::Status::Ok) {
        auto cloned = cursor.clone();
        std::array<double, kMcuCfg.capacity> at1000{};
        (void)cloned.eval(1000.0, at1000);
        std::array<double, kMcuCfg.capacity> unc60{};
        (void)cloned.uncertainty(60.0, unc60, true);
        std::array<double, kMcuCfg.capacity> epi60{};
        (void)cloned.epistemic_uncertainty(60.0, epi60);

        constexpr std::size_t K = 2u;
        constexpr std::size_t STEPS = 4u;
        std::array<std::uint8_t, kMcuCfg.capacity> bmask{};
        if constexpr (kMcuCfg.capacity >= 2) bmask[1] = 1u;
        std::array<double, K * STEPS * kMcuCfg.capacity> btrajs{};
        std::array<double, K * (STEPS + 1u) * kMcuCfg.capacity> bxhat{};
        std::array<double, K * (STEPS + 1u) * kMcuCfg.capacity> bepi{};
        (void)echo::fusion::rollout_batch(cursor, K, bmask, btrajs, STEPS, bxhat, bepi);

        double mins = 0.0;
        (void)cursor.time_to(0, 72.0, mins, echo::Direction::Above);
        *out_time = mins + (at1000[0] * 0.0) + (unc60[0] * 0.0) + (epi60[0] * 0.0) +
                    (bxhat[0] * 0.0) + (bepi[0] * 0.0) + (dists[0].probability * 0.0) +
                    (sk[0] * 0.0) + (eh[0] * 0.0) + (pred_far[0] * 0.0) + (lin_acc * 0.0);
    } else {
        *out_time = lin_acc * 0.0;
    }

    NullWriter w{};
    (void)echo::checkpoint::serialize(f, w);
    NullReader r{};
    (void)echo::checkpoint::deserialize(f, r);
    return static_cast<int>(w.bytes & 0x7FFFFFFFu);
}

std::size_t echo_mcu_sizeof_hot() noexcept { return sizeof(echo::HotState<kMcuCfg>); }
std::size_t echo_mcu_sizeof_rings() noexcept { return sizeof(echo::HorizonRings<kMcuCfg>); }
std::size_t echo_mcu_sizeof_history() noexcept { return sizeof(echo::HistoryRing<kMcuCfg>); }
std::size_t echo_mcu_sizeof_scratch() noexcept { return sizeof(echo::PeriodScratch<>); }
std::size_t echo_mcu_sizeof_rollout_cursor() noexcept {
    return sizeof(echo::fusion::RolloutCursor<kMcuCfg>);
}

} // extern "C"
