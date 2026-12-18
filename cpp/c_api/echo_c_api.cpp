// Host-only C ABI shim exposing C++20 ECHO forecasters to Python ctypes parity tests.
// Compiles cleanly with -std=c++20 -fno-exceptions -fno-rtti -ffp-contract=off -Wall -Wextra -Werror.

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>

#include "echo/owning.hpp"

#if defined(_WIN32)
#define ECHO_API __declspec(dllexport)
#else
#define ECHO_API __attribute__((visibility("default")))
#endif

namespace {

inline constexpr echo::Config<6> kEnsCfg6{.capacity = 6, .max_real = 6, .ensemble_gate = true};
inline constexpr echo::Config<6> kCplCfg4{.capacity = 4, .max_real = 4};
inline constexpr echo::Config<6> kCplCfg6{.capacity = 6, .max_real = 6};
inline constexpr echo::Config<6> kCplCfg8{.capacity = 8, .max_real = 8};
inline constexpr echo::Config<6> kCplCfg16{.capacity = 16, .max_real = 16};
inline constexpr echo::Config<6> kCplCfg32{.capacity = 32, .max_real = 32};

struct CplHandle {
    int capacity = 0;
    std::unique_ptr<echo::OwningCoupledForecaster<kCplCfg4>> m4;
    std::unique_ptr<echo::OwningCoupledForecaster<kCplCfg6>> m6;
    std::unique_ptr<echo::OwningCoupledForecaster<kCplCfg8>> m8;
    std::unique_ptr<echo::OwningCoupledForecaster<kCplCfg16>> m16;
    std::unique_ptr<echo::OwningCoupledForecaster<kCplCfg32>> m32;
};

struct RolloutHandle {
    int capacity = 0;
    std::size_t traj_size = 0;
    std::unique_ptr<double[]> traj_storage;
    std::unique_ptr<echo::fusion::RolloutCursor<kCplCfg4>> r4;
    std::unique_ptr<echo::fusion::RolloutCursor<kCplCfg6>> r6;
    std::unique_ptr<echo::fusion::RolloutCursor<kCplCfg8>> r8;
    std::unique_ptr<echo::fusion::RolloutCursor<kCplCfg16>> r16;
    std::unique_ptr<echo::fusion::RolloutCursor<kCplCfg32>> r32;
};

template <typename Fn>
auto dispatch_rollout(RolloutHandle* rh, Fn&& fn) noexcept {
    switch (rh->capacity) {
        case 4:  return fn(*rh->r4);
        case 6:  return fn(*rh->r6);
        case 8:  return fn(*rh->r8);
        case 16: return fn(*rh->r16);
        case 32: return fn(*rh->r32);
        default: return fn(*rh->r4);
    }
}

template <typename Fn>
auto dispatch_cpl(CplHandle* h, Fn&& fn) noexcept {
    switch (h->capacity) {
        case 4:  return fn(h->m4->forecaster());
        case 6:  return fn(h->m6->forecaster());
        case 8:  return fn(h->m8->forecaster());
        case 16: return fn(h->m16->forecaster());
        case 32: return fn(h->m32->forecaster());
        default: return fn(h->m4->forecaster());
    }
}

struct CountingWriter {
    std::size_t total = 0;
    bool write(std::span<const std::byte> data) noexcept {
        total += data.size();
        return true;
    }
};

struct RawBufWriter {
    std::byte* ptr;
    std::size_t cap;
    std::size_t pos = 0;
    bool write(std::span<const std::byte> data) noexcept {
        if (pos + data.size() > cap) return false;
        std::memcpy(ptr + pos, data.data(), data.size());
        pos += data.size();
        return true;
    }
};

struct RawBufReader {
    const std::byte* ptr;
    std::size_t len;
    std::size_t pos = 0;
    bool read(std::span<std::byte> data) noexcept {
        if (pos + data.size() > len) return false;
        std::memcpy(data.data(), ptr + pos, data.size());
        pos += data.size();
        return true;
    }
    bool rewind() noexcept {
        pos = 0;
        return true;
    }
};

} // namespace

extern "C" {

// ---- Standalone Ensemble (capacity = 6) ------------------------------------

ECHO_API void* echo_ens_create(int capacity) noexcept {
    if (capacity != 6) return nullptr;
    return echo::OwningEnsembleForecaster<kEnsCfg6>::create(true).release();
}

ECHO_API void echo_ens_destroy(void* ptr) noexcept {
    delete static_cast<echo::OwningEnsembleForecaster<kEnsCfg6>*>(ptr);
}

ECHO_API int echo_ens_register(void* ptr, int slot, int is_binary) noexcept {
    auto* m = static_cast<echo::OwningEnsembleForecaster<kEnsCfg6>*>(ptr);
    return static_cast<int>(m->forecaster().register_channel(
        static_cast<std::size_t>(slot),
        is_binary ? echo::ChannelKind::Binary : echo::ChannelKind::Real
    ));
}

ECHO_API int echo_ens_register_role(void* ptr, int slot, int is_binary, int role) noexcept {
    if (role < 0 || role > 3) return static_cast<int>(echo::Status::InvalidArgument);
    auto* m = static_cast<echo::OwningEnsembleForecaster<kEnsCfg6>*>(ptr);
    return static_cast<int>(m->forecaster().register_channel(
        static_cast<std::size_t>(slot),
        is_binary ? echo::ChannelKind::Binary : echo::ChannelKind::Real,
        static_cast<echo::ChannelRole>(role)
    ));
}

ECHO_API int echo_ens_retire(void* ptr, int slot) noexcept {
    auto* m = static_cast<echo::OwningEnsembleForecaster<kEnsCfg6>*>(ptr);
    return static_cast<int>(m->forecaster().retire(static_cast<std::size_t>(slot)));
}

ECHO_API int echo_ens_observe(void* ptr, std::int64_t ts, const double* obs, int len) noexcept {
    if (len != 6) return static_cast<int>(echo::Status::InvalidArgument);
    auto* m = static_cast<echo::OwningEnsembleForecaster<kEnsCfg6>*>(ptr);
    std::array<double, 6> row{};
    for (std::size_t j = 0; j < 6; ++j) row[j] = obs[j];
    return static_cast<int>(m->forecaster().observe(ts, row));
}

ECHO_API int echo_ens_predict(void* ptr, double dt, int arm, double* out, int len) noexcept {
    if (len != 6) return static_cast<int>(echo::Status::InvalidArgument);
    auto* m = static_cast<echo::OwningEnsembleForecaster<kEnsCfg6>*>(ptr);
    std::array<double, 6> pred{};
    const auto st = m->forecaster().predict(dt, pred, static_cast<echo::Arm>(arm));
    for (std::size_t j = 0; j < 6; ++j) out[j] = pred[j];
    return static_cast<int>(st);
}

ECHO_API int echo_ens_current_f32(void* ptr, float* out, int total_len) noexcept {
    constexpr int expected = 12 * 6 * 6;
    if (total_len != expected) return static_cast<int>(echo::Status::InvalidArgument);
    auto* m = static_cast<echo::OwningEnsembleForecaster<kEnsCfg6>*>(ptr);
    const auto& cur = m->forecaster().hot().current;
    int idx = 0;
    for (std::size_t a = 0; a < 12; ++a) {
        for (std::size_t h = 0; h < 6; ++h) {
            for (std::size_t j = 0; j < 6; ++j) {
                out[idx++] = cur[a][h][j];
            }
        }
    }
    return 0;
}

ECHO_API int echo_ens_time_to_threshold(
    void* ptr,
    int slot,
    double value,
    int direction,
    int arm,
    int* out_status,
    double* out_minutes,
    int* out_censor
) noexcept {
    auto* m = static_cast<echo::OwningEnsembleForecaster<kEnsCfg6>*>(ptr);
    const auto res = m->forecaster().time_to_threshold(
        static_cast<std::size_t>(slot),
        value,
        direction == 0 ? echo::Direction::Above : echo::Direction::Below,
        static_cast<echo::Arm>(arm)
    );
    *out_status = static_cast<int>(res.status);
    *out_minutes = res.minutes;
    *out_censor = static_cast<int>(res.censor_minutes);
    return 0;
}

// ---- Coupled Forecaster (capacity = 4, 6, 8, 16, 32) -----------------------

ECHO_API void* echo_cpl_create_ex(int capacity, int observation_guard) noexcept {
    auto* h = new (std::nothrow) CplHandle();
    if (!h) return nullptr;
    h->capacity = capacity;
    const bool og = (observation_guard != 0);
    switch (capacity) {
        case 4:  h->m4  = echo::OwningCoupledForecaster<kCplCfg4>::create(true, {}, og);  break;
        case 6:  h->m6  = echo::OwningCoupledForecaster<kCplCfg6>::create(true, {}, og);  break;
        case 8:  h->m8  = echo::OwningCoupledForecaster<kCplCfg8>::create(true, {}, og);  break;
        case 16: h->m16 = echo::OwningCoupledForecaster<kCplCfg16>::create(true, {}, og); break;
        case 32: h->m32 = echo::OwningCoupledForecaster<kCplCfg32>::create(true, {}, og); break;
        default:
            delete h;
            return nullptr;
    }
    if (!h->m4 && !h->m6 && !h->m8 && !h->m16 && !h->m32) {
        delete h;
        return nullptr;
    }
    return h;
}

ECHO_API void* echo_cpl_create(int capacity) noexcept {
    return echo_cpl_create_ex(capacity, 0);
}

ECHO_API void* echo_cpl_clone(void* ptr) noexcept {
    if (!ptr) return nullptr;
    const auto* src = static_cast<const CplHandle*>(ptr);
    auto* dst = new (std::nothrow) CplHandle();
    if (!dst) return nullptr;
    dst->capacity = src->capacity;
    switch (src->capacity) {
        case 4:  dst->m4  = src->m4->clone();  break;
        case 6:  dst->m6  = src->m6->clone();  break;
        case 8:  dst->m8  = src->m8->clone();  break;
        case 16: dst->m16 = src->m16->clone(); break;
        case 32: dst->m32 = src->m32->clone(); break;
        default:
            delete dst;
            return nullptr;
    }
    return dst;
}

ECHO_API void echo_cpl_destroy(void* ptr) noexcept {
    delete static_cast<CplHandle*>(ptr);
}

ECHO_API int echo_cpl_base_last(void* ptr, double* out, int len) noexcept {
    if (!ptr || !out) return static_cast<int>(echo::Status::InvalidArgument);
    auto* h = static_cast<CplHandle*>(ptr);
    if (len != h->capacity) return static_cast<int>(echo::Status::InvalidArgument);
    return dispatch_cpl(h, [&](auto& f) noexcept {
        constexpr std::size_t D = std::remove_reference_t<decltype(f)>::D;
        const auto& last = f.hot().ens.last;
        for (std::size_t j = 0; j < D; ++j) {
            out[j] = last[j];
        }
        return 0;
    });
}

ECHO_API int echo_cpl_register(void* ptr, int slot, int is_binary) noexcept {
    auto* h = static_cast<CplHandle*>(ptr);
    return dispatch_cpl(h, [&](auto& f) noexcept {
        return static_cast<int>(f.register_channel(
            static_cast<std::size_t>(slot),
            is_binary ? echo::ChannelKind::Binary : echo::ChannelKind::Real
        ));
    });
}

ECHO_API int echo_cpl_register_role(void* ptr, int slot, int is_binary, int role) noexcept {
    if (role < 0 || role > 3) return static_cast<int>(echo::Status::InvalidArgument);
    auto* h = static_cast<CplHandle*>(ptr);
    return dispatch_cpl(h, [&](auto& f) noexcept {
        return static_cast<int>(f.register_channel(
            static_cast<std::size_t>(slot),
            is_binary ? echo::ChannelKind::Binary : echo::ChannelKind::Real,
            static_cast<echo::ChannelRole>(role)
        ));
    });
}

ECHO_API int echo_cpl_retire(void* ptr, int slot) noexcept {
    auto* h = static_cast<CplHandle*>(ptr);
    return dispatch_cpl(h, [&](auto& f) noexcept {
        return static_cast<int>(f.retire(static_cast<std::size_t>(slot)));
    });
}

ECHO_API int echo_cpl_set_inputs(void* ptr, int target_slot, std::uint64_t source_mask) noexcept {
    if (!ptr || target_slot < 0) return static_cast<int>(echo::Status::InvalidSlot);
    auto* h = static_cast<CplHandle*>(ptr);
    return dispatch_cpl(h, [&](auto& f) noexcept {
        return static_cast<int>(f.set_inputs(static_cast<std::size_t>(target_slot), source_mask));
    });
}

ECHO_API int echo_cpl_clear_inputs(void* ptr, int target_slot) noexcept {
    if (!ptr || target_slot < 0) return static_cast<int>(echo::Status::InvalidSlot);
    auto* h = static_cast<CplHandle*>(ptr);
    return dispatch_cpl(h, [&](auto& f) noexcept {
        return static_cast<int>(f.clear_inputs(static_cast<std::size_t>(target_slot)));
    });
}

ECHO_API int echo_cpl_observe(void* ptr, std::int64_t ts, const double* obs, int len) noexcept {
    auto* h = static_cast<CplHandle*>(ptr);
    if (len != h->capacity) return static_cast<int>(echo::Status::InvalidArgument);
    return dispatch_cpl(h, [&](auto& f) noexcept {
        constexpr std::size_t D = std::remove_reference_t<decltype(f)>::D;
        std::array<double, D> row{};
        for (std::size_t j = 0; j < D; ++j) row[j] = obs[j];
        return static_cast<int>(f.observe(ts, row));
    });
}

ECHO_API int echo_cpl_observe_learn(
    void* ptr,
    std::int64_t ts,
    const double* obs,
    const double* learn_weights,
    int len
) noexcept {
    if (!ptr || !obs) return static_cast<int>(echo::Status::InvalidArgument);
    auto* h = static_cast<CplHandle*>(ptr);
    if (len != h->capacity) return static_cast<int>(echo::Status::InvalidArgument);
    return dispatch_cpl(h, [&](auto& f) noexcept {
        constexpr std::size_t D = std::remove_reference_t<decltype(f)>::D;
        std::array<double, D> row{};
        for (std::size_t j = 0; j < D; ++j) row[j] = obs[j];
        if (learn_weights == nullptr) {
            return static_cast<int>(f.observe(ts, row));
        }
        std::array<double, D> lw{};
        for (std::size_t j = 0; j < D; ++j) lw[j] = learn_weights[j];
        return static_cast<int>(f.observe(ts, row, nullptr, lw));
    });
}

ECHO_API int echo_cpl_observation_faults(void* ptr, int* out_faults, int len) noexcept {
    if (!ptr || !out_faults) return static_cast<int>(echo::Status::InvalidArgument);
    auto* h = static_cast<CplHandle*>(ptr);
    if (len != h->capacity) return static_cast<int>(echo::Status::InvalidArgument);
    return dispatch_cpl(h, [&](auto& f) noexcept {
        constexpr std::size_t D = std::remove_reference_t<decltype(f)>::D;
        std::array<echo::observations::ObservationFault, D> faults{};
        f.observation_faults(faults);
        for (std::size_t j = 0; j < D; ++j) {
            out_faults[j] = static_cast<int>(faults[j]);
        }
        return 0;
    });
}

ECHO_API int echo_cpl_set_guard_while_frozen(void* ptr, int enabled) noexcept {
    if (!ptr) return static_cast<int>(echo::Status::InvalidArgument);
    auto* h = static_cast<CplHandle*>(ptr);
    return dispatch_cpl(h, [&](auto& f) noexcept {
        f.set_guard_while_frozen(enabled != 0);
        return 0;
    });
}

ECHO_API int echo_cpl_linearize(
    void* ptr,
    const int* hold_active,
    const double* hold_scalar,
    int include_disturbance,
    int* out_n_states,
    int* out_n_controls,
    int* out_state_slots,
    int* out_ctrl_slots,
    double* out_A,
    double* out_B,
    double* out_c,
    double* out_x0,
    double* out_u0,
    int len
) noexcept {
    if (!ptr || !out_n_states || !out_n_controls || !out_state_slots || !out_ctrl_slots ||
        !out_A || !out_B || !out_c || !out_x0 || !out_u0) {
        return static_cast<int>(echo::Status::InvalidArgument);
    }
    auto* h = static_cast<CplHandle*>(ptr);
    if (len != h->capacity) return static_cast<int>(echo::Status::InvalidArgument);
    return dispatch_cpl(h, [&](auto& f) noexcept {
        using FType = std::remove_reference_t<decltype(f)>;
        constexpr auto Cfg = FType::config;
        constexpr std::size_t D = FType::D;
        std::array<echo::fusion::ChannelHold, D> holds{};
        if (hold_active != nullptr && hold_scalar != nullptr) {
            for (std::size_t j = 0; j < D; ++j) {
                if (hold_active[j] != 0) {
                    holds[j].active = true;
                    holds[j].scalar = hold_scalar[j];
                }
            }
        }
        echo::fusion::LinearizedDynamics<Cfg> lin{};
        const auto st = f.linearize(holds, lin, include_disturbance != 0);
        if (st != echo::Status::Ok) return static_cast<int>(st);
        const std::size_t ns = lin.n_states;
        const std::size_t nc = lin.n_controls;
        *out_n_states = static_cast<int>(ns);
        *out_n_controls = static_cast<int>(nc);
        for (std::size_t i = 0; i < ns; ++i) {
            out_state_slots[i] = static_cast<int>(lin.state_slots[i]);
            out_c[i] = lin.c[i];
            out_x0[i] = lin.x0[i];
            for (std::size_t j = 0; j < ns; ++j) {
                out_A[i * ns + j] = lin.A[i][j];
            }
            for (std::size_t j = 0; j < nc; ++j) {
                out_B[i * nc + j] = lin.B[i][j];
            }
        }
        for (std::size_t j = 0; j < nc; ++j) {
            out_ctrl_slots[j] = static_cast<int>(lin.control_slots[j]);
            out_u0[j] = lin.u0[j];
        }
        return 0;
    });
}

ECHO_API int echo_cpl_disturbances(
    void* ptr,
    int* out_valid,
    double* out_prob,
    double* out_drift,
    int* out_active,
    double* out_scale,
    int len
) noexcept {
    if (!ptr || !out_valid || !out_prob || !out_drift || !out_active || !out_scale) {
        return static_cast<int>(echo::Status::InvalidArgument);
    }
    auto* h = static_cast<CplHandle*>(ptr);
    if (len != h->capacity) return static_cast<int>(echo::Status::InvalidArgument);
    return dispatch_cpl(h, [&](auto& f) noexcept {
        constexpr std::size_t D = std::remove_reference_t<decltype(f)>::D;
        std::array<echo::DisturbanceEstimate, D> dists{};
        f.disturbances(dists);
        for (std::size_t j = 0; j < D; ++j) {
            out_valid[j] = dists[j].valid ? 1 : 0;
            out_prob[j] = dists[j].probability;
            out_drift[j] = dists[j].drift;
            out_active[j] = dists[j].active ? 1 : 0;
            out_scale[j] = dists[j].innovation_scale;
        }
        return 0;
    });
}

ECHO_API int echo_cpl_predict(void* ptr, double dt, int arm, double* out, int len) noexcept {
    auto* h = static_cast<CplHandle*>(ptr);
    if (len != h->capacity) return static_cast<int>(echo::Status::InvalidArgument);
    return dispatch_cpl(h, [&](auto& f) noexcept {
        constexpr std::size_t D = std::remove_reference_t<decltype(f)>::D;
        std::array<double, D> pred{};
        const auto st = f.predict(dt, pred, arm == 0 ? echo::CoupledArm::Base : echo::CoupledArm::Coupled);
        for (std::size_t j = 0; j < D; ++j) out[j] = pred[j];
        return static_cast<int>(st);
    });
}

ECHO_API int echo_cpl_error(
    void* ptr,
    double dt,
    int arm,
    int* out_valid,
    int* out_has_res,
    double* out_res,
    double* out_unc,
    double* out_z,
    int len
) noexcept {
    auto* h = static_cast<CplHandle*>(ptr);
    if (len != h->capacity) return static_cast<int>(echo::Status::InvalidArgument);
    return dispatch_cpl(h, [&](auto& f) noexcept {
        constexpr std::size_t D = std::remove_reference_t<decltype(f)>::D;
        std::array<echo::ForecastError, D> errs{};
        const auto st = f.error(dt, errs, arm == 0 ? echo::CoupledArm::Base : echo::CoupledArm::Coupled);
        for (std::size_t j = 0; j < D; ++j) {
            out_valid[j] = errs[j].valid ? 1 : 0;
            out_has_res[j] = errs[j].has_residual ? 1 : 0;
            out_res[j] = errs[j].residual;
            out_unc[j] = errs[j].uncertainty;
            out_z[j] = errs[j].z_score;
        }
        return static_cast<int>(st);
    });
}

ECHO_API int echo_cpl_predict_from(
    void* ptr,
    const int* hold_active,
    const double* hold_scalar,
    const int* traj_offsets,
    const int* traj_lens,
    const double* traj_data,
    int response,
    int* out_valid,
    double* out_vals,
    int len
) noexcept {
    auto* h = static_cast<CplHandle*>(ptr);
    if (len != h->capacity) return static_cast<int>(echo::Status::InvalidArgument);
    return dispatch_cpl(h, [&](auto& f) noexcept {
        constexpr std::size_t D = std::remove_reference_t<decltype(f)>::D;
        std::array<echo::fusion::ChannelHold, D> holds{};
        for (std::size_t j = 0; j < D; ++j) {
            if (hold_active[j] != 0) {
                holds[j].active = true;
                holds[j].scalar = hold_scalar[j];
                if (traj_lens != nullptr && traj_lens[j] > 0) {
                    holds[j].trajectory = std::span<const double>(
                        traj_data + traj_offsets[j], static_cast<std::size_t>(traj_lens[j])
                    );
                }
            }
        }
        std::array<echo::RolloutPath, D> paths{};
        const auto st = f.predict_from(holds, paths, response != 0);
        constexpr std::size_t P = echo::kNumRolloutLags + 1u;
        for (std::size_t j = 0; j < D; ++j) {
            out_valid[j] = paths[j].valid ? 1 : 0;
            for (std::size_t p = 0; p < P; ++p) {
                out_vals[j * P + p] = paths[j].points[p].value;
            }
        }
        return static_cast<int>(st);
    });
}

ECHO_API int echo_cpl_time_to(
    void* ptr,
    const int* hold_active,
    const double* hold_scalar,
    const int* traj_offsets,
    const int* traj_lens,
    const double* traj_data,
    int target_slot,
    double level,
    int direction,
    int response,
    double* out_minutes
) noexcept {
    auto* h = static_cast<CplHandle*>(ptr);
    return dispatch_cpl(h, [&](auto& f) noexcept {
        constexpr std::size_t D = std::remove_reference_t<decltype(f)>::D;
        std::array<echo::fusion::ChannelHold, D> holds{};
        for (std::size_t j = 0; j < D; ++j) {
            if (hold_active[j] != 0) {
                holds[j].active = true;
                holds[j].scalar = hold_scalar[j];
                if (traj_lens != nullptr && traj_lens[j] > 0) {
                    holds[j].trajectory = std::span<const double>(
                        traj_data + traj_offsets[j], static_cast<std::size_t>(traj_lens[j])
                    );
                }
            }
        }
        double mins = 0.0;
        const auto st = f.time_to(
            holds,
            static_cast<std::size_t>(target_slot),
            level,
            mins,
            direction == 0 ? echo::Direction::Above : echo::Direction::Below,
            response != 0
        );
        *out_minutes = mins;
        return static_cast<int>(st);
    });
}

ECHO_API int echo_cpl_skill(
    void* ptr,
    double dt,
    int arm,
    double* out,
    int len
) noexcept {
    auto* h = static_cast<CplHandle*>(ptr);
    if (len != h->capacity) return static_cast<int>(echo::Status::InvalidArgument);
    return dispatch_cpl(h, [&](auto& f) noexcept {
        constexpr std::size_t D = std::remove_reference_t<decltype(f)>::D;
        std::array<double, D> vals{};
        const auto st = f.skill(dt, vals, arm == 0 ? echo::CoupledArm::Base : echo::CoupledArm::Coupled);
        for (std::size_t j = 0; j < D; ++j) out[j] = vals[j];
        return static_cast<int>(st);
    });
}

ECHO_API int echo_cpl_effective_horizon(
    void* ptr,
    double min_skill,
    int arm,
    double* out,
    int len
) noexcept {
    auto* h = static_cast<CplHandle*>(ptr);
    if (len != h->capacity) return static_cast<int>(echo::Status::InvalidArgument);
    return dispatch_cpl(h, [&](auto& f) noexcept {
        constexpr std::size_t D = std::remove_reference_t<decltype(f)>::D;
        std::array<double, D> vals{};
        const auto st = f.effective_horizon(
            vals, min_skill, arm == 0 ? echo::CoupledArm::Base : echo::CoupledArm::Coupled
        );
        for (std::size_t j = 0; j < D; ++j) out[j] = vals[j];
        return static_cast<int>(st);
    });
}

ECHO_API void* echo_cpl_rollout_create_ex(
    void* ptr,
    const int* hold_active,
    const double* hold_scalar,
    const int* traj_offsets,
    const int* traj_lens,
    const double* traj_data,
    int len,
    int include_disturbance,
    int* out_status
) noexcept {
    if (!ptr) {
        if (out_status) *out_status = static_cast<int>(echo::Status::InvalidArgument);
        return nullptr;
    }
    auto* h = static_cast<CplHandle*>(ptr);
    if (len != h->capacity) {
        if (out_status) *out_status = static_cast<int>(echo::Status::InvalidArgument);
        return nullptr;
    }

    auto* rh = new (std::nothrow) RolloutHandle();
    if (!rh) {
        if (out_status) *out_status = static_cast<int>(echo::Status::InvalidArgument);
        return nullptr;
    }
    rh->capacity = h->capacity;

    // Copy any trajectory spans into RolloutHandle-owned buffer so the cursor stays valid across ctypes calls
    std::size_t total_traj = 0;
    if (traj_lens != nullptr && traj_data != nullptr) {
        for (int j = 0; j < len; ++j) {
            if (hold_active[j] != 0 && traj_lens[j] > 0) {
                total_traj += static_cast<std::size_t>(traj_lens[j]);
            }
        }
    }
    if (total_traj > 0u) {
        rh->traj_storage.reset(new (std::nothrow) double[total_traj]);
        if (!rh->traj_storage) {
            delete rh;
            if (out_status) *out_status = static_cast<int>(echo::Status::InvalidArgument);
            return nullptr;
        }
        rh->traj_size = total_traj;
    }

    auto init_cursor = [&](auto& f, auto& cursor_ptr) noexcept -> echo::Status {
        using FType = std::remove_reference_t<decltype(f)>;
        constexpr auto Cfg = FType::config;
        constexpr std::size_t D = FType::D;
        cursor_ptr.reset(new (std::nothrow) echo::fusion::RolloutCursor<Cfg>());
        if (!cursor_ptr) return echo::Status::InvalidArgument;
        std::array<echo::fusion::ChannelHold, D> holds{};
        std::size_t write_pos = 0;
        for (std::size_t j = 0; j < D; ++j) {
            if (hold_active[j] != 0) {
                holds[j].active = true;
                holds[j].scalar = hold_scalar[j];
                if (traj_lens != nullptr && traj_data != nullptr && traj_lens[j] > 0) {
                    const auto n = static_cast<std::size_t>(traj_lens[j]);
                    std::memcpy(
                        rh->traj_storage.get() + write_pos,
                        traj_data + traj_offsets[j],
                        n * sizeof(double)
                    );
                    holds[j].trajectory = std::span<const double>(rh->traj_storage.get() + write_pos, n);
                    write_pos += n;
                }
            }
        }
        return f.make_rollout(holds, *cursor_ptr, include_disturbance != 0);
    };

    echo::Status st = echo::Status::InvalidArgument;
    switch (h->capacity) {
        case 4:  st = init_cursor(h->m4->forecaster(), rh->r4); break;
        case 6:  st = init_cursor(h->m6->forecaster(), rh->r6); break;
        case 8:  st = init_cursor(h->m8->forecaster(), rh->r8); break;
        case 16: st = init_cursor(h->m16->forecaster(), rh->r16); break;
        case 32: st = init_cursor(h->m32->forecaster(), rh->r32); break;
        default: break;
    }
    if (out_status) *out_status = static_cast<int>(st);
    if (st != echo::Status::Ok) {
        delete rh;
        return nullptr;
    }
    return rh;
}

ECHO_API void* echo_cpl_rollout_create(
    void* ptr,
    const int* hold_active,
    const double* hold_scalar,
    const int* traj_offsets,
    const int* traj_lens,
    const double* traj_data,
    int len,
    int* out_status
) noexcept {
    return echo_cpl_rollout_create_ex(
        ptr, hold_active, hold_scalar, traj_offsets, traj_lens, traj_data, len, 1, out_status
    );
}

ECHO_API void* echo_cpl_rollout_clone(
    void* rptr,
    const int* hold_active,
    const double* hold_scalar,
    const int* traj_offsets,
    const int* traj_lens,
    const double* traj_data,
    int len,
    int* out_status
) noexcept {
    if (!rptr) {
        if (out_status) *out_status = static_cast<int>(echo::Status::InvalidArgument);
        return nullptr;
    }
    auto* src = static_cast<RolloutHandle*>(rptr);
    if (hold_active != nullptr && len != src->capacity) {
        if (out_status) *out_status = static_cast<int>(echo::Status::InvalidArgument);
        return nullptr;
    }

    auto* dst = new (std::nothrow) RolloutHandle();
    if (!dst) {
        if (out_status) *out_status = static_cast<int>(echo::Status::InvalidArgument);
        return nullptr;
    }
    dst->capacity = src->capacity;

    if (hold_active == nullptr) {
        if (src->traj_size > 0u && src->traj_storage) {
            dst->traj_storage.reset(new (std::nothrow) double[src->traj_size]);
            if (!dst->traj_storage) {
                delete dst;
                if (out_status) *out_status = static_cast<int>(echo::Status::InvalidArgument);
                return nullptr;
            }
            dst->traj_size = src->traj_size;
            std::memcpy(dst->traj_storage.get(), src->traj_storage.get(), src->traj_size * sizeof(double));
        }
        auto clone_cur = [&](const auto& src_cur, auto& dst_ptr) noexcept -> echo::Status {
            using CType = std::remove_cv_t<std::remove_reference_t<decltype(src_cur)>>;
            if (!src_cur.is_initialized()) return echo::Status::NotReady;
            if (src_cur.is_stale()) return echo::Status::StaleCursor;
            dst_ptr.reset(new (std::nothrow) CType(src_cur.clone()));
            if (!dst_ptr) return echo::Status::InvalidArgument;
            if (dst->traj_size > 0u) {
                dst_ptr->rebase_trajectories(src->traj_storage.get(), dst->traj_storage.get());
            }
            return echo::Status::Ok;
        };
        echo::Status st = echo::Status::InvalidArgument;
        switch (src->capacity) {
            case 4:  st = clone_cur(*src->r4, dst->r4); break;
            case 6:  st = clone_cur(*src->r6, dst->r6); break;
            case 8:  st = clone_cur(*src->r8, dst->r8); break;
            case 16: st = clone_cur(*src->r16, dst->r16); break;
            case 32: st = clone_cur(*src->r32, dst->r32); break;
            default: break;
        }
        if (out_status) *out_status = static_cast<int>(st);
        if (st != echo::Status::Ok) {
            delete dst;
            return nullptr;
        }
        return dst;
    }

    std::size_t total_traj = 0;
    if (traj_lens != nullptr && traj_data != nullptr) {
        for (int j = 0; j < len; ++j) {
            if (hold_active[j] != 0 && traj_lens[j] > 0) {
                total_traj += static_cast<std::size_t>(traj_lens[j]);
            }
        }
    }
    if (total_traj > 0u) {
        dst->traj_storage.reset(new (std::nothrow) double[total_traj]);
        if (!dst->traj_storage) {
            delete dst;
            if (out_status) *out_status = static_cast<int>(echo::Status::InvalidArgument);
            return nullptr;
        }
        dst->traj_size = total_traj;
    }

    auto fork_cur = [&](const auto& src_cur, auto& dst_ptr) noexcept -> echo::Status {
        using CType = std::remove_cv_t<std::remove_reference_t<decltype(src_cur)>>;
        constexpr std::size_t D = CType::D;
        dst_ptr.reset(new (std::nothrow) CType());
        if (!dst_ptr) return echo::Status::InvalidArgument;
        std::array<echo::fusion::ChannelHold, D> holds{};
        std::size_t write_pos = 0;
        for (std::size_t j = 0; j < D; ++j) {
            if (hold_active[j] != 0) {
                holds[j].active = true;
                holds[j].scalar = hold_scalar[j];
                if (traj_lens != nullptr && traj_data != nullptr && traj_lens[j] > 0) {
                    const auto n = static_cast<std::size_t>(traj_lens[j]);
                    std::memcpy(
                        dst->traj_storage.get() + write_pos,
                        traj_data + traj_offsets[j],
                        n * sizeof(double)
                    );
                    holds[j].trajectory =
                        std::span<const double>(dst->traj_storage.get() + write_pos, n);
                    write_pos += n;
                }
            }
        }
        return src_cur.fork(holds, *dst_ptr);
    };

    echo::Status st = echo::Status::InvalidArgument;
    switch (src->capacity) {
        case 4:  st = fork_cur(*src->r4, dst->r4); break;
        case 6:  st = fork_cur(*src->r6, dst->r6); break;
        case 8:  st = fork_cur(*src->r8, dst->r8); break;
        case 16: st = fork_cur(*src->r16, dst->r16); break;
        case 32: st = fork_cur(*src->r32, dst->r32); break;
        default: break;
    }
    if (out_status) *out_status = static_cast<int>(st);
    if (st != echo::Status::Ok) {
        delete dst;
        return nullptr;
    }
    return dst;
}

ECHO_API void echo_cpl_rollout_destroy(void* rptr) noexcept {
    delete static_cast<RolloutHandle*>(rptr);
}

ECHO_API int echo_cpl_rollout_at(void* rptr, double t, double* out, int len) noexcept {
    if (!rptr || !out) return static_cast<int>(echo::Status::InvalidArgument);
    auto* rh = static_cast<RolloutHandle*>(rptr);
    if (len != rh->capacity) return static_cast<int>(echo::Status::InvalidArgument);
    return dispatch_rollout(rh, [&](auto& cur) noexcept {
        constexpr std::size_t D = std::remove_reference_t<decltype(cur)>::D;
        std::array<double, D> vals{};
        const auto st = cur.eval(t, vals);
        for (std::size_t j = 0; j < D; ++j) out[j] = vals[j];
        return static_cast<int>(st);
    });
}

ECHO_API int echo_cpl_rollout_time_to(
    void* rptr,
    int target_slot,
    double level,
    int direction,
    std::size_t max_steps,
    double settle_eps,
    double* out_minutes
) noexcept {
    if (!rptr || !out_minutes) return static_cast<int>(echo::Status::InvalidArgument);
    auto* rh = static_cast<RolloutHandle*>(rptr);
    return dispatch_rollout(rh, [&](auto& cur) noexcept {
        double mins = 0.0;
        const auto st = cur.time_to(
            static_cast<std::size_t>(target_slot),
            level,
            mins,
            direction == 0 ? echo::Direction::Above : echo::Direction::Below,
            max_steps,
            settle_eps
        );
        *out_minutes = mins;
        return static_cast<int>(st);
    });
}

ECHO_API int echo_cpl_rollout_epistemic_uncertainty(
    void* rptr,
    double t,
    double* out,
    int len
) noexcept {
    if (!rptr || !out) return static_cast<int>(echo::Status::InvalidArgument);
    auto* rh = static_cast<RolloutHandle*>(rptr);
    if (len != rh->capacity) return static_cast<int>(echo::Status::InvalidArgument);
    return dispatch_rollout(rh, [&](auto& cur) noexcept {
        constexpr std::size_t D = std::remove_reference_t<decltype(cur)>::D;
        std::array<double, D> vals{};
        const auto st = cur.epistemic_uncertainty(t, vals);
        for (std::size_t j = 0; j < D; ++j) out[j] = vals[j];
        return static_cast<int>(st);
    });
}

ECHO_API int echo_cpl_rollout_uncertainty(
    void* rptr,
    double t,
    int epistemic,
    double* out,
    int len
) noexcept {
    if (!rptr || !out) return static_cast<int>(echo::Status::InvalidArgument);
    auto* rh = static_cast<RolloutHandle*>(rptr);
    if (len != rh->capacity) return static_cast<int>(echo::Status::InvalidArgument);
    return dispatch_rollout(rh, [&](auto& cur) noexcept {
        constexpr std::size_t D = std::remove_reference_t<decltype(cur)>::D;
        std::array<double, D> vals{};
        const auto st = cur.uncertainty(t, vals, epistemic != 0);
        for (std::size_t j = 0; j < D; ++j) out[j] = vals[j];
        return static_cast<int>(st);
    });
}

ECHO_API int echo_cpl_rollout_batch(
    void* rptr,
    std::size_t K,
    const std::uint8_t* hold_masks,
    std::size_t mask_len,
    const double* hold_trajs,
    std::size_t steps,
    double* out_xhat,
    double* out_epi,
    int len
) noexcept {
    if (!rptr) return static_cast<int>(echo::Status::InvalidArgument);
    auto* rh = static_cast<RolloutHandle*>(rptr);
    if (len != rh->capacity) return static_cast<int>(echo::Status::InvalidArgument);
    return dispatch_rollout(rh, [&](const auto& cur) noexcept {
        constexpr std::size_t D = std::remove_cv_t<std::remove_reference_t<decltype(cur)>>::D;
        const std::size_t out_n = K * (steps + 1u) * D;
        const std::size_t traj_n = K * steps * D;
        return static_cast<int>(echo::fusion::rollout_batch(
            cur,
            K,
            std::span<const std::uint8_t>(hold_masks, mask_len),
            std::span<const double>(hold_trajs, traj_n),
            steps,
            std::span<double>(out_xhat, out_n),
            out_epi != nullptr ? std::span<double>(out_epi, out_n) : std::span<double>{}
        ));
    });
}

ECHO_API std::size_t echo_cpl_rollout_steps_simulated(void* rptr) noexcept {
    if (!rptr) return 0u;
    auto* rh = static_cast<RolloutHandle*>(rptr);
    return dispatch_rollout(rh, [&](const auto& cur) noexcept {
        return cur.steps_simulated();
    });
}

ECHO_API int echo_cpl_get_stats(
    void* ptr,
    double* out_xhat,
    std::int64_t* out_rejected_extreme,
    std::int64_t* out_quarantined,
    std::uint16_t* out_period,
    double* out_period_score,
    float* out_ens_current,
    int len
) noexcept {
    auto* h = static_cast<CplHandle*>(ptr);
    if (len != h->capacity) return static_cast<int>(echo::Status::InvalidArgument);
    return dispatch_cpl(h, [&](auto& f) noexcept {
        constexpr std::size_t D = std::remove_reference_t<decltype(f)>::D;
        const auto& hot = f.hot();
        for (std::size_t j = 0; j < D; ++j) {
            if (out_xhat) out_xhat[j] = hot.fus.xhat[j];
            if (out_rejected_extreme) out_rejected_extreme[j] = hot.cpl.rejected_extreme[j];
            if (out_quarantined) out_quarantined[j] = hot.cpl.quarantined[j];
            if (out_period) out_period[j] = hot.ens.period[j];
            if (out_period_score) out_period_score[j] = hot.ens.period_score[j];
        }
        if (out_ens_current) {
            int idx = 0;
            for (std::size_t a = 0; a < 12; ++a) {
                for (std::size_t hi = 0; hi < 6; ++hi) {
                    for (std::size_t j = 0; j < D; ++j) {
                        out_ens_current[idx++] = hot.ens.current[a][hi][j];
                    }
                }
            }
        }
        return 0;
    });
}

ECHO_API std::size_t echo_cpl_serialize_size(void* ptr) noexcept {
    auto* h = static_cast<CplHandle*>(ptr);
    return dispatch_cpl(h, [&](auto& f) noexcept {
        CountingWriter cw{};
        (void)echo::checkpoint::serialize(f, cw);
        return cw.total;
    });
}

ECHO_API int echo_cpl_serialize(
    void* ptr,
    std::uint8_t* buf,
    std::size_t cap,
    std::size_t* out_written
) noexcept {
    auto* h = static_cast<CplHandle*>(ptr);
    return dispatch_cpl(h, [&](auto& f) noexcept {
        RawBufWriter w{reinterpret_cast<std::byte*>(buf), cap, 0};
        const auto st = echo::checkpoint::serialize(f, w);
        *out_written = w.pos;
        return static_cast<int>(st);
    });
}

ECHO_API int echo_cpl_deserialize(
    void* ptr,
    const std::uint8_t* buf,
    std::size_t len
) noexcept {
    auto* h = static_cast<CplHandle*>(ptr);
    return dispatch_cpl(h, [&](auto& f) noexcept {
        RawBufReader r{reinterpret_cast<const std::byte*>(buf), len, 0};
        return static_cast<int>(echo::checkpoint::deserialize(f, r));
    });
}

ECHO_API int echo_detect_period(
    const double* x,
    int n,
    int min_p,
    int max_p,
    std::uint16_t* out_period,
    double* out_score
) noexcept {
    if (n <= 0 || n > 4800) return static_cast<int>(echo::Status::InvalidArgument);
    auto scratch = std::make_unique<echo::PeriodScratch<>>();
    const auto est = echo::detect_period(
        std::span<const double>(x, static_cast<std::size_t>(n)),
        *scratch,
        echo::BuiltinRadix2Fft{},
        static_cast<std::size_t>(min_p),
        static_cast<std::size_t>(max_p)
    );
    *out_period = est.period;
    *out_score = est.score;
    return 0;
}

} // extern "C"
