#pragma once

// Optional host-only convenience wrapper owning arenas on the heap.
// NOT included by <echo/echo.hpp> so the core library stays 100% freestanding and heap-free.
//
// All allocation goes through `new (std::nothrow)` so the wrappers are safe under
// -fno-exceptions: construct via create() / clone(), which return nullptr when out of memory
// (std::make_unique would call std::terminate there instead).

#include <memory>
#include <new>

#include "echo/echo.hpp"

namespace echo {

namespace detail {

template <typename T>
[[nodiscard]] inline std::unique_ptr<T> nothrow_value_new() noexcept {
    return std::unique_ptr<T>(new (std::nothrow) T());
}

template <typename T>
[[nodiscard]] inline std::unique_ptr<T> nothrow_copy_new(const T& src) noexcept {
    return std::unique_ptr<T>(new (std::nothrow) T(src));
}

} // namespace detail

template <auto Cfg, FftBackend FftT = BuiltinRadix2Fft>
class OwningCoupledForecaster {
    struct Arenas {
        std::unique_ptr<HotState<Cfg>> hot;
        std::unique_ptr<HorizonRings<Cfg>> rings;
        std::unique_ptr<HistoryRing<Cfg>> history;
        std::unique_ptr<PeriodScratch<>> scratch;
        std::unique_ptr<observations::ObservationGuardState<Cfg>> guard;
    };

public:
    // Allocates and init()s a forecaster; nullptr on allocation failure.
    [[nodiscard]] static std::unique_ptr<OwningCoupledForecaster> create(
        bool enable_period_detection = true,
        FftT fft = {},
        bool enable_observation_guard = false
    ) noexcept {
        Arenas a{
            detail::nothrow_value_new<HotState<Cfg>>(),
            detail::nothrow_value_new<HorizonRings<Cfg>>(),
            detail::nothrow_value_new<HistoryRing<Cfg>>(),
            enable_period_detection ? detail::nothrow_value_new<PeriodScratch<>>() : nullptr,
            enable_observation_guard
                ? detail::nothrow_value_new<observations::ObservationGuardState<Cfg>>()
                : nullptr,
        };
        if (!a.hot || !a.rings || !a.history ||
            (enable_period_detection && !a.scratch) ||
            (enable_observation_guard && !a.guard)) {
            return nullptr;
        }
        auto* raw = new (std::nothrow) OwningCoupledForecaster(static_cast<Arenas&&>(a), fft);
        if (raw == nullptr) return nullptr;
        raw->forecaster_.init();
        return std::unique_ptr<OwningCoupledForecaster>(raw);
    }

    // Deep copy of all arenas (no aliasing); nullptr on allocation failure.
    [[nodiscard]] std::unique_ptr<OwningCoupledForecaster> clone() const noexcept {
        Arenas a{
            detail::nothrow_copy_new(*hot_),
            detail::nothrow_copy_new(*rings_),
            detail::nothrow_copy_new(*history_),
            scratch_ ? detail::nothrow_value_new<PeriodScratch<>>() : nullptr,
            guard_ ? detail::nothrow_copy_new(*guard_) : nullptr,
        };
        if (!a.hot || !a.rings || !a.history ||
            (scratch_ && !a.scratch) ||
            (guard_ && !a.guard)) {
            return nullptr;
        }
        auto* raw = new (std::nothrow) OwningCoupledForecaster(static_cast<Arenas&&>(a), fft_);
        if (raw != nullptr) {
            raw->forecaster_.set_guard_while_frozen(forecaster_.guard_while_frozen());
        }
        return std::unique_ptr<OwningCoupledForecaster>(raw);
    }

    OwningCoupledForecaster(const OwningCoupledForecaster&) = delete;
    OwningCoupledForecaster& operator=(const OwningCoupledForecaster&) = delete;
    OwningCoupledForecaster(OwningCoupledForecaster&&) = delete;
    OwningCoupledForecaster& operator=(OwningCoupledForecaster&&) = delete;

    auto& forecaster() noexcept { return forecaster_; }
    const auto& forecaster() const noexcept { return forecaster_; }

    auto* operator->() noexcept { return &forecaster_; }
    const auto* operator->() const noexcept { return &forecaster_; }

private:
    OwningCoupledForecaster(Arenas&& a, FftT fft) noexcept
        : hot_(static_cast<std::unique_ptr<HotState<Cfg>>&&>(a.hot)),
          rings_(static_cast<std::unique_ptr<HorizonRings<Cfg>>&&>(a.rings)),
          history_(static_cast<std::unique_ptr<HistoryRing<Cfg>>&&>(a.history)),
          scratch_(static_cast<std::unique_ptr<PeriodScratch<>>&&>(a.scratch)),
          guard_(static_cast<std::unique_ptr<observations::ObservationGuardState<Cfg>>&&>(a.guard)),
          fft_(fft),
          forecaster_(
              *hot_, *rings_, RamHistoryStore<Cfg>(*history_), scratch_.get(), fft_, guard_.get()
          ) {}

    std::unique_ptr<HotState<Cfg>> hot_;
    std::unique_ptr<HorizonRings<Cfg>> rings_;
    std::unique_ptr<HistoryRing<Cfg>> history_;
    std::unique_ptr<PeriodScratch<>> scratch_;
    std::unique_ptr<observations::ObservationGuardState<Cfg>> guard_;
    [[no_unique_address]] FftT fft_;
    coupled::CoupledForecaster<Cfg, RamHistoryStore<Cfg>, FftT> forecaster_;
};

template <auto Cfg, FftBackend FftT = BuiltinRadix2Fft>
class OwningEnsembleForecaster {
    struct Arenas {
        std::unique_ptr<EnsembleHot<Cfg>> hot;
        std::unique_ptr<EnsembleRings<Cfg>> rings;
        std::unique_ptr<HistoryRing<Cfg>> history;
        std::unique_ptr<PeriodScratch<>> scratch;
    };

public:
    // Allocates and init()s a forecaster; nullptr on allocation failure.
    [[nodiscard]] static std::unique_ptr<OwningEnsembleForecaster> create(
        bool enable_period_detection = true,
        FftT fft = {}
    ) noexcept {
        Arenas a{
            detail::nothrow_value_new<EnsembleHot<Cfg>>(),
            detail::nothrow_value_new<EnsembleRings<Cfg>>(),
            detail::nothrow_value_new<HistoryRing<Cfg>>(),
            enable_period_detection ? detail::nothrow_value_new<PeriodScratch<>>() : nullptr,
        };
        if (!a.hot || !a.rings || !a.history || (enable_period_detection && !a.scratch)) {
            return nullptr;
        }
        auto* raw = new (std::nothrow) OwningEnsembleForecaster(static_cast<Arenas&&>(a), fft);
        if (raw == nullptr) return nullptr;
        raw->forecaster_.init();
        return std::unique_ptr<OwningEnsembleForecaster>(raw);
    }

    // Deep copy of all arenas (no aliasing); nullptr on allocation failure.
    [[nodiscard]] std::unique_ptr<OwningEnsembleForecaster> clone() const noexcept {
        Arenas a{
            detail::nothrow_copy_new(*hot_),
            detail::nothrow_copy_new(*rings_),
            detail::nothrow_copy_new(*history_),
            scratch_ ? detail::nothrow_value_new<PeriodScratch<>>() : nullptr,
        };
        if (!a.hot || !a.rings || !a.history || (scratch_ && !a.scratch)) {
            return nullptr;
        }
        auto* raw = new (std::nothrow) OwningEnsembleForecaster(static_cast<Arenas&&>(a), fft_);
        return std::unique_ptr<OwningEnsembleForecaster>(raw);
    }

    OwningEnsembleForecaster(const OwningEnsembleForecaster&) = delete;
    OwningEnsembleForecaster& operator=(const OwningEnsembleForecaster&) = delete;
    OwningEnsembleForecaster(OwningEnsembleForecaster&&) = delete;
    OwningEnsembleForecaster& operator=(OwningEnsembleForecaster&&) = delete;

    auto& forecaster() noexcept { return forecaster_; }
    const auto& forecaster() const noexcept { return forecaster_; }

    auto* operator->() noexcept { return &forecaster_; }
    const auto* operator->() const noexcept { return &forecaster_; }

private:
    OwningEnsembleForecaster(Arenas&& a, FftT fft) noexcept
        : hot_(static_cast<std::unique_ptr<EnsembleHot<Cfg>>&&>(a.hot)),
          rings_(static_cast<std::unique_ptr<EnsembleRings<Cfg>>&&>(a.rings)),
          history_(static_cast<std::unique_ptr<HistoryRing<Cfg>>&&>(a.history)),
          scratch_(static_cast<std::unique_ptr<PeriodScratch<>>&&>(a.scratch)),
          fft_(fft),
          forecaster_(*hot_, *rings_, RamHistoryStore<Cfg>(*history_), scratch_.get(), fft_) {}

    std::unique_ptr<EnsembleHot<Cfg>> hot_;
    std::unique_ptr<EnsembleRings<Cfg>> rings_;
    std::unique_ptr<HistoryRing<Cfg>> history_;
    std::unique_ptr<PeriodScratch<>> scratch_;
    [[no_unique_address]] FftT fft_;
    ensemble::EnsembleForecaster<Cfg, RamHistoryStore<Cfg>, FftT> forecaster_;
};

} // namespace echo
