# ECHO C++20 (Freestanding, Zero-Heap, User-Placed Storage)

Header-only, freestanding-friendly **C++20** port of the full ECHO algorithm (`echo.ensemble`, `echo.coupled`, `echo.fusion`, `admit`, `detect_period`, `predict`, `error`, `predict_from`, `time_to`, `retire`, and streaming binary checkpointing) with:

- **Zero heap allocations** (`malloc`/`new` never called by `include/echo/echo.hpp`)
- **Zero RTTI, zero exceptions** (`-fno-exceptions -fno-rtti`)
- **Zero OS/clock/I/O dependencies** in the core headers
- **Zero algorithmic compromise**: all 11 ensemble arms + softmin blend, all 6 horizons `(10, 20, 40, 120, 240, 480)`, full 7-day history (`10,562` steps), full coupled correction + fast-MAE shrinkage gate, full `admit()` robust admission gate, causal channel roles (`State`, `Control`, `Exogenous`, `Sink`) including modulating real controls, online latent binary disturbance inference & selective learning gating (`learn_weights`, `disturbances()`), full `echo.fusion` dynamics/equilibrium/shadow-blackout/asymmetric bounds, lazy `RolloutCursor` with `clone()`/`fork()`, control-conditioned epistemic uncertainty, zero-heap `rollout_batch()`, counterfactual `predict_from`/`time_to`, `error()`, `skill()`, `effective_horizon()`, `retire()`, and `detect_period()`.
- **Lossless compile-time & storage optimizations**:
  - `Config<NumHorizons>` C++20 structural NTTP with optional `static_schema`, `binary_mask`, and `static_roles`
  - Compact `481 x D` `uint16_t` age ring (`0xFFFF` NaN sentinel)
  - Eliminated `ens.stamps`, `cpl.stamps`, and `cpl.anchor_ring`
  - `constexpr` ragged per-horizon rings (`916` slots for `ens.issued`/`cpl.issued`, `1,386` slots for `cpl.bases`/`cpl.blended`)
  - Packed upper-triangular `SymMatrix<N>` RLS precision matrices (preserving ascending column accumulation order)
  - Real-only target rows (`Cfg.max_real <= Cfg.capacity`) in `FusionHot`
  - Hoisted horizon-invariant `ax`/`dx`/`ex` context computation at issue time

## Layout

- `include/echo/echo.hpp` — freestanding umbrella header
- `include/echo/config.hpp` — `Config<N>` NTTP, status/result types, `constexpr` ragged ring layout & config hash
- `include/echo/concepts.hpp` — `HistoryStore`, `FftBackend`, `ByteWriter`, `ByteReader` concepts
- `include/echo/numeric.hpp` — `SymMatrix<N>`, ascending-order `dot`/`matvec_rows`, RLS/NLMS, zero-heap median/MAD
- `include/echo/fft.hpp` — `PeriodScratch`, `BuiltinRadix2Fft` (CMSIS-DSP packed format), `detect_period()`
- `include/echo/storage.hpp` — trivially-copyable POD arenas (`HotState`, `HorizonRings`, `HistoryRing`, `RamHistoryStore`)
- `include/echo/ensemble.hpp` — ensemble kernels + standalone `EnsembleForecaster`
- `include/echo/fusion.hpp` — cross-channel state fusion, counterfactual `rollout_from`, `first_passage`
- `include/echo/coupled.hpp` — `admit`, `pool`, `step`, non-owning `CoupledForecaster`
- `include/echo/checkpoint.hpp` — streaming chunked `serialize`/`deserialize` with config hash & IEEE CRC32
- `include/echo/owning.hpp` — optional host-only convenience wrapper (`OwningCoupledForecaster` using `std::unique_ptr`)

## Arena Placement Examples

### 1. MCU Split SRAM + PSRAM / SDRAM (Linker Sections)

```cpp
#include "echo/echo.hpp"

inline constexpr echo::Config<6> kCfg{
    .capacity = 4,
    .max_real = 2,
    .static_schema = true,
    .binary_mask = 0b1010ull, // slots 0, 2 real; slots 1, 3 binary
};

// Place hot RLS state in fast internal SRAM/DTCM, cold rings & 7-day history in external PSRAM/SDRAM.
__attribute__((section(".dtcm_bss"))) echo::HotState<kCfg> g_hot;
__attribute__((section(".psram_bss"))) echo::HorizonRings<kCfg> g_rings;
__attribute__((section(".psram_bss"))) echo::HistoryRing<kCfg> g_history;
__attribute__((section(".psram_bss"))) echo::PeriodScratch<> g_scratch;

void boot() {
    echo::coupled::CoupledForecaster<kCfg> echo_model(
        g_hot, g_rings, echo::RamHistoryStore<kCfg>(g_history), &g_scratch
    );
    echo_model.init();

    const std::array<double, 4> obs = {70.2, 1.0, 68.5, 0.0};
    (void)echo_model.observe(0, obs);

    std::array<double, 4> pred40{};
    (void)echo_model.predict(40.0, pred40, echo::CoupledArm::Coupled);
}
```

### 2. Custom Non-RAM `HistoryStore` (SPI FRAM / NOR Flash)

Implement the `echo::HistoryStore<Store, Cfg.capacity>` concept (non-virtual, zero vtable overhead via `[[no_unique_address]]`) and pass it directly to `CoupledForecaster<kCfg, MyFramStore>`:

- `span()`, `written_count()`, `set_written_count(int64_t)`, `has_tick(int64_t)`
- `read(int64_t tick, size_t ch)`, `read_row(int64_t tick, span<double, D>)`
- `read_channel_window(int64_t start_tick, size_t len, size_t ch, span<double>)`
- `write_row(int64_t tick, span<const double, D>)`, `clear_channel(size_t ch)`, `reset()`

See `tests/test_echo_cpp.cpp` (`SimulatedFramHistoryStore`) for a complete working example.

### 3. Pluggable `FftBackend` (e.g. CMSIS-DSP `arm_rfft_fast_f64`)

`BuiltinRadix2Fft` uses the exact packed real-FFT spectrum format of CMSIS-DSP (`buf[0] = Re(X[0])`, `buf[1] = Re(X[N/2])`, `buf[2k] = Re(X[k])`, `buf[2k+1] = Im(X[k])`). Provide a type satisfying `echo::FftBackend`:

```cpp
struct CmsisFftBackend {
    void rfft_inplace(std::span<double> buf, std::size_t nfft) const noexcept { /* arm_rfft_fast_f64(..., 0) */ }
    void irfft_inplace(std::span<double> buf, std::size_t nfft) const noexcept { /* arm_rfft_fast_f64(..., 1) */ }
};
```

## Exact Arena `sizeof` Table (Default 6 Horizons, 7-Day History)

| Config | `HotState` | `HorizonRings` | `HistoryRing` | `PeriodScratch` (transient) | `RolloutCursor` (stack) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `d=4` (`max_real=4`) | 216,696 B (211.6 KB) | 413,912 B (404.2 KB) | 337,992 B (330.1 KB) | 260,896 B (254.8 KB) | 1,392 B |
| `d=4` (`static 2R+2B`) | 214,744 B (209.7 KB) | 413,912 B (404.2 KB) | 337,992 B (330.1 KB) | 260,896 B (254.8 KB) | 1,392 B |
| `d=8` (`max_real=8`) | 428,616 B (418.6 KB) | 743,168 B (725.8 KB) | 675,976 B (660.1 KB) | 260,896 B (254.8 KB) | 2,560 B |
| `d=16` (`max_real=16`) | 933,480 B (911.6 KB) | 1,401,680 B (1,368.8 KB) | 1,351,944 B (1,320.3 KB) | 260,896 B (254.8 KB) | 4,904 B |

## Build & Verification Commands

```bash
# 1. Native C++20 tests & host C ABI shared library (-fno-exceptions -fno-rtti -ffp-contract=off)
cmake -S cpp -B cpp/build
cmake --build cpp/build -j
./cpp/build/test_echo_cpp

# 2. Bare-metal ARM Cortex-M cross-compilation (M7 / M33 / M55)
arm-none-eabi-g++ -std=c++20 -O2 -fno-exceptions -fno-rtti -ffp-contract=off \
  -Wall -Wextra -Werror -Wno-psabi -Icpp/include \
  -mcpu=cortex-m7 -mfpu=fpv5-d16 -mfloat-abi=hard \
  -DECHO_MCU_D=4 -c cpp/tests/mcu_compile_check.cpp -o cpp/build/echo_m7_d4.o
arm-none-eabi-size cpp/build/echo_m7_d4.o

# 3. Full Python + C++20 parity test suite
uv run pytest
```
