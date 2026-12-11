#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <span>

namespace echo {

// Non-virtual, zero-overhead concept for backing the 7-day history ring.
// Implementations can live in SRAM, PSRAM/SDRAM, SPI FRAM, or Flash.
template <typename Store, std::size_t Capacity>
concept HistoryStore = requires(
    Store& s,
    const Store& cs,
    std::int64_t tick,
    std::size_t ch,
    std::size_t len,
    std::span<const double, Capacity> row_in,
    std::span<double, Capacity> row_out,
    std::span<double> window_out
) {
    { cs.span() } noexcept -> std::same_as<std::size_t>;
    { cs.written_count() } noexcept -> std::same_as<std::int64_t>;
    { cs.has_tick(tick) } noexcept -> std::same_as<bool>;
    { cs.read(tick, ch) } noexcept -> std::same_as<double>;
    { cs.read_row(tick, row_out) } noexcept -> std::same_as<bool>;
    { cs.read_channel_window(tick, len, ch, window_out) } noexcept -> std::same_as<std::size_t>;
    { s.write_row(tick, row_in) } noexcept -> std::same_as<void>;
    { s.clear_channel(ch) } noexcept -> std::same_as<void>;
    { s.reset() } noexcept -> std::same_as<void>;
    { s.set_written_count(tick) } noexcept -> std::same_as<void>;
};

// Pluggable real FFT backend concept (matches CMSIS-DSP packed rfft_fast_f64 format:
// buf[0] = Re(X[0]), buf[1] = Re(X[N/2]), buf[2k] = Re(X[k]), buf[2k+1] = Im(X[k])).
template <typename T>
concept FftBackend = requires(const T& fft, std::span<double> buf, std::size_t nfft) {
    { fft.rfft_inplace(buf, nfft) } noexcept -> std::same_as<void>;
    { fft.irfft_inplace(buf, nfft) } noexcept -> std::same_as<void>;
};

// Streaming binary output sink for zero-staging-buffer checkpointing.
template <typename T>
concept ByteWriter = requires(T& w, std::span<const std::byte> data) {
    { w.write(data) } noexcept -> std::same_as<bool>;
};

// Streaming binary input source for zero-staging-buffer checkpoint restoration.
template <typename T>
concept ByteReader = requires(T& r, std::span<std::byte> data) {
    { r.read(data) } noexcept -> std::same_as<bool>;
};

// Re-readable input source required by checkpoint::deserialize(). `rewind()` must reposition the
// reader at the first byte of the checkpoint (where it stood when handed to deserialize) and
// return false if that is impossible. deserialize() makes a verify-only first pass (header, length,
// CRC32 and every state invariant) and rewinds for a second, applying pass, so a failed restore
// never touches the live forecaster or its history (RAM buffers, FRAM and flash are all
// re-readable; a socket must be staged first).
template <typename T>
concept RewindableByteReader = ByteReader<T> && requires(T& r) {
    { r.rewind() } noexcept -> std::same_as<bool>;
};

} // namespace echo
