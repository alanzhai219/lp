#pragma once

#include "detail.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace lp {
namespace detail {
// 16-entry NormalFloat 4-bit (NF4) lookup table from QLoRA / bitsandbytes / OpenVINO.
// Codes 0..15 map monotonically from -1.0f to 1.0f, with code 7 representing 0.0f.
inline constexpr std::array<float, 16> nf4_values = {
    -1.0f,
    -0.6961928009986877f,
    -0.5250730514526367f,
    -0.39491748809814453f,
    -0.28444138169288635f,
    -0.18477343022823334f,
    -0.09105003625154495f,
    0.0f,
    0.07958029955625534f,
    0.16093020141124725f,
    0.24611230194568634f,
    0.33791524171829224f,
    0.44070982933044434f,
    0.5626170039176941f,
    0.7229568362236023f,
    1.0f
};

// Binary decision tree matching OpenVINO's ConvertNF4::quantize (derived from bitsandbytes).
// Each threshold is the midpoint between adjacent nf4_values entries; values equal to a
// midpoint select the lower code, and NaN falls through to code 0 (-1.0f).
inline constexpr uint8_t f32_to_nf4_u8_bits(float x) noexcept {
    if (x > 0.03979014977812767f) {
        if (x > 0.3893125355243683f) {          // 1
            if (x > 0.6427869200706482f) {      // 11
                if (x > 0.8614784181118011f) {  // 111
                    return 0b1111;
                } else {
                    return 0b1110;
                }
            } else if (x > 0.5016634166240692f) {  // 110
                return 0b1101;
            } else {
                return 0b1100;
            }
        } else if (x > 0.2035212516784668f) {  // 10
            if (x > 0.2920137718319893f) {     // 101
                return 0b1011;
            } else {
                return 0b1010;
            }
        } else if (x > 0.1202552504837513f) {  // 100
            return 0b1001;
        } else {
            return 0b1000;
        }
    } else if (x > -0.33967943489551544f) {      // 0
        if (x > -0.13791173323988914f) {         // 01
            if (x > -0.045525018125772476f) {    // 011
                return 0b0111;
            } else {
                return 0b0110;
            }
        } else if (x > -0.23460740596055984f) {  // 010
            return 0b0101;
        } else {
            return 0b0100;
        }
    } else if (x > -0.6106329262256622f) {  // 00
        if (x > -0.4599952697753906f) {     // 001
            return 0b0011;
        } else {
            return 0b0010;
        }
    } else if (x > -0.8480964004993439f) {  // 000
        return 0b0001;
    } else {
        return 0b0000;
    }
}
}  // namespace detail

// OpenVINO-compatible NF4 converter and nibble-packing helper.
// Two 4-bit NF4 codes are packed per byte: even indices in the low nibble, odd in the high nibble.
class ConvertNF4 {
public:
    constexpr ConvertNF4() = default;

    template <typename T, typename std::enable_if<!std::is_integral<T>::value, bool>::type = true>
    static void unpack(T* dst, const uint8_t* src, std::size_t idx) {
        const uint8_t nf4_idx = get_u4(src, idx);
        const float val = dequantize(nf4_idx);
        dst[idx] = static_cast<T>(val);
    }

    template <typename T, typename std::enable_if<std::is_integral<T>::value, bool>::type = true>
    static void unpack(T* dst, const uint8_t* src, std::size_t idx) {
        const uint8_t nf4_idx = get_u4(src, idx);
        dst[idx] = static_cast<T>(nf4_idx);
    }

    template <typename T, typename std::enable_if<!std::is_integral<T>::value, bool>::type = true>
    static void pack(uint8_t* dst, const T* src, std::size_t count) {
        const std::size_t pairs = count / 2;
        for (std::size_t byte_idx = 0; byte_idx < pairs; ++byte_idx) {
            const uint8_t low = quantize(static_cast<float>(src[byte_idx * 2]));
            const uint8_t high = quantize(static_cast<float>(src[byte_idx * 2 + 1]));
            dst[byte_idx] = static_cast<uint8_t>(low | (high << 4));
        }
        if (count % 2 != 0) {
            dst[pairs] = quantize(static_cast<float>(src[count - 1]));
        }
    }

    template <typename T, typename std::enable_if<std::is_integral<T>::value, bool>::type = true>
    static void pack(uint8_t* dst, const T* src, std::size_t count) {
        const std::size_t pairs = count / 2;
        for (std::size_t byte_idx = 0; byte_idx < pairs; ++byte_idx) {
            const uint8_t low = static_cast<uint8_t>(src[byte_idx * 2]) & 0x0f;
            const uint8_t high = static_cast<uint8_t>(src[byte_idx * 2 + 1]) & 0x0f;
            dst[byte_idx] = static_cast<uint8_t>(low | (high << 4));
        }
        if (count % 2 != 0) {
            dst[pairs] = static_cast<uint8_t>(src[count - 1]) & 0x0f;
        }
    }

    static constexpr float dequantize(uint8_t val) noexcept {
        return detail::nf4_values[val & 0x0f];
    }

    static constexpr uint8_t quantize(float x) noexcept {
        return detail::f32_to_nf4_u8_bits(x);
    }

private:
    static constexpr uint8_t get_u4(const uint8_t* buf, std::size_t idx) noexcept {
        const std::size_t byte_idx = idx / 2;
        const uint8_t bit_shift = static_cast<uint8_t>(4 * (idx % 2));
        return static_cast<uint8_t>((buf[byte_idx] >> bit_shift) & 0x0f);
    }
};

// Scalar NF4 numeric value storing a 4-bit NormalFloat code in the low nibble.
class nf4 : public detail::arithmetic<nf4> {
public:
    constexpr nf4() noexcept = default;

    constexpr nf4(float value) noexcept : value_(ConvertNF4::quantize(value)) {}

    template <class T>
    explicit constexpr nf4(T value) noexcept : nf4(static_cast<float>(value)) {}

    static constexpr nf4 from_bits(uint8_t bits) noexcept {
        return nf4(static_cast<uint8_t>(bits & 0x0f), true);
    }

    constexpr uint8_t to_bits() const noexcept {
        return value_;
    }

    constexpr operator float() const noexcept {
        return ConvertNF4::dequantize(value_);
    }

private:
    constexpr nf4(uint8_t bits, bool) noexcept : value_(bits) {}

    uint8_t value_{7};
};

static_assert(sizeof(nf4) == 1, "nf4 must occupy one byte");
}  // namespace lp

namespace std {
template <>
class numeric_limits<lp::nf4>
    : public lp::detail::limits<lp::nf4, 0x08, 0x0f, 0x00, 0x08, 0x08, 0x07, 0x07, 0x07> {
public:
    static constexpr int digits = 0;
    static constexpr int digits10 = 0;
    static constexpr int min_exponent = 0;
    static constexpr int min_exponent10 = 0;
    static constexpr int max_exponent = 0;
    static constexpr int max_exponent10 = 0;
    static constexpr bool is_signed = true;
    static constexpr bool has_infinity = false;
    static constexpr bool has_quiet_NaN = false;
    static constexpr bool has_signaling_NaN = false;
    static constexpr float_denorm_style has_denorm = denorm_absent;
};
}  // namespace std
