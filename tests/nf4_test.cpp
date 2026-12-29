#include "bfloat16.hpp"
#include "float16.hpp"
#include "nf4.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace {
template <typename T>
void test_nf4_convert_like_openvino() {
    // Adapted from OpenVINO's src/core/tests/nf4.cpp (test_nf4_convert).
    const std::vector<float> const_data_f{
        -1.5f,   -1.425f, -1.35f,  -1.275f, -1.2f,   -1.125f, -1.05f,  -0.975f, -0.9f,   -0.825f,
        -0.75f,  -0.675f, -0.6f,   -0.525f, -0.45f,  -0.375f, -0.3f,   -0.225f, -0.15f,  -0.075f,
        0.0f,    0.075f,  0.15f,   0.225f,  0.3f,    0.375f,  0.45f,   0.525f,  0.6f,    0.675f,
        0.75f,   0.825f,  0.9f,    0.975f,  1.05f,   1.125f,  1.2f,    1.275f,  1.35f,   1.425f,
        1.5f};

    std::vector<T> const_data;
    const_data.reserve(const_data_f.size());
    for (float val : const_data_f) {
        const_data.push_back(static_cast<T>(val));
    }

    std::vector<uint8_t> packed_data((const_data.size() + 1) / 2, 0);
    lp::ConvertNF4::pack(packed_data.data(), const_data.data(), const_data.size());

    std::vector<T> decompressed_data(const_data.size());
    for (std::size_t i = 0; i < const_data.size(); ++i) {
        lp::ConvertNF4::unpack(decompressed_data.data(), packed_data.data(), i);
    }

    auto end_it = std::unique(decompressed_data.begin(), decompressed_data.end());
    decompressed_data.resize(static_cast<std::size_t>(std::distance(decompressed_data.begin(), end_it)));
    assert(decompressed_data.size() == 16);

    float max_diff = 0.0f;
    for (std::size_t i = 0; i < 16; ++i) {
        const float target = static_cast<float>(static_cast<T>(lp::detail::nf4_values[i]));
        const float diff = std::abs(static_cast<float>(decompressed_data[i]) - target);
        max_diff = std::max(max_diff, diff);
    }
    assert(max_diff <= 0.001f);
}
}  // namespace

int main() {
    static_assert(sizeof(lp::nf4) == 1);
    static_assert(lp::nf4().to_bits() == 7);
    static_assert(static_cast<float>(lp::nf4()) == 0.0f);
    static_assert(lp::ConvertNF4::dequantize(0) == -1.0f);
    static_assert(lp::ConvertNF4::dequantize(7) == 0.0f);
    static_assert(lp::ConvertNF4::dequantize(15) == 1.0f);
    static_assert(lp::ConvertNF4::quantize(0.0f) == 7);

    // Every 4-bit code round-trips cleanly through dequantize -> quantize and lp::nf4.
    for (uint8_t code = 0; code < 16; ++code) {
        const float value = lp::ConvertNF4::dequantize(code);
        assert(value == lp::detail::nf4_values[code]);
        assert(lp::ConvertNF4::quantize(value) == code);

        const lp::nf4 scalar = lp::nf4::from_bits(code);
        assert(scalar.to_bits() == code);
        assert(static_cast<float>(scalar) == value);
        assert(lp::nf4(value).to_bits() == code);
    }

    // Values outside [0, 15] are masked to the low nibble.
    assert(lp::ConvertNF4::dequantize(0xf7) == 0.0f);
    assert(lp::nf4::from_bits(0xff).to_bits() == 0x0f);

    // OpenVINO decision-tree thresholds select the lower code on equality (strict `>`).
    constexpr std::array<float, 15> thresholds = {
        -0.8480964004993439f,
        -0.6106329262256622f,
        -0.4599952697753906f,
        -0.33967943489551544f,
        -0.23460740596055984f,
        -0.13791173323988914f,
        -0.045525018125772476f,
        0.03979014977812767f,
        0.1202552504837513f,
        0.2035212516784668f,
        0.2920137718319893f,
        0.3893125355243683f,
        0.5016634166240692f,
        0.6427869200706482f,
        0.8614784181118011f
    };
    for (uint8_t code = 0; code < 15; ++code) {
        const float threshold = thresholds[code];
        assert(lp::ConvertNF4::quantize(threshold) == code);
        assert(lp::ConvertNF4::quantize(std::nextafter(threshold, -2.0f)) == code);
        assert(lp::ConvertNF4::quantize(std::nextafter(threshold, 2.0f)) == code + 1);
    }

    // Saturation and special float inputs.
    assert(lp::ConvertNF4::quantize(-10.0f) == 0);
    assert(lp::ConvertNF4::quantize(10.0f) == 15);
    assert(lp::ConvertNF4::quantize(-std::numeric_limits<float>::infinity()) == 0);
    assert(lp::ConvertNF4::quantize(std::numeric_limits<float>::infinity()) == 15);
    assert(lp::ConvertNF4::quantize(std::numeric_limits<float>::quiet_NaN()) == 0);

    // Packing and unpacking nibbles: even index in low nibble, odd index in high nibble.
    const std::array<uint8_t, 5> codes{0x0, 0xf, 0x7, 0xa, 0x3};
    std::array<uint8_t, 3> packed{};
    lp::ConvertNF4::pack(packed.data(), codes.data(), codes.size());
    assert(packed[0] == 0xf0);
    assert(packed[1] == 0xa7);
    assert(packed[2] == 0x03);

    std::array<uint8_t, 5> unpacked_codes{};
    std::array<float, 5> unpacked_floats{};
    for (std::size_t i = 0; i < codes.size(); ++i) {
        lp::ConvertNF4::unpack(unpacked_codes.data(), packed.data(), i);
        lp::ConvertNF4::unpack(unpacked_floats.data(), packed.data(), i);
        assert(unpacked_codes[i] == codes[i]);
        assert(unpacked_floats[i] == lp::detail::nf4_values[codes[i]]);
    }

    // OpenVINO-style sweep tests across f32, f16, and bf16.
    test_nf4_convert_like_openvino<float>();
    test_nf4_convert_like_openvino<lp::float16>();
    test_nf4_convert_like_openvino<lp::bfloat16>();

    // Scalar arithmetic and numeric_limits.
    const lp::nf4 a(0.5f);
    const lp::nf4 b(-0.25f);
    assert((a + b).to_bits() == lp::nf4(static_cast<float>(a) + static_cast<float>(b)).to_bits());
    assert(a > b);
    assert(std::numeric_limits<lp::nf4>::lowest().to_bits() == 0);
    assert(std::numeric_limits<lp::nf4>::max().to_bits() == 15);
    assert(std::numeric_limits<lp::nf4>::min().to_bits() == 8);
    assert(static_cast<float>(std::numeric_limits<lp::nf4>::quiet_NaN()) == 0.0f);
    assert(!std::numeric_limits<lp::nf4>::has_infinity);
    assert(!std::numeric_limits<lp::nf4>::has_quiet_NaN);
}
