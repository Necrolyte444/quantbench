#include "quantbench/formats.hpp"

#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>

namespace quantbench {

std::uint16_t fp32_to_fp16(float value) noexcept {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    const std::uint16_t sign = static_cast<std::uint16_t>((bits >> 16) & 0x8000u);
    const std::uint32_t exp = (bits >> 23) & 0xFFu;
    const std::uint32_t mant = bits & 0x7FFFFFu;

    if (exp == 0xFFu) {
        if (mant == 0) {
            return static_cast<std::uint16_t>(sign | 0x7C00u); // Inf
        }
        const std::uint16_t payload = static_cast<std::uint16_t>((mant >> 13) | 0x0200u);
        return static_cast<std::uint16_t>(sign | 0x7C00u | payload); // qNaN
    }

    if (exp == 0) {
        return sign; // Zero or FP32 subnormal -> signed zero in FP16
    }

    const int unbiased = static_cast<int>(exp) - 127;
    if (unbiased > 15) {
        return static_cast<std::uint16_t>(sign | 0x7C00u); // Overflow -> Inf
    }

    if (unbiased >= -14) {
        std::uint32_t exp16 = static_cast<std::uint32_t>(unbiased + 15);
        std::uint32_t mant16 = mant >> 13;
        const std::uint32_t round_bit = mant & 0x1000u;
        const std::uint32_t sticky = mant & 0x0FFFu;

        if (round_bit && (sticky || (mant16 & 1u))) {
            ++mant16;
            if (mant16 == 0x0400u) {
                mant16 = 0;
                ++exp16;
                if (exp16 >= 31u) {
                    return static_cast<std::uint16_t>(sign | 0x7C00u);
                }
            }
        }
        return static_cast<std::uint16_t>(sign | (exp16 << 10) | mant16);
    }

    if (unbiased >= -25) {
        const int shift = -1 - unbiased; // [14, 24]
        const std::uint32_t sig = 0x800000u | mant;
        std::uint32_t mant16 = sig >> shift;
        const std::uint32_t round_mask = 1u << (shift - 1);
        const std::uint32_t sticky_mask = round_mask - 1u;

        if ((sig & round_mask) && ((sig & sticky_mask) || (mant16 & 1u))) {
            ++mant16;
        }
        return static_cast<std::uint16_t>(sign | mant16);
    }

    return sign;
}

float fp16_to_fp32(std::uint16_t bits) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(bits & 0x8000u) << 16;
    const std::uint32_t exp = (bits >> 10) & 0x1Fu;
    std::uint32_t mant = bits & 0x03FFu;

    if (exp == 0) {
        if (mant == 0) {
            return std::bit_cast<float>(sign);
        }
        std::uint32_t exp32 = 113u;
        while ((mant & 0x0400u) == 0) {
            mant <<= 1;
            --exp32;
        }
        mant &= 0x03FFu;
        return std::bit_cast<float>(sign | (exp32 << 23) | (mant << 13));
    }

    if (exp == 31u) {
        if (mant == 0) {
            return std::bit_cast<float>(sign | 0x7F800000u);
        }
        return std::bit_cast<float>(sign | 0x7FC00000u | (mant << 13));
    }

    const std::uint32_t exp32 = exp + (127u - 15u);
    return std::bit_cast<float>(sign | (exp32 << 23) | (mant << 13));
}

QuantizedFp16 quantize_fp16(std::span<const float> input) {
    QuantizedFp16 out;
    out.data.reserve(input.size());
    for (float v : input) {
        out.data.push_back(fp32_to_fp16(v));
    }
    return out;
}

std::vector<float> dequantize_fp16(const QuantizedFp16& q) {
    std::vector<float> out;
    out.reserve(q.data.size());
    for (std::uint16_t bits : q.data) {
        out.push_back(fp16_to_fp32(bits));
    }
    return out;
}

namespace {

float find_max_abs(std::span<const float> input) noexcept {
    float max_abs = 0.0f;
    for (float v : input) {
        max_abs = std::max(max_abs, std::fabs(v));
    }
    return max_abs;
}

} // namespace

QuantizedInt8 quantize_int8(std::span<const float> input) {
    QuantizedInt8 out;
    out.data.resize(input.size());
    if (input.empty()) {
        return out;
    }

    const float max_abs = find_max_abs(input);
    out.scale = max_abs > 0.0f ? (max_abs / 127.0f) : 1.0f;
    const float inv_scale = 1.0f / out.scale;

    for (std::size_t i = 0; i < input.size(); ++i) {
        const long q = std::lround(input[i] * inv_scale);
        out.data[i] = static_cast<std::int8_t>(std::clamp<long>(q, -127, 127));
    }
    return out;
}

std::vector<float> dequantize_int8(const QuantizedInt8& q) {
    std::vector<float> out(q.data.size());
    for (std::size_t i = 0; i < q.data.size(); ++i) {
        out[i] = static_cast<float>(q.data[i]) * q.scale;
    }
    return out;
}

QuantizedInt4 quantize_int4(std::span<const float> input) {
    QuantizedInt4 out;
    out.length = input.size();
    out.packed.assign((input.size() + 1) / 2, 0);
    if (input.empty()) {
        return out;
    }

    const float max_abs = find_max_abs(input);
    out.scale = max_abs > 0.0f ? (max_abs / 7.0f) : 1.0f;
    const float inv_scale = 1.0f / out.scale;

    for (std::size_t i = 0; i < input.size(); ++i) {
        const long clamped = std::clamp<long>(std::lround(input[i] * inv_scale), -7, 7);
        const std::uint8_t nibble = static_cast<std::uint8_t>(clamped + 8);
        if ((i & 1u) == 0u) {
            out.packed[i >> 1] |= static_cast<std::uint8_t>(nibble & 0x0Fu);
        } else {
            out.packed[i >> 1] |= static_cast<std::uint8_t>((nibble & 0x0Fu) << 4);
        }
    }
    return out;
}

std::vector<float> dequantize_int4(const QuantizedInt4& q) {
    std::vector<float> out(q.length);
    for (std::size_t i = 0; i < q.length; ++i) {
        const std::uint8_t byte = q.packed[i >> 1];
        const std::uint8_t nibble = (i & 1u) == 0u ? (byte & 0x0Fu) : ((byte >> 4) & 0x0Fu);
        const int signed_val = static_cast<int>(nibble) - 8;
        out[i] = static_cast<float>(signed_val) * q.scale;
    }
    return out;
}

double dot_fp32(std::span<const float> a, std::span<const float> b) noexcept {
    assert(a.size() == b.size());
    double acc = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        acc += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    }
    return acc;
}

double dot_fp16(const QuantizedFp16& a, const QuantizedFp16& b) noexcept {
    assert(a.data.size() == b.data.size());
    double acc = 0.0;
    for (std::size_t i = 0; i < a.data.size(); ++i) {
        acc += static_cast<double>(fp16_to_fp32(a.data[i])) *
               static_cast<double>(fp16_to_fp32(b.data[i]));
    }
    return acc;
}

double dot_int8(const QuantizedInt8& a, const QuantizedInt8& b) noexcept {
    assert(a.data.size() == b.data.size());
    std::int64_t int_acc = 0;
    for (std::size_t i = 0; i < a.data.size(); ++i) {
        int_acc += static_cast<std::int64_t>(a.data[i]) *
                   static_cast<std::int64_t>(b.data[i]);
    }
    return static_cast<double>(int_acc) *
           static_cast<double>(a.scale) *
           static_cast<double>(b.scale);
}

double dot_int4(const QuantizedInt4& a, const QuantizedInt4& b) noexcept {
    assert(a.length == b.length);
    std::int64_t int_acc = 0;
    const std::size_t pairs = a.length / 2;

    for (std::size_t p = 0; p < pairs; ++p) {
        const std::uint8_t ba = a.packed[p];
        const std::uint8_t bb = b.packed[p];

        const int a0 = static_cast<int>(ba & 0x0Fu) - 8;
        const int b0 = static_cast<int>(bb & 0x0Fu) - 8;
        const int a1 = static_cast<int>((ba >> 4) & 0x0Fu) - 8;
        const int b1 = static_cast<int>((bb >> 4) & 0x0Fu) - 8;

        int_acc += static_cast<std::int64_t>(a0 * b0 + a1 * b1);
    }

    if ((a.length & 1u) != 0u) {
        const int a_last = static_cast<int>(a.packed.back() & 0x0Fu) - 8;
        const int b_last = static_cast<int>(b.packed.back() & 0x0Fu) - 8;
        int_acc += static_cast<std::int64_t>(a_last * b_last);
    }

    return static_cast<double>(int_acc) *
           static_cast<double>(a.scale) *
           static_cast<double>(b.scale);
}

} // namespace quantbench
