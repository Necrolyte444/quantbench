#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace quantbench {

struct QuantizedFp16 {
    std::vector<std::uint16_t> data;
};

struct QuantizedInt8 {
    float scale = 1.0f;
    std::vector<std::int8_t> data;
};

/**
 * @brief Symmetric 4-bit quantized tensor packed two nibbles per byte.
 *
 * Each element is quantized to [-7, 7] and biased by +8 when packed so the
 * stored 4-bit nibble lies in [1, 15]. Even indices occupy the low nibble and
 * odd indices occupy the high nibble.
 */
struct QuantizedInt4 {
    float scale = 1.0f;
    std::size_t length = 0;
    std::vector<std::uint8_t> packed;
};

[[nodiscard]] std::uint16_t fp32_to_fp16(float value) noexcept;
[[nodiscard]] float fp16_to_fp32(std::uint16_t bits) noexcept;

[[nodiscard]] QuantizedFp16 quantize_fp16(std::span<const float> input);
[[nodiscard]] std::vector<float> dequantize_fp16(const QuantizedFp16& q);

[[nodiscard]] QuantizedInt8 quantize_int8(std::span<const float> input);
[[nodiscard]] std::vector<float> dequantize_int8(const QuantizedInt8& q);

[[nodiscard]] QuantizedInt4 quantize_int4(std::span<const float> input);
[[nodiscard]] std::vector<float> dequantize_int4(const QuantizedInt4& q);

[[nodiscard]] double dot_fp32(std::span<const float> a, std::span<const float> b) noexcept;
[[nodiscard]] double dot_fp16(const QuantizedFp16& a, const QuantizedFp16& b) noexcept;
[[nodiscard]] double dot_int8(const QuantizedInt8& a, const QuantizedInt8& b) noexcept;
[[nodiscard]] double dot_int4(const QuantizedInt4& a, const QuantizedInt4& b) noexcept;

} // namespace quantbench
