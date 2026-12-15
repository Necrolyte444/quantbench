#include "quantbench/formats.hpp"
#include "quantbench/metrics.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <vector>

namespace {

void test_fp16_edge_cases() {
    using quantbench::fp16_to_fp32;
    using quantbench::fp32_to_fp16;

    // Exact representations
    assert(fp32_to_fp16(0.0f) == 0x0000u);
    assert(fp32_to_fp16(-0.0f) == 0x8000u);
    assert(fp32_to_fp16(1.0f) == 0x3C00u);
    assert(fp32_to_fp16(-2.5f) == 0xC100u);

    assert(fp16_to_fp32(0x3C00u) == 1.0f);
    assert(fp16_to_fp32(0xC100u) == -2.5f);

    // Subnormal round-trip (2^-24)
    const float smallest_subnormal = std::ldexp(1.0f, -24);
    const std::uint16_t h_sub = fp32_to_fp16(smallest_subnormal);
    assert(h_sub == 0x0001u);
    assert(std::fabs(fp16_to_fp32(h_sub) - smallest_subnormal) < 1e-10f);

    // Overflow -> +Inf
    const std::uint16_t h_inf = fp32_to_fp16(100000.0f);
    assert(h_inf == 0x7C00u);
    assert(std::isinf(fp16_to_fp32(h_inf)));

    // NaN preservation
    const std::uint16_t h_nan = fp32_to_fp16(std::numeric_limits<float>::quiet_NaN());
    assert(std::isnan(fp16_to_fp32(h_nan)));
}

void test_int8_quantization() {
    const std::vector<float> v = {-3.0f, -1.5f, 0.0f, 1.5f, 3.0f};
    const auto q = quantbench::quantize_int8(v);
    assert(q.data.size() == v.size());
    assert(q.data[0] == -127);
    assert(q.data[2] == 0);
    assert(q.data[4] == 127);

    const auto deq = quantbench::dequantize_int8(q);
    const auto m = quantbench::compute_metrics(v, deq);
    assert(m.max_abs_error < 0.03);
    assert(m.cosine_similarity > 0.9999);
}

void test_int4_nibble_packing_odd_length() {
    const std::vector<float> v = {-7.0f, -3.0f, 0.0f, 3.0f, 7.0f};
    const auto q = quantbench::quantize_int4(v);
    assert(q.length == 5);
    assert(q.packed.size() == 3); // ceil(5 / 2)

    const auto deq = quantbench::dequantize_int4(q);
    assert(deq.size() == 5);
    for (std::size_t i = 0; i < v.size(); ++i) {
        assert(std::fabs(deq[i] - v[i]) < 1e-5f);
    }
}

void test_dot_products() {
    const std::vector<float> a = {1.0f, -2.0f, 3.0f, -4.0f, 0.5f, 2.5f};
    const std::vector<float> b = {2.0f, 1.0f, -1.0f, -2.0f, 4.0f, 2.0f};
    const double ref = quantbench::dot_fp32(a, b); // 2 - 2 - 3 + 8 + 2 + 5 = 12.0
    assert(std::fabs(ref - 12.0) < 1e-6);

    const double d16 = quantbench::dot_fp16(quantbench::quantize_fp16(a),
                                            quantbench::quantize_fp16(b));
    const double d8 = quantbench::dot_int8(quantbench::quantize_int8(a),
                                           quantbench::quantize_int8(b));
    const double d4 = quantbench::dot_int4(quantbench::quantize_int4(a),
                                           quantbench::quantize_int4(b));

    assert(std::fabs(d16 - ref) < 0.05);
    assert(std::fabs(d8 - ref) < 0.5);
    assert(std::fabs(d4 - ref) < 3.0);
}

} // namespace

int main() {
    test_fp16_edge_cases();
    test_int8_quantization();
    test_int4_nibble_packing_odd_length();
    test_dot_products();
    std::cout << "All quantbench tests passed.\n";
    return 0;
}
