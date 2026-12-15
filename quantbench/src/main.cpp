#include "quantbench/formats.hpp"
#include "quantbench/metrics.hpp"

#include <chrono>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

struct BenchRow {
    std::string format;
    std::size_t elements = 0;
    std::size_t bytes = 0;
    double compression_ratio = 1.0;
    quantbench::ErrorMetrics metrics{};
    double dot_rel_error = 0.0;
    double dot_ms = 0.0;
};

template <typename Fn>
double measure_avg_ms(int trials, Fn&& fn) {
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < trials; ++i) {
        fn();
    }
    const auto end = std::chrono::steady_clock::now();
    const double total_ms = std::chrono::duration<double, std::milli>(end - start).count();
    return total_ms / static_cast<double>(trials);
}

std::vector<float> make_normal_vector(std::size_t n, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> v(n);
    for (float& x : v) {
        x = dist(rng);
    }
    return v;
}

std::vector<BenchRow> run_suite(std::size_t n, int trials) {
    const auto weights = make_normal_vector(n, 42);
    const auto activations = make_normal_vector(n, 1337);

    const std::size_t fp32_bytes = n * sizeof(float);
    volatile double sink = 0.0;
    const double ref_dot = quantbench::dot_fp32(weights, activations);
    const double fp32_ms = measure_avg_ms(trials, [&] {
        sink = quantbench::dot_fp32(weights, activations);
    });

    std::vector<BenchRow> rows;

    // FP32 baseline
    rows.push_back(BenchRow{
        "FP32",
        n,
        fp32_bytes,
        1.0,
        quantbench::ErrorMetrics{},
        0.0,
        fp32_ms,
    });

    // FP16
    const auto w_fp16 = quantbench::quantize_fp16(weights);
    const auto a_fp16 = quantbench::quantize_fp16(activations);
    const auto w_fp16_deq = quantbench::dequantize_fp16(w_fp16);
    const double fp16_dot = quantbench::dot_fp16(w_fp16, a_fp16);
    const double fp16_ms = measure_avg_ms(trials, [&] {
        sink = quantbench::dot_fp16(w_fp16, a_fp16);
    });
    const std::size_t fp16_bytes = w_fp16.data.size() * sizeof(std::uint16_t);
    rows.push_back(BenchRow{
        "FP16",
        n,
        fp16_bytes,
        static_cast<double>(fp32_bytes) / static_cast<double>(fp16_bytes),
        quantbench::compute_metrics(weights, w_fp16_deq),
        std::fabs(fp16_dot - ref_dot) / std::max(1e-9, std::fabs(ref_dot)),
        fp16_ms,
    });

    // INT8
    const auto w_int8 = quantbench::quantize_int8(weights);
    const auto a_int8 = quantbench::quantize_int8(activations);
    const auto w_int8_deq = quantbench::dequantize_int8(w_int8);
    const double int8_dot = quantbench::dot_int8(w_int8, a_int8);
    const double int8_ms = measure_avg_ms(trials, [&] {
        sink = quantbench::dot_int8(w_int8, a_int8);
    });
    const std::size_t int8_bytes = w_int8.data.size() * sizeof(std::int8_t) + sizeof(float);
    rows.push_back(BenchRow{
        "INT8",
        n,
        int8_bytes,
        static_cast<double>(fp32_bytes) / static_cast<double>(int8_bytes),
        quantbench::compute_metrics(weights, w_int8_deq),
        std::fabs(int8_dot - ref_dot) / std::max(1e-9, std::fabs(ref_dot)),
        int8_ms,
    });

    // INT4 (packed)
    const auto w_int4 = quantbench::quantize_int4(weights);
    const auto a_int4 = quantbench::quantize_int4(activations);
    const auto w_int4_deq = quantbench::dequantize_int4(w_int4);
    const double int4_dot = quantbench::dot_int4(w_int4, a_int4);
    const double int4_ms = measure_avg_ms(trials, [&] {
        sink = quantbench::dot_int4(w_int4, a_int4);
    });
    const std::size_t int4_bytes = w_int4.packed.size() + sizeof(float);
    rows.push_back(BenchRow{
        "INT4",
        n,
        int4_bytes,
        static_cast<double>(fp32_bytes) / static_cast<double>(int4_bytes),
        quantbench::compute_metrics(weights, w_int4_deq),
        std::fabs(int4_dot - ref_dot) / std::max(1e-9, std::fabs(ref_dot)),
        int4_ms,
    });

    (void)sink;
    return rows;
}

} // namespace

int main(int argc, char** argv) {
    bool csv = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--csv") {
            csv = true;
        }
    }

    const std::vector<std::size_t> sizes = {4096, 65536, 1048576};
    constexpr int kTrials = 25;

    if (csv) {
        std::cout << "elements,format,bytes,compression_ratio,rmse,max_abs_error,cosine_similarity,dot_rel_error,dot_ms\n";
    } else {
        std::cout << std::fixed << std::setprecision(6);
        std::cout << "Elements | Format | Bytes     | Ratio | RMSE     | MaxErr   | CosSim   | DotRelErr | Dot(ms)\n";
        std::cout << "---------|--------|-----------|-------|----------|----------|----------|-----------|--------\n";
    }

    for (std::size_t n : sizes) {
        const auto rows = run_suite(n, kTrials);
        for (const auto& r : rows) {
            if (csv) {
                std::cout << r.elements << ","
                          << r.format << ","
                          << r.bytes << ","
                          << std::fixed << std::setprecision(2) << r.compression_ratio << ","
                          << std::setprecision(6) << r.metrics.rmse << ","
                          << r.metrics.max_abs_error << ","
                          << r.metrics.cosine_similarity << ","
                          << r.dot_rel_error << ","
                          << std::setprecision(4) << r.dot_ms << "\n";
            } else {
                std::cout << std::setw(8) << r.elements << " | "
                          << std::setw(6) << r.format << " | "
                          << std::setw(9) << r.bytes << " | "
                          << std::setw(4) << std::setprecision(2) << r.compression_ratio << "x | "
                          << std::setw(8) << std::setprecision(5) << r.metrics.rmse << " | "
                          << std::setw(8) << std::setprecision(5) << r.metrics.max_abs_error << " | "
                          << std::setw(8) << std::setprecision(6) << r.metrics.cosine_similarity << " | "
                          << std::setw(9) << std::setprecision(5) << r.dot_rel_error << " | "
                          << std::setw(6) << std::setprecision(3) << r.dot_ms << "\n";
            }
        }
    }
    return 0;
}
