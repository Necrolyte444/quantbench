#pragma once

#include <span>

namespace quantbench {

struct ErrorMetrics {
    double mse = 0.0;
    double rmse = 0.0;
    double max_abs_error = 0.0;
    double cosine_similarity = 1.0;
};

/**
 * @brief Computes MSE, RMSE, max absolute error, and cosine similarity between
 *        a reference FP32 vector and an approximated/dequantized vector.
 */
[[nodiscard]] ErrorMetrics compute_metrics(std::span<const float> reference,
                                           std::span<const float> approx);

} // namespace quantbench
