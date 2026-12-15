#include "quantbench/metrics.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>

namespace quantbench {

ErrorMetrics compute_metrics(std::span<const float> reference,
                             std::span<const float> approx) {
    assert(reference.size() == approx.size());
    if (reference.empty()) {
        return ErrorMetrics{};
    }

    double sq_err_sum = 0.0;
    double max_abs = 0.0;
    double dot = 0.0;
    double norm_ref = 0.0;
    double norm_app = 0.0;

    for (std::size_t i = 0; i < reference.size(); ++i) {
        const double r = static_cast<double>(reference[i]);
        const double a = static_cast<double>(approx[i]);
        const double diff = r - a;

        sq_err_sum += diff * diff;
        max_abs = std::max(max_abs, std::fabs(diff));
        dot += r * a;
        norm_ref += r * r;
        norm_app += a * a;
    }

    ErrorMetrics m;
    m.mse = sq_err_sum / static_cast<double>(reference.size());
    m.rmse = std::sqrt(m.mse);
    m.max_abs_error = max_abs;

    const double denom = std::sqrt(norm_ref) * std::sqrt(norm_app);
    m.cosine_similarity = denom > 0.0 ? (dot / denom) : 1.0;
    return m;
}

} // namespace quantbench
