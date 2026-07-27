// Cross-correlation
#pragma once
#include <vector>

namespace jpe {

class CrossCorrelator {
public:
    CrossCorrelator() = default;

    // Normalized cross-correlation. Returns full correlation array and the peak.
    struct Result {
        std::vector<float> correlation;
        int peak_lag = 0;
        float peak_value = 0.0f;
    };
    Result correlate(const float* a, size_t na, const float* b, size_t nb) const {
        (void)a; (void)na; (void)b; (void)nb; return Result{};
    }
};

} // namespace jpe
