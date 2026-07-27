// Dynamic Time Warping
#pragma once
#include <vector>
#include "jpe/core.hpp"

namespace jpe {

class DTW {
public:
    DTW() = default;

    // Compute DTW distance and warping path between two feature sequences
    ComparisonData compute(const std::vector<float>& seq_a, const std::vector<float>& seq_b,
                            int band_width = 50) const {
        (void)seq_a; (void)seq_b; (void)band_width; return ComparisonData{};
    }
};

} // namespace jpe
