// Spectral flux distance
#pragma once
#include <vector>
#include <cmath>

namespace jpe {

class SpectralFlux {
public:
    // L2 distance between two magnitude spectra
    static float distance(const float* spec_a, int na, const float* spec_b, int nb) {
        int n = std::min(na, nb);
        float acc = 0.0f;
        for (int i = 0; i < n; ++i) {
            float d = spec_a[i] - spec_b[i];
            acc += d * d;
        }
        return std::sqrt(acc / std::max(n, 1));
    }
};

} // namespace jpe
