// Harmonic series detection
#pragma once
#include <vector>

namespace jpe {

struct HarmonicSeries {
    float fundamental_hz = 0.0f;
    std::vector<float> harmonics;
    std::vector<float> amplitudes;
    float total_harmonic_distortion = 0.0f;
};

class HarmonicAnalyzer {
public:
    HarmonicAnalyzer(float tolerance_cents = 50.0f) : tolerance_cents_(tolerance_cents) {}

    // Detect fundamental + harmonics in magnitude spectrum
    HarmonicSeries analyze(const float* magnitude, int n_bins, float bin_hz) const {
        (void)magnitude; (void)n_bins; (void)bin_hz; return HarmonicSeries{};
    }

    void set_tolerance(float cents) { tolerance_cents_ = cents; }

private:
    float tolerance_cents_ = 0.0f;
};

} // namespace jpe
