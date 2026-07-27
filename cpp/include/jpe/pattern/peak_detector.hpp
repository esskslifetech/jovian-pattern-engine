// Spectral peak detection
#pragma once
#include <vector>
#include "jpe/core.hpp"

namespace jpe {

class PeakDetector {
public:
    PeakDetector(float threshold_db = -40.0f, int min_distance = 5)
        : threshold_db_(threshold_db), min_distance_(min_distance) {}

    // Detect peaks in a single magnitude frame (dB-scaled)
    std::vector<PeakData> detect(const float* frame, int n_bins,
                                  float bin_hz, int frame_index, float time_s) const {
        (void)frame; (void)n_bins; (void)bin_hz; (void)frame_index; (void)time_s;
        return {};
    }

    // Detect peaks across full spectrogram with parabolic interpolation
    std::vector<std::vector<PeakData>> detect_all(const std::vector<std::vector<float>>& spec_db,
                                                   float bin_hz) const {
        (void)spec_db; (void)bin_hz; return {};
    }

    void set_threshold(float t) { threshold_db_ = t; }
    void set_min_distance(int d) { min_distance_ = d; }

private:
    float threshold_db_ = 0.0f;
    int min_distance_ = 0;
};

} // namespace jpe
