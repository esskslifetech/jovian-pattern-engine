// Pattern extraction from spectrogram
#pragma once
#include <vector>
#include "jpe/core.hpp"

namespace jpe {

class PatternExtractor {
public:
    PatternExtractor(float peak_threshold_db = -40.0f,
                     int min_pattern_duration_frames = 3,
                     float harmonic_tolerance = 0.02f)
        : peak_threshold_db_(peak_threshold_db),
          min_duration_frames_(min_pattern_duration_frames),
          harmonic_tolerance_(harmonic_tolerance) {}

    // Extract patterns from a spectrogram (rows=freq, cols=time), both dB-scaled
    std::vector<PatternData> extract(const std::vector<std::vector<float>>& spec_db,
                                      int sample_rate, int hop_size) const {
        (void)spec_db; (void)sample_rate; (void)hop_size; return {};
    }

    void set_peak_threshold(float t) { peak_threshold_db_ = t; }
    void set_min_duration(int f) { min_duration_frames_ = f; }

private:
    float peak_threshold_db_ = 0.0f;
    int min_duration_frames_ = 0;
    float harmonic_tolerance_ = 0.0f;
};

} // namespace jpe
