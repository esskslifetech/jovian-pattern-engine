// Onset detection (for transient Jupiter bursts)
#pragma once
#include <vector>

namespace jpe {

class OnsetDetector {
public:
    OnsetDetector(float threshold = 0.5f, int min_gap_ms = 10)
        : threshold_(threshold), min_gap_ms_(min_gap_ms) {}

    // Returns onset times in seconds
    std::vector<float> detect(const float* audio, size_t n, int sample_rate) const {
        (void)audio; (void)sample_rate; (void)n; return {};
    }

    // Or detect from magnitude spectrogram (spectral flux method)
    std::vector<float> detect_from_spec(const std::vector<std::vector<float>>& spec,
                                         int hop_size, int sample_rate) const {
        (void)spec; (void)hop_size; (void)sample_rate; return {};
    }

    void set_threshold(float t) { threshold_ = t; }
    void set_min_gap_ms(int g) { min_gap_ms_ = g; }

private:
    float threshold_ = 0.0f;
    int min_gap_ms_ = 0;
};

} // namespace jpe
