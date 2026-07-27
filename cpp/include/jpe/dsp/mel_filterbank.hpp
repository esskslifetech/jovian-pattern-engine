// Mel filterbank
#pragma once
#include <vector>

namespace jpe {

class MelFilterbank {
public:
    MelFilterbank(int n_filters = 80, float fmin = 0.0f, float fmax = 8000.0f, int sample_rate = 48000)
        : n_filters_(n_filters), fmin_(fmin), fmax_(fmax), sample_rate_(sample_rate) {}

    // Apply mel filterbank to power spectrogram
    std::vector<std::vector<float>> apply(const std::vector<std::vector<float>>& power_spec,
                                          int n_fft) const {
        (void)power_spec; (void)n_fft; return {};
    }

    int n_filters() const { return n_filters_; }

private:
    int n_filters_ = 0;
    float fmin_ = 0, fmax_ = 0;
    int sample_rate_ = 0;
};

} // namespace jpe
