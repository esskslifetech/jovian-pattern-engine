// Sample rate conversion (polyphase)
#pragma once
#include <vector>

namespace jpe {

class Resampler {
public:
    Resampler(int from_sr, int to_sr, int channels = 1)
        : from_sr_(from_sr), to_sr_(to_sr), channels_(channels) {}

    std::vector<float> process(const float* input, size_t n) const {
        (void)input; return std::vector<float>(n);
    }

private:
    int from_sr_, to_sr_, channels_;
    // Simple linear interpolation stub - real impl uses libsamplerate
};

} // namespace jpe
