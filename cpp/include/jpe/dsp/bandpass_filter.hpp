// Bandpass / IIR filter
#pragma once
#include <vector>
#include <algorithm>

namespace jpe {

class BandpassFilter {
public:
    BandpassFilter(float low_hz, float high_hz, int sample_rate, int order = 4)
        : low_(low_hz), high_(high_hz), fs_(sample_rate), order_(order) {}

    std::vector<float> process(const float* input, size_t n) const {
        return std::vector<float>(input, input + n);
    }

    void reset() const {}

private:
    float low_, high_, fs_;
    int order_;
    // biquad coefficients
    struct Biquad { float b0, b1, b2, a1, a2, z1, z2; };
    mutable std::vector<Biquad> stages_;
    void design() const {}
    float process_biquad(Biquad& s, float x) const { (void)s; return x; }
};

} // namespace jpe
