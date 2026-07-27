// Chroma feature comparison
#pragma once
#include <vector>
#include <cmath>

namespace jpe {

class ChromaCompare {
public:
    // 12-element chroma vectors (one per pitch class)
    static std::vector<float> compute_chroma(const float* magnitude, int n_bins, float bin_hz) {
        std::vector<float> chroma(12, 0.0f);
        for (int k = 0; k < n_bins; ++k) {
            if (magnitude[k] <= 0) continue;
            float f = k * bin_hz;
            if (f <= 0) continue;
            float midi = 69.0f + 12.0f * std::log2(f / 440.0f);
            int pc = ((int)std::round(midi) % 12 + 12) % 12;
            chroma[pc] += magnitude[k];
        }
        float s = 0; for (float v : chroma) s += v;
        if (s > 0) for (float& v : chroma) v /= s;
        return chroma;
    }

    // Cosine similarity between two 12-element chroma vectors
    static float similarity(const std::vector<float>& a, const std::vector<float>& b) {
        float na = 0, nb = 0, dot = 0;
        for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
            na += a[i] * a[i];
            nb += b[i] * b[i];
            dot += a[i] * b[i];
        }
        return dot / (std::sqrt(na * nb) + 1e-9f);
    }
};

} // namespace jpe
