// JPE core type definitions - shared by all modules
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>
#include <string>
#include <complex>
#include <optional>

namespace jpe {

using Sample = float;
using Complex = std::complex<float>;
using AudioBuffer = std::vector<Sample>;
using Spectrum = std::vector<Complex>;
using Magnitude = std::vector<Sample>;
using Matrix2D = std::vector<std::vector<Sample>>;

struct PeakData {
    float frequency_hz;
    float magnitude_db;
    int frame_index;
    float time_s;
    float q_factor;       // sharpness
};

struct PatternData {
    std::string id;
    float time_start;
    float time_end;
    float freq_low;
    float freq_high;
    float periodicity_s;
    std::string emission_type;
    std::vector<PeakData> peaks;
    Magnitude spectral_signature;
};

struct ComparisonData {
    float dtw_distance;
    float cross_correlation_peak;
    float spectral_flux_distance;
    float chroma_similarity;
    float composite_score;
    std::vector<std::pair<int,int>> warping_path;
};

} // namespace jpe
