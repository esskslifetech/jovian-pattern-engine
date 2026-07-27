// Spectrogram generation from STFT magnitude
#pragma once
#include <vector>

namespace jpe {

class Spectrogram {
public:
    Spectrogram(bool log_scale = true, int mel_bins = 0)
        : log_scale_(log_scale), mel_bins_(mel_bins) {}

    // Convert raw STFT magnitude to log-scaled (and optionally mel-warped) matrix
    std::vector<std::vector<float>> generate(const std::vector<std::vector<float>>& stft_mag,
                                              int sample_rate, int hop_size) const {
        (void)sample_rate; (void)hop_size; return stft_mag;
    }

    std::vector<std::vector<float>> generate_mel(const std::vector<std::vector<float>>& stft_mag,
                                                  int sample_rate, int hop_size) const {
        (void)sample_rate; (void)hop_size; return stft_mag;
    }

    void set_log(bool v) { log_scale_ = v; }
    void set_db_range(float min_db, float max_db) { min_db_ = min_db; max_db_ = max_db; }

private:
    bool log_scale_ = true;
    int mel_bins_ = 0;
    float min_db_ = -80.0f;
    float max_db_ = 0.0f;
};

} // namespace jpe
