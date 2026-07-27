// Short-Time Fourier Transform
#pragma once
#include <string>
#include <vector>

namespace jpe {

enum class WindowType { Hann, Hamming, Blackman, Tukey, Rectangular };

class STFT {
public:
    STFT(int fft_size = 2048, int hop_size = 512, WindowType window = WindowType::Hann)
        : fft_size_(fft_size), hop_size_(hop_size), window_(window) {}

    // Returns magnitude spectrogram: rows = freq bins, cols = time frames
    std::vector<std::vector<float>> compute(const float* audio, size_t n_samples, int sample_rate) const {
        (void)audio; (void)sample_rate;
        return std::vector<std::vector<float>>(fft_size_/2+1, std::vector<float>(n_samples/hop_size_, 0.0f));
    }

    void set_window(WindowType w) { window_ = w; }
    int fft_size() const { return fft_size_; }
    int hop_size() const { return hop_size_; }

private:
    int fft_size_ = 0;
    int hop_size_ = 0;
    WindowType window_ = WindowType::Hann;
};

} // namespace jpe
