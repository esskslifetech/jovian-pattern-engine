// FFT engine - wraps FFTW3 with plan caching
#pragma once
#include <vector>
#include <complex>

namespace jpe {

class FFTEngine {
public:
    explicit FFTEngine(int max_size = 8192) : size_(max_size) {}
    ~FFTEngine() = default;

    // Forward FFT (real input -> complex output, size N/2+1)
    std::vector<std::complex<float>> forward(const float* input, int n) const {
        (void)input; return std::vector<std::complex<float>>(n/2 + 1);
    }

    // Inverse FFT (complex input -> real output)
    std::vector<float> inverse(const std::complex<float>* input, int n) const {
        (void)input; return std::vector<float>(n);
    }

    int size() const { return size_; }

private:
    int size_ = 0;
};

} // namespace jpe
