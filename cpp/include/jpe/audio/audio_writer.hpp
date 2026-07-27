// Audio writer
#pragma once
#include <string>
#include <vector>

namespace jpe {

class AudioWriter {
public:
    AudioWriter(const std::string& path, int sample_rate, int channels = 1)
        : path_(path), sample_rate_(sample_rate), channels_(channels) {}
    ~AudioWriter() = default;

    bool open() { return false; }
    bool write(const float* samples, size_t n) { (void)samples; (void)n; return false; }
    void close() {}

private:
    std::string path_;
    int sample_rate_, channels_;
    void* sf_handle_ = nullptr;
};

} // namespace jpe
