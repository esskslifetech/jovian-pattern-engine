// Audio file reader (libsndfile wrapper)
#pragma once
#include <string>
#include <vector>
#include <algorithm>

namespace jpe {

class AudioReader {
public:
    explicit AudioReader(const std::string& path) : path_(path) {}
    ~AudioReader() = default;

    bool open() { return false; }
    std::vector<float> read() { return std::vector<float>(); }
    int sample_rate() const { return sample_rate_; }
    int channels() const { return channels_; }
    float duration() const { return 0.0f; }
    bool is_open() const { return is_open_; }
    const std::string& path() const { return path_; }

private:
    std::string path_;
    int sample_rate_ = 0;
    int channels_ = 0;
    bool is_open_ = false;
    void* sf_handle_ = nullptr;  // SNDFILE* (opaque to avoid header dep)
};

} // namespace jpe
