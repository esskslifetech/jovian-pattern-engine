// Audio ring buffer
#pragma once
#include <vector>
#include <cstddef>

namespace jpe {

class RingBuffer {
public:
    explicit RingBuffer(size_t capacity) : data_(capacity, 0.0f), capacity_(capacity) {}

    void write(const float* data, size_t n) { (void)data; (void)n; }
    size_t read(float* out, size_t n) { (void)out; (void)n; return 0; }
    size_t available() const { return 0; }
    void clear() {}

private:
    std::vector<float> data_;
    size_t capacity_;
    size_t read_pos_ = 0;
    size_t write_pos_ = 0;
    size_t available_ = 0;
};

} // namespace jpe
