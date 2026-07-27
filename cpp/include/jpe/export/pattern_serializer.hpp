// Serialize pattern data
#pragma once
#include <string>
#include <vector>
#include <cstdint>
#include "jpe/core.hpp"

namespace jpe {

class PatternSerializer {
public:
    // JSON
    static std::string to_json(const std::vector<PatternData>& patterns) { return "[]"; }
    static std::vector<PatternData> from_json(const std::string& json) { return {}; }

    // Binary (efficient)
    static std::vector<uint8_t> to_binary(const PatternData& p) { return {}; }
    static PatternData from_binary(const uint8_t* data, size_t n) { return PatternData{}; }
};

} // namespace jpe
