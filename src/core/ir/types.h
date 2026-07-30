#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include <variant>
#include <unordered_map>

namespace fujin {

enum class DataType : uint8_t {
    FP32,
    FP16,
    INT8,
    UINT8
};

using Shape = std::vector<int64_t>;
using Strides = std::vector<int64_t>;

enum class MemoryLayout : uint8_t {
    NCHW,
    NHWC,
    NCDHW,
    NDHWC,
    GENERIC
};

struct Attr {
    std::variant<int64_t, double, bool, std::string, Shape> value;
};

using AttrMap = std::unordered_map<std::string, Attr>;

int64_t shape_size(const Shape& shape);

} // namespace fujin
