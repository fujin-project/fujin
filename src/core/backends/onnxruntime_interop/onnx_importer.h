#pragma once

#include "core/ir/graph.h"
#include <string>

namespace fujin {

class ONNXImporter {
public:
    ONNXImporter() = default;

    Graph load(const std::string& path);
};

} // namespace fujin
