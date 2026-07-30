#pragma once

#include "core/ir/graph.h"
#include <functional>
#include <string>
#include <unordered_map>

namespace fujin {

using GraphBuilder = std::function<Graph()>;

class ArchitectureRegistry {
public:
    void register_builder(const std::string& name, GraphBuilder builder);
    Graph create(const std::string& name) const;
    bool has(const std::string& name) const;
    std::vector<std::string> available() const;

    static ArchitectureRegistry& global();

private:
    std::unordered_map<std::string, GraphBuilder> builders_;
};

} // namespace fujin
