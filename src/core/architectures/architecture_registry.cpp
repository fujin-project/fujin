#include "architecture_registry.h"

namespace fujin {

void ArchitectureRegistry::register_builder(const std::string& name, GraphBuilder builder) {
    builders_[name] = std::move(builder);
}

Graph ArchitectureRegistry::create(const std::string& name) const {
    auto it = builders_.find(name);
    if (it == builders_.end()) {
        throw std::runtime_error("Architecture not registered: " + name);
    }
    return it->second();
}

bool ArchitectureRegistry::has(const std::string& name) const {
    return builders_.find(name) != builders_.end();
}

std::vector<std::string> ArchitectureRegistry::available() const {
    std::vector<std::string> keys;
    for (auto& kv : builders_) keys.push_back(kv.first);
    return keys;
}

ArchitectureRegistry& ArchitectureRegistry::global() {
    static ArchitectureRegistry instance;
    return instance;
}

} // namespace fujin
