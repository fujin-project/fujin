#include "executor.h"
#include <stdexcept>

namespace fujin {

void Executor::prepare() {
    if (!graph_->validate()) {
        throw std::runtime_error("Executor: graph validation failed");
    }
}

void Executor::run() {
    auto sorted = graph_->topological_sort();
    for (auto* node : sorted) {
        if (backend_->supports(*node)) {
            backend_->execute(*node);
        }
    }
}

} // namespace fujin
