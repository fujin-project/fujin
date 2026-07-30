#pragma once

#include "core/ir/graph.h"
#include "core/backend/backend.h"

namespace fujin {

class Executor {
public:
    Executor(Graph& graph, Backend& backend)
        : graph_(&graph), backend_(&backend) {}

    void prepare();
    void run();

private:
    Graph* graph_;
    Backend* backend_;
};

} // namespace fujin
