#pragma once

#include "backend.h"
#include "core/ops/reference/reference_ops.h"

namespace fujin {

class CPUBackend : public Backend {
public:
    bool supports(const Node& node) const override;
    void execute(const Node& node) override;
    std::string name() const override { return "CPU"; }
};

} // namespace fujin
