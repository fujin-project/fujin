#pragma once

#include "core/ir/node.h"
#include <string>

namespace fujin {

class Backend {
public:
    virtual ~Backend() = default;
    virtual bool supports(const Node& node) const = 0;
    virtual void execute(const Node& node) = 0;
    virtual std::string name() const = 0;
};

} // namespace fujin
