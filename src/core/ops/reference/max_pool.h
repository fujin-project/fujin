#pragma once

#include "core/ir/tensor.h"
#include "core/ir/node.h"

namespace fujin {
namespace reference {

void max_pool_2d(const Tensor& input, Tensor& output, const AttrMap& attrs);
void max_pool_3d(const Tensor& input, Tensor& output, const AttrMap& attrs);

} // namespace reference
} // namespace fujin
