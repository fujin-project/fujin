#pragma once

#include "core/ir/tensor.h"
#include "core/ir/types.h"
#include <vector>

namespace fujin {
namespace reference {

void conv2d(const Tensor& input, const Tensor& weights, const Tensor* bias, Tensor& output, const AttrMap& attrs);
void batch_norm(const Tensor& input, const Tensor& gamma, const Tensor& beta, const Tensor& mean, const Tensor& var, Tensor& output, double eps);
void relu(const Tensor& input, Tensor& output);
void add(const Tensor& a, const Tensor& b, Tensor& output);
void concat(const std::vector<const Tensor*>& inputs, Tensor& output, int64_t axis);
void conv_transpose2d(const Tensor& input, const Tensor& weights, const Tensor* bias, Tensor& output, const AttrMap& attrs);
void global_avg_pool(const Tensor& input, Tensor& output);
void flatten(const Tensor& input, Tensor& output);
void linear(const Tensor& input, const Tensor& weights, const Tensor* bias, Tensor& output);
void reshape(const Tensor& input, Tensor& output, const AttrMap& attrs);
void matmul(const Tensor& a, const Tensor& b, Tensor& output);

} // namespace reference
} // namespace fujin
