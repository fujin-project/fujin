#pragma once

#include "types.h"
#include <optional>

namespace fujin {

std::optional<Shape> infer_shape_conv2d(const Shape& input, const Shape& weights, const AttrMap& attrs);
std::optional<Shape> infer_shape_batch_norm(const Shape& input);
std::optional<Shape> infer_shape_relu(const Shape& input);
std::optional<Shape> infer_shape_maxpool(const Shape& input, const AttrMap& attrs);
std::optional<Shape> infer_shape_add(const Shape& a, const Shape& b);
std::optional<Shape> infer_shape_concat(const std::vector<Shape>& inputs, int64_t axis);
std::optional<Shape> infer_shape_conv_transpose2d(const Shape& input, const Shape& weights, const AttrMap& attrs);
std::optional<Shape> infer_shape_global_avg_pool(const Shape& input);
std::optional<Shape> infer_shape_flatten(const Shape& input);
std::optional<Shape> infer_shape_linear(const Shape& input, int64_t out_features);
std::optional<Shape> infer_shape_reshape(const Shape& input, const Shape& target);
std::optional<Shape> infer_shape_matmul(const Shape& a, const Shape& b);

} // namespace fujin
