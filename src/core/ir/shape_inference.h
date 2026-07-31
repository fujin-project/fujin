#pragma once

#include "types.h"
#include <optional>
#include <string>

namespace fujin {

struct AutoPad {
    int64_t pad_begin;
    int64_t pad_end;
    int64_t output;
};

int64_t compute_conv_output_size(int64_t input, int64_t kernel, int64_t stride, int64_t padding, int64_t dilation);
std::optional<AutoPad> resolve_auto_pad(const std::string& mode, int64_t input, int64_t kernel, int64_t stride, int64_t dilation);
std::optional<Shape> broadcast_shapes(const Shape& a, const Shape& b);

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
