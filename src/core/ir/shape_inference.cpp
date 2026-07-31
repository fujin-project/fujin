#include "shape_inference.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace fujin {

int64_t compute_conv_output_size(int64_t input, int64_t kernel, int64_t stride, int64_t padding, int64_t dilation) {
    int64_t effective = dilation * (kernel - 1) + 1;
    return (input + 2 * padding - effective) / stride + 1;
}

std::optional<AutoPad> resolve_auto_pad(const std::string& mode, int64_t input, int64_t kernel, int64_t stride, int64_t dilation) {
    if (mode != "SAME_UPPER" && mode != "SAME_LOWER") return std::nullopt;
    int64_t effective = dilation * (kernel - 1) + 1;
    int64_t output = (input + stride - 1) / stride;
    int64_t total_pad = std::max<int64_t>(0, (output - 1) * stride + effective - input);
    if (mode == "SAME_UPPER") {
        return AutoPad{total_pad / 2, total_pad - total_pad / 2, output};
    }
    return AutoPad{total_pad - total_pad / 2, total_pad / 2, output};
}

std::optional<Shape> broadcast_shapes(const Shape& a, const Shape& b) {
    Shape result;
    std::size_t i = a.size();
    std::size_t j = b.size();
    while (i > 0 || j > 0) {
        int64_t da = i > 0 ? a[--i] : 1;
        int64_t db = j > 0 ? b[--j] : 1;
        if (da == db) {
            result.push_back(da);
        } else if (da == 1) {
            result.push_back(db);
        } else if (db == 1) {
            result.push_back(da);
        } else {
            return std::nullopt;
        }
    }
    std::reverse(result.begin(), result.end());
    return result;
}

std::optional<Shape> infer_shape_conv2d(const Shape& input, const Shape& weights, const AttrMap& attrs) {
    if (input.size() != 4 || weights.size() != 4) return std::nullopt;
    int64_t N = input[0];
    int64_t H = input[2], W = input[3];
    int64_t C_out = weights[0];
    int64_t kH = weights[2], kW = weights[3];
    int64_t sH = 1, sW = 1, pH = 0, pW = 0, dH = 1, dW = 1;
    auto it = attrs.find("strides");
    if (it != attrs.end() && std::holds_alternative<Shape>(it->second.value)) {
        auto s = std::get<Shape>(it->second.value);
        if (s.size() >= 2) { sH = s[0]; sW = s[1]; }
    }
    it = attrs.find("padding");
    if (it != attrs.end() && std::holds_alternative<Shape>(it->second.value)) {
        auto p = std::get<Shape>(it->second.value);
        if (p.size() >= 2) { pH = p[0]; pW = p[1]; }
    }
    it = attrs.find("dilation");
    if (it != attrs.end() && std::holds_alternative<Shape>(it->second.value)) {
        auto d = std::get<Shape>(it->second.value);
        if (d.size() >= 2) { dH = d[0]; dW = d[1]; }
    }
    it = attrs.find("auto_pad");
    if (it != attrs.end() && std::holds_alternative<std::string>(it->second.value)) {
        auto mode = std::get<std::string>(it->second.value);
        if (auto r = resolve_auto_pad(mode, H, kH, sH, dH)) {
            pH = r->pad_begin;
            H = r->output;
        }
        if (auto r = resolve_auto_pad(mode, W, kW, sW, dW)) {
            pW = r->pad_begin;
            W = r->output;
        }
    }
    int64_t OH = compute_conv_output_size(H, kH, sH, pH, dH);
    int64_t OW = compute_conv_output_size(W, kW, sW, pW, dW);
    return Shape{N, C_out, OH, OW};
}

std::optional<Shape> infer_shape_batch_norm(const Shape& input) {
    if (input.size() < 2) return std::nullopt;
    return input;
}

std::optional<Shape> infer_shape_relu(const Shape& input) {
    return input;
}

std::optional<Shape> infer_shape_maxpool(const Shape& input, const AttrMap& attrs) {
    if (input.size() != 4) return std::nullopt;
    int64_t N = input[0], C = input[1], H = input[2], W = input[3];
    int64_t kH = 2, kW = 2, sH = 2, sW = 2, pH = 0, pW = 0, dH = 1, dW = 1;
    auto it = attrs.find("kernel");
    if (it != attrs.end() && std::holds_alternative<Shape>(it->second.value)) {
        auto k = std::get<Shape>(it->second.value);
        if (k.size() >= 2) { kH = k[0]; kW = k[1]; }
    }
    it = attrs.find("strides");
    if (it != attrs.end() && std::holds_alternative<Shape>(it->second.value)) {
        auto s = std::get<Shape>(it->second.value);
        if (s.size() >= 2) { sH = s[0]; sW = s[1]; }
    }
    it = attrs.find("padding");
    if (it != attrs.end() && std::holds_alternative<Shape>(it->second.value)) {
        auto p = std::get<Shape>(it->second.value);
        if (p.size() >= 2) { pH = p[0]; pW = p[1]; }
    }
    it = attrs.find("dilation");
    if (it != attrs.end() && std::holds_alternative<Shape>(it->second.value)) {
        auto d = std::get<Shape>(it->second.value);
        if (d.size() >= 2) { dH = d[0]; dW = d[1]; }
    }
    it = attrs.find("auto_pad");
    if (it != attrs.end() && std::holds_alternative<std::string>(it->second.value)) {
        auto mode = std::get<std::string>(it->second.value);
        if (auto r = resolve_auto_pad(mode, H, kH, sH, dH)) {
            pH = r->pad_begin;
            H = r->output;
        }
        if (auto r = resolve_auto_pad(mode, W, kW, sW, dW)) {
            pW = r->pad_begin;
            W = r->output;
        }
    }
    int64_t OH = compute_conv_output_size(H, kH, sH, pH, dH);
    int64_t OW = compute_conv_output_size(W, kW, sW, pW, dW);
    return Shape{N, C, OH, OW};
}

std::optional<Shape> infer_shape_add(const Shape& a, const Shape& b) {
    return broadcast_shapes(a, b);
}

std::optional<Shape> infer_shape_concat(const std::vector<Shape>& inputs, int64_t axis) {
    if (inputs.empty()) return std::nullopt;
    Shape out = inputs[0];
    int64_t a = axis;
    if (a < 0) a += static_cast<int64_t>(out.size());
    if (a < 0 || a >= static_cast<int64_t>(out.size())) return std::nullopt;
    out[a] = 0;
    for (const auto& s : inputs) {
        if (s.size() != out.size()) return std::nullopt;
        for (size_t i = 0; i < s.size(); ++i) {
            if (static_cast<int64_t>(i) != a && s[i] != out[i]) return std::nullopt;
        }
        out[a] += s[a];
    }
    return out;
}

std::optional<Shape> infer_shape_conv_transpose2d(const Shape& input, const Shape& weights, const AttrMap& attrs) {
    if (input.size() != 4 || weights.size() != 4) return std::nullopt;
    int64_t N = input[0];
    int64_t H = input[2], W = input[3];
    int64_t C_out = weights[1];
    int64_t kH = weights[2], kW = weights[3];
    int64_t sH = 1, sW = 1, pH = 0, pW = 0, dH = 1, dW = 1, o_pad = 0;
    if (auto it = attrs.find("strides"); it != attrs.end() && std::holds_alternative<Shape>(it->second.value)) {
        auto s = std::get<Shape>(it->second.value);
        if (s.size() >= 2) { sH = s[0]; sW = s[1]; }
    }
    if (auto it = attrs.find("padding"); it != attrs.end() && std::holds_alternative<Shape>(it->second.value)) {
        auto p = std::get<Shape>(it->second.value);
        if (p.size() >= 2) { pH = p[0]; pW = p[1]; }
    }
    if (auto it = attrs.find("dilation"); it != attrs.end() && std::holds_alternative<Shape>(it->second.value)) {
        auto d = std::get<Shape>(it->second.value);
        if (d.size() >= 2) { dH = d[0]; dW = d[1]; }
    }
    if (auto it = attrs.find("output_padding"); it != attrs.end() && std::holds_alternative<Shape>(it->second.value)) {
        auto o = std::get<Shape>(it->second.value);
        if (!o.empty()) o_pad = o[0];
    }
    int64_t effective = dH * (kH - 1) + 1;
    int64_t OH = (H - 1) * sH - 2 * pH + effective + o_pad;
    int64_t OW = (W - 1) * sW - 2 * pW + dW * (kW - 1) + 1 + (o_pad > 0 ? o_pad - 1 : 0);
    if (pW > 0) OW = (W - 1) * sW - 2 * pW + effective;
    return Shape{N, C_out, OH, OW};
}

std::optional<Shape> infer_shape_global_avg_pool(const Shape& input) {
    if (input.size() < 2) return std::nullopt;
    Shape out = {input[0], input[1]};
    return out;
}

std::optional<Shape> infer_shape_flatten(const Shape& input) {
    if (input.empty()) return std::nullopt;
    int64_t N = input[0];
    int64_t total = 1;
    for (size_t i = 1; i < input.size(); ++i) total *= input[i];
    return Shape{N, total};
}

std::optional<Shape> infer_shape_linear(const Shape& input, int64_t out_features) {
    if (input.size() != 2) return std::nullopt;
    return Shape{input[0], out_features};
}

std::optional<Shape> infer_shape_reshape(const Shape& input, const Shape& target) {
    if (input.empty()) return std::nullopt;
    int64_t input_numel = 1;
    for (auto d : input) input_numel *= d;

    Shape resolved = target;
    int64_t known = 1;
    int64_t inferred_idx = -1;

    for (int64_t i = 0; i < static_cast<int64_t>(resolved.size()); ++i) {
        if (resolved[i] == -1) {
            if (inferred_idx >= 0) return std::nullopt;
            inferred_idx = i;
        } else if (resolved[i] == 0) {
            if (i < static_cast<int64_t>(input.size())) {
                resolved[i] = input[i];
                known *= resolved[i];
            } else {
                return std::nullopt;
            }
        } else {
            known *= resolved[i];
        }
    }

    if (inferred_idx >= 0) {
        if (input_numel % known != 0) return std::nullopt;
        resolved[inferred_idx] = input_numel / known;
    }

    int64_t total = 1;
    for (auto d : resolved) total *= d;
    if (total != input_numel) return std::nullopt;

    return resolved;
}

std::optional<Shape> infer_shape_matmul(const Shape& a, const Shape& b) {
    if (a.size() == 1 && b.size() == 1) {
        if (a[0] != b[0]) return std::nullopt;
        return Shape{};
    }
    if (a.size() >= 2 && b.size() >= 2) {
        if (a.back() != b[b.size() - 2]) return std::nullopt;
        Shape out = a;
        out.pop_back();
        out.push_back(b.back());
        return out;
    }
    return std::nullopt;
}

} // namespace fujin
