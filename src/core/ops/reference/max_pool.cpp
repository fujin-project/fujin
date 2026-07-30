#include "max_pool.h"
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <limits>

namespace fujin {
namespace reference {

static int64_t compute_maxpool_output_size(int64_t input_size, int64_t kernel, int64_t stride, int64_t padding, int64_t dilation, bool ceil_mode) {
    int64_t effective = dilation * (kernel - 1) + 1;
    int64_t out;
    if (ceil_mode) {
        out = static_cast<int64_t>(std::ceil((input_size + 2 * padding - effective) / static_cast<double>(stride))) + 1;
    } else {
        out = (input_size + 2 * padding - effective) / stride + 1;
    }
    return out;
}

void max_pool_2d(const Tensor& input, Tensor& output, const AttrMap& attrs) {
    auto shape = input.shape();
    if (shape.size() != 4) {
        throw std::invalid_argument("max_pool_2d requires 4D input (NCHW or NHWC)");
    }
    int64_t N = shape[0];
    int64_t C = shape[1];
    int64_t H = shape[2];
    int64_t W = shape[3];

    int64_t kH = 2, kW = 2, sH = 2, sW = 2;
    int64_t pad_h = 0, pad_w = 0;
    int64_t dil_h = 1, dil_w = 1;
    bool ceil_mode = false;

    if (auto it = attrs.find("kernel"); it != attrs.end() && std::holds_alternative<Shape>(it->second.value)) {
        auto& k = std::get<Shape>(it->second.value);
        if (k.size() >= 2) { kH = k[0]; kW = k[1]; }
    }
    if (auto it = attrs.find("strides"); it != attrs.end() && std::holds_alternative<Shape>(it->second.value)) {
        auto& s = std::get<Shape>(it->second.value);
        if (s.size() >= 2) { sH = s[0]; sW = s[1]; }
    }
    if (auto it = attrs.find("padding"); it != attrs.end() && std::holds_alternative<Shape>(it->second.value)) {
        auto& p = std::get<Shape>(it->second.value);
        if (p.size() >= 2) { pad_h = p[0]; pad_w = p[1]; }
    }
    if (auto it = attrs.find("dilation"); it != attrs.end() && std::holds_alternative<Shape>(it->second.value)) {
        auto& d = std::get<Shape>(it->second.value);
        if (d.size() >= 2) { dil_h = d[0]; dil_w = d[1]; }
    }
    if (auto it = attrs.find("ceil_mode"); it != attrs.end() && std::holds_alternative<bool>(it->second.value)) {
        ceil_mode = std::get<bool>(it->second.value);
    }

    int64_t OH = compute_maxpool_output_size(H, kH, sH, pad_h, dil_h, ceil_mode);
    int64_t OW = compute_maxpool_output_size(W, kW, sW, pad_w, dil_w, ceil_mode);

    // output shape assumed already allocated as N x C x OH x OW
    // simple loop
    auto* in_ptr = input.data<float>();
    auto* out_ptr = output.data<float>();

    for (int64_t n = 0; n < N; ++n) {
        for (int64_t c = 0; c < C; ++c) {
            for (int64_t oh = 0; oh < OH; ++oh) {
                for (int64_t ow = 0; ow < OW; ++ow) {
                    float max_val = -std::numeric_limits<float>::infinity();
                    for (int64_t kh = 0; kh < kH; ++kh) {
                        for (int64_t kw = 0; kw < kW; ++kw) {
                            int64_t ih = oh * sH + kh * dil_h - pad_h;
                            int64_t iw = ow * sW + kw * dil_w - pad_w;
                            if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
                                float val = in_ptr[n * C * H * W + c * H * W + ih * W + iw];
                                max_val = std::max(max_val, val);
                            }
                        }
                    }
                    out_ptr[n * C * OH * OW + c * OH * OW + oh * OW + ow] = max_val;
                }
            }
        }
    }
}

void max_pool_3d(const Tensor& input, Tensor& output, const AttrMap& attrs) {
    (void)input;
    (void)output;
    (void)attrs;
    // placeholder
}

} // namespace reference
} // namespace fujin
