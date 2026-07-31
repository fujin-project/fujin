#include "reference_ops.h"
#include "core/ir/shape_inference.h"
#include <cstring>
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <limits>

namespace fujin {
namespace reference {

void conv2d(const Tensor& input, const Tensor& weights, const Tensor* bias, Tensor& output, const AttrMap& attrs) {
    auto in_shape = input.shape();
    auto w_shape = weights.shape();
    int64_t N = in_shape[0], C = in_shape[1], H = in_shape[2], W = in_shape[3];
    int64_t C_out = w_shape[0], kH = w_shape[2], kW = w_shape[3];
    int64_t sH = 1, sW = 1, pH = 0, pW = 0, dH = 1, dW = 1;
    auto g = attrs.find("strides");
    if (g != attrs.end() && std::holds_alternative<Shape>(g->second.value)) {
        auto s = std::get<Shape>(g->second.value);
        if (s.size() >= 2) { sH = s[0]; sW = s[1]; }
    }
    g = attrs.find("padding");
    if (g != attrs.end() && std::holds_alternative<Shape>(g->second.value)) {
        auto p = std::get<Shape>(g->second.value);
        if (p.size() >= 2) { pH = p[0]; pW = p[1]; }
    }
    g = attrs.find("dilation");
    if (g != attrs.end() && std::holds_alternative<Shape>(g->second.value)) {
        auto d = std::get<Shape>(g->second.value);
        if (d.size() >= 2) { dH = d[0]; dW = d[1]; }
    }
    g = attrs.find("auto_pad");
    if (g != attrs.end() && std::holds_alternative<std::string>(g->second.value)) {
        auto mode = std::get<std::string>(g->second.value);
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

    output.reshape({N, C_out, OH, OW});

    auto* inp = input.data<float>();
    auto* wgt = weights.data<float>();
    auto* out = output.data<float>();
    auto has_bias = bias != nullptr;
    auto bias_ptr = has_bias ? bias->data<float>() : nullptr;

    for (int64_t n = 0; n < N; ++n) {
        for (int64_t co = 0; co < C_out; ++co) {
            for (int64_t oh = 0; oh < OH; ++oh) {
                for (int64_t ow = 0; ow < OW; ++ow) {
                    float sum = 0.0f;
                    for (int64_t ci = 0; ci < C; ++ci) {
                        for (int64_t kh = 0; kh < kH; ++kh) {
                            for (int64_t kw = 0; kw < kW; ++kw) {
                                int64_t ih = oh * sH + kh * dH - pH;
                                int64_t iw = ow * sW + kw * dW - pW;
                                if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
                                    sum += inp[n * C * H * W + ci * H * W + ih * W + iw]
                                         * wgt[co * C * kH * kW + ci * kH * kW + kh * kW + kw];
                                }
                            }
                        }
                    }
                    if (has_bias) sum += bias_ptr[co];
                    out[n * C_out * OH * OW + co * OH * OW + oh * OW + ow] = sum;
                }
            }
        }
    }
}

void batch_norm(const Tensor& input, const Tensor& gamma, const Tensor& beta, const Tensor& mean, const Tensor& var, Tensor& output, double eps) {
    output.reshape(input.shape());
    int64_t N = input.shape()[0], C = input.shape()[1], H = input.shape()[2], W = input.shape()[3];
    auto* inp = input.data<float>();
    auto* g = gamma.data<float>();
    auto* b = beta.data<float>();
    auto* m = mean.data<float>();
    auto* v = var.data<float>();
    auto* out = output.data<float>();

    for (int64_t n = 0; n < N; ++n) {
        for (int64_t c = 0; c < C; ++c) {
            float mean_v = m[c];
            float inv_std = 1.0f / std::sqrt(v[c] + static_cast<float>(eps));
            float scale = g[c] * inv_std;
            float shift = b[c] - mean_v * scale;
            for (int64_t h = 0; h < H; ++h) {
                for (int64_t w = 0; w < W; ++w) {
                    int64_t idx = n * C * H * W + c * H * W + h * W + w;
                    out[idx] = inp[idx] * scale + shift;
                }
            }
        }
    }
}

void relu(const Tensor& input, Tensor& output) {
    output.reshape(input.shape());
    int64_t n = input.numel();
    auto* inp = input.data<float>();
    auto* out = output.data<float>();
    for (int64_t i = 0; i < n; ++i) {
        out[i] = inp[i] > 0 ? inp[i] : 0.0f;
    }
}

namespace {
std::vector<int64_t> broadcast_strides(const Shape& tensor_shape, std::size_t out_rank) {
    std::vector<int64_t> strides(out_rank, 0);
    std::size_t offset = out_rank - tensor_shape.size();
    int64_t stride = 1;
    for (std::size_t i = tensor_shape.size(); i-- > 0;) {
        std::size_t dim = offset + i;
        strides[dim] = (tensor_shape[i] > 1) ? stride : 0;
        stride *= tensor_shape[i];
    }
    return strides;
}
}

void add(const Tensor& a, const Tensor& b, Tensor& output) {
    auto out_shape = broadcast_shapes(a.shape(), b.shape());
    if (!out_shape) {
        throw std::invalid_argument("add: shapes are not broadcast-compatible");
    }
    output.reshape(*out_shape);
    int64_t n = shape_size(*out_shape);

    auto strides_a = broadcast_strides(a.shape(), out_shape->size());
    auto strides_b = broadcast_strides(b.shape(), out_shape->size());

    auto* pa = a.data<float>();
    auto* pb = b.data<float>();
    auto* out = output.data<float>();

    int64_t rank = static_cast<int64_t>(out_shape->size());
    for (int64_t i = 0; i < n; ++i) {
        int64_t rem = i;
        int64_t ia = 0;
        int64_t ib = 0;
        for (int64_t d = rank - 1; d >= 0; --d) {
            int64_t pos = rem % (*out_shape)[d];
            rem /= (*out_shape)[d];
            ia += pos * strides_a[d];
            ib += pos * strides_b[d];
        }
        out[i] = pa[ia] + pb[ib];
    }
}

void concat(const std::vector<const Tensor*>& inputs, Tensor& output, int64_t axis) {
    if (inputs.empty()) return;
    Shape out_shape = inputs[0]->shape();
    int64_t ax = axis;
    if (ax < 0) ax += static_cast<int64_t>(out_shape.size());
    out_shape[ax] = 0;
    for (auto* t : inputs) out_shape[ax] += t->shape()[ax];
    output.reshape(out_shape);

    auto* out_ptr = output.data<float>();
    int64_t inner = 1;
    for (int64_t i = ax + 1; i < static_cast<int64_t>(out_shape.size()); ++i) inner *= out_shape[i];
    int64_t outer = 1;
    for (int64_t i = 0; i < ax; ++i) outer *= out_shape[i];

    for (int64_t o = 0; o < outer; ++o) {
        int64_t offset = o * out_shape[ax] * inner;
        for (auto* t : inputs) {
            int64_t copy_size = t->shape()[ax] * inner;
            auto* src = t->data<float>() + o * t->shape()[ax] * inner;
            std::memcpy(out_ptr + offset, src, static_cast<std::size_t>(copy_size) * sizeof(float));
            offset += copy_size;
        }
    }
}

void conv_transpose2d(const Tensor& input, const Tensor& weights, const Tensor* bias, Tensor& output, const AttrMap& attrs) {
    auto in_shape = input.shape();
    auto w_shape = weights.shape();
    int64_t N = in_shape[0], C_in = in_shape[1], H = in_shape[2], W = in_shape[3];
    int64_t C_out = w_shape[1], kH = w_shape[2], kW = w_shape[3];
    int64_t sH = 1, sW = 1, pH = 0, pW = 0, dH = 1, dW = 1;
    if (auto g = attrs.find("strides"); g != attrs.end() && std::holds_alternative<Shape>(g->second.value)) {
        auto s = std::get<Shape>(g->second.value);
        if (s.size() >= 2) { sH = s[0]; sW = s[1]; }
    }
    if (auto g = attrs.find("padding"); g != attrs.end() && std::holds_alternative<Shape>(g->second.value)) {
        auto p = std::get<Shape>(g->second.value);
        if (p.size() >= 2) { pH = p[0]; pW = p[1]; }
    }
    if (auto g = attrs.find("dilation"); g != attrs.end() && std::holds_alternative<Shape>(g->second.value)) {
        auto d = std::get<Shape>(g->second.value);
        if (d.size() >= 2) { dH = d[0]; dW = d[1]; }
    }
    int64_t OH = (H - 1) * sH - 2 * pH + dH * (kH - 1) + 1;
    int64_t OW = (W - 1) * sW - 2 * pW + dW * (kW - 1) + 1;

    output.reshape({N, C_out, OH, OW});
    output.fill(0.0f);

    auto* inp = input.data<float>();
    auto* wgt = weights.data<float>();
    auto* out = output.data<float>();
    bool has_bias = bias != nullptr;
    auto* bias_ptr = has_bias ? bias->data<float>() : nullptr;

    for (int64_t n = 0; n < N; ++n) {
        for (int64_t ci = 0; ci < C_in; ++ci) {
            for (int64_t ih = 0; ih < H; ++ih) {
                for (int64_t iw = 0; iw < W; ++iw) {
                    float val = inp[n * C_in * H * W + ci * H * W + ih * W + iw];
                    for (int64_t kh = 0; kh < kH; ++kh) {
                        for (int64_t kw = 0; kw < kW; ++kw) {
                            int64_t oh = ih * sH + kh * dH - pH;
                            int64_t ow = iw * sW + kw * dW - pW;
                            if (oh >= 0 && oh < OH && ow >= 0 && ow < OW) {
                                for (int64_t co = 0; co < C_out; ++co) {
                                    out[n * C_out * OH * OW + co * OH * OW + oh * OW + ow] +=
                                        val * wgt[ci * C_out * kH * kW + co * kH * kW + kh * kW + kw];
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if (has_bias) {
        for (int64_t n = 0; n < N; ++n) {
            for (int64_t co = 0; co < C_out; ++co) {
                for (int64_t oh = 0; oh < OH; ++oh) {
                    for (int64_t ow = 0; ow < OW; ++ow) {
                        out[n * C_out * OH * OW + co * OH * OW + oh * OW + ow] += bias_ptr[co];
                    }
                }
            }
        }
    }
}

void global_avg_pool(const Tensor& input, Tensor& output) {
    auto in_shape = input.shape();
    int64_t N = in_shape[0], C = in_shape[1], H = in_shape[2], W = in_shape[3];
    output.reshape({N, C});
    auto* inp = input.data<float>();
    auto* out = output.data<float>();
    int64_t spatial = H * W;
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t c = 0; c < C; ++c) {
            float sum = 0.0f;
            for (int64_t h = 0; h < H; ++h) {
                for (int64_t w = 0; w < W; ++w) {
                    sum += inp[n * C * H * W + c * H * W + h * W + w];
                }
            }
            out[n * C + c] = sum / static_cast<float>(spatial);
        }
    }
}

void flatten(const Tensor& input, Tensor& output) {
    auto in_shape = input.shape();
    int64_t N = in_shape[0];
    int64_t total = 1;
    for (size_t i = 1; i < in_shape.size(); ++i) total *= in_shape[i];
    output.reshape({N, total});
    auto* inp = input.data<float>();
    auto* out = output.data<float>();
    std::memcpy(out, inp, static_cast<std::size_t>(input.bytes()));
}

void linear(const Tensor& input, const Tensor& weights, const Tensor* bias, Tensor& output) {
    auto in_shape = input.shape();
    auto w_shape = weights.shape();
    int64_t N = in_shape[0], in_features = in_shape[1];
    int64_t out_features = w_shape[0];
    output.reshape({N, out_features});

    auto* inp = input.data<float>();
    auto* wgt = weights.data<float>();
    auto* out = output.data<float>();
    bool has_bias = bias != nullptr;
    auto* bias_ptr = has_bias ? bias->data<float>() : nullptr;

    for (int64_t n = 0; n < N; ++n) {
        for (int64_t co = 0; co < out_features; ++co) {
            float sum = 0.0f;
            for (int64_t ci = 0; ci < in_features; ++ci) {
                sum += inp[n * in_features + ci] * wgt[co * in_features + ci];
            }
            if (has_bias) sum += bias_ptr[co];
            out[n * out_features + co] = sum;
        }
    }
}

void reshape(const Tensor& input, Tensor& output, const AttrMap& attrs) {
    auto it = attrs.find("shape");
    if (it == attrs.end() || !std::holds_alternative<Shape>(it->second.value)) {
        throw std::invalid_argument("reshape requires 'shape' attribute");
    }
    Shape target = std::get<Shape>(it->second.value);
    Shape input_shape = input.shape();
    for (int64_t i = 0; i < static_cast<int64_t>(target.size()) && i < static_cast<int64_t>(input_shape.size()); ++i) {
        if (target[i] == 0) target[i] = input_shape[i];
    }
    output.reshape(target);
    std::memcpy(output.data<float>(), input.data<float>(), static_cast<std::size_t>(input.bytes()));
}

void matmul(const Tensor& a, const Tensor& b, Tensor& output) {
    auto a_shape = a.shape();
    auto b_shape = b.shape();
    if (a_shape.size() != 2 || b_shape.size() != 2) {
        throw std::invalid_argument("matmul currently supports only 2D inputs");
    }
    int64_t M = a_shape[0], K = a_shape[1];
    if (K != b_shape[0]) {
        throw std::invalid_argument("matmul: inner dimensions mismatch");
    }
    int64_t N = b_shape[1];
    output.reshape({M, N});

    auto* pa = a.data<float>();
    auto* pb = b.data<float>();
    auto* out = output.data<float>();

    for (int64_t m = 0; m < M; ++m) {
        for (int64_t n = 0; n < N; ++n) {
            float sum = 0.0f;
            for (int64_t k = 0; k < K; ++k) {
                sum += pa[m * K + k] * pb[k * N + n];
            }
            out[m * N + n] = sum;
        }
    }
}

} // namespace reference
} // namespace fujin
