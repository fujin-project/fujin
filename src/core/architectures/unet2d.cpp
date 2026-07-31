#include "unet2d.h"
#include "architecture_registry.h"
#include "core/ir/types.h"
#include <stdexcept>

namespace fujin {

namespace {

constexpr int64_t kSpatialScale = 16;

AttrMap conv_attrs(int64_t sH, int64_t sW, int64_t pH, int64_t pW) {
    AttrMap a;
    a["strides"]  = Attr{Shape{sH, sW}};
    a["padding"]  = Attr{Shape{pH, pW}};
    a["dilation"] = Attr{Shape{1, 1}};
    return a;
}

AttrMap maxpool_attrs(int64_t k, int64_t s) {
    AttrMap a;
    a["kernel"]  = Attr{Shape{k, k}};
    a["strides"] = Attr{Shape{s, s}};
    a["padding"] = Attr{Shape{0, 0}};
    a["dilation"] = Attr{Shape{1, 1}};
    return a;
}

Tensor* add_conv_tensors(Graph& g, Tensor* input, int64_t in_c, int64_t out_c, int64_t k, int64_t s, int64_t p) {
    auto* w = g.add_tensor({out_c, in_c, k, k});
    w->fill(0.01f);
    auto* b = g.add_tensor({out_c});
    b->fill(0.0f);
    auto* t = g.add_tensor(Shape{input->shape()[0], out_c, input->shape()[2], input->shape()[3]});
    auto* n = g.add_node(OpType::Conv2D, conv_attrs(s, s, p, p));
    n->add_input(input);
    n->add_input(w);
    n->add_input(b);
    n->add_output(t);
    return t;
}

Tensor* add_batchnorm_tensors(Graph& g, Tensor* input, int64_t channels) {
    auto* gamma = g.add_tensor({channels});
    gamma->fill(1.0f);
    auto* beta = g.add_tensor({channels});
    beta->fill(0.0f);
    auto* mean = g.add_tensor({channels});
    mean->fill(0.0f);
    auto* var = g.add_tensor({channels});
    var->fill(1.0f);
    auto* t = g.add_tensor(Shape{input->shape()[0], channels, input->shape()[2], input->shape()[3]});
    auto* n = g.add_node(OpType::BatchNorm);
    n->add_input(input);
    n->add_input(gamma);
    n->add_input(beta);
    n->add_input(mean);
    n->add_input(var);
    n->add_output(t);
    return t;
}

Tensor* add_relu(Graph& g, Tensor* input, int64_t channels) {
    auto* t = g.add_tensor(Shape{input->shape()[0], channels, input->shape()[2], input->shape()[3]});
    auto* n = g.add_node(OpType::Relu);
    n->add_input(input);
    n->add_output(t);
    return t;
}

Tensor* add_conv_block(Graph& g, Tensor* input, int64_t in_c, int64_t out_c, int64_t k, int64_t s, int64_t p) {
    Tensor* conv_out = add_conv_tensors(g, input, in_c, out_c, k, s, p);
    Tensor* bn_out = add_batchnorm_tensors(g, conv_out, out_c);
    return add_relu(g, bn_out, out_c);
}

Tensor* add_maxpool(Graph& g, Tensor* input, const Shape& output_shape) {
    auto* t = g.add_tensor(output_shape);
    auto* n = g.add_node(OpType::MaxPool, maxpool_attrs(2, 2));
    n->add_input(input);
    n->add_output(t);
    return t;
}

Tensor* add_conv_transpose(Graph& g, Tensor* input, int64_t in_c, int64_t out_c, const Shape& output_shape) {
    auto* w = g.add_tensor({in_c, out_c, 2, 2});
    w->fill(0.01f);
    auto* b = g.add_tensor({out_c});
    b->fill(0.0f);
    auto* t = g.add_tensor(output_shape);
    auto* n = g.add_node(OpType::ConvTranspose2D, conv_attrs(2, 2, 0, 0));
    n->add_input(input);
    n->add_input(w);
    n->add_input(b);
    n->add_output(t);
    return t;
}

Tensor* add_concat(Graph& g, Tensor* a, Tensor* b, const Shape& output_shape) {
    auto* t = g.add_tensor(output_shape);
    AttrMap attrs;
    attrs["axis"] = Attr{int64_t{1}};
    auto* n = g.add_node(OpType::Concat, attrs);
    n->add_input(a);
    n->add_input(b);
    n->add_output(t);
    return t;
}

struct EncoderOutput {
    Tensor* bottleneck_input;
    std::vector<Tensor*> skip_connections;
};

EncoderOutput build_encoder(Graph& g, Tensor* input, int64_t in_channels, int64_t base_channels) {
    Tensor* e1 = add_conv_block(g, input, in_channels, base_channels, 3, 1, 1);
    Tensor* e2 = add_conv_block(g, e1, base_channels, base_channels, 3, 1, 1);
    Tensor* pool1 = add_maxpool(g, e2, Shape{1, base_channels, 128, 128});

    Tensor* e3 = add_conv_block(g, pool1, base_channels, base_channels * 2, 3, 1, 1);
    Tensor* e4 = add_conv_block(g, e3, base_channels * 2, base_channels * 2, 3, 1, 1);
    Tensor* pool2 = add_maxpool(g, e4, Shape{1, base_channels * 2, 64, 64});

    Tensor* e5 = add_conv_block(g, pool2, base_channels * 2, base_channels * 4, 3, 1, 1);
    Tensor* e6 = add_conv_block(g, e5, base_channels * 4, base_channels * 4, 3, 1, 1);
    Tensor* pool3 = add_maxpool(g, e6, Shape{1, base_channels * 4, 32, 32});

    return {pool3, {e6, e4, e2}};
}

Tensor* build_bottleneck(Graph& g, Tensor* pool3, int64_t base_channels) {
    Tensor* b1 = add_conv_block(g, pool3, base_channels * 4, base_channels * 8, 3, 1, 1);
    return add_conv_block(g, b1, base_channels * 8, base_channels * 8, 3, 1, 1);
}

Tensor* build_decoder_stage(Graph& g, Tensor* input, const std::vector<Tensor*>& skip_connections, int64_t base_channels, int64_t stage_index) {
    int64_t half = 1;
    for (int64_t i = 0; i < stage_index; ++i) half *= 2;

    int64_t up_in = base_channels * 8 / half;
    int64_t up_out = up_in / 2;

    Tensor* up = add_conv_transpose(g, input, up_in, up_out, Shape{1, up_out, 64 * half, 64 * half});
    Tensor* cat = add_concat(g, up, skip_connections[stage_index], Shape{1, up_out * 2, 64 * half, 64 * half});
    Tensor* d1 = add_conv_block(g, cat, up_out * 2, up_out, 3, 1, 1);
    return add_conv_block(g, d1, up_out, up_out, 3, 1, 1);
}

Tensor* build_output_conv(Graph& g, Tensor* decoder_output, int64_t base_channels, int64_t out_channels) {
    auto* w = g.add_tensor({out_channels, base_channels, 1, 1});
    w->fill(0.01f);
    auto* b = g.add_tensor({out_channels});
    b->fill(0.0f);
    auto* t = g.add_tensor(Shape{1, out_channels, 256, 256});
    auto* n = g.add_node(OpType::Conv2D, conv_attrs(1, 1, 0, 0));
    n->add_input(decoder_output);
    n->add_input(w);
    n->add_input(b);
    n->add_output(t);
    return t;
}

} // namespace

Graph build_unet2d(int64_t in_channels, int64_t out_channels, int64_t base_channels, int64_t /*height*/, int64_t /*width*/) {
    Graph g;
    auto* input = g.add_tensor(Shape{1, in_channels, 256, 256});
    if (input->shape()[2] % kSpatialScale != 0) {
        throw std::invalid_argument("UNet2D input height must be divisible by 16");
    }

    EncoderOutput encoder = build_encoder(g, input, in_channels, base_channels);
    Tensor* bottleneck = build_bottleneck(g, encoder.bottleneck_input, base_channels);
    Tensor* decoder = bottleneck;
    for (int64_t stage = 0; stage < 3; ++stage) {
        decoder = build_decoder_stage(g, decoder, encoder.skip_connections, base_channels, stage);
    }
    Tensor* output = build_output_conv(g, decoder, base_channels, out_channels);

    g.mark_output(output);
    return g;
}

namespace {
bool unet_registered = []() {
    ArchitectureRegistry::global().register_builder("unet2d", []() { return build_unet2d(); });
    return true;
}();
} // namespace

} // namespace fujin
