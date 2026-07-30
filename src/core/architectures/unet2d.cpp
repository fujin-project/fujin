#include "unet2d.h"
#include "architecture_registry.h"
#include "core/ir/types.h"
#include <stdexcept>

namespace fujin {

static AttrMap conv_attrs(int64_t sH, int64_t sW, int64_t pH, int64_t pW) {
    AttrMap a;
    a["strides"]  = Attr{Shape{sH, sW}};
    a["padding"]  = Attr{Shape{pH, pW}};
    a["dilation"] = Attr{Shape{1, 1}};
    return a;
}

static AttrMap maxpool_attrs(int64_t k, int64_t s) {
    AttrMap a;
    a["kernel"]  = Attr{Shape{k, k}};
    a["strides"] = Attr{Shape{s, s}};
    a["padding"] = Attr{Shape{0, 0}};
    a["dilation"] = Attr{Shape{1, 1}};
    return a;
}

Graph build_unet2d(int64_t in_channels, int64_t out_channels, int64_t base_channels, int64_t /*height*/, int64_t /*width*/) {
    Graph g;

    // For simplicity, we fix height/width and compute shapes manually.
    // The UNet requires input divisible by 16.

    // Helper: add a conv block (Conv2D + BN + ReLU)
    auto conv_block = [&](Tensor* input, int64_t in_c, int64_t out_c, int64_t k, int64_t s, int64_t p) -> Tensor* {
        auto* w0 = g.add_tensor({out_c, in_c, k, k});
        w0->fill(0.01f);
        auto* b0 = g.add_tensor({out_c});
        b0->fill(0.0f);
        auto* t0 = g.add_tensor(Shape{input->shape()[0], out_c, input->shape()[2], input->shape()[3]});
        auto* n0 = g.add_node(OpType::Conv2D, conv_attrs(s, s, p, p));
        n0->add_input(input);
        n0->add_input(w0);
        n0->add_input(b0);
        n0->add_output(t0);

        auto* gamma = g.add_tensor({out_c});
        gamma->fill(1.0f);
        auto* beta = g.add_tensor({out_c});
        beta->fill(0.0f);
        auto* mean = g.add_tensor({out_c});
        mean->fill(0.0f);
        auto* var = g.add_tensor({out_c});
        var->fill(1.0f);
        auto* t1 = g.add_tensor(Shape{input->shape()[0], out_c, input->shape()[2], input->shape()[3]});
        auto* n1 = g.add_node(OpType::BatchNorm);
        n1->add_input(t0);
        n1->add_input(gamma);
        n1->add_input(beta);
        n1->add_input(mean);
        n1->add_input(var);
        n1->add_output(t1);

        auto* relu_out = g.add_tensor(Shape{input->shape()[0], out_c, input->shape()[2], input->shape()[3]});
        auto* nrelu = g.add_node(OpType::Relu);
        nrelu->add_input(t1);
        nrelu->add_output(relu_out);

        return relu_out;
    };

    // Input tensor
    auto* input = g.add_tensor(Shape{1, in_channels, 256, 256});

    // Encoder (contracting)
    // Stage 0: 3 -> 64
    auto* e1 = conv_block(input, in_channels, base_channels, 3, 1, 1);
    auto* e2 = conv_block(e1, base_channels, base_channels, 3, 1, 1);
    // e2 is saved for skip

    Tensor* pool1 = nullptr;
    {
        auto* tpool = g.add_tensor(Shape{1, base_channels, 128, 128});
        auto* n = g.add_node(OpType::MaxPool, maxpool_attrs(2, 2));
        n->add_input(e2);
        n->add_output(tpool);
        pool1 = tpool;
    }

    // Stage 1: 64 -> 128
    auto* e3 = conv_block(pool1, base_channels, base_channels * 2, 3, 1, 1);
    auto* e4 = conv_block(e3, base_channels * 2, base_channels * 2, 3, 1, 1);
    Tensor* pool2 = nullptr;
    {
        auto* tpool = g.add_tensor(Shape{1, base_channels * 2, 64, 64});
        auto* n = g.add_node(OpType::MaxPool, maxpool_attrs(2, 2));
        n->add_input(e4);
        n->add_output(tpool);
        pool2 = tpool;
    }

    // Stage 2: 128 -> 256
    auto* e5 = conv_block(pool2, base_channels * 2, base_channels * 4, 3, 1, 1);
    auto* e6 = conv_block(e5, base_channels * 4, base_channels * 4, 3, 1, 1);
    auto* pool3 = g.add_tensor(Shape{1, base_channels * 4, 32, 32});
    {
        auto* n = g.add_node(OpType::MaxPool, maxpool_attrs(2, 2));
        n->add_input(e6);
        n->add_output(pool3);
    }

    // Bottleneck
    auto* b1 = conv_block(pool3, base_channels * 4, base_channels * 8, 3, 1, 1);
    auto* b2 = conv_block(b1, base_channels * 8, base_channels * 8, 3, 1, 1);

    // Decoder (expanding)
    // Stage 3: 512 -> 256
    auto* up1_w = g.add_tensor({base_channels * 8, base_channels * 4, 2, 2});
    up1_w->fill(0.01f);
    auto* up1_b = g.add_tensor({base_channels * 4});
    up1_b->fill(0.0f);
    auto* up1_t = g.add_tensor(Shape{1, base_channels * 4, 64, 64});
    {
        auto* n = g.add_node(OpType::ConvTranspose2D, conv_attrs(2, 2, 0, 0));
        n->add_input(b2);
        n->add_input(up1_w);
        n->add_input(up1_b);
        n->add_output(up1_t);
    }

    // Concat with e6
    auto* cat1 = g.add_tensor(Shape{1, base_channels * 8, 64, 64});
    {
        AttrMap a;
        a["axis"] = Attr{int64_t{1}};
        auto* n = g.add_node(OpType::Concat, a);
        n->add_input(up1_t);
        n->add_input(e6);
        n->add_output(cat1);
    }

    auto* d1 = conv_block(cat1, base_channels * 8, base_channels * 4, 3, 1, 1);
    auto* d2 = conv_block(d1, base_channels * 4, base_channels * 4, 3, 1, 1);

    // Stage 2: 256 -> 128
    auto* up2_w = g.add_tensor({base_channels * 4, base_channels * 2, 2, 2});
    up2_w->fill(0.01f);
    auto* up2_b = g.add_tensor({base_channels * 2});
    up2_b->fill(0.0f);
    auto* up2_t = g.add_tensor(Shape{1, base_channels * 2, 128, 128});
    {
        auto* n = g.add_node(OpType::ConvTranspose2D, conv_attrs(2, 2, 0, 0));
        n->add_input(d2);
        n->add_input(up2_w);
        n->add_input(up2_b);
        n->add_output(up2_t);
    }

    // Concat with e4
    auto* cat2 = g.add_tensor(Shape{1, base_channels * 4, 128, 128});
    {
        AttrMap a;
        a["axis"] = Attr{int64_t{1}};
        auto* n = g.add_node(OpType::Concat, a);
        n->add_input(up2_t);
        n->add_input(e4);
        n->add_output(cat2);
    }

    auto* d3 = conv_block(cat2, base_channels * 4, base_channels * 2, 3, 1, 1);
    auto* d4 = conv_block(d3, base_channels * 2, base_channels * 2, 3, 1, 1);

    // Stage 1: 128 -> 64
    auto* up3_w = g.add_tensor({base_channels * 2, base_channels, 2, 2});
    up3_w->fill(0.01f);
    auto* up3_b = g.add_tensor({base_channels});
    up3_b->fill(0.0f);
    auto* up3_t = g.add_tensor(Shape{1, base_channels, 256, 256});
    {
        auto* n = g.add_node(OpType::ConvTranspose2D, conv_attrs(2, 2, 0, 0));
        n->add_input(d4);
        n->add_input(up3_w);
        n->add_input(up3_b);
        n->add_output(up3_t);
    }

    // Concat with e2
    auto* cat3 = g.add_tensor(Shape{1, base_channels * 2, 256, 256});
    {
        AttrMap a;
        a["axis"] = Attr{int64_t{1}};
        auto* n = g.add_node(OpType::Concat, a);
        n->add_input(up3_t);
        n->add_input(e2);
        n->add_output(cat3);
    }

    auto* d5 = conv_block(cat3, base_channels * 2, base_channels, 3, 1, 1);
    auto* d6 = conv_block(d5, base_channels, base_channels, 3, 1, 1);

    // Output 1x1 conv
    auto* out_w = g.add_tensor({out_channels, base_channels, 1, 1});
    out_w->fill(0.01f);
    auto* out_b = g.add_tensor({out_channels});
    out_b->fill(0.0f);
    auto* out_t = g.add_tensor(Shape{1, out_channels, 256, 256});
    {
        auto* n = g.add_node(OpType::Conv2D, conv_attrs(1, 1, 0, 0));
        n->add_input(d6);
        n->add_input(out_w);
        n->add_input(out_b);
        n->add_output(out_t);
    }

    g.mark_output(out_t);
    return g;
}

namespace {
bool unet_registered = []() {
    ArchitectureRegistry::global().register_builder("unet2d", []() { return build_unet2d(); });
    return true;
}();
} // namespace

} // namespace fujin
