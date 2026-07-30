#include <gtest/gtest.h>
#include "core/ir/tensor.h"
#include "core/ir/node.h"
#include "core/ops/reference/max_pool.h"

using namespace fujin;

TEST(MaxPoolTest, Simple2D) {
    Tensor input({1, 1, 4, 4}, DataType::FP32, MemoryLayout::NCHW);
    auto* inp = input.data<float>();
    // fill 4x4 grid
    float vals[16] = {
        1, 2, 3, 4,
        5, 6, 7, 8,
        9, 10, 11, 12,
        13, 14, 15, 16
    };
    for (int i = 0; i < 16; ++i) inp[i] = vals[i];

    Tensor output({1, 1, 2, 2}, DataType::FP32, MemoryLayout::NCHW);

    AttrMap attrs;
    attrs["kernel"]  = Attr{Shape{2, 2}};
    attrs["strides"] = Attr{Shape{2, 2}};
    attrs["padding"] = Attr{Shape{0, 0}};
    attrs["dilation"] = Attr{Shape{1, 1}};
    attrs["ceil_mode"] = Attr{false};

    reference::max_pool_2d(input, output, attrs);

    auto* out = output.data<float>();
    EXPECT_FLOAT_EQ(out[0], 6.0f);   // max(1,2,5,6)
    EXPECT_FLOAT_EQ(out[1], 8.0f);   // max(3,4,7,8)
    EXPECT_FLOAT_EQ(out[2], 14.0f);  // max(9,10,13,14)
    EXPECT_FLOAT_EQ(out[3], 16.0f);  // max(11,12,15,16)
}

TEST(MaxPoolTest, WithPadding) {
    Tensor input({1, 1, 3, 3}, DataType::FP32, MemoryLayout::NCHW);
    auto* inp = input.data<float>();
    for (int i = 0; i < 9; ++i) inp[i] = static_cast<float>(i + 1);

    Tensor output({1, 1, 3, 3}, DataType::FP32, MemoryLayout::NCHW);

    AttrMap attrs;
    attrs["kernel"]  = Attr{Shape{2, 2}};
    attrs["strides"] = Attr{Shape{1, 1}};
    attrs["padding"] = Attr{Shape{0, 0}};
    attrs["dilation"] = Attr{Shape{1, 1}};
    attrs["ceil_mode"] = Attr{false};

    reference::max_pool_2d(input, output, attrs);

    auto* out = output.data<float>();
    EXPECT_FLOAT_EQ(out[0], 5.0f);
}
