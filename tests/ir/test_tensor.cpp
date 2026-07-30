#include <gtest/gtest.h>
#include "core/ir/tensor.h"
#include "core/ir/types.h"

using namespace fujin;

TEST(TensorTest, Creation) {
    Tensor t({2, 3, 4, 5}, DataType::FP32, MemoryLayout::NHWC);
    EXPECT_EQ(t.shape(), (Shape{2, 3, 4, 5}));
    EXPECT_EQ(t.dtype(), DataType::FP32);
    EXPECT_EQ(t.layout(), MemoryLayout::NHWC);
    EXPECT_EQ(t.numel(), 2 * 3 * 4 * 5);
    EXPECT_EQ(t.bytes(), 2 * 3 * 4 * 5 * 4);
    EXPECT_TRUE(t.is_contiguous());
}

TEST(TensorTest, Fill) {
    Tensor t({2, 2});
    t.fill(3.0f);
    auto* data = t.data<float>();
    for (int64_t i = 0; i < 4; ++i) {
        EXPECT_FLOAT_EQ(data[i], 3.0f);
    }
}

TEST(TensorTest, Copy) {
    Tensor a({2, 3});
    a.fill(1.5f);
    Tensor b = a;
    EXPECT_EQ(b.shape(), a.shape());
    EXPECT_EQ(b.numel(), a.numel());
    auto* bp = b.data<float>();
    for (int64_t i = 0; i < 6; ++i) {
        EXPECT_FLOAT_EQ(bp[i], 1.5f);
    }
}

TEST(TensorTest, ToString) {
    Tensor t({1, 2});
    std::string s = t.to_string();
    EXPECT_FALSE(s.empty());
    EXPECT_NE(s.find("shape=["), std::string::npos);
}

TEST(TensorTest, Alignment) {
    Tensor t({100});
    auto* ptr = t.data<float>();
    auto addr = reinterpret_cast<std::uintptr_t>(ptr);
    EXPECT_EQ(addr % 32, 0);
}
