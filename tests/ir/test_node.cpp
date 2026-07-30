#include <gtest/gtest.h>
#include "core/ir/node.h"
#include "core/ir/tensor.h"

using namespace fujin;

TEST(NodeTest, Create) {
    Node n(OpType::Add);
    EXPECT_EQ(n.op_type(), OpType::Add);
    EXPECT_EQ(n.inputs().size(), 0);
    EXPECT_EQ(n.outputs().size(), 0);
}

TEST(NodeTest, Attrs) {
    AttrMap attrs;
    attrs["stride"] = Attr{int64_t(2)};
    attrs["padding"] = Attr{Shape{1, 1}};
    Node n(OpType::MaxPool, attrs);
    EXPECT_EQ(n.op_type(), OpType::MaxPool);
    auto it = n.attrs().find("stride");
    ASSERT_NE(it, n.attrs().end());
    EXPECT_EQ(std::get<int64_t>(it->second.value), 2);
}

TEST(NodeTest, ConnectTensors) {
    Node n(OpType::Relu);
    Tensor t({4, 4});
    n.add_input(&t);
    EXPECT_EQ(n.inputs().size(), 1);
    EXPECT_EQ(n.inputs()[0], &t);

    Tensor out({4, 4});
    n.add_output(&out);
    EXPECT_EQ(n.outputs().size(), 1);
}
