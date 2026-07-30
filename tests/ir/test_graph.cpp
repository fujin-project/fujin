#include <gtest/gtest.h>
#include "core/ir/graph.h"

using namespace fujin;

TEST(GraphTest, BuildDAG) {
    Graph g;
    auto* t1 = g.add_tensor({2, 3});
    auto* t2 = g.add_tensor({3, 4});
    auto* t3 = g.add_tensor({2, 4});

    auto* n1 = g.add_node(OpType::Input);
    n1->add_output(t1);

    auto* n2 = g.add_node(OpType::Input);
    n2->add_output(t2);

    auto* n3 = g.add_node(OpType::MatMul);
    n3->add_input(t1);
    n3->add_input(t2);
    n3->add_output(t3);

    EXPECT_TRUE(g.validate());
    auto sorted = g.topological_sort();
    EXPECT_EQ(sorted.size(), 3);
}

TEST(GraphTest, CycleDetection) {
    Graph g;
    auto* t1 = g.add_tensor({1});
    auto* t2 = g.add_tensor({1});
    auto* n1 = g.add_node(OpType::Add);
    auto* n2 = g.add_node(OpType::Mul);

    // n1 -> t1 -> n2
    n1->add_output(t1);
    n2->add_input(t1);
    // n2 -> t2 -> n1 (creates cycle)
    n2->add_output(t2);
    n1->add_input(t2);

    EXPECT_FALSE(g.validate());
}

TEST(GraphTest, TopologicalSort) {
    Graph g;
    auto* A = g.add_tensor({1});
    auto* B = g.add_tensor({1});
    auto* C = g.add_tensor({1});

    auto* n1 = g.add_node(OpType::Input);
    n1->add_output(A);

    auto* n2 = g.add_node(OpType::Relu);
    n2->add_input(A);
    n2->add_output(B);

    auto* n3 = g.add_node(OpType::Add);
    n3->add_input(B);
    n3->add_output(C);

    auto sorted = g.topological_sort();
    ASSERT_EQ(sorted.size(), 3);
    EXPECT_EQ(sorted[0]->op_type(), OpType::Input);
    EXPECT_EQ(sorted[1]->op_type(), OpType::Relu);
    EXPECT_EQ(sorted[2]->op_type(), OpType::Add);
}
