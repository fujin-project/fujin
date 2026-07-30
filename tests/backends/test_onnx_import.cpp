#include <gtest/gtest.h>
#include "core/backends/onnxruntime_interop/onnx_importer.h"

using namespace fujin;

TEST(ONNXImportTest, LoadMNIST) {
    ONNXImporter imp;
    Graph g = imp.load("tests/models/mnist-8.onnx");
    EXPECT_TRUE(g.validate());
    EXPECT_GT(g.nodes().size(), 0);
    EXPECT_GT(g.tensors().size(), 0);
    EXPECT_GT(g.outputs().size(), 0);

    // check output shape (1, 10) for MNIST classification
    auto* out = *g.outputs().begin();
    EXPECT_EQ(out->shape().size(), 2);
    EXPECT_EQ(out->shape()[0], 1);
    EXPECT_EQ(out->shape()[1], 10);
}
