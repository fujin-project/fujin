#include <gtest/gtest.h>
#include "core/architectures/architecture_registry.h"
#include "core/architectures/unet2d.h"
#include "core/executor/executor.h"
#include "core/backend/cpu_backend.h"
#include "core/ir/shape_inference.h"

using namespace fujin;

TEST(UNetTest, BuildAndValidate) {
    Graph g = build_unet2d(3, 2, 64, 256, 256);
    EXPECT_TRUE(g.validate());
    EXPECT_FALSE(g.nodes().empty());
    EXPECT_FALSE(g.tensors().empty());
    EXPECT_TRUE(g.outputs().size() > 0);
    // Check output shape
    auto* out = *g.outputs().begin();
    EXPECT_EQ(out->shape(), (Shape{1, 2, 256, 256}));
}

TEST(UNetTest, ExecuteWithCPUBackend) {
    Graph g = build_unet2d(3, 2, 64, 256, 256);
    EXPECT_TRUE(g.validate());

    CPUBackend backend;
    Executor exec(g, backend);
    exec.prepare();

    // Fill all tensor data with small random values to verify no crash
    for (auto& tensor_ptr : g.tensors()) {
        auto& t = *tensor_ptr;
        if (t.numel() > 0) {
            auto* data = t.data<float>();
            for (int64_t i = 0; i < t.numel(); ++i) {
                data[i] = static_cast<float>(rand()) / RAND_MAX * 0.1f;
            }
        }
    }

    exec.run();

    // After execution, output tensor should have proper shape
    auto* out = *g.outputs().begin();
    EXPECT_EQ(out->shape(), (Shape{1, 2, 256, 256}));
    EXPECT_NO_THROW({
        auto* d = out->data<float>();
        (void)d;
    });
}

TEST(UNetTest, RegistryBuiltIn) {
    auto& reg = ArchitectureRegistry::global();
    EXPECT_TRUE(reg.has("unet2d"));

    Graph g = reg.create("unet2d");
    EXPECT_TRUE(g.validate());
}
