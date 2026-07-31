#include "core/backends/onnxruntime_interop/onnx_importer.h"
#include "core/backend/cpu_backend.h"
#include "core/executor/executor.h"
#include <gtest/gtest.h>
#include <cmath>
#include <algorithm>
#include <numeric>

#ifdef FUJIN_HAS_ONNXRUNTIME
#include <onnxruntime_cxx_api.h>
#endif

using namespace fujin;

TEST(MNISTEndToEndTest, LoadAndValidate) {
    ONNXImporter imp;
    Graph g = imp.load("tests/models/mnist-8.onnx");
    EXPECT_TRUE(g.validate());
    EXPECT_GT(g.nodes().size(), 0);
    EXPECT_GT(g.tensors().size(), 0);
    EXPECT_EQ(g.outputs().size(), 1);
    auto* out = *g.outputs().begin();
    EXPECT_EQ(out->shape().size(), 2);
    EXPECT_EQ(out->shape()[0], 1);
    EXPECT_EQ(out->shape()[1], 10);
}

TEST(MNISTEndToEndTest, ExecuteWithCPUBackend) {
    ONNXImporter imp;
    Graph g = imp.load("tests/models/mnist-8.onnx");
    ASSERT_TRUE(g.validate());

    CPUBackend backend;
    Executor exec(g, backend);
    exec.prepare();

    // Fill all tensors with zeros
    for (auto& t : g.tensors()) {
        t->fill(0.0f);
    }

    EXPECT_NO_THROW(exec.run());

    auto* out = *g.outputs().begin();
    ASSERT_NE(out, nullptr);
    EXPECT_EQ(out->numel(), 10);

    float* data = out->data<float>();
    for (int64_t i = 0; i < out->numel(); ++i) {
        EXPECT_TRUE(std::isfinite(data[i]));
    }
}

#ifdef FUJIN_HAS_ONNXRUNTIME
TEST(MNISTEndToEndTest, CompareWithONNXRuntime) {
    // Run Fujin
    ONNXImporter imp;
    Graph g = imp.load("tests/models/mnist-8.onnx");
    ASSERT_TRUE(g.validate());

    CPUBackend backend;
    Executor exec(g, backend);
    exec.prepare();

    for (auto& t : g.tensors()) {
        t->fill(0.0f);
    }
    exec.run();

    auto* fujin_out = *g.outputs().begin();
    float* fujin_data = fujin_out->data<float>();

    // Run ONNX Runtime
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "test");
    Ort::SessionOptions session_options;
    session_options.SetIntraOpNumThreads(1);

    Ort::Session session(env, ORT_TSTR("tests/models/mnist-8.onnx"), session_options);

    Ort::AllocatorWithDefaultOptions allocator;

    // Input shape
    std::vector<int64_t> input_shape = {1, 1, 28, 28};
    size_t input_size = 1 * 1 * 28 * 28;
    std::vector<float> input_data(input_size, 0.0f);

    auto memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        memory_info, input_data.data(), input_size, input_shape.data(), input_shape.size());

    const char* input_names[] = {"Input3"};
    const char* output_names[] = {"Plus214_Output_0"};

    auto output_tensors = session.Run(Ort::RunOptions{nullptr},
                                      input_names, &input_tensor, 1,
                                      output_names, 1);

    float* ort_data = output_tensors[0].GetTensorMutableData<float>();
    auto ort_shape = output_tensors[0].GetTensorTypeAndShapeInfo().GetShape();

    EXPECT_EQ(ort_shape.size(), 2);
    EXPECT_EQ(ort_shape[0], 1);
    EXPECT_EQ(ort_shape[1], 10);

    // Compare with combined tolerance: |a - b| <= atol + rtol * |b|
    double rtol = 1e-4;
    double atol = 1e-5;
    for (int64_t i = 0; i < 10; ++i) {
        double a = fujin_data[i];
        double b = ort_data[i];
        double tol = atol + rtol * std::abs(b);
        EXPECT_NEAR(a, b, tol) << " at index " << i
                               << " Fujin=" << a << " ORT=" << b;
    }
}
#endif
