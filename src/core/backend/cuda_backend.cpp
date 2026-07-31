#include "cuda_backend.h"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <stdexcept>

namespace fujin {

extern void launch_relu_kernel(float* d_in, float* d_out, int64_t n, cudaStream_t stream);
extern void launch_add_kernel(float* d_a, float* d_b, float* d_out, int64_t n, cudaStream_t stream);
extern void launch_maxpool2d_kernel(float* d_in, float* d_out,
    int64_t N, int64_t C, int64_t H, int64_t W,
    int64_t kH, int64_t kW, int64_t sH, int64_t sW,
    int64_t pH, int64_t pW, int64_t dH, int64_t dW,
    cudaStream_t stream);
extern void launch_conv2d_naive(float* d_in, float* d_w, float* d_bias, float* d_out,
    int64_t N, int64_t C, int64_t H, int64_t W,
    int64_t C_out, int64_t kH, int64_t kW,
    int64_t sH, int64_t sW, int64_t pH, int64_t pW,
    int64_t OH, int64_t OW,
    cudaStream_t stream);

CUDABackend::CUDABackend() {
    cudaStreamCreate(reinterpret_cast<cudaStream_t*>(&stream_));
    cublasCreate_v2(reinterpret_cast<cublasHandle_t*>(&cublas_));
}

CUDABackend::~CUDABackend() {
    if (cublas_) cublasDestroy_v2(*reinterpret_cast<cublasHandle_t*>(&cublas_));
    if (stream_) cudaStreamDestroy(*reinterpret_cast<cudaStream_t*>(&stream_));
}

bool CUDABackend::supports(const Node& node) const {
    switch (node.op_type()) {
        case OpType::Relu:
        case OpType::Add:
        case OpType::MaxPool:
        case OpType::Conv2D:
        case OpType::Linear:
            return true;
        default:
            return false;
    }
}

cudaStream_t CUDABackend::stream() const {
    return *reinterpret_cast<cudaStream_t*>(stream_);
}

void CUDABackend::allocate_device_tensor(Tensor* t) {
    if (t->data<float>() == nullptr) return;
    float* device_ptr = nullptr;
    cudaMalloc(&device_ptr, static_cast<std::size_t>(t->bytes()));
    cudaMemcpy(device_ptr, t->data<float>(), static_cast<std::size_t>(t->bytes()), cudaMemcpyHostToDevice);
}

void CUDABackend::sync_and_copy_back(Tensor* /*t*/) {
    cudaStreamSynchronize(stream());
    throw std::runtime_error("unimplemented: device-to-host tensor map is not maintained");
}

void CUDABackend::execute(const Node& node) {
    auto op = node.op_type();
    auto& inputs = node.inputs();
    auto& outputs = node.outputs();
    (void)outputs;

    if (!has_device_tensors(inputs)) {
        throw std::runtime_error("unimplemented: input tensors are not migrated to the device");
    }

    switch (op) {
        case OpType::Relu: {
            launch_relu_kernel(nullptr, nullptr, inputs[0]->numel(), stream());
            break;
        }
        case OpType::Add: {
            launch_add_kernel(nullptr, nullptr, nullptr, inputs[0]->numel(), stream());
            break;
        }
        default:
            throw std::runtime_error("CUDABackend: unsupported op " + std::string(op_type_name(op)));
    }
}

bool CUDABackend::has_device_tensors(const std::vector<Tensor*>& tensors) const {
    return !tensors.empty();
}

} // namespace fujin
