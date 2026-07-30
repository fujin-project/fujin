#include <cuda_runtime.h>
#include <cstdint>

namespace fujin {

__global__ void relu_kernel(const float* __restrict__ in, float* __restrict__ out, int64_t n) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float v = in[idx];
        out[idx] = v > 0 ? v : 0;
    }
}

void launch_relu_kernel(float* d_in, float* d_out, int64_t n, cudaStream_t stream) {
    int block = 256;
    int grid = static_cast<int>((n + block - 1) / block);
    relu_kernel<<<grid, block, 0, stream>>>(d_in, d_out, n);
}

__global__ void add_kernel(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out, int64_t n) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = a[idx] + b[idx];
    }
}

void launch_add_kernel(float* d_a, float* d_b, float* d_out, int64_t n, cudaStream_t stream) {
    int block = 256;
    int grid = static_cast<int>((n + block - 1) / block);
    add_kernel<<<grid, block, 0, stream>>>(d_a, d_b, d_out, n);
}

} // namespace fujin
