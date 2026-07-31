#pragma once

#include "backend.h"
#include <cuda_runtime.h>
#include <vector>

namespace fujin {

class CUDABackend : public Backend {
public:
    CUDABackend();
    ~CUDABackend() override;

    bool supports(const Node& node) const override;
    void execute(const Node& node) override;
    std::string name() const override { return "CUDA"; }

private:
    void* stream_ = nullptr; // cudaStream_t
    void* cublas_ = nullptr; // cublasHandle_t

    cudaStream_t stream() const;
    bool has_device_tensors(const std::vector<Tensor*>& tensors) const;
    void allocate_device_tensor(Tensor* t);
    void sync_and_copy_back(Tensor* t);
};

} // namespace fujin
