#pragma once

#include "types.h"
#include <memory>
#include <cstring>
#include <iostream>
#include <iomanip>
#include <cassert>

namespace fujin {

class Tensor {
public:
    Tensor() = default;
    Tensor(Shape shape, DataType dtype = DataType::FP32, MemoryLayout layout = MemoryLayout::NCHW);

    Tensor(const Tensor& other);
    Tensor& operator=(const Tensor& other);
    Tensor(Tensor&& other) noexcept;
    ~Tensor();

    const Shape& shape() const { return shape_; }
    const Strides& strides() const { return strides_; }
    DataType dtype() const { return dtype_; }
    MemoryLayout layout() const { return layout_; }
    int64_t numel() const { return numel_; }
    int64_t bytes() const { return numel_ * static_cast<int64_t>(dtype_size(dtype_)); }

    bool is_contiguous() const;
    void reshape(const Shape& new_shape);

    template <typename T>
    T* data() { return static_cast<T*>(data_); }

    template <typename T>
    const T* data() const { return static_cast<const T*>(data_); }

    void fill(float value);
    std::string to_string() const;

private:
    Shape shape_;
    Strides strides_;
    DataType dtype_ = DataType::FP32;
    MemoryLayout layout_ = MemoryLayout::NCHW;
    int64_t numel_ = 0;
    void* data_ = nullptr;
    bool owns_data_ = false;

    void compute_strides();
    void allocate();
    void release();

    static size_t dtype_size(DataType dt) {
        switch (dt) {
            case DataType::FP32: return 4;
            case DataType::FP16: return 2;
            case DataType::INT8: return 1;
            case DataType::UINT8: return 1;
            default: return 4;
        }
    }
};

} // namespace fujin
