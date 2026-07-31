#include "tensor.h"
#include <cstring>
#include <sstream>
#include <iomanip>
#include <stdexcept>

namespace fujin {

Tensor::Tensor(Shape shape, DataType dtype, MemoryLayout layout)
    : shape_(std::move(shape))
    , dtype_(dtype)
    , layout_(layout)
{
    compute_strides();
    allocate();
}

Tensor::Tensor(const Tensor& other)
    : shape_(other.shape_)
    , strides_(other.strides_)
    , dtype_(other.dtype_)
    , layout_(other.layout_)
    , numel_(other.numel_)
{
    allocate();
    if (data_ && other.data_) {
        std::memcpy(data_, other.data_, static_cast<std::size_t>(bytes()));
    }
}

Tensor& Tensor::operator=(const Tensor& other) {
    if (this == &other) return *this;
    release();
    shape_ = other.shape_;
    strides_ = other.strides_;
    dtype_ = other.dtype_;
    layout_ = other.layout_;
    numel_ = other.numel_;
    allocate();
    if (data_ && other.data_) {
        std::memcpy(data_, other.data_, static_cast<std::size_t>(bytes()));
    }
    return *this;
}

Tensor::Tensor(Tensor&& other) noexcept
    : shape_(std::move(other.shape_))
    , strides_(std::move(other.strides_))
    , dtype_(other.dtype_)
    , layout_(other.layout_)
    , numel_(other.numel_)
    , data_(other.data_)
    , owns_data_(other.owns_data_)
{
    other.data_ = nullptr;
    other.owns_data_ = false;
    other.numel_ = 0;
}

Tensor::~Tensor() {
    release();
}

void Tensor::compute_strides() {
    strides_.resize(shape_.size());
    if (shape_.empty()) {
        numel_ = 0;
        return;
    }
    numel_ = 1;
    for (auto d : shape_) numel_ *= d;
    int64_t stride = 1;
    for (int i = static_cast<int>(shape_.size()) - 1; i >= 0; --i) {
        strides_[i] = stride;
        stride *= shape_[i];
    }
}

void Tensor::allocate() {
    if (bytes() <= 0) {
        data_ = nullptr;
        owns_data_ = false;
        return;
    }
    auto sz = static_cast<std::size_t>(bytes());
#if defined(_MSC_VER)
    data_ = _aligned_malloc(sz, 32);
#else
    if (posix_memalign(&data_, 32, sz) != 0) {
        data_ = nullptr;
    }
#endif
    if (!data_) {
        throw std::bad_alloc();
    }
    owns_data_ = true;
    std::memset(data_, 0, sz);
}

void Tensor::release() {
    if (owns_data_ && data_) {
#if defined(_MSC_VER)
        _aligned_free(data_);
#else
        std::free(data_);
#endif
    }
    data_ = nullptr;
    owns_data_ = false;
}

bool Tensor::is_contiguous() const {
    if (shape_.empty()) return true;
    int64_t expected = 1;
    for (int i = static_cast<int>(shape_.size()) - 1; i >= 0; --i) {
        if (strides_[i] != expected) return false;
        expected *= shape_[i];
    }
    return true;
}

void Tensor::reshape(const Shape& new_shape) {
    int64_t old_bytes = bytes();
    shape_ = new_shape;
    compute_strides();
    if (bytes() > old_bytes) {
        release();
        allocate();
    }
}

void Tensor::fill(float value) {
    if (!data_) return;
    int64_t n = numel_;
    auto* ptr = static_cast<float*>(data_);
    for (int64_t i = 0; i < n; ++i) {
        ptr[i] = value;
    }
}

std::string Tensor::to_string() const {
    std::ostringstream os;
    os << "Tensor(shape=[";
    for (size_t i = 0; i < shape_.size(); ++i) {
        if (i) os << ",";
        os << shape_[i];
    }
    os << "], dtype=" << static_cast<int>(dtype_)
       << ", layout=" << static_cast<int>(layout_)
       << ", numel=" << numel_
       << ", bytes=" << bytes()
       << ", contiguous=" << (is_contiguous() ? "true" : "false")
       << ")";
    return os.str();
}

} // namespace fujin
