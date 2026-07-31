#include "cpu_backend.h"
#include "core/ops/reference/max_pool.h"
#include <stdexcept>

namespace fujin {

bool CPUBackend::supports(const Node& node) const {
    switch (node.op_type()) {
        case OpType::Relu:
        case OpType::Add:
        case OpType::MaxPool:
        case OpType::Conv2D:
        case OpType::BatchNorm:
        case OpType::Concat:
        case OpType::ConvTranspose2D:
        case OpType::GlobalAvgPool:
        case OpType::Flatten:
        case OpType::Linear:
        case OpType::Reshape:
        case OpType::MatMul:
            return true;
        default:
            return false;
    }
}

void CPUBackend::execute(const Node& node) {
    auto op = node.op_type();
    auto& attrs = node.attrs();
    auto& inputs = node.inputs();
    auto& outputs = node.outputs();

    switch (op) {
        case OpType::Relu: {
            reference::relu(*inputs[0], *outputs[0]);
            break;
        }
        case OpType::Add: {
            reference::add(*inputs[0], *inputs[1], *outputs[0]);
            break;
        }
        case OpType::MaxPool: {
            reference::max_pool_2d(*inputs[0], *outputs[0], attrs);
            break;
        }
        case OpType::Conv2D: {
            const Tensor* bias = inputs.size() > 2 ? inputs[2] : nullptr;
            reference::conv2d(*inputs[0], *inputs[1], bias, *outputs[0], attrs);
            break;
        }
        case OpType::BatchNorm: {
            auto& gamma = *inputs[1];
            auto& beta = *inputs[2];
            auto& mean = *inputs[3];
            auto& var = *inputs[4];
            double eps = 1e-5;
            if (auto it = attrs.find("eps"); it != attrs.end() && std::holds_alternative<double>(it->second.value)) {
                eps = std::get<double>(it->second.value);
            }
            reference::batch_norm(*inputs[0], gamma, beta, mean, var, *outputs[0], eps);
            break;
        }
        case OpType::Concat: {
            std::vector<const Tensor*> tensors;
            for (auto* t : inputs) tensors.push_back(t);
            int64_t axis = 1;
            if (auto it = attrs.find("axis"); it != attrs.end() && std::holds_alternative<int64_t>(it->second.value)) {
                axis = std::get<int64_t>(it->second.value);
            }
            reference::concat(tensors, *outputs[0], axis);
            break;
        }
        case OpType::ConvTranspose2D: {
            const Tensor* bias = inputs.size() > 2 ? inputs[2] : nullptr;
            reference::conv_transpose2d(*inputs[0], *inputs[1], bias, *outputs[0], attrs);
            break;
        }
        case OpType::GlobalAvgPool: {
            reference::global_avg_pool(*inputs[0], *outputs[0]);
            break;
        }
        case OpType::Flatten: {
            reference::flatten(*inputs[0], *outputs[0]);
            break;
        }
        case OpType::Linear: {
            const Tensor* bias = inputs.size() > 2 ? inputs[2] : nullptr;
            reference::linear(*inputs[0], *inputs[1], bias, *outputs[0]);
            break;
        }
        case OpType::Reshape: {
            reference::reshape(*inputs[0], *outputs[0], attrs);
            break;
        }
        case OpType::MatMul: {
            reference::matmul(*inputs[0], *inputs[1], *outputs[0]);
            break;
        }
        default:
            throw std::runtime_error("CPUBackend: unsupported op " + std::string(op_type_name(op)));
    }
}

} // namespace fujin
