#include "node.h"

namespace fujin {

Node::Node(OpType op, AttrMap attrs)
    : id_(next_id())
    , name_()
    , op_(op)
    , attrs_(std::move(attrs))
{
}

const char* op_type_name(OpType op) {
    switch (op) {
        case OpType::Input:          return "Input";
        case OpType::Constant:       return "Constant";
        case OpType::Add:            return "Add";
        case OpType::Mul:            return "Mul";
        case OpType::Relu:           return "Relu";
        case OpType::MatMul:         return "MatMul";
        case OpType::Reshape:        return "Reshape";
        case OpType::MaxPool:        return "MaxPool";
        case OpType::Conv2D:         return "Conv2D";
        case OpType::BatchNorm:      return "BatchNorm";
        case OpType::Concat:         return "Concat";
        case OpType::ConvTranspose2D: return "ConvTranspose2D";
        case OpType::GlobalAvgPool:  return "GlobalAvgPool";
        case OpType::Flatten:        return "Flatten";
        case OpType::Linear:         return "Linear";
        case OpType::Unknown:        return "Unknown";
    }
    return "Unknown";
}

} // namespace fujin
