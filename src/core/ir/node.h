#pragma once

#include "types.h"
#include "tensor.h"
#include <cstddef>
#include <string>
#include <vector>

namespace fujin {

enum class OpType : uint8_t {
    Input,
    Constant,
    Add,
    Mul,
    Relu,
    MatMul,
    Reshape,
    MaxPool,
    Conv2D,
    BatchNorm,
    Concat,
    ConvTranspose2D,
    GlobalAvgPool,
    Flatten,
    Linear,
    Unknown
};

class Node {
public:
    explicit Node(OpType op = OpType::Unknown, AttrMap attrs = {});
    Node(const Node&) = delete;
    Node& operator=(const Node&) = delete;

    std::size_t id() const { return id_; }
    const std::string& name() const { return name_; }
    void set_name(const std::string& name) { name_ = name; }

    OpType op_type() const { return op_; }
    const AttrMap& attrs() const { return attrs_; }
    AttrMap& attrs() { return attrs_; }

    const std::vector<Tensor*>& inputs() const { return inputs_; }
    const std::vector<Tensor*>& outputs() const { return outputs_; }
    const std::vector<Tensor*>& weights() const { return weights_; }

    void add_input(Tensor* t) { inputs_.push_back(t); }
    void add_output(Tensor* t) { outputs_.push_back(t); }
    void add_weight(Tensor* t) { weights_.push_back(t); }

private:
    static std::size_t next_id() {
        static std::size_t counter = 0;
        return counter++;
    }

    std::size_t id_;
    std::string name_;
    OpType op_;
    AttrMap attrs_;
    std::vector<Tensor*> inputs_;
    std::vector<Tensor*> outputs_;
    std::vector<Tensor*> weights_;
};

const char* op_type_name(OpType op);

} // namespace fujin
