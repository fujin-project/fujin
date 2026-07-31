#pragma once

#include "node.h"
#include "tensor.h"
#include <memory>
#include <unordered_set>
#include <string>

namespace fujin {

class Graph {
public:
    Graph() = default;

    Node* add_node(OpType op, AttrMap attrs = {});
    Tensor* add_tensor(Shape shape, DataType dtype = DataType::FP32, MemoryLayout layout = MemoryLayout::NCHW);

    void connect(Tensor* src, Node* dst, std::size_t dst_idx);
    void connect(Node* src, std::size_t src_idx, Node* dst, std::size_t dst_idx);
    void mark_input(Tensor* t);
    void mark_output(Tensor* t);

    std::vector<Node*> topological_sort() const;
    void dead_code_elimination();
    bool validate() const;
    std::string to_string() const;

    const std::vector<std::unique_ptr<Node>>& nodes() const { return nodes_; }
    const std::vector<std::unique_ptr<Tensor>>& tensors() const { return tensors_; }
    const std::unordered_set<Tensor*>& inputs() const { return inputs_; }
    const std::unordered_set<Tensor*>& outputs() const { return outputs_; }

private:
    bool has_cycle() const;

    std::vector<std::unique_ptr<Node>> nodes_;
    std::vector<std::unique_ptr<Tensor>> tensors_;
    std::unordered_set<Tensor*> inputs_;
    std::unordered_set<Tensor*> outputs_;
};

} // namespace fujin
