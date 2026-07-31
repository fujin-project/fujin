#include "graph.h"
#include <queue>
#include <algorithm>
#include <sstream>
#include <set>
#include <functional>

namespace fujin {

namespace {

Node* find_producer(const std::vector<std::unique_ptr<Node>>& nodes, Tensor* tensor) {
    for (const auto& node : nodes) {
        const auto& outputs = node->outputs();
        if (std::find(outputs.begin(), outputs.end(), tensor) != outputs.end()) {
            return node.get();
        }
    }
    return nullptr;
}

std::vector<Node*> find_consumers(const std::vector<std::unique_ptr<Node>>& nodes, Tensor* tensor) {
    std::vector<Node*> consumers;
    for (const auto& node : nodes) {
        const auto& inputs = node->inputs();
        if (std::find(inputs.begin(), inputs.end(), tensor) != inputs.end()) {
            consumers.push_back(node.get());
        }
    }
    return consumers;
}

std::unordered_map<std::size_t, int> compute_in_degrees(const std::vector<std::unique_ptr<Node>>& nodes) {
    std::unordered_map<std::size_t, int> in_degree;
    for (const auto& node : nodes) {
        in_degree[node->id()] = 0;
    }
    for (const auto& node : nodes) {
        for (Tensor* input : node->inputs()) {
            if (find_producer(nodes, input) != nullptr) {
                in_degree[node->id()]++;
            }
        }
    }
    return in_degree;
}

void schedule_consumers(const std::vector<std::unique_ptr<Node>>& nodes, Tensor* tensor, std::unordered_map<std::size_t, int>& in_degree, std::queue<Node*>& queue) {
    for (Node* consumer : find_consumers(nodes, tensor)) {
        if (--in_degree[consumer->id()] == 0) {
            queue.push(consumer);
        }
    }
}

void remove_unreachable_nodes(std::vector<std::unique_ptr<Node>>& nodes, const std::set<Tensor*>& reachable_tensors) {
    for (auto it = nodes.begin(); it != nodes.end();) {
        Node* node = it->get();
        bool has_reachable_output = false;
        for (Tensor* output : node->outputs()) {
            if (reachable_tensors.count(output)) {
                has_reachable_output = true;
                break;
            }
        }
        if (node->outputs().empty()) has_reachable_output = true;
        if (has_reachable_output) {
            ++it;
        } else {
            it = nodes.erase(it);
        }
    }
}

} // namespace

Node* Graph::add_node(OpType op, AttrMap attrs) {
    auto node = std::make_unique<Node>(op, std::move(attrs));
    auto* ptr = node.get();
    nodes_.push_back(std::move(node));
    return ptr;
}

Tensor* Graph::add_tensor(Shape shape, DataType dtype, MemoryLayout layout) {
    auto tensor = std::make_unique<Tensor>(std::move(shape), dtype, layout);
    auto* ptr = tensor.get();
    tensors_.push_back(std::move(tensor));
    return ptr;
}

void Graph::connect(Tensor* src, Node* dst, std::size_t /*dst_idx*/) {
    dst->add_input(src);
}

void Graph::connect(Node* src, std::size_t src_idx, Node* dst, std::size_t /*dst_idx*/) {
    if (src_idx < src->outputs().size()) {
        dst->add_input(src->outputs()[src_idx]);
    }
}

void Graph::mark_input(Tensor* t) {
    inputs_.insert(t);
}

void Graph::mark_output(Tensor* t) {
    outputs_.insert(t);
}

std::vector<Node*> Graph::topological_sort() const {
    auto in_degree = compute_in_degrees(nodes_);
    std::queue<Node*> queue;
    for (const auto& node : nodes_) {
        if (in_degree[node->id()] == 0) {
            queue.push(node.get());
        }
    }
    std::vector<Node*> sorted;
    while (!queue.empty()) {
        Node* node = queue.front();
        queue.pop();
        sorted.push_back(node);
        for (Tensor* output : node->outputs()) {
            schedule_consumers(nodes_, output, in_degree, queue);
        }
    }
    return sorted;
}

void Graph::dead_code_elimination() {
    auto sorted = topological_sort();
    std::set<Tensor*> used;
    for (Node* node : sorted) {
        for (Tensor* input : node->inputs()) used.insert(input);
        for (Tensor* weight : node->weights()) used.insert(weight);
    }
    for (Tensor* output : outputs_) used.insert(output);
    remove_unreachable_nodes(nodes_, used);
}

bool Graph::validate() const {
    if (has_cycle()) return false;
    return true;
}

bool Graph::has_cycle() const {
    auto sorted = topological_sort();
    return sorted.size() != nodes_.size();
}

std::string Graph::to_string() const {
    std::ostringstream os;
    os << "Graph(" << nodes_.size() << " nodes, " << tensors_.size() << " tensors)\n";
    for (const auto& node : nodes_) {
        os << "  Node[" << node->id() << "] " << op_type_name(node->op_type());
        if (!node->name().empty()) os << " '" << node->name() << "'";
        os << "\n";
    }
    return os.str();
}

} // namespace fujin
