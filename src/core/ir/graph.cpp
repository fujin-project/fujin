#include "graph.h"
#include <queue>
#include <algorithm>
#include <sstream>
#include <set>
#include <functional>

namespace fujin {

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

void Graph::mark_output(Tensor* t) {
    outputs_.insert(t);
}

std::vector<Node*> Graph::topological_sort() const {
    std::unordered_map<std::size_t, int> in_degree;
    for (const auto& node : nodes_) {
        in_degree[node->id()] = 0;
    }
    for (const auto& node : nodes_) {
        for (auto* inp : node->inputs()) {
            // find node that produces this tensor
            for (const auto& n : nodes_) {
                auto& outs = n->outputs();
                if (std::find(outs.begin(), outs.end(), inp) != outs.end()) {
                    in_degree[node->id()]++;
                    break;
                }
            }
        }
    }
    std::queue<Node*> q;
    for (const auto& node : nodes_) {
        if (in_degree[node->id()] == 0) {
            q.push(node.get());
        }
    }
    std::vector<Node*> sorted;
    while (!q.empty()) {
        auto* n = q.front();
        q.pop();
        sorted.push_back(n);
        for (auto* out : n->outputs()) {
            // find consumers of this tensor
            for (const auto& node : nodes_) {
                auto& ins = node->inputs();
                if (std::find(ins.begin(), ins.end(), out) != ins.end()) {
                    if (--in_degree[node->id()] == 0) {
                        q.push(node.get());
                    }
                }
            }
        }
    }
    return sorted;
}

void Graph::dead_code_elimination() {
    auto sorted = topological_sort();
    std::set<Tensor*> used;
    for (auto* n : sorted) {
        for (auto* in : n->inputs()) used.insert(in);
        for (auto* w : n->weights()) used.insert(w);
    }
    for (auto* out : outputs_) used.insert(out);
    // remove nodes that don't produce any used tensor
    // simple approach: remove nodes whose outputs are not used
    for (auto it = nodes_.begin(); it != nodes_.end(); ) {
        auto* n = it->get();
        bool reachable = false;
        for (auto* out : n->outputs()) {
            if (used.count(out)) { reachable = true; break; }
        }
        if (n->outputs().empty()) reachable = true; // keep side-effect nodes? placeholder
        if (!reachable) {
            it = nodes_.erase(it);
        } else {
            ++it;
        }
    }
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
