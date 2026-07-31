#include "onnx_importer.h"
#include "core/ir/types.h"
#include <onnx/onnx-ml.pb.h>
#include <google/protobuf/io/zero_copy_stream_impl.h>
#include <fstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <cstring>

namespace fujin {

namespace {

using TensorMap = std::unordered_map<std::string, Tensor*>;

OpType onnx_op_to_fujin(const std::string& op) {
    if (op == "Relu" || op == "Sigmoid") return OpType::Relu;
    if (op == "Add") return OpType::Add;
    if (op == "Mul") return OpType::Mul;
    if (op == "MatMul") return OpType::MatMul;
    if (op == "MaxPool") return OpType::MaxPool;
    if (op == "Conv") return OpType::Conv2D;
    if (op == "GlobalAveragePool") return OpType::GlobalAvgPool;
    if (op == "Flatten") return OpType::Flatten;
    if (op == "Concat") return OpType::Concat;
    if (op == "BatchNormalization") return OpType::BatchNorm;
    if (op == "ConvTranspose") return OpType::ConvTranspose2D;
    return OpType::Unknown;
}

Shape shape_from_value_info(const onnx::ValueInfoProto& value_info) {
    Shape shape;
    if (value_info.has_type() && value_info.type().has_tensor_type() && value_info.type().tensor_type().has_shape()) {
        for (const auto& dim : value_info.type().tensor_type().shape().dim()) {
            shape.push_back(dim.has_dim_value() ? dim.dim_value() : 1);
        }
    }
    if (shape.empty()) shape.push_back(1);
    return shape;
}

Shape shape_from_tensor_proto(const onnx::TensorProto& tensor_proto) {
    return Shape(tensor_proto.dims().begin(), tensor_proto.dims().end());
}

std::unordered_set<std::string> collect_initializer_names(const onnx::GraphProto& graph_proto) {
    std::unordered_set<std::string> names;
    for (const auto& initializer : graph_proto.initializer()) {
        names.insert(initializer.name());
    }
    return names;
}

void register_tensor(Graph& graph, const std::string& name, const Shape& shape, TensorMap& tensor_map) {
    auto* tensor = graph.add_tensor(shape, DataType::FP32);
    tensor_map[name] = tensor;
}

void create_tensors_for_graph_inputs(const onnx::GraphProto& graph_proto, const std::unordered_set<std::string>& initializer_names, Graph& graph, TensorMap& tensor_map) {
    for (const auto& value_info : graph_proto.input()) {
        if (initializer_names.count(value_info.name())) continue;
        register_tensor(graph, value_info.name(), shape_from_value_info(value_info), tensor_map);
    }
}

void create_tensors_for_graph_outputs(const onnx::GraphProto& graph_proto, Graph& graph, TensorMap& tensor_map) {
    for (const auto& value_info : graph_proto.output()) {
        register_tensor(graph, value_info.name(), shape_from_value_info(value_info), tensor_map);
    }
}

void create_tensors_for_weights(const onnx::GraphProto& graph_proto, Graph& graph, TensorMap& tensor_map) {
    for (const auto& initializer : graph_proto.initializer()) {
        register_tensor(graph, initializer.name(), shape_from_tensor_proto(initializer), tensor_map);
        if (initializer.has_raw_data()) {
            auto* tensor = tensor_map[initializer.name()];
            std::memcpy(tensor->data<float>(), initializer.raw_data().data(), static_cast<std::size_t>(tensor->bytes()));
        }
    }
}

void rename_onnx_attributes_to_fujin(AttrMap& attrs) {
    static const std::unordered_map<std::string, std::string> renames = {
        {"kernel_shape", "kernel"},
        {"pads", "padding"},
        {"dilations", "dilation"},
    };
    for (const auto& [from, to] : renames) {
        auto it = attrs.find(from);
        if (it != attrs.end()) {
            attrs[to] = it->second;
            attrs.erase(it);
        }
    }
}

AttrMap extract_attributes(const onnx::NodeProto& node_proto) {
    AttrMap attrs;
    for (const auto& attr : node_proto.attribute()) {
        if (attr.type() == onnx::AttributeProto_AttributeType::AttributeProto_AttributeType_INTS && attr.ints_size() >= 2) {
            Shape ints;
            for (int i = 0; i < attr.ints_size(); ++i) ints.push_back(attr.ints(i));
            attrs[attr.name()] = Attr{ints};
        } else if (attr.type() == onnx::AttributeProto_AttributeType::AttributeProto_AttributeType_INT) {
            attrs[attr.name()] = Attr{static_cast<int64_t>(attr.i())};
        } else if (attr.type() == onnx::AttributeProto_AttributeType::AttributeProto_AttributeType_FLOAT) {
            attrs[attr.name()] = Attr{static_cast<double>(attr.f())};
        }
    }
    rename_onnx_attributes_to_fujin(attrs);
    return attrs;
}

Tensor* resolve_or_create_tensor(Graph& graph, const std::string& name, TensorMap& tensor_map) {
    auto it = tensor_map.find(name);
    if (it != tensor_map.end()) return it->second;
    auto* tensor = graph.add_tensor(Shape{1}, DataType::FP32);
    tensor_map[name] = tensor;
    return tensor;
}

void process_nodes(const onnx::GraphProto& graph_proto, Graph& graph, TensorMap& tensor_map) {
    for (const auto& node_proto : graph_proto.node()) {
        OpType op_type = onnx_op_to_fujin(node_proto.op_type());
        if (op_type == OpType::Unknown) continue;

        Node* node = graph.add_node(op_type, extract_attributes(node_proto));
        if (node_proto.has_name()) {
            node->set_name(node_proto.name());
        }
        for (const auto& input_name : node_proto.input()) {
            node->add_input(resolve_or_create_tensor(graph, input_name, tensor_map));
        }
        for (const auto& output_name : node_proto.output()) {
            node->add_output(resolve_or_create_tensor(graph, output_name, tensor_map));
        }
    }
}

void mark_graph_outputs(const onnx::GraphProto& graph_proto, Graph& graph, const TensorMap& tensor_map) {
    for (const auto& output : graph_proto.output()) {
        auto it = tensor_map.find(output.name());
        if (it != tensor_map.end()) {
            graph.mark_output(it->second);
        }
    }
}

} // namespace

Graph ONNXImporter::load(const std::string& path) {
    onnx::ModelProto model;
    std::ifstream ifs(path, std::ios::in | std::ios::binary);
    if (!ifs) {
        throw std::runtime_error("Cannot open ONNX file: " + path);
    }
    if (!model.ParseFromIstream(&ifs)) {
        throw std::runtime_error("Failed to parse ONNX proto");
    }

    const auto& graph_proto = model.graph();
    Graph graph;
    TensorMap tensor_map;

    const auto initializer_names = collect_initializer_names(graph_proto);
    create_tensors_for_graph_inputs(graph_proto, initializer_names, graph, tensor_map);
    create_tensors_for_graph_outputs(graph_proto, graph, tensor_map);
    create_tensors_for_weights(graph_proto, graph, tensor_map);
    process_nodes(graph_proto, graph, tensor_map);
    mark_graph_outputs(graph_proto, graph, tensor_map);

    return graph;
}

} // namespace fujin
