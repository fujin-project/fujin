#include "onnx_importer.h"
#include "core/ir/types.h"
#include <onnx/onnx-ml.pb.h>
#include <google/protobuf/io/zero_copy_stream_impl.h>
#include <fstream>
#include <stdexcept>
#include <unordered_map>

namespace fujin {

static OpType onnx_op_to_fujin(const std::string& op) {
    if (op == "Relu") return OpType::Relu;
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
    if (op == "Relu" || op == "Sigmoid") {
        // fallback to Relu for now
        return OpType::Relu;
    }
    return OpType::Unknown;
}

Graph ONNXImporter::load(const std::string& path) {
    onnx::ModelProto model;
    std::ifstream ifs(path, std::ios::in | std::ios::binary);
    if (!ifs) {
        throw std::runtime_error("Cannot open ONNX file: " + path);
    }
    if (!model.ParseFromIstream(&ifs)) {
        throw std::runtime_error("Failed to parse ONNX proto");
    }
    auto& graph_proto = model.graph();
    Graph g;

    // Name -> Tensor*
    std::unordered_map<std::string, Tensor*> tensor_map;
    std::unordered_set<std::string> initializer_names;

    // Helper to extract shape from ValueInfoProto
    auto get_shape_from_value_info = [](const onnx::ValueInfoProto& vip) -> Shape {
        Shape s;
        if (vip.has_type() && vip.type().has_tensor_type() && vip.type().tensor_type().has_shape()) {
            for (auto& d : vip.type().tensor_type().shape().dim()) {
                if (d.has_dim_value()) {
                    s.push_back(d.dim_value());
                } else {
                    s.push_back(1); // unknown dimension -> placeholder
                }
            }
        }
        if (s.empty()) s.push_back(1);
        return s;
    };

    // Collect initializer names
    for (auto& init : graph_proto.initializer()) {
        initializer_names.insert(init.name());
    }

    // Create tensors for graph inputs (non-initializer) and outputs
    for (auto& vip : graph_proto.input()) {
        if (initializer_names.count(vip.name())) continue;
        Shape s = get_shape_from_value_info(vip);
        auto* t = g.add_tensor(s, DataType::FP32);
        tensor_map[vip.name()] = t;
    }
    for (auto& vip : graph_proto.output()) {
        Shape s = get_shape_from_value_info(vip);
        auto* t = g.add_tensor(s, DataType::FP32);
        tensor_map[vip.name()] = t;
    }

    // Create tensors for initializers (weights/biases)
    for (auto& init : graph_proto.initializer()) {
        std::string name = init.name();
        Shape shape;
        for (auto d : init.dims()) shape.push_back(d);
        auto* t = g.add_tensor(shape, DataType::FP32);
        if (init.has_raw_data()) {
            auto* data = t->data<float>();
            auto sz = static_cast<std::size_t>(t->bytes());
            std::memcpy(data, init.raw_data().data(), sz);
        }
        tensor_map[name] = t;
    }

    // Process nodes
    for (auto& node_proto : graph_proto.node()) {
        auto op_type = onnx_op_to_fujin(node_proto.op_type());
        if (op_type == OpType::Unknown) {
            // skip unknown ops
            continue;
        }

        AttrMap attrs;
        for (auto& attr : node_proto.attribute()) {
            if (attr.type() == onnx::AttributeProto_AttributeType::AttributeProto_AttributeType_INTS && attr.ints_size() >= 2) {
                Shape s;
                for (int i = 0; i < attr.ints_size(); ++i) s.push_back(attr.ints(i));
                attrs[attr.name()] = Attr{s};
            } else if (attr.type() == onnx::AttributeProto_AttributeType::AttributeProto_AttributeType_INT) {
                attrs[attr.name()] = Attr{static_cast<int64_t>(attr.i())};
            } else if (attr.type() == onnx::AttributeProto_AttributeType::AttributeProto_AttributeType_FLOAT) {
                attrs[attr.name()] = Attr{static_cast<double>(attr.f())};
            }
        }

        // Rename ONNX attribute keys to Fujin convention
        // ONNX uses 'kernel_shape' -> 'kernel'
        // 'strides' -> 'strides'
        // 'pads' -> 'padding'
        // 'dilations' -> 'dilation'
        // 'ceil_mode' -> 'ceil_mode'
        if (attrs.find("kernel_shape") != attrs.end()) {
            attrs["kernel"] = attrs["kernel_shape"];
            attrs.erase("kernel_shape");
        }
        if (attrs.find("pads") != attrs.end()) {
            attrs["padding"] = attrs["pads"];
            attrs.erase("pads");
        }
        if (attrs.find("dilations") != attrs.end()) {
            attrs["dilation"] = attrs["dilations"];
            attrs.erase("dilations");
        }

        Node* n = g.add_node(op_type, attrs);

        // Set name for debugging
        if (node_proto.has_name()) {
            n->set_name(node_proto.name());
        }

        // Input tensors
        for (auto& input_name : node_proto.input()) {
            if (tensor_map.find(input_name) == tensor_map.end()) {
                // create an input tensor placeholder
                Shape s{1};
                auto* t = g.add_tensor(s, DataType::FP32);
                tensor_map[input_name] = t;
            }
            n->add_input(tensor_map[input_name]);
        }

        // Output tensors
        for (auto& output_name : node_proto.output()) {
            if (tensor_map.find(output_name) == tensor_map.end()) {
                // output shape will be determined later; create placeholder
                Shape s{1};
                auto* t = g.add_tensor(s, DataType::FP32);
                tensor_map[output_name] = t;
            }
            n->add_output(tensor_map[output_name]);
        }
    }

    // Mark graph outputs
    for (auto& output : graph_proto.output()) {
        auto it = tensor_map.find(output.name());
        if (it != tensor_map.end()) {
            g.mark_output(it->second);
        }
    }

    return g;
}

} // namespace fujin
