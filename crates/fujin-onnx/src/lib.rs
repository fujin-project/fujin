use anyhow::{anyhow, Result};
use fujin_core::graph::Graph;
use fujin_core::node::{OpType, TensorId};
use fujin_core::shape_inference::{
    infer_shape_add, infer_shape_batch_norm, infer_shape_concat, infer_shape_conv2d,
    infer_shape_conv3d, infer_shape_conv_transpose2d, infer_shape_erf, infer_shape_flatten,
    infer_shape_gelu, infer_shape_global_avg_pool, infer_shape_layer_norm, infer_shape_linear,
    infer_shape_matmul, infer_shape_maxpool, infer_shape_mul, infer_shape_relu,
    infer_shape_reshape, infer_shape_sigmoid, infer_shape_softmax, infer_shape_split,
    infer_shape_transpose,
};
use fujin_core::tensor::Tensor;
use fujin_core::types::{Attr, AttrMap, DataType, MemoryLayout, Shape};
use prost::Message;
use std::collections::HashMap;
use std::collections::HashSet;

pub mod onnx {
    #![allow(clippy::all)]
    include!(concat!(env!("OUT_DIR"), "/onnx.rs"));
}

use onnx::attribute_proto::AttributeType;
use onnx::{
    tensor_shape_proto::dimension, type_proto, GraphProto, ModelProto, NodeProto, TensorProto,
    ValueInfoProto,
};

type TensorMap = HashMap<String, TensorId>;

fn onnx_op_to_fujin(op: &str) -> OpType {
    match op {
        "Relu" => OpType::Relu,
        "Sigmoid" => OpType::Sigmoid,
        "Erf" => OpType::Erf,
        "Gelu" => OpType::Gelu,
        "Softmax" => OpType::Softmax,
        "LayerNormalization" => OpType::LayerNorm,
        "Add" => OpType::Add,
        "Mul" => OpType::Mul,
        "MatMul" => OpType::MatMul,
        "Transpose" => OpType::Transpose,
        "Split" => OpType::Split,
        "Reshape" => OpType::Reshape,
        "MaxPool" => OpType::MaxPool,
        "Conv" => OpType::Conv2D,
        "GlobalAveragePool" => OpType::GlobalAvgPool,
        "Flatten" => OpType::Flatten,
        "Concat" => OpType::Concat,
        "BatchNormalization" => OpType::BatchNorm,
        "ConvTranspose" => OpType::ConvTranspose2D,
        _ => OpType::Unknown,
    }
}

fn shape_from_value_info(value_info: &ValueInfoProto) -> Shape {
    let mut shape = Shape::new();
    if let Some(t) = &value_info.r#type {
        if let Some(type_proto::Value::TensorType(tt)) = &t.value {
            if let Some(s) = &tt.shape {
                for dim in &s.dim {
                    shape.push(if let Some(dimension::Value::DimValue(dv)) = &dim.value {
                        *dv
                    } else {
                        1
                    });
                }
            }
        }
    }
    if shape.is_empty() {
        shape.push(1);
    }
    shape
}

fn shape_from_tensor_proto(tensor_proto: &TensorProto) -> Shape {
    tensor_proto.dims.clone()
}

fn collect_initializer_names(graph_proto: &GraphProto) -> HashSet<String> {
    graph_proto
        .initializer
        .iter()
        .map(|i| i.name.clone())
        .collect()
}

fn register_tensor(graph: &mut Graph, name: &str, shape: &Shape, tensor_map: &mut TensorMap) {
    let tensor = graph.add_tensor(shape.clone(), DataType::FP32, MemoryLayout::NCHW);
    tensor_map.insert(name.to_string(), tensor);
}

fn create_tensors_for_graph_inputs(
    graph_proto: &GraphProto,
    initializer_names: &HashSet<String>,
    graph: &mut Graph,
    tensor_map: &mut TensorMap,
) {
    for value_info in &graph_proto.input {
        if initializer_names.contains(&value_info.name) {
            continue;
        }
        let shape = shape_from_value_info(value_info);
        register_tensor(graph, &value_info.name, &shape, tensor_map);
        if let Some(&t) = tensor_map.get(&value_info.name) {
            graph.mark_input(t);
        }
    }
}

fn create_tensors_for_graph_outputs(
    graph_proto: &GraphProto,
    graph: &mut Graph,
    tensor_map: &mut TensorMap,
) {
    for value_info in &graph_proto.output {
        let shape = shape_from_value_info(value_info);
        register_tensor(graph, &value_info.name, &shape, tensor_map);
    }
}

fn create_tensors_for_weights(
    graph_proto: &GraphProto,
    graph: &mut Graph,
    tensor_map: &mut TensorMap,
) {
    for initializer in &graph_proto.initializer {
        let shape = shape_from_tensor_proto(initializer);
        register_tensor(graph, &initializer.name, &shape, tensor_map);
        if let Some(&tensor_id) = tensor_map.get(&initializer.name) {
            let tensor = graph.tensor_mut(tensor_id);
            if !initializer.raw_data.is_empty() {
                copy_raw_f32(tensor, &initializer.raw_data);
            } else if !initializer.float_data.is_empty() {
                copy_f32(tensor, &initializer.float_data);
            } else if !initializer.double_data.is_empty() {
                copy_double_f32(tensor, &initializer.double_data);
            } else if !initializer.int64_data.is_empty() {
                copy_i64_f32(tensor, &initializer.int64_data);
            }
        }
    }
}

fn copy_raw_f32(tensor: &mut Tensor, raw: &[u8]) {
    let n = (tensor.numel() as usize).min(raw.len() / 4);
    if let Some(data) = tensor.data_fp32_mut() {
        for i in 0..n {
            let mut bytes = [0u8; 4];
            bytes.copy_from_slice(&raw[i * 4..i * 4 + 4]);
            data[i] = f32::from_le_bytes(bytes);
        }
    }
}

fn copy_f32(tensor: &mut Tensor, values: &[f32]) {
    if let Some(data) = tensor.data_fp32_mut() {
        let n = data.len().min(values.len());
        data[..n].copy_from_slice(&values[..n]);
    }
}

fn copy_double_f32(tensor: &mut Tensor, values: &[f64]) {
    if let Some(data) = tensor.data_fp32_mut() {
        let n = data.len().min(values.len());
        for i in 0..n {
            data[i] = values[i] as f32;
        }
    }
}

fn copy_i64_f32(tensor: &mut Tensor, values: &[i64]) {
    if let Some(data) = tensor.data_fp32_mut() {
        let n = data.len().min(values.len());
        for i in 0..n {
            data[i] = values[i] as f32;
        }
    }
}

fn rename_onnx_attributes_to_fujin(attrs: &mut AttrMap) {
    let renames = [
        ("kernel_shape", "kernel"),
        ("pads", "padding"),
        ("dilations", "dilation"),
    ];
    for (from, to) in renames {
        if let Some(v) = attrs.remove(from) {
            attrs.insert(to.to_string(), v);
        }
    }
}

fn extract_attributes(node_proto: &NodeProto) -> AttrMap {
    let mut attrs = AttrMap::new();
    for attr in &node_proto.attribute {
        match AttributeType::try_from(attr.r#type) {
            Ok(AttributeType::Ints) if attr.ints.len() >= 2 => {
                attrs.insert(attr.name.clone(), Attr::Ints(attr.ints.clone()));
            }
            Ok(AttributeType::Ints) => {
                attrs.insert(attr.name.clone(), Attr::Ints(attr.ints.clone()));
            }
            Ok(AttributeType::Int) => {
                attrs.insert(attr.name.clone(), Attr::Int(attr.i));
            }
            Ok(AttributeType::Float) => {
                attrs.insert(attr.name.clone(), Attr::Float(attr.f as f64));
            }
            Ok(AttributeType::String) => {
                attrs.insert(
                    attr.name.clone(),
                    Attr::Str(String::from_utf8_lossy(&attr.s).into_owned()),
                );
            }
            _ => {}
        }
    }
    rename_onnx_attributes_to_fujin(&mut attrs);
    attrs
}

fn extract_reshape_target(graph_proto: &GraphProto, name: &str) -> Option<Shape> {
    for initializer in &graph_proto.initializer {
        if initializer.name != name {
            continue;
        }
        let mut target = Shape::new();
        if !initializer.raw_data.is_empty() {
            for chunk in initializer.raw_data.chunks_exact(8) {
                let mut bytes = [0u8; 8];
                bytes.copy_from_slice(chunk);
                target.push(i64::from_le_bytes(bytes));
            }
        } else {
            target = initializer.int64_data.clone();
        }
        if !target.is_empty() {
            return Some(target);
        }
    }
    None
}

fn resolve_or_create_tensor(graph: &mut Graph, name: &str, tensor_map: &mut TensorMap) -> TensorId {
    if let Some(&t) = tensor_map.get(name) {
        return t;
    }
    let tensor = graph.add_tensor(vec![1], DataType::FP32, MemoryLayout::NCHW);
    tensor_map.insert(name.to_string(), tensor);
    tensor
}

fn process_nodes(graph_proto: &GraphProto, graph: &mut Graph, tensor_map: &mut TensorMap) {
    for node_proto in &graph_proto.node {
        let op_type = onnx_op_to_fujin(&node_proto.op_type);
        if op_type == OpType::Unknown {
            continue;
        }

        let mut attrs = extract_attributes(node_proto);
        let op_type = if op_type == OpType::Conv3D
            || (op_type == OpType::Conv2D
                && matches!(attrs.get("kernel"), Some(Attr::Ints(v)) if v.len() == 3))
        {
            OpType::Conv3D
        } else {
            op_type
        };
        if op_type == OpType::Split && node_proto.input.len() >= 2 {
            if let Some(split) = extract_reshape_target(graph_proto, &node_proto.input[1]) {
                attrs.insert("split".into(), Attr::Ints(split));
            }
        }
        if op_type == OpType::Reshape && node_proto.input.len() >= 2 {
            if let Some(target) = extract_reshape_target(graph_proto, &node_proto.input[1]) {
                attrs.insert("shape".to_string(), Attr::Ints(target));
            }
        }

        let node = graph.add_node(op_type, attrs);
        if !node_proto.name.is_empty() {
            graph.node_mut(node).set_name(node_proto.name.clone());
        }
        for (i, input_name) in node_proto.input.iter().enumerate() {
            if (op_type == OpType::Reshape || op_type == OpType::Split) && i == 1 {
                continue;
            }
            if input_name.is_empty() {
                continue;
            }
            let t = resolve_or_create_tensor(graph, input_name, tensor_map);
            graph.node_mut(node).add_input(t);
        }
        for output_name in &node_proto.output {
            if output_name.is_empty() {
                continue;
            }
            let t = resolve_or_create_tensor(graph, output_name, tensor_map);
            graph.node_mut(node).add_output(t);
        }
    }
}

fn infer_output_shape(op_type: OpType, inputs: &[Shape], attrs: &AttrMap) -> Option<Shape> {
    macro_rules! first {
        () => {
            inputs.first().cloned()?
        };
    }
    match op_type {
        OpType::Conv2D => {
            if inputs.len() < 2 {
                return None;
            }
            infer_shape_conv2d(&inputs[0], &inputs[1], attrs)
        }
        OpType::Conv3D => {
            if inputs.len() < 2 {
                None
            } else {
                infer_shape_conv3d(&inputs[0], &inputs[1], attrs)
            }
        }
        OpType::BatchNorm => infer_shape_batch_norm(&first!()),
        OpType::Relu => infer_shape_relu(&first!()),
        OpType::Sigmoid => infer_shape_sigmoid(&first!()),
        OpType::Erf => infer_shape_erf(&first!()),
        OpType::Gelu => infer_shape_gelu(&first!()),
        OpType::Softmax => infer_shape_softmax(&first!()),
        OpType::LayerNorm => infer_shape_layer_norm(&first!()),
        OpType::MaxPool => infer_shape_maxpool(&first!(), attrs),
        OpType::Add => {
            if inputs.len() < 2 {
                return None;
            }
            infer_shape_add(&inputs[0], &inputs[1])
        }
        OpType::Mul => {
            if inputs.len() < 2 {
                return None;
            }
            infer_shape_mul(&inputs[0], &inputs[1])
        }
        OpType::Concat => {
            if inputs.is_empty() {
                return None;
            }
            let axis = match attrs.get("axis") {
                Some(Attr::Int(v)) => *v,
                _ => return None,
            };
            infer_shape_concat(inputs, axis)
        }
        OpType::ConvTranspose2D => {
            if inputs.len() < 2 {
                return None;
            }
            infer_shape_conv_transpose2d(&inputs[0], &inputs[1], attrs)
        }
        OpType::GlobalAvgPool => infer_shape_global_avg_pool(&first!()),
        OpType::Flatten => infer_shape_flatten(&first!()),
        OpType::Linear => {
            let out_features = match attrs.get("out_features") {
                Some(Attr::Int(v)) => *v,
                _ => return None,
            };
            infer_shape_linear(&first!(), out_features)
        }
        OpType::Reshape => {
            let shape = match attrs.get("shape") {
                Some(Attr::Ints(v)) => v.clone(),
                _ => return None,
            };
            infer_shape_reshape(&first!(), &shape)
        }
        OpType::MatMul => {
            if inputs.len() < 2 {
                return None;
            }
            infer_shape_matmul(&inputs[0], &inputs[1])
        }
        OpType::Transpose => infer_shape_transpose(&first!(), attrs),
        OpType::Split => infer_shape_split(&first!(), 1, attrs).and_then(|v| v.into_iter().next()),
        _ => None,
    }
}

fn apply_shape_inference(graph: &mut Graph) {
    let order = graph.topological_sort();
    for node_id in order {
        let (op_type, attrs, inputs, outputs) = {
            let node = graph.node(node_id);
            let mut input_shapes = Vec::new();
            for input in node.inputs() {
                input_shapes.push(graph.tensor(*input).shape().clone());
            }
            (
                node.op_type(),
                node.attrs().clone(),
                input_shapes,
                node.outputs().to_vec(),
            )
        };
        if op_type == OpType::Split {
            if let Some(shapes) = inputs
                .first()
                .and_then(|input| infer_shape_split(input, outputs.len(), &attrs))
            {
                for (output, shape) in outputs.into_iter().zip(shapes) {
                    graph.tensor_mut(output).reshape(shape);
                }
            }
        } else if let Some(inferred) = infer_output_shape(op_type, &inputs, &attrs) {
            for output in outputs {
                graph.tensor_mut(output).reshape(inferred.clone());
            }
        }
    }
}

fn mark_graph_outputs(graph_proto: &GraphProto, graph: &mut Graph, tensor_map: &TensorMap) {
    for output in &graph_proto.output {
        if let Some(&t) = tensor_map.get(&output.name) {
            graph.mark_output(t);
        }
    }
}

pub fn load_from_bytes(bytes: &[u8]) -> Result<Graph> {
    let model =
        ModelProto::decode(bytes).map_err(|e| anyhow!("Failed to parse ONNX proto: {e}"))?;
    build_graph(&model)
}

pub fn load(path: &str) -> Result<Graph> {
    let bytes = std::fs::read(path).map_err(|e| anyhow!("Cannot open ONNX file: {e}"))?;
    load_from_bytes(&bytes)
}

fn build_graph(model: &ModelProto) -> Result<Graph> {
    let graph_proto = model
        .graph
        .as_ref()
        .ok_or_else(|| anyhow!("model has no graph"))?;
    let mut graph = Graph::new();
    let mut tensor_map: TensorMap = HashMap::new();

    let initializer_names = collect_initializer_names(graph_proto);
    create_tensors_for_graph_inputs(graph_proto, &initializer_names, &mut graph, &mut tensor_map);
    create_tensors_for_graph_outputs(graph_proto, &mut graph, &mut tensor_map);
    create_tensors_for_weights(graph_proto, &mut graph, &mut tensor_map);
    process_nodes(graph_proto, &mut graph, &mut tensor_map);
    apply_shape_inference(&mut graph);
    mark_graph_outputs(graph_proto, &mut graph, &tensor_map);

    Ok(graph)
}
