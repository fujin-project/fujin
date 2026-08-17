//! ResNet-18 builder.
//!
//! ResNets stack residual "basic blocks". Each block learns a small
//! transformation `F(x)` and then *adds back its input*: `y = ReLU(F(x) + x)`.
//! The extra `Add` (the "skip"/shortcut path) lets gradients flow through the
//! network almost unchanged, which makes deep networks trainable.
//!
//! ResNet-18 has four stages of `[2, 2, 2, 2]` blocks. Moving between stages
//! halves the spatial size (stride 2) and doubles the channels; when the shape
//! changes, the shortcut becomes a 1x1 convolution that matches the new shape.
//!
//! ```text
//! [1, C, H, W] → Conv3x3(stride2) → BatchNorm → ReLU → MaxPool
//!              → stage0..stage3 (2+2+2+2 blocks)
//!              → GlobalAvgPool → Flatten → MatMul → logits
//! ```
//!
//! The classifier uses `MatMul` (not the `Linear` op) so the INT8 optimization
//! pass can collapse the final layer too (`Int8KernelPass` covers MatMul).
//!
//! Weights are small constants; the graph is deterministic and meant to be
//! inspected, not a trained checkpoint.

use super::graph::Graph;
use super::node::{OpType, TensorId};
use super::types::{Attr, AttrMap};
use anyhow::{anyhow, Result};

/// Adds a constant FP32 tensor filled with `value` to the graph and returns its id.
fn add_constant_tensor(graph: &mut Graph, shape: Vec<i64>, value: f32) -> TensorId {
    let tensor_id = graph.add_tensor_fp32(shape);
    graph.tensor_mut(tensor_id).fill(value);
    tensor_id
}

/// Convolution attributes for a square kernel with a given stride and padding.
fn conv2d_attrs(stride: i64, padding: i64) -> AttrMap {
    let mut attrs = AttrMap::new();
    attrs.insert("strides".into(), Attr::Ints(vec![stride, stride]));
    attrs.insert("padding".into(), Attr::Ints(vec![padding, padding]));
    attrs.insert("dilation".into(), Attr::Ints(vec![1, 1]));
    attrs
}

/// Attributes for the 3x3 stride-2 max pooling used after the stem conv.
fn maxpool_attrs() -> AttrMap {
    let mut attrs = AttrMap::new();
    attrs.insert("kernel".into(), Attr::Ints(vec![3, 3]));
    attrs.insert("strides".into(), Attr::Ints(vec![2, 2]));
    attrs.insert("padding".into(), Attr::Ints(vec![0, 0]));
    attrs
}

/// Adds a Conv2D node with constant weights/biases and returns the output id.
fn add_conv2d(
    graph: &mut Graph,
    input: TensorId,
    in_channels: i64,
    out_channels: i64,
    kernel_size: i64,
    stride: i64,
    padding: i64,
) -> TensorId {
    let (batch, in_height, in_width) = {
        let shape = graph.tensor(input).shape().clone();
        (shape[0], shape[2], shape[3])
    };
    // Output spatial size for a square kernel: (H + 2·padding − kernel)/stride + 1.
    let out_height = (in_height + 2 * padding - kernel_size) / stride + 1;
    let out_width = (in_width + 2 * padding - kernel_size) / stride + 1;
    let weights = add_constant_tensor(
        graph,
        vec![out_channels, in_channels, kernel_size, kernel_size],
        0.01,
    );
    let bias = add_constant_tensor(graph, vec![out_channels], 0.0);
    let output = graph.add_tensor_fp32(vec![batch, out_channels, out_height, out_width]);
    let node = graph.add_node(OpType::Conv2D, conv2d_attrs(stride, padding));
    graph.node_mut(node).add_input(input);
    graph.node_mut(node).add_input(weights);
    graph.node_mut(node).add_input(bias);
    graph.node_mut(node).add_output(output);
    output
}

/// Adds a BatchNorm node (constant gamma=1, beta=0, mean=0, variance=1).
fn add_batch_norm(graph: &mut Graph, input: TensorId, channels: i64) -> TensorId {
    let shape = graph.tensor(input).shape().clone();
    let gamma = add_constant_tensor(graph, vec![channels], 1.0);
    let beta = add_constant_tensor(graph, vec![channels], 0.0);
    let mean = add_constant_tensor(graph, vec![channels], 0.0);
    let variance = add_constant_tensor(graph, vec![channels], 1.0);
    let output = graph.add_tensor_fp32(shape);
    let node = graph.add_node(OpType::BatchNorm, AttrMap::new());
    for tensor_id in [input, gamma, beta, mean, variance] {
        graph.node_mut(node).add_input(tensor_id);
    }
    graph.node_mut(node).add_output(output);
    output
}

/// Adds a ReLU node.
fn add_relu(graph: &mut Graph, input: TensorId) -> TensorId {
    let output = graph.add_tensor_fp32(graph.tensor(input).shape().clone());
    let node = graph.add_node(OpType::Relu, AttrMap::new());
    graph.node_mut(node).add_input(input);
    graph.node_mut(node).add_output(output);
    output
}

/// Adds an element-wise Add node (used for the residual connection).
fn add_add_op(graph: &mut Graph, left: TensorId, right: TensorId) -> TensorId {
    let output = graph.add_tensor_fp32(graph.tensor(left).shape().clone());
    let node = graph.add_node(OpType::Add, AttrMap::new());
    graph.node_mut(node).add_input(left);
    graph.node_mut(node).add_input(right);
    graph.node_mut(node).add_output(output);
    output
}

/// Adds a single residual block:
/// `Conv3x3 → BatchNorm → ReLU → Conv3x3 → BatchNorm → Add(shortcut) → ReLU`.
/// When the shape changes (`stride != 1` or channels differ), the shortcut is
/// a 1x1 conv followed by BatchNorm.
fn add_residual_block(
    graph: &mut Graph,
    input: TensorId,
    in_channels: i64,
    out_channels: i64,
    stride: i64,
) -> TensorId {
    let shortcut = if stride != 1 || in_channels != out_channels {
        let projection = add_conv2d(graph, input, in_channels, out_channels, 1, stride, 0);
        add_batch_norm(graph, projection, out_channels)
    } else {
        input
    };

    let first_conv = add_conv2d(graph, input, in_channels, out_channels, 3, stride, 1);
    let first_bn = add_batch_norm(graph, first_conv, out_channels);
    let first_relu = add_relu(graph, first_bn);
    let second_conv = add_conv2d(graph, first_relu, out_channels, out_channels, 3, 1, 1);
    let second_bn = add_batch_norm(graph, second_conv, out_channels);
    let summed = add_add_op(graph, second_bn, shortcut);
    add_relu(graph, summed)
}

/// Builds a deterministic ResNet-18 as a Fujin `Graph`.
///
/// - `in_channels`: input color channels (usually 3 for RGB).
/// - `num_classes`: classifier output size.
/// - `base_channels`: width of the first stage (real ResNet uses 64).
/// - `height`/`width`: input spatial size (must be ≥ 32 and divisible by 32).
pub fn build_resnet18(
    in_channels: i64,
    num_classes: i64,
    base_channels: i64,
    height: i64,
    width: i64,
) -> Result<Graph> {
    if in_channels <= 0
        || num_classes <= 0
        || base_channels <= 0
        || height < 32
        || width < 32
        || height % 32 != 0
        || width % 32 != 0
    {
        return Err(anyhow!(
            "ResNet18 requires positive channels/classes, dimensions >= 32 and divisible by 32"
        ));
    }

    let mut graph = Graph::new();
    let input = graph.add_tensor_fp32(vec![1, in_channels, height, width]);
    graph.mark_input(input);

    // Stem: 3x3 conv (stride 2) → BatchNorm → ReLU → 3x3 max pool (stride 2).
    let stem = add_conv2d(&mut graph, input, in_channels, base_channels, 3, 2, 1);
    let stem = add_batch_norm(&mut graph, stem, base_channels);
    let stem = add_relu(&mut graph, stem);
    let spatial = (height / 2 - 3) / 2 + 1; // feature-map size after the pool
    let pooled = graph.add_tensor_fp32(vec![1, base_channels, spatial, spatial]);
    let pool_node = graph.add_node(OpType::MaxPool, maxpool_attrs());
    graph.node_mut(pool_node).add_input(stem);
    graph.node_mut(pool_node).add_output(pooled);

    // Four stages of residual blocks; each new stage doubles channels.
    let mut x = pooled;
    let mut current_channels = base_channels;
    for (stage_index, block_count) in [2, 2, 2, 2].into_iter().enumerate() {
        let stage_channels = base_channels * (1_i64 << stage_index);
        for block_index in 0..block_count {
            // The first block of every stage (except stage 0) downsamples.
            let stride = if stage_index > 0 && block_index == 0 {
                2
            } else {
                1
            };
            x = add_residual_block(&mut graph, x, current_channels, stage_channels, stride);
            current_channels = stage_channels;
        }
    }

    // Classification head: average the spatial dims, flatten, linear projection.
    let pooled = graph.add_tensor_fp32(vec![1, current_channels]);
    let pool_node = graph.add_node(OpType::GlobalAvgPool, AttrMap::new());
    graph.node_mut(pool_node).add_input(x);
    graph.node_mut(pool_node).add_output(pooled);

    let flattened = graph.add_tensor_fp32(vec![1, current_channels]);
    let flatten_node = graph.add_node(OpType::Flatten, AttrMap::new());
    graph.node_mut(flatten_node).add_input(pooled);
    graph.node_mut(flatten_node).add_output(flattened);

    let weights = add_constant_tensor(&mut graph, vec![current_channels, num_classes], 0.01);
    let logits = graph.add_tensor_fp32(vec![1, num_classes]);
    let matmul_node = graph.add_node(OpType::MatMul, AttrMap::new());
    graph.node_mut(matmul_node).add_input(flattened);
    graph.node_mut(matmul_node).add_input(weights);
    graph.node_mut(matmul_node).add_output(logits);
    graph.mark_output(logits);
    Ok(graph)
}

/// Default small ResNet-18 (3 input channels, 8 base channels, 32x32 image).
pub fn build_resnet18_default() -> Graph {
    build_resnet18(3, 10, 8, 32, 32).expect("default ResNet18 is valid")
}
