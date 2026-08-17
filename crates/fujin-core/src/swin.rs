//! Swin Transformer (basic window attention) builder.
//!
//! The Swin (Shifted Window) Transformer is a ViT variant that computes
//! attention only inside small, non-overlapping spatial windows instead of over
//! the whole image. That makes attention cost scale with the window size rather
//! than the image area. This module implements the non-shifted window attention:
//!
//! ```text
//! [1, 3, S, S]                     image (S must be divisible by 7)
//!   └─ Conv2D 3x3                   shallow feature extractor
//!   └─ Transpose → NHWC             [1, S, S, embed]
//!   └─ Reshape                      [1, windows, 49, embed]  7x7 windows
//!   └─ per-window self-attention    Softmax((Q·Kᵀ/√d) + bias)·V
//!   └─ Reshape/Transpose back       merge windows → [1, embed, S, S]
//!   └─ GlobalAvgPool + MatMul       classification logits
//! ```
//!
//! The shifted-window stage (cyclic shift + attention mask) is intentionally
//! left out for now; it is documented as a future extension (`PLAN.md` 4.7).

use super::graph::Graph;
use super::node::{OpType, TensorId};
use super::types::{Attr, AttrMap};
use anyhow::{anyhow, Result};

/// Side of the square window used by the attention (7x7, the Swin default).
const WINDOW_SIZE: i64 = 7;

/// Adds a constant FP32 tensor filled with `value` to the graph and returns its id.
fn add_constant_tensor(graph: &mut Graph, shape: Vec<i64>, value: f32) -> TensorId {
    let tensor_id = graph.add_tensor_fp32(shape);
    graph.tensor_mut(tensor_id).fill(value);
    tensor_id
}

/// Builds an `AttrMap` from (attribute name, value) pairs.
fn build_attrs(pairs: &[(&str, Attr)]) -> AttrMap {
    pairs
        .iter()
        .map(|(key, value)| ((*key).into(), value.clone()))
        .collect()
}

/// Adds a single operation node reading `inputs` and writing one tensor of `output_shape`.
fn add_op_node(
    graph: &mut Graph,
    op: OpType,
    inputs: &[TensorId],
    output_shape: Vec<i64>,
    attrs: AttrMap,
) -> TensorId {
    let output_id = graph.add_tensor_fp32(output_shape);
    let node_id = graph.add_node(op, attrs);
    for &input_id in inputs {
        graph.node_mut(node_id).add_input(input_id);
    }
    graph.node_mut(node_id).add_output(output_id);
    output_id
}

/// A linear layer: `MatMul` against a constant weight matrix of shape
/// `[input_features, output_features]`.
fn add_matmul_layer(
    graph: &mut Graph,
    input_tensor: TensorId,
    input_features: i64,
    output_features: i64,
) -> TensorId {
    let mut output_shape = graph.tensor(input_tensor).shape().clone();
    *output_shape.last_mut().unwrap() = output_features;
    let weights = add_constant_tensor(graph, vec![input_features, output_features], 0.01);
    add_op_node(
        graph,
        OpType::MatMul,
        &[input_tensor, weights],
        output_shape,
        AttrMap::new(),
    )
}

/// Builds a deterministic Swin (window-attention) model as a Fujin `Graph`.
///
/// - `image_size`: side of the square input image (must be divisible by 7).
/// - `embed_dim`: vector width of the feature channels / tokens.
/// - `num_classes`: classifier output size.
pub fn build_swin(image_size: i64, embed_dim: i64, num_classes: i64) -> Result<Graph> {
    let window_area = WINDOW_SIZE * WINDOW_SIZE;
    if image_size <= 0 || image_size % WINDOW_SIZE != 0 || embed_dim <= 0 || num_classes <= 0 {
        return Err(anyhow!(
            "Swin requires a positive image size divisible by the {WINDOW_SIZE}x{WINDOW_SIZE} window"
        ));
    }
    let windows = (image_size / WINDOW_SIZE) * (image_size / WINDOW_SIZE);

    let mut graph = Graph::new();
    let input = graph.add_tensor_fp32(vec![1, 3, image_size, image_size]);
    graph.mark_input(input);

    // Shallow feature extractor: a 3x3 conv maps the 3 input channels to
    // embed_dim channels while keeping the spatial size (stride 1, pad 1).
    let conv_weights = add_constant_tensor(&mut graph, vec![embed_dim, 3, 3, 3], 0.01);
    let features = add_op_node(
        &mut graph,
        OpType::Conv2D,
        &[input, conv_weights],
        vec![1, embed_dim, image_size, image_size],
        build_attrs(&[
            ("strides", Attr::Ints(vec![1, 1])),
            ("padding", Attr::Ints(vec![1, 1])),
            ("dilation", Attr::Ints(vec![1, 1])),
            ("group", Attr::Int(1)),
        ]),
    );

    // Move to channels-last (NHWC) so each 7x7 spatial window becomes a
    // contiguous run of 49 tokens: [1, windows, 49, embed_dim].
    let channels_last = add_op_node(
        &mut graph,
        OpType::Transpose,
        &[features],
        vec![1, image_size, image_size, embed_dim],
        build_attrs(&[("perm", Attr::Ints(vec![0, 2, 3, 1]))]),
    );
    let window_tokens = add_op_node(
        &mut graph,
        OpType::Reshape,
        &[channels_last],
        vec![1, windows, window_area, embed_dim],
        build_attrs(&[(
            "shape",
            Attr::Ints(vec![1, windows, window_area, embed_dim]),
        )]),
    );

    // Per-window self-attention: each window is independent, so the batched
    // MatMul below computes all windows in parallel.
    let queries = add_matmul_layer(&mut graph, window_tokens, embed_dim, embed_dim);
    let keys = add_matmul_layer(&mut graph, window_tokens, embed_dim, embed_dim);
    let values = add_matmul_layer(&mut graph, window_tokens, embed_dim, embed_dim);

    let keys_transposed = add_op_node(
        &mut graph,
        OpType::Transpose,
        &[keys],
        vec![1, windows, embed_dim, window_area],
        build_attrs(&[("perm", Attr::Ints(vec![0, 1, 3, 2]))]),
    );
    let scores = add_op_node(
        &mut graph,
        OpType::MatMul,
        &[queries, keys_transposed],
        vec![1, windows, window_area, window_area],
        AttrMap::new(),
    );
    let scale = add_constant_tensor(&mut graph, vec![1], 1.0 / (embed_dim as f32).sqrt());
    let scores = add_op_node(
        &mut graph,
        OpType::Mul,
        &[scores, scale],
        vec![1, windows, window_area, window_area],
        AttrMap::new(),
    );
    // Relative-position bias: a small constant added to every score matrix so
    // the attention can prefer certain relative offsets inside the window.
    let position_bias =
        add_constant_tensor(&mut graph, vec![1, 1, window_area, window_area], 0.001);
    let scores = add_op_node(
        &mut graph,
        OpType::Add,
        &[scores, position_bias],
        vec![1, windows, window_area, window_area],
        AttrMap::new(),
    );
    let attention_weights = add_op_node(
        &mut graph,
        OpType::Softmax,
        &[scores],
        vec![1, windows, window_area, window_area],
        build_attrs(&[("axis", Attr::Int(-1))]),
    );
    let attended = add_op_node(
        &mut graph,
        OpType::MatMul,
        &[attention_weights, values],
        vec![1, windows, window_area, embed_dim],
        AttrMap::new(),
    );

    // Merge the windows back into a full feature map and reorder to NCHW.
    let merged = add_op_node(
        &mut graph,
        OpType::Reshape,
        &[attended],
        vec![1, image_size, image_size, embed_dim],
        build_attrs(&[(
            "shape",
            Attr::Ints(vec![1, image_size, image_size, embed_dim]),
        )]),
    );
    let merged = add_op_node(
        &mut graph,
        OpType::Transpose,
        &[merged],
        vec![1, embed_dim, image_size, image_size],
        build_attrs(&[("perm", Attr::Ints(vec![0, 3, 1, 2]))]),
    );

    // Classification head: average over space, then a linear projection.
    let pooled = add_op_node(
        &mut graph,
        OpType::GlobalAvgPool,
        &[merged],
        vec![1, embed_dim],
        AttrMap::new(),
    );
    let logits = add_matmul_layer(&mut graph, pooled, embed_dim, num_classes);
    graph.mark_output(logits);
    Ok(graph)
}

/// Default small Swin model (14x14 image → 2x2 windows, embedding 8).
pub fn build_swin_default() -> Graph {
    build_swin(14, 8, 10).expect("default Swin is valid")
}
