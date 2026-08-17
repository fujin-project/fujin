//! Vision Transformer (ViT) builder.
//!
//! A ViT treats an image as a sequence of small patches ("tokens") and processes
//! that sequence with the same *self-attention* machinery used by text
//! Transformers. Instead of sliding local filters over the image (like a CNN),
//! it lets every token look at every other token, which captures long-range
//! relationships directly.
//!
//! Graph built here (shapes for the default 32x32 image with patch 8):
//!
//! ```text
//! input image [1, 3, 32, 32]
//!   └─ Conv2D (kernel=stride=patch)  → patch embedding: [1, D, 4, 4]
//!   └─ Reshape + Transpose           → token sequence:  [1, 16, D]
//!   └─ Concat + Add                  → prepend class token + positional embedding
//!   └─ depth × TransformerBlock      → [1, 17, D]
//!   └─ LayerNorm + Reshape + MatMul  → classification logits
//! ```
//!
//! Each TransformerBlock is (with residual `Add`s):
//!
//! ```text
//! x ──LayerNorm── Linear(3D)──Split──per-head reshape/transpose
//! │                                        │
//! │   attention = Softmax(Q·Kᵀ/√d)·V       │
//! │                                        │
//! └── Add ──LayerNorm── Linear──GELU──Linear──Add── x'
//! ```
//!
//! Weights are small constants so the graph is deterministic and easy to
//! inspect. This is a didactic model, not a trained checkpoint — it exists to
//! make the shapes and data flow visible (`docs/AI_CONCEPTS.md` §4–5).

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

/// Builds an `AttrMap` from (attribute name, value) pairs, e.g. conv strides.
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

/// A linear (fully connected) layer: `MatMul` against a constant weight matrix
/// of shape `[input_features, output_features]`.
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

/// LayerNorm over the trailing dimension `feature_dim` (ONNX `axis=-1`).
fn add_layer_norm(graph: &mut Graph, input_tensor: TensorId, feature_dim: i64) -> TensorId {
    let scale = add_constant_tensor(graph, vec![feature_dim], 1.0);
    let bias = add_constant_tensor(graph, vec![feature_dim], 0.0);
    let output_shape = graph.tensor(input_tensor).shape().clone();
    add_op_node(
        graph,
        OpType::LayerNorm,
        &[input_tensor, scale, bias],
        output_shape,
        build_attrs(&[("axis", Attr::Int(-1)), ("epsilon", Attr::Float(1e-5))]),
    )
}

fn add_add_op(graph: &mut Graph, left: TensorId, right: TensorId) -> TensorId {
    add_op_node(
        graph,
        OpType::Add,
        &[left, right],
        graph.tensor(left).shape().clone(),
        AttrMap::new(),
    )
}

fn add_mul_op(graph: &mut Graph, left: TensorId, right: TensorId) -> TensorId {
    add_op_node(
        graph,
        OpType::Mul,
        &[left, right],
        graph.tensor(left).shape().clone(),
        AttrMap::new(),
    )
}

/// Adds one full transformer block (multi-head attention + MLP, both residual).
fn add_transformer_block(
    graph: &mut Graph,
    input_tensor: TensorId,
    embed_dim: i64,
    heads: i64,
) -> TensorId {
    let head_dim = embed_dim / heads;
    let tokens = graph.tensor(input_tensor).shape()[1];

    // --- Multi-head self-attention -----------------------------------------
    let attention_residual = input_tensor;

    // Project normalized tokens into query (Q), key (K) and value (V) with a
    // single linear layer of width 3*embed_dim, then Split it into three.
    let normalized = add_layer_norm(graph, input_tensor, embed_dim);
    let qkv = add_matmul_layer(graph, normalized, embed_dim, 3 * embed_dim);

    let parts: Vec<TensorId> = (0..3)
        .map(|_| graph.add_tensor_fp32(vec![1, tokens, embed_dim]))
        .collect();
    let split_node = graph.add_node(
        OpType::Split,
        build_attrs(&[
            ("axis", Attr::Int(-1)),
            ("split", Attr::Ints(vec![embed_dim; 3])),
        ]),
    );
    graph.node_mut(split_node).add_input(qkv);
    for &part in &parts {
        graph.node_mut(split_node).add_output(part);
    }

    // Rearrange each head slice to [1, heads, tokens, head_dim] so the batched
    // MatMul below computes attention independently for every head.
    let queries = add_op_node(
        graph,
        OpType::Reshape,
        &[parts[0]],
        vec![1, heads, tokens, head_dim],
        build_attrs(&[("shape", Attr::Ints(vec![1, heads, tokens, head_dim]))]),
    );
    let keys = add_op_node(
        graph,
        OpType::Reshape,
        &[parts[1]],
        vec![1, heads, tokens, head_dim],
        build_attrs(&[("shape", Attr::Ints(vec![1, heads, tokens, head_dim]))]),
    );
    let values = add_op_node(
        graph,
        OpType::Reshape,
        &[parts[2]],
        vec![1, heads, tokens, head_dim],
        build_attrs(&[("shape", Attr::Ints(vec![1, heads, tokens, head_dim]))]),
    );

    // Scaled dot-product attention: weights = Softmax(Q·Kᵀ/√d), then output
    // = weights·V. The scale 1/√d keeps the dot products in a stable range.
    let keys_transposed = add_op_node(
        graph,
        OpType::Transpose,
        &[keys],
        vec![1, heads, head_dim, tokens],
        build_attrs(&[("perm", Attr::Ints(vec![0, 1, 3, 2]))]),
    );
    let scores = add_op_node(
        graph,
        OpType::MatMul,
        &[queries, keys_transposed],
        vec![1, heads, tokens, tokens],
        AttrMap::new(),
    );
    let scale = add_constant_tensor(graph, vec![1], 1.0 / (head_dim as f32).sqrt());
    let scores = add_mul_op(graph, scores, scale);
    let attention_weights = add_op_node(
        graph,
        OpType::Softmax,
        &[scores],
        vec![1, heads, tokens, tokens],
        build_attrs(&[("axis", Attr::Int(-1))]),
    );
    let attended = add_op_node(
        graph,
        OpType::MatMul,
        &[attention_weights, values],
        vec![1, heads, tokens, head_dim],
        AttrMap::new(),
    );

    // Merge the heads back into one embed_dim vector per token, then project.
    let attended = add_op_node(
        graph,
        OpType::Transpose,
        &[attended],
        vec![1, tokens, heads, head_dim],
        build_attrs(&[("perm", Attr::Ints(vec![0, 2, 1, 3]))]),
    );
    let attended = add_op_node(
        graph,
        OpType::Reshape,
        &[attended],
        vec![1, tokens, embed_dim],
        build_attrs(&[("shape", Attr::Ints(vec![1, tokens, embed_dim]))]),
    );
    let projected = add_matmul_layer(graph, attended, embed_dim, embed_dim);
    let attention_output = add_add_op(graph, attention_residual, projected);

    // --- MLP (feed-forward) -------------------------------------------------
    let mlp_residual = attention_output;
    let normalized = add_layer_norm(graph, attention_output, embed_dim);
    let hidden = add_matmul_layer(graph, normalized, embed_dim, embed_dim * 2);
    let activated = add_op_node(
        graph,
        OpType::Gelu,
        &[hidden],
        vec![1, tokens, embed_dim * 2],
        AttrMap::new(),
    );
    let projected = add_matmul_layer(graph, activated, embed_dim * 2, embed_dim);
    add_add_op(graph, mlp_residual, projected)
}

/// Builds a deterministic Vision Transformer as a Fujin `Graph`.
///
/// - `image_size`: height/width of the square input image.
/// - `patch_size`: side of each image patch (must divide `image_size`).
/// - `embed_dim`: vector width of every token (must be divisible by `heads`).
/// - `heads`: number of independent attention heads.
/// - `depth`: number of stacked transformer blocks.
/// - `num_classes`: classifier output size.
pub fn build_vit(
    image_size: i64,
    patch_size: i64,
    embed_dim: i64,
    heads: i64,
    depth: i64,
    num_classes: i64,
) -> Result<Graph> {
    if image_size <= 0
        || patch_size <= 0
        || image_size % patch_size != 0
        || embed_dim <= 0
        || heads <= 0
        || embed_dim % heads != 0
        || depth <= 0
        || num_classes <= 0
    {
        return Err(anyhow!(
            "ViT dimensions must be positive, divisible, and embed_dim divisible by heads"
        ));
    }
    let num_patches = (image_size / patch_size) * (image_size / patch_size);
    let tokens = num_patches + 1; // sequence length including the class token

    let mut graph = Graph::new();
    let input = graph.add_tensor_fp32(vec![1, 3, image_size, image_size]);
    graph.mark_input(input);

    // Patch embedding: a strided Conv2D maps each patch to one embedding vector.
    let patch_weights =
        add_constant_tensor(&mut graph, vec![embed_dim, 3, patch_size, patch_size], 0.01);
    let patch_features = add_op_node(
        &mut graph,
        OpType::Conv2D,
        &[input, patch_weights],
        vec![
            1,
            embed_dim,
            image_size / patch_size,
            image_size / patch_size,
        ],
        build_attrs(&[
            ("strides", Attr::Ints(vec![patch_size, patch_size])),
            ("padding", Attr::Ints(vec![0, 0])),
            ("dilation", Attr::Ints(vec![1, 1])),
        ]),
    );

    // Flatten the spatial grid into a token sequence: [1, num_patches, embed].
    let sequence = add_op_node(
        &mut graph,
        OpType::Reshape,
        &[patch_features],
        vec![1, embed_dim, num_patches],
        build_attrs(&[("shape", Attr::Ints(vec![1, embed_dim, num_patches]))]),
    );
    let sequence = add_op_node(
        &mut graph,
        OpType::Transpose,
        &[sequence],
        vec![1, num_patches, embed_dim],
        build_attrs(&[("perm", Attr::Ints(vec![0, 2, 1]))]),
    );

    // Prepend a learnable class token, then add the positional embedding that
    // encodes where each patch came from (lost when the grid was flattened).
    let class_token = add_constant_tensor(&mut graph, vec![1, 1, embed_dim], 0.01);
    let mut x = add_op_node(
        &mut graph,
        OpType::Concat,
        &[class_token, sequence],
        vec![1, tokens, embed_dim],
        build_attrs(&[("axis", Attr::Int(1))]),
    );
    let positional_embedding = add_constant_tensor(&mut graph, vec![1, tokens, embed_dim], 0.001);
    x = add_add_op(&mut graph, x, positional_embedding);

    // Stack `depth` transformer blocks.
    for _ in 0..depth {
        x = add_transformer_block(&mut graph, x, embed_dim, heads);
    }

    // Classification head: normalize, flatten the tokens, project to logits.
    let normalized = add_layer_norm(&mut graph, x, embed_dim);
    let flat = add_op_node(
        &mut graph,
        OpType::Reshape,
        &[normalized],
        vec![1, tokens * embed_dim],
        build_attrs(&[("shape", Attr::Ints(vec![1, tokens * embed_dim]))]),
    );
    let logits = add_matmul_layer(&mut graph, flat, tokens * embed_dim, num_classes);
    graph.mark_output(logits);
    Ok(graph)
}

/// Default small ViT (32x32 image, patch 8, embedding 32, 4 heads, 2 blocks).
pub fn build_vit_default() -> Graph {
    build_vit(32, 8, 32, 4, 2, 10).expect("default ViT is valid")
}
