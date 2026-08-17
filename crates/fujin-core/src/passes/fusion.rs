//! `FusionPass` — BN folding + ConvReLU fusion (PLAN 2.4, PLAN_MATH §3).
//!
//! - BN fold: `Conv2D -> BatchNorm` with constant gamma/beta/mean/var folds
//!   into the conv weights and bias (`w' = w·c`, `b' = b·c + s` with
//!   `c = γ/√(σ²+ε)`, `s = β − μ·c`, per channel) and the BN node is removed.
//!   Not bit-exact by nature (PLAN_MATH §3.3) — the CLI validates with tol
//!   1e-5; the pass itself only rewrites the graph.
//! - Bias-Add absorption: `Conv2D -> Add(const)` (ONNX models express the
//!   conv bias this way, e.g. mnist) absorbs the constant into the conv bias.
//! - ConvReLU fusion: `Conv2D -> Relu` becomes `FusedConvRelu` (bit-exact).
//!
//! The pass is backend-aware: it only produces a node the backend supports.

use super::super::backend::Backend;
use super::super::graph::{Graph, NodeId};
use super::super::node::{Node, OpType, TensorId};
use super::super::types::{Attr, AttrMap, DataType};
use super::Pass;
use anyhow::Result;

pub struct FusionPass<'a> {
    pub backend: &'a dyn Backend,
}

impl<'a> FusionPass<'a> {
    fn probe(&self, op: OpType, attrs: &AttrMap) -> bool {
        self.backend.supports(&Node::new(0, op, attrs.clone()))
    }

    /// `Conv2D -> [Add(const)] -> BatchNorm` with constant BN params folds
    /// the BN into the conv. Returns true when folded.
    fn fold_batch_norm(&self, graph: &mut Graph) -> Result<()> {
        let order = graph.topological_sort();
        for conv_id in order {
            // Node removal reindexes the graph; processed ids are ascending
            // and removed nodes are always consumers (higher ids), so a
            // captured id past the new length is the end of valid work.
            if conv_id >= graph.nodes().len() {
                break;
            }
            if graph.node(conv_id).op_type() != OpType::Conv2D {
                continue;
            }
            let conv_out = graph.node(conv_id).outputs()[0];
            for &consumer in &graph.consumers_of(conv_out) {
                match graph.node(consumer).op_type() {
                    OpType::BatchNorm => {
                        self.fold_bn(graph, conv_id, consumer, None)?;
                    }
                    OpType::Add => {
                        let add_out = graph.node(consumer).outputs()[0];
                        let add_consumers = graph.consumers_of(add_out);
                        if add_consumers.len() == 1
                            && graph.node(add_consumers[0]).op_type() == OpType::BatchNorm
                        {
                            let other = other_input(graph, consumer, conv_out);
                            if let Some(other) = other {
                                if graph.producer_of(other).is_none() {
                                    self.fold_bn(
                                        graph,
                                        conv_id,
                                        add_consumers[0],
                                        Some((consumer, other)),
                                    )?;
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn fold_bn(
        &self,
        graph: &mut Graph,
        conv_id: NodeId,
        bn_id: NodeId,
        bias_add: Option<(NodeId, TensorId)>,
    ) -> Result<()> {
        let bn = graph.node(bn_id);
        let bn_inputs = bn.inputs().to_vec();
        if bn_inputs.len() != 5 {
            return Ok(());
        }
        let gamma = bn_inputs[1];
        let beta = bn_inputs[2];
        let mean = bn_inputs[3];
        let variance = bn_inputs[4];
        let weights = graph.node(conv_id).inputs()[1];
        let out_channels = graph.tensor(weights).shape()[0];

        let eps = match bn.attrs().get("eps") {
            Some(Attr::Float(v)) => *v,
            _ => 1e-5,
        };
        for &p in &[gamma, beta, mean, variance] {
            if graph.producer_of(p).is_some() {
                return Ok(());
            }
            if graph.tensor(p).dtype() != DataType::FP32 || graph.tensor(p).numel() != out_channels
            {
                return Ok(());
            }
        }

        // c[o] = γ·(1/√(σ²+ε)), s[o] = β − μ·c — same fp32 expression order
        // as reference_ops::batch_norm so the fold matches an unfused BN run
        // as closely as possible.
        let gamma_data = graph.tensor(gamma).data_fp32().unwrap();
        let beta_data = graph.tensor(beta).data_fp32().unwrap();
        let mean_data = graph.tensor(mean).data_fp32().unwrap();
        let variance_data = graph.tensor(variance).data_fp32().unwrap();
        let c: Vec<f32> = (0..out_channels)
            .map(|o| {
                gamma_data[o as usize] * (1.0f32 / (variance_data[o as usize] + eps as f32).sqrt())
            })
            .collect();
        let s: Vec<f32> = (0..out_channels)
            .map(|o| beta_data[o as usize] - mean_data[o as usize] * c[o as usize])
            .collect();

        // Probe the result (an ordinary Conv2D, possibly with a bias input).
        if !self.probe(OpType::Conv2D, graph.node(conv_id).attrs()) {
            return Ok(());
        }

        // Fold into weights: w'[o, :] = w[o, :] · c[o].
        {
            let w_data = graph.tensor_mut(weights).data_fp32_mut().unwrap();
            let per_plane = w_data.len() / out_channels as usize;
            for o in 0..out_channels as usize {
                for k in 0..per_plane {
                    w_data[o * per_plane + k] *= c[o];
                }
            }
        }

        // Fold into bias: b'[o] = b[o]·c[o] + s[o] (b from the conv's own
        // bias input, the absorbed Add constant, or zero).
        let conv_inputs = graph.node(conv_id).inputs().to_vec();
        let mut bias_slot = conv_inputs.get(2).copied();
        if let Some((add_id, const_t)) = bias_add {
            if graph.consumers_of(const_t).len() == 1 {
                let shape = graph.tensor(const_t).shape().clone();
                if shape != vec![out_channels] {
                    graph.tensor_mut(const_t).reshape(vec![out_channels]);
                }
                bias_slot = Some(const_t);
                graph.remove_node(add_id);
            } else {
                return Ok(());
            }
        }

        let bias_data: Vec<f32> = match bias_slot {
            Some(b) => graph.tensor(b).data_fp32().unwrap().to_vec(),
            None => vec![0.0; out_channels as usize],
        };
        let mut bias_new = vec![0.0f32; out_channels as usize];
        for o in 0..out_channels as usize {
            bias_new[o] = bias_data[o] * c[o] + s[o];
        }
        match bias_slot {
            Some(b) => {
                graph
                    .tensor_mut(b)
                    .data_fp32_mut()
                    .unwrap()
                    .copy_from_slice(&bias_new);
            }
            None => {
                let b = graph.add_tensor_fp32(vec![out_channels]);
                graph
                    .tensor_mut(b)
                    .data_fp32_mut()
                    .unwrap()
                    .copy_from_slice(&bias_new);
                graph.node_mut(conv_id).add_input(b);
            }
        }

        // Rewire: the BN output becomes the conv output; drop the BN node.
        let bn_out = graph.node(bn_id).outputs()[0];
        graph.node_mut(conv_id).set_outputs(vec![bn_out]);
        graph.remove_node(bn_id);
        Ok(())
    }

    /// `Conv2D -> Add(const) -> Relu` absorbs the constant into the conv bias
    /// (bit-exact) and `Conv2D -> Relu` becomes `FusedConvRelu` (bit-exact).
    fn fuse_conv_relu(&self, graph: &mut Graph) -> Result<()> {
        let order = graph.topological_sort();
        let mut to_remove: Vec<usize> = Vec::new();

        for conv_id in order {
            if conv_id >= graph.nodes().len() {
                break;
            }
            if graph.node(conv_id).op_type() != OpType::Conv2D {
                continue;
            }
            let conv_out = graph.node(conv_id).outputs()[0];
            let consumers = graph.consumers_of(conv_out);
            if consumers.len() != 1 {
                continue;
            }
            let consumer = consumers[0];

            // Determine the relu to fuse and, when the conv bias is a
            // separate Add(const), the add to absorb. All conditions are
            // checked before any mutation.
            let mut add_to_remove: Option<usize> = None;
            let mut const_bias: Option<TensorId> = None;
            let (relu_id, relu_out) = match graph.node(consumer).op_type() {
                OpType::Relu => (consumer, graph.node(consumer).outputs()[0]),
                OpType::Add => {
                    let other = other_input(graph, consumer, conv_out);
                    let Some(other) = other else { continue };
                    if graph.producer_of(other).is_some()
                        || graph.tensor(other).dtype() != DataType::FP32
                        || graph.consumers_of(other).len() != 1
                    {
                        continue;
                    }
                    let add_out = graph.node(consumer).outputs()[0];
                    let relu_consumers = graph.consumers_of(add_out);
                    if relu_consumers.len() != 1
                        || graph.node(relu_consumers[0]).op_type() != OpType::Relu
                    {
                        continue;
                    }
                    add_to_remove = Some(consumer);
                    const_bias = Some(other);
                    (
                        relu_consumers[0],
                        graph.node(relu_consumers[0]).outputs()[0],
                    )
                }
                _ => continue,
            };

            if !self.probe(OpType::FusedConvRelu, graph.node(conv_id).attrs()) {
                continue;
            }

            if let Some(const_t) = const_bias {
                let out_channels = graph.tensor(graph.node(conv_id).inputs()[1]).shape()[0];
                let shape = graph.tensor(const_t).shape().clone();
                if shape != vec![out_channels] {
                    graph.tensor_mut(const_t).reshape(vec![out_channels]);
                }
                graph.node_mut(conv_id).add_input(const_t);
            }
            if let Some(add_id) = add_to_remove {
                let add_out = graph.node(add_id).outputs()[0];
                graph.node_mut(conv_id).set_outputs(vec![add_out]);
                to_remove.push(add_id);
            }
            graph.node_mut(conv_id).set_op(OpType::FusedConvRelu);
            graph.node_mut(conv_id).set_outputs(vec![relu_out]);
            to_remove.push(relu_id);
        }

        to_remove.sort_unstable();
        to_remove.dedup();
        for id in to_remove.iter().rev() {
            graph.remove_node(*id);
        }
        Ok(())
    }
}

fn other_input(graph: &Graph, node: NodeId, input: TensorId) -> Option<TensorId> {
    graph
        .node(node)
        .inputs()
        .iter()
        .copied()
        .find(|&t| t != input)
}

impl Pass for FusionPass<'_> {
    fn name(&self) -> &'static str {
        "fuse"
    }

    fn run(&mut self, graph: &mut Graph) -> Result<()> {
        self.fold_batch_norm(graph)?;
        self.fuse_conv_relu(graph)?;
        graph.cleanup_dead_tensors();
        Ok(())
    }
}
