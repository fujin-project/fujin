//! `Int8KernelPass` — collapses the QDQ pattern around Conv2D/MatMul into a
//! single quantized node (PLAN 2.3): attrs `quantized=true` + `quant_scale`
//! (the statically known weight scale). The collapsed kernel quantizes
//! activations at runtime (per-tensor scale), accumulates i8 x i8 -> i32 and
//! dequantizes once: `out = acc * (scale_a * scale_w) + bias`.
//!
//! Handles both shapes produced by `QuantizationPass`:
//! - weights-only: weight edge is `DequantizeLinear(int8) -> op` — the DQ is
//!   removed and the op reads the int8 weight directly;
//! - dynamic: additionally `Q -> op -> DQ` on the activation side — both
//!   markers are removed and the op reads the fp32 activation directly.

use super::super::graph::Graph;
use super::super::node::OpType;
use super::super::types::{Attr, DataType};
use super::Pass;
use anyhow::{anyhow, Result};

pub struct Int8KernelPass;

impl Pass for Int8KernelPass {
    fn name(&self) -> &'static str {
        "int8_kernel"
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn run(&mut self, graph: &mut Graph) -> Result<()> {
        let order = graph.topological_sort();
        let mut to_remove: Vec<usize> = Vec::new();

        for node_id in order {
            let op = graph.node(node_id).op_type();
            if !matches!(op, OpType::Conv2D | OpType::FusedConvRelu | OpType::MatMul) {
                continue;
            }
            let relu = op == OpType::FusedConvRelu;
            let inputs = graph.node(node_id).inputs().to_vec();

            // Weight side: input 1 must end up as an INT8 tensor.
            let mut weight_slot = inputs[1];
            if let Some(prod) = graph.producer_of(weight_slot) {
                if graph.node(prod).op_type() == OpType::DequantizeLinear {
                    weight_slot = graph.node(prod).inputs()[0];
                    to_remove.push(prod);
                }
            }
            if graph.tensor(weight_slot).dtype() != DataType::INT8 {
                // Not collapsible (no int8 weight). Drop the dynamic
                // output-DQ marker if any: it can never execute (its input
                // would be fp32) and its output's consumers move back to the
                // op output.
                let outs = graph.node(node_id).outputs().to_vec();
                if outs.len() == 1 {
                    for &c in &graph.consumers_of(outs[0]) {
                        if graph.node(c).op_type() == OpType::DequantizeLinear {
                            let dq_out = graph.node(c).outputs()[0];
                            for &dc in &graph.consumers_of(dq_out) {
                                graph.replace_input(dc, dq_out, outs[0]);
                            }
                            graph.replace_graph_output(dq_out, outs[0]);
                            to_remove.push(c);
                        }
                    }
                }
                continue;
            }
            let scale_w = graph
                .tensor(weight_slot)
                .scale()
                .ok_or_else(|| anyhow!("int8 weight tensor has no recorded scale"))?;

            // Activation side: input 0 may be produced by a QuantizeLinear.
            let activation_slot = inputs[0];
            if let Some(prod) = graph.producer_of(activation_slot) {
                if graph.node(prod).op_type() == OpType::QuantizeLinear {
                    let original = graph.node(prod).inputs()[0];
                    graph.node_mut(node_id).set_input(0, original);
                    to_remove.push(prod);
                }
            }

            // Output side: a DequantizeLinear consumer can be removed — after
            // the collapse the quantized kernel writes fp32 directly, so the
            // DQ's output replaces the op's output for every consumer.
            let outs = graph.node(node_id).outputs().to_vec();
            if outs.len() == 1 {
                let consumers = graph.consumers_of(outs[0]);
                let dq_consumers: Vec<usize> = consumers
                    .iter()
                    .copied()
                    .filter(|&c| graph.node(c).op_type() == OpType::DequantizeLinear)
                    .collect();
                if dq_consumers.len() == 1 {
                    let dq = dq_consumers[0];
                    let dq_out = graph.node(dq).outputs()[0];
                    for &c in &consumers {
                        if c != dq {
                            graph.replace_input(c, outs[0], dq_out);
                        }
                    }
                    graph.node_mut(node_id).set_outputs(vec![dq_out]);
                    to_remove.push(dq);
                }
            }

            graph.node_mut(node_id).set_input(1, weight_slot);
            let mut attrs = graph.node(node_id).attrs().clone();
            attrs.insert("quantized".into(), Attr::Bool(true));
            attrs.insert("quant_scale".into(), Attr::Float(scale_w as f64));
            if relu {
                attrs.insert("relu".into(), Attr::Bool(true));
            }
            graph.node_mut(node_id).set_attrs(attrs);
        }

        to_remove.sort_unstable();
        to_remove.dedup();
        for id in to_remove.iter().rev() {
            graph.remove_node(*id);
        }
        graph.cleanup_dead_tensors();
        Ok(())
    }
}
