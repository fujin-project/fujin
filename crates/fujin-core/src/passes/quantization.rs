//! Dynamic PTQ via the ONNX QDQ pattern (PLAN 2.3, PLAN_MATH §1).
//!
//! - Weights (v1, `weights_only = true`): constant FP32 weights of
//!   Conv2D/MatMul/Linear are replaced by an INT8 tensor plus a
//!   `DequantizeLinear` edge; the scale is symmetric per-tensor
//!   `max|w|/127` and stored both on the int8 tensor and as a node attr.
//! - Activations (v2, `weights_only = false`): `QuantizeLinear`/`DequantizeLinear`
//!   markers are inserted around each quantized op; the activation scale is
//!   computed at runtime. The graph is executable in this intermediate state
//!   only after `Int8KernelPass` collapses the markers into int8 kernels —
//!   before that, a FP32 op would read an INT8 tensor and panic.

use super::super::graph::{Graph, NodeId};
use super::super::node::{OpType, TensorId};
use super::super::reference_ops;
use super::super::tensor::Tensor;
use super::super::types::{Attr, AttrMap, DataType, MemoryLayout};
use super::Pass;
use anyhow::{anyhow, Result};

pub struct QuantizationPass {
    pub weights_only: bool,
}

impl Default for QuantizationPass {
    fn default() -> Self {
        QuantizationPass { weights_only: true }
    }
}

impl QuantizationPass {
    fn quantize_weight(
        &self,
        graph: &mut Graph,
        node: NodeId,
        slot: usize,
        weight: TensorId,
    ) -> Result<()> {
        // Quantize through standalone tensors to avoid aliased borrows, then
        // install the int8 data + scale in the graph.
        let shape = graph.tensor(weight).shape().clone();
        let mut src = Tensor::fp32(shape.clone());
        let data = graph.tensor(weight).data_fp32().unwrap();
        src.data_fp32_mut().unwrap().copy_from_slice(data);
        let mut wq = Tensor::int8(shape.clone());
        reference_ops::quantize_linear(&src, &mut wq)?;
        let scale = wq
            .scale()
            .ok_or_else(|| anyhow!("quantize_linear did not record a scale"))?;

        let wq_t = graph.add_tensor(shape.clone(), DataType::INT8, MemoryLayout::NCHW);
        graph
            .tensor_mut(wq_t)
            .data_int8_mut()
            .unwrap()
            .copy_from_slice(wq.data_int8().unwrap());
        graph.tensor_mut(wq_t).set_scale(Some(scale));

        let out_fp32 = graph.add_tensor_fp32(shape);
        let mut attrs = AttrMap::new();
        attrs.insert("scale".into(), Attr::Float(scale as f64));
        let dq = graph.add_node(OpType::DequantizeLinear, attrs);
        graph.node_mut(dq).add_input(wq_t);
        graph.node_mut(dq).add_output(out_fp32);
        graph.node_mut(node).set_input(slot, out_fp32);
        Ok(())
    }

    fn insert_dynamic_quantization(&self, graph: &mut Graph, node: NodeId) -> Result<()> {
        let op = graph.node(node).op_type();
        let inputs = graph.node(node).inputs().to_vec();
        for (i, &t) in inputs.iter().enumerate() {
            if is_bias_slot(op, i) {
                continue;
            }
            if graph.producer_of(t).is_some() || graph.tensor(t).dtype() != DataType::FP32 {
                continue;
            }
            let shape = graph.tensor(t).shape().clone();
            let q_out = graph.add_tensor(shape, DataType::INT8, MemoryLayout::NCHW);
            let q = graph.add_node(OpType::QuantizeLinear, AttrMap::new());
            graph.node_mut(q).add_input(t);
            graph.node_mut(q).add_output(q_out);
            graph.node_mut(node).set_input(i, q_out);
        }
        if graph.node(node).outputs().len() == 1 {
            let out_t = graph.node(node).outputs()[0];
            let shape = graph.tensor(out_t).shape().clone();
            let dq_out = graph.add_tensor_fp32(shape);
            let dq = graph.add_node(OpType::DequantizeLinear, AttrMap::new());
            graph.node_mut(dq).add_input(out_t);
            graph.node_mut(dq).add_output(dq_out);
            graph.replace_graph_output(out_t, dq_out);
        }
        Ok(())
    }
}

fn is_bias_slot(op: OpType, input_index: usize) -> bool {
    matches!(
        (op, input_index),
        (OpType::Conv2D | OpType::FusedConvRelu, 2) | (OpType::Linear, 2)
    )
}

impl Pass for QuantizationPass {
    fn name(&self) -> &'static str {
        "quantize"
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn run(&mut self, graph: &mut Graph) -> Result<()> {
        let order = graph.topological_sort();
        for node_id in order {
            let op = graph.node(node_id).op_type();
            if !matches!(
                op,
                OpType::Conv2D | OpType::FusedConvRelu | OpType::MatMul | OpType::Linear
            ) {
                continue;
            }
            // Weight-style quantization for constant FP32 inputs (bias stays
            // fp32; graph inputs are activations, never weights).
            let inputs = graph.node(node_id).inputs().to_vec();
            for (i, &t) in inputs.iter().enumerate() {
                if is_bias_slot(op, i) {
                    continue;
                }
                if graph.inputs().contains(&t) {
                    continue;
                }
                if graph.producer_of(t).is_some() {
                    continue;
                }
                if graph.tensor(t).dtype() != DataType::FP32 {
                    continue;
                }
                self.quantize_weight(graph, node_id, i, t)?;
            }
            if !self.weights_only {
                self.insert_dynamic_quantization(graph, node_id)?;
            }
        }
        graph.cleanup_dead_tensors();
        Ok(())
    }
}
