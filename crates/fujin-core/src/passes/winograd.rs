//! `WinogradPass` — transforms eligible Conv2D weights into the Winograd
//! F(2,3) domain (PLAN 2.6, PLAN_MATH §4): `U = G·g·Gᵀ` per (o, ic), node
//! becomes `WinogradConv2D` with weights `[O, IC, 4, 4]`. CPU-only.
//!
//! Eligibility: FP32 (not `quantized`), 3x3 kernel, stride 1, dilation 1.
//! An immediately following single-consumer `Relu` is absorbed via the
//! `relu` attr (the kernel applies `max(Y, 0)` after the output transform —
//! max is exact, so composition error stays at winograd level).
//!
//! Note: unstructured pruning does NOT compose with Winograd (zeroed entries
//! become nonzero in U); winograd is opt-in per conv and runs after pruning.

use super::super::graph::Graph;
use super::super::node::OpType;
use super::super::reference_ops::winograd_transform_weights;
use super::super::shape_inference::parse_conv_attrs;
use super::super::types::{Attr, DataType, MemoryLayout};
use super::Pass;
use anyhow::Result;

pub struct WinogradPass;

impl Pass for WinogradPass {
    fn name(&self) -> &'static str {
        "winograd"
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn run(&mut self, graph: &mut Graph) -> Result<()> {
        let order = graph.topological_sort();
        let mut to_remove: Vec<usize> = Vec::new();

        for conv_id in order {
            let node = graph.node(conv_id);
            if node.op_type() != OpType::Conv2D {
                continue;
            }
            if matches!(node.attrs().get("quantized"), Some(Attr::Bool(true))) {
                continue;
            }
            let params = parse_conv_attrs(node.attrs());
            if params.vertical_stride != 1
                || params.horizontal_stride != 1
                || params.vertical_dilation != 1
                || params.horizontal_dilation != 1
            {
                continue;
            }
            let weights = graph.node(conv_id).inputs()[1];
            let w_shape = graph.tensor(weights).shape().to_vec();
            if w_shape.len() != 4 || w_shape[2] != 3 || w_shape[3] != 3 {
                continue;
            }
            if graph.tensor(weights).dtype() != DataType::FP32 {
                continue;
            }

            // Absorb a following single-consumer Relu.
            let mut relu_attr = false;
            let mut relu_id = None;
            let outs = graph.node(conv_id).outputs().to_vec();
            if outs.len() == 1 {
                let consumers = graph.consumers_of(outs[0]);
                if consumers.len() == 1 && graph.node(consumers[0]).op_type() == OpType::Relu {
                    relu_attr = true;
                    relu_id = Some(consumers[0]);
                }
            }

            let (out_channels, in_channels) = (w_shape[0], w_shape[1]);
            let u_tensor = graph.add_tensor(
                vec![out_channels, in_channels, 4, 4],
                DataType::FP32,
                MemoryLayout::NCHW,
            );
            {
                let w_data = graph.tensor(weights).data_fp32().unwrap().to_vec();
                let u_data = graph.tensor_mut(u_tensor).data_fp32_mut().unwrap();
                for o in 0..out_channels {
                    for ic in 0..in_channels {
                        let mut g = [[0.0f32; 3]; 3];
                        for ky in 0..3usize {
                            for kx in 0..3usize {
                                g[ky][kx] =
                                    w_data[((o * in_channels + ic) * 9 + ky as i64 * 3 + kx as i64)
                                        as usize];
                            }
                        }
                        let u = winograd_transform_weights(&g);
                        let base = ((o * in_channels + ic) * 16) as usize;
                        for r in 0..4usize {
                            for c in 0..4usize {
                                u_data[base + r * 4 + c] = u[r][c];
                            }
                        }
                    }
                }
            }

            let mut attrs = graph.node(conv_id).attrs().clone();
            if relu_attr {
                attrs.insert("relu".into(), Attr::Bool(true));
            }
            graph.node_mut(conv_id).set_op(OpType::WinogradConv2D);
            graph.node_mut(conv_id).set_attrs(attrs);
            graph.node_mut(conv_id).set_input(1, u_tensor);
            if let Some(rid) = relu_id {
                let relu_out = graph.node(rid).outputs()[0];
                graph.node_mut(conv_id).set_outputs(vec![relu_out]);
                to_remove.push(rid);
            }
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
