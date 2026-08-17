//! `PruningPass` — unstructured magnitude pruning (PLAN 2.5, PLAN_MATH §5).
//!
//! For every constant FP32 weight tensor of Conv2D/MatMul/Linear/
//! ConvTranspose2D, the `k = floor(p·n)` elements with the smallest
//! `(|w|, row-major index)` (lexicographic, ties broken by index) are set to
//! exactly `0.0`. Achieved sparsity is `floor(p·n)/n` (within ±1% for
//! `n ≥ 100`), recorded per layer.
//!
//! Pipeline position: before fusion/quantization (pruned zeros map to `q = 0`
//! exactly and contribute 0 to int8 products; folding/quantizing a smaller
//! magnitude range keeps the survivors' scale finer).

use super::super::graph::Graph;
use super::super::node::OpType;
use super::super::types::DataType;
use super::Pass;
use anyhow::Result;

pub struct PruningPass {
    /// Target sparsity fraction in [0, 1]. `1.0` zeroes everything.
    pub target_sparsity: f64,
    layer_sparsity: Vec<(usize, f64)>,
}

impl Default for PruningPass {
    fn default() -> Self {
        PruningPass {
            target_sparsity: 0.5,
            layer_sparsity: Vec::new(),
        }
    }
}

impl PruningPass {
    pub fn new(target_sparsity: f64) -> Self {
        PruningPass {
            target_sparsity: target_sparsity.clamp(0.0, 1.0),
            layer_sparsity: Vec::new(),
        }
    }

    /// (node id, achieved sparsity) per pruned layer, from the last run.
    pub fn layer_sparsity(&self) -> &[(usize, f64)] {
        &self.layer_sparsity
    }
}

fn weight_slot(op: OpType) -> Option<usize> {
    match op {
        OpType::Conv2D | OpType::ConvTranspose2D | OpType::MatMul | OpType::Linear => Some(1),
        _ => None,
    }
}

impl Pass for PruningPass {
    fn name(&self) -> &'static str {
        "prune"
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn run(&mut self, graph: &mut Graph) -> Result<()> {
        self.layer_sparsity.clear();
        let order = graph.topological_sort();
        for node_id in order {
            let op = graph.node(node_id).op_type();
            let Some(slot) = weight_slot(op) else {
                continue;
            };
            let inputs = graph.node(node_id).inputs().to_vec();
            if inputs.len() <= slot {
                continue;
            }
            let w = inputs[slot];
            if graph.producer_of(w).is_some() || graph.tensor(w).dtype() != DataType::FP32 {
                continue;
            }
            let n = graph.tensor(w).numel() as usize;
            if n == 0 {
                continue;
            }
            let k = ((self.target_sparsity * n as f64).floor() as usize).min(n);
            if k == 0 {
                continue;
            }
            let data = graph.tensor(w).data_fp32().unwrap();
            let mut ranked: Vec<(f32, usize)> = (0..n).map(|i| (data[i].abs(), i)).collect();
            ranked.sort_by(|a, b| {
                a.0.partial_cmp(&b.0)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(a.1.cmp(&b.1))
            });
            let zeros: Vec<usize> = ranked.iter().take(k).map(|&(_, i)| i).collect();
            let data_mut = graph.tensor_mut(w).data_fp32_mut().unwrap();
            for &i in &zeros {
                data_mut[i] = 0.0;
            }
            self.layer_sparsity.push((node_id, k as f64 / n as f64));
        }
        Ok(())
    }
}
