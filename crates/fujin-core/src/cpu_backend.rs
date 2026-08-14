use super::backend::Backend;
use super::max_pool::max_pool_2d;
use super::node::Node;
use super::reference_ops as ops;
use super::tensor::Tensor;
use super::types::Attr;
use anyhow::{anyhow, Result};

// Gathers immutable references to the input tensors and a mutable reference
// to the output tensor, all taken from disjoint regions of the same slice.
fn partition<'a>(
    tensors: &'a mut [Tensor],
    ins: &[usize],
    out: usize,
) -> Result<(Vec<&'a Tensor>, &'a mut Tensor)> {
    let (left, right) = tensors.split_at_mut(out);
    let (output, rest) = right
        .split_first_mut()
        .ok_or_else(|| anyhow!("no output tensor"))?;
    let rest: &[Tensor] = rest;
    let mut input_refs = Vec::with_capacity(ins.len());
    for &i in ins {
        if i < out {
            input_refs.push(&left[i]);
        } else if i > out {
            input_refs.push(&rest[i - out - 1]);
        }
    }
    Ok((input_refs, output))
}

#[derive(Default)]
pub struct CpuBackend;

impl CpuBackend {
    pub fn new() -> Self {
        CpuBackend
    }
}

impl Backend for CpuBackend {
    fn name(&self) -> &'static str {
        "CPU"
    }

    fn supports(&self, node: &Node) -> bool {
        use super::node::OpType::*;
        matches!(
            node.op_type(),
            Relu | Add
                | Mul
                | MaxPool
                | Conv2D
                | BatchNorm
                | Concat
                | ConvTranspose2D
                | GlobalAvgPool
                | Flatten
                | Linear
                | Reshape
                | MatMul
        )
    }

    fn execute(&mut self, tensors: &mut [Tensor], node: &Node) -> Result<()> {
        use super::node::OpType::*;
        let attrs = node.attrs();
        let is = node.inputs().to_vec();
        let out = node.outputs().to_vec();
        let out_id = *out.first().ok_or_else(|| anyhow!("node has no output"))?;

        match node.op_type() {
            Relu => {
                let (ins, out) = partition(tensors, &is, out_id)?;
                ops::relu(ins[0], out)
            }
            Add => {
                let (ins, out) = partition(tensors, &is, out_id)?;
                ops::add(ins[0], ins[1], out)
            }
            Mul => {
                let (ins, out) = partition(tensors, &is, out_id)?;
                ops::mul(ins[0], ins[1], out)
            }
            MaxPool => {
                let (ins, out) = partition(tensors, &is, out_id)?;
                max_pool_2d(ins[0], out, attrs)
            }
            Conv2D => {
                let (ins, out) = partition(tensors, &is, out_id)?;
                let bias = if is.len() > 2 { Some(ins[2]) } else { None };
                ops::conv2d(ins[0], ins[1], bias, out, attrs)
            }
            BatchNorm => {
                let (ins, out) = partition(tensors, &is, out_id)?;
                let eps = match attrs.get("eps") {
                    Some(Attr::Float(v)) => *v,
                    _ => 1e-5,
                };
                ops::batch_norm(ins[0], ins[1], ins[2], ins[3], ins[4], out, eps)
            }
            Concat => {
                let axis = match attrs.get("axis") {
                    Some(Attr::Int(v)) => *v,
                    _ => 1,
                };
                let (ins, out) = partition(tensors, &is, out_id)?;
                ops::concat(&ins, out, axis)
            }
            ConvTranspose2D => {
                let (ins, out) = partition(tensors, &is, out_id)?;
                let bias = if is.len() > 2 { Some(ins[2]) } else { None };
                ops::conv_transpose2d(ins[0], ins[1], bias, out, attrs)
            }
            GlobalAvgPool => {
                let (ins, out) = partition(tensors, &is, out_id)?;
                ops::global_avg_pool(ins[0], out)
            }
            Flatten => {
                let (ins, out) = partition(tensors, &is, out_id)?;
                ops::flatten(ins[0], out)
            }
            Linear => {
                let (ins, out) = partition(tensors, &is, out_id)?;
                let bias = if is.len() > 2 { Some(ins[2]) } else { None };
                ops::linear(ins[0], ins[1], bias, out)
            }
            Reshape => {
                let (ins, out) = partition(tensors, &is, out_id)?;
                ops::reshape(ins[0], out, attrs)
            }
            MatMul => {
                let (ins, out) = partition(tensors, &is, out_id)?;
                ops::matmul(ins[0], ins[1], out)
            }
            _ => Err(anyhow!(
                "CPUBackend: unsupported op {}",
                node.op_type().name()
            )),
        }
    }
}
