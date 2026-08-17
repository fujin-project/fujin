use super::activations;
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
            Relu | Sigmoid
                | Erf
                | Gelu
                | Softmax
                | LayerNorm
                | Add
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
                | Transpose
                | Split
                | Conv3D
                | QuantizeLinear
                | DequantizeLinear
                | FusedConvRelu
                | WinogradConv2D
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
            Sigmoid => {
                let (ins, out) = partition(tensors, &is, out_id)?;
                activations::sigmoid(ins[0], out)
            }
            Erf => {
                let (ins, out) = partition(tensors, &is, out_id)?;
                activations::erf(ins[0], out)
            }
            Gelu => {
                let approximate_tanh =
                    matches!(attrs.get("approximate"), Some(Attr::Str(v)) if v == "tanh");
                let (ins, out) = partition(tensors, &is, out_id)?;
                activations::gelu(ins[0], out, approximate_tanh)
            }
            Softmax => {
                let axis = match attrs.get("axis") {
                    Some(Attr::Int(v)) => *v,
                    _ => -1,
                };
                let (ins, out) = partition(tensors, &is, out_id)?;
                activations::softmax(ins[0], out, axis)
            }
            LayerNorm => {
                let epsilon = match attrs.get("epsilon").or_else(|| attrs.get("eps")) {
                    Some(Attr::Float(v)) => *v as f32,
                    _ => 1e-5,
                };
                let axis = match attrs.get("axis") {
                    Some(Attr::Int(v)) => *v,
                    _ => -1,
                };
                let (ins, out) = partition(tensors, &is, out_id)?;
                let scale = ins.get(1).copied();
                let bias = ins.get(2).copied();
                activations::layer_norm(ins[0], scale, bias, out, epsilon, axis)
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
            Conv2D | FusedConvRelu => {
                let (ins, out) = partition(tensors, &is, out_id)?;
                let bias = if is.len() > 2 { Some(ins[2]) } else { None };
                if matches!(attrs.get("quantized"), Some(Attr::Bool(true))) {
                    let scale_w = match attrs.get("quant_scale") {
                        Some(Attr::Float(v)) => *v as f32,
                        _ => return Err(anyhow!("quantized Conv2D requires quant_scale attr")),
                    };
                    let relu = node.op_type() == FusedConvRelu
                        || matches!(attrs.get("relu"), Some(Attr::Bool(true)));
                    ops::conv2d_int8(ins[0], ins[1], bias, out, attrs, scale_w, relu)
                } else if node.op_type() == FusedConvRelu {
                    ops::conv2d_relu(ins[0], ins[1], bias, out, attrs)
                } else {
                    ops::conv2d(ins[0], ins[1], bias, out, attrs)
                }
            }
            Conv3D => {
                let (ins, out) = partition(tensors, &is, out_id)?;
                let bias = if is.len() > 2 { Some(ins[2]) } else { None };
                ops::conv3d(ins[0], ins[1], bias, out, attrs)
            }
            WinogradConv2D => {
                let (ins, out) = partition(tensors, &is, out_id)?;
                let bias = if is.len() > 2 { Some(ins[2]) } else { None };
                let relu = matches!(attrs.get("relu"), Some(Attr::Bool(true)));
                ops::conv2d_winograd(ins[0], ins[1], bias, out, attrs, relu)
            }
            QuantizeLinear => {
                let (ins, out) = partition(tensors, &is, out_id)?;
                ops::quantize_linear(ins[0], out)
            }
            DequantizeLinear => {
                let (ins, out) = partition(tensors, &is, out_id)?;
                let scale = match ins[0].scale() {
                    Some(s) => s,
                    None => match attrs.get("scale") {
                        Some(Attr::Float(v)) => *v as f32,
                        _ => {
                            return Err(anyhow!(
                            "DequantizeLinear: no scale available (tensor scale or 'scale' attr)"
                        ))
                        }
                    },
                };
                ops::dequantize_linear(ins[0], out, scale)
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
            Transpose => {
                let (ins, out) = partition(tensors, &is, out_id)?;
                ops::transpose(ins[0], out, attrs)
            }
            Split => {
                // Split writes to several output tensors at once, so we cannot
                // use the single-output `partition` helper. We clone the input
                // once and copy each contiguous slice (along `axis`) into its
                // own output tensor, staying borrow-safe without raw pointers.
                if is.len() != 1 || out.is_empty() {
                    return Err(anyhow!("Split requires one input and outputs"));
                }
                let input = tensors[is[0]].clone();
                let rank = input.shape().len();
                let mut axis = match attrs.get("axis") {
                    Some(Attr::Int(v)) => *v,
                    _ => 0,
                };
                if axis < 0 {
                    axis += rank as i64;
                }
                if axis < 0 || axis >= rank as i64 {
                    return Err(anyhow!("Split: invalid axis"));
                }
                let axis = axis as usize;
                let sizes = match attrs.get("split") {
                    Some(Attr::Ints(v)) if v.len() == out.len() => v.clone(),
                    _ if input.shape()[axis] % out.len() as i64 == 0 => {
                        vec![input.shape()[axis] / out.len() as i64; out.len()]
                    }
                    _ => return Err(anyhow!("Split: missing or invalid split sizes")),
                };
                let inner: i64 = input.shape()[axis + 1..].iter().product();
                let outer: i64 = input.shape()[..axis].iter().product();
                let source = input
                    .data_fp32()
                    .ok_or_else(|| anyhow!("Split requires FP32 input"))?
                    .to_vec();
                let axis_len = input.shape()[axis];
                let mut offset = 0;
                for (&output_id, &size) in out.iter().zip(&sizes) {
                    let tensor = &mut tensors[output_id];
                    let mut shape = input.shape().clone();
                    shape[axis] = size;
                    tensor.reshape(shape);
                    let dest = tensor
                        .data_fp32_mut()
                        .ok_or_else(|| anyhow!("Split requires FP32 outputs"))?;
                    let block = size * inner;
                    for outer_index in 0..outer {
                        let src = (outer_index * axis_len * inner + offset * inner) as usize;
                        let dst = (outer_index * block) as usize;
                        dest[dst..dst + block as usize]
                            .copy_from_slice(&source[src..src + block as usize]);
                    }
                    offset += size;
                }
                Ok(())
            }
            MatMul => {
                let (ins, out) = partition(tensors, &is, out_id)?;
                if matches!(attrs.get("quantized"), Some(Attr::Bool(true))) {
                    let scale_w = match attrs.get("quant_scale") {
                        Some(Attr::Float(v)) => *v as f32,
                        _ => return Err(anyhow!("quantized MatMul requires quant_scale attr")),
                    };
                    ops::matmul_int8(ins[0], ins[1], out, scale_w)
                } else {
                    ops::matmul(ins[0], ins[1], out)
                }
            }
            _ => Err(anyhow!(
                "CPUBackend: unsupported op {}",
                node.op_type().name()
            )),
        }
    }
}
