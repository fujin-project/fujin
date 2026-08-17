//! Activation and normalization operations used by CNNs and Transformers.
//!
//! These are *elementwise or per-row* operations — they either transform each
//! value independently (Sigmoid, Erf, GELU) or normalize groups of values
//! (Softmax, LayerNorm). They are the "non-linearity" and "stability" pieces
//! that make neural networks able to learn and to train reliably.
//!
//! Formulas (see `docs/AI_CONCEPTS.md` for the intuition):
//!
//! ```text
//! sigmoid(x)      = 1 / (1 + exp(-x))
//! gelu(x)         = 0.5·x·(1 + erf(x/√2))            (approximate="tanh" variant too)
//! softmax(x)      = exp(x - max(x)) / Σ exp(x - max(x))   (numerically stable)
//! layer_norm(x)   = (x - mean) / √(var + ε) · γ + β       (mean/var over `axis..`)
//! ```

use super::tensor::Tensor;
use anyhow::{anyhow, Result};

/// Applies a scalar function `f` to every element of `input`, writing to `output`.
fn unary(input: &Tensor, output: &mut Tensor, f: impl Fn(f32) -> f32) -> Result<()> {
    let input_data = input
        .data_fp32()
        .ok_or_else(|| anyhow!("activation requires FP32 input"))?;
    output.reshape(input.shape().clone());
    let output_data = output
        .data_fp32_mut()
        .ok_or_else(|| anyhow!("activation requires FP32 output"))?;
    for (value, result) in input_data.iter().zip(output_data.iter_mut()) {
        *result = f(*value);
    }
    Ok(())
}

/// Sigmoid: compresses every value into (0, 1): `1/(1 + exp(-x))`.
/// Computed in a branch to avoid large intermediate `exp` for very negative x.
pub fn sigmoid(input: &Tensor, output: &mut Tensor) -> Result<()> {
    unary(input, output, |x| {
        if x >= 0.0 {
            1.0 / (1.0 + (-x).exp())
        } else {
            let e = x.exp();
            e / (1.0 + e)
        }
    })
}

/// Error function: `erf(x) = (2/√π)·∫₀ˣ e^(-t²) dt`.
/// Approximated with the Abramowitz-Stegun 7.1.26 polynomial (max error ≈ 1.5e-7).
pub fn erf(input: &Tensor, output: &mut Tensor) -> Result<()> {
    unary(input, output, erf_scalar)
}

/// GELU activation: `0.5·x·(1 + erf(x/√2))` for `approximate=false`,
/// or the faster `tanh` approximation for `approximate=true`.
pub fn gelu(input: &Tensor, output: &mut Tensor, approximate_tanh: bool) -> Result<()> {
    unary(input, output, |x| {
        if approximate_tanh {
            let inner = std::f32::consts::FRAC_2_SQRT_PI * (x + 0.044715 * x * x * x);
            0.5 * x * (1.0 + inner.tanh())
        } else {
            0.5 * x * (1.0 + erf_scalar(x * std::f32::consts::FRAC_1_SQRT_2))
        }
    })
}

fn erf_scalar(x: f32) -> f32 {
    // Abramowitz-Stegun 7.1.26. For x >= 0: erf(x) ≈ 1 − p(t)·e^(−x²),
    // with t = 1/(1 + 0.3275911·x). Odd function, so sign is applied after.
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let polynomial = (((((1.061_405_4 * t - 1.453_152_1) * t) + 1.421_413_8) * t - 0.284_496_72)
        * t
        + 0.254_829_6)
        * t;
    sign * (1.0 - polynomial * (-x * x).exp())
}

/// Softmax with ONNX v13 semantics: it normalizes over the dimensions from
/// `axis` to the end (default `axis=-1`, the last dimension). Subtracting the
/// row maximum keeps `exp` from overflowing on large inputs.
pub fn softmax(input: &Tensor, output: &mut Tensor, axis: i64) -> Result<()> {
    let shape = input.shape();
    if shape.is_empty() {
        return Err(anyhow!("Softmax requires a non-empty shape"));
    }
    let rank = shape.len() as i64;
    let axis = if axis < 0 { axis + rank } else { axis };
    if !(0..rank).contains(&axis) {
        return Err(anyhow!("Softmax axis {axis} is out of range"));
    }
    let axis = axis as usize;
    let axis_len = shape[axis] as usize;
    let inner = shape[axis + 1..].iter().product::<i64>() as usize;
    let outer = shape[..axis].iter().product::<i64>() as usize;
    let input_data = input
        .data_fp32()
        .ok_or_else(|| anyhow!("Softmax requires FP32 input"))?;
    output.reshape(shape.clone());
    let output_data = output
        .data_fp32_mut()
        .ok_or_else(|| anyhow!("Softmax requires FP32 output"))?;
    for outer_index in 0..outer {
        for inner_index in 0..inner {
            let base = outer_index * axis_len * inner + inner_index;
            let max = (0..axis_len)
                .map(|k| input_data[base + k * inner])
                .fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0;
            for k in 0..axis_len {
                let value = (input_data[base + k * inner] - max).exp();
                output_data[base + k * inner] = value;
                sum += value;
            }
            for k in 0..axis_len {
                output_data[base + k * inner] /= sum;
            }
        }
    }
    Ok(())
}

/// LayerNorm: normalizes each slice from `axis..` (default `axis=-1`) to zero
/// mean and unit variance, then applies an optional per-feature scale and bias:
/// `y = (x − mean)/√(var + ε)·γ + β`. `epsilon` avoids division by zero.
pub fn layer_norm(
    input: &Tensor,
    scale: Option<&Tensor>,
    bias: Option<&Tensor>,
    output: &mut Tensor,
    epsilon: f32,
    axis: i64,
) -> Result<()> {
    let shape = input.shape();
    if shape.is_empty() {
        return Err(anyhow!("LayerNorm requires a non-empty shape"));
    }
    let rank = shape.len() as i64;
    let axis = if axis < 0 { axis + rank } else { axis };
    if !(0..rank).contains(&axis) {
        return Err(anyhow!("LayerNorm axis {axis} is out of range"));
    }
    let axis = axis as usize;
    let normalized = shape[axis..].iter().product::<i64>() as usize;
    let outer = shape[..axis].iter().product::<i64>() as usize;
    let input_data = input
        .data_fp32()
        .ok_or_else(|| anyhow!("LayerNorm requires FP32 input"))?;
    let scale_data = scale
        .map(|t| {
            t.data_fp32()
                .ok_or_else(|| anyhow!("LayerNorm scale requires FP32"))
        })
        .transpose()?;
    let bias_data = bias
        .map(|t| {
            t.data_fp32()
                .ok_or_else(|| anyhow!("LayerNorm bias requires FP32"))
        })
        .transpose()?;
    for data in [scale_data, bias_data].into_iter().flatten() {
        if data.len() != 1 && data.len() != normalized {
            return Err(anyhow!("LayerNorm scale/bias has incompatible size"));
        }
    }
    output.reshape(shape.clone());
    let output_data = output
        .data_fp32_mut()
        .ok_or_else(|| anyhow!("LayerNorm requires FP32 output"))?;
    for group in 0..outer {
        let start = group * normalized;
        let values = &input_data[start..start + normalized];
        let mean = values.iter().sum::<f32>() / normalized as f32;
        let variance =
            values.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / normalized as f32;
        let inv_std = (variance + epsilon).sqrt().recip();
        for i in 0..normalized {
            let scale_value =
                scale_data.map_or(1.0, |data| data[if data.len() == 1 { 0 } else { i }]);
            let bias_value =
                bias_data.map_or(0.0, |data| data[if data.len() == 1 { 0 } else { i }]);
            output_data[start + i] = (values[i] - mean) * inv_std * scale_value + bias_value;
        }
    }
    Ok(())
}
