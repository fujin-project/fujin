use super::shape_inference::{broadcast_shapes, parse_conv_attrs, resolve_conv_dim};
use super::tensor::Tensor;
use super::types::{Attr, AttrMap, Shape};
use anyhow::{anyhow, Result};

fn broadcast_strides(shape: &Shape, output_rank: usize) -> Vec<i64> {
    let mut strides = vec![0i64; output_rank];
    let offset = output_rank - shape.len();
    let mut stride = 1i64;
    for (i, dim) in shape.iter().enumerate().rev() {
        let d = offset + i;
        strides[d] = if *dim > 1 { stride } else { 0 };
        stride *= dim;
    }
    strides
}

fn binary_elementwise<T: Fn(f32, f32) -> f32>(
    lhs: &Tensor,
    rhs: &Tensor,
    output: &mut Tensor,
    combine: T,
) -> Result<()> {
    let output_shape = broadcast_shapes(lhs.shape(), rhs.shape())
        .ok_or_else(|| anyhow!("binary op: shapes are not broadcast-compatible"))?;
    output.reshape(output_shape.clone());
    let count = output_shape.iter().product::<i64>();

    let lhs_strides = broadcast_strides(lhs.shape(), output_shape.len());
    let rhs_strides = broadcast_strides(rhs.shape(), output_shape.len());
    let lhs_data = lhs.data_fp32().unwrap();
    let rhs_data = rhs.data_fp32().unwrap();
    let output_data = output.data_fp32_mut().unwrap();

    let rank = output_shape.len() as i64;
    for i in 0..count {
        let mut rem = i;
        let mut lhs_index = 0i64;
        let mut rhs_index = 0i64;
        for dim in (0..rank).rev() {
            let position = rem % output_shape[dim as usize];
            rem /= output_shape[dim as usize];
            lhs_index += position * lhs_strides[dim as usize];
            rhs_index += position * rhs_strides[dim as usize];
        }
        output_data[i as usize] =
            combine(lhs_data[lhs_index as usize], rhs_data[rhs_index as usize]);
    }
    Ok(())
}

pub fn conv2d(
    input: &Tensor,
    weights: &Tensor,
    bias: Option<&Tensor>,
    output: &mut Tensor,
    attrs: &AttrMap,
) -> Result<()> {
    let input_shape = input.shape();
    let weights_shape = weights.shape();
    let batch_size = input_shape[0];
    let in_channels = input_shape[1];
    let input_height = input_shape[2];
    let input_width = input_shape[3];
    let output_channels = weights_shape[0];
    let kernel_height = weights_shape[2];
    let kernel_width = weights_shape[3];

    let params = parse_conv_attrs(attrs);
    let mut pt = params.pad_top;
    let mut pb = params.pad_bottom;
    let mut pl = params.pad_left;
    let mut pr = params.pad_right;
    let output_height = resolve_conv_dim(
        input_height,
        kernel_height,
        params.vertical_stride,
        &mut pt,
        &mut pb,
        params.vertical_dilation,
        &params.auto_pad,
    );
    let output_width = resolve_conv_dim(
        input_width,
        kernel_width,
        params.horizontal_stride,
        &mut pl,
        &mut pr,
        params.horizontal_dilation,
        &params.auto_pad,
    );
    let (pad_top, _pad_bottom, pad_left, _pad_right) = (pt, pb, pl, pr);

    output.reshape(vec![
        batch_size,
        output_channels,
        output_height,
        output_width,
    ]);

    let input_data = input.data_fp32().unwrap();
    let weights_data = weights.data_fp32().unwrap();
    let output_data = output.data_fp32_mut().unwrap();
    let bias_data = bias.map(|b| b.data_fp32().unwrap());

    for batch in 0..batch_size {
        for out_channel in 0..output_channels {
            for output_y in 0..output_height {
                for output_x in 0..output_width {
                    let mut accumulator = 0.0f32;
                    for in_channel in 0..in_channels {
                        for kernel_y in 0..kernel_height {
                            for kernel_x in 0..kernel_width {
                                let input_y = output_y * params.vertical_stride
                                    + kernel_y * params.vertical_dilation
                                    - pad_top;
                                let input_x = output_x * params.horizontal_stride
                                    + kernel_x * params.horizontal_dilation
                                    - pad_left;
                                if input_y >= 0
                                    && input_y < input_height
                                    && input_x >= 0
                                    && input_x < input_width
                                {
                                    let input_index =
                                        batch * in_channels * input_height * input_width
                                            + in_channel * input_height * input_width
                                            + input_y * input_width
                                            + input_x;
                                    let weight_index =
                                        out_channel * in_channels * kernel_height * kernel_width
                                            + in_channel * kernel_height * kernel_width
                                            + kernel_y * kernel_width
                                            + kernel_x;
                                    accumulator += input_data[input_index as usize]
                                        * weights_data[weight_index as usize];
                                }
                            }
                        }
                    }
                    if let Some(bias) = bias_data {
                        accumulator += bias[out_channel as usize];
                    }
                    let output_index = batch * output_channels * output_height * output_width
                        + out_channel * output_height * output_width
                        + output_y * output_width
                        + output_x;
                    output_data[output_index as usize] = accumulator;
                }
            }
        }
    }
    Ok(())
}

pub fn batch_norm(
    input: &Tensor,
    gamma: &Tensor,
    beta: &Tensor,
    mean: &Tensor,
    variance: &Tensor,
    output: &mut Tensor,
    eps: f64,
) -> Result<()> {
    output.reshape(input.shape().clone());
    let batch_size = input.shape()[0];
    let channels = input.shape()[1];
    let height = input.shape()[2];
    let width = input.shape()[3];
    let input_data = input.data_fp32().unwrap();
    let gamma_data = gamma.data_fp32().unwrap();
    let beta_data = beta.data_fp32().unwrap();
    let mean_data = mean.data_fp32().unwrap();
    let variance_data = variance.data_fp32().unwrap();
    let output_data = output.data_fp32_mut().unwrap();

    for batch in 0..batch_size {
        for channel in 0..channels {
            let channel_mean = mean_data[channel as usize];
            let inverse_std_dev = 1.0f32 / (variance_data[channel as usize] + eps as f32).sqrt();
            let channel_scale = gamma_data[channel as usize] * inverse_std_dev;
            let channel_shift = beta_data[channel as usize] - channel_mean * channel_scale;
            for row in 0..height {
                for column in 0..width {
                    let index = batch * channels * height * width
                        + channel * height * width
                        + row * width
                        + column;
                    output_data[index as usize] =
                        input_data[index as usize] * channel_scale + channel_shift;
                }
            }
        }
    }
    Ok(())
}

pub fn relu(input: &Tensor, output: &mut Tensor) -> Result<()> {
    output.reshape(input.shape().clone());
    let input_data = input.data_fp32().unwrap();
    let output_data = output.data_fp32_mut().unwrap();
    for (i, v) in input_data.iter().enumerate() {
        output_data[i] = if *v > 0.0 { *v } else { 0.0 };
    }
    Ok(())
}

pub fn add(lhs: &Tensor, rhs: &Tensor, output: &mut Tensor) -> Result<()> {
    binary_elementwise(lhs, rhs, output, |l, r| l + r)
}

pub fn mul(lhs: &Tensor, rhs: &Tensor, output: &mut Tensor) -> Result<()> {
    binary_elementwise(lhs, rhs, output, |l, r| l * r)
}

pub fn concat(inputs: &[&Tensor], output: &mut Tensor, axis: i64) -> Result<()> {
    if inputs.is_empty() {
        return Ok(());
    }
    let mut output_shape = inputs[0].shape().clone();
    let mut resolved_axis = axis;
    if resolved_axis < 0 {
        resolved_axis += output_shape.len() as i64;
    }
    output_shape[resolved_axis as usize] = 0;
    for input in inputs {
        output_shape[resolved_axis as usize] += input.shape()[resolved_axis as usize];
    }
    output.reshape(output_shape.clone());

    let output_data = output.data_fp32_mut().unwrap();
    let inner_size: i64 = output_shape[(resolved_axis as usize + 1)..]
        .iter()
        .product();
    let outer_blocks: i64 = output_shape[..(resolved_axis as usize)].iter().product();

    for outer in 0..outer_blocks {
        let mut offset = outer * output_shape[resolved_axis as usize] * inner_size;
        for input in inputs {
            let segment_size = input.shape()[resolved_axis as usize] * inner_size;
            let src_offset = outer * input.shape()[resolved_axis as usize] * inner_size;
            let source = input.data_fp32().unwrap();
            for k in 0..segment_size {
                output_data[(offset + k) as usize] = source[(src_offset + k) as usize];
            }
            offset += segment_size;
        }
    }
    Ok(())
}

pub fn conv_transpose2d(
    input: &Tensor,
    weights: &Tensor,
    bias: Option<&Tensor>,
    output: &mut Tensor,
    attrs: &AttrMap,
) -> Result<()> {
    let input_shape = input.shape();
    let weights_shape = weights.shape();
    let batch_size = input_shape[0];
    let in_channels = input_shape[1];
    let input_height = input_shape[2];
    let input_width = input_shape[3];
    let output_channels = weights_shape[1];
    let kernel_height = weights_shape[2];
    let kernel_width = weights_shape[3];

    let params = parse_conv_attrs(attrs);
    let effective_height = params.vertical_dilation * (kernel_height - 1) + 1;
    let effective_width = params.horizontal_dilation * (kernel_width - 1) + 1;
    let output_height =
        (input_height - 1) * params.vertical_stride - params.pad_top - params.pad_bottom
            + effective_height
            + params.output_pad_bottom;
    let output_width =
        (input_width - 1) * params.horizontal_stride - params.pad_left - params.pad_right
            + effective_width
            + params.output_pad_right;

    output.reshape(vec![
        batch_size,
        output_channels,
        output_height,
        output_width,
    ]);
    output.fill(0.0f32);

    let input_data = input.data_fp32().unwrap();
    let weights_data = weights.data_fp32().unwrap();
    let output_data = output.data_fp32_mut().unwrap();
    let bias_data = bias.map(|b| b.data_fp32().unwrap());

    for batch in 0..batch_size {
        for in_channel in 0..in_channels {
            for input_y in 0..input_height {
                for input_x in 0..input_width {
                    let input_value = input_data[(batch * in_channels * input_height * input_width
                        + in_channel * input_height * input_width
                        + input_y * input_width
                        + input_x) as usize];
                    for kernel_y in 0..kernel_height {
                        for kernel_x in 0..kernel_width {
                            let output_y = input_y * params.vertical_stride
                                + kernel_y * params.vertical_dilation
                                - params.pad_top;
                            let output_x = input_x * params.horizontal_stride
                                + kernel_x * params.horizontal_dilation
                                - params.pad_left;
                            if output_y >= 0
                                && output_y < output_height
                                && output_x >= 0
                                && output_x < output_width
                            {
                                for out_channel in 0..output_channels {
                                    let output_index =
                                        batch * output_channels * output_height * output_width
                                            + out_channel * output_height * output_width
                                            + output_y * output_width
                                            + output_x;
                                    let weight_index =
                                        in_channel * output_channels * kernel_height * kernel_width
                                            + out_channel * kernel_height * kernel_width
                                            + kernel_y * kernel_width
                                            + kernel_x;
                                    output_data[output_index as usize] +=
                                        input_value * weights_data[weight_index as usize];
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if let Some(bias) = bias_data {
        for batch in 0..batch_size {
            for out_channel in 0..output_channels {
                for output_y in 0..output_height {
                    for output_x in 0..output_width {
                        let output_index = batch * output_channels * output_height * output_width
                            + out_channel * output_height * output_width
                            + output_y * output_width
                            + output_x;
                        output_data[output_index as usize] += bias[out_channel as usize];
                    }
                }
            }
        }
    }
    Ok(())
}

pub fn global_avg_pool(input: &Tensor, output: &mut Tensor) -> Result<()> {
    let input_shape = input.shape();
    let batch_size = input_shape[0];
    let channels = input_shape[1];
    let height = input_shape[2];
    let width = input_shape[3];
    let spatial_size = height * width;
    output.reshape(vec![batch_size, channels]);
    let input_data = input.data_fp32().unwrap();
    let output_data = output.data_fp32_mut().unwrap();

    for batch in 0..batch_size {
        for channel in 0..channels {
            let mut accumulator = 0.0f32;
            for row in 0..height {
                for column in 0..width {
                    let index = batch * channels * height * width
                        + channel * height * width
                        + row * width
                        + column;
                    accumulator += input_data[index as usize];
                }
            }
            output_data[(batch * channels + channel) as usize] = accumulator / spatial_size as f32;
        }
    }
    Ok(())
}

pub fn flatten(input: &Tensor, output: &mut Tensor) -> Result<()> {
    let input_shape = input.shape();
    let batch_size = input_shape[0];
    let mut flattened_size: i64 = 1;
    for d in input_shape.iter().skip(1) {
        flattened_size *= *d;
    }
    output.reshape(vec![batch_size, flattened_size]);
    let input_data = input.data_fp32().unwrap();
    let output_data = output.data_fp32_mut().unwrap();
    output_data.copy_from_slice(input_data);
    Ok(())
}

pub fn linear(
    input: &Tensor,
    weights: &Tensor,
    bias: Option<&Tensor>,
    output: &mut Tensor,
) -> Result<()> {
    let input_shape = input.shape();
    let weights_shape = weights.shape();
    let batch_size = input_shape[0];
    let in_features = input_shape[1];
    let out_features = weights_shape[0];
    output.reshape(vec![batch_size, out_features]);

    let input_data = input.data_fp32().unwrap();
    let weights_data = weights.data_fp32().unwrap();
    let output_data = output.data_fp32_mut().unwrap();
    let bias_data = bias.map(|b| b.data_fp32().unwrap());

    for batch in 0..batch_size {
        for out_channel in 0..out_features {
            let mut accumulator = 0.0f32;
            for in_channel in 0..in_features {
                accumulator += input_data[(batch * in_features + in_channel) as usize]
                    * weights_data[(out_channel * in_features + in_channel) as usize];
            }
            if let Some(bias) = bias_data {
                accumulator += bias[out_channel as usize];
            }
            output_data[(batch * out_features + out_channel) as usize] = accumulator;
        }
    }
    Ok(())
}

pub fn reshape(input: &Tensor, output: &mut Tensor, attrs: &AttrMap) -> Result<()> {
    let target_shape = match attrs.get("shape") {
        Some(Attr::Ints(s)) => s.clone(),
        _ => return Err(anyhow!("reshape requires 'shape' attribute")),
    };
    let input_shape = input.shape();
    let input_numel = input.numel();

    let mut known_size = 1i64;
    let mut inferred_index = -1i64;
    let mut target = target_shape;
    for (i, dim) in target.clone().iter().enumerate() {
        let i64 = i as i64;
        if *dim == 0 {
            if i >= input_shape.len() {
                return Err(anyhow!("reshape: dim 0 out of range of input rank"));
            }
            target[i] = input_shape[i];
            known_size *= target[i];
        } else if *dim == -1 {
            if inferred_index >= 0 {
                return Err(anyhow!("reshape: at most one inferred dim (-1)"));
            }
            inferred_index = i64;
        } else {
            known_size *= *dim;
        }
    }
    if inferred_index >= 0 {
        if known_size == 0 || input_numel % known_size != 0 {
            return Err(anyhow!("reshape: -1 cannot be inferred from numel"));
        }
        target[inferred_index as usize] = input_numel / known_size;
    }

    let resolved_size: i64 = target.iter().product();
    if resolved_size != input_numel {
        return Err(anyhow!("reshape: output numel does not match input numel"));
    }

    output.reshape(target);
    let input_data = input.data_fp32().unwrap();
    let output_data = output.data_fp32_mut().unwrap();
    output_data.copy_from_slice(input_data);
    Ok(())
}

pub fn matmul(lhs: &Tensor, rhs: &Tensor, output: &mut Tensor) -> Result<()> {
    let lhs_shape = lhs.shape();
    let rhs_shape = rhs.shape();
    if lhs_shape.len() != 2 || rhs_shape.len() != 2 {
        return Err(anyhow!("matmul currently supports only 2D inputs"));
    }
    let rows = lhs_shape[0];
    let inner_dim = lhs_shape[1];
    if inner_dim != rhs_shape[0] {
        return Err(anyhow!("matmul: inner dimensions mismatch"));
    }
    let columns = rhs_shape[1];
    output.reshape(vec![rows, columns]);

    let lhs_data = lhs.data_fp32().unwrap();
    let rhs_data = rhs.data_fp32().unwrap();
    let output_data = output.data_fp32_mut().unwrap();

    for row in 0..rows {
        for column in 0..columns {
            let mut accumulator = 0.0f32;
            for inner in 0..inner_dim {
                accumulator += lhs_data[(row * inner_dim + inner) as usize]
                    * rhs_data[(inner * columns + column) as usize];
            }
            output_data[(row * columns + column) as usize] = accumulator;
        }
    }
    Ok(())
}
