use super::shape_inference::{
    broadcast_shapes, parse_conv3d_attrs, parse_conv_attrs, resolve_conv_dim,
};
use super::simd::{add_simd, dot_simd, mul_simd, relu_simd, sum_chunked8};
use super::tensor::Tensor;
use super::types::{Attr, AttrMap, Shape};
use anyhow::{anyhow, Result};
use rayon::prelude::*;

/// Above this many output elements the kernels switch to rayon parallel
/// execution (thread overhead dominates below it, especially in debug).
const PARALLEL_THRESHOLD: i64 = 65_536;

fn div_ceil(a: i64, b: i64) -> i64 {
    a.div_euclid(b) + i64::from(a.rem_euclid(b) != 0)
}

fn broadcast_strides(shape: &[i64], output_rank: usize) -> Vec<i64> {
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

fn binary_elementwise<T: Fn(f32, f32) -> f32 + Sync>(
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
    let apply = |i: i64| -> f32 {
        let mut rem = i;
        let mut lhs_index = 0i64;
        let mut rhs_index = 0i64;
        for dim in (0..rank).rev() {
            let position = rem % output_shape[dim as usize];
            rem /= output_shape[dim as usize];
            lhs_index += position * lhs_strides[dim as usize];
            rhs_index += position * rhs_strides[dim as usize];
        }
        combine(lhs_data[lhs_index as usize], rhs_data[rhs_index as usize])
    };

    if count > PARALLEL_THRESHOLD {
        output_data
            .par_iter_mut()
            .enumerate()
            .for_each(|(i, out)| *out = apply(i as i64));
    } else {
        for (i, out) in output_data.iter_mut().enumerate() {
            *out = apply(i as i64);
        }
    }
    Ok(())
}

struct Conv2DSpec {
    batch: i64,
    out_channel: i64,
    output_channels: i64,
    in_channels: i64,
    input_height: i64,
    input_width: i64,
    kernel_height: i64,
    kernel_width: i64,
    output_height: i64,
    output_width: i64,
    stride_v: i64,
    stride_h: i64,
    dil_v: i64,
    dil_h: i64,
    pad_top: i64,
    pad_left: i64,
    group: i64,
    input_channels_per_group: i64,
}

/// Computes one (batch, out_channel) output plane. Products are gathered in
/// the canonical (ic, ky, kx) order and reduced with the shared chunked-8
/// scheme, so this path is bit-identical to the SIMD path.
#[allow(clippy::too_many_arguments)]
fn conv2d_plane(
    input_data: &[f32],
    weights_data: &[f32],
    bias_data: Option<&[f32]>,
    out_plane: &mut [f32],
    spec: &Conv2DSpec,
    scratch: &mut Vec<f32>,
    relu_epilogue: bool,
) {
    for oy in 0..spec.output_height {
        for ox in 0..spec.output_width {
            scratch.clear();
            let group = spec.out_channel / (spec.output_channels / spec.group);
            let first_ic = group * spec.input_channels_per_group;
            for ic in 0..spec.input_channels_per_group {
                for ky in 0..spec.kernel_height {
                    let iy = oy * spec.stride_v + ky * spec.dil_v - spec.pad_top;
                    if iy < 0 || iy >= spec.input_height {
                        continue;
                    }
                    for kx in 0..spec.kernel_width {
                        let ix = ox * spec.stride_h + kx * spec.dil_h - spec.pad_left;
                        if ix < 0 || ix >= spec.input_width {
                            continue;
                        }
                        let input_index = (spec.batch * spec.in_channels + first_ic + ic)
                            * spec.input_height
                            * spec.input_width
                            + iy * spec.input_width
                            + ix;
                        let weight_index = (spec.out_channel * spec.input_channels_per_group + ic)
                            * spec.kernel_height
                            * spec.kernel_width
                            + ky * spec.kernel_width
                            + kx;
                        scratch.push(
                            input_data[input_index as usize] * weights_data[weight_index as usize],
                        );
                    }
                }
            }
            let mut acc = sum_chunked8(scratch);
            if let Some(bias) = bias_data {
                acc += bias[spec.out_channel as usize];
            }
            if relu_epilogue {
                acc = if acc > 0.0 { acc } else { 0.0 };
            }
            out_plane[(oy * spec.output_width + ox) as usize] = acc;
        }
    }
}

fn run_conv_planes(
    input_data: &[f32],
    weights_data: &[f32],
    bias_data: Option<&[f32]>,
    output_data: &mut [f32],
    spec: &Conv2DSpec,
    relu_epilogue: bool,
) {
    let plane_len = (spec.output_height * spec.output_width) as usize;
    let plane_total = (spec.batch * spec.out_channel) as usize;
    let scratch_cap = (spec.in_channels * spec.kernel_height * spec.kernel_width) as usize;
    let run = |out_plane: &mut [f32], scratch: &mut Vec<f32>, plane_spec: &Conv2DSpec| {
        conv2d_plane(
            input_data,
            weights_data,
            bias_data,
            out_plane,
            plane_spec,
            scratch,
            relu_epilogue,
        )
    };
    if plane_total * plane_len > PARALLEL_THRESHOLD as usize {
        output_data
            .par_chunks_mut(plane_len)
            .enumerate()
            .for_each(|(p, plane)| {
                let plane_spec = Conv2DSpec {
                    batch: (p as i64) / spec.out_channel,
                    out_channel: (p as i64) % spec.out_channel,
                    ..*spec
                };
                let mut scratch = Vec::with_capacity(scratch_cap);
                run(plane, &mut scratch, &plane_spec);
            });
    } else {
        let mut scratch = Vec::with_capacity(scratch_cap);
        for b in 0..spec.batch {
            for oc in 0..spec.out_channel {
                let p = (b * spec.out_channel + oc) as usize;
                let plane_spec = Conv2DSpec {
                    batch: b,
                    out_channel: oc,
                    ..*spec
                };
                run(
                    &mut output_data[p * plane_len..(p + 1) * plane_len],
                    &mut scratch,
                    &plane_spec,
                );
            }
        }
    }
}

/// 2D convolution over NCHW input with weights `[O, IC/groups, KH, KW]`.
/// With `group > 1` the channels are split into independent groups: output
/// channel `o` only reads input channels `[g·IC/G, (g+1)·IC/G)` where
/// `g = o / (O/G)`. Supports strides, asymmetric padding, dilation and
/// `auto_pad` (SAME_UPPER/SAME_LOWER).
pub fn conv2d(
    input: &Tensor,
    weights: &Tensor,
    bias: Option<&Tensor>,
    output: &mut Tensor,
    attrs: &AttrMap,
) -> Result<()> {
    let input_shape = input.shape();
    let weights_shape = weights.shape();
    if input_shape.len() != 4 || weights_shape.len() != 4 {
        return Err(anyhow!("conv2d requires NCHW input and OIHW weights"));
    }
    let batch_size = input_shape[0];
    let in_channels = input_shape[1];
    let input_height = input_shape[2];
    let input_width = input_shape[3];
    let output_channels = weights_shape[0];
    let kernel_height = weights_shape[2];
    let kernel_width = weights_shape[3];
    let group = match attrs.get("group") {
        Some(Attr::Int(v)) => *v,
        _ => 1,
    };
    if group <= 0
        || in_channels % group != 0
        || output_channels % group != 0
        || weights_shape[1] != in_channels / group
    {
        return Err(anyhow!("conv2d: invalid group or channel dimensions"));
    }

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

    output.reshape(vec![
        batch_size,
        output_channels,
        output_height,
        output_width,
    ]);

    let spec = Conv2DSpec {
        batch: batch_size,
        out_channel: output_channels,
        output_channels,
        in_channels,
        input_height,
        input_width,
        kernel_height,
        kernel_width,
        output_height,
        output_width,
        stride_v: params.vertical_stride,
        stride_h: params.horizontal_stride,
        dil_v: params.vertical_dilation,
        dil_h: params.horizontal_dilation,
        pad_top: pt,
        pad_left: pl,
        group,
        input_channels_per_group: in_channels / group,
    };
    run_conv_planes(
        input.data_fp32().unwrap(),
        weights.data_fp32().unwrap(),
        bias.map(|b| b.data_fp32().unwrap()),
        output.data_fp32_mut().unwrap(),
        &spec,
        false,
    );
    Ok(())
}

/// Conv2D with a fused ReLU epilogue (`max(acc, 0)`). Bit-identical to
/// running `conv2d` followed by `relu`.
pub fn conv2d_relu(
    input: &Tensor,
    weights: &Tensor,
    bias: Option<&Tensor>,
    output: &mut Tensor,
    attrs: &AttrMap,
) -> Result<()> {
    let input_shape = input.shape();
    let weights_shape = weights.shape();
    if input_shape.len() != 4 || weights_shape.len() != 4 {
        return Err(anyhow!("conv2d requires NCHW input and OIHW weights"));
    }
    let batch_size = input_shape[0];
    let in_channels = input_shape[1];
    let input_height = input_shape[2];
    let input_width = input_shape[3];
    let output_channels = weights_shape[0];
    let kernel_height = weights_shape[2];
    let kernel_width = weights_shape[3];
    let group = match attrs.get("group") {
        Some(Attr::Int(v)) => *v,
        _ => 1,
    };
    if group <= 0
        || in_channels % group != 0
        || output_channels % group != 0
        || weights_shape[1] != in_channels / group
    {
        return Err(anyhow!("conv2d: invalid group or channel dimensions"));
    }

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

    output.reshape(vec![
        batch_size,
        output_channels,
        output_height,
        output_width,
    ]);

    let spec = Conv2DSpec {
        batch: batch_size,
        out_channel: output_channels,
        output_channels,
        in_channels,
        input_height,
        input_width,
        kernel_height,
        kernel_width,
        output_height,
        output_width,
        stride_v: params.vertical_stride,
        stride_h: params.horizontal_stride,
        dil_v: params.vertical_dilation,
        dil_h: params.horizontal_dilation,
        pad_top: pt,
        pad_left: pl,
        group,
        input_channels_per_group: in_channels / group,
    };
    run_conv_planes(
        input.data_fp32().unwrap(),
        weights.data_fp32().unwrap(),
        bias.map(|b| b.data_fp32().unwrap()),
        output.data_fp32_mut().unwrap(),
        &spec,
        true,
    );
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
    if input_data.len() > PARALLEL_THRESHOLD as usize {
        output_data
            .par_chunks_mut(4096)
            .enumerate()
            .for_each(|(i, chunk)| {
                let src = &input_data[i * 4096..i * 4096 + chunk.len()];
                relu_simd(src, chunk);
            });
    } else {
        relu_simd(input_data, output_data);
    }
    Ok(())
}

fn binary_simd_path(
    lhs: &Tensor,
    rhs: &Tensor,
    output: &mut Tensor,
    f: fn(&[f32], &[f32], &mut [f32]),
) {
    output.reshape(lhs.shape().clone());
    let lhs_data = lhs.data_fp32().unwrap();
    let rhs_data = rhs.data_fp32().unwrap();
    let output_data = output.data_fp32_mut().unwrap();
    if lhs_data.len() > PARALLEL_THRESHOLD as usize {
        output_data
            .par_chunks_mut(4096)
            .enumerate()
            .for_each(|(i, chunk)| {
                f(
                    &lhs_data[i * 4096..i * 4096 + chunk.len()],
                    &rhs_data[i * 4096..i * 4096 + chunk.len()],
                    chunk,
                );
            });
    } else {
        f(lhs_data, rhs_data, output_data);
    }
}

pub fn add(lhs: &Tensor, rhs: &Tensor, output: &mut Tensor) -> Result<()> {
    if lhs.shape() == rhs.shape() {
        binary_simd_path(lhs, rhs, output, add_simd);
        return Ok(());
    }
    binary_elementwise(lhs, rhs, output, |l, r| l + r)
}

pub fn mul(lhs: &Tensor, rhs: &Tensor, output: &mut Tensor) -> Result<()> {
    if lhs.shape() == rhs.shape() {
        binary_simd_path(lhs, rhs, output, mul_simd);
        return Ok(());
    }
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

struct ConvTransposeSpec {
    batch: i64,
    out_channel: i64,
    output_channels: i64,
    in_channels: i64,
    input_height: i64,
    input_width: i64,
    kernel_height: i64,
    kernel_width: i64,
    output_height: i64,
    output_width: i64,
    stride_v: i64,
    stride_h: i64,
    dil_v: i64,
    dil_h: i64,
    pad_top: i64,
    pad_left: i64,
}

/// Computes one (batch, out_channel) output plane in gather form: each output
/// element accumulates its contributions locally in the canonical
/// (ic, iy, ix, ky, kx) order, then is stored once (no scatter races).
#[allow(clippy::too_many_arguments)]
fn conv_transpose2d_plane(
    input_data: &[f32],
    weights_data: &[f32],
    out_plane: &mut [f32],
    spec: &ConvTransposeSpec,
    scratch: &mut Vec<f32>,
) {
    for oy in 0..spec.output_height {
        for ox in 0..spec.output_width {
            scratch.clear();
            let iy_start = div_ceil(
                oy + spec.pad_top - (spec.kernel_height - 1) * spec.dil_v,
                spec.stride_v,
            )
            .max(0);
            let iy_end = ((oy + spec.pad_top) / spec.stride_v).min(spec.input_height - 1);
            for ic in 0..spec.in_channels {
                for iy in iy_start..=iy_end {
                    let num_y = oy + spec.pad_top - iy * spec.stride_v;
                    if num_y % spec.dil_v != 0 {
                        continue;
                    }
                    let ky = num_y / spec.dil_v;
                    if ky < 0 || ky >= spec.kernel_height {
                        continue;
                    }
                    let ix_start = div_ceil(
                        ox + spec.pad_left - (spec.kernel_width - 1) * spec.dil_h,
                        spec.stride_h,
                    )
                    .max(0);
                    let ix_end = ((ox + spec.pad_left) / spec.stride_h).min(spec.input_width - 1);
                    for ix in ix_start..=ix_end {
                        let num_x = ox + spec.pad_left - ix * spec.stride_h;
                        if num_x % spec.dil_h != 0 {
                            continue;
                        }
                        let kx = num_x / spec.dil_h;
                        if kx < 0 || kx >= spec.kernel_width {
                            continue;
                        }
                        let input_index = (spec.batch * spec.in_channels + ic)
                            * spec.input_height
                            * spec.input_width
                            + iy * spec.input_width
                            + ix;
                        let weight_index = (ic * spec.output_channels + spec.out_channel)
                            * spec.kernel_height
                            * spec.kernel_width
                            + ky * spec.kernel_width
                            + kx;
                        scratch.push(
                            input_data[input_index as usize] * weights_data[weight_index as usize],
                        );
                    }
                }
            }
            out_plane[(oy * spec.output_width + ox) as usize] = sum_chunked8(scratch);
        }
    }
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

    let spec = ConvTransposeSpec {
        batch: batch_size,
        out_channel: 0,
        output_channels,
        in_channels,
        input_height,
        input_width,
        kernel_height,
        kernel_width,
        output_height,
        output_width,
        stride_v: params.vertical_stride,
        stride_h: params.horizontal_stride,
        dil_v: params.vertical_dilation,
        dil_h: params.horizontal_dilation,
        pad_top: params.pad_top,
        pad_left: params.pad_left,
    };

    let plane_len = (output_height * output_width) as usize;
    let plane_total = (batch_size * output_channels) as usize;
    let scratch_cap = (in_channels * kernel_height * kernel_width) as usize;
    if plane_total * plane_len > PARALLEL_THRESHOLD as usize {
        output_data
            .par_chunks_mut(plane_len)
            .enumerate()
            .for_each(|(p, plane)| {
                let spec = ConvTransposeSpec {
                    batch: (p as i64) / spec.output_channels,
                    out_channel: (p as i64) % spec.output_channels,
                    ..spec
                };
                let mut scratch = Vec::with_capacity(scratch_cap);
                conv_transpose2d_plane(input_data, weights_data, plane, &spec, &mut scratch);
            });
    } else {
        let mut scratch = Vec::with_capacity(scratch_cap);
        for b in 0..batch_size {
            for oc in 0..output_channels {
                let p = (b * output_channels + oc) as usize;
                let spec = ConvTransposeSpec {
                    batch: b,
                    out_channel: oc,
                    ..spec
                };
                conv_transpose2d_plane(
                    input_data,
                    weights_data,
                    &mut output_data[p * plane_len..(p + 1) * plane_len],
                    &spec,
                    &mut scratch,
                );
            }
        }
    }

    if let Some(bias) = bias_data {
        for p in 0..plane_total {
            let oc = (p % output_channels as usize) as i64;
            for v in &mut output_data[p * plane_len..(p + 1) * plane_len] {
                *v += bias[oc as usize];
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

    let run = |row: i64, out_row: &mut [f32]| {
        for oc in 0..out_features {
            let mut acc = dot_simd(
                &input_data[(row * in_features) as usize..((row + 1) * in_features) as usize],
                &weights_data[(oc * in_features) as usize..((oc + 1) * in_features) as usize],
            );
            if let Some(bias) = bias_data {
                acc += bias[oc as usize];
            }
            out_row[oc as usize] = acc;
        }
    };

    if batch_size * out_features > PARALLEL_THRESHOLD {
        output_data
            .par_chunks_mut(out_features as usize)
            .enumerate()
            .for_each(|(row, out_row)| run(row as i64, out_row));
    } else {
        for row in 0..batch_size {
            run(
                row,
                &mut output_data
                    [(row * out_features) as usize..((row + 1) * out_features) as usize],
            );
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

/// N-dimensional transpose: reorders the axes of the input according to the
/// `perm` attribute (default: reverse all axes). Output shape is the input
/// shape read in permuted order; used to rearrange tokens/heads in attention.
pub fn transpose(input: &Tensor, output: &mut Tensor, attrs: &AttrMap) -> Result<()> {
    let rank = input.shape().len();
    let perm: Vec<usize> = match attrs.get("perm") {
        Some(Attr::Ints(v)) => v.iter().map(|&p| p as usize).collect(),
        _ => (0..rank).rev().collect(),
    };
    if perm.len() != rank || perm.iter().any(|&p| p >= rank) {
        return Err(anyhow!("transpose: invalid permutation"));
    }
    let shape: Shape = perm.iter().map(|&p| input.shape()[p]).collect();
    output.reshape(shape.clone());
    let input_data = input.data_fp32().unwrap();
    let output_data = output.data_fp32_mut().unwrap();
    let mut input_strides = vec![1i64; rank];
    for i in (0..rank.saturating_sub(1)).rev() {
        input_strides[i] = input_strides[i + 1] * input.shape()[i + 1];
    }
    for (out_index, value) in output_data.iter_mut().enumerate() {
        let mut remaining = out_index as i64;
        let mut input_index = 0i64;
        for axis in (0..rank).rev() {
            let coordinate = remaining % shape[axis];
            remaining /= shape[axis];
            input_index += coordinate * input_strides[perm[axis]];
        }
        *value = input_data[input_index as usize];
    }
    Ok(())
}

/// Splits the input into several output tensors along `axis`. The `splits`
/// slice gives the size of each output along that axis; all sizes must sum to
/// the input's axis size. Used, e.g., to separate Q, K and V after a `3d` linear.
pub fn split(input: &Tensor, outputs: &mut [&mut Tensor], axis: i64, splits: &[i64]) -> Result<()> {
    if outputs.len() != splits.len() {
        return Err(anyhow!("split: output count mismatch"));
    }
    let rank = input.shape().len();
    let axis = if axis < 0 { axis + rank as i64 } else { axis };
    if axis < 0 || axis >= rank as i64 || splits.iter().sum::<i64>() != input.shape()[axis as usize]
    {
        return Err(anyhow!("split: invalid axis or sizes"));
    }
    let axis = axis as usize;
    let inner: i64 = input.shape()[axis + 1..].iter().product();
    let outer: i64 = input.shape()[..axis].iter().product();
    let source = input.data_fp32().unwrap();
    let mut axis_offset = 0;
    for (output, &size) in outputs.iter_mut().zip(splits) {
        let mut shape = input.shape().clone();
        shape[axis] = size;
        output.reshape(shape);
        let dest = output.data_fp32_mut().unwrap();
        let block = size * inner;
        for outer_index in 0..outer {
            let src_start =
                (outer_index * input.shape()[axis] * inner + axis_offset * inner) as usize;
            let dst_start = (outer_index * block) as usize;
            dest[dst_start..dst_start + block as usize]
                .copy_from_slice(&source[src_start..src_start + block as usize]);
        }
        axis_offset += size;
    }
    Ok(())
}

/// 3D convolution over NCDHW input (batch, channels, depth, height, width)
/// with weights `[O, IC/groups, KD, KH, KW]`. Same math as `conv2d` with one
/// extra spatial dimension; CPU-only in this phase.
pub fn conv3d(
    input: &Tensor,
    weights: &Tensor,
    bias: Option<&Tensor>,
    output: &mut Tensor,
    attrs: &AttrMap,
) -> Result<()> {
    if input.shape().len() != 5 || weights.shape().len() != 5 {
        return Err(anyhow!("conv3d requires NCDHW input and OIDHW weights"));
    }
    let p = parse_conv3d_attrs(attrs);
    let group = match attrs.get("group") {
        Some(Attr::Int(v)) => *v,
        _ => 1,
    };
    let (batch, channels, od, oh, ow) = (
        input.shape()[0],
        weights.shape()[0],
        input.shape()[2],
        input.shape()[3],
        input.shape()[4],
    );
    if group <= 0
        || input.shape()[1] % group != 0
        || channels % group != 0
        || weights.shape()[1] != input.shape()[1] / group
    {
        return Err(anyhow!("conv3d: invalid group or channel dimensions"));
    }
    let mut dims = [0i64; 3];
    let mut pads = [0i64; 3];
    for a in 0..3 {
        let mut end = p.padding[a + 3];
        pads[a] = p.padding[a];
        dims[a] = resolve_conv_dim(
            input.shape()[a + 2],
            weights.shape()[a + 2],
            p.stride[a],
            &mut pads[a],
            &mut end,
            p.dilation[a],
            &p.auto_pad,
        );
    }
    output.reshape(vec![batch, channels, dims[0], dims[1], dims[2]]);
    let src = input.data_fp32().unwrap();
    let w = weights.data_fp32().unwrap();
    let dst = output.data_fp32_mut().unwrap();
    let bias = bias.map(|b| b.data_fp32().unwrap());
    let icpg = input.shape()[1] / group;
    let ocpg = channels / group;
    for n in 0..batch {
        for oc in 0..channels {
            let g = oc / ocpg;
            for z in 0..dims[0] {
                for y in 0..dims[1] {
                    for x in 0..dims[2] {
                        let mut acc = bias.map_or(0.0, |b| b[oc as usize]);
                        for ic in 0..icpg {
                            for kz in 0..weights.shape()[2] {
                                let iz = z * p.stride[0] + kz * p.dilation[0] - pads[0];
                                if iz < 0 || iz >= od {
                                    continue;
                                }
                                for ky in 0..weights.shape()[3] {
                                    let iy = y * p.stride[1] + ky * p.dilation[1] - pads[1];
                                    if iy < 0 || iy >= oh {
                                        continue;
                                    }
                                    for kx in 0..weights.shape()[4] {
                                        let ix = x * p.stride[2] + kx * p.dilation[2] - pads[2];
                                        if ix >= 0 && ix < ow {
                                            let si = (((n * input.shape()[1] + g * icpg + ic)
                                                * od
                                                + iz)
                                                * oh
                                                + iy)
                                                * ow
                                                + ix;
                                            let wi = ((((oc * icpg + ic) * weights.shape()[2]
                                                + kz)
                                                * weights.shape()[3]
                                                + ky)
                                                * weights.shape()[4])
                                                + kx;
                                            acc += src[si as usize] * w[wi as usize];
                                        }
                                    }
                                }
                            }
                            let oi = ((((n * channels + oc) * dims[0] + z) * dims[1] + y) * dims[2]
                                + x) as usize;
                            dst[oi] = acc;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// Batched matrix multiplication with ONNX broadcasting semantics. For 2D
/// inputs this is the classic `[M,K] @ [K,N] → [M,N]`. For higher-rank inputs
/// the leading dimensions (the "batch") are broadcast like `Add`/`Mul`, and
/// each batch element performs an independent 2D product. Vector (1-D) inputs
/// are treated as row/column vectors. The per-product dot order is the same
/// chunked-8 order used everywhere else, keeping SIMD parity bit-exact.
pub fn matmul(lhs: &Tensor, rhs: &Tensor, output: &mut Tensor) -> Result<()> {
    let lhs_shape = lhs.shape();
    let rhs_shape = rhs.shape();
    if lhs_shape.is_empty() || rhs_shape.is_empty() {
        return Err(anyhow!("matmul requires non-scalar inputs"));
    }
    let lhs_vec = lhs_shape.len() == 1;
    let rhs_vec = rhs_shape.len() == 1;
    let inner_dim = *lhs_shape.last().unwrap();
    let rhs_inner = if rhs_vec {
        rhs_shape[0]
    } else {
        rhs_shape[rhs_shape.len() - 2]
    };
    if inner_dim != rhs_inner {
        return Err(anyhow!("matmul: inner dimensions mismatch"));
    }
    let lhs_batch = &lhs_shape[..lhs_shape.len().saturating_sub(2)];
    let rhs_batch = &rhs_shape[..rhs_shape.len().saturating_sub(2)];
    let batch_shape = broadcast_shapes(lhs_batch, rhs_batch)
        .ok_or_else(|| anyhow!("matmul: batch dimensions mismatch"))?;
    let rows = if lhs_vec {
        1
    } else {
        lhs_shape[lhs_shape.len() - 2]
    };
    let columns = if rhs_vec {
        1
    } else {
        rhs_shape[rhs_shape.len() - 1]
    };
    let mut result_shape = batch_shape.clone();
    if !lhs_vec {
        result_shape.push(rows);
    }
    if !rhs_vec {
        result_shape.push(columns);
    }
    output.reshape(result_shape);

    let lhs_data = lhs.data_fp32().unwrap();
    let rhs_data = rhs.data_fp32().unwrap();
    let output_data = output.data_fp32_mut().unwrap();

    // The rhs column is strided; gather it (canonical inner order) and use
    // the shared chunked-8 dot so scalar and SIMD stay bit-identical.
    let batch_count: i64 = batch_shape.iter().product();
    let lhs_batch_strides = broadcast_strides(lhs_batch, batch_shape.len());
    let rhs_batch_strides = broadcast_strides(rhs_batch, batch_shape.len());
    let compute = |index: i64, rhs_col: &mut Vec<f32>| {
        let matrix_index = index % (rows * columns);
        let batch_index = index / (rows * columns);
        let row = matrix_index / columns;
        let col = matrix_index % columns;
        let mut rem = batch_index;
        let mut lhs_offset = 0;
        let mut rhs_offset = 0;
        for axis in (0..batch_shape.len()).rev() {
            let pos = rem % batch_shape[axis];
            rem /= batch_shape[axis];
            lhs_offset += pos * lhs_batch_strides[axis];
            rhs_offset += pos * rhs_batch_strides[axis];
        }
        rhs_col.clear();
        for k in 0..inner_dim {
            let ri = if rhs_vec {
                k
            } else {
                rhs_offset * rhs_shape[rhs_shape.len() - 2] * columns + k * columns + col
            };
            rhs_col.push(rhs_data[ri as usize]);
        }
        let mut left = Vec::with_capacity(inner_dim as usize);
        for k in 0..inner_dim {
            let li = if lhs_vec {
                k
            } else {
                lhs_offset * lhs_shape[lhs_shape.len() - 2] * inner_dim + row * inner_dim + k
            };
            left.push(lhs_data[li as usize]);
        }
        dot_simd(&left, rhs_col)
    };
    let count = batch_count * rows * columns;
    if count > PARALLEL_THRESHOLD {
        output_data.par_iter_mut().enumerate().for_each(|(i, out)| {
            let mut rhs_col = Vec::with_capacity(inner_dim as usize);
            *out = compute(i as i64, &mut rhs_col);
        });
    } else {
        let mut rhs_col = Vec::with_capacity(inner_dim as usize);
        for i in 0..count {
            output_data[i as usize] = compute(i, &mut rhs_col);
        }
    }
    Ok(())
}

/// Symmetric per-tensor quantization: `scale = max|v|/127` (1.0 if max == 0),
/// `q = round(v/scale)` with round-half-away-from-zero (`f32::round`), clamped
/// to [-127, 127]. Writes the int8 data and records `scale` on the output
/// tensor for the matching `dequantize_linear`.
pub fn quantize_linear(input: &Tensor, output: &mut Tensor) -> Result<()> {
    output.reshape(input.shape().clone());
    let input_data = input.data_fp32().unwrap();
    let output_data = output.data_int8_mut().unwrap();

    let mut max_abs = 0.0f32;
    for &v in input_data {
        max_abs = max_abs.max(v.abs());
    }
    let scale = if max_abs == 0.0 { 1.0 } else { max_abs / 127.0 };
    for (out, &v) in output_data.iter_mut().zip(input_data) {
        *out = (v / scale).round().clamp(-127.0, 127.0) as i8;
    }
    output.set_scale(Some(scale));
    Ok(())
}

pub fn dequantize_linear(input: &Tensor, output: &mut Tensor, scale: f32) -> Result<()> {
    output.reshape(input.shape().clone());
    let input_data = input.data_int8().unwrap();
    let output_data = output.data_fp32_mut().unwrap();
    for (out, &q) in output_data.iter_mut().zip(input_data) {
        *out = q as f32 * scale;
    }
    Ok(())
}

/// Int8 kernel: i8 activation x i8 weights with exact i32 accumulation
/// (safe for K <= 133_144; see PLAN_MATH 1.5), single fp32 dequant at the
/// end: `out = acc * (scale_a * scale_w) + bias` (plus an optional fused
/// ReLU epilogue). The activation scale is computed at runtime from the fp32
/// input (per-tensor min/max scan).
pub fn conv2d_int8(
    input: &Tensor,
    weights: &Tensor,
    bias: Option<&Tensor>,
    output: &mut Tensor,
    attrs: &AttrMap,
    scale_w: f32,
    relu: bool,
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

    output.reshape(vec![
        batch_size,
        output_channels,
        output_height,
        output_width,
    ]);

    let input_data = input.data_fp32().unwrap();
    let weights_data = weights.data_int8().unwrap();
    let output_data = output.data_fp32_mut().unwrap();
    let bias_data = bias.map(|b| b.data_fp32().unwrap());

    // Runtime activation quantization (2 passes: max scan + quantize).
    let mut act_max = 0.0f32;
    for &v in input_data {
        act_max = act_max.max(v.abs());
    }
    let scale_a = if act_max == 0.0 { 1.0 } else { act_max / 127.0 };
    let mut act_q: Vec<i8> = Vec::with_capacity(input_data.len());
    act_q.extend(
        input_data
            .iter()
            .map(|&v| (v / scale_a).round().clamp(-127.0, 127.0) as i8),
    );

    let k = in_channels * kernel_height * kernel_width;
    debug_assert!(k <= 133_144, "int8 conv dot product may overflow i32");

    let plane_len = (output_height * output_width) as usize;
    let plane_total = (batch_size * output_channels) as usize;
    let run_plane = |batch: i64, out_channel: i64, plane: &mut [f32], scratch: &mut Vec<i32>| {
        for oy in 0..output_height {
            for ox in 0..output_width {
                scratch.clear();
                for ic in 0..in_channels {
                    for ky in 0..kernel_height {
                        let iy = oy * params.vertical_stride + ky * params.vertical_dilation - pt;
                        if iy < 0 || iy >= input_height {
                            continue;
                        }
                        for kx in 0..kernel_width {
                            let ix = ox * params.horizontal_stride
                                + kx * params.horizontal_dilation
                                - pl;
                            if ix < 0 || ix >= input_width {
                                continue;
                            }
                            let in_idx = (batch * in_channels + ic) * input_height * input_width
                                + iy * input_width
                                + ix;
                            let w_idx =
                                (out_channel * in_channels + ic) * kernel_height * kernel_width
                                    + ky * kernel_width
                                    + kx;
                            scratch.push(
                                act_q[in_idx as usize] as i32 * weights_data[w_idx as usize] as i32,
                            );
                        }
                    }
                }
                let acc: i32 = scratch.iter().sum();
                let mut out = acc as f32 * (scale_a * scale_w);
                if let Some(bias) = bias_data {
                    out += bias[out_channel as usize];
                }
                if relu {
                    out = if out > 0.0 { out } else { 0.0 };
                }
                plane[(oy * output_width + ox) as usize] = out;
            }
        }
    };

    if plane_total * plane_len > PARALLEL_THRESHOLD as usize {
        output_data
            .par_chunks_mut(plane_len)
            .enumerate()
            .for_each(|(p, plane)| {
                let mut scratch = Vec::with_capacity(k as usize);
                run_plane(
                    (p as i64) / output_channels,
                    (p as i64) % output_channels,
                    plane,
                    &mut scratch,
                );
            });
    } else {
        let mut scratch = Vec::with_capacity(k as usize);
        for b in 0..batch_size {
            for oc in 0..output_channels {
                let p = (b * output_channels + oc) as usize;
                run_plane(
                    b,
                    oc,
                    &mut output_data[p * plane_len..(p + 1) * plane_len],
                    &mut scratch,
                );
            }
        }
    }
    Ok(())
}

/// Int8 matmul kernel, same contract as `conv2d_int8`.
pub fn matmul_int8(lhs: &Tensor, rhs: &Tensor, output: &mut Tensor, scale_w: f32) -> Result<()> {
    let lhs_shape = lhs.shape();
    let rhs_shape = rhs.shape();
    if lhs_shape.len() != 2 || rhs_shape.len() != 2 {
        return Err(anyhow!("matmul_int8 currently supports only 2D inputs"));
    }
    let rows = lhs_shape[0];
    let inner_dim = lhs_shape[1];
    if inner_dim != rhs_shape[0] {
        return Err(anyhow!("matmul_int8: inner dimensions mismatch"));
    }
    let columns = rhs_shape[1];
    output.reshape(vec![rows, columns]);

    let lhs_data = lhs.data_fp32().unwrap();
    let rhs_data = rhs.data_int8().unwrap();
    let output_data = output.data_fp32_mut().unwrap();

    let mut act_max = 0.0f32;
    for &v in lhs_data {
        act_max = act_max.max(v.abs());
    }
    let scale_a = if act_max == 0.0 { 1.0 } else { act_max / 127.0 };
    let act_q: Vec<i8> = lhs_data
        .iter()
        .map(|&v| (v / scale_a).round().clamp(-127.0, 127.0) as i8)
        .collect();

    debug_assert!(
        inner_dim <= 133_144,
        "int8 matmul dot product may overflow i32"
    );

    let compute = |row: i64, col: i64| -> f32 {
        let mut acc = 0i32;
        for k in 0..inner_dim {
            acc += act_q[(row * inner_dim + k) as usize] as i32
                * rhs_data[(k * columns + col) as usize] as i32;
        }
        acc as f32 * (scale_a * scale_w)
    };

    if rows * columns > PARALLEL_THRESHOLD {
        output_data.par_iter_mut().enumerate().for_each(|(i, out)| {
            *out = compute((i as i64) / columns, (i as i64) % columns);
        });
    } else {
        for row in 0..rows {
            for col in 0..columns {
                output_data[(row * columns + col) as usize] = compute(row, col);
            }
        }
    }
    Ok(())
}

// Winograd F(2,3) transforms (PLAN_MATH §4). All matrices are exact in fp32
// (entries are ±1 and ±0.5).

const G: [[f32; 3]; 4] = [
    [1.0, 0.0, 0.0],
    [0.5, 0.5, 0.5],
    [0.5, -0.5, 0.5],
    [0.0, 0.0, 1.0],
];

const BT: [[f32; 4]; 4] = [
    [1.0, 0.0, -1.0, 0.0],
    [0.0, 1.0, 1.0, 0.0],
    [0.0, -1.0, 1.0, 0.0],
    [0.0, 1.0, 0.0, -1.0],
];

const B: [[f32; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, -1.0, 1.0],
    [-1.0, 1.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, -1.0],
];

const AT: [[f32; 4]; 2] = [[1.0, 1.0, 1.0, 0.0], [0.0, 1.0, -1.0, -1.0]];

const A: [[f32; 2]; 4] = [[1.0, 0.0], [1.0, 1.0], [1.0, -1.0], [0.0, -1.0]];

/// `U = G·g·Gᵀ` for one 3x3 kernel (used by the Winograd pass and tests).
pub fn winograd_transform_weights(g: &[[f32; 3]; 3]) -> [[f32; 4]; 4] {
    // G·g is 4x3; (G·g)·Gᵀ is 4x4.
    let mut u = [[0.0f32; 3]; 4];
    for i in 0..4 {
        for j in 0..3 {
            let mut acc = 0.0f32;
            for k in 0..3 {
                acc += G[i][k] * g[k][j];
            }
            u[i][j] = acc;
        }
    }
    let mut result = [[0.0f32; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            let mut acc = 0.0f32;
            for k in 0..3 {
                acc += u[i][k] * G[j][k];
            }
            result[i][j] = acc;
        }
    }
    result
}

fn winograd_tile_v(d: &[[f32; 4]; 4]) -> [[f32; 4]; 4] {
    // V = Bᵀ·d·B
    let mut bt_d = [[0.0f32; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            let mut acc = 0.0f32;
            for k in 0..4 {
                acc += BT[i][k] * d[k][j];
            }
            bt_d[i][j] = acc;
        }
    }
    let mut v = [[0.0f32; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            let mut acc = 0.0f32;
            for k in 0..4 {
                acc += bt_d[i][k] * B[k][j];
            }
            v[i][j] = acc;
        }
    }
    v
}

fn winograd_tile_y(m: &[[f32; 4]; 4]) -> [[f32; 2]; 2] {
    // Y = Aᵀ·M·A
    let mut at_m = [[0.0f32; 4]; 2];
    for i in 0..2 {
        for j in 0..4 {
            let mut acc = 0.0f32;
            for k in 0..4 {
                acc += AT[i][k] * m[k][j];
            }
            at_m[i][j] = acc;
        }
    }
    let mut y = [[0.0f32; 2]; 2];
    for i in 0..2 {
        for j in 0..2 {
            let mut acc = 0.0f32;
            for k in 0..4 {
                acc += at_m[i][k] * A[k][j];
            }
            y[i][j] = acc;
        }
    }
    y
}

/// Winograd F(2,3) conv2d. `weights` must already be transformed to
/// [O, IC, 4, 4] (see `winograd_transform_weights`); 3x3 kernels, stride 1,
/// dilation 1 (guaranteed by the pass that produces `WinogradConv2D`).
/// 4x4 input tiles overlap by 2, each producing one 2x2 output tile; out of
/// range taps read zero (matches the direct conv's zero padding).
pub fn conv2d_winograd(
    input: &Tensor,
    weights: &Tensor,
    bias: Option<&Tensor>,
    output: &mut Tensor,
    attrs: &AttrMap,
    relu: bool,
) -> Result<()> {
    let input_shape = input.shape();
    let weights_shape = weights.shape();
    let batch_size = input_shape[0];
    let in_channels = input_shape[1];
    let input_height = input_shape[2];
    let input_width = input_shape[3];
    let output_channels = weights_shape[0];

    let params = parse_conv_attrs(attrs);
    let mut pt = params.pad_top;
    let mut pb = params.pad_bottom;
    let mut pl = params.pad_left;
    let mut pr = params.pad_right;
    let output_height = resolve_conv_dim(
        input_height,
        3,
        params.vertical_stride,
        &mut pt,
        &mut pb,
        params.vertical_dilation,
        &params.auto_pad,
    );
    let output_width = resolve_conv_dim(
        input_width,
        3,
        params.horizontal_stride,
        &mut pl,
        &mut pr,
        params.horizontal_dilation,
        &params.auto_pad,
    );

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

    let tiles_y = div_ceil(output_height, 2);
    let tiles_x = div_ceil(output_width, 2);

    let run_plane = |batch: i64, out_channel: i64, plane: &mut [f32]| {
        for ty in 0..tiles_y {
            for tx in 0..tiles_x {
                let mut m = [[0.0f32; 4]; 4];
                for ic in 0..in_channels {
                    let mut d = [[0.0f32; 4]; 4];
                    for (r, row) in d.iter_mut().enumerate() {
                        for (c, cell) in row.iter_mut().enumerate() {
                            let iy = 2 * ty + r as i64 - pt;
                            let ix = 2 * tx + c as i64 - pl;
                            if iy >= 0 && iy < input_height && ix >= 0 && ix < input_width {
                                let idx = ((batch * in_channels + ic) * input_height + iy)
                                    * input_width
                                    + ix;
                                *cell = input_data[idx as usize];
                            }
                        }
                    }
                    let v = winograd_tile_v(&d);
                    let base = (out_channel * in_channels + ic) as usize;
                    for (r, row) in m.iter_mut().enumerate() {
                        for (c, cell) in row.iter_mut().enumerate() {
                            *cell += v[r][c] * weights_data[base * 16 + r * 4 + c];
                        }
                    }
                }
                let y = winograd_tile_y(&m);
                let oy0 = 2 * ty;
                let ox0 = 2 * tx;
                for (r, row) in y.iter().enumerate() {
                    let oy = oy0 + r as i64;
                    if oy >= output_height {
                        continue;
                    }
                    for (c, &cell) in row.iter().enumerate() {
                        let ox = ox0 + c as i64;
                        if ox >= output_width {
                            continue;
                        }
                        let mut val = cell;
                        if let Some(bias) = bias_data {
                            val += bias[out_channel as usize];
                        }
                        if relu {
                            val = if val > 0.0 { val } else { 0.0 };
                        }
                        plane[(oy * output_width + ox) as usize] = val;
                    }
                }
            }
        }
    };

    let plane_len = (output_height * output_width) as usize;
    let plane_total = (batch_size * output_channels) as usize;
    if plane_total * plane_len > PARALLEL_THRESHOLD as usize {
        output_data
            .par_chunks_mut(plane_len)
            .enumerate()
            .for_each(|(p, plane)| {
                run_plane(
                    (p as i64) / output_channels,
                    (p as i64) % output_channels,
                    plane,
                );
            });
    } else {
        for b in 0..batch_size {
            for oc in 0..output_channels {
                let p = (b * output_channels + oc) as usize;
                run_plane(b, oc, &mut output_data[p * plane_len..(p + 1) * plane_len]);
            }
        }
    }
    Ok(())
}
