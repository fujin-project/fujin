use super::types::{Attr, AttrMap, Shape};

pub use super::max_pool::compute_max_pool_output_size;

#[derive(Debug, Clone)]
pub struct AutoPad {
    pub pad_begin: i64,
    pub pad_end: i64,
    pub output_size: i64,
}

#[derive(Debug, Clone)]
pub struct Conv2DParams {
    pub vertical_stride: i64,
    pub horizontal_stride: i64,
    pub pad_top: i64,
    pub pad_bottom: i64,
    pub pad_left: i64,
    pub pad_right: i64,
    pub vertical_dilation: i64,
    pub horizontal_dilation: i64,
    pub output_pad_bottom: i64,
    pub output_pad_right: i64,
    pub auto_pad: String,
}

impl Default for Conv2DParams {
    fn default() -> Self {
        Conv2DParams {
            vertical_stride: 1,
            horizontal_stride: 1,
            pad_top: 0,
            pad_bottom: 0,
            pad_left: 0,
            pad_right: 0,
            vertical_dilation: 1,
            horizontal_dilation: 1,
            output_pad_bottom: 0,
            output_pad_right: 0,
            auto_pad: String::new(),
        }
    }
}

fn read_dim_pair(values: &Shape, first: &mut i64, second: &mut i64) {
    if let Some(&v) = values.first() {
        *first = v;
    }
    if let Some(&v) = values.get(1) {
        *second = v;
    }
}

pub fn parse_conv_attrs(attrs: &AttrMap) -> Conv2DParams {
    let mut p = Conv2DParams::default();
    if let Some(Attr::Ints(v)) = attrs.get("strides") {
        read_dim_pair(v, &mut p.vertical_stride, &mut p.horizontal_stride);
    }
    if let Some(Attr::Ints(v)) = attrs.get("padding") {
        // ONNX: [top, left, bottom, right]; legacy 2-element form means symmetric.
        if v.len() >= 2 {
            p.pad_top = v[0];
            p.pad_left = v[1];
            p.pad_bottom = if v.len() >= 4 { v[2] } else { v[0] };
            p.pad_right = if v.len() >= 4 { v[3] } else { v[1] };
        }
    }
    if let Some(Attr::Ints(v)) = attrs.get("dilation") {
        read_dim_pair(v, &mut p.vertical_dilation, &mut p.horizontal_dilation);
    }
    if let Some(Attr::Ints(v)) = attrs.get("output_padding") {
        read_dim_pair(v, &mut p.output_pad_bottom, &mut p.output_pad_right);
    }
    if let Some(Attr::Str(v)) = attrs.get("auto_pad") {
        p.auto_pad = v.clone();
    }
    p
}

pub fn resolve_auto_pad(
    mode: &str,
    input_size: i64,
    kernel_size: i64,
    stride: i64,
    dilation: i64,
) -> Option<AutoPad> {
    if mode != "SAME_UPPER" && mode != "SAME_LOWER" {
        return None;
    }
    let effective = dilation * (kernel_size - 1) + 1;
    let output_size = (input_size + stride - 1) / stride;
    let total_pad = (0).max((output_size - 1) * stride + effective - input_size);
    if mode == "SAME_UPPER" {
        Some(AutoPad {
            pad_begin: total_pad / 2,
            pad_end: total_pad - total_pad / 2,
            output_size,
        })
    } else {
        Some(AutoPad {
            pad_begin: total_pad - total_pad / 2,
            pad_end: total_pad / 2,
            output_size,
        })
    }
}

fn window_output_size(
    input_size: i64,
    kernel_size: i64,
    stride: i64,
    pad_total: i64,
    dilation: i64,
) -> i64 {
    let effective = dilation * (kernel_size - 1) + 1;
    (input_size + pad_total - effective) / stride + 1
}

pub fn resolve_conv_dim(
    input_size: i64,
    kernel_size: i64,
    stride: i64,
    pad_begin: &mut i64,
    pad_end: &mut i64,
    dilation: i64,
    auto_pad: &str,
) -> i64 {
    if let Some(r) = resolve_auto_pad(auto_pad, input_size, kernel_size, stride, dilation) {
        *pad_begin = r.pad_begin;
        *pad_end = r.pad_end;
        return r.output_size;
    }
    window_output_size(
        input_size,
        kernel_size,
        stride,
        *pad_begin + *pad_end,
        dilation,
    )
}

pub fn broadcast_shapes(lhs: &[i64], rhs: &[i64]) -> Option<Shape> {
    let mut result: Shape = Vec::new();
    let mut i = lhs.len();
    let mut j = rhs.len();
    while i > 0 || j > 0 {
        let lhs_dim = if i > 0 {
            i -= 1;
            lhs[i]
        } else {
            1
        };
        let rhs_dim = if j > 0 {
            j -= 1;
            rhs[j]
        } else {
            1
        };
        if lhs_dim == rhs_dim {
            result.push(lhs_dim);
        } else if lhs_dim == 1 {
            result.push(rhs_dim);
        } else if rhs_dim == 1 {
            result.push(lhs_dim);
        } else {
            return None;
        }
    }
    result.reverse();
    Some(result)
}

pub fn infer_shape_conv2d(input: &[i64], weights: &[i64], attrs: &AttrMap) -> Option<Shape> {
    if input.len() != 4 || weights.len() != 4 {
        return None;
    }
    let batch_size = input[0];
    let input_height = input[2];
    let input_width = input[3];
    let output_channels = weights[0];
    let kernel_height = weights[2];
    let kernel_width = weights[3];

    let p = parse_conv_attrs(attrs);
    let mut pt = p.pad_top;
    let mut pb = p.pad_bottom;
    let mut pl = p.pad_left;
    let mut pr = p.pad_right;
    let output_height = resolve_conv_dim(
        input_height,
        kernel_height,
        p.vertical_stride,
        &mut pt,
        &mut pb,
        p.vertical_dilation,
        &p.auto_pad,
    );
    let output_width = resolve_conv_dim(
        input_width,
        kernel_width,
        p.horizontal_stride,
        &mut pl,
        &mut pr,
        p.horizontal_dilation,
        &p.auto_pad,
    );
    Some(vec![
        batch_size,
        output_channels,
        output_height,
        output_width,
    ])
}

pub fn infer_shape_batch_norm(input: &[i64]) -> Option<Shape> {
    if input.len() < 2 {
        return None;
    }
    Some(input.to_vec())
}

pub fn infer_shape_relu(input: &[i64]) -> Option<Shape> {
    Some(input.to_vec())
}

pub fn infer_shape_maxpool(input: &[i64], attrs: &AttrMap) -> Option<Shape> {
    if input.len() != 4 {
        return None;
    }
    let batch_size = input[0];
    let channels = input[1];
    let input_height = input[2];
    let input_width = input[3];
    let mut kernel_height = 2;
    let mut kernel_width = 2;

    let p = parse_conv_attrs(attrs);
    if let Some(Attr::Ints(k)) = attrs.get("kernel") {
        if let Some(&v) = k.first() {
            kernel_height = v;
        }
        if let Some(&v) = k.get(1) {
            kernel_width = v;
        }
    }

    let mut pt = p.pad_top;
    let mut pb = p.pad_bottom;
    let mut pl = p.pad_left;
    let mut pr = p.pad_right;
    let output_height = resolve_conv_dim(
        input_height,
        kernel_height,
        p.vertical_stride,
        &mut pt,
        &mut pb,
        p.vertical_dilation,
        &p.auto_pad,
    );
    let output_width = resolve_conv_dim(
        input_width,
        kernel_width,
        p.horizontal_stride,
        &mut pl,
        &mut pr,
        p.horizontal_dilation,
        &p.auto_pad,
    );
    Some(vec![batch_size, channels, output_height, output_width])
}

pub fn infer_shape_add(lhs: &[i64], rhs: &[i64]) -> Option<Shape> {
    broadcast_shapes(lhs, rhs)
}

pub fn infer_shape_mul(lhs: &[i64], rhs: &[i64]) -> Option<Shape> {
    broadcast_shapes(lhs, rhs)
}

pub fn infer_shape_concat(inputs: &[Shape], axis: i64) -> Option<Shape> {
    if inputs.is_empty() {
        return None;
    }
    let mut output_shape = inputs[0].clone();
    let mut a = axis;
    if a < 0 {
        a += output_shape.len() as i64;
    }
    if a < 0 || a >= output_shape.len() as i64 {
        return None;
    }
    output_shape[a as usize] = 0;
    for input in inputs {
        if input.len() != output_shape.len() {
            return None;
        }
        for (i, dim) in input.iter().enumerate() {
            if i as i64 != a && *dim != output_shape[i] {
                return None;
            }
        }
        output_shape[a as usize] += input[a as usize];
    }
    Some(output_shape)
}

pub fn infer_shape_conv_transpose2d(
    input: &[i64],
    weights: &[i64],
    attrs: &AttrMap,
) -> Option<Shape> {
    if input.len() != 4 || weights.len() != 4 {
        return None;
    }
    let batch_size = input[0];
    let input_height = input[2];
    let input_width = input[3];
    let output_channels = weights[1];
    let kernel_height = weights[2];
    let kernel_width = weights[3];

    let p = parse_conv_attrs(attrs);
    let effective_height = p.vertical_dilation * (kernel_height - 1) + 1;
    let effective_width = p.horizontal_dilation * (kernel_width - 1) + 1;
    let output_height = (input_height - 1) * p.vertical_stride - p.pad_top - p.pad_bottom
        + effective_height
        + p.output_pad_bottom;
    let output_width = (input_width - 1) * p.horizontal_stride - p.pad_left - p.pad_right
        + effective_width
        + p.output_pad_right;
    Some(vec![
        batch_size,
        output_channels,
        output_height,
        output_width,
    ])
}

pub fn infer_shape_global_avg_pool(input: &[i64]) -> Option<Shape> {
    if input.len() < 2 {
        return None;
    }
    Some(vec![input[0], input[1]])
}

pub fn infer_shape_flatten(input: &[i64]) -> Option<Shape> {
    if input.is_empty() {
        return None;
    }
    let batch_size = input[0];
    let mut flattened_size: i64 = 1;
    for d in input.iter().skip(1) {
        flattened_size *= *d;
    }
    Some(vec![batch_size, flattened_size])
}

pub fn infer_shape_linear(input: &[i64], out_features: i64) -> Option<Shape> {
    if input.len() != 2 {
        return None;
    }
    Some(vec![input[0], out_features])
}

pub fn infer_shape_reshape(input: &[i64], target: &Shape) -> Option<Shape> {
    if input.is_empty() {
        return None;
    }
    let input_numel: i64 = input.iter().product();

    let mut resolved_shape = target.clone();
    let mut known_size: i64 = 1;
    let mut inferred_index: i64 = -1;

    for (i, dim) in resolved_shape.clone().iter().enumerate() {
        let i64 = i as i64;
        if *dim == -1 {
            if inferred_index >= 0 {
                return None;
            }
            inferred_index = i64;
        } else if *dim == 0 {
            if i64 < input.len() as i64 {
                resolved_shape[i] = input[i];
                known_size *= resolved_shape[i];
            } else {
                return None;
            }
        } else {
            known_size *= *dim;
        }
    }

    if inferred_index >= 0 {
        if input_numel % known_size != 0 {
            return None;
        }
        resolved_shape[inferred_index as usize] = input_numel / known_size;
    }

    let resolved_size: i64 = resolved_shape.iter().product();
    if resolved_size != input_numel {
        return None;
    }

    Some(resolved_shape)
}

pub fn infer_shape_matmul(lhs: &[i64], rhs: &[i64]) -> Option<Shape> {
    if lhs.len() == 1 && rhs.len() == 1 {
        if lhs[0] != rhs[0] {
            return None;
        }
        return Some(vec![]);
    }
    if lhs.len() >= 2 && rhs.len() >= 2 {
        if lhs[lhs.len() - 1] != rhs[rhs.len() - 2] {
            return None;
        }
        let mut output_shape = lhs.to_vec();
        output_shape.pop();
        output_shape.push(rhs[rhs.len() - 1]);
        return Some(output_shape);
    }
    None
}
