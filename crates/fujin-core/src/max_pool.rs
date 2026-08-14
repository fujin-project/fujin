use super::tensor::Tensor;
use super::types::{Attr, AttrMap};
use anyhow::{anyhow, Result};

fn read_bool_attribute(attrs: &AttrMap, name: &str, fallback: bool) -> bool {
    match attrs.get(name) {
        None => fallback,
        Some(Attr::Bool(b)) => *b,
        Some(Attr::Int(i)) => *i != 0,
        _ => fallback,
    }
}

pub fn compute_max_pool_output_size(
    input_size: i64,
    kernel_size: i64,
    stride: i64,
    pad_begin: i64,
    pad_end: i64,
    dilation: i64,
    ceil_mode: bool,
) -> i64 {
    let effective = dilation * (kernel_size - 1) + 1;
    let output_size;
    if ceil_mode {
        output_size = (((input_size + pad_begin + pad_end - effective) as f64) / stride as f64)
            .ceil() as i64
            + 1;
        if output_size > 0 && (output_size - 1) * stride >= input_size + pad_begin {
            output_size - 1
        } else {
            output_size
        }
    } else {
        (input_size + pad_begin + pad_end - effective) / stride + 1
    }
}

pub fn max_pool_2d(input: &Tensor, output: &mut Tensor, attrs: &AttrMap) -> Result<()> {
    let input_shape = input.shape();
    if input_shape.len() != 4 {
        return Err(anyhow!("max_pool_2d requires 4D input (NCHW or NHWC)"));
    }
    let batch_size = input_shape[0];
    let channels = input_shape[1];
    let input_height = input_shape[2];
    let input_width = input_shape[3];

    let mut kernel_height = 2i64;
    let mut kernel_width = 2i64;
    let mut vertical_stride = 2i64;
    let mut horizontal_stride = 2i64;
    let mut pad_top = 0i64;
    let mut pad_bottom = 0i64;
    let mut pad_left = 0i64;
    let mut pad_right = 0i64;
    let mut vertical_dilation = 1i64;
    let mut horizontal_dilation = 1i64;

    if let Some(Attr::Ints(kernel)) = attrs.get("kernel") {
        if let Some(&k) = kernel.first() {
            kernel_height = k;
        }
        if let Some(&k) = kernel.get(1) {
            kernel_width = k;
        }
    }
    if let Some(Attr::Ints(strides)) = attrs.get("strides") {
        if let Some(&s) = strides.first() {
            vertical_stride = s;
        }
        if let Some(&s) = strides.get(1) {
            horizontal_stride = s;
        }
    }
    if let Some(Attr::Ints(pads)) = attrs.get("padding") {
        if let Some(&p) = pads.first() {
            pad_top = p;
        }
        if let Some(&p) = pads.get(1) {
            pad_left = p;
        }
        pad_bottom = if pads.len() >= 4 { pads[2] } else { pad_top };
        pad_right = if pads.len() >= 4 { pads[3] } else { pad_left };
    }
    if let Some(Attr::Ints(dilations)) = attrs.get("dilation") {
        if let Some(&d) = dilations.first() {
            vertical_dilation = d;
        }
        if let Some(&d) = dilations.get(1) {
            horizontal_dilation = d;
        }
    }
    let ceil_mode = read_bool_attribute(attrs, "ceil_mode", false);

    let output_height = compute_max_pool_output_size(
        input_height,
        kernel_height,
        vertical_stride,
        pad_top,
        pad_bottom,
        vertical_dilation,
        ceil_mode,
    );
    let output_width = compute_max_pool_output_size(
        input_width,
        kernel_width,
        horizontal_stride,
        pad_left,
        pad_right,
        horizontal_dilation,
        ceil_mode,
    );

    output.reshape(vec![batch_size, channels, output_height, output_width]);
    let input_data = input.data_fp32().unwrap();
    let output_data = output.data_fp32_mut().unwrap();

    for batch in 0..batch_size {
        for channel in 0..channels {
            for output_y in 0..output_height {
                for output_x in 0..output_width {
                    let mut max_value = f32::NEG_INFINITY;
                    for kernel_y in 0..kernel_height {
                        for kernel_x in 0..kernel_width {
                            let input_y =
                                output_y * vertical_stride + kernel_y * vertical_dilation - pad_top;
                            let input_x = output_x * horizontal_stride
                                + kernel_x * horizontal_dilation
                                - pad_left;
                            if input_y >= 0
                                && input_y < input_height
                                && input_x >= 0
                                && input_x < input_width
                            {
                                let input_index = batch * channels * input_height * input_width
                                    + channel * input_height * input_width
                                    + input_y * input_width
                                    + input_x;
                                max_value = max_value.max(input_data[input_index as usize]);
                            }
                        }
                    }
                    let output_index = batch * channels * output_height * output_width
                        + channel * output_height * output_width
                        + output_y * output_width
                        + output_x;
                    output_data[output_index as usize] = max_value;
                }
            }
        }
    }
    Ok(())
}
