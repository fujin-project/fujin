use super::graph::Graph;
use super::node::{OpType, TensorId};
use super::types::{Attr, AttrMap};
use anyhow::{anyhow, Result};

const MIN_SPATIAL_DIVISOR: i64 = 16;

fn conv_attrs(
    vertical_stride: i64,
    horizontal_stride: i64,
    pad_top: i64,
    pad_left: i64,
) -> AttrMap {
    let mut attrs = AttrMap::new();
    attrs.insert(
        "strides".into(),
        Attr::Ints(vec![vertical_stride, horizontal_stride]),
    );
    attrs.insert("padding".into(), Attr::Ints(vec![pad_top, pad_left]));
    attrs.insert("dilation".into(), Attr::Ints(vec![1, 1]));
    attrs
}

fn maxpool_attrs(kernel: i64, stride: i64) -> AttrMap {
    let mut attrs = AttrMap::new();
    attrs.insert("kernel".into(), Attr::Ints(vec![kernel, kernel]));
    attrs.insert("strides".into(), Attr::Ints(vec![stride, stride]));
    attrs.insert("padding".into(), Attr::Ints(vec![0, 0]));
    attrs.insert("dilation".into(), Attr::Ints(vec![1, 1]));
    attrs
}

fn add_conv_tensors(
    graph: &mut Graph,
    input: TensorId,
    in_channels: i64,
    out_channels: i64,
    kernel: i64,
    stride: i64,
    padding: i64,
) -> Result<TensorId> {
    let (h, w) = {
        let s = graph.tensor(input).shape().clone();
        (s[0], s[2])
    };
    let weights = graph.add_tensor_fp32(vec![out_channels, in_channels, kernel, kernel]);
    graph.tensor_mut(weights).fill(0.01);
    let biases = graph.add_tensor_fp32(vec![out_channels]);
    graph.tensor_mut(biases).fill(0.0);
    let output = graph.add_tensor_fp32(vec![h, out_channels, w, w]);
    let node = graph.add_node(OpType::Conv2D, conv_attrs(stride, stride, padding, padding));
    graph.node_mut(node).add_input(input);
    graph.node_mut(node).add_input(weights);
    graph.node_mut(node).add_input(biases);
    graph.node_mut(node).add_output(output);
    Ok(output)
}

fn add_batchnorm_tensors(graph: &mut Graph, input: TensorId, channels: i64) -> Result<TensorId> {
    let (batch, h, w) = {
        let s = graph.tensor(input).shape().clone();
        (s[0], s[2], s[3])
    };
    let gamma = graph.add_tensor_fp32(vec![channels]);
    graph.tensor_mut(gamma).fill(1.0);
    let beta = graph.add_tensor_fp32(vec![channels]);
    graph.tensor_mut(beta).fill(0.0);
    let mean = graph.add_tensor_fp32(vec![channels]);
    graph.tensor_mut(mean).fill(0.0);
    let variance = graph.add_tensor_fp32(vec![channels]);
    graph.tensor_mut(variance).fill(1.0);
    let output = graph.add_tensor_fp32(vec![batch, channels, h, w]);
    let node = graph.add_node(OpType::BatchNorm, AttrMap::new());
    graph.node_mut(node).add_input(input);
    graph.node_mut(node).add_input(gamma);
    graph.node_mut(node).add_input(beta);
    graph.node_mut(node).add_input(mean);
    graph.node_mut(node).add_input(variance);
    graph.node_mut(node).add_output(output);
    Ok(output)
}

fn add_relu(graph: &mut Graph, input: TensorId, channels: i64) -> Result<TensorId> {
    let (batch, h, w) = {
        let s = graph.tensor(input).shape().clone();
        (s[0], s[2], s[3])
    };
    let output = graph.add_tensor_fp32(vec![batch, channels, h, w]);
    let node = graph.add_node(OpType::Relu, AttrMap::new());
    graph.node_mut(node).add_input(input);
    graph.node_mut(node).add_output(output);
    Ok(output)
}

fn add_conv_block(
    graph: &mut Graph,
    input: TensorId,
    in_channels: i64,
    out_channels: i64,
    kernel: i64,
    stride: i64,
    padding: i64,
) -> Result<TensorId> {
    let conv = add_conv_tensors(
        graph,
        input,
        in_channels,
        out_channels,
        kernel,
        stride,
        padding,
    )?;
    let bn = add_batchnorm_tensors(graph, conv, out_channels)?;
    add_relu(graph, bn, out_channels)
}

fn add_maxpool(graph: &mut Graph, input: TensorId, height: i64, width: i64) -> Result<TensorId> {
    let (batch, channels) = {
        let s = graph.tensor(input).shape().clone();
        (s[0], s[1])
    };
    let output = graph.add_tensor_fp32(vec![batch, channels, height, width]);
    let node = graph.add_node(OpType::MaxPool, maxpool_attrs(2, 2));
    graph.node_mut(node).add_input(input);
    graph.node_mut(node).add_output(output);
    Ok(output)
}

fn add_conv_transpose(
    graph: &mut Graph,
    input: TensorId,
    in_channels: i64,
    out_channels: i64,
    height: i64,
    width: i64,
) -> Result<TensorId> {
    let batch = graph.tensor(input).shape()[0];
    let weights = graph.add_tensor_fp32(vec![in_channels, out_channels, 2, 2]);
    graph.tensor_mut(weights).fill(0.01);
    let biases = graph.add_tensor_fp32(vec![out_channels]);
    graph.tensor_mut(biases).fill(0.0);
    let output = graph.add_tensor_fp32(vec![batch, out_channels, height, width]);
    let node = graph.add_node(OpType::ConvTranspose2D, conv_attrs(2, 2, 0, 0));
    graph.node_mut(node).add_input(input);
    graph.node_mut(node).add_input(weights);
    graph.node_mut(node).add_input(biases);
    graph.node_mut(node).add_output(output);
    Ok(output)
}

fn add_concat(graph: &mut Graph, first: TensorId, second: TensorId) -> Result<TensorId> {
    let (batch, c1, h, w) = {
        let s = graph.tensor(first).shape().clone();
        (s[0], s[1], s[2], s[3])
    };
    let c2 = graph.tensor(second).shape()[1];
    let output = graph.add_tensor_fp32(vec![batch, c1 + c2, h, w]);
    let mut attrs = AttrMap::new();
    attrs.insert("axis".into(), Attr::Int(1));
    let node = graph.add_node(OpType::Concat, attrs);
    graph.node_mut(node).add_input(first);
    graph.node_mut(node).add_input(second);
    graph.node_mut(node).add_output(output);
    Ok(output)
}

struct EncoderOutput {
    bottleneck_input: TensorId,
    skip_connections: Vec<TensorId>,
}

fn build_encoder(
    graph: &mut Graph,
    input: TensorId,
    in_channels: i64,
    base_channels: i64,
    height: i64,
    width: i64,
) -> Result<EncoderOutput> {
    let encoder_1 = add_conv_block(graph, input, in_channels, base_channels, 3, 1, 1)?;
    let encoder_2 = add_conv_block(graph, encoder_1, base_channels, base_channels, 3, 1, 1)?;
    let pooled_1 = add_maxpool(graph, encoder_2, height / 2, width / 2)?;

    let encoder_3 = add_conv_block(graph, pooled_1, base_channels, base_channels * 2, 3, 1, 1)?;
    let encoder_4 = add_conv_block(
        graph,
        encoder_3,
        base_channels * 2,
        base_channels * 2,
        3,
        1,
        1,
    )?;
    let pooled_2 = add_maxpool(graph, encoder_4, height / 4, width / 4)?;

    let encoder_5 = add_conv_block(
        graph,
        pooled_2,
        base_channels * 2,
        base_channels * 4,
        3,
        1,
        1,
    )?;
    let encoder_6 = add_conv_block(
        graph,
        encoder_5,
        base_channels * 4,
        base_channels * 4,
        3,
        1,
        1,
    )?;
    let pooled_3 = add_maxpool(graph, encoder_6, height / 8, width / 8)?;

    Ok(EncoderOutput {
        bottleneck_input: pooled_3,
        skip_connections: vec![encoder_6, encoder_4, encoder_2],
    })
}

fn build_bottleneck(graph: &mut Graph, input: TensorId, base_channels: i64) -> Result<TensorId> {
    let b1 = add_conv_block(graph, input, base_channels * 4, base_channels * 8, 3, 1, 1)?;
    add_conv_block(graph, b1, base_channels * 8, base_channels * 8, 3, 1, 1)
}

fn build_decoder_stage(
    graph: &mut Graph,
    input: TensorId,
    skip: &[TensorId],
    base_channels: i64,
    stage_index: i64,
    height: i64,
    width: i64,
) -> Result<TensorId> {
    let channel_scale = 1i64 << stage_index;
    let upsample_in_channels = base_channels * 8 / channel_scale;
    let upsample_out_channels = upsample_in_channels / 2;

    let upsampled = add_conv_transpose(
        graph,
        input,
        upsample_in_channels,
        upsample_out_channels,
        height,
        width,
    )?;
    let concatenated = add_concat(graph, upsampled, skip[stage_index as usize])?;
    let d1 = add_conv_block(
        graph,
        concatenated,
        upsample_out_channels * 2,
        upsample_out_channels,
        3,
        1,
        1,
    )?;
    add_conv_block(
        graph,
        d1,
        upsample_out_channels,
        upsample_out_channels,
        3,
        1,
        1,
    )
}

fn build_output_conv(
    graph: &mut Graph,
    decoder_output: TensorId,
    base_channels: i64,
    out_channels: i64,
    height: i64,
    width: i64,
) -> Result<TensorId> {
    let weights = graph.add_tensor_fp32(vec![out_channels, base_channels, 1, 1]);
    graph.tensor_mut(weights).fill(0.01);
    let biases = graph.add_tensor_fp32(vec![out_channels]);
    graph.tensor_mut(biases).fill(0.0);
    let output = graph.add_tensor_fp32(vec![1, out_channels, height, width]);
    let node = graph.add_node(OpType::Conv2D, conv_attrs(1, 1, 0, 0));
    graph.node_mut(node).add_input(decoder_output);
    graph.node_mut(node).add_input(weights);
    graph.node_mut(node).add_input(biases);
    graph.node_mut(node).add_output(output);
    Ok(output)
}

pub fn build_unet2d(
    in_channels: i64,
    out_channels: i64,
    base_channels: i64,
    height: i64,
    width: i64,
) -> Result<Graph> {
    if height <= 0
        || width <= 0
        || height % MIN_SPATIAL_DIVISOR != 0
        || width % MIN_SPATIAL_DIVISOR != 0
    {
        return Err(anyhow!(
            "UNet2D input height/width must be positive and divisible by 16"
        ));
    }
    let mut graph = Graph::new();
    let input = graph.add_tensor_fp32(vec![1, in_channels, height, width]);
    graph.mark_input(input);

    let encoder = build_encoder(&mut graph, input, in_channels, base_channels, height, width)?;
    let mut decoder = build_bottleneck(&mut graph, encoder.bottleneck_input, base_channels)?;
    let mut current_height = height / 8;
    let mut current_width = width / 8;
    for stage in 0..3 {
        current_height *= 2;
        current_width *= 2;
        decoder = build_decoder_stage(
            &mut graph,
            decoder,
            &encoder.skip_connections,
            base_channels,
            stage,
            current_height,
            current_width,
        )?;
    }
    let output = build_output_conv(
        &mut graph,
        decoder,
        base_channels,
        out_channels,
        height,
        width,
    )?;

    graph.mark_output(output);
    Ok(graph)
}

/// Default UNet2D builder (matches the C++ registry default: 3 in, 2 out,
/// base 64, 256x256), used by `ArchitectureRegistry`.
pub fn build_unet2d_default() -> Graph {
    build_unet2d(3, 2, 64, 256, 256).expect("default UNet2D parameters are valid")
}
