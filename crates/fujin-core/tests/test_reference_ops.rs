use fujin_core::reference_ops;
use fujin_core::shape_inference::{
    infer_shape_conv2d, infer_shape_conv_transpose2d, infer_shape_maxpool, infer_shape_mul,
};
use fujin_core::tensor::Tensor;
use fujin_core::types::{Attr, AttrMap};

mod common;
use common::{const_tensor, fill_seq, make_conv_input, same_upper_attrs};

#[test]
fn auto_pad_same_upper_conv() {
    let out = infer_shape_conv2d(&[1, 1, 10, 10], &[1, 1, 3, 3], &same_upper_attrs(2, 2));
    assert_eq!(out, Some(vec![1, 1, 5, 5]));
}

#[test]
fn auto_pad_same_upper_max_pool() {
    let out = infer_shape_maxpool(&[1, 2, 8, 8], &same_upper_attrs(2, 2));
    assert_eq!(out, Some(vec![1, 2, 4, 4]));
}

#[test]
fn auto_pad_valid_uses_explicit_pads() {
    let mut attrs = same_upper_attrs(2, 2);
    attrs.insert("auto_pad".into(), Attr::Str("VALID".into()));
    let out = infer_shape_conv2d(&[1, 1, 10, 10], &[1, 1, 3, 3], &attrs);
    assert_eq!(out, Some(vec![1, 1, 4, 4]));
}

#[test]
fn conv_execution_matches_inference_with_auto_pad() {
    let input = make_conv_input(10, 10);
    let weights = const_tensor(vec![1, 1, 3, 3], 1.0);
    let mut output = Tensor::fp32(vec![1, 1, 1, 1]);

    reference_ops::conv2d(&input, &weights, None, &mut output, &same_upper_attrs(2, 2)).unwrap();

    assert_eq!(output.shape(), &[1, 1, 5, 5]);
    let out = output.data_fp32().unwrap();
    assert!((out[0] - 9.0).abs() < 1e-4);
    assert!((out[4 * 5 + 4] - 4.0).abs() < 1e-4);
    assert!((out[4 * 5] - 6.0).abs() < 1e-4);
}

#[test]
fn conv_transpose_output_padding() {
    let mut attrs = AttrMap::new();
    attrs.insert("strides".into(), Attr::Ints(vec![2, 2]));
    attrs.insert("output_padding".into(), Attr::Ints(vec![1, 1]));
    let out = infer_shape_conv_transpose2d(&[1, 1, 3, 3], &[1, 1, 2, 2], &attrs);
    assert_eq!(out, Some(vec![1, 1, 7, 7]));
}

#[test]
fn conv_transpose_execution_matches_inference_with_output_padding() {
    let mut input = Tensor::fp32(vec![1, 1, 3, 3]);
    fill_seq(&mut input, 1.0);
    let weights = const_tensor(vec![1, 1, 2, 2], 1.0);
    let mut output = Tensor::fp32(vec![1, 1, 7, 7]);

    let mut attrs = AttrMap::new();
    attrs.insert("strides".into(), Attr::Ints(vec![2, 2]));
    attrs.insert("output_padding".into(), Attr::Ints(vec![1, 1]));

    reference_ops::conv_transpose2d(&input, &weights, None, &mut output, &attrs).unwrap();
    let out = output.data_fp32().unwrap();
    assert!((out[0] - 1.0).abs() < 1e-4);
    assert!((out[5 * 7 + 5] - 9.0).abs() < 1e-4);
    assert!((out[2 * 7 + 2] - 5.0).abs() < 1e-4);
    assert!((out[5 * 7] - 7.0).abs() < 1e-4);
    assert!((out[6 * 7 + 6] - 0.0).abs() < 1e-4);
}

#[test]
fn mul_broadcast() {
    assert_eq!(infer_shape_mul(&[1, 10], &[10]), Some(vec![1, 10]));
    assert_eq!(infer_shape_mul(&[2, 3], &[3]), Some(vec![2, 3]));
    assert_eq!(infer_shape_mul(&[1, 1], &[1, 10]), Some(vec![1, 10]));
}

#[test]
fn mul_broadcast_execution() {
    let mut a = Tensor::fp32(vec![1, 4]);
    let mut b = Tensor::fp32(vec![4]);
    fill_seq(&mut a, 1.0);
    fill_seq(&mut b, 1.0);
    let mut out = Tensor::fp32(vec![1, 1]);

    reference_ops::mul(&a, &b, &mut out).unwrap();
    assert_eq!(out.shape(), &[1, 4]);
    let o = out.data_fp32().unwrap();
    assert!((o[0] - 1.0).abs() < 1e-4);
    assert!((o[3] - 16.0).abs() < 1e-4);
}

#[test]
fn reshape_infer_dim_negative_one() {
    let mut input = Tensor::fp32(vec![2, 3]);
    fill_seq(&mut input, 0.0);
    let mut output = Tensor::fp32(vec![1, 1]);

    let mut attrs = AttrMap::new();
    attrs.insert("shape".into(), Attr::Ints(vec![3, -1]));
    reference_ops::reshape(&input, &mut output, &attrs).unwrap();

    assert_eq!(output.shape(), &[3, 2]);
    let o = output.data_fp32().unwrap();
    assert!((o[0] - 0.0).abs() < 1e-4);
    assert!((o[5] - 5.0).abs() < 1e-4);
}

#[test]
fn reshape_zero_copies_input_dim() {
    let mut input = Tensor::fp32(vec![2, 3]);
    fill_seq(&mut input, 1.0);
    let mut output = Tensor::fp32(vec![1, 1]);

    let mut attrs = AttrMap::new();
    attrs.insert("shape".into(), Attr::Ints(vec![2, 0]));
    reference_ops::reshape(&input, &mut output, &attrs).unwrap();

    assert_eq!(output.shape(), &[2, 3]);
}

#[test]
fn reshape_numel_mismatch_errors() {
    let input = Tensor::fp32(vec![2, 3]);
    let mut output = Tensor::fp32(vec![1, 1]);

    let mut attrs = AttrMap::new();
    attrs.insert("shape".into(), Attr::Ints(vec![4, -1]));
    assert!(reference_ops::reshape(&input, &mut output, &attrs).is_err());
}

#[test]
fn max_pool_asymmetric_pads() {
    let mut input = Tensor::fp32(vec![1, 1, 3, 3]);
    fill_seq(&mut input, 1.0);
    let mut output = Tensor::fp32(vec![1, 1, 1, 1]);

    let mut attrs = AttrMap::new();
    attrs.insert("kernel".into(), Attr::Ints(vec![2, 2]));
    attrs.insert("strides".into(), Attr::Ints(vec![1, 1]));
    attrs.insert("padding".into(), Attr::Ints(vec![0, 0, 1, 1]));

    fujin_core::max_pool::max_pool_2d(&input, &mut output, &attrs).unwrap();

    assert_eq!(output.shape(), &[1, 1, 3, 3]);
    let o = output.data_fp32().unwrap();
    assert!((o[2 * 3 + 2] - 9.0).abs() < 1e-4);
}

#[test]
fn max_pool_ceil_mode_from_int64() {
    let mut input = Tensor::fp32(vec![1, 1, 4, 4]);
    input.fill(1.0);
    let mut output = Tensor::fp32(vec![1, 1, 1, 1]);

    let mut attrs = AttrMap::new();
    attrs.insert("kernel".into(), Attr::Ints(vec![2, 2]));
    attrs.insert("strides".into(), Attr::Ints(vec![2, 2]));
    attrs.insert("padding".into(), Attr::Ints(vec![0, 0]));
    attrs.insert("dilation".into(), Attr::Ints(vec![1, 1]));
    attrs.insert("ceil_mode".into(), Attr::Int(1));

    fujin_core::max_pool::max_pool_2d(&input, &mut output, &attrs).unwrap();
    assert_eq!(output.shape(), &[1, 1, 2, 2]);
}
