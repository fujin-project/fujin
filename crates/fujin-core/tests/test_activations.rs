use fujin_core::activations;
use fujin_core::tensor::Tensor;

fn tensor(values: &[f32], shape: Vec<i64>) -> Tensor {
    let mut tensor = Tensor::fp32(shape);
    tensor.data_fp32_mut().unwrap().copy_from_slice(values);
    tensor
}

#[test]
fn sigmoid_is_stable_at_large_magnitudes() {
    let input = tensor(&[-100.0, 0.0, 100.0], vec![3]);
    let mut output = Tensor::fp32(vec![3]);
    activations::sigmoid(&input, &mut output).unwrap();
    let values = output.data_fp32().unwrap();
    assert!(values[0] >= 0.0);
    assert!((values[1] - 0.5).abs() < 1e-6);
    assert!(values[2] <= 1.0);
}

#[test]
fn softmax_normalizes_along_negative_axis() {
    let input = tensor(&[1.0, 2.0, 3.0, 1000.0, 1001.0, 1002.0], vec![2, 3]);
    let mut output = Tensor::fp32(vec![2, 3]);
    activations::softmax(&input, &mut output, -1).unwrap();
    for row in output.data_fp32().unwrap().chunks_exact(3) {
        assert!((row.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    }
}

#[test]
fn layer_norm_applies_scale_and_bias() {
    let input = tensor(&[1.0, 2.0, 3.0, 4.0], vec![2, 2]);
    let scale = tensor(&[2.0, 2.0], vec![2]);
    let bias = tensor(&[1.0, 1.0], vec![2]);
    let mut output = Tensor::fp32(vec![2, 2]);
    activations::layer_norm(&input, Some(&scale), Some(&bias), &mut output, 1e-5, -1).unwrap();
    let values = output.data_fp32().unwrap();
    assert!((values[0] + 1.0).abs() < 1e-3);
    assert!((values[1] - 3.0).abs() < 1e-3);
}
