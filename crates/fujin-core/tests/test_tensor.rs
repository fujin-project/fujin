use fujin_core::tensor::Tensor;
use fujin_core::types::{DataType, MemoryLayout};

#[test]
fn creation() {
    let t = Tensor::new(vec![2, 3, 4, 5], DataType::FP32, MemoryLayout::NHWC);
    assert_eq!(t.shape(), &[2, 3, 4, 5]);
    assert_eq!(t.dtype(), DataType::FP32);
    assert_eq!(t.layout(), MemoryLayout::NHWC);
    assert_eq!(t.numel(), 2 * 3 * 4 * 5);
    assert_eq!(t.bytes(), 2 * 3 * 4 * 5 * 4);
    assert!(t.is_contiguous());
}

#[test]
fn fill() {
    let mut t = Tensor::fp32(vec![2, 2]);
    t.fill(3.0);
    assert!(t.data_fp32().unwrap().iter().all(|&v| v == 3.0));
}

#[test]
fn to_string() {
    let t = Tensor::fp32(vec![1, 2]);
    let s = t.to_string();
    assert!(!s.is_empty());
    assert!(s.contains("shape=["));
}

#[test]
fn reshape_recompute() {
    let mut t = Tensor::fp32(vec![2, 3]);
    t.fill(1.5);
    t.reshape(vec![3, 2]);
    assert_eq!(t.shape(), &[3, 2]);
    assert_eq!(t.numel(), 6);
}
