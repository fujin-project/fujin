use fujin_core::max_pool::max_pool_2d;
use fujin_core::tensor::Tensor;
use fujin_core::types::{Attr, AttrMap};

#[test]
fn simple_2d() {
    let mut input = Tensor::fp32(vec![1, 1, 4, 4]);
    let vals = [
        1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0,
    ];
    {
        let d = input.data_fp32_mut().unwrap();
        d.copy_from_slice(&vals);
    }
    let mut output = Tensor::fp32(vec![1, 1, 2, 2]);

    let mut attrs = AttrMap::new();
    attrs.insert("kernel".into(), Attr::Ints(vec![2, 2]));
    attrs.insert("strides".into(), Attr::Ints(vec![2, 2]));
    attrs.insert("padding".into(), Attr::Ints(vec![0, 0]));
    attrs.insert("dilation".into(), Attr::Ints(vec![1, 1]));
    attrs.insert("ceil_mode".into(), Attr::Bool(false));

    max_pool_2d(&input, &mut output, &attrs).unwrap();
    let o = output.data_fp32().unwrap();
    assert!((o[0] - 6.0).abs() < 1e-4);
    assert!((o[1] - 8.0).abs() < 1e-4);
    assert!((o[2] - 14.0).abs() < 1e-4);
    assert!((o[3] - 16.0).abs() < 1e-4);
}

#[test]
fn with_padding() {
    let mut input = Tensor::fp32(vec![1, 1, 3, 3]);
    for i in 0..9 {
        input.data_fp32_mut().unwrap()[i] = (i + 1) as f32;
    }
    let mut output = Tensor::fp32(vec![1, 1, 3, 3]);

    let mut attrs = AttrMap::new();
    attrs.insert("kernel".into(), Attr::Ints(vec![2, 2]));
    attrs.insert("strides".into(), Attr::Ints(vec![1, 1]));
    attrs.insert("padding".into(), Attr::Ints(vec![0, 0]));
    attrs.insert("dilation".into(), Attr::Ints(vec![1, 1]));
    attrs.insert("ceil_mode".into(), Attr::Bool(false));

    max_pool_2d(&input, &mut output, &attrs).unwrap();
    let o = output.data_fp32().unwrap();
    assert!((o[0] - 5.0).abs() < 1e-4);
}
