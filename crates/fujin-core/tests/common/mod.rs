#![allow(dead_code)]

use fujin_core::tensor::Tensor;
use fujin_core::types::{Attr, AttrMap, Shape};

pub fn fill_seq(t: &mut Tensor, start: f32) {
    let d = t.data_fp32_mut().unwrap();
    for (i, v) in d.iter_mut().enumerate() {
        *v = start + i as f32;
    }
}

pub fn const_tensor(shape: Shape, value: f32) -> Tensor {
    let mut t = Tensor::fp32(shape);
    t.fill(value);
    t
}

pub fn same_upper_attrs(s_h: i64, s_w: i64) -> AttrMap {
    let mut a = AttrMap::new();
    a.insert("strides".into(), Attr::Ints(vec![s_h, s_w]));
    a.insert("auto_pad".into(), Attr::Str("SAME_UPPER".into()));
    a
}

pub fn make_conv_input(h: i64, w: i64) -> Tensor {
    let mut t = Tensor::fp32(vec![1, 1, h, w]);
    t.fill(1.0);
    t
}
