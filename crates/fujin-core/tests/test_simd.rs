#![allow(clippy::excessive_precision)] // PLAN_MATH spec literals keep their exact decimals
use fujin_core::reference_ops;
use fujin_core::simd::{add_simd, dot_simd, mul_simd, relu_simd, sum_chunked8};
use fujin_core::tensor::Tensor;
use fujin_core::types::{Attr, AttrMap};

/// Counterexample from PLAN_MATH §2.1: naive sequential (fold) vs the
/// canonical chunked-8 scheme differ by -0.5 for K = 16. This asserts that
/// sum_chunked8 implements the canonical order, not the naive one.
#[test]
fn chunked8_counterexample_matches_spec() {
    let p = [
        -1657403.38f32,
        -1052758.0,
        1205097.88,
        328648.156,
        -1623485.5,
        -267492.25,
        -83794.8125,
        -1361044.25,
        938308.625,
        -1545311.88,
        -435087.219,
        66960.727,
        -277487.906,
        347194.281,
        951351.188,
        1825069.12,
    ];
    let naive: f32 = p.iter().copied().fold(0.0f32, |a, b| a + b);
    let chunked = sum_chunked8(&p);
    assert_eq!(naive, -2641235.5f32);
    assert_eq!(chunked, -2641235.0f32);
}

/// Scalar vs SIMD bit-equality for K ∈ {1, 7, 8, 9, 16, 17, 200} on random
/// vectors: both paths must agree bit-for-bit.
#[test]
fn dot_simd_bit_identical_to_chunked8() {
    let mut rng = 12345u64;
    for &k in &[1usize, 7, 8, 9, 16, 17, 200] {
        let mut a = Vec::with_capacity(k);
        let mut b = Vec::with_capacity(k);
        for _ in 0..k {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            a.push(((rng >> 24) % 2000) as f32 / 100.0 - 10.0);
            b.push(((rng >> 8) % 2000) as f32 / 100.0 - 10.0);
        }
        let simd = dot_simd(&a, &b);
        let products: Vec<f32> = a.iter().zip(b.iter()).map(|(x, y)| x * y).collect();
        let scalar = sum_chunked8(&products);
        assert_eq!(
            simd.to_bits(),
            scalar.to_bits(),
            "K={k}: SIMD and scalar chunked must be bit-identical"
        );
    }
}

/// Elementwise SIMD helpers match the scalar reference bit-for-bit.
#[test]
fn elementwise_simd_bit_identical() {
    let n = 100usize;
    let mut a = vec![0f32; n];
    let mut b = vec![0f32; n];
    for i in 0..n {
        a[i] = ((i * 37) % 100) as f32 / 11.0 - 4.0;
        b[i] = ((i * 13) % 100) as f32 / 7.0 - 6.0;
    }
    let mut out = vec![0f32; n];
    relu_simd(&a, &mut out);
    for i in 0..n {
        let expected = if a[i] > 0.0 { a[i] } else { 0.0 };
        assert_eq!(out[i].to_bits(), expected.to_bits());
    }
    add_simd(&a, &b, &mut out);
    for i in 0..n {
        assert_eq!(out[i].to_bits(), (a[i] + b[i]).to_bits());
    }
    mul_simd(&a, &b, &mut out);
    for i in 0..n {
        assert_eq!(out[i].to_bits(), (a[i] * b[i]).to_bits());
    }
}

fn conv_attrs() -> AttrMap {
    let mut attrs = AttrMap::new();
    attrs.insert("strides".into(), Attr::Ints(vec![1, 1]));
    attrs.insert("padding".into(), Attr::Ints(vec![1, 1]));
    attrs.insert("dilation".into(), Attr::Ints(vec![1, 1]));
    attrs
}

/// Matmul and conv outputs are byte-identical with 1 vs 8 rayon threads
/// (only the independent output loops are parallelized; each accumulation
/// keeps the canonical chunked order).
#[test]
fn rayon_parity_multi_thread() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(8)
        .build()
        .unwrap();
    let pool1 = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let (m1, c1) = pool.install(run_parallel_pair);
    let (m2, c2) = pool1.install(run_parallel_pair);

    assert_eq!(m1.len(), m2.len());
    for (x, y) in m1.iter().zip(m2.iter()) {
        assert_eq!(x.to_bits(), y.to_bits(), "matmul rayon parity");
    }
    assert_eq!(c1.len(), c2.len());
    for (x, y) in c1.iter().zip(c2.iter()) {
        assert_eq!(x.to_bits(), y.to_bits(), "conv rayon parity");
    }
}

fn run_parallel_pair() -> (Vec<f32>, Vec<f32>) {
    let mut lhs = Tensor::fp32(vec![512, 128]);
    let mut rhs = Tensor::fp32(vec![128, 64]);
    for (i, v) in lhs.data_fp32_mut().unwrap().iter_mut().enumerate() {
        *v = (i % 31) as f32 / 10.0 - 1.5;
    }
    for (i, v) in rhs.data_fp32_mut().unwrap().iter_mut().enumerate() {
        *v = (i % 17) as f32 / 8.0 - 1.0;
    }
    let mut out = Tensor::fp32(vec![512, 64]);
    reference_ops::matmul(&lhs, &rhs, &mut out).unwrap();
    let m = out.data_fp32().unwrap().to_vec();

    let mut input = Tensor::fp32(vec![4, 16, 32, 32]);
    for (i, v) in input.data_fp32_mut().unwrap().iter_mut().enumerate() {
        *v = (i % 23) as f32 / 9.0 - 1.2;
    }
    let mut weights = Tensor::fp32(vec![16, 16, 3, 3]);
    for (i, v) in weights.data_fp32_mut().unwrap().iter_mut().enumerate() {
        *v = (i % 13) as f32 / 6.0 - 1.0;
    }
    let mut out = Tensor::fp32(vec![4, 16, 32, 32]);
    reference_ops::conv2d(&input, &weights, None, &mut out, &conv_attrs()).unwrap();
    (m, out.data_fp32().unwrap().to_vec())
}

/// Conv transpose gather form: parity with the scatter semantics (validated
/// via known small values) and bit-identical under 1 vs 8 threads.
#[test]
fn conv_transpose2d_parity_and_parallel() {
    let mut input = Tensor::fp32(vec![1, 2, 4, 4]);
    for (i, v) in input.data_fp32_mut().unwrap().iter_mut().enumerate() {
        *v = (i % 9) as f32 / 4.0 - 1.0;
    }
    let mut weights = Tensor::fp32(vec![2, 3, 2, 2]);
    for (i, v) in weights.data_fp32_mut().unwrap().iter_mut().enumerate() {
        *v = (i % 7) as f32 / 5.0 - 0.6;
    }
    let mut attrs = AttrMap::new();
    attrs.insert("strides".into(), Attr::Ints(vec![2, 2]));
    attrs.insert("padding".into(), Attr::Ints(vec![0, 0]));
    attrs.insert("dilation".into(), Attr::Ints(vec![1, 1]));

    let mut out = Tensor::fp32(vec![1, 3, 8, 8]);
    reference_ops::conv_transpose2d(&input, &weights, None, &mut out, &attrs).unwrap();
    let single = out.data_fp32().unwrap().to_vec();

    // Reference: naive scatter accumulation (old kernel semantics).
    let mut ref_out = vec![0.0f32; 3 * 8 * 8];
    let (ic, oc) = (2i64, 3i64);
    let (ih, iw) = (4i64, 4i64);
    let id = input.data_fp32().unwrap();
    let wd = weights.data_fp32().unwrap();
    for b in 0..1i64 {
        for c in 0..ic {
            for iy in 0..ih {
                for ix in 0..iw {
                    for ky in 0..2i64 {
                        for kx in 0..2i64 {
                            let oy = iy * 2 + ky;
                            let ox = ix * 2 + kx;
                            for o in 0..oc {
                                let in_idx = (b * ic + c) * ih * iw + iy * iw + ix;
                                let w_idx = (c * oc + o) * 4 + ky * 2 + kx;
                                ref_out[(b * oc + o) as usize * 64 + (oy * 8 + ox) as usize] +=
                                    id[in_idx as usize] * wd[w_idx as usize];
                            }
                        }
                    }
                }
            }
        }
    }
    for (i, (x, y)) in single.iter().zip(ref_out.iter()).enumerate() {
        assert!(
            (x - y).abs() < 1e-5,
            "conv_transpose scatter parity at {i}: {x} vs {y}"
        );
    }

    // Parallel path is bit-identical to the single-thread path.
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(8)
        .build()
        .unwrap();
    let (par_out,) = pool.install(|| {
        let mut out = Tensor::fp32(vec![1, 3, 8, 8]);
        reference_ops::conv_transpose2d(&input, &weights, None, &mut out, &attrs).unwrap();
        (out.data_fp32().unwrap().to_vec(),)
    });
    for (i, (x, y)) in single.iter().zip(par_out.iter()).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "conv_transpose rayon parity at {i}"
        );
    }
}
