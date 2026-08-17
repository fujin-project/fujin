#![allow(clippy::excessive_precision)] // PLAN_MATH spec literals keep their exact decimals
use fujin_core::cpu_backend::CpuBackend;
use fujin_core::executor::Executor;
use fujin_core::graph::Graph;
use fujin_core::node::OpType;
use fujin_core::passes::fusion::FusionPass;
use fujin_core::passes::Pass;
use fujin_core::reference_ops;
use fujin_core::tensor::Tensor;
use fujin_core::types::{Attr, AttrMap};

fn run_cpu(g: &mut Graph) -> Vec<f32> {
    let mut exec = Executor::new(g, CpuBackend::new());
    exec.prepare().unwrap();
    exec.run().unwrap();
    let out = g.outputs()[0];
    g.tensor(out).data_fp32().unwrap().to_vec()
}

/// Golden vector 2 (PLAN_MATH §3.2): BN fold math with tol 1e-5.
#[test]
fn bn_fold_golden_values() {
    let w = [0.5f32, -0.25, 0.75, 1.0, -0.5, 0.25, -0.75, 0.5, -1.0];
    let gamma = [1.5f32];
    let beta = [-0.4f32];
    let mean = [0.3f32];
    let variance = [0.25f32];
    let eps = 1e-5f32;

    let inv_std = 1.0f32 / (variance[0] + eps).sqrt();
    let c = gamma[0] * inv_std;
    let s = beta[0] - mean[0] * c;
    let b_new = 0.2f32 * c + s;

    assert!((c - 2.9999399185180664f32).abs() < 1e-5, "c = {c}");
    assert!((s - -1.2999820709228516f32).abs() < 1e-5, "s = {s}");
    assert!(
        (b_new - -0.69999408721923828f32).abs() < 1e-5,
        "b' = {b_new}"
    );

    let expected_w: [f32; 9] = [
        1.49996996,
        -0.74998498,
        2.24995494,
        2.99993992,
        -1.49996996,
        0.74998498,
        -2.24995494,
        1.49996996,
        -2.99993992,
    ];
    for (i, (got, exp)) in w.iter().map(|x| x * c).zip(expected_w.iter()).enumerate() {
        assert!((got - exp).abs() < 1e-5, "w'[{i}] = {got} vs {exp}");
    }
}

/// Conv->BN folding changes the accumulation rounding (PLAN_MATH §3.3):
/// fused-vs-unfused must stay within 1e-5, NOT bit-exact.
#[test]
fn bn_fold_fused_matches_unfused() {
    // Unfused reference: conv(w) + b, then BN.
    let mut input = Tensor::fp32(vec![1, 1, 4, 4]);
    for (i, v) in input.data_fp32_mut().unwrap().iter_mut().enumerate() {
        *v = (i % 5) as f32 * 0.5 - 1.0;
    }
    let w = [0.5f32, -0.25, 0.75, 1.0, -0.5, 0.25, -0.75, 0.5, -1.0];
    let mut weights = Tensor::fp32(vec![1, 1, 3, 3]);
    weights.data_fp32_mut().unwrap().copy_from_slice(&w);
    let mut bias = Tensor::fp32(vec![1]);
    bias.data_fp32_mut().unwrap()[0] = 0.2;

    let mut conv_out = Tensor::fp32(vec![1, 1, 2, 2]);
    let mut attrs = AttrMap::new();
    attrs.insert("strides".into(), Attr::Ints(vec![1, 1]));
    attrs.insert("padding".into(), Attr::Ints(vec![0, 0]));
    attrs.insert("dilation".into(), Attr::Ints(vec![1, 1]));
    reference_ops::conv2d(&input, &weights, Some(&bias), &mut conv_out, &attrs).unwrap();

    let mut gamma = Tensor::fp32(vec![1]);
    let mut beta = Tensor::fp32(vec![1]);
    let mut mean = Tensor::fp32(vec![1]);
    let mut variance = Tensor::fp32(vec![1]);
    gamma.data_fp32_mut().unwrap()[0] = 1.5;
    beta.data_fp32_mut().unwrap()[0] = -0.4;
    mean.data_fp32_mut().unwrap()[0] = 0.3;
    variance.data_fp32_mut().unwrap()[0] = 0.25;
    let mut unfused = Tensor::fp32(vec![1, 1, 2, 2]);
    reference_ops::batch_norm(
        &conv_out,
        &gamma,
        &beta,
        &mean,
        &variance,
        &mut unfused,
        1e-5,
    )
    .unwrap();

    // Fused: weights w' = w·c, bias b' = b·c + s, single conv.
    let c = 1.5f32 * (1.0f32 / (0.25f32 + 1e-5).sqrt());
    let s = -0.4f32 - 0.3f32 * c;
    let mut fused_w = Tensor::fp32(vec![1, 1, 3, 3]);
    for (i, x) in fused_w.data_fp32_mut().unwrap().iter_mut().enumerate() {
        *x = w[i] * c;
    }
    let mut fused_b = Tensor::fp32(vec![1]);
    fused_b.data_fp32_mut().unwrap()[0] = 0.2 * c + s;
    let mut fused = Tensor::fp32(vec![1, 1, 2, 2]);
    reference_ops::conv2d(&input, &fused_w, Some(&fused_b), &mut fused, &attrs).unwrap();

    let a = unfused.data_fp32().unwrap();
    let b = fused.data_fp32().unwrap();
    let max_err = a
        .iter()
        .zip(b)
        .map(|(x, y)| (*x - *y).abs())
        .fold(0.0f32, f32::max);
    assert!(max_err <= 1e-5, "fused vs unfused max err {max_err} > 1e-5");
}

/// End-to-end BN fold through the pass on a synthetic Conv->BN->Relu graph.
#[test]
fn fusion_pass_folds_bn_and_relu() {
    let mut g = Graph::new();
    let input = g.add_tensor_fp32(vec![1, 2, 8, 8]);
    g.mark_input(input);
    let weights = g.add_tensor_fp32(vec![3, 2, 3, 3]);
    for (i, v) in g
        .tensor_mut(weights)
        .data_fp32_mut()
        .unwrap()
        .iter_mut()
        .enumerate()
    {
        *v = (i % 7) as f32 * 0.1 - 0.3;
    }
    let bias = g.add_tensor_fp32(vec![3]);
    g.tensor_mut(bias).fill(0.05);
    let conv_out = g.add_tensor_fp32(vec![1, 3, 8, 8]);
    let mut attrs = AttrMap::new();
    attrs.insert("strides".into(), Attr::Ints(vec![1, 1]));
    attrs.insert("padding".into(), Attr::Ints(vec![1, 1]));
    attrs.insert("dilation".into(), Attr::Ints(vec![1, 1]));
    let conv = g.add_node(OpType::Conv2D, attrs);
    g.node_mut(conv).add_input(input);
    g.node_mut(conv).add_input(weights);
    g.node_mut(conv).add_input(bias);
    g.node_mut(conv).add_output(conv_out);

    let gamma = g.add_tensor_fp32(vec![3]);
    let beta = g.add_tensor_fp32(vec![3]);
    let mean = g.add_tensor_fp32(vec![3]);
    let variance = g.add_tensor_fp32(vec![3]);
    for (i, v) in g
        .tensor_mut(gamma)
        .data_fp32_mut()
        .unwrap()
        .iter_mut()
        .enumerate()
    {
        *v = 1.0 + i as f32 * 0.2;
    }
    g.tensor_mut(beta).fill(-0.1);
    for (i, v) in g
        .tensor_mut(mean)
        .data_fp32_mut()
        .unwrap()
        .iter_mut()
        .enumerate()
    {
        *v = 0.1 + i as f32 * 0.05;
    }
    for (i, v) in g
        .tensor_mut(variance)
        .data_fp32_mut()
        .unwrap()
        .iter_mut()
        .enumerate()
    {
        *v = 0.5 + i as f32 * 0.25;
    }
    let bn_out = g.add_tensor_fp32(vec![1, 3, 8, 8]);
    let mut bn_attrs = AttrMap::new();
    bn_attrs.insert("eps".into(), Attr::Float(1e-5));
    let bn = g.add_node(OpType::BatchNorm, bn_attrs);
    for t in [conv_out, gamma, beta, mean, variance] {
        g.node_mut(bn).add_input(t);
    }
    g.node_mut(bn).add_output(bn_out);

    let relu_out = g.add_tensor_fp32(vec![1, 3, 8, 8]);
    let relu = g.add_node(OpType::Relu, AttrMap::new());
    g.node_mut(relu).add_input(bn_out);
    g.node_mut(relu).add_output(relu_out);
    g.mark_output(relu_out);

    g.tensor_mut(input).fill(0.3);
    let baseline = run_cpu(&mut g);

    let node_count_before = g.nodes().len();
    let cpu = CpuBackend::new();
    let mut pass = FusionPass { backend: &cpu };
    pass.run(&mut g).unwrap();
    assert!(g.nodes().len() < node_count_before, "expected node removal");

    let has_fused = g
        .nodes()
        .iter()
        .any(|n| n.op_type() == OpType::FusedConvRelu);
    assert!(has_fused, "expected FusedConvRelu node after fusion");
    assert!(!g.nodes().iter().any(|n| n.op_type() == OpType::BatchNorm));
    assert!(g.validate());

    let fused_out = run_cpu(&mut g);
    let max_err = baseline
        .iter()
        .zip(fused_out.iter())
        .map(|(a, b)| (*a - *b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_err <= 1e-5, "fused graph vs baseline max err {max_err}");
}

/// Conv+ReLU fusion is bit-exact: FusedConvRelu == Conv followed by Relu.
#[test]
fn conv_relu_fusion_is_bit_exact() {
    let mut input = Tensor::fp32(vec![1, 1, 5, 5]);
    for (i, v) in input.data_fp32_mut().unwrap().iter_mut().enumerate() {
        *v = (i % 7) as f32 * 0.5 - 1.5;
    }
    let mut weights = Tensor::fp32(vec![2, 1, 3, 3]);
    for (i, v) in weights.data_fp32_mut().unwrap().iter_mut().enumerate() {
        *v = (i % 5) as f32 * 0.25 - 0.5;
    }
    let mut bias = Tensor::fp32(vec![2]);
    bias.data_fp32_mut().unwrap().copy_from_slice(&[-0.3, 0.4]);

    let mut attrs = AttrMap::new();
    attrs.insert("strides".into(), Attr::Ints(vec![1, 1]));
    attrs.insert("padding".into(), Attr::Ints(vec![1, 1]));
    attrs.insert("dilation".into(), Attr::Ints(vec![1, 1]));

    let mut conv_out = Tensor::fp32(vec![1, 2, 5, 5]);
    reference_ops::conv2d(&input, &weights, Some(&bias), &mut conv_out, &attrs).unwrap();
    let mut unfused = Tensor::fp32(vec![1, 2, 5, 5]);
    reference_ops::relu(&conv_out, &mut unfused).unwrap();

    let mut fused = Tensor::fp32(vec![1, 2, 5, 5]);
    reference_ops::conv2d_relu(&input, &weights, Some(&bias), &mut fused, &attrs).unwrap();

    let a = unfused.data_fp32().unwrap();
    let b = fused.data_fp32().unwrap();
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert_eq!(x.to_bits(), y.to_bits(), "bit mismatch at {i}: {x} vs {y}");
    }
}

/// unet2d (base_c 8, 128x128): fused graph matches baseline within 1e-5.
#[test]
fn unet2d_fusion_parity() {
    let mut g = fujin_core::unet2d::build_unet2d(3, 2, 8, 128, 128).unwrap();
    for tid in 0..g.tensors().len() {
        if g.tensor(tid).numel() > 0 {
            g.tensor_mut(tid).fill(0.01);
        }
    }
    let baseline = run_cpu(&mut g);

    let cpu = CpuBackend::new();
    let mut pass = FusionPass { backend: &cpu };
    pass.run(&mut g).unwrap();
    let fused_count = g
        .nodes()
        .iter()
        .filter(|n| n.op_type() == OpType::FusedConvRelu)
        .count();
    assert!(
        fused_count >= 10,
        "expected many fused conv-relus, got {fused_count}"
    );
    assert!(!g.nodes().iter().any(|n| n.op_type() == OpType::BatchNorm));
    assert!(g.validate());

    let fused_out = run_cpu(&mut g);
    let max_err = baseline
        .iter()
        .zip(fused_out.iter())
        .map(|(a, b)| (*a - *b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_err <= 1e-5,
        "unet2d fused vs baseline max err {max_err}"
    );
}
