#![allow(clippy::excessive_precision)] // PLAN_MATH spec literals keep their exact decimals
use fujin_core::cpu_backend::CpuBackend;
use fujin_core::executor::Executor;
use fujin_core::graph::Graph;
use fujin_core::node::OpType;
use fujin_core::passes::int8_kernel::Int8KernelPass;
use fujin_core::passes::quantization::QuantizationPass;
use fujin_core::passes::Pass;
use fujin_core::reference_ops;
use fujin_core::tensor::Tensor;
use fujin_core::types::{Attr, AttrMap, DataType};

fn model_path() -> String {
    // Test CWD is the package dir; walk up to the repo root for the fixture.
    let mut dir = std::env::current_dir().unwrap();
    loop {
        let candidate = dir.join("tests").join("models").join("mnist-8.onnx");
        if candidate.exists() {
            return candidate.to_string_lossy().into_owned();
        }
        if !dir.pop() {
            panic!("could not locate mnist-8.onnx");
        }
    }
}

fn fill_inputs(g: &mut Graph) {
    let inputs = g.inputs().to_vec();
    for input in inputs {
        g.tensor_mut(input).fill(0.0);
    }
}

fn run_cpu(g: &mut Graph) -> Vec<f32> {
    let mut exec = Executor::new(g, CpuBackend::new());
    exec.prepare().unwrap();
    exec.run().unwrap();
    let out = g.outputs()[0];
    g.tensor(out).data_fp32().unwrap().to_vec()
}

fn topk(data: &[f32], k: usize) -> Vec<usize> {
    let mut scored: Vec<(f32, usize)> = data
        .iter()
        .copied()
        .enumerate()
        .map(|(i, v)| (v, i))
        .collect();
    scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    scored.into_iter().take(k).map(|(_, i)| i).collect()
}

/// Golden vector 1 (PLAN_MATH §1.3): scale, quantized codes and dequantized
/// values with tol 1e-4; round-trip error ≤ scale/2.
#[test]
fn quantize_linear_golden_vector() {
    let mut input = Tensor::fp32(vec![8]);
    let v = [-1.7f32, 0.6, 1.2, -0.4, 0.9, -1.5, 2.0, -0.2];
    input.data_fp32_mut().unwrap().copy_from_slice(&v);
    let mut out = Tensor::int8(vec![8]);

    reference_ops::quantize_linear(&input, &mut out).unwrap();
    let scale = out.scale().unwrap();
    let expected_scale = 2.0f32 / 127.0;
    assert!(
        (scale - expected_scale).abs() < 1e-4,
        "scale {scale} != {expected_scale}"
    );

    let q = out.data_int8().unwrap();
    let expected_q = [-108i8, 38, 76, -25, 57, -95, 127, -13];
    assert_eq!(q, &expected_q);

    let mut dq = Tensor::fp32(vec![8]);
    reference_ops::dequantize_linear(&out, &mut dq, scale).unwrap();
    let d = dq.data_fp32().unwrap();
    let expected_dq = [
        -1.7007874f32,
        0.59842521,
        1.1968504,
        -0.39370078,
        0.89763778,
        -1.4960630,
        2.0,
        -0.20472440,
    ];
    let mut max_err = 0.0f32;
    for (got, exp) in d.iter().zip(expected_dq.iter()) {
        let err = (got - exp).abs();
        max_err = max_err.max(err);
        assert!(err < 1e-4, "dq {got} vs {exp}");
    }
    // Bound: |v − dq| ≤ scale/2 = max/254
    assert!(max_err <= expected_scale / 2.0);
}

/// Rounding convention: half-away-from-zero (f32::round).
#[test]
fn quantize_round_half_away_from_zero() {
    // scale = max/127 with max = 0.5 → scale = 0.5/127; values at exactly
    // ±0.5·scale must round away from zero (q = ±1).
    let mut input = Tensor::fp32(vec![3]);
    let s = 0.5f32 / 127.0;
    input
        .data_fp32_mut()
        .unwrap()
        .copy_from_slice(&[0.5 * s, -0.5 * s, 0.5]);
    let mut out = Tensor::int8(vec![3]);
    reference_ops::quantize_linear(&input, &mut out).unwrap();
    let q = out.data_int8().unwrap();
    assert_eq!(&q[..2], &[1, -1], "half-away-from-zero rounding expected");
    assert_eq!(q[2], 127);
}

/// Degenerate all-zero input maps to scale 1.0 and q = 0 (PLAN_MATH §1.1).
#[test]
fn quantize_degenerate_zero_max() {
    let mut input = Tensor::fp32(vec![4]);
    input.fill(0.0);
    let mut out = Tensor::int8(vec![4]);
    reference_ops::quantize_linear(&input, &mut out).unwrap();
    assert_eq!(out.scale(), Some(1.0));
    assert!(out.data_int8().unwrap().iter().all(|&q| q == 0));
}

/// Weights-only quantization pass: mnist weights become INT8, DequantizeLinear
/// edges appear, and the graph still runs (activations stay fp32).
#[test]
fn quantize_pass_weights_only_runs_and_stores_int8() {
    let mut g: Graph = fujin_onnx::load(&model_path()).unwrap();
    fill_inputs(&mut g);
    let baseline = run_cpu(&mut g);

    let mut pass = QuantizationPass::default();
    assert_eq!(pass.name(), "quantize");
    assert!(pass.weights_only);
    pass.run(&mut g).unwrap();

    // Weights must be stored as INT8 with a recorded scale.
    let mut int8_weights = 0;
    for t in g.tensors() {
        if t.dtype() == DataType::INT8 {
            int8_weights += 1;
            assert!(t.scale().is_some(), "int8 weight missing scale");
        }
    }
    assert!(
        int8_weights >= 2,
        "expected >=2 quantized weights, got {int8_weights}"
    );

    let has_qdq = g.nodes().iter().any(|n| {
        matches!(
            n.op_type(),
            OpType::QuantizeLinear | OpType::DequantizeLinear
        )
    });
    assert!(
        has_qdq,
        "DequantizeLinear edge expected after weight quantization"
    );
    assert!(g.validate());

    let quantized = run_cpu(&mut g);
    let delta = baseline
        .iter()
        .zip(quantized.iter())
        .map(|(a, b)| (*a - *b).abs())
        .fold(0.0f32, f32::max);
    assert!(delta < 1e-2, "weights-only QDQ delta {delta} >= 1e-2");
}

/// Full int8 kernel mode (weights-only QDQ + collapse + fusion): top-5 index
/// equality and max |Δlogit| ≤ 0.15 (PLAN_MATH §1.6 — NOT 1e-2 elementwise).
/// A non-degenerate input (constant 0.25 fill) exercises the real int8 path.
#[test]
fn int8_kernel_mnist_top5_and_delta() {
    let mut g: Graph = fujin_onnx::load(&model_path()).unwrap();
    // Synthetic digit blob (PLAN_MATH §1.6): non-constant input so the
    // runtime activation quantization actually deviates from fp32.
    {
        let input = g.inputs()[0];
        let data = g.tensor_mut(input).data_fp32_mut().unwrap();
        for (i, v) in data.iter_mut().enumerate() {
            let (y, x) = (i / 28, i % 28);
            *v = if (12..20).contains(&y) && (12..20).contains(&x) {
                0.8 + (i % 5) as f32 * 0.05
            } else {
                0.0
            };
        }
    }
    let baseline = run_cpu(&mut g);

    // Full pipeline: fuse (convs become FusedConvRelu) -> quantize -> collapse.
    let cpu = CpuBackend::new();
    fujin_core::passes::fusion::FusionPass { backend: &cpu }
        .run(&mut g)
        .unwrap();
    QuantizationPass::default().run(&mut g).unwrap();
    Int8KernelPass.run(&mut g).unwrap();

    // No Q/DQ markers should remain; convs carry quantized attrs. (mnist's
    // fc weight is produced by a Reshape node, so only the 2 conv weights
    // are constant and quantizable.)
    assert!(!g.nodes().iter().any(|n| matches!(
        n.op_type(),
        OpType::QuantizeLinear | OpType::DequantizeLinear
    )));
    let quantized_convs = g
        .nodes()
        .iter()
        .filter(|n| {
            matches!(
                n.op_type(),
                OpType::Conv2D | OpType::FusedConvRelu | OpType::MatMul
            )
        })
        .filter(|n| matches!(n.attrs().get("quantized"), Some(Attr::Bool(true))))
        .count();
    assert!(
        quantized_convs >= 2,
        "expected >=2 quantized convs, got {quantized_convs}"
    );
    assert!(g.validate());

    let out = run_cpu(&mut g);
    assert_eq!(
        topk(&baseline, 5),
        topk(&out, 5),
        "top-5 must be index-identical"
    );
    let delta = baseline
        .iter()
        .zip(out.iter())
        .map(|(a, b)| (*a - *b).abs())
        .fold(0.0f32, f32::max);
    assert!(delta <= 0.15, "max |Δlogit| = {delta} > 0.15");
    // Non-degenerate input: the int8 path must actually deviate from fp32
    // (PLAN_MATH measured 0.06–0.11 for realistic inputs).
    assert!(
        delta >= 0.01,
        "int8 delta {delta} suspiciously small — int8 path not exercised?"
    );
}

/// Overflow guard: K = 133_144 is the largest safe i8 dot (PLAN_MATH §1.5).
#[test]
fn int8_matmul_k_boundary_no_overflow() {
    let k = 133_144i64;
    let mut a = Tensor::fp32(vec![1, k]);
    let mut b = Tensor::int8(vec![k, 1]);
    a.fill(0.5);
    b.data_int8_mut().unwrap().fill(127);
    let mut out = Tensor::fp32(vec![1, 1]);
    // acc = 127·127·K = 2,147,479,576 < 2^31 − 1 (margin 4,071).
    reference_ops::matmul_int8(&a, &b, &mut out, 0.5 / 127.0).unwrap();
    let got = out.data_fp32().unwrap()[0];
    let expected = 2147479576.0f64 * (0.5f64 / 127.0) * (0.5f64 / 127.0);
    assert!(
        (got as f64 - expected).abs() < 0.5,
        "got {got} expected {expected}"
    );
}

/// Dynamic mode (weights_only=false) inserts Q/DQ markers around activations;
/// Int8KernelPass collapses the whole pattern into one quantized conv. The
/// collapsed graph must run and stay within the int8 tolerance.
#[test]
fn dynamic_quantize_then_collapse_synthetic() {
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
        *v = ((i % 9) as f32 - 4.0) * 0.2;
    }
    let bias = g.add_tensor_fp32(vec![3]);
    g.tensor_mut(bias).fill(0.05);
    let out = g.add_tensor_fp32(vec![1, 3, 8, 8]);
    let mut attrs = AttrMap::new();
    attrs.insert("strides".into(), Attr::Ints(vec![1, 1]));
    attrs.insert("padding".into(), Attr::Ints(vec![1, 1]));
    attrs.insert("dilation".into(), Attr::Ints(vec![1, 1]));
    let conv = g.add_node(OpType::Conv2D, attrs);
    g.node_mut(conv).add_input(input);
    g.node_mut(conv).add_input(weights);
    g.node_mut(conv).add_input(bias);
    g.node_mut(conv).add_output(out);
    g.mark_output(out);
    // Varying activations so the runtime activation quantization deviates.
    {
        let data = g.tensor_mut(input).data_fp32_mut().unwrap();
        for (i, v) in data.iter_mut().enumerate() {
            *v = (i % 11) as f32 / 10.0;
        }
    }
    let baseline = run_cpu(&mut g);

    QuantizationPass {
        weights_only: false,
    }
    .run(&mut g)
    .unwrap();
    Int8KernelPass.run(&mut g).unwrap();
    assert!(!g.nodes().iter().any(|n| matches!(
        n.op_type(),
        OpType::QuantizeLinear | OpType::DequantizeLinear
    )));
    assert!(g.validate());

    let out = run_cpu(&mut g);
    let delta = baseline
        .iter()
        .zip(out.iter())
        .map(|(a, b)| (*a - *b).abs())
        .fold(0.0f32, f32::max);
    assert!(delta <= 0.15, "collapsed dynamic int8 delta {delta} > 0.15");
    assert!(
        delta >= 1e-4,
        "delta {delta} suspiciously small — int8 activation path not exercised?"
    );
}

/// Synthetic conv parity: int8 kernel vs fp32 conv2d, tol 1e-2.
#[test]
fn int8_conv_kernel_parity() {
    let mut input = Tensor::fp32(vec![1, 2, 6, 6]);
    let mut weights_fp32 = Tensor::fp32(vec![3, 2, 3, 3]);
    let mut bias = Tensor::fp32(vec![3]);
    for (i, v) in input.data_fp32_mut().unwrap().iter_mut().enumerate() {
        *v = ((i % 7) as f32 - 3.0) * 0.25;
    }
    for (i, v) in weights_fp32.data_fp32_mut().unwrap().iter_mut().enumerate() {
        *v = ((i % 5) as f32 - 2.0) * 0.2;
    }
    bias.data_fp32_mut().unwrap().fill(0.1);

    let mut attrs = AttrMap::new();
    attrs.insert("strides".into(), Attr::Ints(vec![1, 1]));
    attrs.insert("padding".into(), Attr::Ints(vec![1, 1]));
    attrs.insert("dilation".into(), Attr::Ints(vec![1, 1]));

    let mut fp32_out = Tensor::fp32(vec![1, 1, 1, 1]);
    reference_ops::conv2d(&input, &weights_fp32, Some(&bias), &mut fp32_out, &attrs).unwrap();

    // Quantize weights via Q/DQ, then run the int8 kernel.
    let mut wq = Tensor::int8(weights_fp32.shape().to_vec());
    reference_ops::quantize_linear(&weights_fp32, &mut wq).unwrap();
    let scale_w = wq.scale().unwrap();
    let mut int8_out = Tensor::fp32(vec![1, 1, 1, 1]);
    reference_ops::conv2d_int8(
        &input,
        &wq,
        Some(&bias),
        &mut int8_out,
        &attrs,
        scale_w,
        false,
    )
    .unwrap();

    let a = fp32_out.data_fp32().unwrap();
    let b = int8_out.data_fp32().unwrap();
    let mut max_err = 0.0f32;
    for (x, y) in a.iter().zip(b.iter()) {
        max_err = max_err.max((x - y).abs());
    }
    assert!(max_err < 1e-2, "int8 vs fp32 conv max err {max_err}");
}
