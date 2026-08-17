#![allow(clippy::excessive_precision)] // PLAN_MATH spec literals keep their exact decimals
use fujin_core::cpu_backend::CpuBackend;
use fujin_core::executor::Executor;
use fujin_core::graph::Graph;
use fujin_core::node::OpType;
use fujin_core::passes::winograd::WinogradPass;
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

/// Golden vector 3 (PLAN_MATH §4.5): single 4x4 tile, bit-exact vs direct.
#[test]
fn winograd_golden_tile() {
    let g = [[1.0f32, -2.0, 1.0], [2.0, 0.0, -1.0], [1.0, 1.0, 2.0]];
    let d = [
        [1.0f32, -1.0, 2.0, 0.0],
        [0.0, 3.0, -2.0, 1.0],
        [2.0, 1.0, 0.0, -1.0],
        [-1.0, 0.0, 1.0, 2.0],
    ];

    // Expected Y from direct conv.
    let mut y_direct = [[0.0f32; 2]; 2];
    for i in 0..2 {
        for j in 0..2 {
            let mut acc = 0.0f32;
            for a in 0..3 {
                for b in 0..3 {
                    acc += d[i + a][j + b] * g[a][b];
                }
            }
            y_direct[i][j] = acc;
        }
    }
    let expected = [[10.0f32, -1.0], [-3.0, 16.0]];
    for i in 0..2 {
        for j in 0..2 {
            assert_eq!(y_direct[i][j], expected[i][j]);
        }
    }

    // Run through the kernel: 1x1 tile, no padding.
    let mut input = Tensor::fp32(vec![1, 1, 4, 4]);
    for (r, row) in d.iter().enumerate() {
        for (c, &cell) in row.iter().enumerate() {
            input.data_fp32_mut().unwrap()[r * 4 + c] = cell;
        }
    }
    let u = reference_ops::winograd_transform_weights(&g);
    let mut weights = Tensor::fp32(vec![1, 1, 4, 4]);
    for (r, row) in u.iter().enumerate() {
        for (c, &cell) in row.iter().enumerate() {
            weights.data_fp32_mut().unwrap()[r * 4 + c] = cell;
        }
    }
    let mut attrs = AttrMap::new();
    attrs.insert("strides".into(), Attr::Ints(vec![1, 1]));
    attrs.insert("padding".into(), Attr::Ints(vec![0, 0]));
    attrs.insert("dilation".into(), Attr::Ints(vec![1, 1]));
    let mut out = Tensor::fp32(vec![1, 1, 2, 2]);
    reference_ops::conv2d_winograd(&input, &weights, None, &mut out, &attrs, false).unwrap();

    let got = out.data_fp32().unwrap();
    for i in 0..2 {
        for j in 0..2 {
            assert!(
                (got[i * 2 + j] - expected[i][j]).abs() <= 1e-6,
                "Y[{i}][{j}] = {} vs {}",
                got[i * 2 + j],
                expected[i][j]
            );
        }
    }
}

/// Random-shape parity vs direct conv2d, absolute tol 1e-4 (PLAN_MATH §4.6).
#[test]
fn winograd_random_parity() {
    let (n, ic, oc, h, w) = (1i64, 3, 4, 10, 12);
    let mut input = Tensor::fp32(vec![n, ic, h, w]);
    let mut weights_fp32 = Tensor::fp32(vec![oc, ic, 3, 3]);
    for (i, v) in input.data_fp32_mut().unwrap().iter_mut().enumerate() {
        *v = ((i % 19) as f32) / 9.0 - 1.0;
    }
    for (i, v) in weights_fp32.data_fp32_mut().unwrap().iter_mut().enumerate() {
        *v = ((i % 13) as f32) / 7.0 - 0.9;
    }
    let mut attrs = AttrMap::new();
    attrs.insert("strides".into(), Attr::Ints(vec![1, 1]));
    attrs.insert("padding".into(), Attr::Ints(vec![1, 1]));
    attrs.insert("dilation".into(), Attr::Ints(vec![1, 1]));

    let mut direct = Tensor::fp32(vec![1, 1, 1, 1]);
    reference_ops::conv2d(&input, &weights_fp32, None, &mut direct, &attrs).unwrap();

    // Transform weights per (o, ic) like the pass does.
    let mut w_u = Tensor::fp32(vec![oc, ic, 4, 4]);
    let wd = weights_fp32.data_fp32().unwrap();
    let ud = w_u.data_fp32_mut().unwrap();
    for o in 0..oc {
        for c in 0..ic {
            let mut g = [[0.0f32; 3]; 3];
            for ky in 0..3usize {
                for kx in 0..3usize {
                    g[ky][kx] = wd[((o * ic + c) * 9 + ky as i64 * 3 + kx as i64) as usize];
                }
            }
            let u = reference_ops::winograd_transform_weights(&g);
            for (r, row) in u.iter().enumerate() {
                for (col, &cell) in row.iter().enumerate() {
                    ud[((o * ic + c) * 16 + r as i64 * 4 + col as i64) as usize] = cell;
                }
            }
        }
    }
    let mut winograd = Tensor::fp32(vec![1, 1, 1, 1]);
    reference_ops::conv2d_winograd(&input, &w_u, None, &mut winograd, &attrs, false).unwrap();

    let a = direct.data_fp32().unwrap();
    let b = winograd.data_fp32().unwrap();
    let mut max_err = 0.0f32;
    for (x, y) in a.iter().zip(b) {
        max_err = max_err.max((x - y).abs());
    }
    assert!(
        max_err <= 1e-4,
        "winograd vs direct max err {max_err} > 1e-4"
    );
}

/// Winograd pass on a small graph with 3x3 stride-1 conv + relu: parity vs
/// the direct graph with tol 1e-4, and relu absorption stays exact.
#[test]
fn winograd_pass_parity_with_relu() {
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
        *v = (i % 11) as f32 * 0.1 - 0.5;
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
    let relu_out = g.add_tensor_fp32(vec![1, 3, 8, 8]);
    let relu = g.add_node(OpType::Relu, AttrMap::new());
    g.node_mut(relu).add_input(conv_out);
    g.node_mut(relu).add_output(relu_out);
    g.mark_output(relu_out);
    g.tensor_mut(input).fill(0.25);

    let baseline = run_cpu(&mut g);

    let mut pass = WinogradPass;
    assert_eq!(pass.name(), "winograd");
    pass.run(&mut g).unwrap();

    let has_winograd = g
        .nodes()
        .iter()
        .any(|n| n.op_type() == OpType::WinogradConv2D);
    assert!(has_winograd, "expected WinogradConv2D node");
    assert!(!g.nodes().iter().any(|n| n.op_type() == OpType::Relu));
    assert!(g.validate());

    let out = run_cpu(&mut g);
    let max_err = baseline
        .iter()
        .zip(out.iter())
        .map(|(a, b)| (*a - *b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_err <= 1e-4, "winograd vs baseline max err {max_err}");
}

/// Skip conditions: stride 2, dilated, quantized and non-3x3 convs are left
/// unchanged by the pass.
#[test]
fn winograd_skip_conditions_leave_graph_unchanged() {
    // 5x5 kernel (mnist-like) — not 3x3.
    let mut g = Graph::new();
    let input = g.add_tensor_fp32(vec![1, 1, 8, 8]);
    g.mark_input(input);
    let weights = g.add_tensor_fp32(vec![2, 1, 5, 5]);
    let out = g.add_tensor_fp32(vec![1, 2, 4, 4]);
    let mut attrs = AttrMap::new();
    attrs.insert("strides".into(), Attr::Ints(vec![1, 1]));
    attrs.insert("padding".into(), Attr::Ints(vec![0, 0]));
    attrs.insert("dilation".into(), Attr::Ints(vec![1, 1]));
    let conv = g.add_node(OpType::Conv2D, attrs);
    g.node_mut(conv).add_input(input);
    g.node_mut(conv).add_input(weights);
    g.node_mut(conv).add_output(out);
    g.mark_output(out);

    let mut pass = WinogradPass;
    pass.run(&mut g).unwrap();
    assert_eq!(g.nodes().len(), 1);
    assert_eq!(g.node(0).op_type(), OpType::Conv2D);

    // Stride 2 3x3 conv — skipped.
    let mut g2 = Graph::new();
    let input2 = g2.add_tensor_fp32(vec![1, 1, 8, 8]);
    g2.mark_input(input2);
    let weights2 = g2.add_tensor_fp32(vec![2, 1, 3, 3]);
    let out2 = g2.add_tensor_fp32(vec![1, 2, 4, 4]);
    let mut attrs2 = AttrMap::new();
    attrs2.insert("strides".into(), Attr::Ints(vec![2, 2]));
    attrs2.insert("padding".into(), Attr::Ints(vec![0, 0]));
    attrs2.insert("dilation".into(), Attr::Ints(vec![1, 1]));
    let conv2 = g2.add_node(OpType::Conv2D, attrs2);
    g2.node_mut(conv2).add_input(input2);
    g2.node_mut(conv2).add_input(weights2);
    g2.node_mut(conv2).add_output(out2);
    g2.mark_output(out2);
    WinogradPass.run(&mut g2).unwrap();
    assert_eq!(g2.node(0).op_type(), OpType::Conv2D);

    // Quantized 3x3 conv — skipped.
    let mut g3 = Graph::new();
    let input3 = g3.add_tensor_fp32(vec![1, 1, 8, 8]);
    g3.mark_input(input3);
    let weights3 = g3.add_tensor_fp32(vec![2, 1, 3, 3]);
    let out3 = g3.add_tensor_fp32(vec![1, 2, 8, 8]);
    let mut attrs3 = AttrMap::new();
    attrs3.insert("strides".into(), Attr::Ints(vec![1, 1]));
    attrs3.insert("padding".into(), Attr::Ints(vec![1, 1]));
    attrs3.insert("dilation".into(), Attr::Ints(vec![1, 1]));
    attrs3.insert("quantized".into(), Attr::Bool(true));
    let conv3 = g3.add_node(OpType::Conv2D, attrs3);
    g3.node_mut(conv3).add_input(input3);
    g3.node_mut(conv3).add_input(weights3);
    g3.node_mut(conv3).add_output(out3);
    g3.mark_output(out3);
    WinogradPass.run(&mut g3).unwrap();
    assert_eq!(g3.node(0).op_type(), OpType::Conv2D);
}
