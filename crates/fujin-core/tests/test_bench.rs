#![allow(clippy::excessive_precision)] // PLAN_MATH spec literals keep their exact decimals
use fujin_core::bench::{median, Benchmark};
use fujin_core::cpu_backend::CpuBackend;
use fujin_core::graph::Graph;
use fujin_core::node::OpType;
use fujin_core::types::{Attr, AttrMap, DataType};

/// PePR worked example (PLAN_MATH §6.1): acc 0.985, latency 2.3 ms, mem
/// 0.4 GB, TDP 65 W → pepr = 7161.55 (relative tol 1e-2).
#[test]
fn pepr_worked_example() {
    let tdp = 65.0f64;
    let latency_s = 0.0023;
    let mem_gb = 0.4;
    let acc = 0.985;
    let energy = tdp * latency_s;
    let pepr = acc / (latency_s * mem_gb * energy);
    let expected = 7161.55;
    assert!(
        ((pepr - expected) / expected).abs() < 1e-2,
        "pepr {pepr} vs {expected}"
    );
}

#[test]
fn median_odd_and_even() {
    let odd = vec![3.0, 1.0, 2.0];
    assert_eq!(median(&odd), 2.0);
    let even = vec![4.0, 1.0, 3.0, 2.0];
    assert!(
        (median(&even) - 2.5).abs() < 1e-12,
        "even median must average middles in f64"
    );
}

/// peak_tensor_bytes = Σ numel · bytes_per_elem (FP32 4, FP16 2, INT8 1)
/// over ALL tensors, including unconnected ones.
#[test]
fn peak_tensor_bytes_dtype_weighted() {
    let mut g = Graph::new();
    g.add_tensor_fp32(vec![2, 3]); // 6·4 = 24
    g.add_tensor(
        vec![4],
        DataType::INT8,
        fujin_core::types::MemoryLayout::NCHW,
    ); // 4
    g.add_tensor(
        vec![2, 2],
        DataType::FP16,
        fujin_core::types::MemoryLayout::NCHW,
    ); // 8
    let in_t = g.add_tensor_fp32(vec![4]); // 16
    let mut attrs = AttrMap::new();
    attrs.insert("shape".into(), Attr::Ints(vec![1, 4]));
    let node = g.add_node(OpType::Reshape, attrs);
    let out_t = g.add_tensor_fp32(vec![1, 4]);
    g.node_mut(node).add_input(in_t);
    g.node_mut(node).add_output(out_t);
    g.mark_output(out_t);
    g.tensor_mut(in_t).fill(1.0);

    let peak: u64 = g
        .tensors()
        .iter()
        .map(|t| t.numel().max(0) as u64 * t.dtype().size() as u64)
        .sum();
    // a (24) + b (4) + c (8) + in_t (16) + out_t (16)
    assert_eq!(peak, 24 + 4 + 8 + 16 + 16);

    // The Benchmark computes the same value end-to-end.
    let mut backend = CpuBackend::new();
    let result = Benchmark::new(1, 2, 65.0)
        .run(&mut g, &mut backend, "test", None)
        .unwrap();
    assert_eq!(result.peak_tensor_bytes, 68);
}

/// Sanity: running a trivial graph through the Benchmark produces finite,
/// positive numbers.
#[test]
fn benchmark_runs_trivial_graph() {
    let mut g = Graph::new();
    let a = g.add_tensor_fp32(vec![4]);
    g.mark_input(a);
    g.tensor_mut(a).fill(1.0);
    let out = g.add_tensor_fp32(vec![4]);
    let node = g.add_node(OpType::Relu, AttrMap::new());
    g.node_mut(node).add_input(a);
    g.node_mut(node).add_output(out);
    g.mark_output(out);

    let mut backend = CpuBackend::new();
    let result = Benchmark::new(1, 5, 65.0)
        .run(&mut g, &mut backend, "test", Some(0.01))
        .unwrap();
    assert!(result.latency_ms > 0.0);
    assert!(result.latency_ms.is_finite());
    assert!(result.pepr.is_finite());
    assert!(result.pepr > 0.0);
    assert_eq!(result.accuracy_delta, Some(0.01));
}
