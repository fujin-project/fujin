use fujin_core::backend::Backend;
use fujin_core::cpu_backend::CpuBackend;
use fujin_core::executor::Executor;
use fujin_core::graph::Graph;
use fujin_core::node::OpType;
use fujin_core::types::{Attr, AttrMap};

fn model_path() -> String {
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

fn run_with<B: Backend>(backend: B) -> Vec<f32> {
    let mut g = fujin_onnx::load(&model_path()).unwrap();
    let inputs = g.inputs().to_vec();
    for input in inputs {
        g.tensor_mut(input).fill(0.0);
    }
    let mut exec = Executor::new(&mut g, backend);
    exec.prepare().unwrap();
    exec.run().unwrap();
    g.tensor(g.outputs()[0]).data_fp32().unwrap().to_vec()
}

fn synthetic_graph() -> Graph {
    let mut g = Graph::new();
    let input = g.add_tensor_fp32(vec![2, 3]);
    let rhs = g.add_tensor_fp32(vec![2, 3, 2]);
    let lhs = g.add_tensor_fp32(vec![2, 2, 3]);
    g.tensor_mut(input).fill(-1.0);
    g.tensor_mut(rhs).fill(0.25);
    g.tensor_mut(lhs).fill(0.5);
    g.mark_input(input);

    let erf_out = g.add_tensor_fp32(vec![2, 3]);
    let erf = g.add_node(OpType::Erf, AttrMap::new());
    g.node_mut(erf).add_input(input);
    g.node_mut(erf).add_output(erf_out);
    g.mark_output(erf_out);

    let gelu_out = g.add_tensor_fp32(vec![2, 3]);
    let gelu = g.add_node(OpType::Gelu, AttrMap::new());
    g.node_mut(gelu).add_input(input);
    g.node_mut(gelu).add_output(gelu_out);
    g.mark_output(gelu_out);

    let softmax_out = g.add_tensor_fp32(vec![2, 3]);
    let mut softmax_attrs = AttrMap::new();
    softmax_attrs.insert("axis".into(), Attr::Int(-1));
    let softmax = g.add_node(OpType::Softmax, softmax_attrs);
    g.node_mut(softmax).add_input(input);
    g.node_mut(softmax).add_output(softmax_out);
    g.mark_output(softmax_out);

    let matmul_out = g.add_tensor_fp32(vec![2, 2, 2]);
    let matmul = g.add_node(OpType::MatMul, AttrMap::new());
    g.node_mut(matmul).add_input(lhs);
    g.node_mut(matmul).add_input(rhs);
    g.node_mut(matmul).add_output(matmul_out);
    g.mark_output(matmul_out);
    g
}

#[test]
fn gpu_matches_cpu_on_mnist() {
    // Skip gracefully when no GPU adapter is available (e.g. CI headless).
    let gpu = match fujin_gpu::GpuBackend::new() {
        Ok(b) => b,
        Err(_) => {
            eprintln!("no GPU adapter available; skipping GPU test");
            return;
        }
    };
    let cpu = run_with(CpuBackend::new());
    let gpu = run_with(gpu);
    assert_eq!(cpu.len(), gpu.len());
    for (i, (c, g)) in cpu.iter().zip(gpu.iter()).enumerate() {
        let tol = 1e-4 + 1e-4 * c.abs();
        assert!((c - g).abs() <= tol, "index {i}: CPU={c} GPU={g}");
    }
}

#[test]
fn gpu_matches_cpu_on_phase_48_ops() {
    let gpu = match fujin_gpu::GpuBackend::new() {
        Ok(b) => b,
        Err(_) => {
            eprintln!("no GPU adapter available; skipping Phase 4.8 test");
            return;
        }
    };
    let mut cpu_graph = synthetic_graph();
    let mut cpu = Executor::new(&mut cpu_graph, CpuBackend::new());
    cpu.prepare().unwrap();
    cpu.run().unwrap();
    let expected: Vec<Vec<f32>> = cpu_graph
        .outputs()
        .iter()
        .map(|&id| cpu_graph.tensor(id).data_fp32().unwrap().to_vec())
        .collect();

    let mut gpu_graph = synthetic_graph();
    let mut gpu_exec = Executor::new(&mut gpu_graph, gpu);
    gpu_exec.prepare().unwrap();
    gpu_exec.run().unwrap();
    for (&id, values) in gpu_graph.outputs().iter().zip(expected.iter()) {
        for (index, (&actual, &want)) in gpu_graph
            .tensor(id)
            .data_fp32()
            .unwrap()
            .iter()
            .zip(values)
            .enumerate()
        {
            assert!(
                (actual - want).abs() <= 2e-4,
                "index {index}: CPU={want} GPU={actual}"
            );
        }
    }
}
