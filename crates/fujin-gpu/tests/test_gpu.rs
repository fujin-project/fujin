use fujin_core::backend::Backend;
use fujin_core::cpu_backend::CpuBackend;
use fujin_core::executor::Executor;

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
