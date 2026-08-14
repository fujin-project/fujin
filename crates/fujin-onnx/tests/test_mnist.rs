use fujin_core::cpu_backend::CpuBackend;
use fujin_core::executor::Executor;
use fujin_core::graph::Graph;
use fujin_core::types::Shape;

fn model_path() -> String {
    // Test CWD is the package dir (crates/fujin-onnx). Walk up to repo root.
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

#[test]
fn load_mnist() {
    let g: Graph = fujin_onnx::load(&model_path()).unwrap();
    assert!(g.validate());
    assert!(!g.nodes().is_empty());
    assert!(!g.tensors().is_empty());
    assert!(!g.outputs().is_empty());
    let out = g.outputs()[0];
    let shape = g.tensor(out).shape();
    assert_eq!(shape.len(), 2);
    assert_eq!(shape[0], 1);
    assert_eq!(shape[1], 10);
}

#[test]
fn execute_mnist_end_to_end() {
    let mut g: Graph = fujin_onnx::load(&model_path()).unwrap();
    assert!(g.validate());

    let inputs = g.inputs().to_vec();
    let shape = Shape::from(vec![1, 1, 28, 28]);
    for input in inputs {
        g.tensor_mut(input).reshape(shape.clone());
        g.tensor_mut(input).fill(0.0);
    }

    let mut exec = Executor::new(&mut g, CpuBackend);
    exec.prepare().unwrap();
    exec.run().unwrap();

    let out = g.outputs()[0];
    assert_eq!(g.tensor(out).shape(), &[1, 10]);
    let data = g.tensor(out).data_fp32().unwrap();
    assert_eq!(data.len(), 10);
    assert!(data.iter().all(|v| v.is_finite()));

    // Ground truth verified against ONNX Runtime with all-zero input.
    // The literals keep full decimal precision from ORT output on purpose.
    #[allow(clippy::excessive_precision)]
    let expected: [f32; 10] = [
        -0.044856027,
        0.007791661,
        0.068100818,
        0.029993741,
        -0.126409635,
        0.140218750,
        -0.055284902,
        -0.049383815,
        0.084322050,
        -0.054540414,
    ];
    for (i, (got, exp)) in data.iter().zip(expected.iter()).enumerate() {
        let tol = 1e-5 + 1e-4 * exp.abs();
        assert!(
            (got - exp).abs() <= tol,
            "index {i}: got {got} expected {exp}"
        );
    }
}
