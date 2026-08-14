use fujin_core::cpu_backend::CpuBackend;
use fujin_core::executor::Executor;
use fujin_core::unet2d::build_unet2d;

#[test]
fn build_and_validate() {
    let g = build_unet2d(3, 2, 64, 256, 256).unwrap();
    assert!(g.validate());
    assert!(!g.nodes().is_empty());
    assert!(!g.tensors().is_empty());
    assert!(!g.outputs().is_empty());
    let out = g.outputs()[0];
    assert_eq!(g.tensor(out).shape(), &[1, 2, 256, 256]);
}

#[test]
fn registry_built_in() {
    assert!(fujin_core::architecture_registry::ArchitectureRegistry::has("unet2d"));
    let g = fujin_core::architecture_registry::ArchitectureRegistry::create("unet2d")
        .expect("registry must build unet2d");
    assert!(g.validate());
    let out = g.outputs()[0];
    assert_eq!(g.tensor(out).shape(), &[1, 2, 256, 256]);
}

#[test]
fn execute_with_cpu_backend() {
    // Small config keeps the brute-force reference convs fast in debug builds.
    let mut g = build_unet2d(3, 2, 8, 128, 128).unwrap();
    assert!(g.validate());

    for tid in 0..g.tensors().len() {
        if g.tensor(tid).numel() > 0 {
            g.tensor_mut(tid).fill(0.01);
        }
    }

    let mut exec = Executor::new(&mut g, CpuBackend::new());
    exec.prepare().unwrap();
    exec.run().unwrap();

    let out = g.outputs()[0];
    assert_eq!(g.tensor(out).shape(), &[1, 2, 128, 128]);
    assert!(g.tensor(out).data_fp32().is_some());
}
