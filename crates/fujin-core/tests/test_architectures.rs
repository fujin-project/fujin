use fujin_core::cpu_backend::CpuBackend;
use fujin_core::executor::Executor;
use fujin_core::resnet::build_resnet18;
use fujin_core::swin::build_swin;
use fujin_core::vit::build_vit;

fn run(mut graph: fujin_core::graph::Graph) {
    assert!(graph.validate());
    let mut executor = Executor::new(&mut graph, CpuBackend::new());
    executor.prepare().unwrap();
    executor.run().unwrap();
    let output = graph.tensor(graph.outputs()[0]);
    assert!(output.data_fp32().unwrap().iter().all(|v| v.is_finite()));
}

#[test]
fn built_in_architectures_execute() {
    run(build_resnet18(3, 10, 2, 32, 32).unwrap());
    run(build_vit(16, 8, 8, 2, 1, 4).unwrap());
    run(build_swin(14, 4, 4).unwrap());
}

#[test]
fn registry_contains_phase_4_architectures() {
    for name in ["resnet18", "vit", "swin"] {
        let graph = fujin_core::architecture_registry::ArchitectureRegistry::create(name).unwrap();
        assert!(graph.validate());
        assert_eq!(graph.inputs().len(), 1);
        assert_eq!(graph.outputs().len(), 1);
    }
}
