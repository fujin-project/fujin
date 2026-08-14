use fujin_core::graph::Graph;
use fujin_core::node::OpType;

mod common;

#[test]
fn build_dag() {
    let mut g = Graph::new();
    let t1 = g.add_tensor_fp32(vec![2, 3]);
    let t2 = g.add_tensor_fp32(vec![3, 4]);
    let t3 = g.add_tensor_fp32(vec![2, 4]);

    let n1 = g.add_node(OpType::Input, Default::default());
    g.node_mut(n1).add_output(t1);
    let n2 = g.add_node(OpType::Input, Default::default());
    g.node_mut(n2).add_output(t2);
    let n3 = g.add_node(OpType::MatMul, Default::default());
    g.node_mut(n3).add_input(t1);
    g.node_mut(n3).add_input(t2);
    g.node_mut(n3).add_output(t3);

    assert!(g.validate());
    assert_eq!(g.topological_sort().len(), 3);
}

#[test]
fn cycle_detection() {
    let mut g = Graph::new();
    let t1 = g.add_tensor_fp32(vec![1]);
    let t2 = g.add_tensor_fp32(vec![1]);
    let n1 = g.add_node(OpType::Add, Default::default());
    let n2 = g.add_node(OpType::Mul, Default::default());

    g.node_mut(n1).add_output(t1);
    g.node_mut(n2).add_input(t1);
    g.node_mut(n2).add_output(t2);
    g.node_mut(n1).add_input(t2);

    assert!(!g.validate());
}

#[test]
fn topological_sort() {
    let mut g = Graph::new();
    let a = g.add_tensor_fp32(vec![1]);
    let b = g.add_tensor_fp32(vec![1]);
    let c = g.add_tensor_fp32(vec![1]);

    let n1 = g.add_node(OpType::Input, Default::default());
    g.node_mut(n1).add_output(a);
    let n2 = g.add_node(OpType::Relu, Default::default());
    g.node_mut(n2).add_input(a);
    g.node_mut(n2).add_output(b);
    let n3 = g.add_node(OpType::Add, Default::default());
    g.node_mut(n3).add_input(b);
    g.node_mut(n3).add_output(c);

    let sorted = g.topological_sort();
    assert_eq!(sorted.len(), 3);
    assert_eq!(sorted[0], n1);
    assert_eq!(sorted[1], n2);
    assert_eq!(sorted[2], n3);
}
