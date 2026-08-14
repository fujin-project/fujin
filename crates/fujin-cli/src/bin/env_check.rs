use fujin_core::graph::Graph;
use fujin_core::node::OpType;

fn add(a: i32, b: i32) -> i32 {
    a + b
}

fn main() {
    let mut values = [3, 1, 4, 1, 5].to_vec();
    values.sort_unstable();

    let mut g = Graph::new();
    let t = g.add_tensor_fp32(vec![2, 2]);
    let n = g.add_node(OpType::Input, Default::default());
    g.node_mut(n).add_output(t);
    let ok = g.validate();

    println!("Fujin environment check: Rust OK");
    println!("add(2, 3) = {}", add(2, 3));
    println!("sorted vec size = {}", values.len());
    println!("graph validation = {ok}");
    if !ok {
        std::process::exit(1);
    }
}
