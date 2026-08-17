use fujin_core::graph::Graph;
use fujin_core::node::OpType;
use fujin_core::passes::pruning::PruningPass;
use fujin_core::passes::Pass;
use fujin_core::tensor::Tensor;
use fujin_core::types::{Attr, AttrMap, DataType, MemoryLayout};

/// Synthetic graph: one Conv2D with a constant weight tensor.
fn conv_graph(weights: &Tensor) -> Graph {
    let mut g = Graph::new();
    let input = g.add_tensor_fp32(vec![1, 2, 4, 4]);
    g.mark_input(input);
    let w = g.add_tensor(
        weights.shape().to_vec(),
        weights.dtype(),
        MemoryLayout::NCHW,
    );
    match weights.dtype() {
        DataType::FP32 => {
            g.tensor_mut(w)
                .data_fp32_mut()
                .unwrap()
                .copy_from_slice(weights.data_fp32().unwrap());
        }
        DataType::INT8 => {
            g.tensor_mut(w)
                .data_int8_mut()
                .unwrap()
                .copy_from_slice(weights.data_int8().unwrap());
        }
        _ => unreachable!(),
    }
    let out = g.add_tensor_fp32(vec![1, 3, 2, 2]);
    let mut attrs = AttrMap::new();
    attrs.insert("strides".into(), Attr::Ints(vec![1, 1]));
    attrs.insert("padding".into(), Attr::Ints(vec![0, 0]));
    attrs.insert("dilation".into(), Attr::Ints(vec![1, 1]));
    let node = g.add_node(OpType::Conv2D, attrs);
    g.node_mut(node).add_input(input);
    g.node_mut(node).add_input(w);
    g.node_mut(node).add_output(out);
    g.mark_output(out);
    g
}

fn pseudo_random(n: usize) -> Tensor {
    let mut w = Tensor::fp32(vec![n as i64]);
    for (i, v) in w.data_fp32_mut().unwrap().iter_mut().enumerate() {
        let x = ((i as u64 * 2654435761u64 % 1000) as f32) / 1000.0;
        *v = if i % 2 == 0 { x } else { -x };
    }
    w
}

/// Random weights, n = 1000, p = 0.5 → achieved sparsity exactly 0.500.
#[test]
fn pruning_reaches_target_sparsity_exactly() {
    let w = pseudo_random(1000);
    let mut g = conv_graph(&w);

    let mut pass = PruningPass::new(0.5);
    assert_eq!(pass.name(), "prune");
    pass.run(&mut g).unwrap();

    let weight_id = g.node(0).inputs()[1];
    let data = g.tensor(weight_id).data_fp32().unwrap();
    let zeros = data.iter().filter(|&&v| v == 0.0).count();
    assert_eq!(zeros, 500, "floor(0.5·1000) = 500 zeros expected");

    let (_, sparsity) = pass.layer_sparsity()[0];
    assert!((sparsity - 0.5).abs() < 0.01, "sparsity {sparsity}");

    // The zeroed set is exactly the k-smallest by (|w|, index): zeroed values
    // are bit-exact 0.0, everything else is bit-identical to the baseline.
    let orig = pseudo_random(1000);
    let orig_data = orig.data_fp32().unwrap();
    let mut ranked: Vec<(f32, usize)> = orig_data
        .iter()
        .copied()
        .enumerate()
        .map(|(i, v)| (v.abs(), i))
        .collect();
    ranked.sort_by(|a, b| {
        a.0.partial_cmp(&b.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.1.cmp(&b.1))
    });
    let zeroed_set: std::collections::HashSet<usize> =
        ranked.iter().take(500).map(|&(_, i)| i).collect();
    for (i, &v) in data.iter().enumerate() {
        if zeroed_set.contains(&i) {
            assert_eq!(
                v.to_bits(),
                0.0f32.to_bits(),
                "zeroed element {i} must be bit-exact 0.0"
            );
        } else {
            assert_eq!(
                v.to_bits(),
                orig_data[i].to_bits(),
                "unpruned element {i} changed"
            );
        }
    }
}

/// All-constant weights (unet2d's 0.01-filled tensors): ties must still give
/// exactly floor(p·n)/n via the (|w|, index) lexicographic rule.
#[test]
fn pruning_all_constant_ties() {
    let mut w = Tensor::fp32(vec![1000]);
    w.fill(0.01);
    let mut g = conv_graph(&w);

    let mut pass = PruningPass::new(0.5);
    pass.run(&mut g).unwrap();

    let weight_id = g.node(0).inputs()[1];
    let data = g.tensor(weight_id).data_fp32().unwrap();
    let zeros = data.iter().filter(|&&v| v == 0.0).count();
    assert_eq!(zeros, 500, "constant ties must still reach floor(p·n)/n");
    // The zeroed entries are the first k by row-major index.
    assert_eq!(data[0], 0.0);
    assert_eq!(data[499], 0.0);
    assert_eq!(data[500], 0.01);
}

/// p = 1 degenerates to zeroing everything (documented behavior).
#[test]
fn pruning_p1_zeroes_everything() {
    let mut w = Tensor::fp32(vec![64]);
    for (i, v) in w.data_fp32_mut().unwrap().iter_mut().enumerate() {
        *v = (i % 3) as f32 * 0.5 + 0.1;
    }
    let mut g = conv_graph(&w);
    let mut pass = PruningPass::new(1.0);
    pass.run(&mut g).unwrap();
    let weight_id = g.node(0).inputs()[1];
    assert!(g
        .tensor(weight_id)
        .data_fp32()
        .unwrap()
        .iter()
        .all(|&v| v == 0.0));
}

/// Non-constant (produced) and int8 weights are skipped.
#[test]
fn pruning_skips_non_constant_and_int8() {
    let mut w = Tensor::int8(vec![16]);
    w.data_int8_mut().unwrap().fill(7);
    let mut g = conv_graph(&w);
    let mut pass = PruningPass::new(0.5);
    pass.run(&mut g).unwrap();
    assert!(
        pass.layer_sparsity().is_empty(),
        "int8 weights must be skipped"
    );

    // Weight with a producer node is not a constant → skipped.
    let w2 = pseudo_random(64);
    let mut g2 = Graph::new();
    let source = g2.add_tensor_fp32(vec![64]);
    let produced_w = g2.add_tensor_fp32(vec![64]);
    let input = g2.add_tensor_fp32(vec![1, 2, 4, 4]);
    g2.mark_input(input);
    let out = g2.add_tensor_fp32(vec![1, 3, 2, 2]);
    let mut attrs = AttrMap::new();
    attrs.insert("strides".into(), Attr::Ints(vec![1, 1]));
    attrs.insert("padding".into(), Attr::Ints(vec![0, 0]));
    attrs.insert("dilation".into(), Attr::Ints(vec![1, 1]));
    let producer = g2.add_node(OpType::Relu, AttrMap::new());
    g2.node_mut(producer).add_input(source);
    g2.node_mut(producer).add_output(produced_w);
    let conv = g2.add_node(OpType::Conv2D, attrs);
    g2.node_mut(conv).add_input(input);
    g2.node_mut(conv).add_input(produced_w);
    g2.node_mut(conv).add_output(out);
    g2.mark_output(out);
    g2.tensor_mut(produced_w)
        .data_fp32_mut()
        .unwrap()
        .copy_from_slice(w2.data_fp32().unwrap());

    let mut pass2 = PruningPass::new(0.5);
    pass2.run(&mut g2).unwrap();
    assert!(
        pass2.layer_sparsity().is_empty(),
        "produced weights must be skipped"
    );
}
