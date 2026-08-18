//! Image-to-digit prediction (`fujin-cli predict`).
//!
//! Decodes an image, preprocesses it into the MNIST input convention
//! (`fujin_core::preprocess`), feeds the pixels into the first graph input,
//! runs the model on the chosen backend and reports the argmax digit plus a
//! top-k list.

use anyhow::{anyhow, Result};
use fujin_core::graph::Graph;
use fujin_core::preprocess::{decode_image_to_mnist_file, MNIST_PIXELS};
use fujin_core::types::Shape;

use crate::{run_graph_cpu, run_graph_gpu, BackendKind};

const INPUT_SHAPE: [i64; 4] = [1, 1, 28, 28];

/// Run `predict` and print the predicted digit plus a top-k list.
pub fn predict_model(
    model: &str,
    image: &str,
    backend_kind: BackendKind,
    invert: bool,
    top_k: usize,
) -> Result<i32> {
    let mut g: Graph = fujin_onnx::load(model)?;
    if !g.validate() {
        return Err(anyhow!("Graph validation failed"));
    }

    let pixels = decode_image_to_mnist_file(image, invert)
        .map_err(|e| anyhow!("preprocessing {image} failed: {e:#}"))?;
    debug_assert_eq!(pixels.len(), MNIST_PIXELS);

    let shape = Shape::from(INPUT_SHAPE.to_vec());
    for input in g.inputs().to_vec() {
        let tensor = g.tensor_mut(input);
        tensor.reshape(shape.clone());
        let buf = tensor
            .data_fp32_mut()
            .ok_or_else(|| anyhow!("input tensor is not FP32"))?;
        buf.copy_from_slice(&pixels);
    }

    let output = match backend_kind {
        BackendKind::Cpu => run_graph_cpu(&mut g)?,
        BackendKind::Gpu => run_graph_gpu(&mut g)?,
    };

    let mut scored: Vec<(usize, f32)> = output.iter().copied().enumerate().collect();
    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    let digit = scored
        .first()
        .map(|(idx, _)| *idx)
        .ok_or_else(|| anyhow!("model produced no output values"))?;

    println!("Predicted digit: {digit}");
    print!("  top-{top_k}: ");
    for (k, (idx, val)) in scored.iter().take(top_k).enumerate() {
        if k > 0 {
            print!(", ");
        }
        print!("{idx}:{val}");
    }
    println!();
    Ok(0)
}
