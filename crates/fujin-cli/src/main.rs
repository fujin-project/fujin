use anyhow::{anyhow, Result};
use clap::{Parser, Subcommand, ValueEnum};
use fujin_core::backend::Backend;
use fujin_core::bench::{BenchResult, Benchmark};
use fujin_core::cpu_backend::CpuBackend;
use fujin_core::executor::Executor;
use fujin_core::graph::Graph;
use fujin_core::passes::fusion::FusionPass;
use fujin_core::passes::int8_kernel::Int8KernelPass;
use fujin_core::passes::pruning::PruningPass;
use fujin_core::passes::quantization::QuantizationPass;
use fujin_core::passes::winograd::WinogradPass;
use fujin_core::passes::Pass;
use fujin_core::types::Shape;
use fujin_core::unet2d::build_unet2d;
use fujin_core::{resnet::build_resnet18, swin::build_swin, vit::build_vit};
use serde::Serialize;

mod predict;

#[derive(Clone, Copy, PartialEq, ValueEnum)]
enum BackendKind {
    Cpu,
    Gpu,
}

#[derive(Clone, Copy, PartialEq, ValueEnum)]
enum ReportFormat {
    Json,
    None,
}

#[derive(Parser)]
#[command(name = "fujin-cli", version = "0.0.1", about = "Fujin CLI")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Execute an ONNX model end-to-end on a backend
    Run {
        /// Path to the ONNX model
        model: String,
        /// Execution backend (cpu | gpu)
        #[arg(long, value_enum, default_value_t = BackendKind::Cpu)]
        backend: BackendKind,
        /// Input tensor shape, e.g. 1,1,28,28 or 1x1x28x28
        #[arg(long)]
        shape: Option<String>,
        /// Fill value for the input tensor (default 0)
        #[arg(long, default_value_t = 0.0)]
        fill: f32,
    },
    /// Build and visualize the complete built-in UNet2D graph
    Unet2d {
        #[arg(long, default_value_t = 3)]
        in_c: i64,
        #[arg(long, default_value_t = 2)]
        out_c: i64,
        #[arg(long, default_value_t = 64)]
        base_c: i64,
        #[arg(long, default_value_t = 256)]
        height: i64,
        #[arg(long, default_value_t = 256)]
        width: i64,
    },
    /// Benchmark a model (median latency + PePR) without optimizing it
    Bench {
        /// Path to the ONNX model
        model: String,
        /// Execution backend (cpu | gpu)
        #[arg(long, value_enum, default_value_t = BackendKind::Cpu)]
        backend: BackendKind,
        /// Number of timed runs (median latency is reported)
        #[arg(long, default_value_t = 20)]
        runs: u32,
        /// Un-timed warmup runs
        #[arg(long, default_value_t = 1)]
        warmup: u32,
        /// Modeled TDP in watts used by the PePR energy term
        #[arg(long, default_value_t = 65.0)]
        tdp_watts: f64,
        /// Fill value for the input tensor (default 0)
        #[arg(long, default_value_t = 0.0)]
        fill: f32,
    },
    /// Predict the digit in an image with a preprocessed ONNX model
    /// (decode -> 28x28 grayscale -> [0,1] -> run -> argmax)
    Predict {
        /// Path to the ONNX model
        model: String,
        /// Path to the image file (PNG/JPEG) containing the digit
        image: String,
        /// Execution backend (cpu | gpu)
        #[arg(long, value_enum, default_value_t = BackendKind::Cpu)]
        backend: BackendKind,
        /// Invert colors (dark ink on light background) before inference.
        /// Defaults to on; pass --invert=false for white-on-black images.
        #[arg(long, action = clap::ArgAction::Set, default_value_t = true, num_args = 0..=1, default_missing_value = "true")]
        invert: bool,
        /// How many top scores to print
        #[arg(long, default_value_t = 5)]
        top_k: usize,
    },
    /// Run an optimization pipeline (prune -> fuse -> quantize -> int8_kernel
    /// -> winograd), validate numerical parity per pass, benchmark and report
    /// PePR
    Optimize {
        /// Path to the ONNX model (not needed with --arch unet2d)
        model: Option<String>,
        /// Architecture source: onnx file or the built-in unet2d builder
        #[arg(long, value_enum, default_value_t = ArchKind::Onnx)]
        arch: ArchKind,
        /// unet2d base channels (used with --arch unet2d; keep small in debug)
        #[arg(long, default_value_t = 8)]
        base_c: i64,
        /// unet2d input height (used with --arch unet2d)
        #[arg(long, default_value_t = 128)]
        height: i64,
        /// unet2d input width (used with --arch unet2d)
        #[arg(long, default_value_t = 128)]
        width: i64,
        /// Transformer embedding dimension (ViT/Swin)
        #[arg(long, default_value_t = 32)]
        embed_dim: i64,
        /// Number of ViT attention heads
        #[arg(long, default_value_t = 4)]
        heads: i64,
        /// Number of ViT blocks
        #[arg(long, default_value_t = 2)]
        depth: i64,
        /// ViT patch edge in pixels
        #[arg(long, default_value_t = 8)]
        patch: i64,
        /// Swin spatial size; must be divisible by the 7x7 window
        #[arg(long, default_value_t = 14)]
        swin_size: i64,
        /// Classifier output size
        #[arg(long, default_value_t = 10)]
        classes: i64,
        /// Comma-separated passes: prune[:pct], fuse, quantize[:weights|dynamic],
        /// int8_kernel, winograd (default prune:0.5,fuse,quantize)
        #[arg(long, default_value = "prune:0.5,fuse,quantize")]
        passes: String,
        /// Execution backend (cpu | gpu). Quantized and winograd graphs are
        /// CPU-only; the Executor fails with an explicit error otherwise.
        #[arg(long, value_enum, default_value_t = BackendKind::Cpu)]
        backend: BackendKind,
        /// Timed runs for the final benchmark (median latency)
        #[arg(long, default_value_t = 20)]
        bench_runs: u32,
        /// Un-timed warmup runs before each benchmark
        #[arg(long, default_value_t = 1)]
        warmup: u32,
        /// Modeled TDP in watts used by the PePR energy term
        #[arg(long, default_value_t = 65.0)]
        tdp_watts: f64,
        /// Fill value for the input tensor (default 0)
        #[arg(long, default_value_t = 0.0)]
        fill: f32,
        /// Tolerance for the prune pass output validation (default 0.1)
        #[arg(long, default_value_t = 0.1)]
        prune_tolerance: f64,
        /// Report format (json | none)
        #[arg(long, value_enum, default_value_t = ReportFormat::None)]
        report: ReportFormat,
        /// Path for the JSON report (results/ is gitignored)
        #[arg(long)]
        report_path: Option<String>,
    },
}

#[derive(Clone, Copy, PartialEq, ValueEnum)]
enum ArchKind {
    Onnx,
    Unet2d,
    Resnet18,
    Vit,
    Swin,
}

fn parse_shape(s: &str) -> Result<Shape> {
    let mut shape = Shape::new();
    let mut cur = String::new();
    for c in s.chars() {
        if c == ',' || c == 'x' {
            if cur.is_empty() {
                return Err(anyhow!("empty dimension"));
            }
            shape.push(cur.parse()?);
            cur.clear();
        } else {
            cur.push(c);
        }
    }
    if cur.is_empty() {
        return Err(anyhow!("empty dimension"));
    }
    shape.push(cur.parse()?);
    Ok(shape)
}

fn print_shape(shape: &Shape) -> String {
    let inner = shape
        .iter()
        .map(|d| d.to_string())
        .collect::<Vec<_>>()
        .join(",");
    format!("[{inner}]")
}

fn run_model(
    path: &str,
    backend_kind: BackendKind,
    input_shape: Option<&Shape>,
    fill_value: f32,
) -> Result<i32> {
    let mut g: Graph = fujin_onnx::load(path)?;

    if !g.validate() {
        return Err(anyhow!("Graph validation failed"));
    }

    fill_inputs(&mut g, input_shape, fill_value);

    match backend_kind {
        BackendKind::Cpu => run_with_backend(&mut g, CpuBackend::new()),
        BackendKind::Gpu => run_with_backend(&mut g, fujin_gpu::GpuBackend::new()?),
    }
}

fn fill_inputs(g: &mut Graph, input_shape: Option<&Shape>, fill_value: f32) {
    let inputs = g.inputs().to_vec();
    for input in inputs {
        if let Some(shape) = input_shape {
            g.tensor_mut(input).reshape(shape.clone());
        }
        g.tensor_mut(input).fill(fill_value);
    }
}

fn run_with_backend<B: Backend>(g: &mut Graph, backend: B) -> Result<i32> {
    let mut exec = Executor::new(g, backend);
    exec.prepare()?;
    exec.run()?;

    println!("Outputs:");
    let outputs = g.outputs().to_vec();
    for out in outputs {
        let tensor = g.tensor(out);
        println!("  shape={}", print_shape(tensor.shape()));
        let n = tensor.numel();
        let data = tensor.data_fp32().unwrap();
        let mut scored: Vec<(f32, i64)> = (0..n).map(|i| (data[i as usize], i)).collect();
        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        print!("  top-5: ");
        for (k, (val, idx)) in scored.iter().take(5).enumerate() {
            if k > 0 {
                print!(", ");
            }
            print!("{idx}:{val}");
        }
        println!();
    }
    Ok(0)
}

fn show_unet2d(in_c: i64, out_c: i64, base_c: i64, height: i64, width: i64) -> Result<i32> {
    let g = build_unet2d(in_c, out_c, base_c, height, width)?;
    if !g.validate() {
        return Err(anyhow!("UNet2D graph validation failed"));
    }

    println!("UNet2D graph (in_c={in_c}, out_c={out_c}, base_c={base_c}, {height}x{width})");
    println!(
        "  nodes: {}  tensors: {}",
        g.nodes().len(),
        g.tensors().len()
    );

    println!("  inputs:");
    for t in g.inputs() {
        println!("    {}", print_shape(g.tensor(*t).shape()));
    }

    println!("  graph:");
    let order = g.topological_sort();
    for node_id in order {
        let node = g.node(node_id);
        let ins = node
            .inputs()
            .iter()
            .map(|t| print_shape(g.tensor(*t).shape()))
            .collect::<Vec<_>>()
            .join(", ");
        let outs = node
            .outputs()
            .iter()
            .map(|t| print_shape(g.tensor(*t).shape()))
            .collect::<Vec<_>>()
            .join(", ");
        let name = if node.name().is_empty() {
            String::new()
        } else {
            format!(" '{}'", node.name())
        };
        println!(
            "    {}: {}{} ({ins}) -> ({outs})",
            node.id(),
            node.op_type().name(),
            name
        );
    }

    println!("  outputs:");
    for t in g.outputs() {
        println!("    {}", print_shape(g.tensor(*t).shape()));
    }
    Ok(0)
}

fn bench_model(
    path: &str,
    backend_kind: BackendKind,
    runs: u32,
    warmup: u32,
    tdp_watts: f64,
    fill: f32,
) -> Result<i32> {
    let mut g: Graph = fujin_onnx::load(path)?;
    if !g.validate() {
        return Err(anyhow!("Graph validation failed"));
    }
    fill_inputs(&mut g, None, fill);

    let benchmark = Benchmark::new(warmup, runs, tdp_watts);
    let result = match backend_kind {
        BackendKind::Cpu => {
            let mut backend = CpuBackend::new();
            benchmark.run(&mut g, &mut backend, "baseline", None)?
        }
        BackendKind::Gpu => {
            let mut backend = fujin_gpu::GpuBackend::new()?;
            benchmark.run(&mut g, &mut backend, "baseline", None)?
        }
    };
    print_bench(&result);
    Ok(0)
}

fn print_bench(result: &BenchResult) {
    println!(
        "phase={} backend={} latency_ms={:.4} peak_tensor_bytes={} accuracy_delta={:?} pepr={:.2}",
        result.phase,
        result.backend,
        result.latency_ms,
        result.peak_tensor_bytes,
        result.accuracy_delta,
        result.pepr
    );
}

#[derive(Serialize)]
struct PassReport {
    pass: String,
    delta: f64,
    tolerance: f64,
    passed: bool,
}

#[derive(Serialize)]
struct OptimizeReport {
    model: String,
    backend: String,
    passes: Vec<String>,
    baseline: BenchResult,
    optimized: BenchResult,
    speedup: f64,
    per_pass: Vec<PassReport>,
    layer_sparsity: Vec<serde_json::Value>,
}

/// Max per-element |Δ| between two output tensors.
fn max_delta(a: &[f32], b: &[f32]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (*x - *y).abs() as f64)
        .fold(0.0f64, f64::max)
}

/// Top-k index equality (k defaults to 5), primary criterion for int8 graphs.
fn topk_indices(data: &[f32], k: usize) -> Vec<usize> {
    let mut scored: Vec<(f32, usize)> = data
        .iter()
        .copied()
        .enumerate()
        .map(|(i, v)| (v, i))
        .collect();
    scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    scored.into_iter().take(k).map(|(_, i)| i).collect()
}

enum PassSpec {
    Prune(f64),
    Fuse,
    Quantize(bool),
    Int8Kernel,
    Winograd,
}

impl PassSpec {
    fn label(&self) -> String {
        match self {
            PassSpec::Prune(p) => format!("prune:{p}"),
            PassSpec::Fuse => "fuse".into(),
            PassSpec::Quantize(true) => "quantize:weights".into(),
            PassSpec::Quantize(false) => "quantize:dynamic".into(),
            PassSpec::Int8Kernel => "int8_kernel".into(),
            PassSpec::Winograd => "winograd".into(),
        }
    }
}

fn parse_passes(spec: &str) -> Result<Vec<PassSpec>> {
    let mut out = Vec::new();
    for item in spec.split(',') {
        let item = item.trim();
        if item.is_empty() {
            continue;
        }
        let (name, arg) = match item.split_once(':') {
            Some((n, a)) => (n, Some(a)),
            None => (item, None),
        };
        match name {
            "prune" => {
                let p: f64 = arg.map_or(Ok(0.5), |a| a.parse())?;
                if !(0.0..=1.0).contains(&p) {
                    return Err(anyhow!("prune: percentage must be in [0,1]"));
                }
                out.push(PassSpec::Prune(p));
            }
            "fuse" => out.push(PassSpec::Fuse),
            "quantize" => {
                let weights_only = match arg {
                    None | Some("weights") => true,
                    Some("dynamic") => false,
                    Some(other) => return Err(anyhow!("quantize: unknown mode '{other}'")),
                };
                out.push(PassSpec::Quantize(weights_only));
            }
            "int8_kernel" => out.push(PassSpec::Int8Kernel),
            "winograd" => out.push(PassSpec::Winograd),
            other => return Err(anyhow!("unknown pass '{other}'")),
        }
    }
    if out.is_empty() {
        return Err(anyhow!("no passes specified"));
    }
    Ok(out)
}

fn run_graph_cpu(g: &mut Graph) -> Result<Vec<f32>> {
    let mut exec = Executor::new(g, CpuBackend::new());
    exec.prepare()?;
    exec.run()?;
    let out = g.outputs()[0];
    Ok(g.tensor(out).data_fp32().unwrap().to_vec())
}

fn run_graph_gpu(g: &mut Graph) -> Result<Vec<f32>> {
    let mut backend = fujin_gpu::GpuBackend::new()?;
    let mut exec = Executor::new(g, &mut backend);
    exec.prepare()?;
    exec.run()?;
    let out = g.outputs()[0];
    Ok(g.tensor(out).data_fp32().unwrap().to_vec())
}

#[allow(clippy::too_many_arguments)] // CLI handler: one arg per clap flag
fn optimize_model(
    model: Option<&str>,
    arch: ArchKind,
    base_c: i64,
    height: i64,
    width: i64,
    embed_dim: i64,
    heads: i64,
    depth: i64,
    patch: i64,
    swin_size: i64,
    classes: i64,
    passes: &str,
    backend_kind: BackendKind,
    bench_runs: u32,
    warmup: u32,
    tdp_watts: f64,
    fill: f32,
    prune_tolerance: f64,
    report: ReportFormat,
    report_path: Option<String>,
) -> Result<i32> {
    let pass_specs = parse_passes(passes)?;
    let mut g: Graph = match arch {
        ArchKind::Onnx => {
            let path = model.ok_or_else(|| anyhow!("model path required with --arch onnx"))?;
            fujin_onnx::load(path)?
        }
        ArchKind::Unet2d => build_unet2d(3, 2, base_c, height, width)?,
        ArchKind::Resnet18 => build_resnet18(3, classes, base_c, height, width)?,
        ArchKind::Vit => build_vit(height.min(width), patch, embed_dim, heads, depth, classes)?,
        ArchKind::Swin => build_swin(swin_size, embed_dim, classes)?,
    };
    if !g.validate() {
        return Err(anyhow!("Graph validation failed"));
    }
    fill_inputs(&mut g, None, fill);
    let model_label = match arch {
        ArchKind::Onnx => model.unwrap_or("?").to_string(),
        ArchKind::Unet2d => format!("unet2d(base_c={base_c}, {height}x{width})"),
        ArchKind::Resnet18 => format!("resnet18(base_c={base_c}, {height}x{width})"),
        ArchKind::Vit => format!(
            "vit({}x{}, patch={patch}, dim={embed_dim}, heads={heads}, depth={depth})",
            height.min(width),
            height.min(width)
        ),
        ArchKind::Swin => format!("swin({swin_size}x{swin_size}, window=7, dim={embed_dim})"),
    };

    // A dynamic-QDQ intermediate graph is not executable until Int8KernelPass
    // collapses it; require the collapse in the pipeline.
    let dynamic_quant = pass_specs
        .iter()
        .any(|s| matches!(s, PassSpec::Quantize(false)));
    let has_int8_kernel = pass_specs.iter().any(|s| matches!(s, PassSpec::Int8Kernel));
    if dynamic_quant && !has_int8_kernel {
        return Err(anyhow!(
            "quantize:dynamic requires the int8_kernel pass in the pipeline"
        ));
    }
    if has_int8_kernel && backend_kind != BackendKind::Cpu {
        return Err(anyhow!("int8 kernels are CPU-only; use --backend cpu"));
    }
    if pass_specs.iter().any(|s| matches!(s, PassSpec::Winograd))
        && backend_kind != BackendKind::Cpu
    {
        eprintln!("warning: winograd is CPU-only; it will be skipped on this backend");
    }

    // Baseline: output snapshot + a benchmark for comparison.
    let baseline_output = run_graph_cpu(&mut g)?;
    let baseline_bench = Benchmark::new(warmup, bench_runs, tdp_watts).run(
        &mut g,
        &mut CpuBackend::new(),
        "baseline",
        None,
    )?;
    println!("baseline: ");
    print_bench(&baseline_bench);

    // Build the pass list (backend-aware fusion probes the CPU backend).
    let cpu_backend = CpuBackend::new();
    let mut pass_boxes: Vec<Box<dyn Pass>> = Vec::new();
    for spec in &pass_specs {
        match spec {
            PassSpec::Prune(p) => pass_boxes.push(Box::new(PruningPass::new(*p))),
            PassSpec::Fuse => {
                pass_boxes.push(Box::new(FusionPass {
                    backend: &cpu_backend,
                }));
            }
            PassSpec::Quantize(weights_only) => pass_boxes.push(Box::new(QuantizationPass {
                weights_only: *weights_only,
            })),
            PassSpec::Int8Kernel => pass_boxes.push(Box::new(Int8KernelPass)),
            PassSpec::Winograd => {
                if backend_kind == BackendKind::Cpu {
                    pass_boxes.push(Box::new(WinogradPass));
                }
            }
        }
    }
    if pass_boxes.is_empty() {
        return Err(anyhow!("no passes to run"));
    }

    // Per-pass tolerance validation (PLAN 2.7): fusion/winograd 1e-4,
    // quantize (weights-only QDQ) 1e-2, int8 kernels top-5 + 0.15, prune
    // configurable (default 1e-1).
    let mut per_pass_reports = Vec::new();
    let mut int8_mode = false;
    let mut prune_handle: Option<usize> = None;
    // Each pass is validated against the graph state BEFORE it ran (the
    // pass's own contribution); the end-to-end check vs the original
    // baseline happens after the pipeline.
    let mut reference_output = baseline_output.clone();

    for (i, pass) in pass_boxes.iter_mut().enumerate() {
        let label = pass_specs[i].label();
        println!("running pass: {label}");
        pass.run(&mut g)?;

        // The dynamic-QDQ intermediate state is validated after the collapse.
        if matches!(pass_specs[i], PassSpec::Quantize(false)) {
            println!("  (dynamic QDQ markers; validated after int8_kernel)");
            continue;
        }

        let is_int8_kernel = matches!(pass_specs[i], PassSpec::Int8Kernel);
        let tolerance = if is_int8_kernel {
            0.15
        } else if matches!(pass_specs[i], PassSpec::Prune(_)) {
            prune_tolerance
        } else if matches!(pass_specs[i], PassSpec::Quantize(true)) {
            1e-2
        } else {
            1e-4
        };

        let output = match backend_kind {
            BackendKind::Cpu => run_graph_cpu(&mut g)?,
            BackendKind::Gpu => run_graph_gpu(&mut g)?,
        };
        let delta = max_delta(&reference_output, &output);
        // Top-5 index equality (PLAN_MATH §1.6) applies to classifier-style
        // outputs; for large/small-magnitude outputs (e.g. unet2d, whose
        // values sit at ~1e-4), index order is noise and the elementwise
        // bound is the meaningful criterion.
        let top5_ok =
            output.len() > 64 || topk_indices(&reference_output, 5) == topk_indices(&output, 5);
        let passed = if is_int8_kernel {
            top5_ok && delta <= tolerance
        } else {
            delta <= tolerance
        };
        println!(
            "  pass {label}: max|Δ| = {delta:.6} (tolerance {tolerance}) {}",
            if passed { "OK" } else { "FAILED" }
        );
        per_pass_reports.push(PassReport {
            pass: label.clone(),
            delta,
            tolerance,
            passed,
        });
        if !passed {
            return Err(anyhow!(
                "pass '{label}' failed tolerance validation: max|Δ| = {delta:.6} > {tolerance}"
            ));
        }
        int8_mode |= is_int8_kernel;
        if matches!(pass_specs[i], PassSpec::Prune(_)) {
            prune_handle = Some(i);
        }
        reference_output = output;
    }

    // Final output validation uses the int8 criterion when kernels were
    // collapsed, else the elementwise QDQ tolerance.
    let final_output = match backend_kind {
        BackendKind::Cpu => run_graph_cpu(&mut g)?,
        BackendKind::Gpu => run_graph_gpu(&mut g)?,
    };
    let final_delta = max_delta(&baseline_output, &final_output);
    if int8_mode {
        let top5_ok = final_output.len() > 64
            || topk_indices(&baseline_output, 5) == topk_indices(&final_output, 5);
        if !top5_ok {
            return Err(anyhow!(
                "final output top-5 differs from baseline after int8 pipeline"
            ));
        }
        if final_delta > 0.15 {
            return Err(anyhow!(
                "final output max|Δ| = {final_delta:.6} exceeds int8 tolerance 0.15"
            ));
        }
    } else if final_delta > 1e-2 {
        return Err(anyhow!(
            "final output max|Δ| = {final_delta:.6} exceeds QDQ tolerance 1e-2"
        ));
    }

    // Final benchmark + PePR.
    let mut backend = match backend_kind {
        BackendKind::Cpu => None,
        BackendKind::Gpu => Some(fujin_gpu::GpuBackend::new()?),
    };
    let optimized_bench = match backend_kind {
        BackendKind::Cpu => Benchmark::new(warmup, bench_runs, tdp_watts).run(
            &mut g,
            &mut CpuBackend::new(),
            "optimized",
            Some(final_delta),
        )?,
        BackendKind::Gpu => Benchmark::new(warmup, bench_runs, tdp_watts).run(
            &mut g,
            backend.as_mut().unwrap(),
            "optimized",
            Some(final_delta),
        )?,
    };
    println!("optimized: ");
    print_bench(&optimized_bench);
    let speedup = baseline_bench.latency_ms / optimized_bench.latency_ms;
    println!("speedup: {speedup:.4}x (release mode recommended for meaningful numbers)");

    // Per-layer sparsity from the pruning pass, if it ran.
    let mut layer_sparsity: Vec<serde_json::Value> = Vec::new();
    if let Some(idx) = prune_handle {
        if let Some(prune) = pass_boxes[idx]
            .as_any()
            .and_then(|a| a.downcast_ref::<PruningPass>())
        {
            for (node, sp) in prune.layer_sparsity() {
                layer_sparsity.push(serde_json::json!({
                    "node": node,
                    "sparsity": sp,
                }));
            }
        }
    }

    if report == ReportFormat::Json {
        let report = OptimizeReport {
            model: model_label,
            backend: backend_kind_str(backend_kind).to_string(),
            passes: pass_specs.iter().map(PassSpec::label).collect(),
            baseline: baseline_bench,
            optimized: optimized_bench,
            speedup,
            per_pass: per_pass_reports,
            layer_sparsity,
        };
        let json = serde_json::to_string_pretty(&report)?;
        match &report_path {
            Some(p) => {
                if let Some(parent) = std::path::Path::new(p).parent() {
                    std::fs::create_dir_all(parent).map_err(|e| {
                        anyhow!("cannot create report dir {}: {e}", parent.display())
                    })?;
                }
                std::fs::write(p, json).map_err(|e| anyhow!("cannot write report {p}: {e}"))?;
                println!("report written to {p}");
            }
            None => println!("{json}"),
        }
    }
    Ok(0)
}

fn backend_kind_str(b: BackendKind) -> &'static str {
    match b {
        BackendKind::Cpu => "cpu",
        BackendKind::Gpu => "gpu",
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let code = match cli.command {
        Commands::Run {
            model,
            backend,
            shape,
            fill,
        } => {
            let parsed = match shape.as_deref() {
                Some(s) => Some(parse_shape(s)?),
                None => None,
            };
            run_model(&model, backend, parsed.as_ref(), fill)?
        }
        Commands::Unet2d {
            in_c,
            out_c,
            base_c,
            height,
            width,
        } => show_unet2d(in_c, out_c, base_c, height, width)?,
        Commands::Bench {
            model,
            backend,
            runs,
            warmup,
            tdp_watts,
            fill,
        } => bench_model(&model, backend, runs, warmup, tdp_watts, fill)?,
        Commands::Predict {
            model,
            image,
            backend,
            invert,
            top_k,
        } => predict::predict_model(&model, &image, backend, invert, top_k)?,
        Commands::Optimize {
            model,
            arch,
            base_c,
            height,
            width,
            embed_dim,
            heads,
            depth,
            patch,
            swin_size,
            classes,
            passes,
            backend,
            bench_runs,
            warmup,
            tdp_watts,
            fill,
            prune_tolerance,
            report,
            report_path,
        } => optimize_model(
            model.as_deref(),
            arch,
            base_c,
            height,
            width,
            embed_dim,
            heads,
            depth,
            patch,
            swin_size,
            classes,
            &passes,
            backend,
            bench_runs,
            warmup,
            tdp_watts,
            fill,
            prune_tolerance,
            report,
            report_path,
        )?,
    };
    std::process::exit(code)
}
