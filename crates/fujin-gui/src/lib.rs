//! Fujin desktop GUI — logic layer (Fase 3 of PLAN.md).
//!
//! `FujinApp` owns every operation of the GUI (load a model, inspect the
//! graph node by node, run inference on a backend, apply the optimization
//! pass pipeline, benchmark and report PePR) as pure Rust. No windowing or
//! egui types live here, so the whole surface is testable without opening a
//! window; `src/main.rs` is a thin eframe adapter over `FujinApp`.

use anyhow::{anyhow, Result};
pub mod i18n;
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
use fujin_core::preprocess::{decode_image_to_mnist_file, MNIST_PIXELS};
use fujin_core::types::{Attr, DataType, Shape};
use fujin_gpu::GpuBackend;
pub use i18n::{FixedString, Lang, UiStrings};
use serde::Serialize;
use std::path::{Path, PathBuf};

/// How many output values are kept for the UI preview (kept small on purpose:
/// a 256x256x2 tensor is 128 K floats, which is far beyond what a label can
/// sensibly render).
const PREVIEW_MAX: usize = 512;
/// Outputs smaller than this may be dumped in full when the user asks for it.
const FULL_DUMP_MAX: usize = 100_000;

/// Execution backend selection. Passes themselves always transform and
/// validate on the CPU backend (quantized/winograd graphs are CPU-only, see
/// PLAN.md decisions); the GPU is only used for running a pristine FP32
/// graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    Cpu,
    Gpu,
}

/// Where the current working graph came from. `fresh_graph()` rebuilds a
/// pristine copy from the source, so passes always start from an untouched
/// graph without needing a `Graph: Clone` (the core IR deliberately owns
/// everything and does not implement `Clone`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelSource {
    None,
    Onnx(String),
    Unet2d,
}

/// Quantization pass mode (mirrors `fujin-cli optimize --passes quantize[:mode]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantMode {
    /// Quantize constant weights to INT8, keep activations FP32 (v1).
    WeightsOnly,
    /// Insert runtime Q/DQ markers around quantized ops (v2, needs the
    /// int8_kernel pass to collapse them before the graph is executable).
    Dynamic,
}

/// High-level model summary for the UI sidebar.
#[derive(Debug, Clone)]
pub struct GraphSummary {
    pub nodes: usize,
    pub tensors: usize,
    pub inputs: Vec<Shape>,
    pub outputs: Vec<Shape>,
}

/// A tensor as seen from a node (shape/dtype/bytes, plus provenance).
#[derive(Debug, Clone)]
pub struct TensorRef {
    pub id: usize,
    pub shape: Shape,
    pub numel: i64,
    pub dtype: String,
    pub bytes: i64,
    pub scale: Option<f32>,
    pub producer: Option<usize>,
    pub is_graph_input: bool,
    pub is_graph_output: bool,
}

/// Everything the UI needs to describe one node.
#[derive(Debug, Clone)]
pub struct NodeDetail {
    pub id: usize,
    pub op: String,
    pub name: String,
    pub attrs: Vec<(String, String)>,
    pub inputs: Vec<TensorRef>,
    pub outputs: Vec<TensorRef>,
    pub weights: Vec<TensorRef>,
}

/// One graph output after a run: top-5 scores (like the CLI prints), a capped
/// preview, and an optional full dump for small tensors.
#[derive(Debug, Clone)]
pub struct OutputView {
    pub shape: Shape,
    pub top5: Vec<(usize, f32)>,
    pub preview: Vec<f32>,
    pub preview_total: usize,
    pub full: Option<Vec<f32>>,
}

/// Result of one inference run.
#[derive(Debug, Clone)]
pub struct RunResult {
    pub backend: String,
    pub outputs: Vec<OutputView>,
    pub elapsed_ms: f64,
}

/// Result of an image prediction (`FujinApp::predict_from_image`): the argmax
/// digit, the top-5 scores and the preprocessed 28x28 buffer (as seen by the
/// model, after any inversion and normalization) for the UI preview.
#[derive(Debug, Clone)]
pub struct PredictResult {
    pub digit: usize,
    pub top5: Vec<(usize, f32)>,
    pub preprocessed: Vec<f32>,
    pub source_path: PathBuf,
    pub invert: bool,
}

/// Per-pass tolerance validation record (mirrors the CLI `PassReport`).
#[derive(Debug, Clone, Serialize)]
pub struct PassReport {
    pub label: String,
    pub delta: f64,
    pub tolerance: f64,
    pub passed: bool,
}

/// Result of the windowless full-flow smoke driver (`FujinApp::run_all_tests`).
#[derive(Debug, Clone)]
pub struct SmokeReport {
    pub fixture: PathBuf,
    pub nodes: usize,
    pub tensors: usize,
    pub baseline_top5: Vec<(usize, f32)>,
    pub optimized_top5: Vec<(usize, f32)>,
    pub per_pass: Vec<PassReport>,
    pub baseline_latency_ms: f64,
    pub optimized_latency_ms: f64,
    pub speedup: f64,
    pub baseline_pepr: f64,
    pub optimized_pepr: f64,
}

/// The GUI application state and operations. Pure Rust: no egui types, no
/// window handles; `main.rs` adapts it to eframe.
pub struct FujinApp {
    pub lang: Lang,
    // Model
    pub source: ModelSource,
    pub last_error: Option<String>,
    pub last_action: String,

    // Run
    pub fill_value: f32,
    /// Optional input shape override, e.g. "1,1,28,28" (empty = keep model shape).
    pub shape_override: String,
    pub backend: BackendKind,
    pub run_result: Option<RunResult>,
    pub dump_full: bool,

    // Predict
    /// Invert colors before inference (dark ink on light paper -> white-on-black).
    pub invert: bool,
    pub predict_result: Option<PredictResult>,

    // Optimize
    pub use_prune: bool,
    pub prune_ratio: f64,
    pub prune_tolerance: f64,
    pub use_fuse: bool,
    pub use_quantize: bool,
    pub quant_mode: QuantMode,
    pub use_int8_kernel: bool,
    pub use_winograd: bool,
    pub pass_results: Vec<PassReport>,
    pub passes_applied: bool,
    pub optimized_delta: Option<f64>,

    // Benchmark
    pub warmup: u32,
    pub runs: u32,
    pub tdp_watts: f64,
    pub baseline_bench: Option<BenchResult>,
    pub optimized_bench: Option<BenchResult>,
    pub report_path: String,
    pub report_status: Option<String>,

    // Private state
    graph: Option<Graph>,
    gpu_backend: Option<GpuBackend>,
    gpu_probe: Option<bool>,
    baseline_output: Option<Vec<f32>>,
    prune_layer_sparsity: Vec<(usize, f64)>,
    pass_labels: Vec<String>,
}

impl Default for FujinApp {
    fn default() -> Self {
        FujinApp {
            lang: Lang::En,
            source: ModelSource::None,
            last_error: None,
            last_action: UiStrings::new(Lang::En)
                .fixed(FixedString::NoModel)
                .to_string(),
            fill_value: 0.0,
            shape_override: String::new(),
            backend: BackendKind::Cpu,
            run_result: None,
            dump_full: false,
            invert: true,
            predict_result: None,
            use_prune: true,
            prune_ratio: 0.5,
            prune_tolerance: 0.1,
            use_fuse: true,
            use_quantize: true,
            quant_mode: QuantMode::WeightsOnly,
            use_int8_kernel: false,
            use_winograd: false,
            pass_results: Vec::new(),
            passes_applied: false,
            optimized_delta: None,
            warmup: 1,
            runs: 20,
            tdp_watts: 65.0,
            baseline_bench: None,
            optimized_bench: None,
            report_path: "results/gui-report.json".to_string(),
            report_status: None,
            graph: None,
            gpu_backend: None,
            gpu_probe: None,
            baseline_output: None,
            prune_layer_sparsity: Vec::new(),
            pass_labels: Vec::new(),
        }
    }
}

impl FujinApp {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_lang(&mut self, lang: Lang) {
        self.lang = lang;
    }

    pub fn strings(&self) -> UiStrings {
        UiStrings::new(self.lang)
    }

    // ------------------------------------------------------------------
    // Loading
    // ------------------------------------------------------------------

    /// Load an ONNX model. On failure the previous model stays loaded and
    /// `last_error` is set with a clear message.
    pub fn load_onnx(&mut self, path: &str) -> Result<()> {
        let graph = fujin_onnx::load(path).map_err(|e| {
            let detail = format!("{e:#}");
            let message = self.strings().load_failed(&detail);
            self.last_error = Some(message.clone());
            anyhow!("{message}: {path}")
        })?;
        self.install_graph(graph, ModelSource::Onnx(path.to_string()))?;
        self.last_action = self.strings().loaded_onnx(path);
        Ok(())
    }

    /// Load the built-in UNet2D demo graph (`build_unet2d_default`).
    pub fn load_unet2d(&mut self) -> Result<()> {
        let graph = fujin_core::unet2d::build_unet2d_default();
        self.install_graph(graph, ModelSource::Unet2d)?;
        self.last_action = self.strings().loaded_unet().to_string();
        Ok(())
    }

    fn install_graph(&mut self, graph: Graph, source: ModelSource) -> Result<()> {
        if !graph.validate() {
            let msg = self.strings().graph_validation_failed();
            self.last_error = Some(msg.to_string());
            return Err(anyhow!("{msg}"));
        }
        self.reset_model_state();
        self.graph = Some(graph);
        self.source = source;
        self.last_error = None;
        Ok(())
    }

    /// Drop all derived state when the model changes. Keeps user preferences
    /// (fill value, pass flags, benchmark config) intact.
    fn reset_model_state(&mut self) {
        self.graph = None;
        self.run_result = None;
        self.predict_result = None;
        self.pass_results.clear();
        self.pass_labels.clear();
        self.passes_applied = false;
        self.optimized_delta = None;
        self.baseline_bench = None;
        self.optimized_bench = None;
        self.baseline_output = None;
        self.prune_layer_sparsity.clear();
        self.gpu_backend = None;
        self.report_status = None;
    }

    /// A pristine copy of the loaded model, rebuilt from the source (the
    /// graph IR is not `Clone`; reloading is both safe and simple).
    fn fresh_graph(&self) -> Result<Graph> {
        let graph = match &self.source {
            ModelSource::Onnx(path) => fujin_onnx::load(path).map_err(|e| {
                anyhow!("{}", self.strings().reload_failed(path, &format!("{e:#}")))
            })?,
            ModelSource::Unet2d => fujin_core::unet2d::build_unet2d_default(),
            ModelSource::None => return Err(anyhow!("{}", self.strings().no_model())),
        };
        if !graph.validate() {
            return Err(anyhow!(
                "{}",
                self.strings().reloaded_graph_validation_failed()
            ));
        }
        Ok(graph)
    }

    // ------------------------------------------------------------------
    // Inspection
    // ------------------------------------------------------------------

    pub fn has_model(&self) -> bool {
        self.graph.is_some()
    }

    pub fn graph_summary(&self) -> Option<GraphSummary> {
        let graph = self.graph.as_ref()?;
        Some(GraphSummary {
            nodes: graph.nodes().len(),
            tensors: graph.tensors().len(),
            inputs: graph
                .inputs()
                .iter()
                .map(|t| graph.tensor(*t).shape().clone())
                .collect(),
            outputs: graph
                .outputs()
                .iter()
                .map(|t| graph.tensor(*t).shape().clone())
                .collect(),
        })
    }

    /// Node ids in topological execution order (empty when no model is loaded).
    pub fn node_ids(&self) -> Vec<usize> {
        match &self.graph {
            Some(g) => g.topological_sort(),
            None => Vec::new(),
        }
    }

    /// Full description of one node for the UI (op, name, attrs, tensor refs).
    pub fn node_detail(&self, id: usize) -> Option<NodeDetail> {
        let graph = self.graph.as_ref()?;
        let node = graph.node(id);
        let refs = |ids: &[usize]| {
            ids.iter()
                .map(|t| {
                    let tensor = graph.tensor(*t);
                    TensorRef {
                        id: *t,
                        shape: tensor.shape().clone(),
                        numel: tensor.numel(),
                        dtype: dtype_name(tensor.dtype()).to_string(),
                        bytes: tensor.bytes(),
                        scale: tensor.scale(),
                        producer: graph.producer_of(*t),
                        is_graph_input: graph.inputs().contains(t),
                        is_graph_output: graph.outputs().contains(t),
                    }
                })
                .collect::<Vec<_>>()
        };
        let mut attrs = node.attrs().iter().collect::<Vec<_>>();
        attrs.sort_by(|a, b| a.0.cmp(b.0));
        Some(NodeDetail {
            id: node.id(),
            op: node.op_type().name().to_string(),
            name: node.name().to_string(),
            attrs: attrs
                .into_iter()
                .map(|(k, v)| (k.clone(), format_attr(v)))
                .collect(),
            inputs: refs(node.inputs()),
            outputs: refs(node.outputs()),
            weights: refs(node.weights()),
        })
    }

    /// True when a GPU adapter is available. Probed once and cached; safe to
    /// call on machines without one (returns false, never panics).
    pub fn gpu_available(&mut self) -> bool {
        *self
            .gpu_probe
            .get_or_insert_with(|| GpuBackend::new().is_ok())
    }

    // ------------------------------------------------------------------
    // Run
    // ------------------------------------------------------------------

    /// Fill inputs, run the working graph on the selected backend and record
    /// top-5 + preview per output.
    pub fn run_inference(&mut self) -> Result<()> {
        let Some(mut graph) = self.graph.take() else {
            return Err(self.fail(self.strings().no_model()));
        };
        let outcome = self.run_inference_impl(&mut graph);
        self.graph = Some(graph);
        match outcome {
            Ok(run) => {
                self.run_result = Some(run);
                self.last_error = None;
                self.last_action = self.strings().inference_finished().to_string();
                Ok(())
            }
            Err(e) => {
                self.last_error = Some(format!("{e:#}"));
                Err(e)
            }
        }
    }

    fn run_inference_impl(&mut self, graph: &mut Graph) -> Result<RunResult> {
        let override_shape = match self.shape_override.trim() {
            "" => None,
            s => Some(
                parse_shape(s)
                    .map_err(|e| anyhow!("{}", self.strings().invalid_shape(&e.to_string())))?,
            ),
        };
        if let Some(shape) = &override_shape {
            // A reshape can change tensor sizes; cached GPU buffers keyed by
            // tensor id are no longer guaranteed to fit.
            self.gpu_backend = None;
            for t in graph.inputs().to_vec() {
                graph.tensor_mut(t).reshape(shape.clone());
            }
        }
        fill_inputs(graph, self.fill_value);

        match self.backend {
            BackendKind::Cpu => {
                let mut backend = CpuBackend::new();
                run_graph(graph, &mut backend)
                    .map_err(|e| anyhow!("{}", self.strings().execution_failed(&format!("{e:#}"))))
            }
            BackendKind::Gpu => {
                if self.passes_applied {
                    return Err(anyhow!("{}", self.strings().optimized_cpu_only()));
                }
                if self.gpu_backend.is_none() {
                    self.gpu_backend = Some(GpuBackend::new().map_err(|e| {
                        anyhow!("{}", self.strings().gpu_unavailable(&format!("{e:#}")))
                    })?);
                }
                run_graph(graph, self.gpu_backend.as_mut().unwrap())
                    .map_err(|e| anyhow!("{}", self.strings().execution_failed(&format!("{e:#}"))))
            }
        }
    }

    // ------------------------------------------------------------------
    // Predict
    // ------------------------------------------------------------------

    /// Predict the digit in an image: decode -> preprocess to the MNIST
    /// convention (28x28 grayscale in [0,1]) -> feed the first graph input ->
    /// run on the selected backend -> argmax + top-5. The previous model stays
    /// loaded on failure and `last_error` is set.
    pub fn predict_from_image(&mut self, path: &Path) -> Result<PredictResult> {
        let Some(mut graph) = self.graph.take() else {
            return Err(self.fail(self.strings().no_model()));
        };
        let outcome = self.predict_from_image_impl(&mut graph, path);
        self.graph = Some(graph);
        match outcome {
            Ok(result) => {
                self.predict_result = Some(result.clone());
                self.last_error = None;
                self.last_action = self.strings().predicted(&result.source_path, result.digit);
                Ok(result)
            }
            Err(e) => {
                self.last_error = Some(format!("{e:#}"));
                Err(e)
            }
        }
    }

    fn predict_from_image_impl(&mut self, graph: &mut Graph, path: &Path) -> Result<PredictResult> {
        let preprocessed = decode_image_to_mnist_file(path, self.invert).map_err(|e| {
            anyhow!(
                "{}",
                self.strings()
                    .predict_failed(&path.display().to_string(), &format!("{e:#}"))
            )
        })?;
        debug_assert_eq!(preprocessed.len(), MNIST_PIXELS);

        let shape = Shape::from(vec![1, 1, 28, 28]);
        for input in graph.inputs().to_vec() {
            let tensor = graph.tensor_mut(input);
            tensor.reshape(shape.clone());
            let buf = tensor
                .data_fp32_mut()
                .ok_or_else(|| anyhow!("{}", self.strings().input_not_fp32()))?;
            buf.copy_from_slice(&preprocessed);
        }

        let run = match self.backend {
            BackendKind::Cpu => {
                let mut backend = CpuBackend::new();
                run_graph(graph, &mut backend)?
            }
            BackendKind::Gpu => {
                if self.passes_applied {
                    return Err(anyhow!("{}", self.strings().optimized_cpu_only()));
                }
                if self.gpu_backend.is_none() {
                    self.gpu_backend = Some(GpuBackend::new().map_err(|e| {
                        anyhow!("{}", self.strings().gpu_unavailable(&format!("{e:#}")))
                    })?);
                }
                run_graph(graph, self.gpu_backend.as_mut().unwrap())?
            }
        };
        let out = run
            .outputs
            .first()
            .ok_or_else(|| anyhow!("{}", self.strings().graph_no_outputs()))?;
        let digit = out.top5.first().map(|(idx, _)| *idx).unwrap_or(0);
        Ok(PredictResult {
            digit,
            top5: out.top5.clone(),
            preprocessed,
            source_path: path.to_path_buf(),
            invert: self.invert,
        })
    }

    // ------------------------------------------------------------------
    // Optimize
    // ------------------------------------------------------------------

    /// Selected passes in the canonical pipeline order
    /// (prune -> fuse -> quantize -> int8_kernel -> winograd), matching the
    /// CLI semantics of `fujin-cli optimize --passes ...`.
    pub fn pass_specs(&self) -> Vec<PassSpec> {
        let mut specs = Vec::new();
        if self.use_prune {
            specs.push(PassSpec::Prune(self.prune_ratio.clamp(0.0, 1.0)));
        }
        if self.use_fuse {
            specs.push(PassSpec::Fuse);
        }
        if self.use_quantize {
            specs.push(PassSpec::Quantize(
                self.quant_mode == QuantMode::WeightsOnly,
            ));
        }
        if self.use_int8_kernel {
            specs.push(PassSpec::Int8Kernel);
        }
        if self.use_winograd {
            specs.push(PassSpec::Winograd);
        }
        specs
    }

    /// Human pipeline label, e.g. "prune:0.5, fuse, quantize:weights".
    pub fn pipeline_label(&self) -> String {
        self.pass_specs()
            .iter()
            .map(PassSpec::label)
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// Run the selected pass pipeline on a fresh copy of the model, validate
    /// numerical parity per pass (CLI tolerances) and install the result as
    /// the working graph. The working graph and benchmarks stay untouched on
    /// failure, so the user can adjust and retry.
    pub fn apply_passes(&mut self) -> Result<()> {
        if self.graph.is_none() {
            return Err(self.fail(self.strings().no_model()));
        }
        let specs = self.pass_specs();
        if specs.is_empty() {
            return Err(self.fail(self.strings().select_pass()));
        }
        let dynamic_quant = specs.iter().any(|s| matches!(s, PassSpec::Quantize(false)));
        let has_int8_kernel = specs.iter().any(|s| matches!(s, PassSpec::Int8Kernel));
        if dynamic_quant && !has_int8_kernel {
            return Err(self.fail(self.strings().dynamic_requires_kernel()));
        }

        // Start from a pristine copy and snapshot the baseline output.
        let mut graph = self
            .fresh_graph()
            .map_err(|e| self.fail(format!("{e:#}")))?;
        fill_inputs(&mut graph, self.fill_value);
        let baseline_output = run_graph_cpu(&mut graph)
            .map_err(|e| self.fail(self.strings().execution_failed(&format!("{e:#}"))))?;
        self.baseline_output = Some(baseline_output.clone());

        self.pass_results.clear();
        self.pass_labels = specs.iter().map(PassSpec::label).collect();
        self.prune_layer_sparsity.clear();

        let mut reference_output = baseline_output.clone();
        let mut int8_mode = false;
        let cpu_backend = CpuBackend::new();

        for spec in &specs {
            let label = spec.label();
            let mut pass: Box<dyn Pass + '_> = match spec {
                PassSpec::Prune(p) => Box::new(PruningPass::new(*p)),
                PassSpec::Fuse => Box::new(FusionPass {
                    backend: &cpu_backend,
                }),
                PassSpec::Quantize(weights_only) => Box::new(QuantizationPass {
                    weights_only: *weights_only,
                }),
                PassSpec::Int8Kernel => Box::new(Int8KernelPass),
                PassSpec::Winograd => Box::new(WinogradPass),
            };
            pass.run(&mut graph).map_err(|e| {
                let msg = self.strings().pass_failed(&label, &format!("{e:#}"));
                self.last_error = Some(msg.clone());
                anyhow!(msg)
            })?;
            if matches!(spec, PassSpec::Prune(_)) {
                if let Some(prune) = pass.as_any().and_then(|a| a.downcast_ref::<PruningPass>()) {
                    self.prune_layer_sparsity = prune.layer_sparsity().to_vec();
                }
            }
            drop(pass);

            // The dynamic-QDQ intermediate state is validated after the
            // int8_kernel collapse (same as the CLI).
            if matches!(spec, PassSpec::Quantize(false)) {
                continue;
            }

            let tolerance = match spec {
                PassSpec::Int8Kernel => 0.15,
                PassSpec::Prune(_) => self.prune_tolerance,
                PassSpec::Quantize(_) => 1e-2,
                _ => 1e-4,
            };
            let output = run_graph_cpu(&mut graph)
                .map_err(|e| self.fail(self.strings().execution_failed(&format!("{e:#}"))))?;
            let delta = max_delta(&reference_output, &output);
            let top5_ok =
                output.len() > 64 || topk_indices(&reference_output, 5) == topk_indices(&output, 5);
            let passed = if matches!(spec, PassSpec::Int8Kernel) {
                top5_ok && delta <= tolerance
            } else {
                delta <= tolerance
            };
            self.pass_results.push(PassReport {
                label: label.clone(),
                delta,
                tolerance,
                passed,
            });
            int8_mode |= matches!(spec, PassSpec::Int8Kernel);
            reference_output = output;
            if !passed {
                let msg = self.strings().tolerance_failed(&label, delta, tolerance);
                self.last_error = Some(msg.clone());
                return Err(anyhow!(msg));
            }
        }

        // Final end-to-end check against the pristine baseline.
        let final_output = run_graph_cpu(&mut graph)
            .map_err(|e| self.fail(self.strings().execution_failed(&format!("{e:#}"))))?;
        let final_delta = max_delta(&baseline_output, &final_output);
        if int8_mode {
            let top5_ok = final_output.len() > 64
                || topk_indices(&baseline_output, 5) == topk_indices(&final_output, 5);
            if !top5_ok {
                return Err(self.fail(self.strings().final_top5()));
            }
            if final_delta > 0.15 {
                return Err(self.fail(self.strings().final_tolerance(final_delta, "int8")));
            }
        } else if final_delta > 1e-2 {
            return Err(self.fail(self.strings().final_tolerance(final_delta, "QDQ")));
        }

        self.graph = Some(graph);
        self.passes_applied = true;
        self.optimized_delta = Some(final_delta);
        self.gpu_backend = None;
        self.run_result = None;
        self.optimized_bench = None;
        self.last_error = None;
        self.last_action = self
            .strings()
            .applied(specs.len(), &self.pipeline_label(), final_delta);
        Ok(())
    }

    // ------------------------------------------------------------------
    // Benchmark
    // ------------------------------------------------------------------

    /// Benchmark the pristine model on the CPU backend.
    pub fn benchmark_baseline(&mut self) -> Result<()> {
        let mut graph = self
            .fresh_graph()
            .map_err(|e| self.fail(format!("{e:#}")))?;
        fill_inputs(&mut graph, self.fill_value);
        let mut backend = CpuBackend::new();
        let result = Benchmark::new(self.warmup, self.runs, self.tdp_watts)
            .run(&mut graph, &mut backend, "baseline", None)
            .map_err(|e| self.fail(self.strings().benchmark_failed(&format!("{e:#}"))))?;
        self.baseline_bench = Some(result);
        self.last_action = self.strings().finished(false).to_string();
        self.last_error = None;
        Ok(())
    }

    /// Benchmark the optimized working graph on the CPU backend, with the
    /// measured accuracy delta against the baseline as the PePR accuracy term.
    pub fn benchmark_optimized(&mut self) -> Result<()> {
        if !self.passes_applied {
            return Err(self.fail(self.strings().simple(
                "apply passes before benchmarking the optimized graph",
                "aplique os passes antes de medir o grafo otimizado",
            )));
        }
        let Some(mut graph) = self.graph.take() else {
            return Err(self.fail(self.strings().no_model()));
        };
        fill_inputs(&mut graph, self.fill_value);
        let mut backend = CpuBackend::new();
        let result = Benchmark::new(self.warmup, self.runs, self.tdp_watts).run(
            &mut graph,
            &mut backend,
            "optimized",
            self.optimized_delta,
        );
        self.graph = Some(graph);
        match result {
            Ok(r) => {
                self.optimized_bench = Some(r);
                self.last_action = self.strings().finished(true).to_string();
                self.last_error = None;
                Ok(())
            }
            Err(e) => Err(self.fail(self.strings().benchmark_failed(&format!("{e:#}")))),
        }
    }

    /// Speedup of the optimized graph over the baseline (None until both
    /// benchmarks ran).
    pub fn speedup(&self) -> Option<f64> {
        match (&self.baseline_bench, &self.optimized_bench) {
            (Some(b), Some(o)) if o.latency_ms > 0.0 => Some(b.latency_ms / o.latency_ms),
            _ => None,
        }
    }

    /// Write the JSON benchmark report (same shape as `fujin-cli optimize
    /// --report json`, reusing fujin-core's serde types).
    pub fn save_report(&mut self, path: &str) -> Result<()> {
        let Some(baseline) = &self.baseline_bench else {
            return Err(self.fail(self.strings().benchmark_baseline_required()));
        };
        let Some(optimized) = &self.optimized_bench else {
            return Err(self.fail(self.strings().benchmark_optimized_required()));
        };
        let report = OptimizeReport {
            model: self.model_label(),
            backend: "cpu".to_string(),
            passes: self.pass_labels.clone(),
            baseline: baseline.clone(),
            optimized: optimized.clone(),
            speedup: baseline.latency_ms / optimized.latency_ms,
            per_pass: self.pass_results.clone(),
            layer_sparsity: self.layer_sparsity_json(),
        };
        let json = serde_json::to_string_pretty(&report)
            .map_err(|e| self.fail(self.strings().report_serialize_failed(&e.to_string())))?;
        if let Some(parent) = std::path::Path::new(path).parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| self.fail(self.strings().report_dir_failed(&e.to_string())))?;
        }
        std::fs::write(path, json)
            .map_err(|e| self.fail(self.strings().report_write_failed(&e.to_string())))?;
        self.report_status = Some(self.strings().report_written(path));
        self.last_action = self.strings().report_saved(path);
        Ok(())
    }

    fn model_label(&self) -> String {
        match &self.source {
            ModelSource::Onnx(p) => p.clone(),
            ModelSource::Unet2d => "unet2d (built-in)".to_string(),
            ModelSource::None => "?".to_string(),
        }
    }

    fn layer_sparsity_json(&self) -> Vec<serde_json::Value> {
        self.prune_layer_sparsity
            .iter()
            .map(|(node, sparsity)| serde_json::json!({ "node": node, "sparsity": sparsity }))
            .collect()
    }

    // ------------------------------------------------------------------
    // Windowless smoke driver
    // ------------------------------------------------------------------

    /// Full windowless flow used by the lib-level GUI tests: load the mnist
    /// fixture (walking up to the repo root), run inference on CPU, apply the
    /// CLI default pipeline (prune:0.5, fuse, quantize weights-only), and
    /// benchmark baseline vs optimized. Fails with a message on the first
    /// broken invariant.
    pub fn run_all_tests(&mut self) -> Result<SmokeReport> {
        let fixture = mnist_fixture()?;
        self.load_onnx(&fixture.to_string_lossy())?;
        let summary = self
            .graph_summary()
            .ok_or_else(|| anyhow!("{}", self.strings().no_graph()))?;
        let nodes = summary.nodes;
        let tensors = summary.tensors;

        // 1. Inference on CPU.
        self.backend = BackendKind::Cpu;
        self.fill_value = 0.0;
        self.run_inference()?;
        let run = self
            .run_result
            .clone()
            .ok_or_else(|| anyhow!("{}", self.strings().no_run_result(false)))?;
        let baseline_top5 = run.outputs[0].top5.clone();
        for (i, out) in run.outputs.iter().enumerate() {
            if out.preview.iter().any(|v| !v.is_finite()) {
                return Err(anyhow!("{}", self.strings().output_nonfinite(i)));
            }
            if out.top5.iter().any(|(idx, _)| *idx >= out.preview_total) {
                return Err(anyhow!("{}", self.strings().top5_out_of_range(i)));
            }
        }

        // 2. Default CLI pipeline.
        self.use_prune = true;
        self.prune_ratio = 0.5;
        self.use_fuse = true;
        self.use_quantize = true;
        self.quant_mode = QuantMode::WeightsOnly;
        self.use_int8_kernel = false;
        self.use_winograd = false;
        self.apply_passes()?;
        if !self.passes_applied || self.pass_results.iter().any(|r| !r.passed) {
            return Err(anyhow!("{}", self.strings().pipeline_failed()));
        }
        let per_pass = self.pass_results.clone();
        self.run_inference()?;
        let optimized_run = self
            .run_result
            .clone()
            .ok_or_else(|| anyhow!("{}", self.strings().no_run_result(true)))?;
        let optimized_top5 = optimized_run.outputs[0].top5.clone();

        // 3. Benchmarks (small sample: tests must stay fast in debug builds).
        self.warmup = 1;
        self.runs = 3;
        self.tdp_watts = 65.0;
        self.benchmark_baseline()?;
        self.benchmark_optimized()?;
        let baseline = self.baseline_bench.clone().ok_or_else(|| {
            anyhow!(
                "{}",
                self.strings()
                    .simple("no baseline bench", "nenhum benchmark baseline")
            )
        })?;
        let optimized = self.optimized_bench.clone().ok_or_else(|| {
            anyhow!(
                "{}",
                self.strings()
                    .simple("no optimized bench", "nenhum benchmark otimizado")
            )
        })?;
        if baseline.latency_ms <= 0.0 || optimized.latency_ms <= 0.0 {
            return Err(anyhow!("{}", self.strings().non_positive("latency")));
        }
        if baseline.pepr <= 0.0 || optimized.pepr <= 0.0 {
            return Err(anyhow!("{}", self.strings().non_positive("PePR")));
        }

        Ok(SmokeReport {
            fixture,
            nodes,
            tensors,
            baseline_top5,
            optimized_top5,
            per_pass,
            baseline_latency_ms: baseline.latency_ms,
            optimized_latency_ms: optimized.latency_ms,
            speedup: baseline.latency_ms / optimized.latency_ms,
            baseline_pepr: baseline.pepr,
            optimized_pepr: optimized.pepr,
        })
    }

    // ------------------------------------------------------------------
    // Internals
    // ------------------------------------------------------------------

    fn fail(&mut self, msg: impl Into<String>) -> anyhow::Error {
        let msg = msg.into();
        self.last_error = Some(msg.clone());
        anyhow!(msg)
    }
}

/// Pass pipeline specification (CLI-compatible labels and tolerances).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PassSpec {
    Prune(f64),
    Fuse,
    Quantize(bool),
    Int8Kernel,
    Winograd,
}

impl PassSpec {
    pub fn label(&self) -> String {
        match self {
            PassSpec::Prune(p) => format!("prune:{p}"),
            PassSpec::Fuse => "fuse".to_string(),
            PassSpec::Quantize(true) => "quantize:weights".to_string(),
            PassSpec::Quantize(false) => "quantize:dynamic".to_string(),
            PassSpec::Int8Kernel => "int8_kernel".to_string(),
            PassSpec::Winograd => "winograd".to_string(),
        }
    }
}

/// JSON report, shaped like the CLI's `OptimizeReport`.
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

// ----------------------------------------------------------------------
// Helpers
// ----------------------------------------------------------------------

/// Locate `tests/models/mnist-8.onnx` by walking up from the CWD (test CWD is
/// the crate dir; fixtures live at the repo root).
pub fn mnist_fixture() -> Result<PathBuf> {
    let mut dir = std::env::current_dir()?;
    loop {
        let candidate = dir.join("tests").join("models").join("mnist-8.onnx");
        if candidate.exists() {
            return Ok(candidate);
        }
        if !dir.pop() {
            return Err(anyhow!("could not locate tests/models/mnist-8.onnx"));
        }
    }
}

/// "[1,1,28,28]" (same separator style as the CLI).
pub fn format_shape(shape: &[i64]) -> String {
    let inner = shape
        .iter()
        .map(i64::to_string)
        .collect::<Vec<_>>()
        .join(",");
    format!("[{inner}]")
}

/// Parse "1,1,28,28" or "1x1x28x28" (CLI-compatible). Empty string is an error
/// here; callers that treat empty as "no override" check `trim().is_empty()`
/// first.
pub fn parse_shape(s: &str) -> Result<Shape> {
    let mut shape = Shape::new();
    let mut current = String::new();
    for c in s.trim().chars() {
        if c == ',' || c == 'x' {
            if current.is_empty() {
                return Err(anyhow!("empty dimension"));
            }
            shape.push(current.parse()?);
            current.clear();
        } else {
            current.push(c);
        }
    }
    if current.is_empty() {
        return Err(anyhow!("empty dimension"));
    }
    shape.push(current.parse()?);
    if shape.is_empty() {
        return Err(anyhow!("empty shape"));
    }
    Ok(shape)
}

/// Top-k (value, index) pairs, sorted by value descending (like the CLI).
pub fn topk_scores(data: &[f32], k: usize) -> Vec<(usize, f32)> {
    let mut scored: Vec<(f32, usize)> = data
        .iter()
        .copied()
        .enumerate()
        .map(|(i, v)| (v, i))
        .collect();
    scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    scored.into_iter().take(k).map(|(v, i)| (i, v)).collect()
}

/// Top-k indices by value descending (ties broken by index, like the CLI).
pub fn topk_indices(data: &[f32], k: usize) -> Vec<usize> {
    let mut scored: Vec<(f32, usize)> = data
        .iter()
        .copied()
        .enumerate()
        .map(|(i, v)| (v, i))
        .collect();
    scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    scored.into_iter().take(k).map(|(_, i)| i).collect()
}

/// Max per-element |Δ| between two equal-length slices.
pub fn max_delta(a: &[f32], b: &[f32]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (*x - *y).abs() as f64)
        .fold(0.0f64, f64::max)
}

/// 1560 -> "1.5 KB" (1024-based).
pub fn human_bytes(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KB", "MB", "GB", "TB"];
    let mut value = bytes as f64;
    let mut unit = 0;
    while value >= 1024.0 && unit < UNITS.len() - 1 {
        value /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{bytes} B")
    } else {
        format!("{value:.1} {}", UNITS[unit])
    }
}

/// "f32", "f16", "i8", "u8".
pub fn dtype_name(dtype: DataType) -> &'static str {
    match dtype {
        DataType::FP32 => "f32",
        DataType::FP16 => "f16",
        DataType::INT8 => "i8",
        DataType::UINT8 => "u8",
    }
}

/// Human-readable node attribute value.
pub fn format_attr(attr: &Attr) -> String {
    match attr {
        Attr::Int(v) => v.to_string(),
        Attr::Float(v) => {
            let s = format!("{v:.6}");
            let trimmed = s.trim_end_matches('0').trim_end_matches('.');
            if trimmed.is_empty() {
                "0".to_string()
            } else {
                trimmed.to_string()
            }
        }
        Attr::Bool(v) => v.to_string(),
        Attr::Str(v) => format!("{v:?}"),
        Attr::Ints(v) => format_shape(v),
    }
}

fn fill_inputs(graph: &mut Graph, value: f32) {
    let inputs = graph.inputs().to_vec();
    for input in inputs {
        graph.tensor_mut(input).fill(value);
    }
}

/// Run the graph on the CPU backend and return the first output tensor.
fn run_graph_cpu(graph: &mut Graph) -> Result<Vec<f32>> {
    let mut exec = Executor::new(graph, CpuBackend::new());
    exec.prepare()?;
    exec.run()?;
    let out = graph
        .outputs()
        .first()
        .copied()
        .ok_or_else(|| anyhow!("graph has no outputs"))?;
    graph
        .tensor(out)
        .data_fp32()
        .map(<[f32]>::to_vec)
        .ok_or_else(|| anyhow!("output tensor is not FP32"))
}

/// Execute the working graph on a backend and collect output views.
fn run_graph<B: Backend>(graph: &mut Graph, backend: &mut B) -> Result<RunResult> {
    let mut exec = Executor::new(graph, &mut *backend);
    exec.prepare()?;
    let start = std::time::Instant::now();
    exec.run()?;
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;

    let mut outputs = Vec::new();
    for &out in graph.outputs() {
        let tensor = graph.tensor(out);
        let data = tensor
            .data_fp32()
            .ok_or_else(|| anyhow!("output tensor {out} is not FP32"))?;
        outputs.push(OutputView {
            shape: tensor.shape().clone(),
            top5: topk_scores(data, 5),
            preview: data.iter().take(PREVIEW_MAX).copied().collect(),
            preview_total: data.len(),
            full: (data.len() <= FULL_DUMP_MAX).then(|| data.to_vec()),
        });
    }
    Ok(RunResult {
        backend: backend.name().to_string(),
        outputs,
        elapsed_ms,
    })
}
