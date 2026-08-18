//! Window-independent translations for the Fujin GUI.

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Lang {
    #[default]
    En,
    Pt,
}

impl Lang {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::En => "en",
            Self::Pt => "pt",
        }
    }
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(value: &str) -> Self {
        match value.trim().to_ascii_lowercase().as_str() {
            "pt" | "pt-br" => Self::Pt,
            _ => Self::En,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FixedString {
    NoModel,
    Loaded,
    Error,
    Nodes,
    Tensors,
    Graph,
    Inputs,
    Outputs,
    Weights,
    Inspect,
    Run,
    Optimize,
    Benchmark,
    Inference,
    Backend,
    FillValue,
    InputShape,
    RunInference,
    OptimizationPasses,
    Prune,
    Ratio,
    Tolerance,
    Fuse,
    Quantize,
    WeightsOnly,
    Dynamic,
    Int8Kernels,
    Winograd,
    ApplyPasses,
    PerPassValidation,
    Pass,
    MaxDelta,
    Result,
    Failed,
    Warmup,
    Runs,
    Phase,
    Latency,
    PeakTensors,
    AccuracyDelta,
    ReportPath,
    SaveJsonReport,
    Baseline,
    Optimized,
    LoadedLabel,
    LoadOnnx,
    LoadUnet,
    SelectNode,
    LoadFirst,
    Attributes,
    Dtype,
    Size,
    Origin,
    GraphInput,
    GraphOutput,
    Weight,
    ProducedBy,
    NoAdapter,
    CpuOnly,
    ErrorLabel,
    OptimizedActive,
    Speedup,
    Top5,
    Shape,
    ShowFull,
    First,
    FullSkipped,
    PipelineOrder,
    NeedsPasses,
    BenchmarkBaseline,
    BenchmarkOptimized,
    ExecutionOrder,
    Optional,
    FuseDescription,
    Tdp,
    Int8Weight,
    Predict,
    ImagePath,
    Browse,
    Invert,
    InvertHint,
    PredictedDigit,
}

#[derive(Debug, Clone, Copy)]
pub struct UiStrings {
    lang: Lang,
}

impl UiStrings {
    pub const fn new(lang: Lang) -> Self {
        Self { lang }
    }

    pub fn fixed(self, key: FixedString) -> &'static str {
        use FixedString::*;
        match (self.lang, key) {
            (Lang::En, NoModel) => "No model loaded",
            (Lang::Pt, NoModel) => "Nenhum modelo carregado",
            (Lang::En, Loaded) => "loaded:",
            (Lang::Pt, Loaded) => "carregado:",
            (Lang::En, Error) => "error:",
            (Lang::Pt, Error) => "erro:",
            (Lang::En, Nodes) => "nodes",
            (Lang::Pt, Nodes) => "nós",
            (Lang::En, Tensors) => "tensors",
            (Lang::Pt, Tensors) => "tensores",
            (Lang::En, Graph) => "Graph",
            (Lang::Pt, Graph) => "Grafo",
            (Lang::En, Inputs) => "inputs",
            (Lang::Pt, Inputs) => "entradas",
            (Lang::En, Outputs) => "outputs",
            (Lang::Pt, Outputs) => "saídas",
            (Lang::En, Weights) => "weights",
            (Lang::Pt, Weights) => "pesos",
            (Lang::En, Inspect) => "Inspect",
            (Lang::Pt, Inspect) => "Inspecionar",
            (Lang::En, Run) => "Run",
            (Lang::Pt, Run) => "Executar",
            (Lang::En, Optimize) => "Optimize",
            (Lang::Pt, Optimize) => "Otimizar",
            (Lang::En, Benchmark) => "Benchmark",
            (Lang::Pt, Benchmark) => "Benchmark",
            (Lang::En, Inference) => "Inference",
            (Lang::Pt, Inference) => "Inferência",
            (Lang::En, Backend) => "Backend",
            (Lang::Pt, Backend) => "Backend",
            (Lang::En, FillValue) => "Fill value:",
            (Lang::Pt, FillValue) => "Valor de preenchimento:",
            (Lang::En, InputShape) => "Input shape:",
            (Lang::Pt, InputShape) => "Shape de entrada:",
            (Lang::En, RunInference) => "Run inference",
            (Lang::Pt, RunInference) => "Executar inferência",
            (Lang::En, OptimizationPasses) => "Optimization passes",
            (Lang::Pt, OptimizationPasses) => "Passes de otimização",
            (Lang::En, Prune) => "Prune",
            (Lang::Pt, Prune) => "Poda",
            (Lang::En, Ratio) => "ratio",
            (Lang::Pt, Ratio) => "razão",
            (Lang::En, Tolerance) => "tolerance",
            (Lang::Pt, Tolerance) => "tolerância",
            (Lang::En, Fuse) => "Fuse",
            (Lang::Pt, Fuse) => "Fusão",
            (Lang::En, Quantize) => "Quantize",
            (Lang::Pt, Quantize) => "Quantização",
            (Lang::En, WeightsOnly) => "weights only",
            (Lang::Pt, WeightsOnly) => "somente pesos",
            (Lang::En, Dynamic) => "dynamic",
            (Lang::Pt, Dynamic) => "dinâmico",
            (Lang::En, Int8Kernels) => "Int8 kernels (collapses Q/DQ markers; CPU only)",
            (Lang::Pt, Int8Kernels) => "Kernels Int8 (remove marcadores Q/DQ; somente CPU)",
            (Lang::En, Winograd) => "Winograd F(2,3) (CPU only)",
            (Lang::Pt, Winograd) => "Winograd F(2,3) (somente CPU)",
            (Lang::En, ApplyPasses) => "Apply passes",
            (Lang::Pt, ApplyPasses) => "Aplicar passes",
            (Lang::En, PerPassValidation) => "Per-pass validation",
            (Lang::Pt, PerPassValidation) => "Validação por pass",
            (Lang::En, Pass) => "pass",
            (Lang::Pt, Pass) => "pass",
            (Lang::En, MaxDelta) => "max |Δ|",
            (Lang::Pt, MaxDelta) => "max |Δ|",
            (Lang::En, Result) => "result",
            (Lang::Pt, Result) => "resultado",
            (Lang::En, Failed) => "FAILED",
            (Lang::Pt, Failed) => "FALHOU",
            (Lang::En, Warmup) => "Warmup:",
            (Lang::Pt, Warmup) => "Aquecimento:",
            (Lang::En, Runs) => "Runs:",
            (Lang::Pt, Runs) => "Execuções:",
            (Lang::En, Phase) => "phase",
            (Lang::Pt, Phase) => "fase",
            (Lang::En, Latency) => "latency (ms)",
            (Lang::Pt, Latency) => "latência (ms)",
            (Lang::En, PeakTensors) => "peak tensors",
            (Lang::Pt, PeakTensors) => "pico de memória",
            (Lang::En, AccuracyDelta) => "accuracy Δ",
            (Lang::Pt, AccuracyDelta) => "Δ de acurácia",
            (Lang::En, ReportPath) => "Report path:",
            (Lang::Pt, ReportPath) => "Caminho do relatório:",
            (Lang::En, SaveJsonReport) => "Save JSON report",
            (Lang::Pt, SaveJsonReport) => "Salvar relatório JSON",
            (Lang::En, Baseline) => "Benchmark baseline",
            (Lang::Pt, Baseline) => "Benchmark baseline",
            (Lang::En, Optimized) => "Benchmark optimized",
            (Lang::Pt, Optimized) => "Benchmark optimized",
            (Lang::En, LoadedLabel) => "loaded:",
            (Lang::Pt, LoadedLabel) => "carregado:",
            (Lang::En, LoadOnnx) => "Load ONNX",
            (Lang::Pt, LoadOnnx) => "Carregar ONNX",
            (Lang::En, LoadUnet) => "Load UNet2D",
            (Lang::Pt, LoadUnet) => "Carregar UNet2D",
            (Lang::En, SelectNode) => "Select a node in the Graph panel to inspect it.",
            (Lang::Pt, SelectNode) => "Selecione um nó no painel Grafo para inspecioná-lo.",
            (Lang::En, LoadFirst) => "Load a model first.",
            (Lang::Pt, LoadFirst) => "Carregue um modelo primeiro.",
            (Lang::En, Attributes) => "attributes:",
            (Lang::Pt, Attributes) => "atributos:",
            (Lang::En, Dtype) => "dtype",
            (Lang::Pt, Dtype) => "dtype",
            (Lang::En, Size) => "size",
            (Lang::Pt, Size) => "tamanho",
            (Lang::En, Origin) => "origin",
            (Lang::Pt, Origin) => "origem",
            (Lang::En, GraphInput) => "graph input",
            (Lang::Pt, GraphInput) => "entrada do grafo",
            (Lang::En, GraphOutput) => "graph output",
            (Lang::Pt, GraphOutput) => "saída do grafo",
            (Lang::En, Weight) => "weight",
            (Lang::Pt, Weight) => "peso",
            (Lang::En, ProducedBy) => "produced by node",
            (Lang::Pt, ProducedBy) => "produzido pelo nó",
            (Lang::En, NoAdapter) => "(no adapter detected)",
            (Lang::Pt, NoAdapter) => "(nenhum adaptador detectado)",
            (Lang::En, CpuOnly) => "optimized graphs run on CPU only",
            (Lang::Pt, CpuOnly) => "grafos otimizados rodam somente na CPU",
            (Lang::En, ErrorLabel) => "error:",
            (Lang::Pt, ErrorLabel) => "erro:",
            (Lang::En, OptimizedActive) => "optimized graph active",
            (Lang::Pt, OptimizedActive) => "grafo otimizado ativo",
            (Lang::En, Speedup) => "speedup",
            (Lang::Pt, Speedup) => "speedup",
            (Lang::En, Top5) => "top-5:",
            (Lang::Pt, Top5) => "top-5:",
            (Lang::En, Shape) => "shape",
            (Lang::Pt, Shape) => "shape",
            (Lang::En, ShowFull) => "Show full tensor",
            (Lang::Pt, ShowFull) => "Mostrar tensor completo",
            (Lang::En, First) => "First",
            (Lang::Pt, First) => "Primeiros",
            (Lang::En, FullSkipped) => "Full dump skipped",
            (Lang::Pt, FullSkipped) => "Dump completo ignorado",
            (Lang::En, PipelineOrder) => "Pipeline order",
            (Lang::Pt, PipelineOrder) => "Ordem do pipeline",
            (Lang::En, NeedsPasses) => "(needs passes applied)",
            (Lang::Pt, NeedsPasses) => "(requer passes aplicados)",
            (Lang::En, BenchmarkBaseline) => "Benchmark baseline",
            (Lang::Pt, BenchmarkBaseline) => "Benchmark baseline",
            (Lang::En, BenchmarkOptimized) => "Benchmark optimized",
            (Lang::Pt, BenchmarkOptimized) => "Benchmark optimized",
            (Lang::En, ExecutionOrder) => "in execution order",
            (Lang::Pt, ExecutionOrder) => "na ordem de execução",
            (Lang::En, Optional) => "optional",
            (Lang::Pt, Optional) => "opcional",
            (Lang::En, FuseDescription) => "Fuse (batch-norm fold + ConvReLU)",
            (Lang::Pt, FuseDescription) => "Fusão (absorção de batch-norm + ConvReLU)",
            (Lang::En, Tdp) => "TDP (W):",
            (Lang::Pt, Tdp) => "TDP (W):",
            (Lang::En, Int8Weight) => "int8 weight",
            (Lang::Pt, Int8Weight) => "peso int8",
            (Lang::En, Predict) => "Predict",
            (Lang::Pt, Predict) => "Prever",
            (Lang::En, ImagePath) => "Image:",
            (Lang::Pt, ImagePath) => "Imagem:",
            (Lang::En, Browse) => "Browse…",
            (Lang::Pt, Browse) => "Procurar…",
            (Lang::En, Invert) => "Invert colors (dark ink on light paper)",
            (Lang::Pt, Invert) => "Inverter cores (tinta escura em papel claro)",
            (Lang::En, InvertHint) => {
                "MNIST is white-on-black; photos/scans are usually the opposite."
            }
            (Lang::Pt, InvertHint) => {
                "O MNIST é branco sobre preto; fotos/escaneamentos costumam ser o oposto."
            }
            (Lang::En, PredictedDigit) => "Predicted digit:",
            (Lang::Pt, PredictedDigit) => "Dígito previsto:",
        }
    }

    pub fn all_fixed() -> &'static [FixedString] {
        use FixedString::*;
        &[
            NoModel,
            Loaded,
            Error,
            Nodes,
            Tensors,
            Graph,
            Inputs,
            Outputs,
            Weights,
            Inspect,
            Run,
            Optimize,
            Benchmark,
            Inference,
            Backend,
            FillValue,
            InputShape,
            RunInference,
            OptimizationPasses,
            Prune,
            Ratio,
            Tolerance,
            Fuse,
            Quantize,
            WeightsOnly,
            Dynamic,
            Int8Kernels,
            Winograd,
            ApplyPasses,
            PerPassValidation,
            Pass,
            MaxDelta,
            Result,
            Failed,
            Warmup,
            Runs,
            Phase,
            Latency,
            PeakTensors,
            AccuracyDelta,
            ReportPath,
            SaveJsonReport,
            Baseline,
            Optimized,
            LoadedLabel,
            LoadOnnx,
            LoadUnet,
            SelectNode,
            LoadFirst,
            Attributes,
            Dtype,
            Size,
            Origin,
            GraphInput,
            GraphOutput,
            Weight,
            ProducedBy,
            NoAdapter,
            CpuOnly,
            ErrorLabel,
            OptimizedActive,
            Speedup,
            Top5,
            Shape,
            ShowFull,
            First,
            FullSkipped,
            PipelineOrder,
            NeedsPasses,
            BenchmarkBaseline,
            BenchmarkOptimized,
            ExecutionOrder,
            Optional,
            FuseDescription,
            Tdp,
            Int8Weight,
            Predict,
            ImagePath,
            Browse,
            Invert,
            InvertHint,
            PredictedDigit,
        ]
    }

    pub fn no_path(self) -> &'static str {
        if self.lang == Lang::En {
            "Enter a model path"
        } else {
            "Informe o caminho de um modelo"
        }
    }
    pub fn no_model(self) -> &'static str {
        if self.lang == Lang::En {
            "no model loaded"
        } else {
            "nenhum modelo carregado"
        }
    }
    pub fn inference_finished(self) -> &'static str {
        if self.lang == Lang::En {
            "Inference finished"
        } else {
            "Inferência concluída"
        }
    }
    pub fn predicted(self, path: &std::path::Path, digit: usize) -> String {
        if self.lang == Lang::En {
            format!("Predicted digit {} from {}", digit, path.display())
        } else {
            format!("Dígito {} previsto a partir de {}", digit, path.display())
        }
    }
    pub fn predict_failed(self, path: &str, e: &str) -> String {
        if self.lang == Lang::En {
            format!("image prediction failed for {path}: {e}")
        } else {
            format!("a previsão da imagem falhou para {path}: {e}")
        }
    }
    pub fn input_not_fp32(self) -> &'static str {
        self.simple("input tensor is not FP32", "o tensor de entrada não é FP32")
    }
    pub fn invalid_shape(self, e: &str) -> String {
        if self.lang == Lang::En {
            format!("invalid input shape: {e}")
        } else {
            format!("shape de entrada inválido: {e}")
        }
    }
    pub fn gpu_unavailable(self, e: &str) -> String {
        if self.lang == Lang::En {
            format!("GPU unavailable: {e}")
        } else {
            format!("GPU indisponível: {e}")
        }
    }
    pub fn optimized_cpu_only(self) -> &'static str {
        self.fixed(FixedString::CpuOnly)
    }
    pub fn pass_failed(self, label: &str, e: &str) -> String {
        if self.lang == Lang::En {
            format!("pass '{label}' failed: {e}")
        } else {
            format!("pass '{label}' falhou: {e}")
        }
    }
    pub fn tolerance_failed(self, label: &str, delta: f64, tolerance: f64) -> String {
        if self.lang == Lang::En {
            format!("pass '{label}' failed tolerance validation: max|Δ| = {delta:.6} > {tolerance}")
        } else {
            format!("pass '{label}' falhou na validação da tolerância: max|Δ| = {delta:.6} > {tolerance}")
        }
    }
    pub fn final_top5(self) -> &'static str {
        if self.lang == Lang::En {
            "final output top-5 differs from the baseline after the int8 pipeline"
        } else {
            "top-5 da saída final difere do baseline após o pipeline int8"
        }
    }
    pub fn final_tolerance(self, delta: f64, tol: &str) -> String {
        if self.lang == Lang::En {
            format!("final output max|Δ| = {delta:.6} exceeds the {tol} tolerance")
        } else {
            format!("max|Δ| da saída final = {delta:.6} excede a tolerância {tol}")
        }
    }
    pub fn benchmark_failed(self, e: &str) -> String {
        if self.lang == Lang::En {
            format!("benchmark failed: {e}")
        } else {
            format!("benchmark falhou: {e}")
        }
    }
    pub fn finished(self, optimized: bool) -> &'static str {
        match (self.lang, optimized) {
            (Lang::En, false) => "Baseline benchmark finished",
            (Lang::En, true) => "Optimized benchmark finished",
            (Lang::Pt, false) => "Benchmark baseline concluído",
            (Lang::Pt, true) => "Benchmark otimizado concluído",
        }
    }
    pub fn report_written(self, path: &str) -> String {
        if self.lang == Lang::En {
            format!("Report written to {path}")
        } else {
            format!("Relatório gravado em {path}")
        }
    }
    pub fn report_saved(self, path: &str) -> String {
        if self.lang == Lang::En {
            format!("Saved JSON report to {path}")
        } else {
            format!("Relatório JSON salvo em {path}")
        }
    }
    pub fn loaded_onnx(self, path: &str) -> String {
        if self.lang == Lang::En {
            format!("Loaded ONNX model: {path}")
        } else {
            format!("Modelo ONNX carregado: {path}")
        }
    }
    pub fn loaded_unet(self) -> &'static str {
        if self.lang == Lang::En {
            "Loaded built-in UNet2D (3->2 channels, base 64, 256x256)"
        } else {
            "UNet2D integrado carregado (3->2 canais, base 64, 256x256)"
        }
    }
    pub fn load_failed(self, e: &str) -> String {
        if self.lang == Lang::En {
            format!("load failed: {e}")
        } else {
            format!("falha ao carregar: {e}")
        }
    }
    pub fn dependency(self, prefix: &str, e: &str) -> String {
        format!("{prefix}: {e}")
    }
    pub fn simple(self, en: &'static str, pt: &'static str) -> &'static str {
        if self.lang == Lang::En {
            en
        } else {
            pt
        }
    }

    pub fn graph_validation_failed(self) -> &'static str {
        self.simple(
            "graph validation failed (cycle detected)",
            "falha na validação do grafo (ciclo detectado)",
        )
    }
    pub fn reload_failed(self, path: &str, e: &str) -> String {
        if self.lang == Lang::En {
            format!("failed to reload {path}: {e}")
        } else {
            format!("falha ao recarregar {path}: {e}")
        }
    }
    pub fn reloaded_graph_validation_failed(self) -> &'static str {
        self.simple(
            "reloaded graph failed validation",
            "falha na validação do grafo recarregado",
        )
    }
    pub fn select_pass(self) -> &'static str {
        self.simple("select at least one pass", "selecione pelo menos um pass")
    }
    pub fn dynamic_requires_kernel(self) -> &'static str {
        self.simple(
            "dynamic quantization requires the int8_kernel pass in the pipeline",
            "a quantização dinâmica exige o pass int8_kernel no pipeline",
        )
    }
    pub fn applied(self, count: usize, pipeline: &str, delta: f64) -> String {
        if self.lang == Lang::En {
            format!("Applied {count} pass(es): {pipeline}. final max|Δ| vs baseline = {delta:.6}")
        } else {
            format!("Aplicados {count} pass(es): {pipeline}. max|Δ| final vs baseline = {delta:.6}")
        }
    }
    pub fn report_serialize_failed(self, e: &str) -> String {
        if self.lang == Lang::En {
            format!("serialize report: {e}")
        } else {
            format!("serialização do relatório: {e}")
        }
    }
    pub fn report_dir_failed(self, e: &str) -> String {
        if self.lang == Lang::En {
            format!("cannot create report dir: {e}")
        } else {
            format!("não foi possível criar o diretório do relatório: {e}")
        }
    }
    pub fn report_write_failed(self, e: &str) -> String {
        if self.lang == Lang::En {
            format!("cannot write report: {e}")
        } else {
            format!("não foi possível gravar o relatório: {e}")
        }
    }
    pub fn benchmark_baseline_required(self) -> &'static str {
        self.simple(
            "benchmark the baseline first",
            "execute o benchmark baseline primeiro",
        )
    }
    pub fn benchmark_optimized_required(self) -> &'static str {
        self.simple(
            "benchmark the optimized graph first",
            "execute o benchmark otimizado primeiro",
        )
    }
    pub fn no_graph(self) -> &'static str {
        self.simple("no graph after load", "nenhum grafo após o carregamento")
    }
    pub fn no_run_result(self, optimized: bool) -> &'static str {
        match (self.lang, optimized) {
            (Lang::En, false) => "no run result",
            (Lang::Pt, false) => "nenhum resultado de execução",
            (Lang::En, true) => "no run result after optimization",
            (Lang::Pt, true) => "nenhum resultado de execução após a otimização",
        }
    }
    pub fn output_nonfinite(self, i: usize) -> String {
        if self.lang == Lang::En {
            format!("output {i} contains non-finite values")
        } else {
            format!("a saída {i} contém valores não finitos")
        }
    }
    pub fn top5_out_of_range(self, i: usize) -> String {
        if self.lang == Lang::En {
            format!("output {i} top-5 index out of range")
        } else {
            format!("índice top-5 da saída {i} fora do intervalo")
        }
    }
    pub fn pipeline_failed(self) -> &'static str {
        self.simple(
            "pass pipeline failed validation",
            "o pipeline de passes falhou na validação",
        )
    }
    pub fn non_positive(self, what: &str) -> String {
        if self.lang == Lang::En {
            format!("benchmark produced non-positive {what}")
        } else {
            format!("o benchmark produziu {what} não positivo")
        }
    }
    pub fn graph_no_outputs(self) -> &'static str {
        self.simple("graph has no outputs", "o grafo não tem saídas")
    }
    pub fn output_not_fp32(self, out: usize) -> String {
        if self.lang == Lang::En {
            format!("output tensor {out} is not FP32")
        } else {
            format!("o tensor de saída {out} não é FP32")
        }
    }
    pub fn could_not_find_fixture(self) -> &'static str {
        self.simple(
            "could not locate tests/models/mnist-8.onnx",
            "não foi possível localizar tests/models/mnist-8.onnx",
        )
    }
    pub fn loaded_unet_chrome(self) -> &'static str {
        self.simple(
            "loaded: built-in UNet2D (base 64, 256x256)",
            "carregado: UNet2D integrado (base 64, 256x256)",
        )
    }
    pub fn load_prompt(self) -> &'static str {
        self.simple(
            "Load a model to inspect it.",
            "Carregue um modelo para inspecioná-lo.",
        )
    }
    pub fn node_gone(self) -> &'static str {
        self.simple("Node no longer exists.", "O nó não existe mais.")
    }
    pub fn invalid_shape_chrome(self) -> &'static str {
        self.simple("invalid shape", "shape inválido")
    }
    pub fn output_header(self, i: usize, total: usize) -> String {
        if self.lang == Lang::En {
            format!("Output {i} · {total} values")
        } else {
            format!("Saída {i} · {total} valores")
        }
    }
    pub fn full_dump_skipped(self, total: usize) -> String {
        if self.lang == Lang::En {
            format!("Full dump skipped: {total} values is too many to render.")
        } else {
            format!("Dump completo ignorado: {total} valores são demais para renderizar.")
        }
    }
    pub fn first_values(self, shown: usize, total: usize) -> String {
        if self.lang == Lang::En {
            format!("First {shown} of {total} values:")
        } else {
            format!("Primeiros {shown} de {total} valores:")
        }
    }
    pub fn final_delta(self, delta: f64) -> String {
        if self.lang == Lang::En {
            format!("final max|Δ| vs baseline: {delta:.6}")
        } else {
            format!("max|Δ| final vs baseline: {delta:.6}")
        }
    }
    pub fn speedup(self, value: f64) -> String {
        format!("speedup: {value:.2}x")
    }
    pub fn produced_by(self, node: usize) -> String {
        if self.lang == Lang::En {
            format!("produced by node {node}")
        } else {
            format!("produzido pelo nó {node}")
        }
    }
    pub fn benchmark_explanation(self) -> &'static str {
        self.simple("Runs on the CPU backend so baseline and optimized graphs stay comparable; release builds give meaningful numbers.", "Executa no backend CPU para manter os grafos baseline e optimized comparáveis; builds release fornecem números significativos.")
    }
    pub fn model_label(self) -> &'static str {
        self.simple("Model:", "Modelo:")
    }
    pub fn model_path_hint(self) -> &'static str {
        self.simple("path/to/model.onnx", "caminho/para/modelo.onnx")
    }
    pub fn language_label(self) -> &'static str {
        self.simple("Language:", "Idioma:")
    }
    pub fn elapsed_label(self) -> &'static str {
        self.simple("elapsed", "decorrido")
    }
    pub fn passes_active(self) -> &'static str {
        self.simple(
            "Passes applied: Run and Benchmark now use the optimized graph (CPU only).",
            "Passes aplicados: Executar e Benchmark agora usam o grafo otimizado (somente CPU).",
        )
    }

    pub fn pipeline_description(self) -> String {
        let prefix = self.fixed(FixedString::PipelineOrder);
        let suffix = self.simple(
            "Passes transform and validate on the CPU backend.",
            "Os passes transformam e validam no backend CPU.",
        );
        format!("{prefix}: prune -> fuse -> quantize -> int8_kernel -> winograd. {suffix}")
    }
    pub fn execution_failed(self, e: &str) -> String {
        if self.lang == Lang::En {
            format!("inference failed: {e}")
        } else {
            format!("a inferência falhou: {e}")
        }
    }
    /// Enumerate every fixed catalog key for completeness checks and tooling.
    pub fn entries() -> &'static [FixedString] {
        Self::all_fixed()
    }
}
