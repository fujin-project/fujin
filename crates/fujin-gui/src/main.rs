//! Fujin desktop GUI — thin eframe bootstrap.
//!
//! All application logic lives in `fujin_gui::FujinApp` (see `lib.rs`) and is
//! tested without opening a window; this file only adapts it to eframe/egui.

use eframe::egui::{self, Color32, RichText, Stroke};
use fujin_core::bench::BenchResult;
use fujin_gui::{
    format_shape, human_bytes, parse_shape, BackendKind, FixedString, FujinApp, Lang, ModelSource,
    QuantMode, TensorRef, UiStrings,
};

// One restrained accent (desaturated emerald), semantic colors for status
// only. Neutral dark canvas: panels #141414/#1A1A1A, body text #E8E8E8.
const ACCENT: Color32 = Color32::from_rgb(52, 211, 153);
const OK_TEXT: Color32 = Color32::from_rgb(110, 220, 170);
const ERR: Color32 = Color32::from_rgb(248, 113, 113);
const AMBER: Color32 = Color32::from_rgb(230, 180, 90);
const BTN_FILL: Color32 = Color32::from_rgb(23, 74, 57);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tab {
    Inspect,
    Run,
    Predict,
    Optimize,
    Bench,
}

struct GuiApp {
    app: FujinApp,
    model_path: String,
    predict_path: String,
    tab: Tab,
    selected_node: Option<usize>,
    predict_preview: Option<egui::TextureHandle>,
    predict_preview_key: Option<(String, bool)>,
}

impl GuiApp {
    fn new(cc: &eframe::CreationContext<'_>, app: FujinApp) -> Self {
        setup_style(&cc.egui_ctx);
        let lang = cc
            .storage
            .as_ref()
            .and_then(|storage| storage.get_string("fujin.lang"))
            .map(|value| Lang::from_str(&value))
            .unwrap_or_default();
        let mut app = app;
        app.set_lang(lang);
        GuiApp {
            app,
            model_path: String::new(),
            predict_path: String::new(),
            tab: Tab::Inspect,
            selected_node: None,
            predict_preview: None,
            predict_preview_key: None,
        }
    }

    fn top_bar(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let t = UiStrings::new(self.app.lang);
        egui::Panel::top("toolbar").show(ui, |ui| {
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.label(RichText::new("Fujin").size(20.0).strong().color(ACCENT));
                ui.separator();
                ui.label(t.model_label());
                ui.add(
                    egui::TextEdit::singleline(&mut self.model_path)
                        .hint_text(t.model_path_hint())
                        .desired_width(360.0),
                );
                if ui.button(t.fixed(FixedString::LoadOnnx)).clicked() {
                    let path = self.model_path.trim().to_string();
                    if path.is_empty() {
                        self.app.last_error = Some(t.no_path().to_string());
                    } else {
                        let _ = self.app.load_onnx(&path);
                    }
                }
                if ui.button(t.fixed(FixedString::LoadUnet)).clicked() {
                    let _ = self.app.load_unet2d();
                }
                ui.separator();
                match &self.app.source {
                    ModelSource::Onnx(path) => {
                        ui.weak(t.fixed(FixedString::Loaded));
                        ui.monospace(path.clone());
                    }
                    ModelSource::Unet2d => {
                        ui.weak(t.loaded_unet_chrome());
                    }
                    ModelSource::None => {
                        ui.weak(t.fixed(FixedString::NoModel));
                    }
                }
                ui.separator();
                ui.label(t.language_label());
                let old = self.app.lang;
                egui::ComboBox::from_id_salt("language")
                    .selected_text(self.app.lang.as_str().to_uppercase())
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut self.app.lang, Lang::En, "EN");
                        ui.selectable_value(&mut self.app.lang, Lang::Pt, "PT-BR");
                    });
                if old != self.app.lang {
                    if let Some(storage) = frame.storage_mut() {
                        storage.set_string("fujin.lang", self.app.lang.as_str().to_string());
                    }
                }
            });
            ui.add_space(6.0);
        });
    }

    fn status_bar(&mut self, ui: &mut egui::Ui) {
        let t = UiStrings::new(self.app.lang);
        egui::Panel::bottom("status").show(ui, |ui| {
            ui.horizontal(|ui| {
                if let Some(err) = &self.app.last_error {
                    ui.colored_label(ERR, t.fixed(FixedString::Error));
                    ui.label(RichText::new(err).color(ERR));
                } else {
                    ui.weak(&self.app.last_action);
                }
                ui.separator();
                if let Some(sum) = self.app.graph_summary() {
                    ui.monospace(format!(
                        "{} {} · {} {}",
                        sum.nodes,
                        t.fixed(FixedString::Nodes),
                        sum.tensors,
                        t.fixed(FixedString::Tensors)
                    ));
                }
                ui.separator();
                ui.weak(match self.app.backend {
                    BackendKind::Cpu => "backend: CPU",
                    BackendKind::Gpu => "backend: GPU",
                });
                if self.app.passes_applied {
                    ui.colored_label(OK_TEXT, t.fixed(FixedString::OptimizedActive));
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if self.app.passes_applied {
                        ui.weak(self.app.pipeline_label());
                    }
                });
            });
        });
    }

    fn graph_panel(&mut self, ui: &mut egui::Ui) {
        let t = UiStrings::new(self.app.lang);
        egui::Panel::left("graph_panel")
            .default_size(330.0)
            .resizable(true)
            .show(ui, |ui| {
                ui.add_space(6.0);
                ui.heading(t.fixed(FixedString::Graph));
                let Some(sum) = self.app.graph_summary() else {
                    ui.add_space(4.0);
                    ui.weak(t.load_prompt());
                    return;
                };
                ui.weak(t.fixed(FixedString::Inputs));
                for shape in &sum.inputs {
                    ui.monospace(format_shape(shape));
                }
                ui.weak(t.fixed(FixedString::Outputs));
                for shape in &sum.outputs {
                    ui.monospace(format_shape(shape));
                }
                ui.separator();
                let ids = self.app.node_ids();
                if self.selected_node.is_some_and(|id| id >= ids.len()) {
                    self.selected_node = None;
                }
                ui.label(format!(
                    "{} {} {}",
                    ids.len(),
                    t.fixed(FixedString::Nodes),
                    t.fixed(FixedString::ExecutionOrder)
                ));
                ui.add_space(4.0);
                egui::ScrollArea::vertical().show(ui, |ui| {
                    for id in ids {
                        let detail = self.app.node_detail(id);
                        let (op, name) = match &detail {
                            Some(d) => (d.op.clone(), d.name.clone()),
                            None => (String::new(), String::new()),
                        };
                        let label = if name.is_empty() {
                            format!("{id}  {op}")
                        } else {
                            format!("{id}  {op}  '{name}'")
                        };
                        if ui
                            .selectable_label(self.selected_node == Some(id), label)
                            .clicked()
                        {
                            self.selected_node = Some(id);
                        }
                    }
                });
            });
    }

    fn central_panel(&mut self, ui: &mut egui::Ui) {
        let t = UiStrings::new(self.app.lang);
        egui::CentralPanel::default().show(ui, |ui| {
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                for (tab, label) in [
                    (Tab::Inspect, t.fixed(FixedString::Inspect)),
                    (Tab::Run, t.fixed(FixedString::Run)),
                    (Tab::Predict, t.fixed(FixedString::Predict)),
                    (Tab::Optimize, t.fixed(FixedString::Optimize)),
                    (Tab::Bench, t.fixed(FixedString::Benchmark)),
                ] {
                    ui.selectable_value(&mut self.tab, tab, label);
                }
            });
            ui.separator();
            match self.tab {
                Tab::Inspect => self.inspect_tab(ui),
                Tab::Run => self.run_tab(ui),
                Tab::Predict => self.predict_tab(ui),
                Tab::Optimize => self.optimize_tab(ui),
                Tab::Bench => self.bench_tab(ui),
            }
        });
    }

    fn inspect_tab(&mut self, ui: &mut egui::Ui) {
        let t = UiStrings::new(self.app.lang);
        let Some(id) = self.selected_node else {
            ui.weak(t.fixed(FixedString::SelectNode));
            return;
        };
        let Some(detail) = self.app.node_detail(id) else {
            ui.weak(t.node_gone());
            return;
        };
        let title = if detail.name.is_empty() {
            detail.op.clone()
        } else {
            format!("{} · {}", detail.op, detail.name)
        };
        ui.heading(title);
        if !detail.attrs.is_empty() {
            ui.add_space(4.0);
            ui.label(t.fixed(FixedString::Attributes));
            for (key, value) in &detail.attrs {
                ui.horizontal(|ui| {
                    ui.weak(format!("{key}:"));
                    ui.monospace(value);
                });
            }
        }
        ui.add_space(6.0);
        tensor_table(ui, t, t.fixed(FixedString::Inputs), &detail.inputs);
        ui.add_space(4.0);
        tensor_table(ui, t, t.fixed(FixedString::Outputs), &detail.outputs);
        if !detail.weights.is_empty() {
            ui.add_space(4.0);
            tensor_table(ui, t, t.fixed(FixedString::Weights), &detail.weights);
        }
    }

    fn run_tab(&mut self, ui: &mut egui::Ui) {
        let t = UiStrings::new(self.app.lang);
        let app = &mut self.app;
        ui.heading(t.fixed(FixedString::Inference));
        if !app.has_model() {
            ui.weak(t.fixed(FixedString::LoadFirst));
            return;
        }
        ui.horizontal(|ui| {
            ui.label(format!("{}:", t.fixed(FixedString::Backend)));
            ui.selectable_value(&mut app.backend, BackendKind::Cpu, "CPU");
            if app.gpu_available() {
                ui.selectable_value(&mut app.backend, BackendKind::Gpu, "GPU");
            } else {
                ui.add_enabled(false, egui::Button::selectable(false, "GPU"));
                ui.weak(t.fixed(FixedString::NoAdapter));
            }
            if app.passes_applied {
                ui.weak(t.fixed(FixedString::CpuOnly));
            }
        });
        ui.horizontal(|ui| {
            ui.label(t.fixed(FixedString::FillValue));
            ui.add(egui::DragValue::new(&mut app.fill_value).speed(0.01));
            ui.label(t.fixed(FixedString::InputShape));
            ui.add(
                egui::TextEdit::singleline(&mut app.shape_override)
                    .hint_text(format!("1,1,28,28 ({})", t.fixed(FixedString::Optional)))
                    .desired_width(150.0),
            );
            if !app.shape_override.trim().is_empty() && parse_shape(&app.shape_override).is_err() {
                ui.colored_label(AMBER, t.invalid_shape_chrome());
            }
        });
        ui.add_space(6.0);
        if primary_button(ui, t.fixed(FixedString::RunInference)).clicked() {
            let _ = app.run_inference();
        }
        ui.separator();
        let Some(run) = &app.run_result else {
            return;
        };
        ui.monospace(format!(
            "backend {} · {} {:.2} ms",
            run.backend,
            t.elapsed_label(),
            run.elapsed_ms
        ));
        for (i, out) in run.outputs.iter().enumerate() {
            egui::CollapsingHeader::new(t.output_header(i, out.preview_total))
                .default_open(true)
                .show(ui, |ui| {
                    ui.monospace(format!("shape {}", format_shape(&out.shape)));
                    ui.add_space(2.0);
                    ui.label(t.fixed(FixedString::Top5));
                    for (idx, value) in &out.top5 {
                        ui.monospace(format!("  {idx}: {value:.4}"));
                    }
                    ui.add_space(2.0);
                    ui.checkbox(&mut app.dump_full, t.fixed(FixedString::ShowFull));
                    if app.dump_full {
                        match &out.full {
                            Some(full) => {
                                egui::ScrollArea::vertical()
                                    .max_height(240.0)
                                    .auto_shrink([false; 2])
                                    .show(ui, |ui| {
                                        ui.monospace(tensor_text(full));
                                    });
                            }
                            None => {
                                ui.weak(t.full_dump_skipped(out.preview_total));
                                ui.monospace(tensor_text(&out.preview));
                            }
                        }
                    } else {
                        ui.weak(t.first_values(out.preview.len(), out.preview_total));
                        egui::ScrollArea::vertical()
                            .max_height(240.0)
                            .auto_shrink([false; 2])
                            .show(ui, |ui| {
                                ui.monospace(tensor_text(&out.preview));
                            });
                    }
                });
        }
    }

    fn predict_tab(&mut self, ui: &mut egui::Ui) {
        let t = UiStrings::new(self.app.lang);
        let app = &mut self.app;
        ui.heading(t.fixed(FixedString::Predict));
        if !app.has_model() {
            ui.weak(t.fixed(FixedString::LoadFirst));
            return;
        }
        ui.horizontal(|ui| {
            ui.label(t.fixed(FixedString::ImagePath));
            ui.add(
                egui::TextEdit::singleline(&mut self.predict_path)
                    .hint_text("path/to/digit.png")
                    .desired_width(320.0),
            );
            if ui.button(t.fixed(FixedString::Browse)).clicked() {
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter("images", &["png", "jpg", "jpeg"])
                    .pick_file()
                {
                    self.predict_path = path.to_string_lossy().into_owned();
                }
            }
            if primary_button(ui, t.fixed(FixedString::Predict)).clicked() {
                let path = self.predict_path.trim().to_string();
                if path.is_empty() {
                    app.last_error = Some(t.no_path().to_string());
                } else {
                    let _ = app.predict_from_image(std::path::Path::new(&path));
                }
            }
        });
        ui.horizontal(|ui| {
            ui.checkbox(&mut app.invert, t.fixed(FixedString::Invert));
            ui.weak(t.fixed(FixedString::InvertHint));
        });
        ui.separator();
        let Some(result) = app.predict_result.clone() else {
            return;
        };
        ui.horizontal(|ui| {
            ui.label(RichText::new(t.fixed(FixedString::PredictedDigit)).strong());
            ui.label(
                RichText::new(result.digit.to_string())
                    .size(44.0)
                    .strong()
                    .color(ACCENT),
            );
        });
        ui.monospace(t.fixed(FixedString::Top5));
        for (idx, value) in &result.top5 {
            ui.monospace(format!("  {idx}: {value:.4}"));
        }
        if let Some(tex) = self.predict_preview_texture(ui, &result) {
            ui.add_space(8.0);
            ui.image((tex.id(), egui::Vec2::splat(224.0)));
        }
    }

    /// Cache and render the 28x28 preprocessed image (as seen by the model)
    /// upscaled, rebuilding the texture only when the prediction changes.
    fn predict_preview_texture(
        &mut self,
        ui: &mut egui::Ui,
        result: &fujin_gui::PredictResult,
    ) -> Option<egui::TextureHandle> {
        let key = (
            result.source_path.to_string_lossy().into_owned(),
            result.invert,
        );
        if let Some(tex) = &self.predict_preview {
            if self.predict_preview_key.as_ref() == Some(&key) {
                return Some(tex.clone());
            }
        }
        let gray = result
            .preprocessed
            .iter()
            .map(|&v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
            .collect::<Vec<_>>();
        let color_image = egui::ColorImage::from_gray([28, 28], &gray);
        let tex = ui.ctx().load_texture(
            "predict_preview",
            color_image,
            egui::TextureOptions::NEAREST,
        );
        self.predict_preview = Some(tex.clone());
        self.predict_preview_key = Some(key);
        Some(tex)
    }

    fn optimize_tab(&mut self, ui: &mut egui::Ui) {
        let t = UiStrings::new(self.app.lang);
        let app = &mut self.app;
        ui.heading(t.fixed(FixedString::OptimizationPasses));
        if !app.has_model() {
            ui.weak(t.fixed(FixedString::LoadFirst));
            return;
        }
        ui.weak(t.pipeline_description());
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            ui.checkbox(&mut app.use_prune, t.fixed(FixedString::Prune));
            ui.add_enabled(
                app.use_prune,
                egui::DragValue::new(&mut app.prune_ratio)
                    .range(0.0..=1.0)
                    .speed(0.01),
            );
            ui.weak(t.fixed(FixedString::Ratio));
            ui.add_enabled(
                app.use_prune,
                egui::DragValue::new(&mut app.prune_tolerance)
                    .range(0.0..=1.0)
                    .speed(0.001),
            );
            ui.weak(t.fixed(FixedString::Tolerance));
        });
        ui.checkbox(&mut app.use_fuse, t.fixed(FixedString::FuseDescription));
        ui.horizontal(|ui| {
            ui.checkbox(&mut app.use_quantize, t.fixed(FixedString::Quantize));
            ui.add_enabled_ui(app.use_quantize, |ui| {
                ui.radio_value(
                    &mut app.quant_mode,
                    QuantMode::WeightsOnly,
                    t.fixed(FixedString::WeightsOnly),
                );
                ui.radio_value(
                    &mut app.quant_mode,
                    QuantMode::Dynamic,
                    t.fixed(FixedString::Dynamic),
                );
            });
        });
        ui.checkbox(&mut app.use_int8_kernel, t.fixed(FixedString::Int8Kernels));
        ui.checkbox(&mut app.use_winograd, t.fixed(FixedString::Winograd));
        if app.quant_mode == QuantMode::Dynamic && !app.use_int8_kernel {
            ui.colored_label(AMBER, t.dynamic_requires_kernel());
        }
        ui.add_space(6.0);
        if primary_button(ui, t.fixed(FixedString::ApplyPasses)).clicked() {
            let _ = app.apply_passes();
        }
        if app.passes_applied {
            ui.label(RichText::new(t.passes_active()).weak());
        }
        ui.separator();
        if !app.pass_results.is_empty() {
            ui.heading(t.fixed(FixedString::PerPassValidation));
            egui::Grid::new("pass_grid")
                .num_columns(4)
                .striped(true)
                .show(ui, |ui| {
                    ui.weak(t.fixed(FixedString::Pass));
                    ui.weak(t.fixed(FixedString::MaxDelta));
                    ui.weak(t.fixed(FixedString::Tolerance));
                    ui.weak(t.fixed(FixedString::Result));
                    ui.end_row();
                    for report in &app.pass_results {
                        ui.monospace(&report.label);
                        ui.monospace(format!("{:.6}", report.delta));
                        ui.monospace(format!("{}", report.tolerance));
                        if report.passed {
                            ui.colored_label(OK_TEXT, "OK");
                        } else {
                            ui.colored_label(ERR, t.fixed(FixedString::Failed));
                        }
                        ui.end_row();
                    }
                });
            if let Some(delta) = app.optimized_delta {
                ui.add_space(4.0);
                ui.monospace(t.final_delta(delta));
            }
        }
        if let Some(err) = &app.last_error {
            ui.colored_label(ERR, err);
        }
    }

    fn bench_tab(&mut self, ui: &mut egui::Ui) {
        let t = UiStrings::new(self.app.lang);
        let app = &mut self.app;
        ui.heading(t.fixed(FixedString::Benchmark));
        if !app.has_model() {
            ui.weak(t.fixed(FixedString::LoadFirst));
            return;
        }
        ui.weak(t.benchmark_explanation());
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            ui.label(t.fixed(FixedString::Warmup));
            ui.add(egui::DragValue::new(&mut app.warmup).range(0..=100));
            ui.label(t.fixed(FixedString::Runs));
            ui.add(egui::DragValue::new(&mut app.runs).range(1..=10_000));
            ui.label(t.fixed(FixedString::Tdp));
            ui.add(
                egui::DragValue::new(&mut app.tdp_watts)
                    .range(1.0..=500.0)
                    .speed(1.0),
            );
        });
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            if primary_button(ui, t.fixed(FixedString::Baseline)).clicked() {
                let _ = app.benchmark_baseline();
            }
            if ui
                .add_enabled(
                    app.passes_applied,
                    egui::Button::new(t.fixed(FixedString::Optimized)),
                )
                .clicked()
            {
                let _ = app.benchmark_optimized();
            }
            if !app.passes_applied {
                ui.weak(t.fixed(FixedString::NeedsPasses));
            }
        });
        ui.separator();
        if app.baseline_bench.is_some() || app.optimized_bench.is_some() {
            egui::Grid::new("bench_grid")
                .num_columns(6)
                .striped(true)
                .show(ui, |ui| {
                    ui.weak(t.fixed(FixedString::Phase));
                    ui.weak("backend");
                    ui.weak(t.fixed(FixedString::Latency));
                    ui.weak(t.fixed(FixedString::PeakTensors));
                    ui.weak(t.fixed(FixedString::AccuracyDelta));
                    ui.weak("PePR");
                    ui.end_row();
                    if let Some(baseline) = &app.baseline_bench {
                        bench_row(ui, baseline, t);
                    }
                    if let Some(optimized) = &app.optimized_bench {
                        bench_row(ui, optimized, t);
                    }
                });
            if let Some(speedup) = app.speedup() {
                ui.add_space(4.0);
                ui.monospace(t.speedup(speedup));
            }
        }
        ui.add_space(6.0);
        ui.separator();
        ui.horizontal(|ui| {
            ui.label(t.fixed(FixedString::ReportPath));
            ui.add(egui::TextEdit::singleline(&mut app.report_path).desired_width(280.0));
            let can_save = app.baseline_bench.is_some() && app.optimized_bench.is_some();
            if ui
                .add_enabled(
                    can_save,
                    egui::Button::new(t.fixed(FixedString::SaveJsonReport)),
                )
                .clicked()
            {
                let path = app.report_path.clone();
                let _ = app.save_report(&path);
            }
        });
        if let Some(status) = &app.report_status {
            ui.weak(status);
        }
    }
}

/// A dark-emerald primary action button with an accent border.
fn primary_button(ui: &mut egui::Ui, text: &str) -> egui::Response {
    ui.add(
        egui::Button::new(RichText::new(text).strong())
            .fill(BTN_FILL)
            .stroke(Stroke::new(1.0, ACCENT)),
    )
}

fn bench_row(ui: &mut egui::Ui, result: &BenchResult, _t: UiStrings) {
    ui.monospace(&result.phase);
    ui.monospace(&result.backend);
    ui.monospace(format!("{:.4}", result.latency_ms));
    ui.monospace(human_bytes(result.peak_tensor_bytes));
    ui.monospace(match result.accuracy_delta {
        Some(delta) => format!("{delta:.6}"),
        None => "-".to_string(),
    });
    ui.monospace(format!("{:.2}", result.pepr));
    ui.end_row();
}

fn tensor_table(ui: &mut egui::Ui, t: UiStrings, title: &str, refs: &[TensorRef]) {
    ui.strong(title);
    egui::Grid::new(format!("tensor_grid_{title}"))
        .num_columns(5)
        .striped(true)
        .show(ui, |ui| {
            ui.weak("id");
            ui.weak("shape");
            ui.weak("dtype");
            ui.weak(t.fixed(FixedString::Size));
            ui.weak(t.fixed(FixedString::Origin));
            ui.end_row();
            for tensor_ref in refs {
                ui.monospace(format!("t{}", tensor_ref.id));
                ui.monospace(format_shape(&tensor_ref.shape));
                ui.monospace(tensor_ref.dtype.clone());
                ui.monospace(human_bytes(tensor_ref.bytes as u64));
                let origin = if tensor_ref.is_graph_input {
                    t.fixed(FixedString::GraphInput).to_string()
                } else if tensor_ref.is_graph_output {
                    t.fixed(FixedString::GraphOutput).to_string()
                } else if let Some(producer) = tensor_ref.producer {
                    t.produced_by(producer)
                } else if tensor_ref.dtype == "i8" {
                    t.fixed(FixedString::Int8Weight).to_string()
                } else {
                    t.fixed(FixedString::Weight).to_string()
                };
                ui.weak(origin);
                ui.end_row();
            }
        });
}

/// Values in rows of eight, six decimals, for a monospace dump.
fn tensor_text(data: &[f32]) -> String {
    let mut out = String::new();
    for (i, value) in data.iter().enumerate() {
        if i % 8 == 0 {
            out.push('\n');
        } else {
            out.push_str(", ");
        }
        out.push_str(&format!("{value:.6}"));
    }
    out
}

fn setup_style(ctx: &egui::Context) {
    ctx.set_theme(egui::ThemePreference::Dark);
    ctx.style_mut_of(egui::Theme::Dark, |style| {
        let visuals = &mut style.visuals;
        *visuals = egui::Visuals::dark();
        visuals.panel_fill = Color32::from_rgb(20, 20, 20); // #141414
        visuals.window_fill = Color32::from_rgb(26, 26, 26); // #1A1A1A
        visuals.extreme_bg_color = Color32::from_rgb(15, 15, 15);
        visuals.faint_bg_color = Color32::from_rgb(24, 24, 24);
        visuals.override_text_color = Some(Color32::from_rgb(232, 232, 232)); // #E8E8E8
        visuals.selection.bg_fill = ACCENT.gamma_multiply(0.25);
        visuals.selection.stroke = Stroke::new(1.0, ACCENT);
        visuals.hyperlink_color = ACCENT;
        visuals.widgets.active.bg_stroke = Stroke::new(1.5, ACCENT);

        let spacing = &mut style.spacing;
        spacing.item_spacing = egui::vec2(10.0, 8.0);
        spacing.button_padding = egui::vec2(12.0, 6.0);
        spacing.interact_size.y = 24.0;
    });
}

impl eframe::App for GuiApp {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        self.top_bar(ui, frame);
        self.status_bar(ui);
        self.graph_panel(ui);
        self.central_panel(ui);
    }
}

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Fujin")
            .with_inner_size([1280.0, 800.0])
            .with_min_inner_size([960.0, 600.0]),
        ..Default::default()
    };
    eframe::run_native(
        "Fujin",
        options,
        Box::new(|cc| Ok(Box::new(GuiApp::new(cc, FujinApp::new())))),
    )
}
