//! Windowless tests for the GUI logic layer (Fase 3 verification: the GUI is
//! tested at lib level, without opening a window or requiring a GPU adapter).

use fujin_gui::{
    max_delta, mnist_fixture, parse_shape, topk_indices, FixedString, FujinApp, Lang, UiStrings,
};

#[test]
fn i18n_defaults_parses_and_catalog_is_complete() {
    assert_eq!(Lang::default(), Lang::En);
    assert_eq!(Lang::En.as_str(), "en");
    assert_eq!(Lang::Pt.as_str(), "pt");
    assert_eq!(Lang::from_str("en"), Lang::En);
    assert_eq!(Lang::from_str("PT-BR"), Lang::Pt);
    assert_eq!(Lang::from_str("unknown"), Lang::En);
    for lang in [Lang::En, Lang::Pt] {
        let strings = UiStrings::new(lang);
        for key in UiStrings::all_fixed() {
            assert!(
                !strings.fixed(*key).trim().is_empty(),
                "empty translation: {key:?}"
            );
        }
    }
}

#[test]
fn app_messages_follow_language_and_keep_technical_tokens() {
    let mut app = FujinApp::new();
    app.set_lang(Lang::Pt);
    assert!(app.load_onnx("missing.onnx").is_err());
    assert!(app.last_error.as_deref().unwrap().contains("falha"));
    app.set_lang(Lang::En);
    assert!(app.load_onnx("missing.onnx").is_err());
    assert!(app.last_error.as_deref().unwrap().contains("load failed"));

    assert_eq!(fujin_gui::format_shape(&[1, 1, 28, 28]), "[1,1,28,28]");
    assert_eq!(
        fujin_gui::dtype_name(fujin_core::types::DataType::FP32),
        "f32"
    );
    assert_eq!(
        fujin_gui::PassSpec::Quantize(true).label(),
        "quantize:weights"
    );
    assert_eq!(fujin_gui::PassSpec::Int8Kernel.label(), "int8_kernel");
    let _ = FixedString::Graph;
}

/// Full flow through `FujinApp`: load the mnist fixture (walk-up to the repo
/// root), run inference on CPU, apply the CLI default pipeline
/// (prune:0.5, fuse, quantize weights-only), benchmark before and after.
#[test]
fn smoke_mnist_full_flow_windowless() {
    let mut app = FujinApp::new();
    let report = app.run_all_tests().expect("full GUI logic smoke run");

    assert!(report.nodes > 0, "mnist graph has nodes");
    assert!(report.tensors > 0, "mnist graph has tensors");

    // The CLI default pipeline runs three passes, all within tolerance.
    assert_eq!(report.per_pass.len(), 3, "prune, fuse, quantize");
    assert!(
        report.per_pass.iter().all(|p| p.passed),
        "all passes must pass their tolerance: {:?}",
        report.per_pass
    );

    // Classifier sanity: top-1 survives the pipeline.
    assert!(!report.baseline_top5.is_empty());
    assert_eq!(
        report.baseline_top5[0].0, report.optimized_top5[0].0,
        "top-1 class must survive pruning/fusion/quantization"
    );

    // Benchmarks are sane (small sample: 3 timed runs).
    assert!(report.baseline_latency_ms > 0.0);
    assert!(report.optimized_latency_ms > 0.0);
    assert!(report.speedup > 0.0);
    assert!(report.baseline_pepr > 0.0);
    assert!(report.optimized_pepr > 0.0);
}

/// The built-in UNet2D builder can be loaded and inspected without running
/// inference (which would be slow in debug builds).
#[test]
fn load_unet2d_inspects_without_window() {
    let mut app = FujinApp::new();
    app.load_unet2d().expect("unet2d builder runs");
    let summary = app.graph_summary().expect("summary after load");
    assert!(summary.nodes > 50, "unet2d is a deep graph");
    assert_eq!(summary.inputs.len(), 1);
    assert_eq!(summary.outputs.len(), 1);

    let ids = app.node_ids();
    assert_eq!(
        ids.len(),
        summary.nodes,
        "topological sort covers all nodes"
    );
    let first = app.node_detail(ids[0]).expect("node detail");
    assert!(!first.op.is_empty());
    assert!(!first.inputs.is_empty());
    let input = &first.inputs[0];
    assert!(input.numel > 0);
    assert!(input.bytes > 0);
    assert_eq!(input.dtype, "f32");
    // The graph input tensor is flagged as such.
    assert!(first.inputs.iter().any(|t| t.is_graph_input));
}

/// The GPU probe must never panic on machines without an adapter (returns
/// false there); the test only asserts it runs headless.
#[test]
fn gpu_probe_runs_headless() {
    let mut app = FujinApp::new();
    let _ = app.gpu_available();
}

/// Shape parsing matches the CLI ("1,1,28,28" and "1x1x28x28").
#[test]
fn shape_parsing_matches_cli() {
    assert_eq!(parse_shape("1,1,28,28").unwrap(), vec![1, 1, 28, 28]);
    assert_eq!(parse_shape("1x1x28x28").unwrap(), vec![1, 1, 28, 28]);
    assert_eq!(parse_shape(" 1,28 ").unwrap(), vec![1, 28]);
    assert!(parse_shape("").is_err(), "empty shape is an error");
    assert!(parse_shape("1,,2").is_err(), "empty dimension is an error");
    assert!(
        parse_shape(" 1 , 28 ").is_err(),
        "whitespace inside a dimension is an error (same as the CLI)"
    );
    assert!(
        parse_shape("abc").is_err(),
        "non-numeric dimension is an error"
    );
}

/// Fixture walk-up finds the repo-root mnist model from the crate dir.
#[test]
fn fixture_is_found_by_walking_up() {
    let path = mnist_fixture().expect("mnist fixture located");
    assert!(path.exists());
}

/// Locate the committed 56x56 "7" image fixture inside this crate's tests dir.
fn image_fixture() -> std::path::PathBuf {
    let mut dir = std::env::current_dir().unwrap();
    loop {
        let candidate = dir.join("tests").join("images").join("mnist_7.png");
        if candidate.exists() {
            return candidate;
        }
        if !dir.pop() {
            panic!("could not locate tests/images/mnist_7.png");
        }
    }
}

/// Predict recognizes the committed "7" fixture through the full decode ->
/// preprocess -> MNIST model -> argmax pipeline.
#[test]
fn predict_from_image_recognizes_fixture_digit() {
    let mut app = FujinApp::new();
    assert!(
        app.invert,
        "invert defaults to on (dark ink on light paper)"
    );
    let fixture = mnist_fixture().expect("fixture");
    app.load_onnx(&fixture.to_string_lossy()).expect("loads");
    let result = app.predict_from_image(&image_fixture()).expect("predicts");
    assert_eq!(result.digit, 7, "the committed fixture is a 7");
    assert_eq!(result.preprocessed.len(), 28 * 28);
    assert_eq!(result.top5[0].0, 7, "argmax is the top-1 score");
    assert!(app.predict_result.is_some(), "result is recorded");
    assert!(app.last_error.is_none());
}

/// A missing image file fails with a clear error and keeps the model loaded.
#[test]
fn predict_from_image_missing_file_sets_error() {
    let mut app = FujinApp::new();
    let fixture = mnist_fixture().expect("fixture");
    app.load_onnx(&fixture.to_string_lossy()).expect("loads");
    let result = app.predict_from_image(std::path::Path::new("definitely/missing.png"));
    assert!(result.is_err());
    assert!(app.last_error.is_some(), "error is recorded");
    assert!(app.has_model(), "previous model stays loaded");
}

/// Numeric helpers behave like the CLI's (used for per-pass validation).
#[test]
fn topk_and_delta_helpers() {
    let a = [0.1f32, 0.9, 0.5, 0.7];
    assert_eq!(topk_indices(&a, 2), vec![1, 3]);
    assert!((max_delta(&a, &[0.2, 0.8, 0.5, 0.7]) - 0.1).abs() < 1e-6);
    assert_eq!(max_delta(&a, &a), 0.0);
}

/// A failed load keeps the previous model and sets a clear error.
#[test]
fn failed_load_keeps_previous_model() {
    let mut app = FujinApp::new();
    assert!(app.load_onnx("definitely/missing.onnx").is_err());
    assert!(app.last_error.is_some(), "error is recorded");
    assert!(!app.has_model());

    // A later successful load clears the error.
    let fixture = mnist_fixture().expect("fixture");
    app.load_onnx(&fixture.to_string_lossy()).expect("loads");
    assert!(app.last_error.is_none());
    assert!(app.has_model());
}

/// run_inference with a GPU selection degrades gracefully when no adapter is
/// available (explicit error, no panic), and works on CPU afterwards.
#[test]
fn gpu_selection_fails_gracefully() {
    let mut app = FujinApp::new();
    let fixture = mnist_fixture().expect("fixture");
    app.load_onnx(&fixture.to_string_lossy()).expect("loads");
    app.backend = fujin_gui::BackendKind::Gpu;
    if !app.gpu_available() {
        let result = app.run_inference();
        assert!(result.is_err(), "no adapter -> explicit error");
        assert!(app.last_error.is_some());
    }
    // CPU fallback always works.
    app.backend = fujin_gui::BackendKind::Cpu;
    app.run_inference().expect("cpu inference succeeds");
    let run = app.run_result.as_ref().expect("run result");
    assert!(!run.outputs.is_empty());
    assert_eq!(run.outputs[0].preview_total, 10, "mnist has 10 logits");
}
