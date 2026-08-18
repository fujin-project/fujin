//! End-to-end tests for `fujin-cli predict`: image -> preprocess -> MNIST ONNX
//! -> argmax digit. The golden reference is the ONNX Runtime ground truth
//! captured in fujin-onnx/tests/test_mnist.rs (all-zero input -> logits max at
//! index 5).

use image::{Rgba, RgbaImage};
use std::path::PathBuf;
use std::process::Command;

fn model_path() -> PathBuf {
    // Test CWD is the package dir (crates/fujin-cli). Walk up to repo root.
    let mut dir = std::env::current_dir().unwrap();
    loop {
        let candidate = dir.join("tests").join("models").join("mnist-8.onnx");
        if candidate.exists() {
            return candidate;
        }
        if !dir.pop() {
            panic!("could not locate tests/models/mnist-8.onnx");
        }
    }
}

fn run_predict(model: &str, image: &str, args: &[&str]) -> String {
    let out = Command::new(env!("CARGO_BIN_EXE_fujin-cli"))
        .arg("predict")
        .arg(model)
        .arg(image)
        .args(args)
        .output()
        .expect("run fujin-cli predict");
    assert!(
        out.status.success(),
        "predict failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn temp_png(name: &str, fill: [u8; 4]) -> String {
    let path = std::env::temp_dir().join(format!("fujin_predict_{name}.png"));
    RgbaImage::from_pixel(28, 28, Rgba(fill))
        .save(&path)
        .expect("save png");
    path.to_string_lossy().into_owned()
}

fn cleanup(names: &[&str]) {
    for name in names {
        let _ =
            std::fs::remove_file(std::env::temp_dir().join(format!("fujin_predict_{name}.png")));
    }
}

/// All-black 28x28 -> all-zero input -> argmax must be the ORT golden digit 5.
#[test]
fn black_image_without_invert_gives_digit_5() {
    let img = temp_png("black", [0, 0, 0, 255]);
    let stdout = run_predict(&model_path().to_string_lossy(), &img, &["--invert=false"]);
    cleanup(&["black"]);
    assert!(
        stdout.contains("Predicted digit: 5"),
        "unexpected stdout: {stdout}"
    );
    assert!(stdout.contains("5:0.1402187"), "golden logit: {stdout}");
}

/// All-white 28x28 with the default invert (dark-ink-on-light-paper) also
/// produces an all-zero input and therefore the same golden digit.
#[test]
fn white_image_with_default_invert_gives_digit_5() {
    let img = temp_png("white", [255, 255, 255, 255]);
    let stdout = run_predict(&model_path().to_string_lossy(), &img, &[]);
    cleanup(&["white"]);
    assert!(
        stdout.contains("Predicted digit: 5"),
        "unexpected stdout: {stdout}"
    );
}

/// A hand-drawn "7" (dark strokes on white) with the default invert classifies
/// as 7 with a large margin over the runner-up.
#[test]
fn drawn_seven_classifies_as_7() {
    let path = std::env::temp_dir().join("fujin_predict_seven.png");
    let mut img = RgbaImage::from_pixel(28, 28, Rgba([255, 255, 255, 255]));
    // Thick dark strokes: a top bar and a descending diagonal.
    let set = |img: &mut RgbaImage, x: u32, y: u32| {
        for dx in 0..3u32 {
            for dy in 0..3u32 {
                img.put_pixel((x + dx).min(27), (y + dy).min(27), Rgba([0, 0, 0, 255]));
            }
        }
    };
    for x in 4..24 {
        set(&mut img, x, 5);
    }
    for i in 0..10u32 {
        set(&mut img, 16 - i, 8 + i * 2);
    }
    img.save(&path).expect("save seven png");

    let stdout = run_predict(
        &model_path().to_string_lossy(),
        &path.to_string_lossy(),
        &[],
    );
    let _ = std::fs::remove_file(&path);
    assert!(
        stdout.contains("Predicted digit: 7"),
        "unexpected stdout: {stdout}"
    );
}
