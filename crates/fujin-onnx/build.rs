fn main() {
    // Prefer a locally-downloaded protoc (Windows, see setup.ps1); otherwise
    // fall back to `protoc` on PATH (e.g. `apt install protobuf-compiler`).
    let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let local_protoc = manifest_dir
        .join("..")
        .join("..")
        .join("tools")
        .join("protoc")
        .join(if cfg!(windows) {
            "protoc.exe"
        } else {
            "protoc"
        });
    if local_protoc.exists() {
        println!("cargo:rerun-if-changed={}", local_protoc.to_string_lossy());
        std::env::set_var("PROTOC", local_protoc);
    }
    prost_build::Config::new()
        .compile_protos(&["proto/onnx.proto3"], &["proto"])
        .expect("failed to compile onnx.proto3");
}
