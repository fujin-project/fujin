# AGENTS.md

Fujin: open-source research & execution engine for CV pipelines. 100% Rust cargo workspace (no CMake/vcpkg/MSVC). 5 crates: `fujin-core` (IR + CPU backend + ops + passes + bench), `fujin-onnx` (ONNX importer via prost), `fujin-gpu` (wgpu backend), `fujin-cli` (clap), `fujin-gui` (eframe/egui desktop).

## Build & verification

- `cargo test` — all suites (unit, integration, mnist e2e, GPU-if-adapter, GUI windowless)
- `cargo clippy --all-targets -- -D warnings` — CI-enforced, must stay clean
- `cargo fmt --check` — CI-enforced
- `cargo run -p fujin-cli -- run tests/models/mnist-8.onnx` — e2e smoke (CPU)
- Focused: `cargo test -p fujin-core --test test_reference_ops`
- `cargo test -p fujin-gui` — GUI logic tests (windowless; no adapter needed)
- Prereq: `protoc` at build time only. Windows uses local `tools/protoc/protoc.exe` (downloaded by `setup.ps1`, gitignored); Linux needs system `protobuf-compiler`. Build fails without one — don't assume PATH has it.

## Architecture (index-based IR, no pointers)

- `Graph` owns `Vec<Node>` + `Vec<Tensor>`; edges are `TensorId`/`NodeId` indices. No `Rc<RefCell>`, no raw pointers.
- Execution: `Executor` does topological sort → checks `backend.supports(node)` → `backend.execute(tensors, node)` per node. Unsupported op = explicit error, never silent wrong output.
- **Adding an op touches 5 places**: `OpType` variant (`src/node.rs`) + `name()` match, shape inference in `src/shape_inference.rs`, kernel in `src/reference_ops.rs` (or `max_pool.rs`, or `activations.rs` for activations/normalizations), dispatch in `src/cpu_backend.rs`, and GPU (shader WGSL + dispatch in `crates/fujin-gpu/src/lib.rs`) only if GPU support is intended.
- Passes (`crates/fujin-core/src/passes/`) transform the `Graph` in-place via `trait Pass` + `PassManager`/`run_pipeline`; canonical pipeline order is **prune → fuse → quantize → int8_kernel → winograd** (see `fujin-cli optimize`).
- Bench: `fujin-core/src/bench.rs` (`Benchmark`/`BenchResult`); PePR = accuracy/(latency_s·mem_GB·energy_Ws), energy = TDP×latency (default 65W); reports go to `results/` (gitignored).
- Weights are ordinary tensors referenced via `node.inputs()`; the `Node::weights` field exists but importer/backends do not use it.

## Gotchas

- `TensorData` has FP16/INT8/UINT8 variants; ops base and both backends are FP32-only and `unwrap()` `data_fp32()`. INT8 is first-class ONLY in the quantization flow: accessors `data_int8*`/`Tensor::int8`, ops `QuantizeLinear/DequantizeLinear`, kernels `conv2d_int8/matmul_int8` (i8×i8→i32, `debug_assert!(K ≤ 133_144)`) dispatched when `attrs["quantized"]==true`. A non-FP32 tensor hitting a base op still panics.
- ONNX importer maps `Sigmoid` to the real `OpType::Sigmoid`; do not regress this into `Relu`.
- GPU backend supports the CNN subset plus `Erf, Gelu, Softmax` and batched `MatMul`. `LayerNorm, Conv3D, Transpose, Split` and grouped Conv2D remain CPU-only. Quantized/Winograd graphs fail on GPU by design.
- ONNX softmax and LayerNorm use axis-to-end normalization; both CPU and GPU softmax subtract the row maximum before exponentiation.
- SIMD (`src/simd.rs`, `wide` f32x8) and the scalar reference share the **same chunked-8 summation order** — never "optimize" one without the other or `test_simd` bit-exactness breaks. `rayon` `par_iter` only when `numel > 64K`.
- GPU test `gpu_matches_cpu_on_mnist` is skipped when no adapter — not a real failure.
- mnist e2e goldens (`test_mnist.rs`) were captured from ONNX Runtime; treat them as immutable ground truth.
- Quantization/fusion/winograd goldens and tolerances live in `PLAN_MATH.md` (repo root, untracked) — check it before changing tolerances (e.g. quantized mnist validates top-5 index + |Δlogit| ≤ 0.15, not 1e-2).
- Test CWD is the crate dir; the mnist fixture is found by walking up to the repo root (`tests/models/mnist-8.onnx`) — keep that pattern in new tests.
- Debug builds are slow for the brute-force convs: use small configs in tests (e.g. unet2d tests use `base_c 8, 128x128`), not the defaults.
- `.gitignore` excludes `docs/`, `.agents/`, `PLAN.md`, `PLAN_RUST.md`, `PLAN_MATH.md`, `results/` — planning docs/artifacts live untracked on disk; README.md is tracked.
- New ops/architectures should be registered in `architecture_registry.rs` (`fujin-cli unet2d` is the built-in demo).
- Educational explanations and small hand-worked examples belong in `docs/AI_CONCEPTS.md`; every new op should add a formula, shape example, golden vector and focused test.
- GUI (`crates/fujin-gui`): keep `FujinApp` logic free of egui types (testable windowless); egui 0.36 `WidgetVisuals` has no `focused` field (use `active`). CI Linux needs X11 packages for eframe link (already in `.github/workflows/ci.yml`).

## Docs (untracked but on disk)

- `docs/DEVELOPER_GUIDE.md` — where to touch for each change type
- `docs/ROADMAP.md` / `PLAN.md` — phase status and next steps
- `PLAN_MATH.md` — the math spec + golden vectors behind the Fase 2 passes
