# Guia do Desenvolvedor do Fujin

Este guia é para quem vai **desenvolver** o Fujin: compilar, testar, entender a
estrutura do código e contribuir. Para apenas **usar** a aplicação, veja o
[Guia do Usuário](USER_GUIDE.md).

---

## 0. Desenvolvimento Rust (primário)

O Fujin é 100% Rust (workspace cargo). Sem CMake, vcpkg ou MSVC.

```powershell
cargo build --release            # build
cargo test                       # testes (28/15 suítes)
cargo clippy -- -D warnings      # lint
cargo fmt --check                # formatação
cargo run -p fujin-cli -- run tests\models\mnist-8.onnx   # e2e CPU
cargo run -p fujin-cli -- run tests\models\mnist-8.onnx --backend gpu  # e2e GPU
```

Estrutura:

```text
Cargo.toml            # workspace
crates/fujin-core/    # IR (types, tensor, node, graph, shape_inference), ops reference,
                      # backend CPU, unet2d, architecture_registry
crates/fujin-onnx/    # ONNXImporter via prost (proto/onnx.proto3 vendored)
crates/fujin-gpu/     # backend GPU via wgpu (compute WGSL)
crates/fujin-cli/     # fujin-cli (clap): run / unet2d + env_check
tests/models/         # fixtures (mnist-8.onnx)
```

Dependências de runtime: nenhuma além do próprio Rust. `protoc` é necessário
apenas em build time (Linux: pacote do sistema; Windows: `tools/protoc/`
baixado pelo `setup.ps1`).

---

## 1. Visão geral do repositório

```text
crates/fujin-core/src/
    types.rs              # DataType, Shape, Attr, AttrMap
    tensor.rs             # Tensor (buffer tipado, strides, reshape)
    node.rs               # OpType + Node (IR index-based: TensorId)
    graph.rs              # Graph (arena de nós/tensores, topo sort, DCE)
    shape_inference.rs    # infer_shape_* + parse_conv_attrs (SAME_UPPER/LOWER)
    reference_ops.rs      # ops de referência FP32 (conv2d, matmul, ...)
    max_pool.rs           # max_pool_2d
    cpu_backend.rs        # CpuBackend (trait Backend)
    backend.rs            # trait Backend (interface de execução)
    executor.rs           # Executor (topo sort + dispatch)
    unet2d.rs             # build_unet2d + build_unet2d_default
    architecture_registry.rs # registry de arquiteturas built-in
crates/fujin-gpu/src/
    lib.rs                # GpuBackend + shaders WGSL (Relu, Add, MaxPool, Conv2D, MatMul, Reshape)
crates/fujin-onnx/src/
    lib.rs                # importer ONNX (prost) -> Graph
crates/fujin-cli/src/
    main.rs               # fujin-cli (clap): run / unet2d
    bin/env_check.rs      # checagem do ambiente
```

## 2. Como o executor funciona

1. `Executor::prepare()` valida o grafo (sem ciclos).
2. `Executor::run()` obtém a ordem topológica e, para cada nodo, checa
   `backend.supports(node)` e executa `backend.execute(tensors, node)`.
3. `CpuBackend` despacha para as ops de referência; `GpuBackend` (fujin-gpu)
   despacha para compute shaders WGSL via wgpu.

## 3. Onde mexer

- **Nova op**: adicionar o variante em `OpType` (node.rs), a inferência de shape
  em `shape_inference.rs`, a implementação em `reference_ops.rs`/`max_pool.rs`,
  o dispatch em `cpu_backend.rs` (e `lib.rs` do fujin-gpu se for suportada no GPU).
- **Novo backend**: implementar `trait Backend` (backend.rs) e plugar no executor.
- **Testes**: `crates/fujin-core/tests/`, `crates/fujin-onnx/tests/`,
  `crates/fujin-gpu/tests/` (teste GPU é pulado sem adaptador).

## 4. Padrões do projeto

- IR index-based (`TensorId`/`NodeId`), sem ponteiros crus — evita a classe
  inteira de dangling pointers do design C++ original.
- `match` exaustivo sobre `OpType`: o compilador acusa ops não tratados.
- `cargo clippy --all-targets -- -D warnings` e `cargo fmt --check` são gates
  de CI.
- Paridade numérica com ONNX Runtime é validada no teste de mnist (golden com
  tolerância 1e-4).
