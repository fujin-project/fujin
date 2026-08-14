# Build do Fujin

O Fujin é 100% Rust. Build, testes e lint usam apenas o toolchain cargo
(`rustup`). Não há CMake, vcpkg ou MSVC.

---

## Pré-requisitos

1. **Rust** (`rustup`): `https://rustup.rs` — ou `winget install Rustlang.Rustup` (Windows)
2. **protoc** (gerador do parse ONNX via `prost`):
   - Linux: `sudo apt install protobuf-compiler` (ou dnf/pacman)
   - Windows: o `setup.ps1` baixa automaticamente para `tools/protoc/`; o
     `build.rs` usa esse binário, ou o `protoc` do PATH

## Setup completo (um comando)

**Windows:**

```powershell
.\setup.ps1
```

**Linux:**

```bash
./setup.sh
```

Faz tudo em ordem: instala pré-requisitos (rustup + protoc), compila em Release,
roda os testes e instala o `fujin-cli` (em `~\.cargo\bin` no Windows,
`~/.cargo/bin` no Linux).

## Build, teste e lint

```powershell
cargo build --release           # build Release
cargo test                      # 28 testes / 15 suítes (inclui e2e mnist e GPU)
cargo clippy --all-targets -- -D warnings
cargo fmt --check
```

## Execução

```powershell
cargo run -p fujin-cli -- run tests\models\mnist-8.onnx            # backend CPU
cargo run -p fujin-cli -- run tests\models\mnist-8.onnx --backend gpu   # backend GPU (wgpu)
cargo run -p fujin-cli -- unet2d --base-c 8 --height 128 --width 128
cargo run -p fujin-cli --bin env_check
```

## Estrutura do workspace

```
Cargo.toml              # workspace (fujin-core, fujin-onnx, fujin-gpu, fujin-cli)
crates/fujin-core/      # IR (graph/node/tensor), shape inference, ops reference, backends CPU, UNet2D, registry
crates/fujin-onnx/      # import ONNX via prost (proto vendored em proto/onnx.proto3)
crates/fujin-gpu/       # backend GPU via wgpu (kernels WGSL: Relu, Add, MaxPool, Conv2D, MatMul, Reshape)
crates/fujin-cli/       # fujin-cli (clap) + env_check
proto/onnx.proto3       # schema ONNX (gerado em build time por prost-build)
tools/protoc/           # protoc baixado (Windows, gitignored)
tests/models/           # fixtures (mnist-8.onnx)
```

## Instalação do CLI

```powershell
cargo install --path crates/fujin-cli --root "$env:USERPROFILE\.cargo" --locked
```

## Backend GPU (wgpu)

O backend GPU executa os ops `Relu`, `Add` (com broadcast), `MaxPool2D`, `Conv2D`,
`MatMul` e `Reshape` em compute shaders WGSL. Sem dependência de toolchain CUDA;
usa Vulkan/DX12/Metal via wgpu. É selecionado com `--backend gpu` e valida os
mesmos outputs do backend CPU (tolerância 1e-4) no teste
`gpu_matches_cpu_on_mnist`. Se não houver adaptador, o teste é pulado.

## CI (GitHub Actions)

`.github/workflows/ci.yml` roda `cargo fmt --check`, `cargo clippy -D warnings`,
`cargo build --release` e `cargo test` em **ubuntu-latest** e **windows-latest**
(instalando `protobuf-compiler`/`protoc` no runner).
