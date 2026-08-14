<p align="center">
  <img src="fujin.png" alt="Fujin Project Logo" width="400">
</p>

# Fujin ⚡

> An Open Source Research & Execution Engine for Efficient Computer Vision on Consumer Hardware

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Core](https://img.shields.io/badge/Core-Rust-blue.svg)]()
[![CI](https://img.shields.io/badge/CI-GitHub%20Actions-blue.svg)]()
[![Status](https://img.shields.io/badge/Status-Early%20Development-orange.svg)]()

---

## O que é o Fujin?

O **Fujin** é uma *engine* open-source voltada para **pesquisa, otimização e execução de pipelines de Visão Computacional**. Seu objetivo é tornar arquiteturas como CNNs (2D/3D), U-Nets, Vision Transformers (ViT) e modelos híbridos significativamente mais rápidas, leves e eficientes em termos energéticos e computacionais.

O Fujin **não** é um framework de treinamento geral (não substitui o PyTorch ou TensorFlow). Em vez disso, é uma infraestrutura de inferência e pesquisa que investiga como executar modelos de percepção visual consumindo menos memória, energia e operações.

Na mitologia japonesa, **Fujin** é o deus dos ventos — simbolizando a velocidade e fluidez que o projeto busca trazer para o processamento de imagens.

---

## Documentação

| Guia | Público | Conteúdo |
|---|---|---|
| [📖 Guia do Usuário](docs/USER_GUIDE.md) | Usuário final | Instalar, usar o `fujin-cli`, executar modelos ONNX |
| [🔧 Guia do Desenvolvedor](docs/DEVELOPER_GUIDE.md) | Desenvolvedor | Build, testes, estrutura do código, onde mexer |
| [🏗️ Build detalhado](docs/build.md) | Desenvolvedor | Build cargo, GPU (wgpu), CI, formatação |

---

## Quick Start (Windows)

### 1. Setup completo — um único comando

```powershell
.\setup.ps1
```

Isso faz tudo, em ordem:

1. Instala os pré-requisitos (rustup e protoc — com sua confirmação)
2. Compila o Fujin (Release) via `cargo build --release`
3. Roda os testes via `cargo test`
4. Instala o `fujin-cli` em `~\.cargo\bin`

### 2. Verificar

```powershell
fujin-cli --help
fujin-cli run tests\models\mnist-8.onnx
fujin-cli run tests\models\mnist-8.onnx --shape 1,1,28,28 --fill 0.5
fujin-cli run tests\models\mnist-8.onnx --backend gpu
fujin-cli unet2d --base-c 8 --height 128 --width 128
```

> `run` executa um modelo ONNX (backend CPU por padrão; `--backend gpu` usa o
> backend wgpu com compute shaders); `unet2d` visualiza o grafo UNet2D built-in
> completo (operação por operação, com shapes).

### Opções do setup

| Comando | O que faz |
|---|---|
| `.\setup.ps1` | Fluxo completo (prereqs + build + testes + instalar CLI) |
| `.\setup.ps1 -SkipInstall` | Build sem instalar no PATH |
| `.\setup.ps1 -SkipTests` | Pula os testes |
| `.\setup.ps1 -SkipPrereqs` | Não instala ferramentas (usa as existentes) |
| `.\setup.ps1 -Debug` | Build Debug |

### Testes

```powershell
cargo test
```

**Esperado:** todas as suítes passam, incluindo o `execute_mnist_end_to_end`
(executa o `mnist-8.onnx` de ponta a ponta no backend CPU e valida os 10 outputs
contra ground truth do ONNX Runtime, tolerância 1e-4), o `gpu_matches_cpu_on_mnist`
(backend GPU wgpu vs CPU, mesmo mnist — pulado se não houver adaptador) e as
regressões de shapes (`auto_pad` SAME, pads assimétricos, `output_padding`,
`Reshape` com `-1` e `Mul` com broadcasting).

> **Sobre o ONNX Runtime:** a aplicação (lib + CLI) não usa ONNX Runtime. O
> ground truth numérico do teste de mnist foi capturado com ORT apenas na fase
> de validação da migração.

---

## Quick Start (Linux)

### 1. Setup completo — um único comando

```bash
./setup.sh
```

Equivalente ao Windows: instala pré-requisitos (rustup + protobuf-compiler via
apt/dnf/pacman), compila, roda testes e instala o `fujin-cli` em `~/.cargo/bin`.

| Comando | O que faz |
|---|---|
| `./setup.sh` | Fluxo completo |
| `./setup.sh --skip-install` | Build sem instalar |
| `./setup.sh --skip-tests` | Pula os testes |
| `./setup.sh --skip-prereqs` | Não instala pacotes do sistema |

---

## Build detalhado

Veja o [Guia do Desenvolvedor](docs/DEVELOPER_GUIDE.md) e [`docs/build.md`](docs/build.md):
- Build passo a passo (`cargo build`/`cargo test`/`cargo clippy`/`cargo fmt`)
- Estrutura do workspace (crates), CI no GitHub Actions
- Protoc (necessário para gerar o parse do ONNX via `prost`)

---

## Missão e Filosofia

1. **Acessibilidade Real de Hardware:** O Fujin é projetado e validado especificamente para rodar bem em hardware de consumo (CPUs populares, GPUs de entrada/intermediárias).
2. **Pesquisa Rastreável e Reprodutível:** Toda otimização é acompanhada de benchmarks transparentes analisando a métrica **PePR** (*Performance per Resource* — VRAM, RAM, FLOPs, Latência vs. Acurácia).
3. **Representação Intermediária Própria (IR):** Modelos não são tratados como código engessado, mas sim como Grafos Computacionais genéricos operados por passes de otimização compostos e reutilizáveis.

---

## Valor Entregue Hoje vs. Roteiro Futuro

> Princípio editorial do repositório: o README documenta **somente o que está
> implementado e testado hoje**, e separa explicitamente o que é promessa futura.

### ✅ Entregue hoje (v0.0.1)

| Capacidade | O que significa na prática |
|---|---|
| IR próprio (`Graph` / `Node` / `Tensor`) | Grafo acíclico, ordenação topológica, shape inference e eliminação de código morto |
| Import ONNX | `fujin-cli run model.onnx` executa um modelo ONNX real (validado com `mnist-8.onnx`) |
| 16 operações FP32 em CPU | `Relu, Add, Mul, MaxPool, Conv2D, ConvTranspose2D, BatchNorm, Concat, GlobalAvgPool, Flatten, Linear, Reshape, MatMul` (+ `Input, Constant, Unknown`) |
| Shapes fiéis ao ONNX | `auto_pad` (SAME_UPPER/SAME_LOWER), `pads` assimétricos `[t,l,b,r]`, `dilations`, `output_padding`, `Reshape` com `-1`/`0`, `ceil_mode` de MaxPool |
| Mul com broadcasting | Multiplicação element-wise numpy-style (presente no `mnist-8.onnx`) |
| CLI | `fujin-cli run <model.onnx>` (input parametrizável via `--shape`/`--fill`) e `fujin-cli unet2d` (visualização do grafo UNet2D completo) |
| UNet2D built-in | `build_unet2d(in, out, base, height, width)` com resolução parametrizada e input marcado no grafo |
| Execução segura | Nodo não-suportado pelo backend agora **falha com erro explícito** (nunca mais resultado errado silencioso) |
| Testes | **28 testes passando** (`cargo test`, 15 suítes), incluindo regressões criadas para cada bug corrigido e ground truth numérico validado contra ONNX Runtime (tolerância 1e-4) |
| Toolchain Rust | Workspace cargo (`fujin-core`, `fujin-onnx`, `fujin-gpu`, `fujin-cli`); sem vcpkg/CMake/MSVC; deps via crates.io + `Cargo.lock`; import ONNX via `prost` (sem runtime C++) |
| Backend GPU (wgpu) | `fujin-cli run --backend gpu` executa `Relu, Add, MaxPool, Conv2D, MatMul, Reshape` em compute shaders WGSL (Vulkan/DX12/Metal); outputs validados contra o backend CPU (tolerância 1e-4) |

### 🔜 Prometido no roteiro (ainda não implementado)

| Roteiro | Status |
|---|---|
| SIMD AVX2 no backend CPU | Não iniciado |
| Quantização INT8/FP16, pruning, fusão de operadores, Winograd | Não iniciado (Fase 2 do `docs/ROADMAP.md`) |
| CUDA FP16 / Tensor Cores (cudarc) | Não iniciado (opt-in futuro; base atual é wgpu, cross-vendor) |
| ViT / atenção, Conv3D, MatMul > 2D, convoluções com `groups>1` | Não iniciado |
| Benchmarks PePR públicos | Não iniciado |
| GUI Desktop, bindings Python (PyO3) | Não iniciado |

**Limitações atuais conhecidas:** backend CPU é FP32-only e NCHW; `MatMul` 2D;
`GlobalAvgPool`/`Flatten` assumem rank 4; dims dinâmicas de `ValueInfoProto` viram `1`.

---

## Hardware Baseline de Referência

Todo o desenvolvimento e benchmarking do Fujin usam como piso mínimo a seguinte máquina de consumo:
- **CPU:** AMD Ryzen 5 5500 (6c/12t, suporte a AVX2 / FMA3)
- **GPU:** NVIDIA GeForce RTX 2060 Super (8 GB VRAM GDDR6, Turing Tensor Cores)
- **RAM:** 16 GB DDR4
- **OS:** Linux (Ubuntu via WSL2 / Nativo)

> *Se uma técnica só atinge alto desempenho em GPUs de datacenter (A100/H100) e falha no hardware baseline, ela não atende ao critério primordial de acessibilidade do Fujin.*

---

## Arquitetura Resumida

```text
Entrada (ONNX / Código / Modelo)
             │
             ▼
      IR do Fujin (Graph / Node / Tensor)
             │
             ▼
  Passes de Otimização Transversais
  ├── Quantização (INT8 / FP16)
  ├── Poda Estrutural (Pruning)
  ├── Fusão de Operadores (Kernel / Graph Fusion)
  └── Convoluções Fatoradas & Winograd
             │
             ▼
      Backends de Execução
  ├── CPU Backend (AVX2 / SIMD / OpenMP)
  ├── CUDA Backend (FP16 / Tensor Cores)
  └── Interop ONNX Runtime / TVM (Futuro)
```
