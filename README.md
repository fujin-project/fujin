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
fujin-cli bench tests\models\mnist-8.onnx --runs 20
fujin-cli optimize tests\models\mnist-8.onnx --passes prune:0.5,fuse,quantize --bench-runs 20 --report json --report-path results/mnist.json
cargo run -p fujin-gui
```

> `run` executa um modelo ONNX (backend CPU por padrão; `--backend gpu` usa o
> backend wgpu com compute shaders); `unet2d` visualiza o grafo UNet2D built-in
> completo (operação por operação, com shapes). `bench` mede latência mediana e
> PePR; `optimize` aplica o pipeline de passes (prune → fuse → quantize →
> int8_kernel → winograd), valida paridade numérica por pass e reporta speedup +
> PePR em JSON (`results/` é gitignored). `cargo run -p fujin-gui` abre a GUI
> desktop (eframe/egui): carregar/inspecionar modelo, rodar inferência, aplicar
> passes e fazer benchmark. A GUI permite selecionar Português (pt-BR) ou English
> (English é o padrão); a escolha fica persistida entre sessões.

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

**Esperado:** todas as suítes passam — **66 testes em 25 suítes** (`cargo test`),
incluindo o `execute_mnist_end_to_end` (executa o `mnist-8.onnx` de ponta a ponta
no backend CPU e valida os 10 outputs contra ground truth do ONNX Runtime,
tolerância 1e-4), o `gpu_matches_cpu_on_mnist` (backend GPU wgpu vs CPU, mesmo
mnist — pulado se não houver adaptador), as regressões de shapes (`auto_pad`
SAME, pads assimétricos, `output_padding`, `Reshape` com `-1` e `Mul` com
broadcasting) e as suítes das Fases 2 e 3 (`test_simd`, `test_quantization`,
`test_fusion`, `test_pruning`, `test_winograd`, `test_bench` em `fujin-core`, e
`logic_smoke` em `fujin-gui`).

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
| Operações FP32 em CPU | CNN e Transformer: `Conv2D/Conv3D`, `ConvTranspose2D`, `BatchNorm`, `Relu`, `Sigmoid`, `Erf`, `Gelu`, `Softmax`, `LayerNorm`, `Add`, `Mul`, `MatMul` batched, `Transpose`, `Split`, `Reshape`, `Concat`, pooling e classificação |
| Shapes fiéis ao ONNX | `auto_pad` (SAME_UPPER/SAME_LOWER), `pads` assimétricos `[t,l,b,r]`, `dilations`, `output_padding`, `Reshape` com `-1`/`0`, `ceil_mode` de MaxPool |
| Mul com broadcasting | Multiplicação element-wise numpy-style (presente no `mnist-8.onnx`) |
| CLI | `fujin-cli run <model.onnx>` (input parametrizável via `--shape`/`--fill`) e `fujin-cli unet2d` (visualização do grafo UNet2D completo) |
| UNet2D built-in | `build_unet2d(in, out, base, height, width)` com resolução parametrizada e input marcado no grafo |
| Execução segura | Nodo não-suportado pelo backend agora **falha com erro explícito** (nunca mais resultado errado silencioso) |
| Backend GPU (wgpu) | `fujin-cli run --backend gpu` executa kernels WGSL para ops elementares, `Softmax`, `Erf`, `Gelu` e `MatMul` batched (Vulkan/DX12/Metal); outputs validados contra CPU |
| Toolchain Rust | Workspace cargo (`fujin-core`, `fujin-onnx`, `fujin-gpu`, `fujin-cli`); sem vcpkg/CMake/MSVC; deps via crates.io + `Cargo.lock`; import ONNX via `prost` (sem runtime C++) |

### ✅ Entregue hoje (v0.2.0 — Fases 2, 3 e 4)

| Capacidade | O que significa na prática |
|---|---|
| Infraestrutura de passes | `trait Pass` + `PassManager` + `run_pipeline` em `fujin-core::passes`; pipeline backend-aware |
| IR dtype-aware | `QuantizeLinear` / `DequantizeLinear` como ops; tensores INT8 com accessors `data_int8*` e `Tensor::int8` |
| SIMD + paralelismo CPU | `wide` (AVX2 f32x8) + `rayon` (numel > 64K) em relu/add/mul/matmul/conv2d; soma chunked-8 com paridade bit a bit com o caminho escalar |
| Quantização PTQ dinâmica | `QuantizationPass` (pesos constantes → INT8 + Q/DQ; ativações com scale runtime, sem calibração) + `Int8KernelPass` (colapsa `Q → Conv/MatMul → DQ` em kernel i8×i8→i32) |
| Fusão | `FusionPass` — BN fold (`w' = w·γ/√(σ²+ε)`, `b' = (b−μ)·γ/√(σ²+ε)+β`), absorção de bias-Add e ConvReLU (`FusedConvRelu`, também na GPU via WGSL) |
| Pruning | `PruningPass` não-estruturado por magnitude (percentil, sparsity por camada) |
| Winograd | `WinogradPass` F(2,3) (`U=G·g·Gᵀ`, `V=Bᵀ·d·B`, `Y=Aᵀ·M·A`), `WinogradConv2D` CPU-only, paridade vs conv direto tol 1e-4 |
| ExperimentRunner / PePR | `fujin-cli bench` e `optimize` (latência mediana, peak_tensor_bytes, `pepr = accuracy/(latency·mem·energy)`, energia = TDP×latência, default 65W); relatórios JSON em `results/` |
| GUI Desktop | `crates/fujin-gui` (eframe/egui 0.36): carregar ONNX/UNet2D, inspecionar grafo node-a-node, rodar inferência (CPU/GPU), aplicar passes com validação por pass, benchmark PePR + relatório JSON; lógica testável sem janela |
| Transformers e modelos híbridos | Builders determinísticos `resnet18`, `vit` e `swin`; atenção representada por operações primitivas do IR, sem kernel monolítico |
| Operações avançadas | `Conv3D`, `Conv2D groups>1`, `MatMul` batched/broadcast, `Transpose`, `Split`, `Softmax`, `LayerNorm`, `GELU`, `Erf` e `Sigmoid` correto no importer |
| Testes | Suítes de operações, builders, GPU e documentação matemática; execute `cargo test` para a contagem atual |

### 🔜 Próximos passos

| Roteiro | Status |
|---|---|
| CUDA FP16 / Tensor Cores (cudarc) | Não iniciado (opt-in futuro; base atual é wgpu, cross-vendor) |
| Bindings Python (PyO3) | Não iniciado |

**Limitações atuais conhecidas:** backend CPU é FP32-only para ops base (INT8
existe só no fluxo de quantização); grafo quantizado/winograd é **CPU-only**
(GPU executa o grafo FP32; a Executor falha com erro explícito);
`Conv3D`, LayerNorm, Transpose e Split são CPU-only; a GPU suporta um subconjunto
de ops e falha explicitamente para o restante; dims dinâmicas de `ValueInfoProto`
viram `1`. O importer ainda não cobre todos os operadores auxiliares de ONNX,
como `Gemm`, `Gather` e `Pad`.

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
  Passes de Otimização (fujin-core::passes)
  ├── Pruning       (poda por magnitude)
  ├── Fusion        (BN fold, absorção de Add, ConvReLU)
  ├── Quantization  (PTQ dinâmica QDQ: pesos INT8 + Q/DQ)
  ├── Int8Kernel    (colapsa Q→Conv/MatMul→DQ em kernel i8×i8→i32)
  └── Winograd      (F(2,3), CPU)
             │
             ▼
      Backends de Execução
   ├── CPU Backend (SIMD `wide`/AVX2 + `rayon`, CNN/Transformer + kernels INT8)
   ├── GPU Backend (wgpu compute WGSL: elementwise, pooling, conv, attention básica)
  └── CUDA (Futuro: FP16 / Tensor Cores via cudarc)
             │
             ▼
      Ferramentas de Usuário
  ├── fujin-cli (run / unet2d / bench / optimize)
   └── fujin-gui (GUI desktop eframe/egui)
```

## Aprender IA com o Fujin

O Fujin também é um laboratório didático. O guia [IA por dentro](docs/AI_CONCEPTS.md)
acompanha cada ideia com uma fórmula, shapes concretos e o caminho até o código:

```text
imagem [1,3,32,32]
  -> Conv2D: patches [1,16,4,4]
  -> Reshape/Transpose: tokens [1,16,16]
  -> MatMul QK^T / sqrt(d)
  -> Softmax: probabilidades de atenção
  -> MatMul V: mistura os tokens
```

Para explorar sem um modelo externo:

```powershell
cargo run -p fujin-cli -- optimize --arch resnet18
cargo run -p fujin-cli -- optimize --arch vit
cargo run -p fujin-cli -- optimize --arch swin
```

Os builders usam pesos pequenos e determinísticos de propósito: o objetivo é
permitir estudar o grafo e os shapes, não fingir que são checkpoints treinados.
