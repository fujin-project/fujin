<p align="center">
  <img src="fujin.png" alt="Fujin Project Logo" width="400">
</p>

# Fujin ⚡

> An Open Source Research & Execution Engine for Efficient Computer Vision on Consumer Hardware

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Core](https://img.shields.io/badge/Core-C%2B%2B20-blue.svg)]()
[![Python](https://img.shields.io/badge/Python-3.10%2B-green.svg)]()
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
| [🏗️ Build detalhado](docs/build.md) | Desenvolvedor | Presets, CUDA, WSL, dependências, formatação |

---

## Quick Start (Windows)

### 1. Setup completo — um único comando

```powershell
.\setup.ps1
```

Isso faz tudo, em ordem:

1. Instala os pré-requisitos (MSVC Build Tools, CMake, Ninja, Git, vcpkg — com sua confirmação)
2. Compila o Fujin (Release)
3. Roda os testes
4. Instala o `fujin-cli` no PATH

### 2. Verificar

```powershell
fujin-cli --help
fujin-cli run tests\models\mnist-8.onnx
```

### Opções do setup

| Comando | O que faz |
|---|---|
| `.\setup.ps1` | Fluxo completo (prereqs + build + testes + instalar CLI) |
| `.\setup.ps1 -SkipInstall` | Build sem instalar no PATH |
| `.\setup.ps1 -SkipTests` | Pula os testes |
| `.\setup.ps1 -SkipPrereqs` | Não instala ferramentas (usa as existentes) |
| `.\setup.ps1 -Debug` | Build Debug |
| `.\setup.ps1 -WithOnnxTests` | Habilita testes de comparação com ONNX Runtime (1º build lento) |

### Testes

```powershell
ctest --test-dir build\msvc-release --output-on-failure
```

**Esperado:** 6/7 testes passam. O teste `test_mnist_end_to_end` falha com
exceção limpa — é uma limitação conhecida, não um crash.

> **Sobre o ONNX Runtime:** a aplicação (lib + CLI) não usa ONNX Runtime. Ele só é
> necessário para o teste de comparação `CompareWithONNXRuntime`, que é **opcional**
> e compilado apenas com `.\setup.ps1 -WithOnnxTests`
> (primeiro build demora — compila o runtime do source).

---

## Quick Start (Linux)

### 1. Setup completo — um único comando

```bash
./setup.sh
```

Equivalente ao Windows: instala pré-requisitos (via apt/dnf/pacman), clona o
vcpkg, compila, roda testes e instala o `fujin-cli` em `~/.local/bin`.

| Comando | O que faz |
|---|---|
| `./setup.sh` | Fluxo completo |
| `./setup.sh --skip-install` | Build sem instalar |
| `./setup.sh --skip-tests` | Pula os testes |
| `./setup.sh --skip-prereqs` | Não instala pacotes do sistema |
| `./setup.sh --clang` | Usa Clang em vez de GCC |

---

## Build detalhado

Veja o [Guia do Desenvolvedor](docs/DEVELOPER_GUIDE.md) e [`docs/build.md`](docs/build.md):
- Build passo a passo
- Presets disponíveis (MSVC + Ninja, VS Generator, WSL)
- Testes, formatação e lint
- CUDA opcional
- VS Code setup

---

## Instalação manual (sem auto-instalação)

Se preferir instalar as ferramentas manualmente:

```powershell
# 1. MSVC Build Tools 2022 (requer admin)
winget install Microsoft.VisualStudio.2022.BuildTools --override "--wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"

# 2. CMake, Ninja, Git
winget install Kitware.CMake Ninja-build.Ninja Git.Git

# 3. vcpkg
git clone https://github.com/microsoft/vcpkg.git "$env:LOCALAPPDATA\vcpkg"
& "$env:LOCALAPPDATA\vcpkg\bootstrap-vcpkg.bat"

# 4. Definir VCPKG_ROOT
$env:VCPKG_ROOT = "$env:LOCALAPPDATA\vcpkg"
# Opcional: permanente
[Environment]::SetEnvironmentVariable('VCPKG_ROOT', $env:VCPKG_ROOT, 'User')
```

---

## Missão e Filosofia

1. **Acessibilidade Real de Hardware:** O Fujin é projetado e validado especificamente para rodar bem em hardware de consumo (CPUs populares, GPUs de entrada/intermediárias).
2. **Pesquisa Rastreável e Reprodutível:** Toda otimização é acompanhada de benchmarks transparentes analisando a métrica **PePR** (*Performance per Resource* — VRAM, RAM, FLOPs, Latência vs. Acurácia).
3. **Representação Intermediária Própria (IR):** Modelos não são tratados como código engessado, mas sim como Grafos Computacionais genéricos operados por passes de otimização compostos e reutilizáveis.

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
