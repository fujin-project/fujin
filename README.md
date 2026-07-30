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

## Checklist rápida para executar

Se você acabou de clonar o repositório, siga este caminho na ordem abaixo:

- [ ] Abrir o projeto no VS Code ou em um PowerShell comum.
- [ ] Garantir que CMake, Ninja, MSVC Build Tools e Windows SDK estejam instalados.
- [ ] Carregar o ambiente do MSVC com `. .\\scripts\\enter_vcvars.ps1`.
- [ ] Configurar o projeto com `cmake --preset windows-msvc-ninja-release`.
- [ ] Compilar com `cmake --build --preset windows-msvc-ninja-release`.
- [ ] Executar o binário de verificação com `.\\build\\msvc-release\\fujin_env_check.exe`.
- [ ] Rodar os testes com `ctest --test-dir build\\msvc-release --output-on-failure`.

Se preferir o fallback Visual Studio 2022, use:

- [ ] `cmake --preset windows-vs2022-x64`
- [ ] `cmake --build --preset windows-vs2022-x64 --config Release`
- [ ] `.\\build\\vs2022\\Release\\fujin_env_check.exe`

Para validação no Linux/WSL2:

- [ ] `./scripts/build_wsl.sh wsl-gcc-release`
- [ ] `./build/wsl-gcc-release/fujin_env_check`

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