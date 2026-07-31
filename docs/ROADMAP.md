# Fujin Implementation Roadmap & Plano de Ação

Este documento acompanha o estado atual de implementação e o planejamento por fases do desenvolvimento da engine **Fujin**.

---

## Estado Atual de Implementação

| Componente | Estado | Observações |
|---|---|---|
| IR (`Graph` / `Node` / `Tensor`) | ✅ Implementado | `src/core/ir/` — shape inference, top-sort, DCE |
| `ArchitectureRegistry` | ✅ Implementado | `src/core/architectures/architecture_registry.cpp` |
| `ops/reference` (Conv2D, MaxPool, MatMul, ...) | ✅ Implementado | `src/core/ops/reference/` — FP32, NCHW; sem Conv3D/Separable |
| `ops/attention` (Window / MultiHead) | Não iniciado | Fase 4 |
| Backend CPU (referência FP32) | ✅ Implementado | `src/core/backend/cpu_backend.cpp` (sem AVX2/OpenMP ainda) |
| Backend CUDA (Turing FP16/INT8) | ⚠️ Esqueleto | Compila com `FUJIN_ENABLE_CUDA=ON`; execução não completa |
| `onnxruntime_interop` (import ONNX) | ✅ Implementado | `ONNXImporter` — parse `.onnx` via protobuf |
| Export ONNX | Não iniciado | Futuro |
| `passes/QuantizationPass` | Não iniciado | Fase 2 |
| `passes/PruningPass` | Não iniciado | Fase 2 |
| App Desktop (Dear ImGui) | Não iniciado | Fase 3 |
| CLI (`fujin-cli`) | ✅ Implementado | `src/cli/main.cpp` — `fujin-cli run <model.onnx>` |
| UNet2D built-in | ✅ Implementado | `src/core/architectures/unet2d.cpp` |
| Build Windows (MSVC + Ninja + vcpkg) | ✅ Implementado | `scripts/` — auto-instalação e instalação do CLI |
| Benchmarks de Referência | Não iniciado | Requisito para claims públicos |

---

## Fases de Desenvolvimento

```text
Fase 0: Fundação da Engine (IR Base)              ✅ Concluída
  └── Graph, Node, Tensor, CMake, CI, Testes Unitários de Grafo

Fase 1: Primeira Arquitetura Completa + Backends  ✅ Concluída (parcial: CPU; CUDA esqueleto)
  └── ResNet/UNet 2D, Backend CPU funcional, Backend CUDA básico, Import ONNX

Fase 2: Passes de Otimização & ExperimentRunner
  └── QuantizationPass (INT8), PruningPass, Relatórios PePR comparativos

Fase 3: Ferramentas do Usuário (CLI + GUI Desktop)  ⏳ Em andamento
  └── fujin-cli ✅, App Desktop ImGui, Empacotamento CPack (.exe / .AppImage)

Fase 4: Transformers & Modelos Híbridos
  └── Vision Transformer (ViT), Swin Window Attention, Validação da abstração do IR
```

---

## Ciclo de Dogfooding e Validação

Para cada nova funcionalidade desenvolvida, o ciclo obrigatorio de validação consiste em:

1. **Teste Unitário Isolado:** Validação da operação/pass com tensores conhecidos.
2. **Teste de Integração no Grafo:** Validação do comportamento dentro de um DAG completo.
3. **Benchmark de Regressão:** Verificação do impacto no tempo de execução e memória no hardware baseline.
4. **Uso via CLI:** Validação da experiência de linha de comando (`fujin run / optimize`).
5. **Uso via GUI Desktop:** Visualização e validação interativa.

---

## Marcos de Confiança do Projeto (Milestones)

- **M1:** Executar `fujin run` em um modelo ONNX real em CPU/GPU sem erros.
- **M2:** Aplicar `QuantizationPass` em duas arquiteturas diferentes (ex: ResNet e U-Net) com speedup mensurável.
- **M3 (Marco Crucial):** Utilizar o Fujin para acelerar um pipeline real em produção ou pesquisa prática.
- **M4:** Conseguir adicionar uma nova arquitetura seguindo apenas a documentação interna (`docs/how_to_add_architecture.md`).
- **M5:** Lançamento da versão beta para colaboradores externos.
