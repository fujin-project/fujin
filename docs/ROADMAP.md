# Fujin Implementation Roadmap & Plano de Ação

Este documento acompanha o estado atual de implementação e o planejamento por fases do desenvolvimento da engine **Fujin**.

---

## Estado Atual de Implementação

| Componente | Estado | Observações |
|---|---|---|
| IR (`Graph` / `Node` / `Tensor`) | Não iniciado | Prioridade absoluta (Fase 0) |
| `ArchitectureRegistry` | Não iniciado | Depende do IR |
| `ops/conv` (Conv2D / Conv3D / Separable) | Não iniciado | Fase 1 |
| `ops/attention` (Window / MultiHead) | Não iniciado | Fase 4 |
| Backend CPU (AVX2 / OpenMP) | Não iniciado | Fase 1 |
| Backend CUDA (Turing FP16/INT8) | Não iniciado | Fase 1 |
| `onnxruntime_interop` | Não iniciado | Import/Export |
| `passes/QuantizationPass` | Não iniciado | Fase 2 |
| `passes/PruningPass` | Não iniciado | Fase 2 |
| App Desktop (Dear ImGui) | Não iniciado | Fase 3 |
| CLI (`fujin-cli`) | Não iniciado | Fase 3 |
| Benchmarks de Referência | Não iniciado | Requisito para claims públicos |

---

## Fases de Desenvolvimento

```text
Fase 0: Fundação da Engine (IR Base)
  └── Graph, Node, Tensor, CMake, CI, Testes Unitários de Grafo

Fase 1: Primeira Arquitetura Completa + Backends
  └── ResNet/UNet 2D, Backend CPU funcional, Backend CUDA básico, Import ONNX

Fase 2: Passes de Otimização & ExperimentRunner
  └── QuantizationPass (INT8), PruningPass, Relatórios PePR comparativos

Fase 3: Ferramentas do Usuário (CLI + GUI Desktop)
  └── fujin-cli, App Desktop ImGui, Empacotamento CPack (.exe / .AppImage)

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
