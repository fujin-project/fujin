# Fujin Implementation Roadmap & Plano de Ação

Este documento acompanha o estado atual de implementação e o planejamento por fases do desenvolvimento da engine **Fujin**.

---

## Estado Atual de Implementação

| Componente | Estado | Observações |
|---|---|---|
| IR (`Graph` / `Node` / `Tensor`) | ✅ Implementado | `crates/fujin-core/src/` (graph.rs, node.rs, tensor.rs, shape_inference.rs) — IR index-based, top-sort, DCE |
| `ArchitectureRegistry` | ✅ Implementado | `crates/fujin-core/src/architecture_registry.rs` |
| `ops/reference` (Conv2D, MaxPool, MatMul, ...) | ✅ Implementado | `crates/fujin-core/src/reference_ops.rs` + `max_pool.rs` — FP32, NCHW; inclui `Mul` com broadcasting, `auto_pad` SAME, pads `[t,l,b,r]`, `output_padding`, `Reshape -1/0`, `ceil_mode`; sem Conv3D/Separable |
| `ops/attention` (Window / MultiHead) | Não iniciado | Fase 4 |
| Backend CPU (referência FP32) | ✅ Implementado | `crates/fujin-core/src/cpu_backend.rs` (sem AVX2/rayon ainda); 12 ops |
| Backend GPU (wgpu) | ✅ Implementado | `crates/fujin-gpu/src/lib.rs` — kernels WGSL `Relu`/`Add`/`MaxPool2D`/`Conv2D`/`MatMul`/`Reshape`; validado contra CPU (tolerância 1e-4); cross-vendor (Vulkan/DX12/Metal), sem CUDA toolchain |
| Backend CUDA (Turing FP16/INT8) | Não iniciado | Futuro opt-in via `cudarc` (Tensor Cores) |
| `onnxruntime_interop` (import ONNX) | ✅ Implementado | `crates/fujin-onnx/src/lib.rs` — parse `.onnx` via `prost` (puro Rust) |
| Export ONNX | Não iniciado | Futuro |
| `passes/QuantizationPass` | Não iniciado | Fase 2 |
| `passes/PruningPass` | Não iniciado | Fase 2 |
| App Desktop (Dear ImGui) | Não iniciado | Fase 3 |
| CLI (`fujin-cli`) | ✅ Implementado | `crates/fujin-cli/src/main.rs` — `fujin-cli run <model.onnx> [--backend cpu\|gpu]` |
| UNet2D built-in | ✅ Implementado | `crates/fujin-core/src/unet2d.rs` |
| Build (Rust/cargo) | ✅ Implementado | Workspace cargo; `setup.ps1`/`setup.sh`; CI GitHub Actions (ubuntu+windows) |
| Benchmarks de Referência | Não iniciado | Requisito para claims públicos |

---

## Fases de Desenvolvimento

```text
Fase 0: Fundação da Engine (IR Base)              ✅ Concluída
  └── Graph, Node, Tensor, CI, Testes Unitários de Grafo

Fase 1: Primeira Arquitetura Completa + Backends  ✅ Concluída
  └── UNet2D, Backend CPU funcional, Backend GPU (wgpu), Import ONNX

Fase 2: Passes de Otimização & ExperimentRunner
  └── QuantizationPass (INT8), PruningPass, Relatórios PePR comparativos

Fase 3: Ferramentas do Usuário (CLI + GUI Desktop)  ⏳ Em andamento
  └── fujin-cli ✅, App Desktop (egui/ImGui), Empacotamento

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
