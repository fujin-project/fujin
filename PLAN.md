# Plan: Fase 1 — MNIST Ponta a Ponta + CLI + Documentação

## Summary
Fechar a Fase 1 do roadmap fazendo `mnist-8.onnx` executar de ponta a ponta no CPU backend,
adicionando `Reshape`, `MatMul`, tratamento de `auto_pad`, shape inference pós-importação,
CLI `fujin-cli run` e teste de integração comparativo contra ONNX Runtime.
Ao final, produzir documentação expositiva em português para desenvolvedores e pesquisadores.

## Author
Planejado por Fujin Team. Implementado como parte do ciclo de desenvolvimento.

## System Impact

### O que muda

- **IR**: `OpType::Reshape` passa a ser um operador reconhecido.
- **Shape inference**: funções `infer_shape_reshape` e `infer_shape_matmul`.
- **Reference ops**: `reference::reshape` e `reference::matmul`.
- **Backend CPU**: dispatch para `Reshape` e `MatMul`.
- **Importer**: mapeamento de `Reshape`, resolução de `auto_pad`,
   inferência de shapes pós-importação, atributos string.
- **CLI**: novo executável `fujin-cli` com subcomando `run`.
- **Testes**: integração MNIST comparando Fujin vs ONNX Runtime.

### Source of truth

Antes: IR com shapes placeholder {1} para tensores intermediários.
Depois: shapes derivados corretamente via shape inference na importação.
ONNX Runtime → verdade numérica no teste de integração.

### Invariantes novas

1. Todo tensor intermediário tem shape correto antes da execução.
2. `auto_pad` é resolvido na importação, ops de ref só veem `padding` explícito.
3. `Reshape` extrai shape de initializer ONNX para atributo da node.
4. `max_pool_2d` faz reshape do output internamente (como os demais ops).

## Changes

### 1. IR
- `src/core/ir/node.h`: +`Reshape` no enum `OpType`
- `src/core/ir/shape_inference.h`: +`infer_shape_reshape`, +`infer_shape_matmul`
- `src/core/ir/shape_inference.cpp`: implementar ambas + fix `compute_conv_output`

### 2. Reference ops
- `src/core/ops/reference/reference_ops.h`: +`reshape`, +`matmul`
- `src/core/ops/reference/reference_ops.cpp`: implementar ambas
- `src/core/ops/reference/max_pool.cpp`: +`output.reshape(...)` no início de `max_pool_2d`

### 3. Backend CPU
- `src/core/backend/cpu_backend.cpp`: +`Reshape` e `MatMul` em `supports()`/`execute()`

### 4. ONNX Importer
- `src/core/backends/onnxruntime_interop/onnx_importer.cpp`:
  - String attrs
  - Map `Reshape`
  - Extrair shape de initializer para attr
  - `auto_pad` resolution em shape inference
  - Shape inference pass ao final

### 5. CLI
- `src/cli/main.cpp` (novo): `fujin-cli run <modelo.onnx>`
- `src/CMakeLists.txt`: target `fujin-cli`, opção `FUJIN_BUILD_CLI`

### 6. Teste de integração
- `tests/backends/test_mnist_end_to_end.cpp` (novo): Fujin vs ONNX Runtime

### 7. Documentação
- `docs/HOW_EXECUTION_WORKS.md` (novo): público desenvolvedor
- `docs/RESEARCH_DESIGN_NOTES.md` (novo): público pesquisador
- `docs/MNIST_WALKTHROUGH.md` (novo): tutorial narrativo
- `docs/GLOSSARY.md` (novo): vocabulário de termos
- `docs/features_walkthrough.md`: atualizar com novos ops, CLI, teste

## Verification

```powershell
.\scripts\build_windows.ps1
ctest --test-dir build\msvc-release --output-on-failure
.\build\msvc-release\fujin-cli run tests\models\mnist-8.onnx
```
Todos os 6 testes antigos passam. `test_mnist_end_to_end` passa.
CLI imprime top-5 logits sem crash.
