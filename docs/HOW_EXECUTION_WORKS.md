# Como a Execução Funciona no Fujin

Este documento explica o ciclo de vida completo de uma inferência no Fujin, desde o carregamento do modelo até a produção do resultado numérico. É voltado para **desenvolvedores** que precisam entender o fluxo interno.

## 1. Visão Geral

A execução de um modelo no Fujin segue 4 etapas:

```
Modelo ONNX (ou builder de arquitetura)
        │
        ▼
  [1] Import → Graph IR (Tensor / Node / Edge)
        │
        ▼
  [2] Validação → topological_sort / cycle detection
        │
        ▼
  [3] Shape Inference → corrige shapes de tensores intermediários
        │
        ▼
  [4] Execução → Executor → Backend → Reference Ops
```

## 2. Etapa 1: Importação (`ONNXImporter::load`)

**Arquivo:** `src/core/interop/onnx/onnx_importer.cpp`

O importador lê um arquivo `.onnx` usando a API protobuf do ONNX e constrói um grafo Fujin.

Passos internos:
1. **Parse protobuf** — `model.ParseFromIstream(&ifs)` carrega o modelo ONNX.
2. **Mapeamento de operadores** — A função `onnx_op_to_fujin()` traduz strings como `"Conv"` para `OpType::Conv2D`.
3. **Criação de tensores** — Três categorias:
   - **Inputs do grafo:** shapes obtidos de `ValueInfoProto`.
   - **Initializers (pesos/biases):** shapes das dims do tensor, dados copiados via `memcpy`.
   - **Outputs intermediários:** shapes inferidos via funções `infer_shape_*`.
4. **Criação de nós** — Cada operador ONNX vira um `Node` com `OpType`, `AttrMap` e ponteiros para tensores de entrada/saída.
5. **Marcação de saídas** — Os tensores de saída do grafo são registrados via `g.mark_output()`.

**Tratamento especial para `Reshape`:** O shape-alvo é extraído do initializer (segundo input) e armazenado como atributo `"shape"` no nó. O tensor de shape não é adicionado como entrada do nó, evitando dependência desnecessária no grafo de execução.

**Tratamento especial para `auto_pad`:** Convoluções com `auto_pad=SAME_UPPER` ou `SAME_LOWER` têm o padding explícito computado durante a inferência de shapes, usando a fórmula do ONNX.

**Shape inference durante importação:** Para cada nó, o shape de saída é computado via `infer_output()` usando as funções em `shape_inference.h`. Isso garante que todos os tensores intermediários tenham shapes corretos antes da execução.

## 3. Etapa 2: Validação (`Graph::validate`)

**Arquivo:** `src/core/ir/graph.cpp`

A validação detecta **ciclos** no grafo usando o algoritmo de Kahn:

```
has_cycle() → topological_sort().size() != nodes().size()
```

Se o número de nós ordenados for menor que o total, existe um ciclo.

## 4. Etapa 3: Shape Inference (`shape_inference.h/.cpp`)

**Arquivo:** `src/core/ir/shape_inference.cpp`

Funções que calculam o shape de saída de cada operação a partir dos shapes de entrada e atributos:

| Função | Fórmula principal |
|---|---|
| `infer_shape_conv2d` | `OH = (H + 2p - d(k-1) - 1) / s + 1` |
| `infer_shape_maxpool` | mesma fórmula de Conv2D |
| `infer_shape_relu` | `output = input` (shape preservado) |
| `infer_shape_reshape` | valida numel, resolve -1 e 0 |
| `infer_shape_matmul` | `[M, K] @ [K, N] → [M, N]` |
| `infer_shape_flatten` | `[N, ...] → [N, prod(...)]` |
| `infer_shape_global_avg_pool` | `[N, C, H, W] → [N, C]` |

## 5. Etapa 4: Execução (`Executor` + `Backend`)

### 5.1 `Executor::prepare()`
**Arquivo:** `src/core/executor/executor.cpp`

Chama `graph_->validate()` para garantir que o grafo é acíclico.

### 5.2 `Executor::run()`
1. Obtém ordem topológica via `graph_->topological_sort()` (Kahn).
2. Para cada nó na ordem:
   - Verifica `backend_->supports(*node)`.
   - Se suportado, chama `backend_->execute(*node)`.
   - Se não suportado, **silencia** (sem erro).

### 5.3 `CPUBackend::execute()`
**Arquivo:** `src/core/backend/cpu_backend.cpp`

Um `switch` grande por `OpType` que extrai `inputs`, `outputs` e `attrs` do nó e despacha para a função de referência correspondente:

| OpType | Função chamada | Observação |
|---|---|---|
| `Relu` | `reference::relu` | element-wise máximo com 0 |
| `Add` | `reference::add` | soma element-wise |
| `MaxPool` | `reference::max_pool_2d` | com reshape automático do output |
| `Conv2D` | `reference::conv2d` | bias opcional (inputs[2]) |
| `BatchNorm` | `reference::batch_norm` | eps lido de attrs |
| `Concat` | `reference::concat` | axis lido de attrs |
| `Reshape` | `reference::reshape` | shape lido de attrs["shape"] |
| `MatMul` | `reference::matmul` | 2D apenas |
| `Linear` | `reference::linear` | bias opcional |
| `Flatten` | `reference::flatten` | batch-preserving |
| `GlobalAvgPool` | `reference::global_avg_pool` | média espacial |

## 6. Operações de Referência (`core/ops/reference/`)

Cada função de referência segue o padrão:
1. Lê shapes de entrada.
2. Lê atributos da `AttrMap`.
3. **Faz reshape do output** para o shape correto (exceto casos históricos).
4. Executa loops aninhados com aritmética de ponteiro em estilo NCHW.

Todas as operações atuais assumem `float` (FP32) e layout NCHW.

## 7. Limitações Atuais

- **Broadcasting em `Add`** suportado (numpy-style; sem redução de eixos).
- **Sem convoluções agrupadas** em `Conv2D` (`groups > 1`).
- **Sem grouped convolutions** em `Conv2D`.
- **Sem MatMul > 2D**.
- **Sem execução CUDA completa** (apenas esqueleto).
- **Sem otimizações** (quantização, pruning, fusion).
