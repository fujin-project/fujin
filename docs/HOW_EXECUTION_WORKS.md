# Como a ExecuÃ§Ã£o Funciona no Fujin

Este documento explica o ciclo de vida completo de uma inferÃªncia no Fujin, desde o carregamento do modelo atÃ© a produÃ§Ã£o do resultado numÃ©rico. Ã‰ voltado para **desenvolvedores** que precisam entender o fluxo interno.

## 1. VisÃ£o Geral

A execuÃ§Ã£o de um modelo no Fujin segue 4 etapas:

```
Modelo ONNX (ou builder de arquitetura)
        â”‚
        â–¼
  [1] Import â†’ Graph IR (Tensor / Node / Edge)
        â”‚
        â–¼
  [2] ValidaÃ§Ã£o â†’ topological_sort / cycle detection
        â”‚
        â–¼
  [3] Shape Inference â†’ corrige shapes de tensores intermediÃ¡rios
        â”‚
        â–¼
  [4] ExecuÃ§Ã£o â†’ Executor â†’ Backend â†’ Reference Ops
```

## 2. Etapa 1: ImportaÃ§Ã£o (`ONNXImporter::load`)

**Arquivo:** `crates/fujin-onnx/src/lib.rs`

O importador lÃª um arquivo `.onnx` usando a API protobuf do ONNX e constrÃ³i um grafo Fujin.

Passos internos:
1. **Parse protobuf** â€” `model.ParseFromIstream(&ifs)` carrega o modelo ONNX.
2. **Mapeamento de operadores** â€” A funÃ§Ã£o `onnx_op_to_fujin()` traduz strings como `"Conv"` para `OpType::Conv2D`.
3. **CriaÃ§Ã£o de tensores** â€” TrÃªs categorias:
   - **Inputs do grafo:** shapes obtidos de `ValueInfoProto`.
   - **Initializers (pesos/biases):** shapes das dims do tensor, dados copiados via `memcpy`.
   - **Outputs intermediÃ¡rios:** shapes inferidos via funÃ§Ãµes `infer_shape_*`.
4. **CriaÃ§Ã£o de nÃ³s** â€” Cada operador ONNX vira um `Node` com `OpType`, `AttrMap` e ponteiros para tensores de entrada/saÃ­da.
5. **MarcaÃ§Ã£o de saÃ­das** â€” Os tensores de saÃ­da do grafo sÃ£o registrados via `g.mark_output()`.

**Tratamento especial para `Reshape`:** O shape-alvo Ã© extraÃ­do do initializer (segundo input) e armazenado como atributo `"shape"` no nÃ³. O tensor de shape nÃ£o Ã© adicionado como entrada do nÃ³, evitando dependÃªncia desnecessÃ¡ria no grafo de execuÃ§Ã£o.

**Tratamento especial para `auto_pad`:** ConvoluÃ§Ãµes e MaxPool com `auto_pad=SAME_UPPER`
ou `SAME_LOWER` tÃªm `pad_begin`/`pad_end` resolvidos por `resolve_auto_pad` durante a
inferÃªncia de shapes. A mesma resoluÃ§Ã£o Ã© usada em execuÃ§Ã£o via `resolve_conv_dim`
(compartilhada por `shape_inference` e pelas ops de referÃªncia), garantindo que **shape
inferido e shape executado nunca divergem**. Pads explÃ­citos aceitam o formato ONNX de 4
elementos `[top, left, bottom, right]` (ou 2 elementos simÃ©tricos).

**Shape inference durante importaÃ§Ã£o:** Para cada nÃ³, o shape de saÃ­da Ã© computado via `infer_output()` usando as funÃ§Ãµes em `shape_inference.rs`. Isso garante que todos os tensores intermediÃ¡rios tenham shapes corretos antes da execuÃ§Ã£o.

## 3. Etapa 2: ValidaÃ§Ã£o (`Graph::validate`)

**Arquivo:** `crates/fujin-core/src/graph.rs`

A validaÃ§Ã£o detecta **ciclos** no grafo usando o algoritmo de Kahn:

```
has_cycle() â†’ topological_sort().size() != nodes().size()
```

Se o nÃºmero de nÃ³s ordenados for menor que o total, existe um ciclo.

## 4. Etapa 3: Shape Inference (`crates/fujin-core/src/shape_inference.rs`)

**Arquivo:** `crates/fujin-core/src/shape_inference.rs`

FunÃ§Ãµes que calculam o shape de saÃ­da de cada operaÃ§Ã£o a partir dos shapes de entrada e atributos:

| FunÃ§Ã£o | FÃ³rmula principal |
|---|---|
| `infer_shape_conv2d` | `OH = (H + pb + pe - d(k-1) - 1) / s + 1` (ou `resolve_auto_pad`) |
| `infer_shape_maxpool` | mesma fÃ³rmula de Conv2D (pads `[t,l,b,r]`) |
| `infer_shape_relu` | `output = input` (shape preservado) |
| `infer_shape_add` / `infer_shape_mul` | broadcasting numpy-style |
| `infer_shape_reshape` | valida numel, resolve -1 e 0 |
| `infer_shape_matmul` | `[M, K] @ [K, N] â†’ [M, N]` |
| `infer_shape_flatten` | `[N, ...] â†’ [N, prod(...)]` |
| `infer_shape_global_avg_pool` | `[N, C, H, W] â†’ [N, C]` |
| `infer_shape_conv_transpose2d` | `(H-1)s - pb - pe + d(k-1) + 1 + output_padding` |

## 5. Etapa 4: ExecuÃ§Ã£o (`Executor` + `Backend`)

### 5.1 `Executor::prepare()`
**Arquivo:** `crates/fujin-core/src/executor.rs`

Chama `graph_->validate()` para garantir que o grafo Ã© acÃ­clico.

### 5.2 `Executor::run()`
1. ObtÃ©m ordem topolÃ³gica via `graph_->topological_sort()` (Kahn).
2. Para cada nÃ³ na ordem:
   - Verifica `backend_->supports(*node)`.
   - Se suportado, chama `backend_->execute(*node)`.
   - Se nÃ£o suportado, lanÃ§a `std::runtime_error` â€” nunca mais
     **ignora silenciosamente** uma operaÃ§Ã£o (resultado errado sem aviso).

### 5.3 `CPUBackend::execute()`
**Arquivo:** `crates/fujin-core/src/cpu_backend.rs`

Um `switch` grande por `OpType` que extrai `inputs`, `outputs` e `attrs` do nÃ³ e despacha para a funÃ§Ã£o de referÃªncia correspondente:

| OpType | FunÃ§Ã£o chamada | ObservaÃ§Ã£o |
|---|---|---|
| `Relu` | `reference::relu` | element-wise mÃ¡ximo com 0 |
| `Add` | `reference::add` | soma element-wise com broadcasting |
| `Mul` | `reference::mul` | multiplicaÃ§Ã£o element-wise com broadcasting |
| `MaxPool` | `reference::max_pool_2d` | pads `[t,l,b,r]`, `ceil_mode` (int64 ou bool) |
| `Conv2D` | `reference::conv2d` | bias opcional (inputs[2]) |
| `BatchNorm` | `reference::batch_norm` | eps lido de attrs |
| `Concat` | `reference::concat` | axis lido de attrs |
| `Reshape` | `reference::reshape` | shape de attrs["shape"]; resolve -1/0; valida numel |
| `MatMul` | `reference::matmul` | 2D apenas |
| `Linear` | `reference::linear` | bias opcional |
| `Flatten` | `reference::flatten` | batch-preserving |
| `GlobalAvgPool` | `reference::global_avg_pool` | mÃ©dia espacial |
| `ConvTranspose2D` | `reference::conv_transpose2d` | `output_padding` suportado |

## 6. OperaÃ§Ãµes de ReferÃªncia (`core/ops/reference/`)

Cada funÃ§Ã£o de referÃªncia segue o padrÃ£o:
1. LÃª shapes de entrada.
2. LÃª atributos da `AttrMap`.
3. **Faz reshape do output** para o shape correto (exceto casos histÃ³ricos).
4. Executa loops aninhados com aritmÃ©tica de ponteiro em estilo NCHW.

Todas as operaÃ§Ãµes atuais assumem `float` (FP32) e layout NCHW.

## 7. LimitaÃ§Ãµes Atuais

- **Broadcasting em `Add`/`Mul`** suportado (numpy-style; sem reduÃ§Ã£o de eixos).
- **Sem convoluÃ§Ãµes agrupadas** em `Conv2D` (`groups > 1`).
- **Sem MatMul > 2D**.
- **Backend GPU (wgpu)** â€" kernels `Relu`/`Add`/`MaxPool2D`/`Conv2D`/`MatMul`/`Reshape`; validado contra CPU no teste `gpu_matches_cpu_on_mnist` (tolerância 1e-4). CUDA/Tensor Cores fica como futuro opt-in (`cudarc`).
- **Sem otimizaÃ§Ãµes** (quantizaÃ§Ã£o, pruning, fusion).



