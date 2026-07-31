# Walkthrough: Execução do MNIST com Fujin

Este documento mostra, passo a passo e com **valores reais**, como o Fujin
carrega, valida, infere shapes e executa o modelo `mnist-8.onnx` — desde o
arquivo `.onnx` até o tensor de saída `[1, 10]`.

> Os valores abaixo foram capturados executando:
> `fujin-cli run tests\models\mnist-8.onnx` (entrada preenchida com zeros).

---

## 1. O modelo MNIST-8

O `mnist-8.onnx` é uma CNN estilo LeNet produzida pelo CNTK 2.5.1 (opset 1).
A arquitetura tem **12 operadores** e **21 tensores**:

```text
Input3 [1, 1, 28, 28]
  1. Conv2D    Convolution28   [1,1,28,28] × [8,1,5,5]   → [1,8,28,28]
  2. Add       Plus30          + bias [8,1,1]             → [1,8,28,28]
  3. Relu      ReLU32                                      → [1,8,28,28]
  4. MaxPool   Pooling66       2×2, stride 2               → [1,8,14,14]
  5. Conv2D    Convolution110  [1,8,14,14] × [16,8,5,5]  → [1,16,14,14]
  6. Add       Plus112         + bias [16,1,1]             → [1,16,14,14]
  7. Relu      ReLU114                                     → [1,16,14,14]
  8. MaxPool   Pooling160      3×3, stride 3               → [1,16,4,4]
  9. Reshape   Times212_reshape0 [1,16,4,4] → [1,256]
 10. Reshape   Times212_reshape1 pesos [16,4,4,10] → [256,10]
 11. MatMul    Times212        [1,256] × [256,10]          → [1,10]
 12. Add       Plus214         + bias [1,10]               → [1,10]  (output)
```

---

## 2. De onde vêm os tensores

Cada tensor do grafo Fujin tem **uma das 4 origens** abaixo (implementado em
`src/core/interop/onnx/onnx_importer.cpp`):

| Origem | Como é criado | Tensores do MNIST |
|---|---|---|
| **Input do grafo** | Lido de `GraphProto.input` (ValueInfoProto) — shape vem do ONNX, dados são preenchidos pelo usuário (o CLI usa zeros) | `Input3` `[1,1,28,28]` |
| **Pesos (initializers)** | Lido de `GraphProto.initializer` (TensorProto) — dados copiados de `raw_data`, `float_data`, `double_data` ou `int64_data` | `Parameter5` (conv1 w), `Parameter6` (bias1), `Parameter87` (conv2 w), `Parameter88` (bias2), `Parameter193` (matmul w), `Parameter194` (bias final), `*_reshape*_shape` (alvos dos Reshape) |
| **Saída de um nó** | Criado como placeholder `{1}` e **corrigido pela shape inference** (`apply_shape_inference`) durante a importação | Todos os tensores intermediários (ex: saída do Conv2D `[1,8,28,28]`) |
| **Output do grafo** | Lido de `GraphProto.output` (ValueInfoProto) | `Plus214_Output_0` `[1,10]` |

**Detalhes dos pesos reais do modelo** (valores capturados):

| Tensor | Shape | Origem ONNX | Primeiros valores |
|---|---|---|---|
| `Parameter5` | `[8,1,5,5]` (200) | `float_data` | `-0.0089, -0.2369, -0.5088, ...` |
| `Parameter6` | `[8,1,1]` (8) | `float_data` | `-0.1615, -0.4338, 0.0916, ...` |
| `Parameter87` | `[16,8,5,5]` (3200) | `float_data` | `-0.0485, -0.0910, ...` |
| `Parameter88` | `[16,1,1]` (16) | `float_data` | `-0.0822, -0.1089, ...` |
| `Parameter193` | `[16,4,4,10]` (2560) | `float_data` | `0.0916, 0.1214, ...` |
| `Parameter194` | `[1,10]` (10) | `float_data` | `-0.0449, 0.0078, 0.0681, ...` |

> **Por que isso importa:** antes, o importer só lia `raw_data` — mas este
> modelo antigo do CNTK armazena os pesos em `float_data`. Os pesos ficavam
> **zerados** e o resultado era sempre 0. Agora o importer lê todos os formatos.

---

## 3. O que o resultado `[1, 10]` significa

| Dimensão | Significado |
|---|---|
| `1` | Batch de 1 imagem |
| `10` | 10 **logits** — valor bruto de cada classe (dígitos 0–9) |

Posição `i` do tensor = logit do dígito `i`. Maior valor → maior chance.

**Saída real do Fujin** (entrada = zeros):

```text
shape=[1,10]
top-5: 5:0.140219, 8:0.0843221, 2:0.0681008, 3:0.0299937, 1:0.00779166
```

Os 10 logits completos (capturados com dump do CLI):

| dígito | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| logit | -0.0449 | 0.0078 | 0.0681 | 0.0300 | -0.1264 | **0.1402** | -0.0553 | -0.0494 | 0.0843 | -0.0545 |

> O dígito **5** tem o maior logit (0.1402). Como a entrada é uma imagem toda
> preta (zeros), esse resultado reflete apenas o **bias final** do modelo —
> não há informação de imagem para uma predição real. Isso é esperado: com
> entrada zero, o MatMul recebe um vetor de zeros.

---

## 4. Passo a passo: como o Fujin chegou nesse resultado

### Etapa 0 — Importação (`ONNXImporter::load`)
1. Lê o arquivo `.onnx` e faz parse **protobuf** (`onnx-ml.pb.h`).
2. Cria os tensores (origens descritas na seção 2).
3. Converte cada operador ONNX → `OpType` Fujin (`onnx_op_to_fujin`).
4. Extrai atributos (`kernel_shape`→`kernel`, `pads`→`padding`, `auto_pad`, ...).
5. Para `Reshape`: lê o shape-alvo do initializer (`extract_reshape_target`) e o
   guarda em `attrs["shape"]` — o tensor de shape não vira input do nó.
6. **Shape inference** (`apply_shape_inference`): percorre o grafo em ordem
   topológica e corrige o shape de cada tensor intermediário.
7. `validate()` — detecção de ciclos (algoritmo de Kahn).

### Etapa 1 — Preparação (`Executor::prepare`)
Revalida o grafo (acyclic).

### Etapa 2 — Execução (`Executor::run`)
`topological_sort()` + `CPUBackend::execute()` para cada nó, em ordem. Valores
reais por operação (entrada = zeros):

---

**① Reshape `Times212_reshape1`** — prepara o peso do MatMul
```
in  [16,4,4,10] → out [256,10]   (memcpy, dados preservados)
valores: 0.0916, 0.1214, 0.0854, 0.1226, -0.0988 ...
```

**② Conv2D `Convolution28`** — primeira convolução
```
in  [1,1,28,28] × [8,1,5,5]  (auto_pad=SAME_UPPER → padding 2)
out [1,8,28,28]
valores de saída: 0, 0, 0, 0, 0 ...  (entrada zero → saída zero)
```
Cálculo: para cada posição de saída, `sum(input × peso)` com janela 5×5.
Entrada toda zero → saída toda zero (sem bias no Conv — o bias é o Add seguinte).

**③ Add `Plus30`** — soma o bias da primeira camada (broadcasting)
```
in  [1,8,28,28] (zeros) + [8,1,1] (bias)
out [1,8,28,28]
bias: -0.1615, -0.4338, 0.0916, -0.0169, -0.0650 ...
saída: canal 0 = -0.1615 em todos os 784 pixels; canal 2 = 0.0916 (positivo!)
```

**④ Relu `ReLU32`** — `max(0, x)`
```
in  [-0.1615, -0.1615, ...]
out [0, 0, ...]  (bias negativo → 0; canal 2 positivo → 0.0916)
```

**⑤ MaxPool `Pooling66`** — 2×2, stride 2
```
in  [1,8,28,28] → out [1,8,14,14]
tira o máximo de cada janela 2×2 (valores constantes por canal, preservados)
```

**⑥ Conv2D `Convolution110`** — segunda convolução
```
in  [1,8,14,14] × [16,8,5,5] → out [1,16,14,14]
saída: -0.1029, -0.1253, -0.1670 ... (canal 2 positivo do pool alimenta a conv)
```

**⑦ Add `Plus112`** — bias da segunda camada
```
in  [1,16,14,14] + [16,1,1] → out [1,16,14,14]
saída: -0.1852, -0.2075, -0.2492 ... (ainda negativo)
```

**⑧ Relu `ReLU114`** — `max(0, x)`
```
in  [-0.1852, -0.2075, ...] → out [0, 0, ...]
(nas primeiras posições tudo 0; o máximo global 0.1139 fica em [c=11, h=12, w=13])
```

**⑨ MaxPool `Pooling160`** — 3×3, stride 3
```
in  [1,16,14,14] → out [1,16,4,4]
OH = (14-3)/3+1 = 4 → janelas cobrem h,w ∈ {0-2,3-5,6-8,9-11}
o valor máximo 0.1139 está em h=12, w=13 → FORA das janelas → saída toda 0
```

**⑩ Reshape `Times212_reshape0`** — achata a ativação
```
in  [1,16,4,4] → out [1,256]   (cópia linear, todos 0)
```

**⑪ MatMul `Times212`** — projeção linear final
```
in  [1,256] (zeros) × [256,10] (pesos reais) → out [1,10] (zeros)
cálculo: out[i] = Σ_k a[k]·b[k,i] = Σ_k 0·b[k,i] = 0
```

**⑫ Add `Plus214`** — bias final → **este é o valor de saída**
```
in  [1,10] (zeros) + [1,10] (bias) → out [1,10]
bias: -0.0449, 0.0078, 0.0681, 0.0300, -0.1264, 0.1402, -0.0553, -0.0494, 0.0843, -0.0545
```

### Etapa 3 — Saída do CLI (`src/cli/main.cpp`)
- Imprime `shape=[1,10]` e o `top-5` (5 maiores logits, ordenados).
- Resultado: `5:0.140219, 8:0.0843221, 2:0.0681008, 3:0.0299937, 1:0.00779166`.

---

## 5. Como executar e reproduzir

```powershell
.\setup.ps1 -SkipInstall        # build (1ª vez) — ou .\setup.ps1 completo
.\build\msvc-release\src\fujin-cli.exe run tests\models\mnist-8.onnx
```

```bash
./setup.sh --skip-install
./build/linux-gcc-release/src/fujin-cli tests/models/mnist-8.onnx
```

Testes automatizados (7/7 passam):

```powershell
ctest --test-dir build\msvc-release --output-on-failure
```

- `test_onnx_import` — importa o modelo e valida shapes do grafo
- `test_mnist_end_to_end` — carrega + executa o modelo de ponta a ponta

---

## 6. Implementação: o que foi feito para o MNIST funcionar

| Arquivo | Mudança |
|---|---|
| `src/core/interop/onnx/onnx_importer.cpp` | Mapeia `Reshape`; lê pesos de `float_data`/`double_data`/`int64_data`; extrai atributos STRING (`auto_pad`); extrai shape-alvo do Reshape do initializer; **aplica shape inference** no grafo; marca inputs (`Graph::mark_input`) |
| `src/core/ir/shape_inference.cpp` | `resolve_auto_pad` (SAME_UPPER/LOWER); `broadcast_shapes`; `compute_conv_output_size` público; `infer_shape_add` com broadcasting; correção do `infer_shape_matmul` (`push_back` em vez de sobrescrever) |
| `src/core/ops/reference/reference_ops.cpp` | `add` com **broadcasting por strides** (correto para bias `[8,1,1]`); `conv2d` com `auto_pad` |
| `src/core/ir/graph.{h,cpp}` | `mark_input` / `inputs()` — distingue entrada real dos pesos |
| `src/cli/main.cpp` | Preenche **apenas os inputs do grafo** com zeros (antes zerava os pesos também!) |

**Três bugs reais corrigidos durante esta análise:**

1. **Pesos nunca carregados** (`raw_data` only) → saída sempre zero.
2. **Broadcasting do Add com strides errados** → leitura fora do buffer do bias
   → valores explodindo (`1e30`).
3. **`infer_shape_matmul` sobrescrevia** a dimensão de batch → shape `[10]` em
   vez de `[1,10]` (mascarado pelo broadcasting do Add final).
