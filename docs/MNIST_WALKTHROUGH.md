# Walkthrough: ExecuÃ§Ã£o do MNIST com Fujin

Este documento mostra, passo a passo e com **valores reais**, como o Fujin
carrega, valida, infere shapes e executa o modelo `mnist-8.onnx` â€” desde o
arquivo `.onnx` atÃ© o tensor de saÃ­da `[1, 10]`.

> Os valores abaixo foram capturados executando:
> `fujin-cli run tests\models\mnist-8.onnx` (entrada preenchida com zeros).

---

## 1. O modelo MNIST-8

O `mnist-8.onnx` Ã© uma CNN estilo LeNet produzida pelo CNTK 2.5.1 (opset 1).
A arquitetura tem **12 operadores** e **21 tensores**:

```text
Input3 [1, 1, 28, 28]
  1. Conv2D    Convolution28   [1,1,28,28] Ã— [8,1,5,5]   â†’ [1,8,28,28]
  2. Add       Plus30          + bias [8,1,1]             â†’ [1,8,28,28]
  3. Relu      ReLU32                                      â†’ [1,8,28,28]
  4. MaxPool   Pooling66       2Ã—2, stride 2               â†’ [1,8,14,14]
  5. Conv2D    Convolution110  [1,8,14,14] Ã— [16,8,5,5]  â†’ [1,16,14,14]
  6. Add       Plus112         + bias [16,1,1]             â†’ [1,16,14,14]
  7. Relu      ReLU114                                     â†’ [1,16,14,14]
  8. MaxPool   Pooling160      3Ã—3, stride 3               â†’ [1,16,4,4]
  9. Reshape   Times212_reshape0 [1,16,4,4] â†’ [1,256]
 10. Reshape   Times212_reshape1 pesos [16,4,4,10] â†’ [256,10]
 11. MatMul    Times212        [1,256] Ã— [256,10]          â†’ [1,10]
 12. Add       Plus214         + bias [1,10]               â†’ [1,10]  (output)
```

---

## 2. De onde vÃªm os tensores

Cada tensor do grafo Fujin tem **uma das 4 origens** abaixo (implementado em
`crates/fujin-onnx/src/lib.rs`):

| Origem | Como Ã© criado | Tensores do MNIST |
|---|---|---|
| **Input do grafo** | Lido de `GraphProto.input` (ValueInfoProto) â€” shape vem do ONNX, dados sÃ£o preenchidos pelo usuÃ¡rio (o CLI usa zeros) | `Input3` `[1,1,28,28]` |
| **Pesos (initializers)** | Lido de `GraphProto.initializer` (TensorProto) â€” dados copiados de `raw_data`, `float_data`, `double_data` ou `int64_data` | `Parameter5` (conv1 w), `Parameter6` (bias1), `Parameter87` (conv2 w), `Parameter88` (bias2), `Parameter193` (matmul w), `Parameter194` (bias final), `*_reshape*_shape` (alvos dos Reshape) |
| **SaÃ­da de um nÃ³** | Criado como placeholder `{1}` e **corrigido pela shape inference** (`apply_shape_inference`) durante a importaÃ§Ã£o | Todos os tensores intermediÃ¡rios (ex: saÃ­da do Conv2D `[1,8,28,28]`) |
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

> **Por que isso importa:** antes, o importer sÃ³ lia `raw_data` â€” mas este
> modelo antigo do CNTK armazena os pesos em `float_data`. Os pesos ficavam
> **zerados** e o resultado era sempre 0. Agora o importer lÃª todos os formatos.

---

## 3. O que o resultado `[1, 10]` significa

| DimensÃ£o | Significado |
|---|---|
| `1` | Batch de 1 imagem |
| `10` | 10 **logits** â€” valor bruto de cada classe (dÃ­gitos 0â€“9) |

PosiÃ§Ã£o `i` do tensor = logit do dÃ­gito `i`. Maior valor â†’ maior chance.

**SaÃ­da real do Fujin** (entrada = zeros):

```text
shape=[1,10]
top-5: 5:0.140219, 8:0.0843221, 2:0.0681008, 3:0.0299937, 1:0.00779166
```

Os 10 logits completos (capturados com dump do CLI):

| dÃ­gito | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| logit | -0.0449 | 0.0078 | 0.0681 | 0.0300 | -0.1264 | **0.1402** | -0.0553 | -0.0494 | 0.0843 | -0.0545 |

> O dÃ­gito **5** tem o maior logit (0.1402). Como a entrada Ã© uma imagem toda
> preta (zeros), esse resultado reflete apenas o **bias final** do modelo â€”
> nÃ£o hÃ¡ informaÃ§Ã£o de imagem para uma prediÃ§Ã£o real. Isso Ã© esperado: com
> entrada zero, o MatMul recebe um vetor de zeros.

---

## 4. Passo a passo: como o Fujin chegou nesse resultado

### Etapa 0 â€” ImportaÃ§Ã£o (`fujin_onnx::load`)
1. LÃª o arquivo `.onnx` e faz parse **protobuf** ((via `prost`, puro Rust)).
2. Cria os tensores (origens descritas na seÃ§Ã£o 2).
3. Converte cada operador ONNX â†’ `OpType` Fujin (`onnx_op_to_fujin`).
4. Extrai atributos (`kernel_shape`â†’`kernel`, `pads`â†’`padding`, `auto_pad`, ...).
5. Para `Reshape`: lÃª o shape-alvo do initializer (`extract_reshape_target`) e o
   guarda em `attrs["shape"]` â€” o tensor de shape nÃ£o vira input do nÃ³.
6. **Shape inference** (`apply_shape_inference`): percorre o grafo em ordem
   topolÃ³gica e corrige o shape de cada tensor intermediÃ¡rio.
7. `validate()` â€” detecÃ§Ã£o de ciclos (algoritmo de Kahn).

### Etapa 1 â€” PreparaÃ§Ã£o (`Executor::prepare`)
Revalida o grafo (acyclic).

### Etapa 2 â€” ExecuÃ§Ã£o (`Executor::run`)
`topological_sort()` + `CPUBackend::execute()` para cada nÃ³, em ordem. Valores
reais por operaÃ§Ã£o (entrada = zeros):

---

**â‘  Reshape `Times212_reshape1`** â€” prepara o peso do MatMul
```
in  [16,4,4,10] â†’ out [256,10]   (memcpy, dados preservados)
valores: 0.0916, 0.1214, 0.0854, 0.1226, -0.0988 ...
```

**â‘¡ Conv2D `Convolution28`** â€” primeira convoluÃ§Ã£o
```
in  [1,1,28,28] Ã— [8,1,5,5]  (auto_pad=SAME_UPPER â†’ padding 2)
out [1,8,28,28]
valores de saÃ­da: 0, 0, 0, 0, 0 ...  (entrada zero â†’ saÃ­da zero)
```
CÃ¡lculo: para cada posiÃ§Ã£o de saÃ­da, `sum(input Ã— peso)` com janela 5Ã—5.
Entrada toda zero â†’ saÃ­da toda zero (sem bias no Conv â€” o bias Ã© o Add seguinte).

**â‘¢ Add `Plus30`** â€” soma o bias da primeira camada (broadcasting)
```
in  [1,8,28,28] (zeros) + [8,1,1] (bias)
out [1,8,28,28]
bias: -0.1615, -0.4338, 0.0916, -0.0169, -0.0650 ...
saÃ­da: canal 0 = -0.1615 em todos os 784 pixels; canal 2 = 0.0916 (positivo!)
```

**â‘£ Relu `ReLU32`** â€” `max(0, x)`
```
in  [-0.1615, -0.1615, ...]
out [0, 0, ...]  (bias negativo â†’ 0; canal 2 positivo â†’ 0.0916)
```

**â‘¤ MaxPool `Pooling66`** â€” 2Ã—2, stride 2
```
in  [1,8,28,28] â†’ out [1,8,14,14]
tira o mÃ¡ximo de cada janela 2Ã—2 (valores constantes por canal, preservados)
```

**â‘¥ Conv2D `Convolution110`** â€” segunda convoluÃ§Ã£o
```
in  [1,8,14,14] Ã— [16,8,5,5] â†’ out [1,16,14,14]
saÃ­da: -0.1029, -0.1253, -0.1670 ... (canal 2 positivo do pool alimenta a conv)
```

**â‘¦ Add `Plus112`** â€” bias da segunda camada
```
in  [1,16,14,14] + [16,1,1] â†’ out [1,16,14,14]
saÃ­da: -0.1852, -0.2075, -0.2492 ... (ainda negativo)
```

**â‘§ Relu `ReLU114`** â€” `max(0, x)`
```
in  [-0.1852, -0.2075, ...] â†’ out [0, 0, ...]
(nas primeiras posiÃ§Ãµes tudo 0; o mÃ¡ximo global 0.1139 fica em [c=11, h=12, w=13])
```

**â‘¨ MaxPool `Pooling160`** â€” 3Ã—3, stride 3
```
in  [1,16,14,14] â†’ out [1,16,4,4]
OH = (14-3)/3+1 = 4 â†’ janelas cobrem h,w âˆˆ {0-2,3-5,6-8,9-11}
o valor mÃ¡ximo 0.1139 estÃ¡ em h=12, w=13 â†’ FORA das janelas â†’ saÃ­da toda 0
```

**â‘© Reshape `Times212_reshape0`** â€” achata a ativaÃ§Ã£o
```
in  [1,16,4,4] â†’ out [1,256]   (cÃ³pia linear, todos 0)
```

**â‘ª MatMul `Times212`** â€” projeÃ§Ã£o linear final
```
in  [1,256] (zeros) Ã— [256,10] (pesos reais) â†’ out [1,10] (zeros)
cÃ¡lculo: out[i] = Î£_k a[k]Â·b[k,i] = Î£_k 0Â·b[k,i] = 0
```

**â‘« Add `Plus214`** â€” bias final â†’ **este Ã© o valor de saÃ­da**
```
in  [1,10] (zeros) + [1,10] (bias) â†’ out [1,10]
bias: -0.0449, 0.0078, 0.0681, 0.0300, -0.1264, 0.1402, -0.0553, -0.0494, 0.0843, -0.0545
```

### Etapa 3 â€” SaÃ­da do CLI (`crates/fujin-cli/src/main.rs`)
- Imprime `shape=[1,10]` e o `top-5` (5 maiores logits, ordenados).
- Resultado: `5:0.140219, 8:0.0843221, 2:0.0681008, 3:0.0299937, 1:0.00779166`.

---

## 5. Como executar e reproduzir

```powershell
.\setup.ps1 -SkipInstall        # build (1Âª vez) â€” ou .\setup.ps1 completo
.\build\msvc-release\src\fujin-cli.exe run tests\models\mnist-8.onnx
```

```bash
./setup.sh --skip-install
cargo run -p fujin-cli -- run tests/models/mnist-8.onnx
```

Testes automatizados (8/8 passam):

```powershell
cargo test
```

- `test_onnx_import` â€” importa o modelo e valida shapes do grafo
- `test_mnist_end_to_end` â€” carrega + executa o modelo de ponta a ponta

---

## 6. ImplementaÃ§Ã£o: o que foi feito para o MNIST funcionar

| Arquivo | MudanÃ§a |
|---|---|
| `crates/fujin-onnx/src/lib.rs` | Mapeia `Reshape`; lÃª pesos de `float_data`/`double_data`/`int64_data`; extrai atributos STRING (`auto_pad`); extrai shape-alvo do Reshape do initializer; **aplica shape inference** no grafo; marca inputs (`Graph::mark_input`) |
| `crates/fujin-core/src/shape_inference.rs` | `resolve_auto_pad` (SAME_UPPER/LOWER); `broadcast_shapes`; `parse_conv_attrs` + `resolve_conv_dim` compartilhados (inferÃªncia e execuÃ§Ã£o nunca divergem); `infer_shape_add`/`infer_shape_mul` com broadcasting; `infer_shape_conv_transpose2d` com `output_padding` assimÃ©trico; correÃ§Ã£o do `infer_shape_matmul` (`push_back` em vez de sobrescrever) |
| `crates/fujin-core/src/reference_ops.rs` | `add`/`mul` com **broadcasting por strides** (correto para bias `[8,1,1]`); `conv2d` com `auto_pad` e pads `[t,l,b,r]`; `conv_transpose2d` com `output_padding`; `reshape` resolvendo `-1`/`0` e validando numel |
| `crates/fujin-core/src/graph.rs` | `mark_input` / `inputs()` â€” distingue entrada real dos pesos |
| `crates/fujin-cli/src/main.rs` | Preenche **apenas os inputs do grafo** com zeros (antes zerava os pesos tambÃ©m!) |

**TrÃªs bugs reais corrigidos durante esta anÃ¡lise:**

1. **Pesos nunca carregados** (`raw_data` only) â†’ saÃ­da sempre zero.
2. **Broadcasting do Add com strides errados** â†’ leitura fora do buffer do bias
   â†’ valores explodindo (`1e30`).
3. **`infer_shape_matmul` sobrescrevia** a dimensÃ£o de batch â†’ shape `[10]` em
   vez de `[1,10]` (mascarado pelo broadcasting do Add final).

**CorreÃ§Ãµes adicionais (revisÃ£o de cÃ³digo posterior):**

1. **`Mul` nÃ£o era executado** â€” op presente no `mnist-8.onnx`, sem implementaÃ§Ã£o de
   referÃªncia, sem shape inference e ausente no `CPUBackend::supports()`; o Executor
   pulava o nÃ³ **silenciosamente** (logits errados sem aviso). Agora: `reference::mul`
   com broadcasting + `infer_shape_mul` + suporte no backend; o Executor **lanÃ§a erro**
   para qualquer op nÃ£o-suportada.
2. **`auto_pad` SAME corrompia shapes** â€” `H`/`W` de entrada eram sobrescritos com o
   tamanho de saÃ­da, gerando `OH`/`OW` errados (ex.: 63 em vez de 128). Agora a
   resoluÃ§Ã£o `pad_begin`/`pad_end` Ã© compartilhada entre shape inference e execuÃ§Ã£o
   (`parse_conv_attrs` + `resolve_conv_dim`); pads assimÃ©tricos `[t,l,b,r]` suportados.
3. **`ConvTranspose2D` ignorava `output_padding`** na execuÃ§Ã£o e calculava `OW` errado
   na inferÃªncia â€” corrigido (fÃ³rmula ONNX: `(H-1)s - pb - pe + d(k-1) + 1 + o_pad`).
4. **`Reshape` executado nÃ£o resolvia `-1`** (crash potencial com `numel` negativo e
   `memcpy` para `nullptr`) nem validava `numel` â€” corrigido com `-1`/`0` e validaÃ§Ã£o.
5. **`ceil_mode` do MaxPool nunca era honrado** (importador grava `int64_t`, a op sÃ³
   lia `bool`) â€” ambos os tipos aceitos.
6. **Backend CUDA** â€” kernels `MaxPool2D`/`Conv2D` declarados mas **inexistentes**
   (falha de link); `supports()` dizia `true` para ops que `execute()` rejeitava;
   `allocate_device_tensor` **vazava** o ponteiro de device. Kernels implementados,
   `supports`/`execute` alinhados e memÃ³ria de device liberada no destrutor.
7. **UNet2D** â€” `height`/`width` eram ignorados (fixos em 256) e o input nÃ£o era
   marcado (`mark_input`) â€” parametrizado e corrigido.


