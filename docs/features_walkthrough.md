# Fujin â€” Guia PrÃ¡tico das Features Atuais

Este documento exemplifica **passo a passo** as funcionalidades jÃ¡ implementadas na engine Fujin. Ele Ã© destinado a quem quer entender a API atual e comeÃ§ar a construir/executar grafos sem precisar mergulhar diretamente nos headers.

> **Status do documento:** reflete a implementaÃ§Ã£o atÃ© a Fase 0/Fase 1 (IR completa, operaÃ§Ãµes de referÃªncia, backend CPU funcional, importador ONNX, UNet2D built-in e CUDA em estÃ¡gio inicial).

---

## 1. VisÃ£o Geral da Arquitetura

O Fujin trabalha com uma **RepresentaÃ§Ã£o IntermediÃ¡ria (IR)** baseada em grafos:

```text
Modelo (ONNX / CÃ³digo / Arquitetura)
                â”‚
                â–¼
        IR do Fujin
        â”œâ”€â”€ Tensor  (dados N-D)
        â”œâ”€â”€ Node    (operaÃ§Ã£o)
        â””â”€â”€ Graph   (DAG = nÃ³s + arestas)
                â”‚
                â–¼
        Optimization Passes (futuro)
                â”‚
                â–¼
        Backend de ExecuÃ§Ã£o
        â”œâ”€â”€ CPU (referÃªncia funcional)
        â””â”€â”€ CUDA (em construÃ§Ã£o)
```

---

## 2. Trabalhando com `Tensor`

`Tensor` Ã© o container N-dimensional de dados. Suporta `FP32`, `FP16`, `INT8`, `UINT8` e layouts `NCHW`, `NHWC`, `NCDHW`, `NDHWC`, `GENERIC`.

### 2.1 Criar e inspecionar um tensor

```cpp
#include "core/ir/tensor.h"
#include "core/ir/types.h"

using namespace fujin;

Tensor t({1, 3, 224, 224}, DataType::FP32, MemoryLayout::NCHW);

// Propriedades
std::cout << t.shape().size();   // 4
std::cout << t.numel();          // 1*3*224*224 = 150528
std::cout << t.bytes();          // 602112 (FP32 = 4 bytes)
std::cout << std::boolalpha << t.is_contiguous(); // true
```

### 2.2 Preencher e acessar dados

```cpp
Tensor t({2, 2});
t.fill(3.5f);

float* ptr = t.data<float>();
for (int64_t i = 0; i < t.numel(); ++i) {
    std::cout << ptr[i] << " ";  // 3.5 3.5 3.5 3.5
}
```

### 2.3 Alinhamento de memÃ³ria

Todo tensor Ã© alocado alinhado a **32 bytes** para facilitar vetorizaÃ§Ã£o AVX2:

```cpp
Tensor t({100});
auto addr = reinterpret_cast<std::uintptr_t>(t.data<float>());
assert(addr % 32 == 0);
```

### 2.4 Copiar e mover

```cpp
Tensor a({2, 3});
a.fill(1.0f);

Tensor b = a;          // cÃ³pia profunda
Tensor c = std::move(a); // movimentaÃ§Ã£o (a fica vazio)
```

### 2.5 Reshape

```cpp
Tensor t({1, 3, 4, 4});  // 48 elementos
t.reshape({1, 48});      // agora 2-D
```

### 2.6 ImpressÃ£o

```cpp
Tensor t({1, 3, 64, 64});
std::cout << t.to_string();
// Tensor(shape=[1,3,64,64], dtype=0, layout=0, numel=12288, bytes=49152, contiguous=true)
```

---

## 3. Trabalhando com `Node`

`Node` representa uma operaÃ§Ã£o no grafo. Cada nÃ³ possui um `OpType`, atributos (`AttrMap`) e listas de tensores de entrada, saÃ­da e pesos.

### 3.1 Criar um nÃ³ simples

```cpp
#include "core/ir/node.h"

Node n(OpType::Relu);
n.set_name("relu1");
```

### 3.2 Atributos

```cpp
AttrMap attrs;
attrs["stride"]  = Attr{int64_t(2)};
attrs["padding"] = Attr{Shape{1, 1}};
attrs["ceil_mode"] = Attr{false};

Node pool(OpType::MaxPool, attrs);
```

### 3.3 Conectar tensores

```cpp
Tensor input({1, 64, 32, 32});
Tensor output({1, 64, 32, 32});

Node relu(OpType::Relu);
relu.add_input(&input);
relu.add_output(&output);
```

### 3.4 Tipos de operaÃ§Ã£o suportados

```cpp
enum class OpType : uint8_t {
    Input, Constant, Add, Mul, Relu, MatMul, MaxPool,
    Conv2D, BatchNorm, Concat, ConvTranspose2D,
    GlobalAvgPool, Flatten, Linear, Unknown
};
```

---

## 4. Construindo um `Graph`

`Graph` Ã© o DAG que encapsula `Node`s e `Tensor`s. Oferece validaÃ§Ã£o, ordenaÃ§Ã£o topolÃ³gica e eliminaÃ§Ã£o de cÃ³digo morto.

### 4.1 Montar um grafo manualmente

```cpp
#include "core/ir/graph.h"

Graph g;

// Tensores
Tensor* a = g.add_tensor({1, 4});
Tensor* b = g.add_tensor({4, 1});
Tensor* c = g.add_tensor({1, 1});

// NÃ³s
Node* n1 = g.add_node(OpType::Input);
n1->add_output(a);

Node* n2 = g.add_node(OpType::Input);
n2->add_output(b);

Node* n3 = g.add_node(OpType::MatMul);
n3->add_input(a);
n3->add_input(b);
n3->add_output(c);

g.mark_output(c);
```

### 4.2 Validar e ordenar

```cpp
bool ok = g.validate();                 // detecta ciclos
auto sorted = g.topological_sort();     // ordem de execuÃ§Ã£o

for (Node* n : sorted) {
    std::cout << op_type_name(n->op_type()) << "\n";
}
```

### 4.3 DetecÃ§Ã£o de ciclo

```cpp
Graph g;
Tensor* t1 = g.add_tensor({1});
Tensor* t2 = g.add_tensor({1});

Node* n1 = g.add_node(OpType::Add);
Node* n2 = g.add_node(OpType::Mul);

n1->add_output(t1); n2->add_input(t1);   // n1 -> t1 -> n2
n2->add_output(t2); n1->add_input(t2);   // n2 -> t2 -> n1 (ciclo!)

assert(!g.validate());                   // false
```

### 4.4 Dead Code Elimination

```cpp
Graph g;
// ... constrÃ³i o grafo ...
g.dead_code_elimination();  // remove nÃ³s cujas saÃ­das nÃ£o alimentam outputs
```

---

## 5. InferÃªncia de Formas (`shape_inference`)

O Fujin oferece funÃ§Ãµes utilitÃ¡rias para calcular o shape de saÃ­da de operaÃ§Ãµes comuns antes de executÃ¡-las.

```cpp
#include "core/ir/shape_inference.h"

AttrMap conv_attrs;
conv_attrs["strides"]  = Attr{Shape{1, 1}};
conv_attrs["padding"]  = Attr{Shape{1, 1}};
conv_attrs["dilation"] = Attr{Shape{1, 1}};

Shape input  = {1, 3, 224, 224};
Shape weight = {64, 3, 3, 3};

auto out = infer_shape_conv2d(input, weight, conv_attrs);
if (out) {
    // out = {1, 64, 224, 224}
}
```

FunÃ§Ãµes disponÃ­veis:

```cpp
infer_shape_conv2d(input, weights, attrs);
infer_shape_batch_norm(input);
infer_shape_relu(input);
infer_shape_maxpool(input, attrs);
infer_shape_add(a, b);
infer_shape_concat(inputs, axis);
infer_shape_conv_transpose2d(input, weights, attrs);
infer_shape_global_avg_pool(input);
infer_shape_flatten(input);
infer_shape_linear(input, out_features);
```

---

## 6. OperaÃ§Ãµes de ReferÃªncia (`core/ops/reference`)

As operaÃ§Ãµes de referÃªncia sÃ£o implementaÃ§Ãµes **corretas e didÃ¡ticas** (nÃ£o otimizadas) usadas pelo backend CPU.

### 6.1 Conv2D

```cpp
#include "core/ops/reference/reference_ops.h"

Tensor input({1, 1, 4, 4});   // NCHW
Tensor weight({1, 1, 3, 3});  // C_out, C_in, kH, kW
Tensor output;

input.fill(1.0f);
weight.fill(0.1f);

AttrMap attrs;
attrs["strides"]  = Attr{Shape{1, 1}};
attrs["padding"]  = Attr{Shape{0, 0}};
attrs["dilation"] = Attr{Shape{1, 1}};

reference::conv2d(input, weight, nullptr, output, attrs);
// output.shape() == {1, 1, 2, 2}
```

### 6.2 BatchNorm

```cpp
Tensor input({1, 2, 4, 4});
Tensor gamma({2}), beta({2}), mean({2}), var({2});
Tensor output;

gamma.fill(1.0f); beta.fill(0.0f);
mean.fill(0.0f);  var.fill(1.0f);

reference::batch_norm(input, gamma, beta, mean, var, output, 1e-5);
```

### 6.3 ReLU

```cpp
Tensor input({1, 4});
Tensor output;
// preencha input com valores positivos/negativos...
reference::relu(input, output);
```

### 6.4 Add

```cpp
Tensor a({1, 4}), b({1, 4}), output;
a.fill(1.0f); b.fill(2.0f);
reference::add(a, b, output);  // output = [3, 3, 3, 3]
```

### 6.5 Concat

```cpp
Tensor a({1, 2, 4, 4});
Tensor b({1, 3, 4, 4});
Tensor output;

std::vector<const Tensor*> inputs = {&a, &b};
reference::concat(inputs, output, 1);  // axis = canal
// output.shape() == {1, 5, 4, 4}
```

### 6.6 MaxPool2D

```cpp
#include "core/ops/reference/max_pool.h"

Tensor input({1, 1, 4, 4});
Tensor output({1, 1, 2, 2});

// preencha input...
AttrMap attrs;
attrs["kernel"]   = Attr{Shape{2, 2}};
attrs["strides"]  = Attr{Shape{2, 2}};
attrs["padding"]  = Attr{Shape{0, 0}};
attrs["dilation"] = Attr{Shape{1, 1}};
attrs["ceil_mode"] = Attr{false};

reference::max_pool_2d(input, output, attrs);
```

### 6.7 Outras operaÃ§Ãµes

```cpp
Tensor input({1, 3, 8, 8}), out;
reference::global_avg_pool(input, out);  // {1, 3}

Tensor flat;
reference::flatten(input, flat);         // {1, 192}

Tensor lin_in({1, 10}), lin_w({5, 10}), lin_out;
reference::linear(lin_in, lin_w, nullptr, lin_out); // {1, 5}
```

---

## 7. Backend CPU (`CPUBackend`)

O backend CPU Ã© o executÃ¡vel principal no estado atual. Ele mapeia cada `OpType` para a implementaÃ§Ã£o de referÃªncia correspondente.

### 7.1 Executar um nÃ³

```cpp
#include "core/backend/cpu_backend.h"

CPUBackend backend;
Node relu(OpType::Relu);
relu.add_input(&input);
relu.add_output(&output);

if (backend.supports(relu)) {
    backend.execute(relu);
}
```

OperaÃ§Ãµes suportadas pela CPU:

```text
Relu, Add, Mul, MaxPool, Conv2D, BatchNorm, Concat,
ConvTranspose2D, GlobalAvgPool, Flatten, Linear, Reshape, MatMul
```

---

## 8. Executor (`Executor`)

O `Executor` orquestra a execuÃ§Ã£o do grafo completo: valida, ordena topologicamente e despacha cada nÃ³ para o backend.

```cpp
#include "core/executor/executor.h"
#include "core/backend/cpu_backend.h"

Graph g = /* grafo construÃ­do */;
CPUBackend backend;

Executor exec(g, backend);
exec.prepare();  // valida o grafo
exec.run();      // executa nÃ³ por nÃ³ na ordem topolÃ³gica
```

### 8.1 Exemplo completo: duas camadas

```cpp
#include "core/ir/graph.h"
#include "core/executor/executor.h"
#include "core/backend/cpu_backend.h"

using namespace fujin;

Graph g;

Tensor* input  = g.add_tensor({1, 1, 4, 4});
Tensor* w1     = g.add_tensor({1, 1, 3, 3});
Tensor* b1     = g.add_tensor({1});
Tensor* conv1  = g.add_tensor({1, 1, 2, 2});
Tensor* relu1  = g.add_tensor({1, 1, 2, 2});

input->fill(1.0f);
w1->fill(0.1f);
b1->fill(0.0f);

AttrMap conv_attrs;
conv_attrs["strides"]  = Attr{Shape{1, 1}};
conv_attrs["padding"]  = Attr{Shape{0, 0}};
conv_attrs["dilation"] = Attr{Shape{1, 1}};

Node* n_conv = g.add_node(OpType::Conv2D, conv_attrs);
n_conv->add_input(input);
n_conv->add_input(w1);
n_conv->add_input(b1);
n_conv->add_output(conv1);

Node* n_relu = g.add_node(OpType::Relu);
n_relu->add_input(conv1);
n_relu->add_output(relu1);

g.mark_output(relu1);

CPUBackend backend;
Executor exec(g, backend);
exec.prepare();
exec.run();

float* out = relu1->data<float>();
```

---

## 9. Arquiteturas Built-in (`core/architectures`)

O Fujin jÃ¡ inclui uma fÃ¡brica de arquiteturas conhecidas atravÃ©s do `ArchitectureRegistry`.

### 9.1 UNet2D

```cpp
#include "core/architectures/unet2d.h"

Graph g = build_unet2d(
    /* in_channels  */ 3,
    /* out_channels */ 2,
    /* base_channels*/ 64,
    /* height       */ 256,
    /* width        */ 256
);

auto* out = *g.outputs().begin();
// out->shape() == {1, 2, 256, 256}
```

A UNet2D construÃ­da possui:

- Encoder com 3 estÃ¡gios de conv_block (Conv2D + BatchNorm + ReLU) + MaxPool
- Bottleneck
- Decoder com ConvTranspose2D, Concat e conv_blocks
- Conv 1x1 final

### 9.2 Registry

```cpp
#include "core/architectures/architecture_registry.h"

auto& reg = ArchitectureRegistry::global();

if (reg.has("unet2d")) {
    Graph g = reg.create("unet2d");
    g.validate();
}

for (const auto& name : reg.available()) {
    std::cout << name << "\n";
}
```

---

## 10. ImportaÃ§Ã£o de Modelos ONNX

O Fujin pode carregar modelos ONNX para a sua IR. No momento o importador converte os operadores mais comuns de visÃ£o computacional.

```cpp
#include "core/interop/onnx/onnx_importer.h"

ONNXImporter importer;
Graph g = importer.load("tests/models/mnist-8.onnx");

if (g.validate()) {
    auto* out = *g.outputs().begin();
    // MNIST: shape == {1, 10}
}
```

### Mapeamento ONNX â†’ Fujin

| ONNX | Fujin |
|---|---|
| `Relu` | `OpType::Relu` |
| `Add` | `OpType::Add` |
| `Mul` | `OpType::Mul` |
| `MatMul` | `OpType::MatMul` |
| `MaxPool` | `OpType::MaxPool` |
| `Conv` | `OpType::Conv2D` |
| `GlobalAveragePool` | `OpType::GlobalAvgPool` |
| `Flatten` | `OpType::Flatten` |
| `Concat` | `OpType::Concat` |
| `BatchNormalization` | `OpType::BatchNorm` |
| `ConvTranspose` | `OpType::ConvTranspose2D` |

Atributos do ONNX sÃ£o renomeados para a convenÃ§Ã£o Fujin (`kernel_shape` â†’ `kernel`, `pads` â†’ `padding`, `dilations` â†’ `dilation`).

---

## 11. Backend GPU (wgpu)

O `GpuBackend` (crate `fujin-gpu`) cria um device wgpu e executa operaÃ§Ãµes com
compute shaders WGSL: **`Relu`, `Add` (com broadcast), `MaxPool2D`, `Conv2D`,
`MatMul` e `Reshape`** (FP32, naive â€” um thread por saÃ­da). Tensores sÃ£o migrados
para a GPU automaticamente (mapeamento device â†” host com copy-back por nodo).
Sem toolchain CUDA: usa Vulkan/DX12/Metal via wgpu.

**ValidaÃ§Ã£o:** o teste `gpu_matches_cpu_on_mnist` executa o `mnist-8.onnx` no GPU
e compara com o backend CPU (tolerÃ¢ncia 1e-4). Ã‰ pulado quando nÃ£o hÃ¡ adaptador.

```rust
use fujin_gpu::GpuBackend;

let gpu = GpuBackend::new()?;   // Err se nÃ£o houver adaptador
// Executor::new(&mut graph, gpu).run()
```

CUDA / Tensor Cores (FP16/INT8 via `cudarc`) fica como futuro opt-in.

---

## 12. Build e Testes

### 12.1 Build rÃ¡pido no Windows

```powershell
cargo build --release
.\target\release\env_check.exe
```

### 12.2 Rodar testes

```powershell
cargo test
```

Testes existentes (28/15 suÃ­tes):

| SuÃ­te | O que valida |
|---|---|
| `test_tensor` | CriaÃ§Ã£o, fill, reshape |
| `test_graph` | ValidaÃ§Ã£o, ordenaÃ§Ã£o topolÃ³gica, detecÃ§Ã£o de ciclo |
| `test_unet` | ConstruÃ§Ã£o e execuÃ§Ã£o da UNet2D + registry |
| `test_max_pool` | MaxPool2D com e sem padding |
| `test_reference_ops` | Ops + shape inference (auto_pad, pads assimÃ©tricos, output_padding, Reshape -1/0, broadcast) |
| `test_mnist` (fujin-onnx) | Carregamento e execuÃ§Ã£o do MNIST ONNX (golden vs ORT) |
| `test_gpu` (fujin-gpu) | Backend GPU wgpu vs CPU (pulado sem adaptador) |

---

## 13. PrÃ³ximos Passos no Roadmap

As features a seguir estÃ£o planejadas e ainda **nÃ£o implementadas**:

- **Optimization Passes:** `QuantizationPass`, `PruningPass`, `FusionPass`, `WinogradPass`
- **CLI avanÃ§ado:** `fujin optimize`, `fujin benchmark`
- **GUI Desktop:** Dear ImGui + OpenCV
- **Bindings Python:** PyO3/maturin
- **Backends adicionais:** execuÃ§Ã£o CUDA completa, ONNX Runtime, TVM
- **Arquiteturas:** ResNet, Vision Transformer (ViT), Swin

---

## 14. Reshape

`OpType::Reshape` muda a forma de um tensor sem alterar os dados subjacentes. Suporta as convenÃ§Ãµes ONNX de dimensÃµes `0` (manter do input) e `-1` (inferir).

```cpp
#include "core/ops/reference/reference_ops.h"

Tensor input({1, 16, 4, 4});
Tensor output;

AttrMap attrs;
attrs["shape"] = Attr{Shape{1, 256}};

reference::reshape(input, output, attrs);
// output.shape() == {1, 256}
```

---

## 15. MatMul

MultiplicaÃ§Ã£o de matrizes 2D. Equivalente a `C = A @ B` (sem transposiÃ§Ã£o de pesos).

```cpp
Tensor a({1, 256});
Tensor b({256, 10});
Tensor output;

reference::matmul(a, b, output);
// output.shape() == {1, 10}
```

---

## 16. CLI (`fujin-cli`)

Interface de linha de comando mÃ­nima para carregar e executar modelos ONNX.

```powershell
.\build\msvc-release\fujin-cli.exe run tests\models\mnist-8.onnx
```

SaÃ­da: shape do tensor de saÃ­da e top-5 valores.

---

## 17. Teste de IntegraÃ§Ã£o MNIST

O teste `test_mnist_end_to_end` carrega `mnist-8.onnx`, executa com `CPUBackend`, e compara os logits com o ONNX Runtime usando tolerÃ¢ncia combinada:

```
|fujin[i] - ort[i]| â‰¤ 1e-5 + 1e-4 Ã— |ort[i]|
```

Se o ONNX Runtime nÃ£o estiver disponÃ­vel no ambiente, o teste de comparaÃ§Ã£o Ã© pulado (GTEST_SKIP). A validaÃ§Ã£o de carregamento e execuÃ§Ã£o sempre ocorre.

---

## 18. Resumo por Componente

| Componente | Status | Como usar |
|---|---|---|
| IR (`Tensor`/`Node`/`Graph`) | âœ… Funcional | `core/ir/*` |
| Shape inference | âœ… Funcional (+ `Reshape`, `MatMul`, `Mul`, `auto_pad`, pads `[t,l,b,r]`, `output_padding`) | `crates/fujin-core/src/shape_inference.rs` |
| Reference ops | âœ… Funcional (+ `reshape` com -1/0, `mul`, `conv_transpose2d` com `output_padding`, `ceil_mode`) | `core/ops/reference/*` |
| Backend CPU | âœ… Funcional (12 ops, incluindo `Mul`) | `CPUBackend` |
| Executor | âœ… Funcional (falha explÃ­cita em op nÃ£o-suportada) | `Executor::prepare()` + `run()` |
| Arquiteturas built-in | âœ… UNet2D (resoluÃ§Ã£o parametrizada, input marcado) | `build_unet2d()` / `ArchitectureRegistry` |
| Importador ONNX | âœ… Funcional (+ `Reshape`, `auto_pad`, string attrs) | `ONNXImporter::load()` |
| Backend CUDA | âš ï¸ Kernels `Relu`/`Add`/`MaxPool2D`/`Conv2D` implementados; validaÃ§Ã£o em GPU pendente | `CUDABackend` |
| CLI | âœ… `fujin-cli run` | `fujin-cli run <modelo.onnx>` |
| Teste integraÃ§Ã£o MNIST | âœ… Comparativo com ONNX Runtime | `test_mnist_end_to_end` |
| Optimization passes | â³ Futuro | `core/passes/*` |
| GUI Desktop / Python | â³ Futuro | `app/`, `bindings/` |

---

*Documento mantido pela equipe Fujin. Atualize este guia sempre que novas features forem adicionadas Ã  engine.*

