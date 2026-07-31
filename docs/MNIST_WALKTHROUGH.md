# Walkthrough: Execução do MNIST com Fujin

Este tutorial mostra o passo a passo da execução da rede `mnist-8.onnx` (uma CNN estilo LeNet) no Fujin.

## O Modelo MNIST-8

O modelo `tests/models/mnist-8.onnx` foi produzido pelo CNTK 2.5.1 (opset 1). A arquitetura é:

```
Input:  [1, 1, 28, 28]
  │
  ▼
Conv2D  (8 canais, kernel 5×5, stride 1, auto_pad=SAME_UPPER)  → [1, 8, 28, 28]
  │
  ▼
Add (bias)
  │
  ▼
ReLU
  │
  ▼
MaxPool (kernel 2×2, stride 2)  → [1, 8, 14, 14]
  │
  ▼
Conv2D  (16 canais, kernel 5×5, stride 1, auto_pad=SAME_UPPER) → [1, 16, 14, 14]
  │
  ▼
Add (bias)
  │
  ▼
ReLU
  │
  ▼
MaxPool (kernel 3×3, stride 3)  → [1, 16, 4, 4]
  │
  ▼
Reshape → [1, 256]
  │
  ▼
MatMul (pesos [256, 10])  → [1, 10]
  │
  ▼
Add (bias)
  │
  ▼
Output: [1, 10] (logits para 10 classes)
```

## Importação no Fujin

Ao chamar `ONNXImporter::load("tests/models/mnist-8.onnx")`, o Fujin:

1. **Parseia o protobuf** → encontra 12 operadores ONNX.
2. **Mapeia operadores** → `Reshape` → `OpType::Reshape`, `Conv` → `OpType::Conv2D`, etc.
3. **Resolve `auto_pad=SAME_UPPER`** → computa `padding=[2,2]` para as convoluções 5×5 com stride 1.
4. **Extrai shapes do `Reshape`** → lê os initializers `[1,256]` e `[256,10]` dos tensores de shape.
5. **Executa shape inference** → computa shapes intermediários para cada nó na ordem topológica.
6. **Valida o grafo** → `g.validate()` → nenhum ciclo → OK.

### Operadores ignorados

Nenhum. Todos os 12 operadores do MNIST-8 são mapeados para OpTypes Fujin.

## Execução

```cpp
CPUBackend backend;
Executor exec(g, backend);
exec.prepare();   // validate
// preenche Input3 com zeros
exec.run();       // top-sort + dispatch
```

A ordem topológica produzida é exatamente a sequência dos operadores na arquitetura acima.

### Para cada nó na ordem:

1. **Reshape (Parameter193 → [256,10])**: copia o initializer [16,4,4,10] para [256,10].
2. **Conv2D**: percorre `N×C_out×OH×OW` = `1×8×28×28` = 6272 posições de saída. Para cada uma, acumula `C×kH×kW` = `1×5×5` = 25 multiplicações.
3. **Add (bias)**: adiciona o bias [8,1,1,1] a cada posição espacial do resultado da Conv2D.
4. **ReLU**: max(0, x) nos 6272 valores.
5. **MaxPool (2×2, stride 2)**: reduz `[1,8,28,28]` para `[1,8,14,14]`.
6. **Conv2D**: `[1,8,14,14]` × `[16,8,5,5]` → `[1,16,14,14]`.
7. **Add (bias)**: bias [16,1,1,1].
8. **ReLU**.
9. **MaxPool (3×3, stride 3)**: `[1,16,14,14]` → `[1,16,4,4]`.
10. **Reshape**: `[1,16,4,4]` → `[1,256]`.
11. **MatMul**: `[1,256]` × `[256,10]` → `[1,10]`.
12. **Add (bias)**: bias [1,10].

### Resultado

O tensor de saída `Plus214_Output_0` contém 10 valores float — os logits para cada dígito 0-9.

## Verificação numérica

O teste `test_mnist_end_to_end` (em `tests/backends/test_mnist_end_to_end.cpp`) compara os logits do Fujin contra os do ONNX Runtime para a mesma entrada (zeros), usando tolerância combinada:

```
|fujin[i] - ort[i]| ≤ atol + rtol × |ort[i]|
```

com `rtol = 1e-4` e `atol = 1e-5`.

## Executando via CLI

```powershell
.\build\msvc-release\fujin-cli.exe run tests\models\mnist-8.onnx
# Saída esperada:
# Outputs:
#   shape=[1,10]
#   top-5: 0:0.0, 1:0.0, ... (logits para entrada zero)
```
