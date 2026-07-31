# Arquitetura do Fujin Engine

Documento de especificação técnica e arquitetura interna da engine **Fujin**.

---

## 1. Princípio Arquitetural Central: IR (Intermediate Representation)

O Fujin opera sobre uma abstração de Grafo Computacional genérico. Nenhuma otimização é codificada diretamente para uma arquitetura específica; em vez disso, modelos (sejam CNNs 2D/3D, U-Nets, Vision Transformers ou redes híbridas) são traduzidos para a **IR do Fujin**.

```text
Modelo (CNN / U-Net / ViT / Híbrido)
                 │
                 ▼
     Graph IR (Nodes = Ops, Edges = Tensors)
                 │
                 ▼
     Pipeline de Optimization Passes
                 │
                 ▼
     Code Generation / Execution Backend
```

---

## 2. Abstrações da IR (`core/ir/`)

### 2.1. `Tensor`
- Representação N-Dimensional contígua em memória.
- Gerenciamento explícito de alinhamento (`alignas(32)`) para garantir otimização de instruções SIMD (AVX2).
- Suporte a múltiplos tipos de dados: `FP32`, `FP16`, `INT8`, `UINT8`.
- Suporte a layouts de memória: `NCHW`, `NHWC`, `NCDHW` (para tensores 3D volumétricos).

### 2.2. `Node`
- Representa uma operação matemática ou utilitária (`Conv2D`, `Conv3D`, `MultiHeadAttention`, `BatchNorm`, `ReLU`, `Concat`).
- Armazena atributos da operação (stride, padding, dilation, grupos, número de cabeças de atenção).
- Mantém referências aos tensores de entrada, saída e pesos/parâmetros.

### 2.3. `Graph`
- Grafo Acíclico Dirigido (DAG) de `Node`s e `Tensor`es.
- Métodos para ordenação topológica, substituição de subgrafos, eliminação de nós mortos (*Dead Code Elimination*) e verificação de formas (*Shape Inference*).

---

## 3. Pipeline de Passes de Otimização (`core/passes/`)

Os passes analisam e transformam o `Graph` antes da execução:

1. **`QuantizationPass`:**
   - Transforma operações de precisão total (`FP32`) em precisão reduzida (`INT8` estático/dinâmico ou `FP16`).
   - Insere nós de quantização/desquantização onde necessário.

2. **`PruningPass`:**
   - Aplica poda estruturada (remoção de canais/filtros) baseada em métricas de magnitude ou gradientes.

3. **`FusionPass` (Graph & Operator Fusion):**
   - Funde padrões comuns de nós (ex: `Conv2D + BatchNorm + ReLU` -> `FusedConvReLUNode`).
   - Reduz acessos à memória principal ao manter dados intermediários em registradores ou memória compartilhada da GPU.

4. **`WinogradPass`:**
   - Converte convoluções 3x3 adequadas para o domínio de Winograd, reduzindo multiplicações em ponto flutuante em CPU/GPU.

---

## 4. Backends de Execução (`core/backends/`)

### 4.1. CPU Backend
- Paralelização via **OpenMP** e **Thread Pool** customizado.
- Otimização vetorial explícita para **AVX2 / FMA3**.
- Planejador de memória com *Memory Pool* para reuso de buffers intermediários e prevenção de alocações dinâmicas na inferência.

### 4.2. CUDA Backend
- Gerenciamento de memória de GPU (*Pinned Memory*, *Zero Copy* quando apropriado).
- Execução assíncrona utilizando **CUDA Streams** e **CUDA Graphs**.
- Uso de **Tensor Cores** para operações em `FP16` e `INT8` na arquitetura Turing (RTX 2060S).

### 4.3. ONNX Interop (`core/interop/onnx/`)
- Módulo de importação de modelos no formato `.onnx` para a IR do Fujin
  (`ONNXImporter`), usando o parse protobuf do ONNX. Exportação do grafo otimizado fica para o futuro.

---

## 5. Interfaces de Usuário e Ferramentas

- **`cli/` (`fujin-cli`):** Interface de linha de comando para execução rápida de benchmarks, quantização e profiling.
- **`app/` (Desktop GUI):** Aplicação visual construída em **Dear ImGui** e **OpenCV** para inspeção do grafo computacional, comparação lado a lado de modelos e medição visual de latência/FPS.
- **`bindings/` (`pybind11`):** Interface Python para cientistas de dados integrarem o motor de inferência em fluxos PyTorch/Jupyter.
