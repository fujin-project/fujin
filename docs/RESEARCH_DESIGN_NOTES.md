# Notas de Design e Decisões de Pesquisa

Este documento registra as decisões arquiteturais e os trade-offs de design do Fujin. É voltado para **pesquisadores e engenheiros de ML** que querem entender o *porquê* das escolhas do projeto.

## 1. Por que uma IR própria em vez de usar ONNX Runtime ou TVM diretamente?

O Fujin adota uma **Representação Intermediária (IR) própria** (`Graph` / `Node` / `Tensor`) para:

- **Controle total sobre passes de otimização**: cada transformação (quantização, fusão, poda) opera sobre uma estrutura de dados que conhecemos completamente, sem depender de hooks de frameworks externos.
- **Simplicidade para pesquisa**: adicionar um novo operador ou uma nova transformação exige ~20 linhas de C++, não um plugin complexo.
- **Portabilidade entre backends**: a mesma IR alimenta CPU, CUDA e futuros backends (Vulkan, Metal, WebGPU).

**Trade-off:** Precisamos reimplementar operadores, enquanto ONNX Runtime já os tem otimizados. A meta não é competir com ONNX Runtime em performance bruta, mas permitir investigações que seriam difíceis dentro de um framework fechado.

## 2. Por que começar com implementações de referência em FP32 puro?

Todas as operações atuais (`conv2d`, `batch_norm`, `relu`, etc.) são implementadas em FP32 puro, sem SIMD, sem paralelismo, sem otimização alguma.

**Razão:** Estabelecer uma **linha de base de correção** antes de otimizar. Um resultado errado em AVX2 é muito mais difícil de depurar quando a implementação de referência também é complexa. Com loops explícitos em FP32:
- Cada operação tem ~15-30 linhas, fáceis de auditar.
- Os testes unitários comparam contra valores esperados calculados manualmente ou contra ONNX Runtime.
- Otimizações futuras (SIMD, OpenMP, kernel fusion) serão validadas contra esta linha de base.

## 3. Por que layout NCHW em vez de NHWC?

NCHW é o layout nativo do ONNX (canal primeiro). Como o Fujin prioriza a importação correta de modelos ONNX, manter NCHW evita transposições extras.

**Implicações:**
- CPUs vetorizam melhor NHWC (menos gather/scatter), então operaremos uma conversão futura para NHWC no backend CPU otimizado.
- GPUs NVIDIA preferem NCHW com Tensor Cores; o layout é adequado para CUDA.

## 4. A métrica PePR (Performance per Resource)

A PePR é a métrica central do projeto:

```
PePR = Acurácia / (Latência × Memória × Energia)
```

**Por que três denominadores?**
- **Latência** sozinha não captura eficiência: um modelo que usa 10× mais VRAM para 5% menos latência não é desejável.
- **Memória** (VRAM + RAM) é o gargalo primário em hardware de consumo (8 GB VRAM, 16 GB RAM).
- **Energia** é o limitador térmico em GPUs de entrada sem resfriamento dedicado.

**Status atual:** A PePR ainda não é medida automaticamente (falta infraestrutura de profiling). Será ativada na Fase 2.

## 5. Por que C++20 sem dependências pesadas?

- **C++20** oferece `std::span`, `std::optional`, `concepts`, `std::ranges` — suficientes para uma base limpa sem Boost ou Abseil.
- **Protobuf** é a única dependência obrigatória (para o importador ONNX).
- **GoogleTest** é usado apenas em builds de teste.
- **CUDA / cuBLAS** são opcionais e ativados por flag de CMake.

Futuramente, OpenCV e Dear ImGui serão adicionados como dependências da GUI Desktop, mas o núcleo da engine continuará leve.

## 6. O modelo de backends

O `Backend` é uma interface abstrata com 3 métodos:

```cpp
class Backend {
    virtual ~Backend() = default;
    virtual bool supports(const Node&) const = 0;
    virtual void execute(const Node&) = 0;
    virtual std::string name() const = 0;
};
```

Cada backend (CPU, CUDA, futuro Vulkan) implementa dispatch para os `OpType` que suporta. O `Executor` itera sobre nós na ordem topológica e delega para o backend.

**Decisão:** `execute()` recebe `const Node&`, não `Tensor*`. O backend é responsável por extrair os tensores e seus dados. Isso permite que backends com memória separada (CPU vs GPU) gerenciem as transferências internamente sem vazar detalhes para o executor.

## 7. Ausência de suporte a broadcasting

Atualmente, `Add` e operações binárias exigem shapes idênticos. Isso é uma limitação deliberada para manter a Fase 1 simples. O broadcasting será adicionado quando modelos que dependem dele (como transmissão de bias em operações não-convolucionais) forem suportados.

## 8. O gargalo atual: importador ONNX

O importador ONNX é a peça mais frágil do sistema. Ele lida com:
- Múltiplas versões de opset.
- Atributos em diferentes formatos (INTS, INT, FLOAT, STRING, TENSOR).
- Inicializadores em `raw_data` com tipos variados.
- `auto_pad` em convoluções.

A abordagem atual (operador por operador) escala mal para modelos com muitos operadores diferentes. Uma melhoria futura seria usar a API de shape inference do ONNX em vez de reimplementá-la.

## 9. Por que não usamos ONNX Runtime como backend de execução?

A meta do Fujin é ser um **motor de pesquisa**, não apenas mais um runtime. Usar ONNX Runtime como backend de execução nos daria performance imediata, mas:
- Impediria experimentos com formatos de dados alternativos (INT4, FP8, BF16).
- Impediria passes de otimização customizados.
- Amarraria o ritmo de desenvolvimento ao ciclo de release do ONNX Runtime.

Por isso, ORT é usado **apenas como referência numérica nos testes**, não como motor de produção.

## 10. Rascunho para artigos futuros

Este documento serve de base para artigos abordando:
- **Trade-offs entre IR própria vs. framework existente**.
- **Metodologia de validação cruzada com ONNX Runtime**.
- **Impacto do layout NCHW vs NHWC em CPUs de consumo**.
- **A métrica PePR e sua aplicação em cenários com recursos limitados**.
