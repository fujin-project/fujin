# Notas de Design e DecisÃµes de Pesquisa

Este documento registra as decisÃµes arquiteturais e os trade-offs de design do Fujin. Ã‰ voltado para **pesquisadores e engenheiros de ML** que querem entender o *porquÃª* das escolhas do projeto.

## 1. Por que uma IR prÃ³pria em vez de usar ONNX Runtime ou TVM diretamente?

O Fujin adota uma **RepresentaÃ§Ã£o IntermediÃ¡ria (IR) prÃ³pria** (`Graph` / `Node` / `Tensor`) para:

- **Controle total sobre passes de otimizaÃ§Ã£o**: cada transformaÃ§Ã£o (quantizaÃ§Ã£o, fusÃ£o, poda) opera sobre uma estrutura de dados que conhecemos completamente, sem depender de hooks de frameworks externos.
- **Simplicidade para pesquisa**: adicionar um novo operador ou uma nova transformaÃ§Ã£o exige ~20 linhas de C++, nÃ£o um plugin complexo.
- **Portabilidade entre backends**: a mesma IR alimenta CPU, CUDA e futuros backends (Vulkan, Metal, WebGPU).

**Trade-off:** Precisamos reimplementar operadores, enquanto ONNX Runtime jÃ¡ os tem otimizados. A meta nÃ£o Ã© competir com ONNX Runtime em performance bruta, mas permitir investigaÃ§Ãµes que seriam difÃ­ceis dentro de um framework fechado.

## 2. Por que comeÃ§ar com implementaÃ§Ãµes de referÃªncia em FP32 puro?

Todas as operaÃ§Ãµes atuais (`conv2d`, `batch_norm`, `relu`, etc.) sÃ£o implementadas em FP32 puro, sem SIMD, sem paralelismo, sem otimizaÃ§Ã£o alguma.

**RazÃ£o:** Estabelecer uma **linha de base de correÃ§Ã£o** antes de otimizar. Um resultado errado em AVX2 Ã© muito mais difÃ­cil de depurar quando a implementaÃ§Ã£o de referÃªncia tambÃ©m Ã© complexa. Com loops explÃ­citos em FP32:
- Cada operaÃ§Ã£o tem ~15-30 linhas, fÃ¡ceis de auditar.
- Os testes unitÃ¡rios comparam contra valores esperados calculados manualmente ou contra ONNX Runtime.
- OtimizaÃ§Ãµes futuras (SIMD, OpenMP, kernel fusion) serÃ£o validadas contra esta linha de base.

## 3. Por que layout NCHW em vez de NHWC?

NCHW Ã© o layout nativo do ONNX (canal primeiro). Como o Fujin prioriza a importaÃ§Ã£o correta de modelos ONNX, manter NCHW evita transposiÃ§Ãµes extras.

**ImplicaÃ§Ãµes:**
- CPUs vetorizam melhor NHWC (menos gather/scatter), entÃ£o operaremos uma conversÃ£o futura para NHWC no backend CPU otimizado.
- GPUs NVIDIA preferem NCHW com Tensor Cores; o layout Ã© adequado para CUDA.

## 4. A mÃ©trica PePR (Performance per Resource)

A PePR Ã© a mÃ©trica central do projeto:

```
PePR = AcurÃ¡cia / (LatÃªncia Ã— MemÃ³ria Ã— Energia)
```

**Por que trÃªs denominadores?**
- **LatÃªncia** sozinha nÃ£o captura eficiÃªncia: um modelo que usa 10Ã— mais VRAM para 5% menos latÃªncia nÃ£o Ã© desejÃ¡vel.
- **MemÃ³ria** (VRAM + RAM) Ã© o gargalo primÃ¡rio em hardware de consumo (8 GB VRAM, 16 GB RAM).
- **Energia** Ã© o limitador tÃ©rmico em GPUs de entrada sem resfriamento dedicado.

**Status atual:** A PePR ainda nÃ£o Ã© medida automaticamente (falta infraestrutura de profiling). SerÃ¡ ativada na Fase 2.

## 5. Por que Rust?

- **Rust** oferece memory safety sem GC, `match` exaustivo sobre a IR, e zero
  overhead abstractions — ideal para a engine sem dependências pesadas.
- **prost** gera o parse do ONNX em puro Rust (sem runtime C++ de protobuf).
- **wgpu** dá acesso cross-vendor a GPU (Vulkan/DX12/Metal) sem toolchain CUDA.
- **CUDA / Tensor Cores** ficam como futuro opt-in (`cudarc`).

Futuramente, OpenCV e Dear ImGui serÃ£o adicionados como dependÃªncias da GUI Desktop, mas o nÃºcleo da engine continuarÃ¡ leve.

## 6. O modelo de backends

O `Backend` Ã© uma interface abstrata com 3 mÃ©todos:

```cpp
class Backend {
    virtual ~Backend() = default;
    virtual bool supports(const Node&) const = 0;
    virtual void execute(const Node&) = 0;
    virtual std::string name() const = 0;
};
```

Cada backend (CPU, CUDA, futuro Vulkan) implementa dispatch para os `OpType` que suporta. O `Executor` itera sobre nÃ³s na ordem topolÃ³gica e delega para o backend.

**DecisÃ£o:** `execute()` recebe `const Node&`, nÃ£o `Tensor*`. O backend Ã© responsÃ¡vel por extrair os tensores e seus dados. Isso permite que backends com memÃ³ria separada (CPU vs GPU) gerenciem as transferÃªncias internamente sem vazar detalhes para o executor.

## 7. AusÃªncia de suporte a broadcasting

Atualmente, `Add` e `Mul` suportam **broadcasting numpy-style** (regras de align-trailing, sem reduÃ§Ã£o de eixos) â€” necessÃ¡rio para biases transmissÃ­veis em `[1,1]`/`[C]` dentro de modelos ONNX reais.

## 8. O gargalo atual: importador ONNX

O importador ONNX Ã© a peÃ§a mais frÃ¡gil do sistema. Ele lida com:
- MÃºltiplas versÃµes de opset.
- Atributos em diferentes formatos (INTS, INT, FLOAT, STRING, TENSOR).
- Inicializadores em `raw_data` com tipos variados.
- `auto_pad` em convoluÃ§Ãµes.

A abordagem atual (operador por operador) escala mal para modelos com muitos operadores diferentes. Uma melhoria futura seria usar a API de shape inference do ONNX em vez de reimplementÃ¡-la.

## 9. Por que nÃ£o usamos ONNX Runtime como backend de execuÃ§Ã£o?

A meta do Fujin Ã© ser um **motor de pesquisa**, nÃ£o apenas mais um runtime. Usar ONNX Runtime como backend de execuÃ§Ã£o nos daria performance imediata, mas:
- Impediria experimentos com formatos de dados alternativos (INT4, FP8, BF16).
- Impediria passes de otimizaÃ§Ã£o customizados.
- Amarraria o ritmo de desenvolvimento ao ciclo de release do ONNX Runtime.

Por isso, ORT Ã© usado **apenas como referÃªncia numÃ©rica nos testes**, nÃ£o como motor de produÃ§Ã£o.

## 10. Rascunho para artigos futuros

Este documento serve de base para artigos abordando:
- **Trade-offs entre IR prÃ³pria vs. framework existente**.
- **Metodologia de validaÃ§Ã£o cruzada com ONNX Runtime**.
- **Impacto do layout NCHW vs NHWC em CPUs de consumo**.
- **A mÃ©trica PePR e sua aplicaÃ§Ã£o em cenÃ¡rios com recursos limitados**.

