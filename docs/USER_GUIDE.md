# Guia do Usuário do Fujin

Este guia é para quem quer **usar** o Fujin: instalar, carregar modelos ONNX e
executá-los. Se você quer **desenvolver** o Fujin (código, testes), veja o
[Guia do Desenvolvedor](DEVELOPER_GUIDE.md).

---

## 1. O que o Fujin faz hoje

O Fujin atualmente fornece:

- **`fujin-cli`** — ferramenta de linha de comando que carrega um modelo `.onnx`
  e o executa no backend CPU do Fujin, imprimindo as saídas.
- Uma biblioteca C++ (`fujin_core`) com uma IR (Graph / Node / Tensor),
  operações de referência (Conv2D, MaxPool, MatMul, ReLU, ...) e backend CPU.

> **Importante:** o Fujin não usa ONNX Runtime na aplicação. O carregamento do
> modelo é feito pelo próprio Fujin (parse do protobuf ONNX) e a execução pelo
> backend CPU interno. O ONNX Runtime só aparece em testes opcionais de
> validação — você nunca precisa instalá-lo para usar o fujin-cli.

---

## 2. Pré-requisitos

- **Windows 10/11** (ambiente primário)
- **Rust** (`rustup`): `https://rustup.rs` — ou `winget install Rustlang.Rustup`
- ~1 GB de espaço livre em disco (excluindo o toolchain Rust)

O script `setup.ps1` instala automaticamente (com sua confirmação): **rustup**
(se ausente) e **protoc** (baixado para `tools/protoc/`, usado apenas em build
time para gerar o parse do ONNX). Não há MSVC, CMake, Ninja ou vcpkg.

---

## 3. Instalação rápida

### 3.1. Clonar o repositório

```powershell
git clone https://github.com/fujin-org/fujin.git
cd fujin
```

### 3.2. Instalar e compilar — um único comando

```powershell
.\setup.ps1
```

Isso executa, em ordem: instalação de pré-requisitos (com sua confirmação),
build Release, testes e instalação do `fujin-cli` no PATH.

O build produz:

- `target\release\fujin-cli.exe` — o CLI
- `target\release\env_check.exe` — teste de ambiente

### 3.3. (Opcional) Instalar o CLI no PATH

```powershell
cargo install --path crates/fujin-cli --root "$env:USERPROFILE\.cargo" --locked
```

Isso instala o `fujin-cli.exe` em `~\.cargo\bin` (adicione ao PATH se
necessário). A partir daí você pode usar `fujin-cli` de qualquer terminal.

---

## 4. Usando o fujin-cli

### 4.1. Ajuda

```powershell
fujin-cli --help
# Fujin CLI v0.0.1
# Usage:
#   fujin-cli run <model.onnx> [--shape DIMS] [--fill VALUE]
#       Execute an ONNX model end-to-end on the CPU backend.
#       --shape DIMS   input tensor shape (e.g. 1,1,28,28 or 1x1x28x28)
#       --fill VALUE   fill value for the input tensor (default 0)
#   fujin-cli unet2d [--in-c N] [--out-c N] [--base-c N] [--height N] [--width N]
#       Build and visualize the complete built-in UNet2D graph.
#       Defaults: --in-c 3 --out-c 2 --base-c 64 --height 256 --width 256
#   fujin-cli --help
```

### 4.2. Executar um modelo ONNX

```powershell
fujin-cli run tests\models\mnist-8.onnx
```

O comando `run`:

1. Carrega o modelo `.onnx` (parse protobuf → IR do Fujin).
2. Valida o grafo (detecção de ciclos).
3. Parametriza o tensor de entrada — opcional:
   - `--shape DIMS` redefine o shape do input (ex.: `1,1,28,28` ou `1x1x28x28`).
   - `--fill VALUE` preenche o input com um valor constante (padrão: `0`).
4. Executa no backend CPU.
5. Imprime os shapes de saída e o top-5 (para saídas de classificação):

```text
Outputs:
  shape=[1,10]
  top-5: 3:0.8, 7:0.1, 1:0.05, 9:0.02, 2:0.01
```

Exemplo com entrada parametrizada (shape explícito + preenchimento `0.5`):

```powershell
fujin-cli run tests\models\mnist-8.onnx --shape 1,1,28,28 --fill 0.5
```

### 4.3. Visualizar a UNet2D built-in

O comando `unet2d` constrói o grafo UNet2D completo (encoder → bottleneck →
decoder com skip connections via `Concat`) e imprime cada operação com os
shapes de entrada e saída — útil para inspecionar a arquitetura sem executar:

```powershell
fujin-cli unet2d --base-c 8 --height 128 --width 128
```

```text
UNet2D graph (in_c=3, out_c=2, base_c=8, 128x128)
  nodes: 52  tensors: 145
  inputs:
    [1,3,128,128]
  graph:
    0: Conv2D ([1,3,128,128], [8,3,3,3], [8]) -> ([1,8,128,128])
    1: BatchNorm ([1,8,128,128], [8], [8], [8], [8]) -> ([1,8,128,128])
    ...
    51: Conv2D ([1,8,128,128], [2,8,1,1], [2]) -> ([1,2,128,128])
  outputs:
    [1,2,128,128]
```

### 4.4. Código de saída

| Código | Significado |
|---|---|
| `0` | Sucesso |
| `1` | Erro ao carregar/validar/executar o modelo, ou uso incorreto |

---

## 5. Testando a instalação

```powershell
cargo test
```

Esperado: **28 testes / 15 suítes passam**, incluindo o `execute_mnist_end_to_end`
(executa o `mnist-8.onnx` de ponta a ponta no backend CPU, validado contra ground
truth do ONNX Runtime) e o `gpu_matches_cpu_on_mnist` (backend GPU wgpu; pulado
se não houver adaptador).

---

## 6. Problemas comuns

| Problema | Solução |
|---|---|
| `cargo` não encontrado | Rode `.\setup.ps1` (instala o rustup automaticamente). |
| Erro `Could not find protoc` no build | Rode `.\setup.ps1` (baixa o protoc para `tools/protoc/`) ou instale `protobuf-compiler` no Linux. |
| Primeiro build demora | O 1º build compila as dependências (inclui wgpu). Os seguintes são rápidos (segundos). |
| `fujin-cli` não roda após instalar | Feche e reabra o terminal (PATH foi alterado). |
| `--backend gpu` falha | Sem GPU/adaptador disponível; use o backend CPU (padrão). |

---

## 7. Limitações atuais

- Entrada do CLI parametrizável por **shape** (`--shape`) e **valor constante** (`--fill`); ainda não há suporte a carregar imagens/arquivos reais.
- Backend CPU **FP32** apenas; MatMul apenas 2D.
- Sem convoluções agrupadas (`groups > 1`).
- Sem otimizações (quantização, pruning, fusion) — estão no roadmap.
- Ops não suportadas pelo backend geram **erro explícito** na execução (a partir da v0.0.1, nenhuma op é ignorada silenciosamente).

---

## Próximos passos

- [Walkthrough do MNIST](MNIST_WALKTHROUGH.md) — como o modelo é carregado e executado passo a passo.
- [Guia do Desenvolvedor](DEVELOPER_GUIDE.md) — se você quer contribuir ou entender o código.
