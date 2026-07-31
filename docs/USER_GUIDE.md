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
- ~5 GB de espaço livre em disco

As ferramentas abaixo são instaladas automaticamente pelo script (com sua
confirmação): MSVC Build Tools 2022, CMake ≥ 3.25, Ninja, Git e vcpkg.

---

## 3. Instalação rápida

### 3.1. Clonar o repositório

```powershell
git clone https://github.com/fujin-org/fujin.git
cd fujin
```

### 3.2. Instalar pré-requisitos e compilar

```powershell
.\scripts\ensure-prereqs.ps1 -AutoInstall   # 1x: instala ferramentas faltantes
.\scripts\build_windows.ps1 -Setup          # compila (primeira vez: também garante pré-requisitos)
```

O build produz:

- `build\msvc-release\src\fujin-cli.exe` — o CLI
- `build\msvc-release\fujin_env_check.exe` — teste de ambiente

### 3.3. (Opcional) Instalar o CLI no PATH

```powershell
.\scripts\install.ps1 -AddToPath
```

Isso copia o `fujin-cli.exe` + DLLs para `%LOCALAPPDATA%\fujin\bin` e adiciona
ao PATH do usuário. A partir daí você pode usar `fujin-cli` de qualquer terminal.

---

## 4. Usando o fujin-cli

### 4.1. Ajuda

```powershell
fujin-cli --help
# Fujin CLI v0.0.1
# Usage:
#   fujin-cli run <model.onnx>
```

### 4.2. Executar um modelo ONNX

```powershell
fujin-cli run tests\models\mnist-8.onnx
```

O comando `run`:

1. Carrega o modelo `.onnx` (parse protobuf → IR do Fujin).
2. Valida o grafo (detecção de ciclos).
3. Preenche os tensores de entrada com **zeros** (não há ainda suporte a
   alimentar dados de entrada pelo CLI).
4. Executa no backend CPU.
5. Imprime os shapes de saída e o top-5 (para saídas de classificação):

```text
Outputs:
  shape=[1,10]
  top-5: 3:0.8, 7:0.1, 1:0.05, 9:0.02, 2:0.01
```

### 4.3. Código de saída

| Código | Significado |
|---|---|
| `0` | Sucesso |
| `1` | Erro ao carregar/validar/executar o modelo, ou uso incorreto |

---

## 5. Testando a instalação

```powershell
ctest --test-dir build\msvc-release --output-on-failure
```

Esperado: **6/7 testes passam**. O teste `test_mnist_end_to_end` falha com a
exceção limpa `"matmul currently supports only 2D inputs"` — é uma limitação
conhecida do backend CPU (MatMul 2D apenas), não um crash do programa.

---

## 6. Problemas comuns

| Problema | Solução |
|---|---|
| `cl` / MSVC não encontrado | Rode pelo PowerShell e execute `.\scripts\build_windows.ps1 -Setup` (carrega o ambiente MSVC automaticamente). |
| `VCPKG_ROOT` não definido | O script `ensure-prereqs.ps1` instala e define o vcpkg. Para instalação manual, veja `docs/build.md`. |
| Build demora muito | O build padrão é rápido (segundos). Demora longa só acontece com `-WithOnnxTests` (compila o ONNX Runtime, 30-60 min na 1ª vez). |
| `fujin-cli` não roda após instalar | Feche e reabra o terminal (PATH foi alterado). |

---

## 7. Limitações atuais

- Entradas são preenchidas com **zeros** — ainda não há como fornecer dados reais pelo CLI.
- Backend CPU **FP32** apenas; MatMul apenas 2D.
- Sem suporte a broadcasting em `Add`, sem convoluções agrupadas (`groups > 1`).
- Sem otimizações (quantização, pruning, fusion) — estão no roadmap.
- Ops não suportadas são **ignoradas silenciosamente** durante a execução.

---

## Próximos passos

- [Walkthrough do MNIST](MNIST_WALKTHROUGH.md) — como o modelo é carregado e executado passo a passo.
- [Guia do Desenvolvedor](DEVELOPER_GUIDE.md) — se você quer contribuir ou entender o código.
