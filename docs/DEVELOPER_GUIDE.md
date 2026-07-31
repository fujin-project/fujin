# Guia do Desenvolvedor do Fujin

Este guia é para quem vai **desenvolver** o Fujin: compilar, testar, entender a
estrutura do código e contribuir. Para apenas **usar** a aplicação, veja o
[Guia do Usuário](USER_GUIDE.md).

---

## 1. Visão geral do repositório

```text
fujin/
├── CMakeLists.txt              # Build raiz (vcpkg toolchain, opções, testes)
├── CMakePresets.json           # Presets de build (MSVC+Ninja, VS, WSL)
├── vcpkg.json                  # Manifesto de dependências (protobuf, onnx)
├── scripts/                    # Scripts PowerShell de setup/build/install
│   ├── ensure-prereqs.ps1      # Auto-instalação de ferramentas
│   ├── enter_vcvars.ps1        # Descoberta MSVC via vswhere
│   ├── build_windows.ps1       # Build com um comando
│   ├── install.ps1             # Instala fujin-cli no PATH
│   └── check_env.ps1           # Diagnóstico do ambiente
├── src/
│   ├── cli/main.cpp            # fujin-cli
│   └── core/
│       ├── ir/                 # IR: types, tensor, node, graph, shape_inference
│       ├── ops/reference/      # Operações de referência (FP32, NCHW)
│       ├── backend/            # Backends: cpu_backend (cuda_backend opcional)
│       ├── interop/onnx/       # ONNXImporter (parse .onnx)
│       ├── executor/           # Executor (topological sort + dispatch)
│       └── architectures/      # UNet2D, ArchitectureRegistry
├── tests/                      # GoogleTest (FetchContent)
├── docs/                       # Documentação técnica
└── tools/env_check.cpp         # Smoke test do ambiente (C++20)
```

---

## 2. Ambiente de desenvolvimento

### 2.1. Windows (primário)

Plataforma principal: **Windows nativo com MSVC + Ninja**.

Setup automático:

```powershell
.\scripts\ensure-prereqs.ps1 -AutoInstall
```

Isso detecta e instala: MSVC Build Tools 2022, CMake ≥ 3.25, Ninja, Git, vcpkg.

Para instalação manual, veja [build.md](build.md).

### 2.2. WSL2 / Linux (secundário)

Usado apenas para validar o baseline Linux (GCC/Clang):

```bash
./scripts/build_wsl.sh wsl-gcc-release
```

---

## 3. Build

### 3.1. Rápido (um comando)

```powershell
.\setup.ps1        # Windows: prereqs + build + testes + instalar CLI
./setup.sh         # Linux: idem (apt/dnf/pacman + vcpkg)
```

### 3.2. Passo a passo

```powershell
# 1. Carregar ambiente MSVC (descobre via vswhere)
. .\scripts\enter_vcvars.ps1

# 2. Configurar
cmake --preset windows-msvc-ninja-release

# 3. Compilar
cmake --build --preset windows-msvc-ninja-release
```

> **Importante:** `enter_vcvars.ps1` deve ser carregado **na mesma sessão** do
> `cmake --build` (o Ninja precisa das variáveis `INCLUDE`/`LIB` do MSVC).
> No VS Code, use o preset `windows-vs2022-x64` (`.vscode/settings.json`
> já está configurado assim) — ele não depende de vcvars. Sem vcvars, o CMake
> falha com `LNK1104: não é possível abrir 'kernel32.lib'`.

### 3.3. Presets disponíveis

| Preset | Uso |
|---|---|
| `windows-msvc-ninja-release` | Build principal (primário) |
| `windows-msvc-ninja-debug` | Debug (testes mais detalhados) |
| `windows-vs2022-x64` | Fallback, funciona sem vcvars; gera `build\vs2022\fujin.sln` |
| `windows-msvc-ninja-release-with-onnx-tests` | + teste de comparação com ONNX Runtime |
| `linux-gcc-release` / `linux-clang-release` | Linux nativo |
| `wsl-gcc-release` / `wsl-clang-release` | Linux (validação) |

### 3.4. Opções CMake

| Opção | Default | Descrição |
|---|---|---|
| `FUJIN_BUILD_TESTS` | ON | Compila os testes (GoogleTest via FetchContent) |
| `FUJIN_ENABLE_ONNXRUNTIME_TESTS` | OFF | Habilita teste de comparação com ONNX Runtime (vcpkg feature `tests`) |
| `FUJIN_ENABLE_CUDA` | OFF | Habilita backend CUDA (requer CUDA Toolkit) |
| `FUJIN_ENABLE_WARNINGS` | ON | `/W4 /WX` no MSVC, `-Wall -Wextra -Wpedantic -Werror` no GCC/Clang |

---

## 4. Dependências (vcpkg)

O `vcpkg.json` (manifest mode) declara:

- **`protobuf`** e **`onnx`** — obrigatórias, necessárias para o importador ONNX.
- **`onnxruntime`** — **opcional**, apenas na feature `tests` (teste de
  comparação `CompareWithONNXRuntime`). Não é usada pela aplicação.

Quando você habilita `FUJIN_ENABLE_ONNXRUNTIME_TESTS=ON`, o CMake ativa a
feature `tests` do vcpkg e a primeira compilação do onnxruntime leva
30-60 min (compilado do source). Sem essa opção, o build é rápido.

**Regras para o desenvolvedor:**

- **Não adicione `onnxruntime` às dependências padrão** do `vcpkg.json`.
- Se uma dependência for usada apenas por testes, adicione-a como feature
  `tests` no manifesto e ligue-a via `FUJIN_ENABLE_*_TESTS`.
- DLLs de runtime do vcpkg (`libprotobuf.dll`, `abseil_dll.dll`) são copiadas
  automaticamente para o diretório do binário (ver `src/CMakeLists.txt`).

---

## 5. Testes

```powershell
.\setup.ps1 -SkipInstall
ctest --test-dir build\msvc-release --output-on-failure
```

**Esperado:** 7/7 testes passam, incluindo o `test_mnist_end_to_end` (executa o
`mnist-8.onnx` de ponta a ponta no backend CPU).

### Suites de teste

| Suite | O que valida |
|---|---|
| `test_tensor` | Alocação, reshape, acesso a dados |
| `test_node` | Atributos, entradas/saídas |
| `test_graph` | Criação de grafo, validação, top-sort, DCE |
| `test_unet_integration` | Constrói e executa a UNet2D built-in |
| `test_max_pool` | MaxPool 2D (referência) |
| `test_onnx_import` | Importa `mnist-8.onnx` e valida o grafo |
| `test_mnist_end_to_end` | Carrega + executa o MNIST no backend CPU |

### Testes com ONNX Runtime (opcional)

```powershell
.\scripts\build_windows.ps1 -WithOnnxTests
ctest --test-dir build\msvc-release-onnx --output-on-failure
```

Adiciona o caso `CompareWithONNXRuntime` (compara saídas do Fujin vs ONNX Runtime).

---

## 5.5. Debugging

### Visual Studio (.sln)

O `.sln` **não** é versionado no repositório — é gerado pelo preset
`windows-vs2022-x64`:

```powershell
cmake --preset windows-vs2022-x64        # gera build\vs2022\fujin.sln
```

Depois abra `build\vs2022\fujin.sln` no Visual Studio, escolha a configuração
(Debug/Release) e pressione F5. Os executáveis ficam em
`build\vs2022\<Config>\` (ex: `build\vs2022\Debug\src\fujin-cli.exe`).

### VS Code

Com o CMake Tools, o `.vscode/settings.json` já aponta para o preset
`windows-vs2022-x64` (não depende de vcvars). Selecione o target de teste
(ex: `test_unet_integration`) na barra de status e use F5 / "Run and Debug".

> Se o CMake falhar com `LNK1104: kernel32.lib`, o ambiente MSVC não está
> carregado — use o preset `windows-vs2022-x64` (gerencia o ambiente sozinho).

### Um teste específico (gtest filter)

```powershell
.\build\msvc-release\tests\test_graph.exe --gtest_filter=GraphTest.*
```

### Diagnóstico de ambiente

```powershell
.\scripts\check_env.ps1
```

---

## 6. Fluxo de trabalho recomendado

1. **Diagnostique o ambiente:** `.\scripts\check_env.ps1`
2. **Compile:** `.\setup.ps1 -SkipInstall` (rápido)
3. **Rode os testes:** `ctest --test-dir build\msvc-release --output-on-failure`
4. **Formate:** `clang-format -i src\**\*.cpp src\**\*.h` (config em `.clang-format`)
5. **Lint:** `clang-tidy src\**\*.cpp -p build\msvc-release` (config em `.clang-tidy`)

---

## 7. Estrutura do código (onde está o quê)

| Quero mexer em... | Arquivo(s) |
|---|---|
| Representação do grafo | `src/core/ir/{graph,node,tensor,types}.{h,cpp}` |
| Shapes | `src/core/ir/shape_inference.{h,cpp}` |
| Operações numéricas | `src/core/ops/reference/reference_ops.cpp` |
| Execução | `src/core/executor/executor.cpp` |
| Backend CPU | `src/core/backend/cpu_backend.cpp` |
| Importador ONNX | `src/core/interop/onnx/onnx_importer.cpp` |
| Arquiteturas built-in | `src/core/architectures/{unet2d,architecture_registry}.{h,cpp}` |
| CLI | `src/cli/main.cpp` |
| Build | `CMakeLists.txt`, `CMakePresets.json`, `vcpkg.json` |

---

## 8. Documentação técnica

| Documento | Conteúdo |
|---|---|
| [build.md](build.md) | Instruções detalhadas de build (Windows, WSL, CUDA, presets) |
| [USER_GUIDE.md](USER_GUIDE.md) | Guia do usuário final |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Visão arquitetural da engine |
| [HOW_EXECUTION_WORKS.md](HOW_EXECUTION_WORKS.md) | Fluxo interno de execução |
| [MNIST_WALKTHROUGH.md](MNIST_WALKTHROUGH.md) | Passo a passo do exemplo MNIST |
| [features_walkthrough.md](features_walkthrough.md) | Exemplos de uso da API |
| [GLOSSARY.md](GLOSSARY.md) | Termos técnicos |
| [ROADMAP.md](ROADMAP.md) | Estado de implementação e próximas fases |
