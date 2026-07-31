# Build do Fujin

O desenvolvimento do Fujin é feito **no Windows nativo com MSVC + Ninja**.  
WSL2/Ubuntu é usado como ambiente secundário para validação do baseline Linux.

---

## Windows nativo (primário)

### Pré-requisitos

Instale as seguintes ferramentas:

1. **MSVC Build Tools 2022** (ou Visual Studio Community/Professional/Enterprise com workload "Desktop development with C++")
2. **CMake** ≥ 3.25
3. **Ninja**
4. **Git**
5. **vcpkg** (gerenciador de dependências C++)

#### Instalação rápida com winget

```powershell
# MSVC Build Tools (requer admin)
winget install Microsoft.VisualStudio.2022.BuildTools --override "--wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"

# CMake, Ninja, Git
winget install Kitware.CMake Ninja-build.Ninja Git.Git

# vcpkg
git clone https://github.com/microsoft/vcpkg.git "$env:LOCALAPPDATA\vcpkg"
& "$env:LOCALAPPDATA\vcpkg\bootstrap-vcpkg.bat"
$env:VCPKG_ROOT = "$env:LOCALAPPDATA\vcpkg"
[Environment]::SetEnvironmentVariable('VCPKG_ROOT', $env:VCPKG_ROOT, 'User')
```

#### Auto-instalação (recomendado)

O script `ensure-prereqs.ps1` detecta ferramentas faltantes e oferece instalá-las:

```powershell
.\scripts\ensure-prereqs.ps1 -AutoInstall
```

### Build rápido com um comando

```powershell
.\scripts\build_windows.ps1 -Setup
.\build\msvc-release\fujin_env_check.exe
```

O `-Setup` instala pré-requisitos automaticamente (com sua confirmação).  
Após o primeiro build, use sem `-Setup`:

```powershell
.\scripts\build_windows.ps1
```

### Build passo a passo (sem script)

```powershell
# 1. Verificar/instalar pré-requisitos
.\scripts\ensure-prereqs.ps1 -AutoInstall

# 2. Carregar ambiente MSVC
. .\scripts\enter_vcvars.ps1

# 3. Configurar com preset Ninja
cmake --preset windows-msvc-ninja-release

# 4. Compilar
cmake --build --preset windows-msvc-ninja-release

# 5. Executar
.\build\msvc-release\fujin_env_check.exe
```

### Fallback: Visual Studio generator

Funciona de qualquer terminal sem carregar vcvars:

```powershell
cmake --preset windows-vs2022-x64
cmake --build --preset windows-vs2022-x64 --config Release
.\build\vs2022\Release\fujin_env_check.exe
```

### Presets disponíveis

| Preset | Descrição |
|---|---|
| `windows-msvc-ninja-release` | Release com MSVC + Ninja (primário) |
| `windows-msvc-ninja-debug` | Debug com MSVC + Ninja |
| `windows-vs2022-x64` | Fallback com Visual Studio generator |
| `windows-msvc-ninja-release-with-onnx-tests` | Igual ao release, mas habilita o teste de comparação com ONNX Runtime (lento no 1º build) |

---

## Dependências e o ONNX Runtime

O `vcpkg.json` declara as dependências do projeto:

- **`protobuf`** + **`onnx`** — sempre instaladas. Necessárias para carregar modelos `.onnx`
  (parse do protobuf). Build da aplicação (lib + CLI) é rápido.
- **`onnxruntime`** — **apenas via feature `tests`**, usada exclusivamente pelo teste
  `CompareWithONNXRuntime` (valida o resultado do backend do Fujin contra o runtime da Microsoft).
  O ONNX Runtime **não** é usado pela aplicação e não é necessário para buildar ou rodar o Fujin.

Por isso o build padrão é rápido. Para habilitar os testes de comparação com ONNX Runtime:

```powershell
.\scripts\build_windows.ps1 -WithOnnxTests
# ou
cmake --preset windows-msvc-ninja-release-with-onnx-tests
cmake --build --preset windows-msvc-ninja-release-with-onnx-tests
```

> **Atenção:** o primeiro build com `-WithOnnxTests` compila o onnxruntime do source
> (30-60 min). Depois, o cache do vcpkg torna os builds seguintes rápidos.

---

## CUDA (opcional)

Para habilitar o backend CUDA (desabilitado por padrão):

```powershell
cmake --preset windows-msvc-ninja-release -DFUJIN_ENABLE_CUDA=ON
cmake --build --preset windows-msvc-ninja-release
```

**Requisitos:** CUDA Toolkit 11+ instalado e GPU NVIDIA com suporte a Compute Capability 7.5+.

---

## WSL2 / Ubuntu (secundário)

Apenas para validação de compatibilidade com o baseline Linux.

### Build no WSL2

```bash
./scripts/build_wsl.sh wsl-gcc-release
./build/wsl-gcc-release/fujin_env_check
```

### Presets WSL

| Preset | Descrição |
|---|---|
| `wsl-gcc-release` | GCC + Ninja |
| `wsl-clang-release` | Clang + Ninja |

---

## Testes

```powershell
.\scripts\build_windows.ps1
ctest --test-dir build\msvc-release --output-on-failure
```

Esperado: 6/7 testes passam. O teste `test_mnist_end_to_end` falha com exceção limpa
(`"matmul currently supports only 2D inputs"`) — é uma limitação conhecida, não um crash.

Os testes de comparação com ONNX Runtime só existem quando o build foi feito com
`-WithOnnxTests` (ou `FUJIN_ENABLE_ONNXRUNTIME_TESTS=ON`); caso contrário, o
`test_mnist_end_to_end` compila sem o caso `CompareWithONNXRuntime`.

---

## Formatação e lint

```powershell
clang-format -i src\**\*.cpp src\**\*.h
clang-tidy src\**\*.cpp -p build\msvc-release
```

---

## VS Code

Abra a pasta raiz do projeto no VS Code. As extensões recomendadas são:

- **CMake Tools** (ms-vscode.cmake-tools)
- **C/C++** (ms-vscode.cpptools)

Para compilar dentro do VS Code, use o comando `CMake: Configure` com o preset
`windows-msvc-ninja-release` e depois `CMake: Build`.

---

## Instalar o CLI (fujin-cli)

```powershell
.\scripts\install.ps1 -AddToPath
```

Isso copia o binário + DLLs para `%LOCALAPPDATA%\fujin\bin` e adiciona ao PATH.
