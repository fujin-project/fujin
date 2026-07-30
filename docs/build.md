# Build do Fujin

O desenvolvimento do Fujin é feito **no Windows nativo com MSVC + Ninja**.  
O WSL2/Ubuntu é usado apenas como ambiente secundário para validação do baseline Linux.

---

## Windows nativo (primário)

### Pré-requisitos já instalados

- CMake 4.2.1 em `E:\Tools\CMake-4.2.1`
- LLVM 19.1.7 (`clang-format`, `clang-tidy`) em `E:\Tools\LLVM`
- MSVC Build Tools 2022 em `E:\BuildTools2022`
- Windows SDK 10.0.26100
- Ninja em `E:\Python\Scripts`
- Git, Python

### Build rápido com Ninja

Abra qualquer PowerShell e execute:

```powershell
.\scripts\build_windows.ps1
.\build\msvc-release\fujin_env_check.exe
```

O script carrega as variáveis de ambiente do MSVC automaticamente.

### Build passo a passo (sem script)

```powershell
# 1. Carregar ambiente MSVC
. .\scripts\enter_vcvars.ps1

# 2. Configurar com preset Ninja
cmake --preset windows-msvc-ninja-release

# 3. Compilar
cmake --build --preset windows-msvc-ninja-release

# 4. Executar
.\build\msvc-release\fujin_env_check.exe
```

### Fallback: Visual Studio 2022 generator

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

## Formatação e lint

```powershell
clang-format -i src\**\*.cpp src\**\*.h
clang-tidy src\**\*.cpp -p build\msvc-release
```

## VS Code

Abra a pasta `F:\Projetos\fujin` no VS Code. Extensões recomendadas:

- **CMake Tools** (ms-vscode.cmake-tools)
- **C/C++** (ms-vscode.cpptools)
- **clangd** (opcional)

Para compilar dentro do VS Code, use o comando `CMake: Configure` com o preset
`windows-msvc-ninja-release` e depois `CMake: Build`.

---

## Build desktop nativo (.exe instalável)

Documentado em `docs/windows_desktop_build_plan.md`. Será ativado na Fase 3.
