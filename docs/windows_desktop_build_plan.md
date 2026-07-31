# Builds Desktop para Windows

Este documento descreve o estado atual e os planos futuros para os builds
nativos Windows do Fujin.

> **Status:** o build Windows nativo (MSVC + Ninja) já é o **ambiente primário**
> de desenvolvimento. O `fujin-cli` é compilado e instalado como `.exe`.
> Empacotamento (instalador/zip) e o app desktop (Dear ImGui) são planos futuros.

---

## Estado atual (implementado)

- `fujin-cli.exe` — build nativo Windows via preset `windows-msvc-ninja-release`
- `fujin_env_check.exe` — smoke test do ambiente
- Instalação do CLI no PATH do usuário via `scripts/install.ps1 -AddToPath`
- Gerenciamento de dependências via **vcpkg manifest** (`vcpkg.json`):
  `protobuf` + `onnx` obrigatórios; `onnxruntime` opcional (feature `tests`)
- Auto-instalação de pré-requisitos: `scripts/ensure-prereqs.ps1 -AutoInstall`
- Descoberta automática do MSVC via `vswhere`: `scripts/enter_vcvars.ps1`

## Objetivo do build Windows (futuro)

Gerar artefatos nativos Windows empacotados a partir do mesmo código-fonte:

- `fujin-cli.exe` (✅ já existe como binário de build)
- `fujin-desktop.exe` (app GUI com Dear ImGui — **não iniciado**)
- Instalador `.exe` (NSIS ou WiX) — **não iniciado**
- Pacote `.zip` portátil — **não iniciado**

## Stack de build Windows

| Componente | Ferramenta | Motivo |
|---|---|---|
| Compilador | **MSVC Build Tools 2022** | Ambiente primário; compatível com CUDA no Windows |
| Build system | **CMake** | Mesmo `CMakeLists.txt` usado no WSL |
| Gerador | **Ninja** (primário) ou **Visual Studio 2022** (fallback) | Ninja é mais rápido; VS2022 é mais fácil em CI |
| Gerenciador de deps | **vcpkg** (manifest `vcpkg.json`) | Repro-dutível, sem caminhos absolutos |
| GUI (futuro) | **Dear ImGui** + backend **GLFW/SDL2** + **OpenCV** | Fase 3 do roadmap |
| Empacotamento (futuro) | **CPack** + **NSIS** / **WiX** | Geração do instalador `.exe` |

## Presets CMake existentes

Os presets Windows já estão criados e ativos no `CMakePresets.json`:

| Preset | Uso |
|---|---|
| `windows-msvc-ninja-release` | Build principal (primário) |
| `windows-msvc-ninja-debug` | Build de debug |
| `windows-vs2022-x64` | Fallback (funciona sem vcvars) |
| `windows-msvc-ninja-release-with-onnx-tests` | + teste de comparação com ONNX Runtime |

Para o futuro app desktop, adicionar um preset específico:

```json
{
  "name": "windows-desktop-release",
  "displayName": "Windows Desktop Release",
  "generator": "Ninja",
  "binaryDir": "${sourceDir}/build/windows-desktop-release",
  "cacheVariables": {
    "CMAKE_BUILD_TYPE": "Release",
    "FUJIN_BUILD_DESKTOP": "ON",
    "FUJIN_BUILD_CLI": "ON",
    "CMAKE_MSVC_RUNTIME_LIBRARY": "MultiThreaded"
  }
}
```

> `CMAKE_MSVC_RUNTIME_LIBRARY: MultiThreaded` evita depender do Visual C++
> Redistributable no computador do usuário final.

## Fluxo de build Windows

### 1. Ambiente local (desenvolvedor)

```powershell
.\scripts\build_windows.ps1 -Setup   # 1ª vez
.\scripts\build_windows.ps1          # builds seguintes
```

### 2. Empacotamento (futuro)

```powershell
cpack -C Release --config build/windows-desktop-release/CPackConfig.cmake
```

Saídas esperadas:

- `fujin-<version>-win64.exe`
- `fujin-<version>-win64.zip`

### 3. CI/CD via GitHub Actions (futuro)

Workflow `.github/workflows/build-windows.yml` (esboço):

```yaml
name: Build Windows
on:
  push:
    tags: ['v*']

jobs:
  build:
    runs-on: windows-latest
    steps:
      - uses: actions/checkout@v4
      - uses: microsoft/setup-msbuild@v2
      - name: Configure
        run: cmake --preset windows-msvc-ninja-release
      - name: Build
        run: cmake --build --preset windows-msvc-ninja-release
      - name: Upload artifacts
        uses: actions/upload-artifact@v4
        with:
          name: fujin-windows
          path: build/msvc-release/src/*.exe
```

## Considerações importantes

### Separação de artefatos Linux/Windows

- Builds do WSL2 **não produzem `.exe`**.
- Builds do Windows **não produzem binários Linux**.
- A CI/CD será responsável por gerar ambos de forma automatizada.

### Compatibilidade de código

- O código C++20 deve compilar tanto no GCC/Clang (WSL2) quanto no MSVC (Windows).
- Diretivas condicionais (`#ifdef _WIN32`) devem ser usadas apenas para partes
  específicas do OS (ex.: caminhos, GUI nativa).

### CUDA no Windows

- O backend CUDA é desabilitado por padrão (`FUJIN_ENABLE_CUDA=OFF`).
- Pode ser habilitado com `-DFUJIN_ENABLE_CUDA=ON` (requer CUDA Toolkit 11+).

### Espaço em disco

- A instalação do MSVC Build Tools consome ~10–12 GB.
- O vcpkg compila as dependências do projeto em ~1-2 GB em `installed/`.

## Checklist para o app desktop (Fase 3)

- [ ] Instalar/validar MSVC Build Tools 2022 + Windows SDK
- [ ] Adicionar dependências desktop via vcpkg (OpenCV, GLFW/SDL2) como feature
- [ ] Criar preset `windows-desktop-release`
- [ ] Implementar app GUI (Dear ImGui)
- [ ] Configurar CPack com NSIS ou WiX
- [ ] Criar workflow GitHub Actions para build Windows
- [ ] Gerar e testar instalador `.exe`
- [ ] Documentar instalação para usuários finais
