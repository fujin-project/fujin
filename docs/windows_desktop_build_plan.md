: # Plano de Builds Desktop para Windows

Este documento descreve como serão gerados os builds nativos Windows do Fujin no futuro, sem alterar o fluxo de desenvolvimento WSL2 adotado na Fase 0.

## Quando este plano entra em ação

A partir da **Fase 3** do roadmap, quando forem desenvolvidos:

- `fujin-cli` (interface de linha de comando nativa Windows)
- App Desktop com **Dear ImGui** + **OpenCV**
- Empacotamento via **CPack** (`.exe` e `.AppImage` no Linux)

Até lá, o desenvolvimento continua **100% dentro do WSL2**.

---

## Objetivo do build Windows

Gerar artefatos nativos Windows a partir do mesmo código-fonte:

- `fujin-cli.exe`
- `fujin-desktop.exe`
- Instalador `.exe` (NSIS ou WiX)
- Pacote `.zip` portátil

---

## Stack de build Windows

| Componente | Ferramenta | Motivo |
|---|---|---|
| Compilador | **MSVC Build Tools 2022** | Necessário para compatibilidade com Dear ImGui, OpenCV e futuro CUDA no Windows |
| Build system | **CMake** | Mesmo `CMakeLists.txt` usado no WSL |
| Gerador | **Ninja** ou **Visual Studio 2022** | Ninja é mais rápido; VS2022 é mais fácil em CI |
| GUI | **Dear ImGui** + backend **GLFW/SDL2** + **OpenCV** | Stack definida na Fase 3 |
| Empacotamento | **CPack** + **NSIS** / **WiX** | Geração do instalador `.exe` |
| Gerenciador de deps | **vcpkg** ou binários pré-compilados | Obter OpenCV, GLFW/SDL2 de forma reprodutível |

---

## Presets CMake reservados

Os presets Windows já estão criados no `CMakePresets.json` com prefixo `[Future]`:

- `windows-vs2022-x64`
- `windows-msvc-ninja-debug`
- `windows-msvc-ninja-release`

Na Fase 3, eles serão ativados e podemos adicionar um novo preset específico para desktop:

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

> `CMAKE_MSVC_RUNTIME_LIBRARY: MultiThreaded` evita depender do Visual C++ Redistributable no computador do usuário final.

---

## Fluxo de build Windows (futuro)

### 1. Ambiente local (desenvolvedor)

Abrir o **Developer PowerShell for VS 2022**:

```powershell
cd F:\Projetos\fujin
cmake --preset windows-desktop-release
cmake --build --preset windows-desktop-release
```

### 2. CI/CD via GitHub Actions

Workflow `.github/workflows/build-windows.yml`:

```yaml
name: Build Windows Desktop
on:
  push:
    tags: ['v*']

jobs:
  build:
    runs-on: windows-latest
    steps:
      - uses: actions/checkout@v4
      - uses: microsoft/setup-msbuild@v2
      - name: Install dependencies
        run: |
          vcpkg install opencv4:x64-windows
          vcpkg install glfw3:x64-windows
      - name: Configure
        run: cmake --preset windows-desktop-release
      - name: Build
        run: cmake --build --preset windows-desktop-release
      - name: Package
        run: cpack -C Release --config build/windows-desktop-release/CPackConfig.cmake
      - name: Upload artifacts
        uses: actions/upload-artifact@v4
        with:
          name: fujin-windows
          path: build/windows-desktop-release/*.exe
```

### 3. Empacotamento

```powershell
cpack -C Release --config build/windows-desktop-release/CPackConfig.cmake
```

Saídas esperadas:

- `fujin-<version>-win64.exe`
- `fujin-<version>-win64.zip`

---

## Considerações importantes

### Separação de artefatos Linux/Windows

- Builds do WSL2 **não produzem `.exe`**.
- Builds do Windows **não produzem binários Linux**.
- A CI/CD será responsável por gerar ambos de forma automatizada.

### Compatibilidade de código

- O código C++20 deve compilar tanto no GCC/Clang (WSL2) quanto no MSVC (Windows).
- Diretivas condicionais (`#ifdef _WIN32`) devem ser usadas apenas para partes específicas do OS (ex.: caminhos, GUI nativa).

### CUDA no Windows

- O backend CUDA pode ser validado tanto no WSL2 quanto no Windows nativo.
- A prioridade é o WSL2, mas o Windows nativo será testado na CI para garantir compatibilidade.

### Espaço em disco

- A instalação do MSVC Build Tools consome ~10–12 GB no `C:`.
- Por isso, este ambiente só será instalado quando realmente necessário (Fase 3).
- Até lá, o desenvolvimento ocorre no WSL2 com disco virtual em outro drive.

---

## Checklist para ativação na Fase 3

- [ ] Instalar MSVC Build Tools 2022 + Windows SDK
- [ ] Instalar vcpkg e dependências desktop (OpenCV, GLFW/SDL2)
- [ ] Ativar preset `windows-desktop-release`
- [ ] Configurar CPack com NSIS ou WiX
- [ ] Criar workflow GitHub Actions para build Windows
- [ ] Gerar e testar instalador `.exe`
- [ ] Documentar instalação para usuários finais
