# Plan: Build Portátil + Auto-instalação de Pré-requisitos

## Summary
Tornar o build do Fujin portátil, substituindo caminhos absolutos por descoberta
automática (`vswhere.exe`, `VCPKG_ROOT`, PATH), auto-instalação de dependências
via vcpkg manifest e setup completo com **um único comando** em Windows e Linux.

## O que foi feito

### Dependências e build rápido
- `vcpkg.json` — declara dependências (protobuf, onnx) + feature `tests` (onnxruntime)
- ONNX Runtime movido para fora do build padrão: só é compilado/vinculado nos testes
  de comparação (`-WithOnnxTests` / `FUJIN_ENABLE_ONNXRUNTIME_TESTS=ON`), porque puxa
  ~25 dependências pesadas (boost, eigen3, ...) que tornavam o build 30-60 min.
  Garantido: o build do usuário final **não carrega** o ONNX Runtime.

### Setup com um comando
- `setup.ps1` (raiz) — Windows: pre-requisitos + build + testes + instalar CLI no PATH.
  Flags: `-SkipPrereqs`, `-SkipTests`, `-SkipInstall`, `-Debug`, `-WithOnnxTests`
- `setup.sh` (raiz) — Linux: instala pacotes (apt/dnf/pacman), clona vcpkg, build,
  testes e instala `fujin-cli` em `~/.local/bin`. Flags: `--skip-*`, `--clang`
- `CMakePresets.json` — novos presets `linux-gcc-release` / `linux-clang-release`
- `docs/build.md`, `README.md`, `USER_GUIDE.md`, `DEVELOPER_GUIDE.md` — fluxo de 1 comando

### Código auto-descritivo
- **Zero comentários** em `src/` e `tests/` (verificado por grep)
- `onnx_importer.cpp` — extraído em funções nomeadas (`create_tensors_for_*`,
  `process_nodes`, `rename_onnx_attributes_to_fujin`, ...)
- `unet2d.cpp` — extraído em `build_encoder` / `build_bottleneck` / `build_decoder_stage`
  / `build_output_conv`; **bug corrigido**: ordem dos skip connections estava
  invertida (e2/e6), causando access violation no concat (teste unet passava crashando)
- `graph.cpp` — extraído em `find_producer` / `find_consumers` / `compute_in_degrees`
- `cuda_backend.cpp` — TODOs substituídos por `throw` explícito

### Estrutura de pastas
- `src/core/backends/onnxruntime_interop/` → **`src/core/interop/onnx/`**
  (o importador ONNX não é um backend de execução; confusão eliminada)

### IDE
- CUDA: `find_package(CUDAToolkit QUIET)` agora roda **sempre** (não só com
  `FUJIN_ENABLE_CUDA=ON`) + `target_include_directories` com
  `${CUDAToolkit_INCLUDE_DIRS}` → IntelliSense resolve `<cuda_runtime.h>` mesmo
  sem habilitar o backend CUDA
- VS Code: preset default mudou para `windows-vs2022-x64` (não depende de vcvars;
  corrige `LNK1104: kernel32.lib` que ocorria com Ninja sem vcvars no VS Code)

### Infraestrutura (sessões anteriores)
- `scripts/ensure-prereqs.ps1`, `enter_vcvars.ps1`, `build_windows.ps1`,
  `install.ps1`, `check_env.ps1` — sem caminhos absolutos
- `src/CMakeLists.txt` — `find_package(ONNX CONFIG)` / `protobuf`

## Status

| Item | Status |
|------|--------|
| Setup com 1 comando (Windows `setup.ps1`) | ✅ Validado (build + testes) |
| Setup com 1 comando (Linux `setup.sh`) | ✅ Criado (sintaxe não testada sem WSL) |
| ONNX Runtime fora do build do usuário | ✅ |
| Zero comentários explicativos em src/ e tests/ | ✅ |
| `interop/onnx/` no lugar de `backends/onnxruntime_interop/` | ✅ |
| IntelliSense CUDA funcionando | ✅ (toolkit detectado, includes expostos) |
| VS Code sem erro LNK1104 | ✅ (preset VS2022) |
| Regressão unet (skip connections) corrigida | ✅ (6/7 testes, baseline) |
| Documentação atualizada | ✅ |
