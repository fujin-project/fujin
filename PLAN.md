# Plan: Build Portátil + Auto-instalação de Pré-requisitos

## Summary
Tornar o build do Fujin portátil, substituindo caminhos absolutos por descoberta
automática (`vswhere.exe`, `VCPKG_ROOT`, PATH) e auto-instalação de dependências
via vcpkg manifest + scripts PowerShell.

## O que foi feito

- `vcpkg.json` — declara dependências (protobuf, onnx) + feature `tests` (onnxruntime)
- ONNX Runtime movido para fora do build padrão: só é compilado/vinculado nos testes
  de comparação (`-WithOnnxTests` / `FUJIN_ENABLE_ONNXRUNTIME_TESTS=ON`), porque puxa
  ~25 dependências pesadas (boost, eigen3, ...) que tornavam o build 30-60 min
- `scripts/ensure-prereqs.ps1` — detecta e instala MSVC, CMake, Ninja, Git, vcpkg
- `scripts/enter_vcvars.ps1` — usa `vswhere.exe` em vez de caminho fixo
- `scripts/build_windows.ps1` — parâmetro `-Setup` e `-WithOnnxTests`
- `scripts/install.ps1` — descoberta automática de MSVC e vcpkg
- `scripts/check_env.ps1` — sem caminhos absolutos
- `src/CMakeLists.txt` — simplificado, usa `find_package(ONNX CONFIG)`
- `.vscode/settings.json` — sem caminhos absolutos, confia no CMake Tools
- `docs/build.md` e `README.md` — instruções genéricas

## Status

| Item | Status |
|------|--------|
| vcpkg.json com dependências | ✅ |
| Script de auto-instalação (ensure-prereqs) | ✅ |
| Descoberta MSVC via vswhere | ✅ |
| Parâmetro -Setup no build_windows | ✅ |
| Install.ps1 sem caminhos absolutos | ✅ |
| CMakeLists.txt simplificado | ✅ |
| VS Code settings portátil | ✅ |
| Documentação atualizada | ✅ |
| Build verificado | ✅ |
