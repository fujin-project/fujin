#!/usr/bin/env bash
set -euo pipefail

# Build helper para desenvolvimento Fujin dentro do WSL2.
# Uso: ./scripts/build_wsl.sh [preset]
# Presets validos: wsl-gcc-release (padrao), wsl-clang-release

PRESET="${1:-wsl-gcc-release}"

case "$PRESET" in
    wsl-gcc-release|wsl-clang-release)
        ;;
    *)
        echo "Preset desconhecido: $PRESET"
        echo "Use: wsl-gcc-release ou wsl-clang-release"
        exit 1
        ;;
esac

echo "Configurando preset: $PRESET"
cmake --preset "$PRESET"

echo "Compilando..."
cmake --build --preset "$PRESET"

echo ""
echo "Build concluido com sucesso."
echo "Verifique o executavel em: build/$PRESET/fujin_env_check"
