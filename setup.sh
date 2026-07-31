#!/usr/bin/env bash
set -euo pipefail

# Setup completo do Fujin em Linux com um unico comando.
# Executa, em ordem:
#   1. Instalacao de pre-requisitos (via apt/dnf/pacman)
#   2. vcpkg (clone + bootstrap se ausente)
#   3. Build do projeto (Release)
#   4. Testes (ctest)
#   5. Instalacao do fujin-cli em ~/.local/bin
#
# Uso: ./setup.sh [--skip-prereqs] [--skip-tests] [--skip-install] [--clang]

SKIP_PREREQS=0
SKIP_TESTS=0
SKIP_INSTALL=0
COMPILER="gcc"

for arg in "$@"; do
    case "$arg" in
        --skip-prereqs) SKIP_PREREQS=1 ;;
        --skip-tests)   SKIP_TESTS=1 ;;
        --skip-install) SKIP_INSTALL=1 ;;
        --clang)        COMPILER="clang" ;;
        *) echo "Argumento desconhecido: $arg"; exit 1 ;;
    esac
done

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

PRESET="linux-$COMPILER-release"
BUILD_DIR="build/$PRESET"

log()  { printf '\n=== %s ===\n' "$1"; }
ok()   { printf '  [OK] %s\n' "$1"; }

# --- 1. Prerequisites ---
if [ "$SKIP_PREREQS" -eq 0 ]; then
    log "1/5 Pre-requisitos"

    install_packages() {
        local pkgs=("$@")
        if command -v apt-get >/dev/null 2>&1; then
            sudo apt-get update
            sudo apt-get install -y "${pkgs[@]}"
        elif command -v dnf >/dev/null 2>&1; then
            sudo dnf install -y "${pkgs[@]}"
        elif command -v pacman >/dev/null 2>&1; then
            sudo pacman -S --noconfirm "${pkgs[@]}"
        else
            echo "Gerenciador de pacotes nao suportado. Instale manualmente: ${pkgs[*]}"
            exit 1
        fi
    }

    if command -v apt-get >/dev/null 2>&1; then
        install_packages build-essential cmake ninja-build git curl zip unzip tar pkg-config
    elif command -v dnf >/dev/null 2>&1; then
        install_packages gcc-c++ cmake ninja-build git curl zip unzip tar pkgconfig
    elif command -v pacman >/dev/null 2>&1; then
        install_packages base-devel cmake ninja git curl zip unzip tar pkg-config
    fi
    ok "Pacotes de build instalados"
else
    log "1/5 Pre-requisitos (pulado)"
fi

# --- 2. vcpkg ---
log "2/5 vcpkg"
if [ -z "${VCPKG_ROOT:-}" ] && [ -d "$HOME/vcpkg" ]; then
    export VCPKG_ROOT="$HOME/vcpkg"
fi
if [ -z "${VCPKG_ROOT:-}" ]; then
    export VCPKG_ROOT="$HOME/vcpkg"
    if [ ! -d "$VCPKG_ROOT" ]; then
        echo "Clonando vcpkg em $VCPKG_ROOT..."
        git clone https://github.com/microsoft/vcpkg.git "$VCPKG_ROOT"
        "$VCPKG_ROOT/bootstrap-vcpkg.sh"
    fi
fi
ok "vcpkg em $VCPKG_ROOT"

# --- 3. Build ---
log "3/5 Build ($PRESET)"
cmake --preset "$PRESET"
cmake --build --preset "$PRESET"
ok "Build concluido"

# --- 4. Tests ---
if [ "$SKIP_TESTS" -eq 0 ]; then
    log "4/5 Testes (ctest)"
    ctest --test-dir "$BUILD_DIR" --output-on-failure || echo "AVISO: alguns testes falharam (veja saida acima)."
else
    log "4/5 Testes (pulado)"
fi

# --- 5. Install CLI ---
if [ "$SKIP_INSTALL" -eq 0 ]; then
    log "5/5 Instalacao do fujin-cli"
    BIN_DIR="${HOME}/.local/bin"
    mkdir -p "$BIN_DIR"
    cp "$BUILD_DIR/src/fujin-cli" "$BIN_DIR/"
    if [ -d "$BUILD_DIR/src" ]; then
        find "$BUILD_DIR" -maxdepth 2 -name '*.so*' -exec cp -f {} "$BIN_DIR/" \;
    fi
    ok "fujin-cli instalado em $BIN_DIR (adicione ao PATH se necessario)"
else
    log "5/5 Instalacao do fujin-cli (pulado)"
fi

echo ""
echo "Setup concluido."
echo "Para usar: export PATH=\"\$HOME/.local/bin:\$PATH\" && fujin-cli --help"
