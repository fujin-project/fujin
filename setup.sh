#!/usr/bin/env bash
set -euo pipefail

# Setup completo do Fujin (Rust) em Linux com um unico comando.
# Executa, em ordem:
#   1. Pre-requisitos: rustup (se ausente) + protoc (via apt/dnf/pacman)
#   2. Build do projeto (Release)
#   3. Testes (cargo test)
#   4. Instalacao do fujin-cli em ~/.cargo/bin (via cargo install)
#
# Uso: ./setup.sh [--skip-prereqs] [--skip-tests] [--skip-install]

SKIP_PREREQS=0
SKIP_TESTS=0
SKIP_INSTALL=0

for arg in "$@"; do
    case "$arg" in
        --skip-prereqs) SKIP_PREREQS=1 ;;
        --skip-tests)   SKIP_TESTS=1 ;;
        --skip-install) SKIP_INSTALL=1 ;;
        *) echo "Argumento desconhecido: $arg"; exit 1 ;;
    esac
done

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

log() { printf '\n=== %s ===\n' "$1"; }
ok()  { printf '  [OK] %s\n' "$1"; }

# --- 1. Prerequisites ---
if [ "$SKIP_PREREQS" -eq 0 ]; then
    log "1/4 Pre-requisitos"

    if ! command -v cargo >/dev/null 2>&1; then
        echo "rustup nao encontrado. Instalando via rustup.rs..."
        curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
        export PATH="$HOME/.cargo/bin:$PATH"
    fi
    ok "cargo: $(cargo --version)"

    if ! command -v protoc >/dev/null 2>&1; then
        echo "protoc nao encontrado. Instalando via gerenciador de pacotes..."
        if command -v apt-get >/dev/null 2>&1; then
            sudo apt-get update && sudo apt-get install -y protobuf-compiler
        elif command -v dnf >/dev/null 2>&1; then
            sudo dnf install -y protobuf-compiler
        elif command -v pacman >/dev/null 2>&1; then
            sudo pacman -S --noconfirm protobuf
        else
            echo "Gerenciador de pacotes nao suportado. Instale 'protoc' manualmente."
            exit 1
        fi
    fi
    ok "protoc: $(protoc --version)"
else
    log "1/4 Pre-requisitos (pulado)"
fi

# --- 2. Build ---
log "2/4 Build (Release)"
cargo build --release
ok "Build concluido"

# --- 3. Tests ---
if [ "$SKIP_TESTS" -eq 0 ]; then
    log "3/4 Testes (cargo test)"
    cargo test || echo "AVISO: alguns testes falharam (veja saida acima)."
else
    log "3/4 Testes (pulado)"
fi

# --- 4. Install CLI ---
if [ "$SKIP_INSTALL" -eq 0 ]; then
    log "4/4 Instalacao do fujin-cli (cargo install)"
    cargo install --path crates/fujin-cli --root "$HOME/.cargo" --locked
    ok "fujin-cli instalado em ~/.cargo/bin (adicione ~/.cargo/bin ao PATH)"
else
    log "4/4 Instalacao do fujin-cli (pulado)"
fi

echo ""
echo "Setup concluido."
echo "Para usar: fujin-cli --help"
