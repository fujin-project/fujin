#Requires -Version 5.1
<#
.SYNOPSIS
    Setup completo do Fujin (Rust) em Windows com um unico comando.

.DESCRIPTION
    Executa, em ordem:
      1. Pre-requisitos: rustup (se ausente) + protoc (se ausente, em tools\protoc)
      2. Build do projeto (Release)
      3. Testes (cargo test)
      4. Instalacao do fujin-cli em ~\.cargo\bin (via cargo install)

.PARAMETER SkipPrereqs
    Pula a etapa de instalacao de pre-requisitos.
.PARAMETER SkipTests
    Pula a etapa de testes.
.PARAMETER SkipInstall
    Pula a etapa de instalacao do fujin-cli.
.PARAMETER Debug
    Compila em Debug em vez de Release (apenas testes, nao instala).

.EXAMPLE
    .\setup.ps1
    .\setup.ps1 -SkipInstall
#>

param(
    [switch]$SkipPrereqs,
    [switch]$SkipTests,
    [switch]$SkipInstall,
    [switch]$Debug
)

$rootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $rootDir

function Write-Step { param([string]$msg) Write-Host "`n=== $msg ===" -ForegroundColor Cyan }
function Write-OK { param([string]$msg) Write-Host "  [OK] $msg" -ForegroundColor Green }

Write-Host "Fujin Setup - Windows (Rust)" -ForegroundColor White
Write-Host "=============================="

# --- 1. Prerequisites ---
if (-not $SkipPrereqs) {
    Write-Step "1/4 Pre-requisitos"

    $haveCargo = Get-Command cargo -ErrorAction SilentlyContinue
    if (-not $haveCargo) {
        Write-Host "  rustup nao encontrado. Instalando via winget..."
        winget install --id Rustlang.Rustup -e --accept-source-agreements --accept-package-agreements
        if ($LASTEXITCODE -ne 0) {
            Write-Error "Falha ao instalar rustup. Abortando."
            exit 1
        }
        # PATH nao esta atualizado nesta sessao; usa o caminho direto.
        $cargoPath = Join-Path $env:USERPROFILE ".cargo\bin"
        $env:PATH = "$cargoPath;$env:PATH"
    }
    Write-OK "cargo: $(cargo --version)"

    $protocDir = Join-Path $rootDir "tools\protoc"
    $protoc = Join-Path $protocDir "protoc.exe"
    if (-not (Test-Path $protoc)) {
        Write-Host "  protoc nao encontrado. Baixando para tools\protoc..."
        New-Item -ItemType Directory -Force -Path $protocDir | Out-Null
        $ver = "v25.3"
        $f = "protoc-25.3-win64.zip"
        $zip = Join-Path $env:TEMP $f
        Invoke-WebRequest -Uri "https://github.com/protocolbuffers/protobuf/releases/download/$ver/$f" -OutFile $zip -UseBasicParsing
        Expand-Archive -Path $zip -DestinationPath (Join-Path $env:TEMP "protoc") -Force
        Copy-Item (Join-Path $env:TEMP "protoc\bin\protoc.exe") $protoc -Force
        Copy-Item -Recurse -Force (Join-Path $env:TEMP "protoc\include") $protocDir
        Write-OK "protoc baixado"
    } else {
        Write-OK "protoc: $($protoc)"
    }
} else {
    Write-Step "1/4 Pre-requisitos (pulado)"
}

# --- 2. Build ---
Write-Step "2/4 Build ($(if ($Debug) { 'Debug' } else { 'Release' }))"
cargo build $(if ($Debug) { '--verbose' } else { '--release' })
if ($LASTEXITCODE -ne 0) {
    Write-Error "Build falhou. Abortando."
    exit 1
}
Write-OK "Build concluido"

# --- 3. Tests ---
if (-not $SkipTests) {
    Write-Step "3/4 Testes (cargo test)"
    cargo test
    if ($LASTEXITCODE -ne 0) {
        Write-Warning "Alguns testes falharam (veja saida acima)."
    } else {
        Write-OK "Todos os testes passaram"
    }
} else {
    Write-Step "3/4 Testes (pulado)"
}

# --- 4. Install CLI ---
if (-not $SkipInstall -and -not $Debug) {
    Write-Step "4/4 Instalacao do fujin-cli (cargo install --path crates/fujin-cli)"
    cargo install --path crates/fujin-cli --root "$env:USERPROFILE\.cargo" --locked
    if ($LASTEXITCODE -ne 0) {
        Write-Warning "Instalacao do CLI falhou (veja saida acima)."
    } else {
        Write-OK "fujin-cli instalado em ~\.cargo\bin"
    }
} else {
    Write-Step "4/4 Instalacao do fujin-cli (pulado)"
}

Write-Host ""
Write-Host "Setup concluido." -ForegroundColor Green
Write-Host "Para usar: fujin-cli --help" -ForegroundColor Green
