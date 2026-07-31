#Requires -Version 5.1
<#
.SYNOPSIS
    Setup completo do Fujin em Windows com um unico comando.

.DESCRIPTION
    Executa, em ordem:
      1. Instalacao de pre-requisitos (MSVC, CMake, Ninja, Git, vcpkg)
      2. Build do projeto (Release)
      3. Testes (ctest)
      4. Instalacao do fujin-cli no PATH

.PARAMETER SkipPrereqs
    Pula a etapa de instalacao de pre-requisitos.
.PARAMETER SkipTests
    Pula a etapa de testes (ctest).
.PARAMETER SkipInstall
    Pula a etapa de instalacao do fujin-cli no PATH.
.PARAMETER Debug
    Compila em Debug em vez de Release.
.PARAMETER WithOnnxTests
    Habilita os testes de comparacao com ONNX Runtime (1o build demora).

.EXAMPLE
    .\setup.ps1
    .\setup.ps1 -SkipInstall
#>

param(
    [switch]$SkipPrereqs,
    [switch]$SkipTests,
    [switch]$SkipInstall,
    [switch]$Debug,
    [switch]$WithOnnxTests
)

$rootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $rootDir

$Config = if ($Debug) { "Debug" } else { "Release" }
$Preset = if ($WithOnnxTests) {
    "windows-msvc-ninja-release-with-onnx-tests"
} elseif ($Debug) {
    "windows-msvc-ninja-debug"
} else {
    "windows-msvc-ninja-release"
}
$BuildDir = if ($WithOnnxTests) {
    "build\msvc-release-onnx"
} elseif ($Debug) {
    "build\msvc-debug"
} else {
    "build\msvc-release"
}

function Write-Step { param([string]$msg) Write-Host "`n=== $msg ===" -ForegroundColor Cyan }
function Write-OK { param([string]$msg) Write-Host "  [OK] $msg" -ForegroundColor Green }

Write-Host "Fujin Setup - Windows ($Config)" -ForegroundColor White
Write-Host "======================================="

# --- 1. Prerequisites ---
if (-not $SkipPrereqs) {
    Write-Step "1/4 Pre-requisitos"
    & "$rootDir\scripts\ensure-prereqs.ps1" -AutoInstall
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Pre-requisitos nao atendidos. Abortando."
        exit 1
    }
} else {
    Write-Step "1/4 Pre-requisitos (pulado)"
}

# --- 2. Build ---
Write-Step "2/4 Build ($Preset)"
& "$rootDir\scripts\build_windows.ps1" -Preset $Preset -SkipPrereqs
if ($LASTEXITCODE -ne 0) {
    Write-Error "Build falhou. Abortando."
    exit 1
}
Write-OK "Build concluido"

# --- 3. Tests ---
if (-not $SkipTests) {
    Write-Step "3/4 Testes (ctest)"
    $savedErrorActionPreference = $ErrorActionPreference
    . "$rootDir\scripts\enter_vcvars.ps1"
    $ErrorActionPreference = $savedErrorActionPreference
    if ($?) {
        ctest --test-dir $BuildDir --output-on-failure
        if ($LASTEXITCODE -ne 0) {
            Write-Warning "Alguns testes falharam (veja saida acima)."
        } else {
            Write-OK "Todos os testes passaram"
        }
    }
} else {
    Write-Step "3/4 Testes (pulado)"
}

# --- 4. Install CLI ---
if (-not $SkipInstall) {
    Write-Step "4/4 Instalacao do fujin-cli"
    & "$rootDir\scripts\install.ps1" -SkipBuild -SkipTests -AddToPath -Preset $Preset
    if ($LASTEXITCODE -ne 0) {
        Write-Warning "Instalacao do CLI falhou (use .\scripts\install.ps1 para tentar novamente)."
    } else {
        Write-OK "fujin-cli instalado no PATH"
    }
} else {
    Write-Step "4/4 Instalacao do fujin-cli (pulado)"
}

Write-Host ""
Write-Host "Setup concluido." -ForegroundColor Green
Write-Host "Para usar: fujin-cli --help" -ForegroundColor Green
