#Requires -Version 5.1
<#
.SYNOPSIS
    Build helper for Fujin on Windows with MSVC + Ninja.

.PARAMETER Config
    Build configuration: Release (default) or Debug.
.PARAMETER Preset
    CMake preset to use. Overrides Config.
.PARAMETER Setup
    Install missing prerequisites automatically (MSVC, CMake, Ninja, vcpkg).
.PARAMETER SkipPrereqs
    Skip prerequisite check (useful if already verified).
#>

param(
    [ValidateSet('Release', 'Debug')]
    [string]$Config = 'Release',
    [string]$Preset = '',
    [switch]$Setup,
    [switch]$SkipPrereqs,
    [switch]$WithOnnxTests
)

$rootDir = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $rootDir

# 1. Ensure prerequisites
if ($Setup) {
    Write-Host "Verificando pre-requisitos..." -ForegroundColor Cyan
    & "$PSScriptRoot\ensure-prereqs.ps1" -AutoInstall
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Pre-requisitos nao atendidos."
        exit $LASTEXITCODE
    }
} elseif (-not $SkipPrereqs) {
    # Quick check only
    $missing = @()
    if (-not (Get-Command "cmake" -ErrorAction SilentlyContinue)) { $missing += "CMake" }
    if (-not (Get-Command "ninja" -ErrorAction SilentlyContinue)) { $missing += "Ninja" }
    if (-not (Get-Command "cl" -ErrorAction SilentlyContinue)) { $missing += "MSVC" }
    if (-not $env:VCPKG_ROOT) { $missing += "VCPKG_ROOT (vcpkg)" }
    if ($missing.Count -gt 0) {
        Write-Warning "Ferramentas faltando: $($missing -join ', ')"
        Write-Warning "Execute: .\scripts\build_windows.ps1 -Setup"
        Write-Warning "Ou verifique: .\scripts\ensure-prereqs.ps1"
        if ($Setup -eq $false) {
            Write-Host "Prosseguindo mesmo assim... (pode falhar)" -ForegroundColor Yellow
        }
    }
}

# 2. Load vcvars
. "$PSScriptRoot\enter_vcvars.ps1"

# 3. Choose preset
if (-not $Preset) {
    if ($WithOnnxTests) {
        $Preset = 'windows-msvc-ninja-release-with-onnx-tests'
    } elseif ($Config -eq 'Release') {
        $Preset = 'windows-msvc-ninja-release'
    } else {
        $Preset = 'windows-msvc-ninja-debug'
    }
}

# 4. Configure and build
Write-Host "Configurando preset: $Preset" -ForegroundColor Cyan
# Explicitly pass CMAKE_TOOLCHAIN_FILE and VCPKG_ROOT to override auto-detection
if ($env:VCPKG_ROOT) {
    $toolchain = Join-Path $env:VCPKG_ROOT "scripts\buildsystems\vcpkg.cmake"
    if (Test-Path $toolchain) {
        cmake --preset $Preset "-DCMAKE_TOOLCHAIN_FILE=$toolchain" "-DVCPKG_ROOT=$env:VCPKG_ROOT"
    } else {
        cmake --preset $Preset
    }
} else {
    cmake --preset $Preset
}
if ($LASTEXITCODE -ne 0) {
    Write-Error "Configuracao falhou"
    exit $LASTEXITCODE
}

Write-Host "Compilando..." -ForegroundColor Cyan
cmake --build --preset $Preset
if ($LASTEXITCODE -ne 0) {
    Write-Error "Build falhou"
    exit $LASTEXITCODE
}

Write-Host ""
Write-Host "Build concluido com sucesso." -ForegroundColor Green
Write-Host "Execute: .\build\msvc-$Config\fujin_env_check.exe" -ForegroundColor Green
