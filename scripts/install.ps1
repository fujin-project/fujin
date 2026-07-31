#Requires -Version 5.1
<#
.SYNOPSIS
    Instala o fujin-cli e suas dependencias de runtime automaticamente.

.PARAMETER Prefix
    Diretorio de instalacao (padrao: %LOCALAPPDATA%\fujin).
.PARAMETER AddToPath
    Adiciona o diretorio de instalacao ao PATH do usuario.
.PARAMETER SkipBuild
    Usa build existente em vez de compilar novamente.
.PARAMETER SkipTests
    Pula verificacao pos-instalacao.
.PARAMETER Preset
    CMake preset para build.
.PARAMETER Setup
    Instala pre-requisitos automaticamente (MSVC, CMake, Ninja, vcpkg).
#>

param(
    [string]$Prefix = "$env:LOCALAPPDATA\fujin",
    [switch]$AddToPath,
    [switch]$SkipBuild,
    [switch]$SkipTests,
    [string]$Preset = "windows-msvc-ninja-release",
    [switch]$Setup
)

$ErrorActionPreference = "Stop"

$rootDir = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $rootDir

function Write-Ok {
    param([string]$msg)
    Write-Host "  [OK] $msg" -ForegroundColor Green
}

# --- 1. Ensure prerequisites ---
if ($Setup) {
    Write-Host "=== Verificando pre-requisitos ===" -ForegroundColor Cyan
    & "$PSScriptRoot\ensure-prereqs.ps1" -AutoInstall
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Pre-requisitos nao atendidos."
        exit 1
    }
}

# --- 2. Check prerequisites ---
Write-Host "=== Verificando ferramentas ===" -ForegroundColor Cyan

$missing = @()
if (-not (Get-Command "cmake" -ErrorAction SilentlyContinue)) { $missing += "CMake" }
if (-not (Get-Command "ninja" -ErrorAction SilentlyContinue)) { $missing += "Ninja" }
if (-not (Get-Command "cl" -ErrorAction SilentlyContinue)) { $missing += "MSVC" }

if ($missing.Count -gt 0) {
    Write-Error "[ERR] Faltam: $($missing -join ', ')"
    Write-Error "Execute: .\scripts\install.ps1 -Setup"
    Write-Error "Ou:      .\scripts\ensure-prereqs.ps1 -AutoInstall"
    exit 1
}

Write-Ok "Ferramentas OK"

# --- 3. Build ---
if (-not $SkipBuild) {
    Write-Host "=== Compilando Fujin (preset: $Preset) ===" -ForegroundColor Cyan
    if (Test-Path ".\scripts\build_windows.ps1") {
        & ".\scripts\build_windows.ps1" -Preset $Preset -SkipPrereqs 2>&1 | ForEach-Object {
            if ($_ -match "Build falhou") { throw "Build falhou" }
            Write-Host "  $_"
        }
    } else {
        . .\scripts\enter_vcvars.ps1
        cmake --preset $Preset
        cmake --build --preset $Preset
    }
    Write-Ok "Build concluido"
} else {
    Write-Ok "Usando build existente"
}

# --- 4. Install ---
Write-Host "=== Instalando em: $Prefix ===" -ForegroundColor Cyan

$binDir = Join-Path $Prefix "bin"
New-Item -ItemType Directory -Path $binDir -Force | Out-Null

# Determine build directory from preset
if ($Preset -like "*ninja*") {
    $buildDir = if ($Preset -like "*debug*") { "build\msvc-debug" } else { "build\msvc-release" }
} elseif ($Preset -like "*vs2022*") {
    $buildDir = if ($Preset -like "*debug*") { "build\vs2022\Debug" } else { "build\vs2022\Release" }
} else {
    $buildDir = "build\msvc-release"
}

$cliSrc = Join-Path $buildDir "src\fujin-cli.exe"
if (-not (Test-Path $cliSrc)) {
    $alternatives = @(
        "build\msvc-release\src\fujin-cli.exe",
        "build\msvc-debug\src\fujin-cli.exe",
        "build\vs2022\Release\src\fujin-cli.exe",
        "build\vs2022\Debug\src\fujin-cli.exe"
    )
    foreach ($alt in $alternatives) {
        if (Test-Path $alt) { $cliSrc = $alt; break }
    }
}

if (-not (Test-Path $cliSrc)) {
    Write-Error "[ERR] fujin-cli.exe nao encontrado. Compile primeiro ou use -SkipBuild com build existente."
    exit 1
}

Copy-Item -Path $cliSrc -Destination $binDir -Force
Write-Ok "Copiado fujin-cli.exe"

# Copy runtime DLLs from build directory
$srcDir = Split-Path $cliSrc -Parent
$dlls = @("libprotobuf.dll", "abseil_dll.dll")
foreach ($dll in $dlls) {
    $srcDll = Join-Path $srcDir $dll
    if (Test-Path $srcDll) {
        Copy-Item -Path $srcDll -Destination $binDir -Force
        Write-Ok "Copiado $dll"
    }
}

# Fallback from vcpkg
if ($env:VCPKG_ROOT) {
    $vcpkgBin = "$env:VCPKG_ROOT\installed\x64-windows\bin"
    foreach ($dll in $dlls) {
        $srcDll = Join-Path $vcpkgBin $dll
        $dstDll = Join-Path $binDir $dll
        if ((Test-Path $srcDll) -and (-not (Test-Path $dstDll))) {
            Copy-Item -Path $srcDll -Destination $binDir -Force
            Write-Ok "Copiado $dll (vcpkg)"
        }
    }
}

# --- 5. Add to PATH ---
if ($AddToPath) {
    $currentPath = [Environment]::GetEnvironmentVariable("Path", "User")
    if ($currentPath -notlike "*$binDir*") {
        $newPath = $currentPath + ";" + $binDir
        [Environment]::SetEnvironmentVariable("Path", $newPath, "User")
        Write-Ok "Adicionado ao PATH do usuario"
        Write-Host "  Reinicie o terminal para o PATH atualizar." -ForegroundColor Yellow
    } else {
        Write-Ok "Ja esta no PATH"
    }
} else {
    Write-Host "Para adicionar ao PATH:" -ForegroundColor Yellow
    Write-Host "  [Environment]::SetEnvironmentVariable('Path', `$env:Path + ';$binDir', 'User')"
    Write-Host "Ou reinstale com: .\scripts\install.ps1 -AddToPath"
}

# --- 6. Test ---
if (-not $SkipTests) {
    Write-Host "=== Testando instalacao ===" -ForegroundColor Cyan
    $installedCli = Join-Path $binDir "fujin-cli.exe"
    if (-not (Test-Path $installedCli)) {
        Write-Error "[ERR] Binario nao encontrado na instalacao"
        exit 1
    }

    $helpOutput = & $installedCli --help 2>&1
    if ($LASTEXITCODE -eq 0 -or ($helpOutput -match "Usage")) {
        Write-Ok "fujin-cli responde corretamente"
    } else {
        Write-Host "  [WARN] fujin-cli pode ter problema de DLL" -ForegroundColor Yellow
    }

    if (Test-Path "tests\models\mnist-8.onnx") {
        Write-Host "  Testando MNIST..."
        $mnistOutput = & $installedCli run "tests\models\mnist-8.onnx" 2>&1 | Out-String
        if ($mnistOutput -match "Outputs" -or $mnistOutput -match "top-5") {
            Write-Ok "MNIST executado com sucesso"
        } else {
            Write-Host "  [WARN] MNIST nao respondeu (esperado: MatMul 3D nao implementado)" -ForegroundColor Yellow
        }
    }
}

# --- Done ---
Write-Host "=== Instalacao concluida ===" -ForegroundColor Cyan
Write-Host "  Binario: $(Join-Path $binDir 'fujin-cli.exe')" -ForegroundColor Green
Write-Host "  DLLs:    $binDir" -ForegroundColor Green
Write-Host ""
Write-Host "Para usar:" -ForegroundColor Cyan
Write-Host "  fujin-cli run modelo.onnx"
Write-Host "  fujin-cli --help"
