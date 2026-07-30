#Requires -Version 5.1
<#
.SYNOPSIS
    Build helper for Fujin on Windows with MSVC + Ninja.

.PARAMETER Config
    Build configuration: Release (default) or Debug.
.PARAMETER Preset
    CMake preset to use. Overrides Config.
#>

param(
    [ValidateSet('Release', 'Debug')]
    [string]$Config = 'Release',
    [string]$Preset = ''
)

$rootDir = Split-Path -Parent $PSScriptRoot

# Load vcvars
. "$PSScriptRoot\enter_vcvars.ps1"

if (-not $Preset) {
    $Preset = if ($Config -eq 'Release') { 'windows-msvc-ninja-release' } else { 'windows-msvc-ninja-debug' }
}

Set-Location -LiteralPath $rootDir

Write-Host "Configurando preset: $Preset" -ForegroundColor Cyan
cmake --preset $Preset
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
