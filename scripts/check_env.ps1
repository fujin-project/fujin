#Requires -Version 5.1
<#
.SYNOPSIS
    Verifica se o ambiente de build C++ do Fujin esta pronto.
#>

$ErrorActionPreference = "Stop"

# Atualiza PATH do processo com variaveis de usuario/maquina
$machinePath = [Environment]::GetEnvironmentVariable('Path', 'Machine')
$userPath = [Environment]::GetEnvironmentVariable('Path', 'User')
$env:Path = "$machinePath;$userPath"

function Test-Tool {
    param(
        [string]$Name,
        [string]$Argument = '--version'
    )
    $cmd = Get-Command $Name -ErrorAction SilentlyContinue
    if ($cmd) {
        try {
            $ver = & $Name $Argument 2>&1 | Select-Object -First 1
            Write-Host "[OK] $Name : $ver" -ForegroundColor Green
        } catch {
            Write-Host "[OK] $Name encontrado, mas nao retornou versao" -ForegroundColor Green
        }
    } else {
        Write-Host "[FALTANDO] $Name" -ForegroundColor Red
    }
}

Write-Host "Validando ambiente Fujin (C++20) - Windows" -ForegroundColor Cyan

Test-Tool 'cmake'
Test-Tool 'ninja'
Test-Tool 'cl' '/?'
Test-Tool 'clang-format'
Test-Tool 'clang-tidy'
Test-Tool 'rc' '/?'
Test-Tool 'mt' '/?'
Test-Tool 'git'
Test-Tool 'python'

# Verifica vcvarsall.bat via vswhere
$vcvarsFound = $false
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (Test-Path $vswhere) {
    $vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2>$null
    if ($vsPath) {
        $vcvars = Join-Path $vsPath "VC\Auxiliary\Build\vcvarsall.bat"
        if (Test-Path $vcvars) {
            Write-Host "[OK] vcvarsall.bat em: $vcvars" -ForegroundColor Green
            $vcvarsFound = $true
        }
    }
}
if (-not $vcvarsFound) {
    Write-Host "[FALTANDO] MSVC Build Tools (vcvarsall.bat)" -ForegroundColor Red
    Write-Host "         Execute: .\scripts\ensure-prereqs.ps1 -AutoInstall" -ForegroundColor Yellow
}

# Verifica vcpkg
if ($env:VCPKG_ROOT) {
    Write-Host "[OK] VCPKG_ROOT = $env:VCPKG_ROOT" -ForegroundColor Green
} else {
    Write-Host "[FALTANDO] VCPKG_ROOT nao definido" -ForegroundColor Red
    $commonVcpkg = @("$env:LOCALAPPDATA\vcpkg", "C:\vcpkg", "$env:USERPROFILE\vcpkg")
    foreach ($p in $commonVcpkg) {
        if (Test-Path "$p\vcpkg.exe") {
            Write-Host "      Dica: defina `$env:VCPKG_ROOT = '$p'" -ForegroundColor Yellow
            break
        }
    }
}

$wslUbuntu = wsl -l 2>&1 | Select-String 'Ubuntu'
if ($wslUbuntu) {
    Write-Host "[OK] WSL2 Ubuntu detectado" -ForegroundColor Green
} else {
    Write-Host "[INFO] WSL2 Ubuntu nao esta disponivel" -ForegroundColor Yellow
}

Write-Host "`nVerificacao concluida." -ForegroundColor Cyan
Write-Host "Para auto-instalar pre-requisitos: .\scripts\ensure-prereqs.ps1 -AutoInstall" -ForegroundColor Cyan
