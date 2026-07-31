#Requires -Version 5.1
<#
.SYNOPSIS
    Loads MSVC environment variables (vcvarsall.bat x64) into the current PowerShell session.

.DESCRIPTION
    Locates vcvarsall.bat via vswhere.exe or common paths, runs it with x64,
    and applies all environment variables to the current process.

    Usage: . .\scripts\enter_vcvars.ps1
#>

$ErrorActionPreference = "Stop"

$vcvarsPath = ""

# 1. Try vswhere (official VS detection tool)
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (Test-Path $vswhere) {
    $vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2>$null
    if ($vsPath) {
        $candidate = Join-Path $vsPath "VC\Auxiliary\Build\vcvarsall.bat"
        if (Test-Path $candidate) {
            $vcvarsPath = $candidate
        }
    }
}

# 2. Fallback: common install paths
if (-not $vcvarsPath) {
    $commonPaths = @(
        "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat",
        "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvarsall.bat",
        "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvarsall.bat",
        "C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvarsall.bat",
        "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvarsall.bat"
    )
    foreach ($p in $commonPaths) {
        if (Test-Path $p) {
            $vcvarsPath = $p
            break
        }
    }
}

if (-not $vcvarsPath) {
    Write-Error "MSVC Build Tools nao encontrado."
    Write-Error "Instale via: winget install Microsoft.VisualStudio.2022.BuildTools --override '--wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended'"
    Write-Error "Ou execute: .\scripts\ensure-prereqs.ps1 -AutoInstall"
    exit 1
}

Write-Host "Carregando: $vcvarsPath" -ForegroundColor Cyan

$output = cmd /c "`"$vcvarsPath`" x64 > nul 2>&1 && set"
if (-not $output) {
    Write-Error "Falha ao executar vcvarsall.bat."
    exit 1
}

foreach ($line in $output) {
    if ($line -match '^(INCLUDE|LIB|LIBPATH|PATH|UCRTVersion|WindowsSDKLibVersion|WindowsSdkDir|VCINSTALLDIR|VisualStudioVersion|VCToolsInstallDir|VSCMD_ARG_app_plat|WindowsSDKVersion)=(.+)$') {
        [Environment]::SetEnvironmentVariable($matches[1], $matches[2], 'Process')
    }
}

Write-Host "Ambiente MSVC carregado com sucesso." -ForegroundColor Green
