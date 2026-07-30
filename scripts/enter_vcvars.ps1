#Requires -Version 5.1
<#
.SYNOPSIS
    Loads MSVC environment variables (vcvarsall.bat x64) into the current PowerShell session.

.DESCRIPTION
    Locates vcvarsall.bat, runs it with x64, and applies all environment variables
    (INCLUDE, LIB, LIBPATH, PATH, etc.) to the current process.

    Usage: . .\scripts\enter_vcvars.ps1
#>

$vcvarsPath = 'E:\BuildTools2022\VC\Auxiliary\Build\vcvarsall.bat'

if (-not (Test-Path -LiteralPath $vcvarsPath)) {
    Write-Error "vcvarsall.bat nao encontrado em: $vcvarsPath"
    Write-Error "Verifique se o MSVC Build Tools esta instalado em E:\BuildTools2022."
    return
}

Write-Host "Carregando vcvarsall.bat (x64)..." -ForegroundColor Cyan

$scriptBlock = {
    param($vcvars)
    cmd /c "`"$vcvars`" x64 > nul 2>&1 && set"
}

$output = & $scriptBlock $vcvarsPath

if (-not $output) {
    Write-Error "Falha ao executar vcvarsall.bat. Verifique se o MSVC esta instalado corretamente."
    return
}

foreach ($line in $output) {
    if ($line -match '^(INCLUDE|LIB|LIBPATH|PATH|UCRTVersion|WindowsSDKLibVersion|WindowsSdkDir|VCINSTALLDIR|VisualStudioVersion|VCToolsInstallDir|VSCMD_ARG_app_plat|WindowsSDKVersion)=(.+)$') {
        [Environment]::SetEnvironmentVariable($matches[1], $matches[2], 'Process')
    }
}

# Ensure cl.exe is in PATH if not already
$msvcBin = 'E:\BuildTools2022\VC\Tools\MSVC\14.44.35207\bin\Hostx64\x64'
if ($env:PATH -notlike "*$msvcBin*") {
    $env:PATH = "$msvcBin;$env:PATH"
}

Write-Host "Ambiente MSVC carregado com sucesso." -ForegroundColor Green
