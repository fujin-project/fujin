#Requires -Version 5.1
<#
.SYNOPSIS
    Verifica se o ambiente de build C++ do Fujin está pronto.
#>

# Atualiza PATH do processo com as variáveis de usuário/máquina
# (necessário quando ferramentas foram instaladas em sessões anteriores).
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

Write-Host "Validando ambiente Fujin (C++20) - Windows primario..." -ForegroundColor Cyan

Test-Tool 'cmake'
Test-Tool 'ninja'
Test-Tool 'cl' '/?'
Test-Tool 'clang-format'
Test-Tool 'clang-tidy'
Test-Tool 'rc' '/?'
Test-Tool 'mt' '/?'
Test-Tool 'git'
Test-Tool 'python'

# Verifica vcvarsall.bat (necessário para builds com Ninja/MSVC)
$vcvarsPath = 'E:\BuildTools2022\VC\Auxiliary\Build\vcvarsall.bat'
if (Test-Path -LiteralPath $vcvarsPath) {
    Write-Host "[OK] vcvarsall.bat em: $vcvarsPath" -ForegroundColor Green
} else {
    Write-Host "[FALTANDO] vcvarsall.bat (MSVC Build Tools)" -ForegroundColor Red
}

$wslUbuntu = wsl -l 2>&1 | Select-String 'Ubuntu'
if ($wslUbuntu) {
    Write-Host "[OK] WSL2 Ubuntu detectado" -ForegroundColor Green
} else {
    Write-Host "[INFO] WSL2 Ubuntu nao esta disponivel" -ForegroundColor Yellow
}

Write-Host "`nVerificacao concluida." -ForegroundColor Cyan
