#Requires -Version 5.1
<#
.SYNOPSIS
    Script de limpeza automática de espaço em disco + relatório de apps antigos e pastas grandes.

.DESCRIPTION
    Remove caches temporários conhecidos, esvazia a Lixeira e gera relatórios de:
    - Aplicativos instalados ordenados por data de instalação / tamanho.
    - Pastas grandes no perfil do usuário.

.PARAMETER WhatIf
    Se presente, apenas simula a limpeza sem remover arquivos.
#>

[CmdletBinding()]
param(
    [switch]$WhatIf
)

function Get-FreeSpaceGB {
    return [math]::Round((Get-Volume C).SizeRemaining / 1GB, 2)
}

function Remove-Safe {
    param(
        [string]$Path,
        [string]$Description
    )
    if (-not (Test-Path -LiteralPath $Path)) { return }
    try {
        $size = (Get-ChildItem -LiteralPath $Path -Recurse -File -ErrorAction SilentlyContinue | Measure-Object -Property Length -Sum).Sum
        $sizeMB = [math]::Round($size / 1MB, 2)
        if ($WhatIf) {
            Write-Host "[SIMULAÇÃO] Limparia $Description ($Path) ~ $sizeMB MB" -ForegroundColor Cyan
        } else {
            Remove-Item -LiteralPath "$Path\*" -Recurse -Force -ErrorAction SilentlyContinue
            Write-Host "[LIMPO] $Description ($Path) ~ $sizeMB MB" -ForegroundColor Green
        }
    } catch {
        Write-Host "[ERRO] $Description ($Path): $_" -ForegroundColor Red
    }
}

# -----------------------------------------------------------------------------
# 1. Espaço inicial
# -----------------------------------------------------------------------------
$beforeGB = Get-FreeSpaceGB
Write-Host "`nEspaco livre inicial no C: ${beforeGB} GB`n" -ForegroundColor Yellow

# -----------------------------------------------------------------------------
# 2. Limpeza de caches
# -----------------------------------------------------------------------------
Write-Host "Iniciando limpeza de caches..." -ForegroundColor Cyan

$locations = @(
    @{ Path = $env:TEMP; Desc = "Pasta temporaria do usuario" },
    @{ Path = "C:\Windows\Temp"; Desc = "Pasta temporaria do Windows" },
    @{ Path = "$env:LOCALAPPDATA\Microsoft\Windows\Explorer"; Desc = "ThumbCache do Explorer" },
    @{ Path = "$env:LOCALAPPDATA\Microsoft\Windows\WER"; Desc = "Windows Error Reporting" },
    @{ Path = "$env:LOCALAPPDATA\CrashDumps"; Desc = "Crash dumps de apps" },
    @{ Path = "$env:LOCALAPPDATA\Temp"; Desc = "Temp local do usuario" },
    @{ Path = "$env:LOCALAPPDATA\Microsoft\Windows\INetCache"; Desc = "Cache do Internet Explorer/Edge" }
)

foreach ($loc in $locations) {
    Remove-Safe -Path $loc.Path -Description $loc.Desc
}

# Lixeira
$recycleBin = (New-Object -ComObject Shell.Application).Namespace(0xA)
if ($WhatIf) {
    Write-Host "[SIMULAÇÃO] Esvaziaria a Lixeira" -ForegroundColor Cyan
} else {
    try {
        $recycleBin.Items() | ForEach-Object { $recycleBin.InvokeVerb("Delete", $_) }
        Write-Host "[LIMPO] Lixeira" -ForegroundColor Green
    } catch {
        Write-Host "[ERRO] Lixeira: $_" -ForegroundColor Red
    }
}

# Caches de ferramentas de desenvolvimento
if (Get-Command npm -ErrorAction SilentlyContinue) {
    if ($WhatIf) {
        Write-Host "[SIMULAÇÃO] npm cache clean --force" -ForegroundColor Cyan
    } else {
        npm cache clean --force 2>&1 | Out-Null
        Write-Host "[LIMPO] Cache npm" -ForegroundColor Green
    }
}

if (Get-Command pip -ErrorAction SilentlyContinue) {
    if ($WhatIf) {
        Write-Host "[SIMULAÇÃO] pip cache purge" -ForegroundColor Cyan
    } else {
        pip cache purge 2>&1 | Out-Null
        Write-Host "[LIMPO] Cache pip" -ForegroundColor Green
    }
}

if (Get-Command nuget -ErrorAction SilentlyContinue) {
    if ($WhatIf) {
        Write-Host "[SIMULAÇÃO] nuget locals all -clear" -ForegroundColor Cyan
    } else {
        nuget locals all -clear 2>&1 | Out-Null
        Write-Host "[LIMPO] Cache NuGet" -ForegroundColor Green
    }
}

# Cache Docker (se o usuário confirmar)
if (Test-Path "$env:LOCALAPPDATA\Docker") {
    Write-Host "`n[DICA] Docker Desktop detectado. Para liberar espaço, execute manualmente:" -ForegroundColor Magenta
    Write-Host "  wsl --shutdown" -ForegroundColor Magenta
    Write-Host "  wsl --unregister docker-desktop" -ForegroundColor Magenta
    Write-Host "  ou use Docker Desktop > Troubleshoot > Clean / Purge data`n" -ForegroundColor Magenta
}

# -----------------------------------------------------------------------------
# 3. Relatório de aplicativos instalados
# -----------------------------------------------------------------------------
Write-Host "`nGerando relatorio de aplicativos instalados..." -ForegroundColor Cyan

$regPaths = @(
    'HKLM:\Software\Microsoft\Windows\CurrentVersion\Uninstall\*',
    'HKLM:\Software\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall\*',
    'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\*'
)

$apps = foreach ($path in $regPaths) {
    Get-ItemProperty $path -ErrorAction SilentlyContinue |
        Where-Object { $_.DisplayName -and $_.DisplayName -notmatch '^Update for|KB[0-9]' } |
        Select-Object DisplayName, Publisher, InstallDate, DisplayVersion,
            @{N='SizeMB'; E={ if ($_.EstimatedSize) { [math]::Round($_.EstimatedSize / 1KB, 2) } else { $null } }},
            @{N='InstallDateParsed'; E={
                if ($_.InstallDate -match '^\d{8}$') {
                    [datetime]::ParseExact($_.InstallDate, 'yyyyMMdd', $null)
                } else { $null }
            }}
}

$appsSorted = $apps | Sort-Object InstallDateParsed, @{E='SizeMB'; Desc=$true}

Write-Host "`nTop 30 aplicativos MAIS ANTIGOS (ordenados por data de instalacao):" -ForegroundColor Yellow
$appsSorted | Select-Object -First 30 | Format-Table DisplayName, InstallDateParsed, SizeMB, Publisher -AutoSize

Write-Host "Top 20 aplicativos MAIORES:" -ForegroundColor Yellow
$apps | Sort-Object SizeMB -Descending | Select-Object -First 20 | Format-Table DisplayName, SizeMB, InstallDateParsed, Publisher -AutoSize

# Salvar relatório
$reportPath = "$env:TEMP\fujin_cleanup_report.txt"
$appsSorted | Format-Table -AutoSize | Out-String -Width 4096 | Out-File -FilePath $reportPath -Encoding UTF8
Write-Host "Relatorio completo salvo em: $reportPath" -ForegroundColor Green

# -----------------------------------------------------------------------------
# 4. Relatório de pastas grandes
# -----------------------------------------------------------------------------
Write-Host "`nPastas grandes no perfil do usuario (Top 20):" -ForegroundColor Yellow
$largeDirs = @($env:USERPROFILE, "$env:LOCALAPPDATA", "$env:APPDATA") |
    Get-ChildItem -Directory -ErrorAction SilentlyContinue |
    ForEach-Object {
        $size = (Get-ChildItem $_.FullName -Recurse -File -ErrorAction SilentlyContinue | Measure-Object -Property Length -Sum).Sum
        [PSCustomObject]@{ Folder = $_.FullName; SizeMB = [math]::Round($size / 1MB, 2) }
    } |
    Sort-Object SizeMB -Descending |
    Select-Object -First 20

$largeDirs | Format-Table -AutoSize

# -----------------------------------------------------------------------------
# 5. Espaço final
# -----------------------------------------------------------------------------
$afterGB = Get-FreeSpaceGB
$freedGB = [math]::Round($afterGB - $beforeGB, 2)
Write-Host "`nEspaco livre final no C: ${afterGB} GB" -ForegroundColor Green
Write-Host "Espaco liberado: ${freedGB} GB`n" -ForegroundColor Green
