#Requires -Version 5.1
<#
.SYNOPSIS
    Verifica e, opcionalmente, instala os pré-requisitos para compilar o Fujin.
.DESCRIPTION
    Checa MSVC Build Tools, CMake, Ninja, vcpkg e Git no sistema.
    Com -AutoInstall, pergunta ao usuário antes de instalar cada ferramenta faltante.
.PARAMETER AutoInstall
    Permite que o script instale as ferramentas faltantes (com confirmação).
.PARAMETER SkipMSVC
    Pula verificação/instalação do MSVC.
.PARAMETER SkipCMake
    Pula verificação/instalação do CMake.
.PARAMETER SkipNinja
    Pula verificação/instalação do Ninja.
.PARAMETER SkipVcpkg
    Pula verificação/instalação do vcpkg.
.PARAMETER VcpkgRoot
    Diretório onde instalar o vcpkg (padrão: %LOCALAPPDATA%\vcpkg).
.PARAMETER SkipGit
    Pula verificação/instalação do Git.
.EXAMPLE
    .\scripts\ensure-prereqs.ps1 -AutoInstall
#>

param(
    [switch]$AutoInstall,
    [switch]$SkipMSVC,
    [switch]$SkipCMake,
    [switch]$SkipNinja,
    [switch]$SkipVcpkg,
    [string]$VcpkgRoot = "$env:LOCALAPPDATA\vcpkg",
    [switch]$SkipGit
)

$ErrorActionPreference = "Stop"

function Write-Step {
    param([string]$msg)
    Write-Host "`n=== $msg ===" -ForegroundColor Cyan
}

function Write-OK {
    param([string]$msg)
    Write-Host "  [OK] $msg" -ForegroundColor Green
}

function Write-Missing {
    param([string]$msg)
    Write-Host "  [FALTANDO] $msg" -ForegroundColor Red
}

function Write-Warn {
    param([string]$msg)
    Write-Host "  [!] $msg" -ForegroundColor Yellow
}

function Test-Command {
    param([string]$cmd)
    $null -ne (Get-Command $cmd -ErrorAction SilentlyContinue)
}

function Ask-Install {
    param([string]$tool)
    if (-not $AutoInstall) {
        Write-Warn "$tool nao encontrado. Execute novamente com -AutoInstall para instalar automaticamente."
        return $false
    }
    $resp = Read-Host "  Instalar $tool? (S/N)"
    return ($resp -eq 'S' -or $resp -eq 's')
}

function Is-Admin {
    $id = [Security.Principal.WindowsIdentity]::GetCurrent()
    $principal = New-Object Security.Principal.WindowsPrincipal($id)
    return $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

function Test-Winget {
    return Test-Command "winget"
}

# =============================================================================
# Verificar winget (obrigatório para auto-instalação)
# =============================================================================
Write-Step "Verificando winget (Microsoft Store)"

if (-not (Test-Command "winget")) {
    Write-Missing "winget nao encontrado."
    Write-Host ""
    Write-Host "Para instalar manualmente os pre-requisitos:" -ForegroundColor Yellow
    Write-Host "  1. MSVC Build Tools 2022: https://visualstudio.microsoft.com/downloads/#build-tools-for-visual-studio-2022"
    Write-Host "     (selecione o workload 'Desktop development with C++')"
    Write-Host "  2. CMake: winget install Kitware.CMake"
    Write-Host "  3. Ninja: winget install Ninja-build.Ninja"
    Write-Host "  4. vcpkg: git clone https://github.com/microsoft/vcpkg.git C:\vcpkg"
    Write-Host "            .\vcpkg\bootstrap-vcpkg.bat"
    Write-Host "  5. Git:   winget install Git.Git"
    Write-Host ""
    Write-Host "Alternativa (Chocolatey): choco install visualstudio2022buildtools cmake ninja vcpkg git"
    exit 1
}

Write-OK "winget disponivel"

# =============================================================================
# Verificar MSVC Build Tools
# =============================================================================
if (-not $SkipMSVC) {
    Write-Step "Verificando MSVC Build Tools"

    $foundMSVC = $false
    $vcvarsPath = ""

    # Try vswhere first
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2>$null
        if ($vsPath) {
            $candidate = Join-Path $vsPath "VC\Auxiliary\Build\vcvarsall.bat"
            if (Test-Path $candidate) {
                $vcvarsPath = $candidate
                $foundMSVC = $true
            }
        }
    }

    # Fallback: common paths
    if (-not $foundMSVC) {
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
                $foundMSVC = $true
                break
            }
        }
    }

    if (-not $foundMSVC) {
        Write-Missing "MSVC Build Tools nao encontrado"
        if (Ask-Install "MSVC Build Tools 2022") {
            if (-not (Is-Admin)) {
                Write-Warn "Instalacao do MSVC requer privilegios de administrador."
                Write-Warn "Reinicie o PowerShell como Administrador e tente novamente."
            } else {
                Write-Host "  Instalando MSVC Build Tools 2022 (pode levar 10-30 minutos)..."
                try {
                    $proc = Start-Process -FilePath "winget" -ArgumentList "install", "Microsoft.VisualStudio.2022.BuildTools", "--override", "--wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended", "--accept-package-agreements" -NoNewWindow -Wait -PassThru
                    if ($proc.ExitCode -eq 0) {
                        Write-OK "MSVC Build Tools instalado. Reinicie o PowerShell e execute novamente."
                        exit 0
                    } else {
                        Write-Missing "Falha na instalacao do MSVC (codigo: $($proc.ExitCode))"
                    }
                } catch {
                    Write-Missing "Erro ao instalar MSVC: $_"
                }
            }
        }
    } else {
        Write-OK "MSVC Build Tools encontrado em: $vcvarsPath"
    }
}

# =============================================================================
# Verificar CMake
# =============================================================================
if (-not $SkipCMake) {
    Write-Step "Verificando CMake"
    if (Test-Command "cmake") {
        $ver = cmake --version | Select-Object -First 1
        Write-OK "CMake: $ver"
    } else {
        Write-Missing "CMake nao encontrado"
        if (Ask-Install "CMake") {
            Write-Host "  Instalando CMake..."
            try {
                winget install Kitware.CMake --accept-package-agreements 2>&1 | Out-Null
                if (Test-Command "cmake") {
                    $ver = cmake --version | Select-Object -First 1
                    Write-OK "CMake instalado: $ver"
                } else {
                    Write-Missing "Falha ao instalar CMake. Instale manualmente de https://cmake.org/download/"
                }
            } catch {
                Write-Missing "Erro ao instalar CMake: $_"
            }
        }
    }
}

# =============================================================================
# Verificar Ninja
# =============================================================================
if (-not $SkipNinja) {
    Write-Step "Verificando Ninja"
    if (Test-Command "ninja") {
        $ver = ninja --version 2>&1 | Select-Object -First 1
        Write-OK "Ninja: $ver"
    } else {
        Write-Missing "Ninja nao encontrado"
        if (Ask-Install "Ninja") {
            Write-Host "  Instalando Ninja..."
            try {
                winget install Ninja-build.Ninja --accept-package-agreements 2>&1 | Out-Null
                if (Test-Command "ninja") {
                    $ver = ninja --version 2>&1 | Select-Object -First 1
                    Write-OK "Ninja instalado: $ver"
                } else {
                    Write-Missing "Falha ao instalar Ninja. Instale manualmente de https://ninja-build.org/"
                }
            } catch {
                Write-Missing "Erro ao instalar Ninja: $_"
            }
        }
    }
}

# =============================================================================
# Verificar Git
# =============================================================================
if (-not $SkipGit) {
    Write-Step "Verificando Git"
    if (Test-Command "git") {
        $ver = git --version 2>&1 | Select-Object -First 1
        Write-OK "Git: $ver"
    } else {
        Write-Missing "Git nao encontrado"
        if (Ask-Install "Git") {
            Write-Host "  Instalando Git..."
            try {
                winget install Git.Git --accept-package-agreements 2>&1 | Out-Null
                if (Test-Command "git") {
                    $ver = git --version 2>&1 | Select-Object -First 1
                    Write-OK "Git instalado: $ver"
                } else {
                    Write-Missing "Falha ao instalar Git. Instale manualmente de https://git-scm.com/"
                }
            } catch {
                Write-Missing "Erro ao instalar Git: $_"
            }
        }
    }
}

# =============================================================================
# Verificar / Instalar vcpkg
# =============================================================================
if (-not $SkipVcpkg) {
    Write-Step "Verificando vcpkg"

    $vcpkgFound = $false
    $vcpkgPath = ""

    # Try environment first
    if ($env:VCPKG_ROOT -and (Test-Path "$env:VCPKG_ROOT\vcpkg.exe")) {
        $vcpkgPath = $env:VCPKG_ROOT
        $vcpkgFound = $true
        Write-OK "vcpkg encontrado via VCPKG_ROOT: $vcpkgPath"
    }

    # Try common locations
    if (-not $vcpkgFound) {
        $commonVcpkg = @(
            $VcpkgRoot,
            "C:\vcpkg",
            "$env:LOCALAPPDATA\vcpkg",
            "$env:USERPROFILE\vcpkg"
        )
        foreach ($p in $commonVcpkg) {
            if (Test-Path "$p\vcpkg.exe") {
                $vcpkgPath = $p
                $vcpkgFound = $true
                break
            }
        }
    }

    if (-not $vcpkgFound) {
        Write-Missing "vcpkg nao encontrado"
        if (Ask-Install "vcpkg em $VcpkgRoot") {
            if (-not (Test-Command "git")) {
                Write-Missing "Git e necessario para instalar o vcpkg. Instale Git primeiro."
            } else {
                $installDir = $VcpkgRoot
                Write-Host "  Clonando vcpkg para $installDir..."
                try {
                    # Ensure parent dir exists
                    $parent = Split-Path $installDir -Parent
                    if (-not (Test-Path $parent)) {
                        New-Item -ItemType Directory -Path $parent -Force | Out-Null
                    }
                    Push-Location $parent
                    git clone https://github.com/microsoft/vcpkg.git $(Split-Path $installDir -Leaf) 2>&1 | Out-Null
                    Pop-Location

                    Write-Host "  Executando bootstrap-vcpkg.bat..."
                    Push-Location $installDir
                    & ".\bootstrap-vcpkg.bat" 2>&1 | Out-Null
                    Pop-Location

                    if (Test-Path "$installDir\vcpkg.exe") {
                        $vcpkgPath = $installDir
                        $vcpkgFound = $true
                        Write-OK "vcpkg instalado em: $installDir"
                        Write-Warn "Defina VCPKG_ROOT=$installDir como variavel de ambiente para uso futuro."
                    } else {
                        Write-Missing "Falha ao instalar vcpkg. Instale manualmente: https://vcpkg.io/en/getting-started.html"
                    }
                } catch {
                    Write-Missing "Erro ao instalar vcpkg: $_"
                }
            }
        }
    } else {
        Write-OK "vcpkg encontrado em: $vcpkgPath"
    }

    # Export for calling script
    if ($vcpkgFound -and $vcpkgPath) {
        $env:VCPKG_ROOT = $vcpkgPath
        $env:PATH = "$vcpkgPath;$env:PATH"
    }
}

# =============================================================================
# Summary
# =============================================================================
Write-Step "Resumo"
$allOk = $true
if (-not $SkipMSVC) {
    if ($foundMSVC -or (Test-Command "cl")) { Write-OK "MSVC: OK" }
    else { Write-Missing "MSVC: FALTANDO"; $allOk = $false }
}
if (-not $SkipCMake) {
    if (Test-Command "cmake") { Write-OK "CMake: OK" }
    else { Write-Missing "CMake: FALTANDO"; $allOk = $false }
}
if (-not $SkipNinja) {
    if (Test-Command "ninja") { Write-OK "Ninja: OK" }
    else { Write-Missing "Ninja: FALTANDO"; $allOk = $false }
}
if (-not $SkipVcpkg) {
    if ($vcpkgFound) { Write-OK "vcpkg: OK ($vcpkgPath)" }
    else { Write-Missing "vcpkg: FALTANDO"; $allOk = $false }
}
if (-not $SkipGit) {
    if (Test-Command "git") { Write-OK "Git: OK" }
    else { Write-Missing "Git: FALTANDO"; $allOk = $false }
}

if ($allOk) {
    Write-Host "`nTodos os pre-requisitos estao prontos!" -ForegroundColor Green
} else {
    Write-Host "`nAlguns pre-requisitos estao faltando." -ForegroundColor Yellow
    if ($AutoInstall) {
        Write-Host "Reexecute o script com -AutoInstall, ou instale manualmente." -ForegroundColor Yellow
    } else {
        Write-Host "Execute novamente com -AutoInstall para instalar automaticamente." -ForegroundColor Yellow
    }
}
