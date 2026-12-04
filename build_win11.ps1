# Build & Install GGUFpanel for Windows 11
$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

Write-Host "[1/3] Installing Python build dependencies..." -ForegroundColor Cyan
python -m pip install -r requirements-win11.txt

Write-Host "[2/3] Building GGUFpanel.exe with PyInstaller..." -ForegroundColor Cyan
python -m PyInstaller --noconfirm --clean GGUFpanel.spec

Write-Host "[3/3] Installing GGUFpanel to %LOCALAPPDATA%\GGUFpanel..." -ForegroundColor Cyan
& (Join-Path $ScriptDir "install_win11.ps1")
