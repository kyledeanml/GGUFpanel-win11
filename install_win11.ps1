# GGUFpanel Windows 11 Installer
# Installs GGUFpanel.exe to %LOCALAPPDATA%\GGUFpanel, creates Start Menu & Desktop shortcuts,
# and registers optional .gguf "Open With" association under HKCU (no admin required).

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$DistDir = Join-Path $ScriptDir "dist\GGUFpanel"
$InstallDir = Join-Path $env:LOCALAPPDATA "GGUFpanel"
$ExePath = Join-Path $InstallDir "GGUFpanel.exe"
$IconPath = Join-Path $InstallDir "_internal\ggufpanel.ico"
if (-not (Test-Path $IconPath)) {
    $IconPath = $ExePath
}

if (-not (Test-Path (Join-Path $DistDir "GGUFpanel.exe"))) {
    Write-Error "Build not found at $DistDir. Run PyInstaller first."
    exit 1
}

Write-Host "Installing GGUFpanel to $InstallDir..." -ForegroundColor Cyan
New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
$ExistingInternal = Join-Path $InstallDir "_internal"
if (Test-Path $ExistingInternal) {
    Remove-Item -Path $ExistingInternal -Recurse -Force
}
Copy-Item -Path (Join-Path $DistDir "*") -Destination $InstallDir -Recurse -Force
New-Item -ItemType Directory -Force -Path (Join-Path $InstallDir "bin\llama") | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $InstallDir "bin\sd") | Out-Null

$WshShell = New-Object -ComObject WScript.Shell

# Start Menu Shortcut
$StartMenuDir = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs"
$StartMenuLnk = Join-Path $StartMenuDir "GGUFpanel.lnk"
$sc1 = $WshShell.CreateShortcut($StartMenuLnk)
$sc1.TargetPath = $ExePath
$sc1.WorkingDirectory = $InstallDir
$sc1.IconLocation = "$IconPath,0"
$sc1.Description = "GGUFpanel — Local GGUF LLM & Text-to-Image Studio"
$sc1.Save()
Write-Host "[+] Created Start Menu shortcut: $StartMenuLnk" -ForegroundColor Green

# Desktop Shortcut
$DesktopDir = [Environment]::GetFolderPath("Desktop")
$DesktopLnk = Join-Path $DesktopDir "GGUFpanel.lnk"
$sc2 = $WshShell.CreateShortcut($DesktopLnk)
$sc2.TargetPath = $ExePath
$sc2.WorkingDirectory = $InstallDir
$sc2.IconLocation = "$IconPath,0"
$sc2.Description = "GGUFpanel — Local GGUF LLM & Text-to-Image Studio"
$sc2.Save()
Write-Host "[+] Created Desktop shortcut: $DesktopLnk" -ForegroundColor Green

# Register .gguf file association in HKCU (per-user, no UAC needed)
$ProgId = "GGUFpanel.gguf"
New-Item -Path "HKCU:\Software\Classes\.gguf" -Force | Out-Null
Set-ItemProperty -Path "HKCU:\Software\Classes\.gguf" -Name "(Default)" -Value $ProgId
New-Item -Path "HKCU:\Software\Classes\$ProgId" -Force | Out-Null
Set-ItemProperty -Path "HKCU:\Software\Classes\$ProgId" -Name "(Default)" -Value "GGUF Model File"
New-Item -Path "HKCU:\Software\Classes\$ProgId\DefaultIcon" -Force | Out-Null
Set-ItemProperty -Path "HKCU:\Software\Classes\$ProgId\DefaultIcon" -Name "(Default)" -Value "`"$IconPath`",0"
New-Item -Path "HKCU:\Software\Classes\$ProgId\shell\open\command" -Force | Out-Null
Set-ItemProperty -Path "HKCU:\Software\Classes\$ProgId\shell\open\command" -Name "(Default)" -Value "`"$ExePath`" `"%1`""
Write-Host "[+] Registered .gguf file association for GGUFpanel" -ForegroundColor Green

Write-Host ""
Write-Host "GGUFpanel for Windows 11 installation complete!" -ForegroundColor Cyan
Write-Host "Launch from Start Menu, Desktop, or: $ExePath"
