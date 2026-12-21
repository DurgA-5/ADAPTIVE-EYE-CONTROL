# AdaptiveEye - Build Standalone Windows Desktop Executable (.exe) using PyInstaller
# Usage: .\scripts\build_windows_app.ps1

$ErrorActionPreference = "Stop"

$PythonExe = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $PythonExe)) {
    Write-Error "Virtual environment not found at $PythonExe"
}

Write-Host "Checking PyInstaller..." -ForegroundColor Cyan
$prevPref = $ErrorActionPreference
$ErrorActionPreference = "Continue"
& $PythonExe -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('PyInstaller') else 1)"
$hasPyInstaller = ($LASTEXITCODE -eq 0)
$ErrorActionPreference = $prevPref

if (-not $hasPyInstaller) {
    Write-Host "Installing PyInstaller in .venv..." -ForegroundColor Yellow
    $prevPref = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & $PythonExe -m pip install pyinstaller
    $pipExit = $LASTEXITCODE
    $ErrorActionPreference = $prevPref
    if ($pipExit -ne 0) {
        Write-Error "Failed to install PyInstaller (exit code $pipExit)."
    }
}

Write-Host "Building AdaptiveEye.exe (with Python 3.10.0 dis patch)..." -ForegroundColor Cyan
$prevPref = $ErrorActionPreference
$ErrorActionPreference = "Continue"
& $PythonExe "scripts\pyi_build.py"
$buildExit = $LASTEXITCODE
$ErrorActionPreference = $prevPref

if ($buildExit -ne 0) {
    Write-Error "PyInstaller build failed (exit code $buildExit)."
}

Write-Host ""
Write-Host "Build complete! Executable located at: dist\AdaptiveEye\AdaptiveEye.exe" -ForegroundColor Green
Write-Host "Double-click dist\AdaptiveEye\AdaptiveEye.exe to launch AdaptiveEye!" -ForegroundColor Gray
