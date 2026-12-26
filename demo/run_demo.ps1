# Start the SAR Flood Mapper web app (Windows PowerShell). Run from anywhere: .\demo\run_demo.ps1
# Uses the project's .venv if present, else the first python on PATH. Opens http://127.0.0.1:7860 when ready.
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = "python"; Write-Host "No .venv found; install first: pip install -r app\requirements.txt" }
$env:FLOOD_OPEN_BROWSER = "1"
# local use only: also accept whole scenes, not just 512 x 512 images
if (-not $env:FLOOD_MAX_SIDE) { $env:FLOOD_MAX_SIDE = "8192"; $env:FLOOD_MAX_MB = "600" }
& $py (Join-Path $root "app\demo.py")
