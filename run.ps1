# One-command Windows PowerShell execution routine
$ErrorActionPreference = "Stop"

if (-not (Test-Path ".venv")) {
    uv sync --frozen
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

.\.venv\Scripts\python.exe -m pytest -q
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

.\.venv\Scripts\mm-run.exe --seeds 42 101 2026
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
