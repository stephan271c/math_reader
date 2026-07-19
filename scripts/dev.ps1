$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
$backend = Join-Path $root "backend"

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Error "[dev] Missing required command: uv"
    exit 1
}

Push-Location -LiteralPath $backend
try {
    & uv run python -m app.local_dev @args
    exit $LASTEXITCODE
}
finally {
    Pop-Location
}
