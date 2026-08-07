$ErrorActionPreference = "Stop"

$InstallerUrl = "https://raw.githubusercontent.com/stephan271c/math_reader/main/scripts/install.sh"

if (-not (Get-Command wsl.exe -ErrorAction SilentlyContinue)) {
    throw "WSL2 is required. Install a Linux distribution in WSL, then try again."
}

& wsl.exe -e bash -lc "command -v curl >/dev/null 2>&1"
if ($LASTEXITCODE -ne 0) {
    throw "curl was not found in the default WSL distribution. Install curl there, then try again."
}

Write-Host "[math-reader] Installing inside the default WSL2 distribution."
& wsl.exe -e bash -lc "set -o pipefail; curl -fsSL '$InstallerUrl' | bash"
if ($LASTEXITCODE -ne 0) {
    throw "Math Reader installation failed inside WSL2."
}
