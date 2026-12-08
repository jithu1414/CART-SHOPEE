$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

if (-not (Test-Path ".\node_modules")) {
    & npm install
    if ($LASTEXITCODE -ne 0) {
        throw "Frontend dependency installation failed; see the error above."
    }
}

& npm run dev -- --host 127.0.0.1

