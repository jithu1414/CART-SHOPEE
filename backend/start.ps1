$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

if (-not (Test-Path ".\.venv\Scripts\python.exe")) {
    & py -3.12 -m venv .venv
    if ($LASTEXITCODE -ne 0) {
        throw "Python 3.12 is required. Install it with 'py install 3.12', then run this script again."
    }
}

$python = Join-Path $root ".venv\Scripts\python.exe"
& $python --version
& $python -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) {
    throw "Backend dependency installation failed; see the error above."
}

& $python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000

