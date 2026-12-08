$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$backendScript = Join-Path $root "backend\start.ps1"
$frontendScript = Join-Path $root "frontend\start.ps1"

function Test-PortListener([int]$port) {
    return [bool](Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1)
}

function Test-BackendReady {
    try {
        $health = Invoke-RestMethod "http://127.0.0.1:8000/health" -TimeoutSec 2
        return $health.status -in @("ok", "dataset_missing") -and $health.target -eq "cart_abandoned"
    } catch {
        return $false
    }
}

function Test-FrontendReady {
    try {
        $response = Invoke-WebRequest "http://127.0.0.1:5173" -UseBasicParsing -TimeoutSec 2
        return $response.StatusCode -eq 200 -and $response.Content.Contains("CartSense AI")
    } catch {
        return $false
    }
}

if (-not (Test-Path $backendScript)) {
    throw "Backend startup script not found: $backendScript"
}
if (-not (Test-Path $frontendScript)) {
    throw "Frontend startup script not found: $frontendScript"
}

if (Test-BackendReady) {
    Write-Host "Backend is already healthy on port 8000."
} elseif (Test-PortListener 8000) {
    throw "Port 8000 is occupied by a service that is not CartSense. Stop that service before starting the API."
} else {
    Start-Process powershell.exe -ArgumentList @(
        "-NoExit",
        "-ExecutionPolicy", "Bypass",
        "-File", "`"$backendScript`""
    )
}

if (Test-FrontendReady) {
    Write-Host "Frontend is already healthy on port 5173."
} elseif (Test-PortListener 5173) {
    throw "Port 5173 is occupied by another service. Stop it before starting the CartSense frontend."
} else {
    Start-Process powershell.exe -ArgumentList @(
        "-NoExit",
        "-ExecutionPolicy", "Bypass",
        "-File", "`"$frontendScript`""
    )
}

Write-Host "CartSense services are available or starting in separate PowerShell windows."
Write-Host "Dashboard: http://localhost:5173"
Write-Host "API docs:  http://localhost:8000/docs"

