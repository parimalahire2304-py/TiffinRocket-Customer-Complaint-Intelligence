<#
.SYNOPSIS
Starts both the TiffinRocket FastAPI backend and React + Vite frontend with a single command.
Press Ctrl+C to stop both servers.
#>

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$BackendDir = Join-Path $Root "backend"
$FrontendDir = Join-Path $Root "frontend"
$EnvFile = Join-Path $FrontendDir ".env"
$EnvExample = Join-Path $FrontendDir ".env.example"

if (-not (Test-Path $EnvFile) -and (Test-Path $EnvExample)) {
    Copy-Item $EnvExample $EnvFile
}

Write-Host "Starting TiffinRocket backend on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
$backend = Start-Process -FilePath "python" `
    -ArgumentList "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8000", "--reload" `
    -WorkingDirectory $BackendDir `
    -NoNewWindow -PassThru

Write-Host "Waiting for backend API to finish loading the model..." -ForegroundColor DarkCyan
$ready = $false
for ($i = 0; $i -lt 40; $i++) {
    if ($backend.HasExited) { break }
    try {
        $null = Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/health" -TimeoutSec 2
        $ready = $true
        break
    }
    catch {
        Start-Sleep -Milliseconds 500
    }
}
if ($ready) {
    Write-Host "Backend is ready." -ForegroundColor Green
}
else {
    Write-Host "Warning: Backend did not respond yet; starting frontend anyway." -ForegroundColor Yellow
}

Write-Host "Starting TiffinRocket frontend on http://127.0.0.1:5173 ..." -ForegroundColor Green
$frontend = Start-Process -FilePath "npm.cmd" `
    -ArgumentList "run", "dev" `
    -WorkingDirectory $FrontendDir `
    -NoNewWindow -PassThru

Write-Host ""
Write-Host "TiffinRocket is starting:" -ForegroundColor White
Write-Host "  Website : http://127.0.0.1:5173" -ForegroundColor White
Write-Host "  API docs: http://127.0.0.1:8000/docs" -ForegroundColor White
Write-Host "Press Ctrl+C to stop both servers." -ForegroundColor Yellow
Write-Host ""

try {
    while (-not $backend.HasExited -and -not $frontend.HasExited) {
        Start-Sleep -Milliseconds 500
    }
}
finally {
    if ($backend -and -not $backend.HasExited) {
        taskkill /T /F /PID $backend.Id *> $null
    }
    if ($frontend -and -not $frontend.HasExited) {
        taskkill /T /F /PID $frontend.Id *> $null
    }
    Write-Host "Stopped TiffinRocket servers." -ForegroundColor DarkGray
}
