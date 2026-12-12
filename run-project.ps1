$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $projectRoot

$pythonCommand = Get-Command python -ErrorAction SilentlyContinue
if ($null -eq $pythonCommand) {
    throw "Python was not found on PATH. Install Python 3.10 or later, then reopen PowerShell."
}

$python = $pythonCommand.Source
$venvPython = Join-Path $projectRoot ".venv\Scripts\python.exe"

if (-not (Test-Path -LiteralPath $venvPython)) {
    Write-Host "Creating virtual environment..."
    & $python -m venv .venv
    if ($LASTEXITCODE -ne 0) {
        throw "Virtual environment creation failed with exit code $LASTEXITCODE."
    }
}

Write-Host "Installing project dependencies..."
& $venvPython -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) {
    throw "Dependency installation failed with exit code $LASTEXITCODE."
}

$portListener = [System.Net.Sockets.TcpListener]::new(
    [System.Net.IPAddress]::Loopback,
    0
)
$portListener.Start()
$port = $portListener.LocalEndpoint.Port
$portListener.Stop()

$serverProcess = Start-Process `
    -FilePath $venvPython `
    -ArgumentList @("run_mock_server.py", "--port", "$port", "--seed", "42") `
    -WorkingDirectory $projectRoot `
    -PassThru `
    -WindowStyle Hidden

try {
    $ready = $false
    for ($attempt = 0; $attempt -lt 30; $attempt++) {
        if ($serverProcess.HasExited) {
            throw "Mock server exited before becoming ready."
        }

        try {
            $null = Invoke-WebRequest -Uri "http://127.0.0.1:$port/" -TimeoutSec 1
            $ready = $true
            break
        } catch {
            $statusCode = $_.Exception.Response.StatusCode
            if ($null -ne $statusCode) {
                $ready = $true
                break
            }
            Start-Sleep -Seconds 1
        }
    }

    if (-not $ready) {
        throw "Mock server did not become ready at http://127.0.0.1:$port."
    }

    Write-Host "Mock server is ready. Processing all three email fixtures..."
    & $venvPython -m email_action_agent `
        --base-url "http://127.0.0.1:$port" `
        --email emails/1.txt emails/2.txt emails/3.txt
    if ($LASTEXITCODE -ne 0) {
        throw "Email processing failed with exit code $LASTEXITCODE."
    }
} finally {
    if (-not $serverProcess.HasExited) {
        Stop-Process -Id $serverProcess.Id
        Wait-Process -Id $serverProcess.Id -Timeout 5 -ErrorAction SilentlyContinue
    }
}
