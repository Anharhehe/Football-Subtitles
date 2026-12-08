$ErrorActionPreference = "Stop"
$repo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$tempRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("fbsubs-fresh-" + [guid]::NewGuid().ToString("N"))
$venv = Join-Path $tempRoot ".venv"
$stdout = Join-Path $tempRoot "server.stdout.log"
$stderr = Join-Path $tempRoot "server.stderr.log"
$server = $null

try {
    New-Item -ItemType Directory -Path $tempRoot | Out-Null
    python -m venv $venv
    $python = Join-Path $venv "Scripts\python.exe"
    & $python -m pip install -r (Join-Path $repo "requirements.txt")
    if ($LASTEXITCODE -ne 0) { throw "pip install -r requirements.txt failed" }
    & $python -m pip install -e $repo
    if ($LASTEXITCODE -ne 0) { throw "pip install -e . failed" }
    Push-Location $repo
    try {
        & $python -m pytest -q
        if ($LASTEXITCODE -ne 0) { throw "pytest failed" }
    } finally {
        Pop-Location
    }

    $listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, 0)
    $listener.Start()
    $port = $listener.LocalEndpoint.Port
    $listener.Stop()
    $server = Start-Process -FilePath $python `
        -ArgumentList @("-m", "fbsubs.cli", "serve", "--demo", "--host", "127.0.0.1", "--port", "$port") `
        -WorkingDirectory $tempRoot -PassThru -RedirectStandardOutput $stdout -RedirectStandardError $stderr

    $ready = $false
    for ($attempt = 0; $attempt -lt 60; $attempt++) {
        if ($server.HasExited) { throw "Demo server exited early; see $stderr" }
        try {
            $response = Invoke-RestMethod -Uri "http://127.0.0.1:$port/api/config" -TimeoutSec 2
            if ($null -ne $response) { $ready = $true; break }
        } catch {
            Start-Sleep -Milliseconds 500
        }
    }
    if (-not $ready) { throw "Demo server did not become ready; see $stderr" }
    Write-Output "PASS: fresh install, tests, and demo /api/config check"
} catch {
    Write-Error ("FAIL: " + $_)
    exit 1
} finally {
    if ($null -ne $server -and -not $server.HasExited) {
        Stop-Process -Id $server.Id
        $server.WaitForExit()
    }
    if (Test-Path $tempRoot) {
        Remove-Item -LiteralPath $tempRoot -Recurse -Force
    }
}
