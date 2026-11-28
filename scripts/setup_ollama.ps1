param(
    [string]$Model = "qwen2.5:3b"
)

$ErrorActionPreference = "Stop"

function Resolve-OllamaExe {
    $cmd = Get-Command ollama -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $candidates = @(
        "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe",
        "$env:ProgramFiles\Ollama\ollama.exe"
    )
    foreach ($c in $candidates) {
        if (Test-Path $c) { return $c }
    }
    return $null
}

$ollamaExe = Resolve-OllamaExe
if (-not $ollamaExe) {
    Write-Host "Ollama not found. Installing via winget..."
    winget install --id Ollama.Ollama -e --silent --accept-package-agreements --accept-source-agreements
    $ollamaExe = Resolve-OllamaExe
}

if (-not $ollamaExe) {
    throw "Ollama executable still not found after installation. Please install from https://ollama.com/download/windows and re-run."
}

Write-Host "Using Ollama executable: $ollamaExe"

$updaterProcs = Get-Process OllamaSetup* -ErrorAction SilentlyContinue
if ($updaterProcs) {
    Write-Host "Ollama update in progress, waiting for it to finish..."
    for ($i = 0; $i -lt 90; $i++) {
        if (-not (Get-Process OllamaSetup* -ErrorAction SilentlyContinue)) {
            break
        }
        Start-Sleep -Seconds 1
    }
}

$isRunning = $false
try {
    $resp = Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags" -TimeoutSec 5
    $isRunning = $true
} catch {
    $isRunning = $false
}

if (-not $isRunning) {
    Write-Host "Starting Ollama server in background..."
    Start-Process -FilePath $ollamaExe -ArgumentList "serve" -WindowStyle Hidden
    for ($i = 0; $i -lt 15; $i++) {
        Start-Sleep -Seconds 1
        try {
            $resp = Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags" -TimeoutSec 5
            $isRunning = $true
            break
        } catch {}
    }
}

if (-not $isRunning) {
    throw "Failed to reach Ollama server at http://127.0.0.1:11434."
}

Write-Host "Pulling model '$Model'..."
& $ollamaExe pull $Model
Write-Host "Available local models:"
& $ollamaExe list
