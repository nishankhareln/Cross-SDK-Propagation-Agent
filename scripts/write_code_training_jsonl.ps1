param(
    [string]$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path,
    [string]$CandidatesPath = (Join-Path (Resolve-Path (Join-Path $PSScriptRoot "..")).Path "notes\localstack_candidates.json"),
    [int]$SamplesPerAdapter = 0
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function Get-PythonCommand {
    if (Get-Command python -ErrorAction SilentlyContinue) { return @("python") }
    if (Get-Command py -ErrorAction SilentlyContinue) { return @("py", "-3") }
    throw "Python is not available on PATH."
}

function Invoke-PythonScript([string]$scriptPath, [string[]]$scriptArgs) {
    $pythonCmd = @(Get-PythonCommand)
    $pythonExe = $pythonCmd[0]
    $pythonPrefix = @()
    if ($pythonCmd.Count -gt 1) { $pythonPrefix = $pythonCmd[1..($pythonCmd.Count - 1)] }

    & $pythonExe @($pythonPrefix + $scriptPath + $scriptArgs)
    if ($LASTEXITCODE -ne 0) {
        throw "Python script failed: $scriptPath (exit $LASTEXITCODE)"
    }
}

$writerScript = Join-Path $ProjectRoot "scripts\write_repo_jsonl.py"
$trainingDir = Join-Path $ProjectRoot "training_data\code"

New-Item -ItemType Directory -Force -Path $trainingDir | Out-Null

Write-Host "Rebuilding code JSONL files from cached candidates..."
Invoke-PythonScript $writerScript @(
    "--input", $CandidatesPath,
    "--output-dir", $trainingDir,
    "--samples-per-adapter", "$SamplesPerAdapter"
)
