param(
    [string]$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path,
    [string]$DiagramDir = (Join-Path (Resolve-Path (Join-Path $PSScriptRoot "..")).Path "diagram")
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

$builderScript = Join-Path $ProjectRoot "scripts\build_diagram_training_jsonl.py"
$notesDir = Join-Path $ProjectRoot "notes"
$trainingDir = Join-Path $ProjectRoot "training_data\diagram"
$candidatesPath = Join-Path $notesDir "diagram_candidates.json"

New-Item -ItemType Directory -Force -Path $notesDir, $trainingDir | Out-Null

Write-Host "Using Python-first pipeline (build_diagram_training_jsonl.py)..."
Invoke-PythonScript $builderScript @(
    "--diagram-dir", $DiagramDir,
    "--output-dir", $trainingDir,
    "--candidates-output", $candidatesPath
)
