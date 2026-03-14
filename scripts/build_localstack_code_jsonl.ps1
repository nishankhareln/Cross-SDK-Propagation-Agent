param(
    [string]$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path,
    [string]$RepoPath = (Join-Path (Split-Path -Parent (Resolve-Path (Join-Path $PSScriptRoot "..")).Path) "localstack"),
    [string]$RepoName = "localstack/localstack",
    [int]$ScanCommits = 10000,
    [int]$MaxCandidatesPerAdapter = 4000,
    [int]$SamplesPerAdapter = 0,
    [ValidateSet("all","branch")]
    [string]$Scope = "all",
    [string]$Branch = "main",
    [int]$MaxSnippetChars = 3500,
    [int]$MaxFileLines = 1200,
    [int]$MaxFilesPerCommit = 40,
    [int]$MaxCodeFilesPerCommit = 3,
    [int]$MaxTestFilesPerCommit = 2,
    [int]$MaxHunksPerFile = 3,
    [int]$MaxHunkLines = 140,
    [int]$UnifiedLines = 20,
    [int]$ProgressEvery = 500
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

$builderScript = Join-Path $ProjectRoot "scripts\build_localstack_code_jsonl.py"
$notesDir = Join-Path $ProjectRoot "notes"
$trainingDir = Join-Path $ProjectRoot "training_data\code"
$candidatesPath = Join-Path $notesDir "localstack_candidates.json"

New-Item -ItemType Directory -Force -Path $notesDir, $trainingDir | Out-Null

Write-Host "Using Python-first pipeline (build_localstack_code_jsonl.py)..."
Invoke-PythonScript $builderScript @(
    "--repo", $RepoPath,
    "--repo-name", $RepoName,
    "--candidates-output", $candidatesPath,
    "--output-dir", $trainingDir,
    "--scan-commits", "$ScanCommits",
    "--max-candidates-per-adapter", "$MaxCandidatesPerAdapter",
    "--samples-per-adapter", "$SamplesPerAdapter",
    "--scope", $Scope,
    "--branch", $Branch,
    "--max-snippet-chars", "$MaxSnippetChars",
    "--max-file-lines", "$MaxFileLines",
    "--max-files-per-commit", "$MaxFilesPerCommit",
    "--max-code-files-per-commit", "$MaxCodeFilesPerCommit",
    "--max-test-files-per-commit", "$MaxTestFilesPerCommit",
    "--max-hunks-per-file", "$MaxHunksPerFile",
    "--max-hunk-lines", "$MaxHunkLines",
    "--unified-lines", "$UnifiedLines",
    "--progress-every", "$ProgressEvery"
)
