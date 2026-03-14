param(
    [string]$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path,
    [string]$CodeRepoPath = "C:\Users\Acer\LLM_Finetuning\multimodal_rag (1)\localstack",
    [string]$OutputDir = "",
    [int]$MaxExamples = 20000
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function Get-PythonCommand {
    if (Get-Command python -ErrorAction SilentlyContinue) {
        return @("python")
    }
    if (Get-Command py -ErrorAction SilentlyContinue) {
        return @("py", "-3")
    }
    throw "Python is not available on PATH (expected 'python' or 'py')."
}

function Invoke-PythonScript([string]$scriptPath, [string[]]$scriptArgs) {
    $pythonCmd = @(Get-PythonCommand)
    $pythonExe = $pythonCmd[0]
    $pythonPrefix = @()
    if ($pythonCmd.Count -gt 1) {
        $pythonPrefix = $pythonCmd[1..($pythonCmd.Count - 1)]
    }
    & $pythonExe @($pythonPrefix + $scriptPath + $scriptArgs)
    if ($LASTEXITCODE -ne 0) {
        throw "Python script failed: $scriptPath (exit $LASTEXITCODE)"
    }
}

if (-not (Test-Path $ProjectRoot)) {
    throw "Project root not found: $ProjectRoot"
}
if (-not (Test-Path $CodeRepoPath)) {
    throw "Code repo not found: $CodeRepoPath"
}

if ([string]::IsNullOrWhiteSpace($OutputDir)) {
    $OutputDir = Join-Path $ProjectRoot "data\training\localstack_code"
}

$emptyDocsDir = Join-Path $ProjectRoot "data\raw\empty_docs"
$emptyImagesDir = Join-Path $ProjectRoot "data\raw\empty_images"
New-Item -ItemType Directory -Force -Path $emptyDocsDir, $emptyImagesDir, $OutputDir | Out-Null

$ingestScript = Join-Path $ProjectRoot "scripts\ingest_all.py"
$exportScript = Join-Path $ProjectRoot "scripts\export_training.py"

if (-not (Test-Path $ingestScript)) {
    throw "Missing script: $ingestScript"
}
if (-not (Test-Path $exportScript)) {
    throw "Missing script: $exportScript"
}

Write-Host "Step 1/2: Ingesting code-only data from LocalStack repo..."
Invoke-PythonScript $ingestScript @(
    "--code-dir", $CodeRepoPath,
    "--docs-dir", $emptyDocsDir,
    "--images-dir", $emptyImagesDir,
    "--diagram-dir", $emptyImagesDir,
    "--skip-images"
)

$codeAdapters = @(
    "bugfixer",
    "unit_test_generator",
    "docs_generator",
    "code_styler"
)

Write-Host "Step 2/2: Exporting code adapter JSONL files..."
foreach ($adapter in $codeAdapters) {
    Write-Host "  Exporting $adapter..."
    Invoke-PythonScript $exportScript @(
        "--adapter", $adapter,
        "--output-dir", $OutputDir,
        "--max-examples", "$MaxExamples"
    )
}

Write-Host ""
Write-Host "Done. Code training JSONL files are ready in:"
Write-Host "  $OutputDir"
Write-Host ""
Write-Host "Files expected:"
Write-Host "  bugfixer.jsonl"
Write-Host "  unit_test_generator.jsonl"
Write-Host "  docs_generator.jsonl"
Write-Host "  code_styler.jsonl"
