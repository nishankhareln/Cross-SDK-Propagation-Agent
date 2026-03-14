param(
    [string]$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path,
    [string]$ImagesDir = "",
    [switch]$PersistKey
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

function Normalize-OpenAIKey([string]$key) {
    if ($null -eq $key) { return "" }
    $clean = $key -replace "[\x00-\x1F\x7F]", ""
    $clean = $clean.Trim().Trim('"').Trim("'")
    return $clean
}

function Read-OpenAIKeyFromEnvFile([string]$envFilePath) {
    if (-not (Test-Path $envFilePath)) {
        return ""
    }

    foreach ($line in Get-Content $envFilePath) {
        if ($line -match '^\s*(?:export\s+)?OPENAI_API_KEY\s*=\s*(.*)\s*$') {
            $rawValue = $Matches[1].Trim()
            if ($rawValue.StartsWith('"') -and $rawValue.EndsWith('"') -and $rawValue.Length -ge 2) {
                $rawValue = $rawValue.Substring(1, $rawValue.Length - 2)
            } elseif ($rawValue.StartsWith("'") -and $rawValue.EndsWith("'") -and $rawValue.Length -ge 2) {
                $rawValue = $rawValue.Substring(1, $rawValue.Length - 2)
            }
            return (Normalize-OpenAIKey $rawValue)
        }
    }
    return ""
}

function Write-OpenAIKeyToEnvFile([string]$envFilePath, [string]$key) {
    $lineValue = "OPENAI_API_KEY=$key"

    if (-not (Test-Path $envFilePath)) {
        Set-Content -Path $envFilePath -Value $lineValue
        return
    }

    $lines = [System.Collections.Generic.List[string]]::new()
    $updated = $false
    foreach ($line in Get-Content $envFilePath) {
        if ($line -match '^\s*OPENAI_API_KEY\s*=') {
            $lines.Add($lineValue)
            $updated = $true
        } else {
            $lines.Add($line)
        }
    }

    if (-not $updated) {
        $lines.Add($lineValue)
    }

    Set-Content -Path $envFilePath -Value $lines
}

function Get-OpenAIKey([string]$projectRoot, [switch]$persistKey) {
    $envKey = Normalize-OpenAIKey $env:OPENAI_API_KEY
    if (-not [string]::IsNullOrWhiteSpace($envKey)) {
        Write-Host "Using OPENAI_API_KEY from current shell environment."
        return $envKey.Trim()
    }

    $envFilePath = Join-Path $projectRoot ".env"
    $fileKey = Read-OpenAIKeyFromEnvFile -envFilePath $envFilePath
    if (-not [string]::IsNullOrWhiteSpace($fileKey)) {
        Write-Host "Using OPENAI_API_KEY from .env file."
        return $fileKey
    }

    $secureKey = Read-Host "Enter OPENAI_API_KEY" -AsSecureString
    $bstr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secureKey)
    try {
        $key = Normalize-OpenAIKey ([Runtime.InteropServices.Marshal]::PtrToStringBSTR($bstr))
    } finally {
        [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr)
    }

    if ([string]::IsNullOrWhiteSpace($key)) {
        throw "OPENAI_API_KEY was empty."
    }

    Write-OpenAIKeyToEnvFile -envFilePath $envFilePath -key $key
    if ($persistKey) {
        [Environment]::SetEnvironmentVariable("OPENAI_API_KEY", $key, "User")
        Write-Host "Saved OPENAI_API_KEY to User environment variables."
    }

    return $key
}

if ([string]::IsNullOrWhiteSpace($ImagesDir)) {
    $ImagesDir = Join-Path $ProjectRoot "diagram"
}

$ingestScript = Join-Path $ProjectRoot "scripts\ingest_all.py"
if (-not (Test-Path $ingestScript)) {
    throw "Ingestion script not found: $ingestScript"
}
if (-not (Test-Path $ImagesDir)) {
    throw "Images directory not found: $ImagesDir"
}

$emptyCodeDir = Join-Path $ProjectRoot "data\raw\empty_code"
$emptyDocsDir = Join-Path $ProjectRoot "data\raw\empty_docs"
New-Item -ItemType Directory -Force -Path $emptyCodeDir, $emptyDocsDir | Out-Null

$openAIKey = Get-OpenAIKey -projectRoot $ProjectRoot -persistKey:$PersistKey
$env:OPENAI_API_KEY = $openAIKey

$pythonCmd = @(Get-PythonCommand)
$pythonExe = $pythonCmd[0]
$pythonPrefix = @()
if ($pythonCmd.Count -gt 1) {
    $pythonPrefix = $pythonCmd[1..($pythonCmd.Count - 1)]
}
$args = @(
    $ingestScript,
    "--code-dir", $emptyCodeDir,
    "--docs-dir", $emptyDocsDir,
    "--images-dir", $ImagesDir,
    "--diagram-dir", $ImagesDir
)

Write-Host "Starting image ingestion..."
& $pythonExe @($pythonPrefix + $args)
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

Write-Host "Image ingestion completed."
