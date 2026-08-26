param(
    [Parameter(Mandatory = $true)]
    [string]$BatchConfig,
    [Parameter(Mandatory = $true)]
    [string]$OutputRoot,
    [string]$JuliaChannel = '1.12.6',
    [int]$ThreadsPerTumour = 1,
    [int]$MaxParallel = 4,
    [switch]$ValidateOnly
)

$ErrorActionPreference = 'Stop'
$batchPath = (Resolve-Path -LiteralPath $BatchConfig).Path
$projectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$batchRunner = (Resolve-Path -LiteralPath (Join-Path $projectRoot 'bin\run_batch.jl')).Path

if (-not (Test-Path -LiteralPath $OutputRoot)) {
    New-Item -ItemType Directory -Path $OutputRoot | Out-Null
}
$resolvedOutput = (Resolve-Path -LiteralPath $OutputRoot).Path

$previousThreads = $env:JULIA_NUM_THREADS
try {
    $env:JULIA_NUM_THREADS = [string]$ThreadsPerTumour
    $arguments = @(
        "+$JuliaChannel",
        "--project=$projectRoot",
        $batchRunner,
        '--batch-config', $batchPath,
        '--output-root', $resolvedOutput,
        '--max-parallel', [string]$MaxParallel
    )
    if ($ValidateOnly) {
        $arguments += '--validate-only'
    }
    & julia @arguments
    exit $LASTEXITCODE
}
finally {
    $env:JULIA_NUM_THREADS = $previousThreads
}
