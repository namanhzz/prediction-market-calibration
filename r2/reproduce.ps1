$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path $Root ".venv\Scripts\python.exe"
$DataPath = $env:DATA_DIR
if (-not $DataPath) {
    $DataPath = Join-Path $Root "..\prediction-market-analysis\data"
}
$DataDir = Resolve-Path -LiteralPath $DataPath

if (-not (Test-Path -LiteralPath $Python)) {
    throw "Missing virtualenv Python at $Python. Run: py -m venv .venv; .\.venv\Scripts\python.exe -m pip install -e ."
}

$env:DATA_DIR = $DataDir.Path
$env:OUTPUT_DIR = Join-Path $Root "output"
$env:XLA_FLAGS = "--xla_force_host_platform_device_count=4 --xla_cpu_multi_thread_eigen=false"
$env:OMP_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"

$Steps = @(
    @{ Script = "scripts\verify_kalshi_inputs.py"; Arguments = @() },
    @{ Script = "scripts\run_kalshi.py"; Arguments = @() },
    @{ Script = "scripts\run_revision_diagnostics.py"; Arguments = @() },
    @{ Script = "scripts\run_bayesian_decomp.py"; Arguments = @("--warmup", "3000", "--draws", "4000", "--chains", "4", "--seed", "42", "--target-accept", "0.999") },
    @{ Script = "scripts\run_cross_platform.py"; Arguments = @() },
    @{ Script = "scripts\run_robustness.py"; Arguments = @() },
    @{ Script = "scripts\compare_politics_size_clusters.py"; Arguments = @("--draws", "5000", "--seed", "2718") },
    @{ Script = "scripts\review_followup_checks.py"; Arguments = @("--raw", "--bursts", "--size-bins") },
    @{ Script = "scripts\rebuild_kalshi_diagnostics.py"; Arguments = @() },
    @{ Script = "scripts\rebuild_politics_subgroups.py"; Arguments = @() },
    @{ Script = "scripts\rebuild_r2_displays.py"; Arguments = @() }
)

foreach ($Step in $Steps) {
    Write-Host ""
    Write-Host "==> $($Step.Script)"
    $Arguments = $Step.Arguments
    & $Python (Join-Path $Root $Step.Script) @Arguments
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
}
