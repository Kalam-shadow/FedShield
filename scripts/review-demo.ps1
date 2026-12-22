# Run from PowerShell with Docker Desktop running.
param([ValidateRange(1, 50)][int]$Rounds = 1)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Write-Host "LIVE DEMO | Two simulated clients on one computer"
Write-Host "Each trains MobileNetV2 on 128 CIFAR-10 images for $Rounds round(s). Allow time for evaluation."
docker run --rm --network none --mount "type=bind,source=$root,target=/workspace,readonly" --tmpfs /workspace/experiments/raw fedshield:dev sh -ec "python scripts/baseline_run.py --rounds $Rounds --samples-per-client 128 --epochs 1 --progress && cat experiments/raw/round-$Rounds-metrics.json"
if ($LASTEXITCODE -ne 0) { throw 'Live run failed. Show the saved G2 review instead.' }
Write-Host ""
Write-Host "Training complete. Flower averaged the clients by sample count."
Write-Host "The accuracy above is a fraction. This tiny run only demonstrates the workflow."
Write-Host "Separate check on two example numbers (outside training)"
docker run --rm --network none --mount "type=bind,source=$root,target=/workspace,readonly" fedshield:dev python scripts/smoke_test.py
if ($LASTEXITCODE -ne 0) { throw 'Separate CKKS check failed.' }
