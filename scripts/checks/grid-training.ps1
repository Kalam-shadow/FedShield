# Run from the architecture checkout after building the documented CPU/CUDA images.
param(
    [Parameter(Mandatory)] [string] $DataDirectory
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$data = (Resolve-Path -LiteralPath $DataDirectory).Path
if (!(Test-Path -LiteralPath (Join-Path $data 'cifar-10-batches-py/data_batch_1'))) {
    throw 'Expected a prepared CIFAR-10 data directory'
}
$revision = git -C $root rev-parse HEAD
if ($LASTEXITCODE) { throw 'Cannot establish revision' }
$runId = [guid]::NewGuid().ToString('N')
$study = New-Item -ItemType Directory -Path (Join-Path $root "experiments/raw/grid-$runId")
Write-Output "Preserving evidence in $($study.FullName)"
$mounts = @('run', '--rm', '--network', 'none', '-e', 'OMP_NUM_THREADS=1',
    '--mount', "type=bind,source=$root/src,target=/workspace/src,readonly")
docker @mounts --gpus all --mount "type=bind,source=$data,target=/workspace/data,readonly" `
    --mount "type=bind,source=$($study.FullName),target=/study" fedshield:cuda `
    python -m fedshield.entrypoints.grid_training --prepare $revision --require-cuda
if ($LASTEXITCODE) { throw 'Local CUDA reference failed' }

$previous = $env:GRID_STUDY
$env:GRID_STUDY = $study.FullName
$compose = @('compose', '-p', "fedshield-grid-$runId",
    '-f', "$root/deployments/compose/grid.yaml", '-f', "$root/deployments/compose/grid-training.yaml")
try {
    docker @compose up -d
    if ($LASTEXITCODE) { throw 'Could not start isolated Flower services' }
    Start-Sleep -Seconds 6
    docker @compose run --rm submit --training
    if ($LASTEXITCODE) {
        docker @compose logs --tail 30 first second link
        throw 'Managed training failed'
    }
} finally {
    docker @compose down
    $env:GRID_STUDY = $previous
    if ($LASTEXITCODE) { throw 'Check Compose teardown' }
}
docker @mounts --mount "type=bind,source=$($study.FullName),target=/study,readonly" `
    fedshield:dev python -m fedshield.entrypoints.grid_training --compare
if ($LASTEXITCODE) { throw 'Grid parity check failed' }
