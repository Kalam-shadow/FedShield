# First run and code walkthrough

## Set up once

Use PowerShell from the folder containing Dockerfile. Start Docker Desktop with Linux containers. Build the Python 3.11 CPU image and run the tests and standalone CKKS check.

```powershell
docker build -t fedshield:dev .
docker run --rm --mount "type=bind,source=$PWD,target=/workspace,readonly" fedshield:dev
```

The first build needs internet access. Rebuild after dependency changes. The tests can run without the full dataset.

Check for the local dataset.

```powershell
Test-Path .\data\cifar-10-batches-py\test_batch
```

If this returns False, download the official Python archive following the [dataset record](dataset-model-decision.md). Save it as data/cifar-10-python.tar.gz. Check the file before extraction.

```powershell
$archive = '.\data\cifar-10-python.tar.gz'
if ((Get-FileHash $archive -Algorithm MD5).Hash -ne 'c58f30108f718f92721af3b95e74349a') { throw 'Archive mismatch' }
tar -xzf $archive -C data
```

The extracted folder should contain data_batch_1 through data_batch_5 and test_batch. Use only the official source because the loader reads Python pickle files.

## Follow one image through the code

Imagine an image labeled “cat” in the training set.

1. [data.py](../src/fedshield/data.py) loads the images and labels. It sets aside 5,000 validation images and keeps 10,000 test images separate. A seeded shuffle divides the remaining 45,000 between clients. Our cat goes to one client.
2. [model.py](../src/fedshield/model.py) creates MobileNetV2. For each image it produces ten scores, one per possible class.
3. [training.py](../src/fedshield/training.py) processes small groups called batches. The loss measures how well predictions match labels. Training adjusts model weights to reduce this error. One pass through the local examples is an epoch.
4. [federation.py](../src/fedshield/federation.py) gives both clients the same starting weights. Each trains in turn. Flower combines the resulting weights using the number of examples per client. Two equally sized clients contribute equally. This completes one round.
5. [baseline_run.py](../scripts/baseline_run.py) evaluates the combined model on unseen images. Use validation results to choose settings. Save test accuracy for reporting.

## Try a small experiment

First run the [demo](../scripts/review-demo.ps1). Look for two client IDs, 128 examples each and a global test score. Multiply accuracy by 100 to get a percentage. A score near 10% is plausible with so little training.

To explore two rounds and keep the files, run the following in PowerShell. It creates a new folder for each run. Running the Python script directly in the project root would reuse the G2 filenames.

```powershell
$run = New-Item -ItemType Directory -Path ("experiments/raw/practice-" + (Get-Date -Format yyyyMMdd-HHmmss))
docker run --rm --network none --mount "type=bind,source=$PWD,target=/workspace,readonly" --mount "type=bind,source=$($run.FullName),target=/workspace/experiments/raw" fedshield:dev python scripts/baseline_run.py --rounds 2 --samples-per-client 128 --epochs 1
Get-ChildItem $run.FullName
```

Compare validation loss and accuracy across the two round files. Did the second round help? A single small experiment cannot establish a trend. To repeat the G2 settings, use 1 round, 22500 samples per client and 1 epoch. These command-line options control the runner. Editing configs/baseline.yaml alone has no effect on this script.

| Output | Meaning |
| --- | --- |
| partition_manifest.json | How many examples each client received |
| round-1-metrics.json | Client loss and time, global validation and test results |
| mobilenetv2-fedavg-final.pt | Saved model checkpoint for later use |

## Common surprises

- **CUDA available False** is expected in the CPU image.
- **Docker engine connection error** usually means Docker Desktop needs to finish starting. Check with docker info.
- **Missing data_batch_1** usually means the archive was extracted in a different folder.
- **git-unavailable-in-container** means the runner could not record a revision. Save the output of git rev-parse HEAD alongside formal experiments.
- **CKKS passed** means the separate arithmetic check succeeded. The model weights in this baseline are still plaintext.
