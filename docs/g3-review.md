# G3 review | Fixed-noise pilot

**Pending owner review.** The pilot tests the training and accounting path. No privacy target or gate approval has been recorded.

## Controls

The [settings](../configs/dp-pilot.yaml) were committed at `11725be` before the comparison. The [pilot runner](../scripts/dp_pilot.py) at `d32ca40` ran all three settings on 2026-12-24 in Python 3.11 CPU Docker. Each run started from the same MobileNetV2 initialization with seed 42. Two clients had disjoint IID CIFAR-10 partitions of 128 images each. Each client kept its own partition across all settings and both rounds. Training used one local epoch per round, batch size 16, learning rate 0.01, SGD momentum 0.9 and weight decay 0.0001. FedAvg weighted by partition size. The disjoint validation and test sets contained 5,000 and 10,000 images.

Opacus 1.6.0 accepted the existing GroupNorm model in static validation. A live gradient check exposed a conflict between in-place ReLU6 and backward hooks. Both training modes now use out-of-place ReLU6. A separate full-size plain G2 rerun reproduced 14.22% validation and 13.22% test accuracy. G2 has a different batch size, sample count and schedule from this pilot.

## Accounting boundary

- The [trainer](../src/fedshield/privacy.py) uses one Opacus PrivacyEngine and Rényi DP (RDP) accountant per participant per run. The accounting unit is adding or removing one training record within that client, assuming fixed public sampling parameters, step schedule and aggregation weights. It does not cover replacing an entire participant, changing the partition assignment or rerunning all the experiments together.
- Plain SGD shuffles without replacement. DP-SGD draws independent Poisson samples at each step. With client size N and requested batch size B, Opacus uses probability `1 / ceil(N / B)`. Here the rate is 0.125. Each epoch schedules eight optimizer steps, including noise-only steps for empty draws. The number of sampled examples varies. FedAvg weights stay fixed. The comparison includes this sampling change.
- The DP optimizer clips each record's gradient across all parameters to L2 norm 1, adds Gaussian noise to the sum, and scales by the expected batch size. The noise standard deviation on the sum is the multiplier times the clipping norm. The accountant checks the actual step history before reporting cumulative epsilon at delta 0.00001. See the [Opacus implementation](https://opacus.ai/api/_modules/opacus/privacy_engine.html) and [accountant interface](https://opacus.ai/api/accounting/iaccountant.html).
- Each round resets SGD momentum and removes the local Opacus wrapper after training. The accountant persists. Only the unwrapped global model and evaluation metadata are checkpointed. Loading a checkpoint restores weights for evaluation. It cannot resume accounting. Starting another run resets the accountant and requires separate composition if releases involve the same records.
- Independent sampling and noise generators use fresh randomness outside the public experiment seed. Opacus secure mode is off for this research pilot. Training loss is checked locally for finiteness and withheld in DP mode. Timing, sample counts, evaluation data, the plain comparison and other side channels are outside this estimate. All clients share one process and model updates remain plaintext. No end-to-end confidentiality claim is made.

## Pilot results

Both clients have identical accountant inputs and therefore the same estimates. Epsilon is cumulative within one run. Runtime covers the entire simulation, including data loading, evaluation and checkpoint writing.

| Training | ε after 8 steps | ε after 16 steps | Final validation | Validation loss | Final test | Wall time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Plain | N/A | N/A | 10.34% | 2.5960 | 10.00% | 12.0 s |
| Noise 1.0 | 3.7934 | 4.6965 | 10.40% | 2.3535 | 10.10% | 31.5 s |
| Noise 1.5 | 1.7613 | 2.2345 | 10.44% | 2.3784 | 10.14% | 30.3 s |

Increasing the noise multiplier reduced the reported epsilon. Accuracy stayed close to uniform guessing on ten classes. The largest validation difference is five correct predictions out of 5,000. One run per setting cannot establish a utility advantage or convergence. The clipping threshold was fixed. The pilot did not measure the fraction of clipped records.

## Repeat locally

Follow [setup](first-run.md) for Docker and CIFAR-10. From the repository root in PowerShell, run the following with a clean checkout. Each invocation creates a fresh ignored directory.

```powershell
$run = New-Item -ItemType Directory -Path ("experiments/raw/g3-" + (Get-Date -Format yyyyMMdd-HHmmss))
$commit = git rev-parse HEAD
Write-Output $run.FullName
docker run --rm --network none --mount "type=bind,source=$PWD,target=/workspace,readonly" --mount "type=bind,source=$($run.FullName),target=/workspace/experiments/raw" -e "FEDSHIELD_GIT_COMMIT=$commit" fedshield:dev python scripts/dp_pilot.py
```

The new directory contains a pilot subfolder with `comparison.json`, `comparison.svg` and separate subfolders per run. Each round file includes the effective settings and a report under each DP client's `privacy` field. Keep the output files local. Random sampling, noise and elapsed time vary between runs.

For one DP run, replace `python scripts/dp_pilot.py` with `python scripts/baseline_run.py --config configs/dp-pilot.yaml --progress` in the command above. Omit the privacy block or use `privacy: {enabled: false}` for plain training. To set the step count per round, choose epochs and batch size using `epochs * ceil(N / B)`. Dashboard presets remain plain.

## Review requested

Review the accounting scope and experimental inputs before selecting a budget. Repeat with additional seeds and a schedule that produces useful validation performance in the plain control before making utility claims. The gate decision and approver remain pending.
