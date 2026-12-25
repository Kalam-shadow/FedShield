# G3 review | Fixed-noise training and accounting

**G3 passed with documented limitations. AC-03 approved.** On 2026-12-25 Abdul Kalam, project owner, approved the academic research prototype under [D-018](decisions.md). The reviewed evidence is on `dev` at [6bff9f2](https://github.com/Kalam-shadow/FedShield/commit/6bff9f2) following PR #16. The run revisions below identify the original experiments.

The decision covers fixed-noise DP-SGD, cumulative per-participant RDP accounting, the three-seed [matched comparison](#matched-comparison) and validation of all 90 round records and 120 DP client reports. The CPU checks passed 89 tests, nine subtests and the separate CKKS smoke check. The saved comparison reproduced the JSON and SVG reports on replay.

### Approved assumptions and limits

For the completed G3 experiments only, the owner accepted record-level add/remove adjacency within each participant, independent RDP accountants accumulating across all rounds of one trial, fixed public sampling parameters and aggregation weights, Poisson probability 0.125, L2 clipping norm 1.0 and δ = 0.00001. Noise multipliers 1.0 and 1.5 were experimental settings. See the [accounting boundary](#accounting-boundary).

- There is no client-level or end-to-end privacy guarantee and no combined guarantee across repeated experiments.
- Secure RNG mode was disabled. Model updates remain plaintext.
- Predictive accuracy is insufficient for practical use. GPU training was unverified at approval. See [subsequent environment checks](environment.md#gpu-training-on-the-owners-workstation) separately.
- The accounting assumptions in [O-004](decisions.md#open-decisions) are resolved for G3. The final privacy budget remains open. Select and predeclare ε and δ targets before future privacy experiments. Observed estimates do not set those targets.

## Matched comparison

On 2026-12-24 the [predeclared plan](../configs/dp-comparison.yaml) from `8635f82` ran at `4744160` in Python 3.11 Docker with PyTorch 2.16.0+cpu, eight threads and Opacus 1.6.0. The [run guide](first-run.md#matched-privacy-comparison) explains how to reproduce the study. An earlier interrupted attempt was preserved locally and excluded in full. All nine trials below started fresh on the same revision.

For each seed, plain SGD and both DP-SGD settings shared the MobileNetV2 initialization, two disjoint IID subsets of 512 CIFAR-10 images and the same 5,000 validation images. The order rotated by seed. Each of ten FedAvg rounds used one local epoch, batch size 64, learning rate 0.01, momentum 0.9 and weight decay 0.0001. Only the validation split was evaluated. DP used clipping norm 1 and Poisson sampling at 0.125 for eight steps per round. Each client's RDP accountant accumulated 80 steps at δ = 10⁻⁵.

### Round 10 results

| Training | Validation accuracy | Loss | Change vs plain (pp) | Per-client ε | Wall time (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Plain | 13.91% ± 0.51% | 2.4940 ± 0.0342 | Reference | N/A | 50.6 ± 4.1 |
| Noise 1.0 | 9.79% ± 0.13% | 2.3386 ± 0.0102 | -4.12 ± 0.57 | 8.8950 | 497.6 ± 69.9 |
| Noise 1.5 | 9.70% ± 0.21% | 2.3418 ± 0.0171 | -4.21 ± 0.72 | 4.4675 | 547.1 ± 33.3 |

Each mean is shown with the sample standard deviation across three seeds. Accuracy changes subtract the same seed's plain accuracy in percentage points. Both clients and all seeds had the same ε at a given multiplier. The estimate covers a single trial. Timing includes loading, training, validation and checkpoint writing. A separate single-thread test run overlapped the first plain control, so treat the timings as approximate.

| Seed | Plain accuracy | Noise 1.0 accuracy | Noise 1.5 accuracy |
| ---: | ---: | ---: | ---: |
| 42 | 14.26% | 9.86% | 9.62% |
| 43 | 14.14% | 9.64% | 9.54% |
| 44 | 13.32% | 9.86% | 9.94% |

The three plain controls reproduced the earlier recorded round 1 and 10 validation scores. Mean plain accuracy improved from 9.87% to 13.91% while loss rose from 2.3651 to 2.4940. Both DP settings had lower final loss but classified fewer images correctly than their plain controls. Cross-entropy depends on the probability assigned to the correct label, while accuracy counts only the top choice. Lower loss alone is insufficient evidence of improved classification.

The DP runs took about ten to eleven times as long as the plain controls. Increasing the multiplier reduced the estimated ε, and both settings stayed near 10% accuracy. Three seeds with fresh DP randomness cannot establish a reliable ranking between the two noise levels. Sampling and clipping also differ from plain training. The comparison cannot isolate the effect of noise alone.

The [report](../src/fedshield/results.py) checked 90 round files and 120 DP client reports against the plan, including a replay of cumulative ε for each schedule. No test metrics or DP client training losses appeared in these records. The replay uses the same accountant library as training. It checks consistency and does not independently prove the privacy assumptions.

## Original pilot controls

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

## Follow-up

Validate CUDA separately, check plain training stability on validation data and [design the G4 comparison](next-stage-plan.md). AC-04 remains open.
