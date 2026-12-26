# Fixed controls on the replicated cohort

## Protocol frozen before training · 2026-12-26

Run [the matched plan](../configs/g4-cohort.yaml) on the RTX 3050. Repeat
the 2,048-image plain reference on seeds 45–47 and pair each with all three
[recalibrated settings](g4-design.md#candidate-fixed-calibration-for-review).
Keep the G3 adjacency and release assumptions. Each fixed participant uses
320 Poisson steps at 1/32 including empty draws, clipping 1, δ = 10⁻⁵.
Check both sides of each 0.001 grid boundary and replay one-step RDP times
320 before running. Require exact plain validation replay across ten rounds.
Compare final validation accuracy, loss, paired changes, wall seconds and
peak allocated CUDA tensor bytes. Skip the test split. No adaptive selection.

Treat ε as a per-participant, per-trial record estimate only. Overlap with
plain training and previous trials prevents a joint privacy claim. Keep all
individual records local. No secure RNG, encrypted transport or gate approval.
Preserve partial runs and review any interruption before authorizing a retry.

## Reproduction

Use the Python 3.11 [CPU and CUDA images](environment.md) and local CIFAR-10.
Verify the calibration first in the CPU image with the checkout mounted
read-only at /workspace. Stop on any failure. Use [fresh GPU mounts](next-stage-plan.md#reproduce-the-plain-comparison)
with a new cohort directory. The historical configs remain unchanged.

```powershell
docker run --rm --network none --mount "type=bind,source=$PWD,target=/workspace,readonly" fedshield:dev python -m pytest -qs -p no:cacheprovider tests/test_cohort.py
docker run @mounts python scripts/checks/cuda_smoke.py
docker run @mounts python scripts/dp_comparison.py --g4-cohort --require-cuda
docker run @mounts python scripts/dp_report.py
```

For the cross-study audit, mount the checkout read-only in the CPU image.
Use `--tmpfs /workspace/experiments/raw` so Docker can create the child
mount points. Map the new comparison directory and the original replication directory
read-only under /workspace/experiments/raw as comparison and replication.
Run `python scripts/experiments/cohort_report.py`. It checks the full
plan, CUDA peaks, validation curves and all per-client accounting prefixes.
The reference is the 2,048-example arm at `f9565f4`. Only the plain
validation records must match exactly. Fresh DP sampling and noise vary.

## Validation evidence · 2026-12-26

Revision `588f47b`, Python 3.11 Docker, RTX 3050 Laptop GPU, PyTorch
2.16.0+cu132 and Opacus 1.6.0. CPU replay before CUDA training confirmed
the three caps and the immediately lower grid points. The synthetic CUDA
optimizer check passed. All 12 trials completed. The audit checked 120
rounds and 180 private participant reports. The 30 plain validation records
matched the original replication exactly. No test evaluation.

Means ± sample SD over seeds 45–47. ε is cumulative per participant at
δ = 10⁻⁵ for one training record in one trial under the [G3 assumptions](g3-review.md#approved-assumptions-and-limits).
Paired changes subtract the same seed's plain result before rounding.

| Cap / σ | ε | Accuracy | Loss | Accuracy change (pp) | Loss change | Seconds | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Plain | — | 25.81% ± 0.50 | 1.9660 ± 0.0266 | — | — | 32.4 ± 0.3 | 175 ± 0 |
| 2 / 1.485 | 1.999093 | 10.07% ± 0.41 | 2.3215 ± 0.0066 | −15.73 ± 0.12 | +0.3555 ± 0.0331 | 191.4 ± 110.0 | 3,397 ± 111 |
| 4 / 1.011 | 3.993967 | 10.33% ± 0.82 | 2.3203 ± 0.0044 | −15.47 ± 0.84 | +0.3543 ± 0.0288 | 214.0 ± 105.7 | 3,487 ± 111 |
| 8 / 0.751 | 7.982095 | 10.05% ± 0.19 | 2.3171 ± 0.0041 | −15.75 ± 0.49 | +0.3511 ± 0.0291 | 258.3 ± 117.8 | 3,578 ± 65 |

Each cell below gives final accuracy (%) / loss / wall seconds / peak MiB.

| Seed | Plain | Cap 2 | Cap 4 | Cap 8 |
| --- | --- | --- | --- | --- |
| 45 | 25.50 / 1.9506 / 32.7 / 175 | 9.90 / 2.3242 / 133.4 / 3,461 | 9.42 / 2.3254 / 122.6 / 3,423 | 9.84 / 2.3218 / 122.3 / 3,540 |
| 46 | 25.54 / 1.9968 / 32.1 / 175 | 9.78 / 2.3140 / 122.5 / 3,269 | 11.02 / 2.3182 / 189.6 / 3,615 | 10.22 / 2.3145 / 323.3 / 3,652 |
| 47 | 26.38 / 1.9508 / 32.5 / 175 | 10.54 / 2.3264 / 318.3 / 3,462 | 10.56 / 2.3174 / 329.7 / 3,423 | 10.10 / 2.3151 / 329.2 / 3,540 |

The larger plain baseline reproduced. All nine paired private trials had
lower accuracy and higher loss. No reliable utility ordering emerged near
10% chance. The plain path also changes sampling and clipping, so these
results cannot isolate the effect of noise. Before optimizing noise timing,
review whether separate sampling and clipping controls are warranted.

Time covers simulation, validation and checkpoint writing with CUDA
synchronization. CPU validation jobs overlapped part of training. Later
private trials were slower across settings. Timing differences cannot be
attributed to σ. Peaks use reset PyTorch allocated tensor bytes per trial
divided by 2²⁰. They exclude cached reservations, other processes and host
RAM. These are workstation diagnostics outside the model privacy estimate.
No adaptive advantage, physical edge result or gate approval follows.
