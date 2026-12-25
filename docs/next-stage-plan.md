# Next steps after G3

Abdul Kalam approved [G3 and AC-03 with limitations](g3-review.md) on 2026-12-25. The [project tracker](../References/FedShield_Approved_Project_Plan_v1_1.html) now points to G4, Weeks 7–8. G4 remains open.

The [CUDA smoke check](environment.md#gpu-training-on-the-owners-workstation) and [plain stability study](#gpu-validation-results) are complete. The [G2 reference](g2-review.md) and CPU [matched results](g3-review.md#matched-comparison) remain unchanged.

The [plain controls](learning-controls.md) found that larger fixed cohorts and
more local work improved learning, while fresh data alone at fixed compute
reduced accuracy. Review the larger schedule and its [candidate calibration](g4-design.md#candidate-fixed-calibration-for-review)
before any new private study. Keep historical targets and configurations intact.

1. Review the [adaptive-noise design](g4-design.md), including the probe source, bounds and conditional accounting argument. The [provisional ceilings](decisions.md) cover individual trials. Final targets remain open under O-004.
2. Compare fixed and adaptive settings under reviewed accounting assumptions. Recreate all controls together when settings or hardware change. Record edge resource measurements and optional export feasibility before G4 review.
3. Later, check CKKS aggregation against a plaintext reference with the secret key outside the aggregator.

## Plain stability check

The G3 control gained accuracy while mean validation loss rose from 2.3651 to 2.4940. A smaller learning rate may reduce that rise. This is an exploratory, plain-only comparison. Plain results carry no privacy guarantee. Keep results local.

The [plan](../configs/plain-stability.yaml) pairs 0.01 (reference), 0.003 and 0.001 at seeds 42–44. Rotate the order by seed. Use the same MobileNetV2 initialization and IID subsets per seed, two clients with 512 CIFAR-10 images each, ten FedAvg rounds, one epoch per round, batch size 64, SGD momentum 0.9 and weight decay 0.0001. Use all 5,000 validation images after each round. Skip test evaluation.

Before seeing the results, define a candidate as an improvement if it has lower mean round-10 loss than the GPU reference, no increase in mean loss from round 1 to 10 and at least the reference mean round-10 accuracy. Among qualifying candidates prefer higher accuracy, then lower loss. If neither qualifies, retain the reference for comparison and report the trade-off. Show per-seed scores, mean and sample standard deviation. Three seeds support exploration only. Leave the G2 and G3 configurations unchanged.

### GPU validation results

The plan and selection rule were committed at `6298e68`. All nine plain trials ran at `cf3a6db` on 2026-12-25 in [CUDA Docker](environment.md#gpu-training-on-the-owners-workstation). The report and a separate calculation from the 90 round files agreed. No test evaluation or DP trials were performed. The table shows mean ± sample standard deviation across seeds. Loss drift is round 10 minus round 1.

| Learning rate | Round 10 accuracy | Round 10 loss | Loss drift |
| ---: | ---: | ---: | ---: |
| 0.01 | 14.58% ± 2.02% | 2.4084 ± 0.0932 | +0.0659 ± 0.0943 |
| 0.003 | 16.20% ± 3.04% | 2.2359 ± 0.0562 | −0.1007 ± 0.0613 |
| 0.001 | 14.79% ± 0.81% | 2.2595 ± 0.0106 | −0.0778 ± 0.0183 |

| Seed | 0.01 accuracy / loss | 0.003 accuracy / loss | 0.001 accuracy / loss |
| ---: | ---: | ---: | ---: |
| 42 | 15.90% / 2.3066 | 15.70% / 2.2527 | 15.60% / 2.2542 |
| 43 | 15.58% / 2.4289 | 13.44% / 2.2818 | 13.98% / 2.2526 |
| 44 | 12.26% / 2.4895 | 19.46% / 2.1732 | 14.80% / 2.2716 |

Both lower rates met the rule and reduced loss from round 1 for every seed. **0.003 is the exploratory choice** by mean accuracy. Its paired gain was 1.62 ± 4.93 percentage points, driven by seed 44. Accuracy declined for seeds 42 and 43. The 0.001 setting had the smallest accuracy spread. These results do not establish a consistent accuracy gain or predict DP utility. Keep the historical defaults intact.

### Reproduce the plain comparison

After [GPU setup](environment.md#gpu-training-on-the-owners-workstation), run from a clean checkout with CIFAR-10 present in PowerShell.

```powershell
$run = New-Item -ItemType Directory -Path ("experiments/raw/stability-" + (Get-Date -Format yyyyMMdd-HHmmss)) -ErrorAction Stop
$commit = git rev-parse HEAD
$mounts = @('--rm', '--network', 'none', '--gpus', 'all',
    '--mount', "type=bind,source=$PWD,target=/workspace,readonly",
    '--mount', "type=bind,source=$($run.FullName),target=/workspace/experiments/raw",
    '-e', "FEDSHIELD_GIT_COMMIT=$commit", 'fedshield:cuda')
docker run @mounts python scripts/plain_stability.py --require-cuda
```

Read `stability/stability.json` under the new folder. Each row includes final paired changes against 0.01 and within-run loss drift (last minus first). If interrupted, preserve the directory and append `--resume` to the last command with the same mounts, revision and runtime. The runner validates completed trials and starts interrupted trials from scratch.

## Plain training duration

At both 0.003 and 0.001, all three seeds gained validation accuracy between rounds 8 and 10. To test whether the ten-round cutoff limits learning, repeat the [two lower rates](../configs/plain-horizon.yaml) from scratch for 30 rounds. Keep every other stability setting fixed. Use the command above with a fresh mount and append `--horizon`. Read `horizon/horizon.json`. Do not evaluate the test split.

Compare rounds 10 and 30 within each seed and rate. Check the first ten rounds against the earlier runs. Report paired changes and sample deviations. Prefer a longer plain control only if mean validation loss falls and accuracy rises for all three seeds at that rate. Rank qualifying rates by mean final accuracy, then lower loss. This is exploratory. More rounds also mean more private steps at a fixed sampling rate, so recalibrate before considering the longer schedule for DP.

### Duration results

All six RTX 3050 trials ran at `5f1fcd1`. All 60 validation records for rounds 1–10 matched the corresponding stability trials exactly. The table compares round 30 with round 10. Changes are paired means ± sample standard deviation across seeds 42–44.

| Rate | Round 30 accuracy | Change (pp) | Round 30 loss | Loss change | Accuracy gains by seed (pp) |
| --- | --- | --- | --- | --- | --- |
| 0.003 | 20.51% ± 2.43% | +4.31 ± 2.12 | 2.4915 ± 0.0508 | +0.2556 ± 0.0086 | +2.60, +6.68, +3.66 |
| 0.001 | 18.81% ± 1.39% | +4.02 ± 0.87 | 2.3432 ± 0.0685 | +0.0837 ± 0.0627 | +3.86, +3.24, +4.96 |

Accuracy rose in every pair, but so did validation loss. Mean local training loss fell from 2.0690 to 1.3654 at 0.003 and from 2.1631 to 1.5399 at 0.001. This divergence is consistent with overfitting. Local training and global validation use different models and modes. Neither longer run qualified. Keep ten rounds at 0.003 for the [fixed GPU controls](g4-design.md#fixed-gpu-controls). Next, investigate greater sample diversity at a fixed number of optimizer steps. Changing the client size also changes the sampling rate.

## Confidential disclosure review

Proposed alongside Week 5 work on 2026-12-21. No novelty finding, scope expansion or gate approval has been recorded. Keep the disclosure, drawings, contributor history and detailed comparisons in a confidential workspace outside Git.

1. Ask the institutional IP office about review and filing timing before public presentations or publication. Record any previous disclosures and dates privately.
2. Search patent databases and research literature. Log queries, search dates, publication identifiers, relevant claims or passages and links. Build a private matrix with one row per proposed feature and its combination with others. Mark each as disclosed, partially covered or unresolved, with supporting references.
3. Trace one training round. Identify who can observe each input, when it becomes available and whether verification requires access to an individual update. Check the proposed privacy unit and accounting against the actual training mechanism.
4. Document which encryption settings must be compatible for aggregation. Start with a shared configuration and keep the secret key outside the aggregator. Treat alternative configurations and physical IoT tests as proposals requiring scope review.
5. Revise the private draft and diagrams to distinguish demonstrated behavior, planned experiments and hypotheses. Link numerical claims to reproducible evidence. Flag unsupported claims about privacy, performance, novelty or legal compliance for review.

## Earlier setup and baseline work

This plan follows the approved Module 1 / G1 criteria. G1 is complete with one recorded project-board token-scope exception; Abdul Kalam approved the scope on 2026-12-20.

## Stage A — Python 3.11 runtime validation

| Step | Action | Status | Exit evidence |
|---|---|---|---|
| A1 | Verify Docker Desktop engine and Compose from Windows. | Done | Docker Engine 29.10.2 and Compose 5.8.1 respond. |
| A2 | Confirm WSL distro and integration. | Done | Kali Linux Rolling 2026.4 has Python 3.14.10/pip 26.3; Docker CLI reaches Docker Engine 29.10.2 through WSL integration. |
| A3 | Resolve a Python 3.11 container dependency set without downloading a CUDA runtime. | Done | Pip dry-run resolves all pinned packages and selects `torch==2.16.0+cpu` from the official CPU index. |
| A4 | Install dependencies and the local package in a disposable Python 3.11 container. | Done | All pinned dependencies installed; editable install of FedShield succeeded. |
| A5 | Run tests and the CKKS create/encrypt/add/decrypt smoke test. | Done | 10 tests passed; TenSEAL CKKS context/add/decrypt passed; CUDA unavailable in this CPU container as expected. |
| A6 | Record outcome and choose the persistent dev path. | Done | The `Dockerfile` builds a reusable Python 3.11 CPU validation image. The test/CKKS run passed from Kali WSL; a subsequent build reused the cached dependency layer, and `docker run` performs no dependency install. |

The attempted default PyPI install selected a CUDA-enabled PyTorch stack and began downloading a 547 MB torch wheel plus CUDA dependencies. That run was stopped before test execution. It must not be reported as a successful install. The official CPU-only PyTorch build installed successfully; editable package installation succeeded; all 10 tests passed; and the CKKS encrypted-add/decrypt check passed. The first smoke attempt found a missing local package install, which was fixed by adding package metadata in `pyproject.toml`.

## Stage B — Remaining G1 decisions and approvals

| Step | Action | Owner | Exit evidence |
|---|---|---|---|
| B1 | Verify CIFAR-10 source terms and citation requirements before downloading. | Project owner | Approved by Abdul Kalam on 2026-12-20: official University of Toronto distribution, citation, no Git/no redistribution, and checksum record. |
| B2 | Sign off the initial threat model: honest-but-curious aggregator and passive network observer in scope; malicious clients and collusion excluded. | Abdul Kalam | Signed off on 2026-12-20 in `docs/threat-model.md` and `docs/g1-review.md`. |
| B3 | Confirm governance/board status and that manual review is the accepted solo-work control. | Repository admin/project owner | Manual review approved by Abdul Kalam. Project-board visibility remains a recorded exception because the CLI token lacks `read:project`. |
| B4 | Agree model pilot controls and the client partition/split protocol. | Abdul Kalam | Approved: seed 42, 45k/5k/10k split, 2-client IID 22,500/22,500 training partition. |
| B5 | Complete model pilot and select model/partition. | Implementation | MobileNetV2 selected; official CIFAR-10 pilot and baseline config recorded. |
| B6 | Record G1 pass/hold/exception. | Abdul Kalam | G1 PASS WITH RECORDED EXCEPTION recorded on 2026-12-20. |

Do not silently treat proposed owners, model choices, threat assumptions, or legal terms as approved.

## Stage C — Week 3 after G1

1. Done: implement the CIFAR-10 loader with explicit train/validation/test separation and input checks.
2. Done: implement the deterministic two-client partitioner and a count-only partition manifest.
3. Done: implement and compare the selected CNN candidates from the approved pilot; add an Opacus compatibility check.
4. Done: add configured local train/evaluate functions, seeded runs, and safe structured metrics.
5. Done: test a one-client local run and checkpoint round-trip.
6. Done: complete the repeatable two-client Flower/FedAvg round and baseline metrics for G2. A 3-round pipeline smoke passed, and a full IID partition 1-round run passed with 22,500 examples per client.
