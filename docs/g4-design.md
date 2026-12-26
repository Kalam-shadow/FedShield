# G4 adaptive-noise proposal

**Adaptive design under review, 2026-12-26.** G4 and AC-04 remain open. [D-020](decisions.md) selects provisional research targets. No adaptive advantage or final privacy guarantee is established. See the [2,048-example controls](cohort-controls.md) for the current schedule.

## Fixed GPU controls

Predeclare one plain control and three fixed settings for each seed 42–44 on the RTX 3050. Use [this plan](../configs/g4-fixed.yaml) with the [ten-round choice](next-stage-plan.md#duration-results). Each trial starts fresh. Two clients each reuse 512 IID images, batch size 64, one epoch per round, learning rate 0.003, SGD momentum 0.9 and weight decay 0.0001. Compare final accuracy and loss on 5,000 validation images, paired changes versus plain and runtime. Skip test evaluation. Use new independent sampling and noise draws for each DP trial.

Apply the [G3 assumptions and limitations](g3-review.md#accounting-boundary) to these fixed runs. Each ceiling concerns adding or removing one record within one participant in one trial. Use fixed public counts and weights, flat L2 clipping at 1, Poisson rate 1/8 and 80 steps per participant including empty draws. Use separate Opacus 1.6.0 RDP accountants and δ = 0.00001. No joint release budget, client-level guarantee or end-to-end protection. Updates remain plaintext and secure RNG is off.

| ε ceiling | Fixed multiplier | Estimated ε | ε one grid step lower |
| ---: | ---: | ---: | ---: |
| 2 | 2.679 | 1.999538 | 2.000488 |
| 4 | 1.614 | 3.997018 | 4.000792 |
| 8 | 1.060 | 7.993355 | 8.006901 |

Data-free calibration used binary search over integer thousandths from 1.000 to 6.000. Replay each candidate with a fresh accountant. The [tests](../tests/test_comparison.py) check the chosen multiplier and its immediate predecessor. The runner checks all ceilings before creating any output. Use the [GPU mounts](next-stage-plan.md#reproduce-the-plain-comparison) with a fresh folder and run the following in PowerShell.

```powershell
docker run @mounts python scripts/dp_comparison.py --g4-fixed --require-cuda
docker run @mounts python scripts/dp_report.py
```

Preserve incomplete attempts. Append `--resume` to the first command with the same revision, mounts and runtime. Rerun all arms together for a future adaptive comparison.

## GPU validation results

At `63f006a` on 2026-12-25, all 12 trials completed with CUDA required. Values below are means ± sample standard deviations for three seeds. Accuracy changes are paired by seed. The table above gives the corresponding per-participant ε estimates at δ = 0.00001.

| Setting | Accuracy | Loss | Change vs plain (pp) | Wall time (s) |
| --- | ---: | ---: | ---: | ---: |
| Plain | 16.20% ± 3.04% | 2.2359 ± 0.0562 | Reference | 15.3 ± 0.8 |
| ε cap 2 | 10.00% ± 0.51% | 2.3505 ± 0.0104 | −6.20 ± 3.17 | 57.2 ± 26.7 |
| ε cap 4 | 10.02% ± 0.73% | 2.3580 ± 0.0225 | −6.18 ± 3.46 | 48.4 ± 17.4 |
| ε cap 8 | 10.23% ± 0.25% | 2.3533 ± 0.0267 | −5.97 ± 3.19 | 56.9 ± 31.6 |

| Seed | Plain accuracy / loss | Cap 2 | Cap 4 | Cap 8 |
| --- | --- | --- | --- | --- |
| 42 | 15.70% / 2.2527 | 9.44% / 2.3527 | 9.36% / 2.3621 | 10.02% / 2.3443 |
| 43 | 13.44% / 2.2818 | 10.44% / 2.3597 | 10.80% / 2.3781 | 10.50% / 2.3833 |
| 44 | 19.46% / 2.1732 | 10.12% / 2.3391 | 9.90% / 2.3336 | 10.16% / 2.3323 |

All DP arms remained near the 10% chance level. No reliable ordering emerges. Plain SGD differs in sampling and clipping as well as noise. Seed 44 DP trials took 68.5–93.3 seconds compared with 37.2–46.8 seconds for the other two seeds. CPU tests overlapped part of this study. Treat timings as approximate.

Checks covered 120 round records and 180 DP client reports. The plain validation curves matched the earlier 0.003 runs exactly. CPU replay reproduced the JSON reports and SVGs for both the historical G3 study and this one. Multiplying one-step RDP by each prefix length and converting at the declared δ also reproduced all three curves with the same Opacus library. This checks numerical consistency only. No test split evaluation, adaptive trial, edge benchmark or gate decision.

## Exploratory frozen-feature arm

Under [D-022](decisions.md), the owner authorized a separate, non-gate linear-probe arm. Use the torchvision `MobileNet_V2_Weights.IMAGENET1K_V2` checkpoint and its standard preprocessing (resize to 232, center crop to 224, then ImageNet normalization). Freeze the backbone in evaluation mode and train only a 10-class linear head at learning rate 0.5. Compare a plain control with fixed DP multipliers 1.485, 1.011 and 0.751 for seeds 45–47. Each of two clients uses 2,048 IID records, 10 rounds, one epoch per round and batch size 64. Evaluate validation only.

The runner checks the full 320-step schedule against the provisional per-client ε caps before creating output and requires CUDA when invoked with `--require-cuda`. Its summary records the full checkpoint SHA-256 and preprocessing identifier. These checks do not establish the weight source's usage rights, independence from any CIFAR-10 split, or an aggregate budget across seeds or runs. Those questions remain open. Keep checkpoint and raw results local. Do not use this arm as G4 gate evidence or as a substitute for the adaptive comparison in AC-04.

With the CUDA image and local CIFAR-10 available, make a fresh output directory and run from the repository root:

```powershell
$run = New-Item -ItemType Directory -Path ("experiments/raw/probe-" + (Get-Date -Format yyyyMMdd-HHmmss))
$commit = git rev-parse HEAD
docker run --rm --network none --gpus all `
  --mount "type=bind,source=$PWD,target=/workspace,readonly" `
  --mount "type=bind,source=$($run.FullName),target=/workspace/experiments/raw" `
  fedshield:cuda python scripts/experiments/linear_probe.py `
  --weights data/mobilenet_v2_imagenet.pth --output experiments/raw/probe `
  --commit $commit --require-cuda
```

Obtain the checkpoint from the torchvision V2 URL recorded in its weights enum. Review its academic-use terms and the unresolved overlap question before interpreting results beyond this non-gate pilot. Record every learning rate tried; selecting among rates based on validation results is validation tuning.

### First GPU result · 2026-12-26

At commit `af03922`, the RTX 3050 completed all 12 trials in the fresh run
`experiments/raw/probe-20261226-205006`. The one predeclared learning rate was
0.5. Final validation accuracies were:

| Seed | Plain | ε = 2 | ε = 4 | ε = 8 |
| ---: | ---: | ---: | ---: | ---: |
| 45 | 77.44% | 70.84% | 73.16% | 74.58% |
| 46 | 77.08% | 70.50% | 73.10% | 75.40% |
| 47 | 77.28% | 71.62% | 73.48% | 74.44% |
| Mean | 77.27% | 70.99% | 73.25% | 74.81% |

This is the first utility evidence for the frozen-feature design. It is not G4
gate evidence, does not verify the public-data provenance or overlap assumptions,
and does not establish a combined privacy budget across seeds or runs. The probe
used the validation split only. The local run summary and full round records are
preserved outside Git. No test split was evaluated and no learning-rate tuning
was performed.

## Question

Can assigning more noise when a model looks confident and a simulated client has more resource headroom reduce utility loss at a common privacy ceiling? Lower confidence or less headroom shifts the setting toward the lower bound. This tests a choice of where to add noise. Changing a multiplier does not reduce the number of gradient computations.

## Inputs and timing

Before local training in round t, use only the previous round's released DP global model and public configuration. Choose once per participant and keep the multiplier constant throughout the round.

- **Confidence proxy C** is the mean of the maximum softmax probability per image, measured in evaluation mode on a fixed public probe set. Every participant sees the same global proxy. This measures confidence, which may be high even when predictions are wrong. Freeze a disjoint, approved public probe source, preprocessing and checksum before the study. Do not use private local predictions, training losses, gradients, validation or test records. No probe source is approved yet.
- **Resource headroom H** is a simulated public fraction in [0, 1]. Compute it as (capacity MiB − reserved MiB) / capacity MiB from a predeclared per-participant, per-round table. Require positive capacity and a reservation between zero and capacity. Freeze the table across arms. Real memory, timing and batch observations are excluded from policy inputs.

## Proposed configuration and rule

Keep the existing fixed-noise path as the default. This sketch is separate from the runnable G3 configs. Missing bounds or budget fields block execution.

```yaml
adaptive_enabled: false
confidence_weight: 0.5
resource_weight: 0.5
sigma_min: null
sigma_max: null
epsilon_cap: null
delta: null
```

Require finite bounds with 0 < sigma_min < sigma_max. Use equal input weights to avoid fitting the rule to G3 outcomes. For a ten-round review, propose the fixed multiplier above as the floor and 1.25 times that value as the upper bound. The 25% range is an exploratory choice. Recalibrate if sampling or duration changes. The bounds still need review.

```text
if first round or previous released model unavailable:
    return sigma_max
if either signal is missing, stale, nonfinite or outside [0, 1]:
    return sigma_max
score = 0.5 * C + 0.5 * H
return clamp(sigma_min + score * (sigma_max - sigma_min), sigma_min, sigma_max)
```

Log the policy version, round, participant, public signal values, fallback reason and selected multiplier locally. Stop on missing accounting state, invalid configuration or a failed budget check. A fallback can address missing telemetry only.

## Accounting review before implementation

### Proposed argument for the ten-round design

Condition on the same prior transcript in both neighboring datasets. A frozen public probe, public resource table and previously released DP model must determine the same multiplier given that transcript. For any such choice, the noisy clipped sum at a higher multiplier can be generated by taking the floor mechanism and adding independent Gaussian noise with variance equal to the difference of the two noise variances. This requires identical sampling, clipping, normalization and public step counts. It gives a uniform per-step RDP bound at each order, even when the selected multiplier depends on previous releases.

Apply [Mironov, Proposition 1](https://arxiv.org/pdf/1702.07476) successively at a common order for all 80 steps and convert the **cumulative** curve at the declared δ. This reasoning requires a conditional bound for every permitted history. It would fail if a raw local signal chose the scale or changed the sampling rate. Review the partition and adjacency assumptions, visibility of the transcript, random generators, failure behavior and excluded side channels before approving this argument for an implementation.

The adaptive setting can only add noise relative to the fixed floor. Matching the ceiling allows a utility comparison but cannot demonstrate that the two arms used equal privacy expenditure. Include a constant higher-noise control if the aim is to isolate the effect of timing. The pilot has no adaptive measurements.

### Review checklist

1. Propose the G3 record-level add/remove unit within a participant, public weights, fixed Poisson rate, clipping and step counts. Review the release history, including how earlier model outputs affect later choices. Any private signal would require a separately accounted mechanism and a new review.
2. Predeclare a per-participant ε ceiling, δ, maximum rounds and steps, and the scope of all releases. Assess the worst permitted schedule at the lower noise bound for every step, including empty draws. Require a reviewed composition argument valid for adaptive choices before relying on this ceiling. Reject a plan that exceeds the target. Do not infer an adaptive guarantee from the observed path alone.
3. Maintain one cumulative RDP accountant per participant within a trial. Record actual (multiplier, sampling probability, steps) segments and replay every prefix. Keep the fixed trainer's single-schedule check intact. A new trainer and reporter must verify variable histories independently of the fixed path. Report realized estimates as diagnostics alongside the reviewed bound. Do not sum or average participant ε values into a system claim.
4. Account separately for repeated releases on overlapping records before sharing any results beyond the study. Retain the [G3 limitations](g3-review.md#approved-assumptions-and-limits).

## Validation and gate evidence

### Review findings · 2026-12-25

- Keep ε = 2, 4, 8 at δ = 10⁻⁵ as separate comparison ceilings. The
  [plain diagnostics](learning-controls.md) cannot establish a DP schedule.
  Changing cohort size changes the Poisson rate and local step count. Sequential
  fresh chunks also change the sampling design. Do not reuse the 80-step table.
- **Probe blocked.** The current provider has training, validation and test data.
  None is an approved public probe. Public availability of CIFAR-10 does not
  establish independence from the protected split. The demo gallery uses
  validation images. Exclude it. Require owner approval of source, licence,
  acquisition date, sample manifest and digest, transforms, exact and near
  duplicate checks against all splits, and evaluation mode. Freeze before any
  comparison. Use generated inputs only to test plumbing. They cannot establish
  confidence calibration on real images.
- **Fixed path.** The capped runner preflights the full horizon. The simulator now
  checks actual loader rate, steps and accumulated accountant history before
  another round and blocks overruns or incomplete draws. A missing accountant
  paired with intact step counts fails closed. This in-memory check cannot
  detect a reset of both. The uncapped pilot has no target enforcement.
  Historical resumes rerun partial trials. That behavior preserves artifacts
  but cannot erase previous releases. No combined budget is enforced.
- **Adaptive path remains disabled.** Prefer the full-horizon floor proof for
  a first review. A realized-path minimum over orders is insufficient for
  adaptive stopping. [Feldman and Zrnic, Theorem 3.1](https://arxiv.org/pdf/2008.11193#page=7)
  require a cumulative bound across possible histories at the chosen order.
  A future filter must enforce the bound *before* access, count empty draws,
  reserve future work and use durable per-participant state with unique trial
  and step identifiers. Fail on missing or rolled-back state. Treat an uncertain
  release as spent. Never refund failed uploads or silently restart a trial.
  Review all overlapping records and releases separately before any joint claim.
- **Comparison design.** A floor-only policy always adds at least fixed noise.
  Include a constant higher-noise arm and a public schedule independent of
  confidence to distinguish timing from magnitude. Predeclare a direction and
  falsification criterion. No automatic inference that high confidence means
  correct learning. Validate the fixed DP control first. No gate change.

### Candidate fixed calibration for review

Data-free Opacus 1.6.0 RDP replay on CPU for two fixed cohorts of 2,048 each,
batch 64, one epoch for ten rounds, Poisson q = 1/32, 320 steps per participant,
flat clipping 1 and δ = 0.00001. Binary search integer thousandths 1–6,000
with [expected_epsilon](../src/fedshield/results.py). No training authorization
or guarantee follows from these estimates. Retain the historical table above.

| ε ceiling | Candidate multiplier | Estimated ε | ε one grid step lower |
| ---: | ---: | ---: | ---: |
| 2 | 1.485 | 1.999093 | 2.001159 |
| 4 | 1.011 | 3.993967 | 4.002323 |
| 8 | 0.751 | 7.982095 | 8.008498 |

### Accounting review for 320 steps · 2026-12-26

The [cohort test](../tests/test_cohort.py) replayed the floor at orders 9.3,
5 and 3 for caps 2, 4 and 8 respectively. These orders were selected from
the data-free full horizon. Keep one order per cap across all histories.
For a candidate round reserve its 32 steps plus 32 steps at the floor for
every remaining round, in RDP units. Add previous expenditure at that same
order and convert once at δ = 10⁻⁵. Never sum converted per-round ε values.
The CPU test checked every round prefix of all-floor and two alternating
floor / 1.25× floor sequences at each cap. The single-order warning is
expected. These 90 arithmetic checks use the same Opacus analysis code.

[Mironov, Proposition 1](https://arxiv.org/pdf/1702.07476#page=4) supports
composition given a uniform conditional bound. [Feldman and Zrnic, Theorem
3.1](https://arxiv.org/pdf/2008.11193#page=7) requires the cumulative bound
to hold almost surely. The numerical checks cannot establish those premises.
In particular, clipping, normalization, fixed public participation and sampling
must survive conditioning. Treat intermediate noisy sums as the accounting
transcript even if only final updates are transmitted. Changing the scale
after seeing a private loss, realized draw size or local memory reading
invalidates the proposed public-input argument. The recorded tensor peaks
can depend on random draw sizes. Keep them out of policy and review their
release separately from model outputs. No adaptive runner, durable accounting
or composition across runs is enabled.

### Confidence probe provenance · 2026-12-26

| Source reviewed | Disposition | Missing evidence |
| --- | --- | --- |
| [CINIC-10 dataset record](https://datashare.ed.ac.uk/items/cfb7f9fb-13e9-4129-b1de-bf667966137a) | Reject the combined population. It incorporates the 60,000 CIFAR-10 images. | Even an ImageNet-only subset needs origin, terms and duplicate checks. |
| [CIFAR-10.1 v6](https://github.com/modestyachts/CIFAR-10.1) | Hold. This is an external test set from Tiny Images. Its repository licence excludes the image and label data. | Check use rights, near duplicates and whether repurposing it compromises future evaluation. |
| Independently collected, permissioned images | Proposed alternative only | Owner-approved collection, reproducible sampling, coverage and rights. |

No images were acquired or scored. Before selection, register the source
revision, acquisition date, licence evidence, immutable sample IDs, byte
digests, exact transforms, exclusion sets and near-duplicate decision rule.
Have a custodian review overlap with all splits without tuning on test
labels. A private-data-dependent screen can change the probe and thus the
policy on neighboring datasets. Establish independence by construction or
review that selection and its disclosures separately. A hash alone proves
neither provenance nor independence.

Freeze inference in evaluation mode, bind the probe digest to the preceding
released model and round, and verify deterministic replay. Mean maximum
softmax needs no labels. Check calibration separately on approved labelled
data with fixed bins and reliability counts. Reject a timing benefit if
paired validation loss fails to improve at non-decreasing accuracy versus
both a constant higher-noise control and a prespecified signal-independent
schedule. Review this criterion and the proposed bounds before any adaptive
experiment. The export feasibility note and physical edge evidence remain open.

### Remaining evidence

- Unit-test first round, both endpoints, midpoint, invalid capacities, missing and nonfinite signals, stale data, reproducibility and the disabled flag. Test changing schedules over rounds, separate participant histories, over-budget rejection before training, and rejection of altered logs.
- Predeclare the fixed multiplier and adaptive bounds under the same reviewed ceiling. Match seeds, partitions, initialization, hardware, optimizer, clipping, sampling, steps and evaluation split. Use fresh independent DP draws. Include a plain control and rerun all controls if settings change. Keep the test split sealed during selection.
- Report per-seed validation accuracy and loss, paired differences, per-round multipliers, steps, accounting, runtime and peak memory. Distinguish equal ceilings from equal realized expenditure. Record edge measurements and the optional export feasibility decision before the Week 8 review.
