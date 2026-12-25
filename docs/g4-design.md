# G4 adaptive-noise proposal

**Design only, 2026-12-25.** G4 and AC-04 remain open. The [G3 decision](g3-review.md) covers completed fixed-noise trials. This proposal is a heuristic for a controlled experiment. It has no approved privacy budget or measured advantage.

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

Require finite bounds with 0 < sigma_min < sigma_max. Use equal input weights to avoid fitting the rule to G3 outcomes. Resolve the bounds and [O-004 targets](decisions.md#open-decisions) together before trials.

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

1. Propose the G3 record-level add/remove unit within a participant, public weights, fixed Poisson rate, clipping and step counts. Review the release history, including how earlier model outputs affect later choices. Any private signal would require a separately accounted mechanism and a new review.
2. Predeclare a per-participant ε ceiling, δ, maximum rounds and steps, and the scope of all releases. Assess the worst permitted schedule at the lower noise bound for every step, including empty draws. Require a reviewed composition argument valid for adaptive choices before relying on this ceiling. Reject a plan that exceeds the target. Do not infer an adaptive guarantee from the observed path alone.
3. Maintain one cumulative RDP accountant per participant within a trial. Record actual (multiplier, sampling probability, steps) segments and replay every prefix. Keep the fixed trainer's single-schedule check intact. A new trainer and reporter must verify variable histories independently of the fixed path. Report realized estimates as diagnostics alongside the reviewed bound. Do not sum or average participant ε values into a system claim.
4. Account separately for repeated releases on overlapping records before sharing any results beyond the study. Retain the [G3 limitations](g3-review.md#approved-assumptions-and-limits).

## Validation and gate evidence

- Unit-test first round, both endpoints, midpoint, invalid capacities, missing and nonfinite signals, stale data, reproducibility and the disabled flag. Test changing schedules over rounds, separate participant histories, over-budget rejection before training, and rejection of altered logs.
- Predeclare the fixed multiplier and adaptive bounds under the same reviewed ceiling. Match seeds, partitions, initialization, hardware, optimizer, clipping, sampling, steps and evaluation split. Use fresh independent DP draws. Include a plain control and rerun all controls if settings change. Keep the test split sealed during selection.
- Report per-seed validation accuracy and loss, paired differences, per-round multipliers, steps, accounting, runtime and peak memory. Distinguish equal ceilings from equal realized expenditure. Record edge measurements and the optional export feasibility decision before the Week 8 review.
