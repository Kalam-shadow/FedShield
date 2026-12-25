# Plain learning controls before G4

## Prospective protocol

Use the approved CIFAR-10 split, training partitioner, MobileNetV2 with GroupNorm,
[plain preprocessing and optimizer](../src/fedshield/training.py), RTX 3050 with CUDA
required and deterministic algorithms. For seeds 42, 43 and 44, start each arm from
the same initial model. Use ten blocks, batch 64, one pass per block, learning rate
0.003, momentum 0.9, weight decay 0.0001. No augmentation, privacy or test evaluation.
Evaluate all 5,000 validation examples in batches of 128 after each block. Use a
fresh output directory. Preserve incomplete attempts and all previous configurations.

Take the first 5,120 training indices on each IID client, in ten chunks of 512.
Repeated arms always use chunk zero. Fresh arms take successive chunks without
replacement. Shuffle within the block using the seed (+1 on client 1), resetting
the shuffle and training RNG each block as in the historical simulation.

| Arm in execution order | Examples per block | Optimizer state |
| --- | --- | --- |
| fed-repeat | Two parallel model copies, 512 each, equal FedAvg | Reset per client per block |
| fed-fresh | Same with fresh chunks | Reset as above |
| solo | Client 0 only, 512 repeated | Reset per block |
| pooled | One client on the repeated union of 1,024 | Reset per block |
| central | Same pooled batches | Carry momentum across blocks |
| central-fresh | Same with fresh pooled chunks | Carry momentum across blocks |

Report final accuracy and cross-entropy per seed and mean ± sample SD, with
paired changes. Compare fed-fresh to fed-repeat and central-fresh to central
for diversity, central to pooled for momentum, pooled to fed-repeat for serial
versus averaged updates. The latter also changes batch order and effective depth.
All but solo process 10,240 examples in 160 total SGD steps. Solo matches one
client's 80 steps and has no averaging. It cannot isolate client count alone.

Require exact reproduction of historical plain validation curves before interpreting
the repeated control. Recommend further study of fresh federated data only if it
improves mean final accuracy and loss against fed-repeat, improves accuracy in at
least two pairs and does not increase mean loss from block 1 to 10. Otherwise
retain the reference and diagnose the paired contrasts. This is exploratory.
Do not transfer a noise calibration to new sampling, choose a final G4 schedule
or infer a privacy benefit from these controls.

## Larger fixed cohorts · prospective follow-up

After seeing the first two seeds of the chunk experiment, test a separate
[plain size study](../configs/plain-size.yaml) with the historical simulator.
Reuse 2,048 examples per client across ten rounds. Keep the other settings of
fed-repeat, run both previously explored lower rates (0.003 and 0.001) in
rotating order, and compare against the same repeated 0.003 reference.
The larger cohort increases both diversity and local work (32 steps per client
per round). This experiment cannot attribute gains to one of these factors.

Recommend a candidate for replication if mean final loss falls, mean accuracy
rises, at least two seeds improve on both, and mean loss does not rise from
round 1 to 10. Prefer higher mean accuracy then lower loss. Otherwise keep the
small reference. Neither result selects the final G4 schedule. Recalibrate
before any DP experiment. Use fresh GPU mounts and
`python scripts/plain_stability.py --size --require-cuda`.

## Validation evidence · 2026-12-25

Use [fresh GPU mounts](next-stage-plan.md#reproduce-the-plain-comparison) per study.
Run `docker run @mounts python scripts/learning_controls.py --require-cuda` for the
first study. The protocol and run used `2d51784`. All 30 repeated validation
records matched the fixed GPU plain controls exactly. No test evaluation.
Each seed cell gives accuracy (%) / loss. Final columns show mean ± sample SD.

| Arm | 42 | 43 | 44 | Accuracy (%) | Loss |
| --- | --- | --- | --- | --- | --- |
| fed-repeat | 15.70 / 2.2527 | 13.44 / 2.2818 | 19.46 / 2.1732 | 16.20 ± 3.04 | 2.2359 ± 0.0562 |
| fed-fresh | 15.24 / 2.2754 | 12.50 / 2.2899 | 13.88 / 2.2351 | 13.87 ± 1.37 | 2.2668 ± 0.0284 |
| solo | 13.14 / 2.3330 | 15.72 / 2.3065 | 15.26 / 2.3687 | 14.71 ± 1.38 | 2.3361 ± 0.0312 |
| pooled | 18.24 / 2.3665 | 16.72 / 2.3218 | 16.74 / 2.3797 | 17.23 ± 0.87 | 2.3560 ± 0.0303 |
| central | 17.86 / 2.3607 | 19.24 / 2.3238 | 19.20 / 2.7039 | 18.77 ± 0.79 | 2.4628 ± 0.2096 |
| central-fresh | 16.04 / 2.2458 | 18.12 / 2.2037 | 16.58 / 2.1998 | 16.91 ± 1.08 | 2.2164 ± 0.0255 |

Fresh chunks lost **2.33 pp** and raised federated loss by 0.0309. Both metrics
worsened for every seed. Reject that change under the prospective rule.
Central fresh chunks lost 1.85 pp but reduced loss by 0.2464. The pooled reset
arm gained 1.03 pp over FedAvg but increased loss 0.1201. Carrying momentum
added 1.53 pp versus pooled and increased loss 0.1068, largely from seed 44.
Solo trailed fed-repeat by 1.49 pp with 0.1002 higher loss. Even serial centralized
training struggled. Averaging alone cannot explain this pattern. Plain controls
do not isolate DP sampling, clipping or noise effects.

### Fixed cohort results

At `f83db56`, both settings improved on both metrics in all three pairs.
Each used 320 local steps per client. No DP, test evaluation or timing comparison.

| Rate | 42 | 43 | 44 | Accuracy (%) | Loss | Mean loss drift |
| --- | --- | --- | --- | --- | --- | --- |
| 0.003 | 25.26 / 2.0111 | 26.32 / 1.9889 | 25.38 / 1.9986 | 25.65 ± 0.58 | 1.9995 ± 0.0111 | −0.3422 |
| 0.001 | 24.84 / 2.0157 | 24.80 / 2.0459 | 26.22 / 1.9947 | 25.29 ± 0.81 | 2.0187 ± 0.0258 | −0.2971 |

Select 0.003 for plain replication by the stated rule. The paired gain versus
fed-repeat is 9.45 ± 3.48 pp and loss change is −0.2364 ± 0.0594. At 0.001
the corresponding changes are +9.09 ± 2.30 pp and −0.2171 ± 0.0335.

### Replication protocol

Before further runs, freeze rate 0.003 and compare 512 and 2,048 fixed examples
per client on additional seeds 45–47. Reverse order on seed 46. Retain all other
size study settings and the same success rule on this new group separately.
Use fresh GPU mounts and `python scripts/replicate_size.py --require-cuda`.
This checks sensitivity to partition and initialization on the same validation
split. It is not independent test evidence.

### Replication results

At `f9565f4` both metrics improved in every pair. The larger cohort gained
9.13 ± 0.92 pp and reduced loss by 0.2554 ± 0.0446. Its mean loss drift was
−0.3591. It met the replication rule.

| Examples/client | 45 | 46 | 47 | Accuracy (%) | Loss |
| --- | --- | --- | --- | --- | --- |
| 512 | 17.04 / 2.2088 | 16.80 / 2.2062 | 16.20 / 2.2493 | 16.68 ± 0.43 | 2.2214 ± 0.0242 |
| 2,048 | 25.50 / 1.9506 | 25.54 / 1.9968 | 26.38 / 1.9508 | 25.81 ± 0.50 | 1.9660 ± 0.0266 |

Recommend the larger cohort as a **plain reference for review**. Accuracy
remains low. A separate, predeclared fixed DP comparison at the retained
ceilings would test whether the gain survives clipping, Poisson sampling and
noise. Review [calibration](g4-design.md#candidate-fixed-calibration-for-review)
and cumulative release scope first. G4 remains open.

### Recheck the summary

Mount the four original output subfolders read-only under
`/workspace/experiments/raw/` using their original names, `comparison` from
the fixed GPU study, `controls`, `size` and `replication`. Run
`python scripts/learning_report.py` in the CPU image. It checks the repeated
control against the saved validation records and reports paired statistics.
The size runner's built-in report uses its first learning rate as the reference
within the larger cohort. This cross-study summary uses fed-repeat instead.
