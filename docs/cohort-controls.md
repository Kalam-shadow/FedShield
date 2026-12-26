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
