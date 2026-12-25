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
