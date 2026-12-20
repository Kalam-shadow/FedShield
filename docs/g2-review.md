# G2 review: federated baseline

**Status: evidence collection in progress.**

## Completed evidence

- Pinned Flower 1.47.0 FedAvg primitives used for parameter exchange and sample-count weighting.
- MobileNetV2 fixed architecture and IID 2-client partition implemented.
- One-client local training and checkpoint round-trip tests pass.
- A 3-round CPU smoke run completed on official CIFAR-10 data:
  - 2 clients
  - 512 examples per client
  - 1 local epoch per round
  - seed 42
  - validation accuracy: 9.06%
  - test accuracy: 10.00%
- Saved raw records: `experiments/raw/partition_manifest.json`, round metrics and final checkpoint.

- Implementation commit: `554242300e15bf55ae0e265c6750e2fc5c625d91`.

The 10% test accuracy is a pipeline-smoke result for 1,024 examples and 3 rounds, not a representative trained baseline. G2 requires repeatability and the larger approved baseline, not this small smoke result.

## Remaining for G2

1. Commit and rerun with the final feature-branch commit hash in metrics.
2. Run the two-client baseline with the full or explicitly approved training sample budget.
3. Save final global checkpoint and fixed validation/test metrics.
4. Add aggregation dimensions, failed-client response and checkpoint reload coverage.
5. Record G2 decision by Abdul Kalam/mentor as pass, hold or exception.
