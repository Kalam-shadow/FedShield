# G2 review: federated baseline

**Status: PASS WITH RECORDED EXCEPTION.**

## Completed evidence

The one-round full-partition run below remains the G2 reference. The [G3 comparison](g3-review.md) has a separate plain control for every seed because its sample count and round schedule differ.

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
- Full IID partition run: 22,500 examples per client, 1 FedAvg round, seed 42.
- Validation accuracy: 14.22%; test accuracy: 13.22%.
- Saved raw records: `experiments/raw/partition_manifest.json`, round metrics and `experiments/raw/mobilenetv2-fedavg-final.pt`.
- Implementation commit: `100443f6b2e696d7be7e3700fadb493b2fd22f32`.

The 10% test accuracy is a pipeline-smoke result for 1,024 examples and 3 rounds. It is not a representative trained baseline. The full-partition 1-round result is 13.22% test accuracy and is also an untuned baseline.

## Gate decision

- Decision: **PASS WITH RECORDED EXCEPTION**
- Reviewer/approver: **Abdul Kalam**
- Date: **2026-12-20**
- Exception: CPU smoke/full-partition runs are not a multi-round tuned benchmark.
- Evidence: two-client Flower/FedAvg round, sample-count-weighted aggregation, global checkpoint, fixed validation/test evaluation and raw metrics.
