# FedShield

FedShield asks how much accuracy, time and bandwidth it costs to protect model updates during collaborative training. This 16-week research prototype currently runs **two simulated clients on one computer**. Both use the same Python process and access different portions of CIFAR-10.

**Review I status** — [G1](docs/g1-review.md) and [G2](docs/g2-review.md) passed with recorded exceptions. The baseline uses plain Flower FedAvg. A separate CKKS test adds encrypted numbers. Differential privacy (DP), adaptive noise, encrypted model aggregation and the two-laptop demo are planned.

## Start here

- **Presenting soon?** Follow the [five-minute rehearsal and viva guide](docs/review-1-rehearsal.md).
- **Learning the code?** Follow [one image through training](docs/first-run.md) and try a small experiment.
- **Planning the next phase?** Read the [next steps](docs/next-stage-plan.md), [threat model](docs/threat-model.md) and [approved plan](References/FedShield_Approved_Project_Plan_v1_1.html).

## Run the live demo

Open Docker Desktop and PowerShell in the repository root. With the image and CIFAR-10 already installed, run

```powershell
.\scripts\review-demo.ps1
```

The script uses 128 images per client, evaluates the combined model and runs a separate encrypted addition check. It keeps the repository read-only and discards temporary results. On a fresh checkout, complete [setup](docs/first-run.md) first.

## What did we measure?

The [recorded G2 run](docs/g2-review.md) used MobileNetV2, seed 42 and one CPU round. Each client trained on 22,500 images.

| Evaluation set | Images | Accuracy |
| --- | ---: | ---: |
| Validation | 5,000 | 14.22% |
| Test | 10,000 | 13.22% |

The model classified 1,322 test images correctly. Uniform guessing across ten classes averages 10%. Accuracy is still low. This run shows the clients can train and combine models. We need more rounds and repeated runs to judge performance. We have yet to measure the effect of privacy protections.

## Working agreements

Use a feature branch and pull request for changes. Start with [AGENTS.md](AGENTS.md), [project memory](memory.md) and the [branch workflow](docs/governance.md).

Keep the prototype off the public internet. Use a trusted LAN for the future two-laptop demo. Keep datasets, checkpoints, logs, raw examples, plaintext updates and secret keys out of Git. See [decisions](docs/decisions.md) and [environment](docs/environment.md).

## Repository map

- `src/fedshield/`: application code
- `tests/`: automated tests
- `configs/`: experiment configuration
- `docs/`: charter, architecture, decisions, environment, and evaluation criteria
- `experiments/raw/`: local experiment outputs; ignored by Git
- `experiments/figures/`: versioned generated figures
- `scripts/`: setup and smoke-test utilities
