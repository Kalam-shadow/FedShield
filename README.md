# FedShield

FedShield asks how much accuracy, time and bandwidth it costs to protect model updates during collaborative training. This 16-week research prototype currently runs **two simulated clients on one computer**. Both use the same Python process and access different portions of CIFAR-10.

**Project status** — [G1](docs/g1-review.md) and [G2](docs/g2-review.md) passed with recorded exceptions. On 2026-12-25 the project owner approved [G3 and AC-03 with limitations](docs/g3-review.md) for this academic prototype. Work now covers [GPU validation](docs/environment.md#gpu-training-on-the-owners-workstation), [plain baseline stability and G4 adaptive-noise design](docs/next-stage-plan.md). CKKS addition remains separate from plaintext training. Encrypted aggregation and the two-laptop demo are planned.

## Start here

- **Testing independent processes?** See [architecture progress](docs/architecture-progress.md)
  and the [loopback and Docker Compose check](docs/processes.md). The fixture uses
  synthetic vectors and no training data.

- **Reviewing privacy results?** See the [accounting assumptions](docs/g3-review.md#accounting-boundary) and [run or resume the comparison](docs/first-run.md#matched-privacy-comparison).

- **Developing the simulation?** Try the [three-client configuration](docs/first-run.md#run-the-configurable-simulation) and see the [current architecture](docs/architecture.md). Dashboard presets still use two clients.

- **Presenting soon?** Follow the [five-minute rehearsal and viva guide](docs/review-1-rehearsal.md).
- **Learning the code?** Follow [one image through training](docs/first-run.md) and try a small experiment.
- **Planning the next phase?** Read the [next steps](docs/next-stage-plan.md), [threat model](docs/threat-model.md) and [approved plan](References/FedShield_Approved_Project_Plan_v1_1.html).

## Local experiment dashboard

From the repository root, run `python scripts/dashboard.py` with Python 3.11+ on the host. Open [FedShield Lab](http://127.0.0.1:8765/) on the same computer. Stop the foreground server with Ctrl+C. Closing the tab leaves the worker running. Use a trusted checkout and keep the server on loopback.

Open http://localhost:8765/#predictions locally. For a private SSH forward, start the dashboard with `python scripts/dashboard.py --forward-origin http://localhost:9000`. On your computer run `ssh -N -L localhost:9000:127.0.0.1:8765 user@dashboard-host` with your SSH login, then open http://localhost:9000/#predictions. Forwarding to a non-loopback browser origin requires HTTPS. For a private HTTPS tunnel that preserves Host, pass its exact browser origin. Keep forwarding private because users can launch jobs and read run history.

The recorded G2 reference works without Docker. For live runs, start Docker Desktop and prepare the `fedshield:dev` image and CIFAR-10 using the [first-run guide](docs/first-run.md). Run one job at a time.

| Action | What runs |
| --- | --- |
| Quick demo | One round with 128 images per client |
| Three-round trial | Three rounds with 512 images per client |
| Presentation demo / Extended demo | 10 or 50 rounds with the same 512 images per client each round |
| Full baseline | One round with 22,500 images per client |
| Run tests | CPU pytest suite without the pytest cache |
| Check CKKS | Separate encrypted addition smoke check |

Training uses two simulated clients, one epoch per round and plain FedAvg. Select a history entry for the accuracy chart, client losses and times, or diagnostic output. Export JSON downloads the selected result. The G2 reference is a fixed summary from the [review](docs/g2-review.md). Compare like settings and use validation for tuning.

Open **Predictions** on a completed training run. Pick one of ten real validation images to compare the final label and model score from each client and the combined model. The validation accuracy column summarizes all 5,000 validation images. Older runs retain their original metrics. Thumbnails stay in local dashboard storage and JSON exports contain only local image paths.

The host uses the Python standard library. Jobs use network-disabled Python 3.11 CPU containers with a read-only checkout and temporary outputs. Dashboard summaries and check output persist in ignored `experiments/raw/dashboard/`. Keep exports private. The recorded Git revision identifies HEAD and excludes uncommitted edits. Wait for jobs to finish before switching branches.

## Run the live demo

Open Docker Desktop and PowerShell in the repository root. With the image and CIFAR-10 already installed, run

```powershell
.\scripts\review-demo.ps1
```

The script uses 128 images per client, evaluates the combined model and runs a separate encrypted addition check. It keeps the repository read-only and discards temporary results. For a longer presentation, run `.\scripts\review-demo.ps1 -Rounds 10`. Choose any count from 1 to 50. Each round prints validation accuracy after evaluating the combined model. On a fresh checkout, complete [setup](docs/first-run.md) first.

## What did we measure?

The [recorded G2 run](docs/g2-review.md) used MobileNetV2, seed 42 and one CPU round. Each client trained on 22,500 images.

| Evaluation set | Images | Accuracy |
| --- | ---: | ---: |
| Validation | 5,000 | 14.22% |
| Test | 10,000 | 13.22% |

The G2 model classified 1,322 test images correctly. Uniform guessing across ten classes averages 10%.

### Matched validation results

The [G3 follow-up](docs/g3-review.md#matched-comparison) used 512 training images per client and ten rounds. Each row averages the same three seeds. This experiment skipped test evaluation.

| Training | Validation accuracy | Validation loss | Per-client ε at δ = 10⁻⁵ |
| --- | ---: | ---: | ---: |
| Plain | 13.91% | 2.4940 | N/A |
| Noise 1.0 | 9.79% | 2.3386 | 8.8950 |
| Noise 1.5 | 9.70% | 2.3418 | 4.4675 |

Both DP settings stayed near chance accuracy. Each estimate covers one training record within one participant over one trial. There is no client-level, end-to-end or combined cross-experiment guarantee. Updates remain plaintext and Opacus secure mode was off. The owner accepted the G3 assumptions and selected [provisional G4 ceilings](docs/decisions.md) for research. Final targets remain open.

### GPU follow-up

On the [RTX 3050](docs/environment.md#gpu-training-on-the-owners-workstation), the plain control reached 16.20% mean validation accuracy after ten rounds at 0.003. Extending to [30 rounds](docs/next-stage-plan.md#duration-results) raised accuracy to 20.51% but increased validation loss. The [fixed GPU controls](docs/g4-design.md#gpu-validation-results) at provisional ε ceilings 2, 4 and 8 stayed near 10% at ten rounds. Accuracy is insufficient for practical use. Adaptive training awaits review.

[Plain GPU controls](docs/learning-controls.md) compared centralized, single-client and federated training. Increasing the fixed cohort from 512 to 2,048 images per client also quadrupled local steps. Replication across seeds 45–47 improved validation accuracy from 16.68% to 25.81% and reduced loss. The [matched fixed controls](docs/cohort-controls.md) reproduced the plain validation curves. Private accuracy averaged 10.05%–10.33% across the three ceilings. G4 remains open.

## Working agreements

Use a feature branch and pull request for changes. The G3 follow-up and G4 design target `dev` under the owner’s branch exception. Start with [AGENTS.md](AGENTS.md), [project memory](memory.md) and the [branch workflow](docs/governance.md).

Keep the prototype off the public internet. Use a trusted LAN for the future two-laptop demo. Keep datasets, checkpoints, logs, raw examples, plaintext updates and secret keys out of Git. See [decisions](docs/decisions.md) and [environment](docs/environment.md).

## Optional distributed check

The [managed Flower study](docs/grid.md) compares a two-node Grid runtime with simulation on one workstation. It keeps the existing process commands and dashboard available. See the [Agent proposal](docs/adr-001-local-agent.md) for future client controls.

## Repository map

See the [module map and dependency rules](docs/modular-architecture.md) for
the current implementation, compatibility paths and regression checks.

- `src/fedshield/`: application code
- `tests/`: automated tests
- `configs/`: experiment configuration
- `docs/`: charter, architecture, decisions, environment, and evaluation criteria
- `experiments/raw/`: local experiment outputs; ignored by Git
- `experiments/figures/`: versioned generated figures
- `scripts/`: setup and smoke-test utilities

## Functionality map

| What happens | What to point out during the demo | Where it happens |
| --- | --- | --- |
| Divide the images | Two simulated clients each get their own training indices. Each round revisits the same local images. | [Data and partitioning](src/fedshield/extensions/datasets/partition.py) |
| Train locally | Both clients start with the same MobileNetV2 weights. Each trains for one epoch and reports its example count, loss and duration. | [Model](src/fedshield/extensions/models/mobilenet.py) and [local training](src/fedshield/extensions/training/pytorch.py) |
| Combine the models | Flower weights each model by its client's example count. The result starts the next round. | [Round coordinator](src/fedshield/core/coordinator.py) and [Flower strategy](src/fedshield/extensions/aggregation/fedavg.py) |
| Evaluate the result | The terminal prints validation accuracy after each round. The dashboard charts the completed run. | [Experiment loop](src/fedshield/entrypoints/simulation.py) and [dashboard](scripts/dashboard.py) |
| Compare privacy settings | Match each seed to its plain control and check every DP client's accounting before plotting the results. | [Runner](scripts/dp_comparison.py) and [report](scripts/dp_report.py) |
| Check encrypted arithmetic separately | After training, the terminal checks an encrypted vector sum against its expected answer. Training uses plain FedAvg. | [CKKS check](scripts/smoke_test.py) |
