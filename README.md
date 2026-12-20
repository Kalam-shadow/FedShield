# FedShield

FedShield is a 16-week research prototype for federated learning with differential privacy (DP), CKKS homomorphic encryption (HE), and encrypted aggregation across software-based clients. Raw training examples stay on each client; the aggregator combines encrypted, privacy-protected updates.

The approved execution source is [References/FedShield_Approved_Project_Plan_v1_1.html](References/FedShield_Approved_Project_Plan_v1_1.html). See [memory.md](memory.md) for handoff context and current progress.

## Project goals

- Build a repeatable Flower/FedAvg baseline with at least two clients.
- Add Opacus DP and report the privacy accountant and its assumptions.
- Demonstrate TenSEAL/CKKS weighted aggregation and compare it to a plaintext reference.
- Keep the CKKS secret key outside the aggregator; only an authorized decryptor receives the aggregate.
- Evaluate a reproducible adaptive-noise heuristic against fixed noise, without overstating its formal privacy guarantee.
- Measure privacy, utility, computation, communication, and resource overhead.
- Demonstrate a clean-start prototype, first on one machine and then with two laptops on a trusted LAN.

## Scope boundary

The prototype includes software-based clients, the FL/DP/HE pipeline, encrypted aggregation, and a staged LAN-client demonstration. It is not a production deployment and must not be exposed directly to the public internet. Physical mobile/embedded export remains a stretch item, not a committed deliverable. See [docs/decisions.md](docs/decisions.md) for confirmed and pending choices.

## Current status

Module 1 (Weeks 1-2, Foundation) documentation, scaffolding, and Python 3.11 CPU runtime validation are in place. The user-confirmed threat-model baseline, CIFAR-10 selection, and manual review rule are recorded; G1 is **on hold** pending team/mentor sign-off, dataset terms review, model/partition pilot, and board review.

## Repository map

- `src/fedshield/`: application code
- `tests/`: automated tests
- `configs/`: experiment configuration
- `docs/`: charter, architecture, decisions, environment, and evaluation criteria
- `experiments/raw/`: local experiment outputs; ignored by Git
- `experiments/figures/`: versioned generated figures
- `scripts/`: setup and smoke-test utilities

## Environment setup

The runtime is Python 3.11 with dependencies pinned in `requirements.txt`. Docker Desktop/Compose is installed and responding from Windows. A clean Python 3.11 CPU container successfully installed the dependencies, passed all 10 tests, and passed the CKKS arithmetic smoke test. Kali Linux is installed under WSL2, but Docker integration is not enabled there and Kali currently has Python 3.14 without pip. See [docs/environment.md](docs/environment.md) for details.

To validate dependencies in the Python 3.11 container from Windows PowerShell at the repository root:

```powershell
docker run --rm -v "${PWD}:/workspace" -w /workspace python:3.11-slim `
  sh -lc "python -m pip install --no-cache-dir -r requirements.txt && python -m pip install --no-deps -e . && python -m pytest -q && python scripts/smoke_test.py"
```

Use an explicit `python:3.11-slim` image tag for repeatable runtime validation. For persistent development, enable Docker Desktop's WSL integration or use a local Python 3.11 virtual environment inside the chosen Linux distro.

The baseline configuration records CIFAR-10; model and client partition remain unset until the pilot decision. A configured run must not silently substitute defaults.

## Security and data handling

Never commit local datasets, checkpoints, logs, `.env` files, or secret keys. Do not log raw examples, plaintext client updates, or key material. The threat model and its current open decisions are recorded in [docs/threat-model.md](docs/threat-model.md).

## Module 1 checklist

Use [docs/g1-review.md](docs/g1-review.md) to track evidence and gate status. A G1 pass requires team/mentor review; documentation alone is not a pass.
The ordered runtime-validation and next-stage actions are in [docs/next-stage-plan.md](docs/next-stage-plan.md).
