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

Module 1 (Weeks 1-2, Foundation) documentation and scaffolding are in place. The user-confirmed threat-model baseline, CIFAR-10 selection, and manual review rule are recorded; G1 is **on hold** pending team/mentor sign-off, dataset terms review, model/partition pilot, target environment clean-install/CKKS smoke evidence, and board review.

## Repository map

- `src/fedshield/`: application code
- `tests/`: automated tests
- `configs/`: experiment configuration
- `docs/`: charter, architecture, decisions, environment, and evaluation criteria
- `experiments/raw/`: local experiment outputs; ignored by Git
- `experiments/figures/`: versioned generated figures
- `scripts/`: setup and smoke-test utilities

## Environment setup

The proposed runtime is Python 3.11 on Linux/WSL2, with dependencies pinned in `requirements.txt`. The current workstation does not yet have a WSL distribution or Docker CLI, so the clean environment setup has not been validated. Follow [docs/environment.md](docs/environment.md) before installing.

From a WSL2 Linux shell at the repository root, once Python 3.11 is installed:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python scripts/smoke_test.py
```

On Windows PowerShell with Python 3.11 installed, create the environment with `py -3.11 -m venv .venv` and activate it with `.\.venv\Scripts\Activate.ps1`.

The baseline configuration records CIFAR-10; model and client partition remain unset until the pilot decision. A configured run must not silently substitute defaults.

## Security and data handling

Never commit local datasets, checkpoints, logs, `.env` files, or secret keys. Do not log raw examples, plaintext client updates, or key material. The threat model and its current open decisions are recorded in [docs/threat-model.md](docs/threat-model.md).

## Module 1 checklist

Use [docs/g1-review.md](docs/g1-review.md) to track evidence and gate status. A G1 pass requires team/mentor review; documentation alone is not a pass.
