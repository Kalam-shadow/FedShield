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

Module 1 (Weeks 1-2, Foundation) is complete with G1 **PASS WITH RECORDED EXCEPTION** under Abdul Kalam's review. The threat-model baseline, official CIFAR-10 handling, MobileNetV2 pilot, two-client IID partition, and Docker environment evidence are recorded. The sole exception is project-board visibility because the current CLI token lacks `read:project`; the manual solo-work review rule remains accepted.

## Repository map

- `src/fedshield/`: application code
- `tests/`: automated tests
- `configs/`: experiment configuration
- `docs/`: charter, architecture, decisions, environment, and evaluation criteria
- `experiments/raw/`: local experiment outputs; ignored by Git
- `experiments/figures/`: versioned generated figures
- `scripts/`: setup and smoke-test utilities

## Environment setup

The runtime is Python 3.11 with dependencies pinned in `requirements.txt`. Docker Desktop is integrated with Kali Linux under WSL2. The Dockerfile builds a CPU validation image that runs the test suite and CKKS smoke test; it installs dependencies at build time, not container startup. Kali's system Python is 3.14; use the container runtime for FedShield. See [docs/environment.md](docs/environment.md) for details.

Build and run the Python 3.11 validation image from the Kali WSL shell at the repository root:

```bash
docker build -t fedshield:dev .
docker run --rm -v "$PWD:/workspace" fedshield:dev
```

The first build downloads the pinned dependencies. Later builds reuse Docker's dependency layer when `requirements.txt` is unchanged; the BuildKit pip cache can also reuse downloads when that layer must be rebuilt. The bind mount lets the image test the current checkout without rebuilding after source changes. `docker run` only executes tests and the smoke check and performs no dependency installation. Do not use `docker build --no-cache` unless intentionally invalidating the cache. Docker Desktop's WSL integration is enabled; local development can also use a Python 3.11 virtual environment.

The baseline configuration records CIFAR-10; model and client partition remain unset until the pilot decision. A configured run must not silently substitute defaults.

## Security and data handling

Never commit local datasets, checkpoints, logs, `.env` files, or secret keys. Do not log raw examples, plaintext client updates, or key material. The threat model and its current open decisions are recorded in [docs/threat-model.md](docs/threat-model.md).

## Module 1 checklist

Use [docs/g1-review.md](docs/g1-review.md) to track evidence and gate status. G1 has been recorded as PASS WITH RECORDED EXCEPTION with Abdul Kalam as approver.
The ordered runtime-validation and next-stage actions are in [docs/next-stage-plan.md](docs/next-stage-plan.md).
