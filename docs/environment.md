# Development environment

## Target

- Python 3.11 on Linux (WSL2 for the primary Windows workstation).
- PyTorch, Flower, Opacus, TenSEAL/CKKS, FastAPI, and test tooling are pinned in `requirements.txt`.
- Docker Compose is the planned packaging route for the later integration milestone. The first demonstration is one machine; the next is two laptops on a trusted LAN.

Python 3.11 is selected as the initial target because the pinned TenSEAL release provides CPython 3.11 wheels for Windows and Linux. Do not substitute Python 3.14: the TenSEAL distribution inspected for this baseline does not provide a CPython 3.14 wheel.

## Observed primary workstation

| Item | Observed value |
|---|---|
| OS | Windows 11 |
| CPU | 16 logical processors |
| RAM | 13.8 GB |
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU, 6 GB; AMD Radeon integrated graphics also present |
| Installed Python | 3.14.2 only |
| WSL | WSL 2 is enabled, but no Linux distribution is installed |
| Docker CLI | Not found on PATH |

The hardware inventory was collected on 2026-12-19. GPU usability in WSL/container and available disk space are not yet verified. These facts describe the inspected workstation, not every team member's machine.

The user confirmed they will install Ubuntu 24.04 in WSL2 and Docker Desktop. Installation and integration are still pending; no system-level changes were made during this work.

## Setup blocker and next steps

The pinned environment has not been installed or run. Before claiming a clean setup:

1. Install a supported Linux distribution under WSL2 (for example, Ubuntu 24.04) and verify access to the project from the Linux filesystem.
2. Install Docker Desktop/Engine and Compose if the team will use the container route; verify Docker's WSL integration.
3. Install Python 3.11 in the selected runtime, create a virtual environment, install `requirements.txt`, and run `scripts/smoke_test.py`.
4. Record exact OS/runtime, package versions, CPU/GPU visibility, and smoke-test output. Do not store credentials or private keys in the record.
5. For GPU tests, separately confirm NVIDIA driver and CUDA visibility; CPU remains the fallback for the small pilot.

The direct dependency set resolves in a Python 3.11 Windows-wheel dry run. A complete Linux resolution/install has not been verified from this Windows host; pip's cross-platform dry run evaluates some platform markers against the host. This is not a Linux setup pass.

## Reproducibility rules

- Use the checked-in dependency pins; regenerate/update them only as a reviewed change.
- Record a run ID, source commit, config, random seed, dataset version/split, client partition, and runtime for experiments.
- Save metrics as machine-readable CSV/JSON, and derive charts from those saved results.
- Keep downloaded datasets, checkpoints, raw experiment outputs, logs, local `.env`, and keys out of Git.
