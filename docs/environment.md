# Development environment

## Target

- Python 3.11 on Linux in a container (Docker Desktop on the primary Windows workstation). WSL2 may host the repository later, but Docker WSL integration is not currently enabled.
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
| Windows Python | 3.14.2 |
| WSL distro | Kali Linux Rolling 2026.4, Python 3.14.10; pip is not installed |
| WSL Docker CLI | Docker Desktop CLI is visible, but WSL integration is not enabled and it cannot reach the engine |
| Docker Desktop | Client/Engine 29.10.2; Compose v5.8.1; Windows engine responds when Docker Desktop is running |
| Python 3.11 | Available through the `python:3.11-slim` Docker image |

The hardware inventory was collected on 2026-12-19. GPU usability in WSL/container and available disk space are not yet verified. These facts describe the inspected workstation, not every team member's machine.

The user installed Docker Desktop and Kali Linux from the Microsoft Store. The Docker Engine was started and verified from Windows. Kali is installed but is not Ubuntu 24.04; Docker Desktop WSL integration is not enabled for Kali. The user had previously selected Ubuntu 24.04 plus Docker Desktop, so using Kali as the primary development distro would be a change. Do not modify the Kali system Python or install OS packages without direction.

## Validated path and remaining setup

The selected current path is a Python 3.11 CPU container launched from Windows PowerShell and bind-mounting the checkout. The pinned dependencies and local package installed successfully; all focused tests and the CKKS smoke test passed. See the exact versions/results in `docs/g1-review.md` and the command in `README.md`.

The Kali WSL distro itself is not the pinned Python runtime. Docker Desktop integration is disabled for Kali; this does not block the tested Windows-launched container path. If interactive development from WSL is desired, enable Docker Desktop integration for Kali or install the previously selected Ubuntu 24.04 distro and configure integration there. Do not modify the Kali system Python or install OS packages without direction.

CUDA/GPU acceleration remains unverified. For the small CPU pilot, use the tested CPU environment; validate NVIDIA visibility separately before any GPU claim.

The Linux install uses the official PyTorch CPU wheel (`torch==2.16.0+cpu`) via the PyTorch CPU package index. The default PyPI build pulls CUDA runtime packages even when no GPU is exposed to the container; keep CUDA out of this CPU validation environment. GPU/CUDA experiments can use a separate reviewed environment later. Install the local project with `python -m pip install --no-deps -e .` after installing the dependencies, so `fedshield` imports from a clean checkout.

The WSL Kali distro remains a separate, unconfigured interactive environment (Python 3.14.10 and no pip; Docker Desktop integration disabled). The tested Docker path is invoked from Windows PowerShell and bind-mounts the checkout. CUDA/GPU acceleration was not tested; the CPU container correctly reported CUDA unavailable.

## Reproducibility rules

- Use the checked-in dependency pins; regenerate/update them only as a reviewed change.
- Record a run ID, source commit, config, random seed, dataset version/split, client partition, and runtime for experiments.
- Save metrics as machine-readable CSV/JSON, and derive charts from those saved results.
- Keep downloaded datasets, checkpoints, raw experiment outputs, logs, local `.env`, and keys out of Git.
