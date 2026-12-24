# Development environment

## Target

- Python 3.11 on Linux in a container (Docker Desktop integrated with the Kali WSL2 distro on the primary Windows workstation).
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
| WSL distro | Kali Linux Rolling 2026.4, Python 3.14.10, pip 26.3 |
| WSL Docker CLI | Docker Desktop CLI is integrated with Kali and reaches the Engine |
| Docker Desktop | Client/Engine 29.10.2; Compose v5.8.1; Windows engine responds when Docker Desktop is running |
| Python 3.11 | Available through the `python:3.11-slim` Docker image |

The initial hardware inventory was collected on 2026-12-19. The checks below apply to the owner’s workstation.

The user installed Docker Desktop and Kali Linux from the Microsoft Store and confirmed Docker Desktop WSL integration is fixed. Docker Engine 29.10.2 is reachable from both Windows and Kali. Kali's system Python is 3.14.10; use the tested Python 3.11 container for FedShield dependencies rather than changing the distro's Python.

## Validated path and remaining setup

The selected current path is the reusable Python 3.11 CPU validation image in `Dockerfile`, built and run from Kali WSL. Its first build installed the pinned dependencies; a subsequent build showed the dependency-install layer as `CACHED`, and running the image executed tests and the CKKS smoke check without installing packages. See the exact versions/results in `docs/g1-review.md` and the commands in `README.md`.

Kali's Python is not the pinned application runtime. Docker Desktop integration for Kali is enabled and verified. Do not modify the Kali system Python or install OS packages solely to match the application runtime.

### GPU training on the owner’s workstation

The owner requested GPU training for future runs. On 2026-12-24, `nvidia-smi` saw the RTX 3050 Laptop GPU with 6 GiB both on Windows and inside Docker with `--gpus all`. The pinned `fedshield:dev` image returned `False` for `torch.cuda.is_available()` because it contains CPU-only PyTorch. Keep this image for tests and explicit CPU reproduction.

Before another training study, prepare a separate CUDA-enabled Python 3.11 image. Verify a CUDA tensor operation and a short Opacus step that fits GPU memory. Pass `--gpus all` to Docker and `--require-cuda` to `scripts/dp_comparison.py` to prevent CPU fallback. Record the GPU build and device. Start a fresh comparison for a new device. Keep CPU and GPU timings separate.

The Linux install uses the official PyTorch CPU wheel (`torch==2.16.0+cpu`) via the PyTorch CPU package index. The default PyPI build pulls CUDA runtime packages even when no GPU is exposed to the container; keep CUDA out of this CPU validation environment. GPU/CUDA experiments can use a separate reviewed environment later. Install the local project with `python -m pip install --no-deps -e .` after installing the dependencies, so `fedshield` imports from a clean checkout.

The WSL Kali distro is the active shell (Python 3.14.10 with pip 26.3); its Docker Desktop integration is enabled. The tested application runtime remains Python 3.11 CPU in a container. The reusable image reported CUDA unavailable, as expected for this CPU setup; GPU acceleration remains untested.

## Matched comparison

The [comparison](first-run.md#matched-privacy-comparison) runs sequentially in Python 3.11 CPU Docker. The runner saves PyTorch version, thread count, device and Git revision in `environment.json` and the experiment settings in `plan.yaml`. Each DP report also identifies the Opacus version. Use the same runtime and source revision to resume completed trials. A fresh set of noise draws means accuracy and runtime can change between repeats.

## Reproducibility rules

- Use the checked-in dependency pins; regenerate/update them only as a reviewed change.
- Record a run ID, source commit, config, random seed, dataset version/split, client partition, and runtime for experiments.
- Save metrics as machine-readable CSV/JSON, and derive charts from those saved results.
- Keep downloaded datasets, checkpoints, raw experiment outputs, logs, local `.env`, and keys out of Git.
