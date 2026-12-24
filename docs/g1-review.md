# G1 review: requirements baseline

**Status: PASS WITH RECORDED EXCEPTION.** Abdul Kalam reviewed and approved the G1 evidence on 2026-12-20.

## Required evidence

This record covers the original G1 approval. The later [G3 comparison](g3-review.md) uses that dataset and model with smaller training subsets. Its results and tests are recorded separately.

| G1 item | Status | Evidence / blocker |
|---|---|---|
| Project charter, bounded scope, acceptance criteria, glossary | Complete | `README.md`, `docs/acceptance-criteria.md`, and `docs/glossary.md`; approved by Abdul Kalam. |
| Threat model and privacy limitations | Complete | `docs/threat-model.md`; approved by Abdul Kalam. Honest-but-curious aggregator and passive network observer are in scope; malicious clients and collusion are excluded. |
| Dataset and model decision | Complete | Official CIFAR-10 archive verified; MobileNetV2 selected after the ResNet-18/MobileNetV2 pilot; IID 2-client partition fixed. |
| Initial architecture and key custody | Complete | `docs/architecture.md`; Abdul Kalam approved the separate authorized decryptor outside the aggregator. |
| Environment and dependency setup | Python 3.11 CPU container verified from Kali WSL | Docker Engine 29.10.2/Compose 5.8.1; Python 3.11.18; pinned dependencies installed; editable package install passed; 10 tests and CKKS smoke passed. The reusable Dockerfile's dependency layer was cached on a subsequent build, and the container run performed no installs. See `docs/environment.md`. |
| Repository structure and Git hygiene | Complete | Source/config/test/docs/experiment structure, ignore rules, and manual PR/mentor-review rule are present. |
| Governance and named approvals | Complete with one exception | Abdul Kalam is recorded as project lead, approver and weekly decision owner. Project-board administration could not be verified because the CLI token lacks `read:project`; the documented manual issue/PR process is accepted for the solo-work control. |

## Gate decision record

- Decision: **PASS WITH RECORDED EXCEPTION**
- Reviewer/approver: **Abdul Kalam**
- Date: **2026-12-20**
- Exceptions: Project-board visibility could not be confirmed with the current GitHub CLI scope. The recorded manual branch/PR review process is accepted for this solo-work project.
- Actions to unblock: None for G1 code/evidence; later project-board administration may be completed with a project-scoped token.

## Validation evidence collected

- Ten focused configuration tests passed in an isolated Python 3.14 environment using pytest and PyYAML. This validates config parsing/guards only; it is not the selected Python 3.11 runtime.
- Python source compilation and whitespace checks passed.
- The pinned dependencies resolved in a Python 3.11 Windows-wheel dry run.
- A disposable `python:3.11-slim` container installed all pinned CPU dependencies from `requirements.txt`.
- `python -m pip install --no-deps -e .` installed the local FedShield package successfully.
- `python -m pytest -q`: **12 passed**.
- `python scripts/smoke_test.py`: Python 3.11.18; torch 2.16.0+cpu; Flower 1.47.0; Opacus 1.6.0; TenSEAL 0.3.18; FastAPI 0.138.0; Uvicorn 0.49.0; NumPy 1.26.4; PyYAML 6.0.5. CKKS context and encrypted addition/decryption passed; CUDA unavailable as expected in the CPU container.
- Built and ran `fedshield:dev` from Kali WSL using the checked-in `Dockerfile`; all 10 tests and the CKKS smoke check passed. A subsequent build reused the dependency install layer (`CACHED`), confirming code/config changes do not trigger another dependency download.
- Official CIFAR-10 Python archive downloaded on 2026-12-20; verified MD5 `c58f30108f718f92721af3b95e74349a`; archive and extracted files remain under ignored `data/`.
- MobileNetV2 model pilot used official CIFAR-10 `data_batch_1`: 2,236,682 parameters, 8.53 MiB, 0.0282 s mean batch-8 forward pass. Opacus validation passed after BatchNorm-to-GroupNorm replacement. MobileNetV2 is the G1 primary model; ResNet-18 remains a documented fallback.
