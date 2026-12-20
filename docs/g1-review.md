# G1 review: requirements baseline

**Status: HOLD / not passed.** This is an evidence checklist, not an approval. A team/mentor review is required to record the final gate decision.

## Required evidence

| G1 item | Status | Evidence / blocker |
|---|---|---|
| Project charter, bounded scope, acceptance criteria, glossary | Drafted | `README.md`, `docs/acceptance-criteria.md`, and `docs/glossary.md`; team review remains required. |
| Threat model and privacy limitations | User-confirmed working baseline; team/mentor sign-off pending | `docs/threat-model.md`; honest-but-curious aggregator and passive network observer are in scope; malicious clients and collusion are excluded. |
| Dataset and model decision | Dataset selected; model/partition pending | User selected CIFAR-10; terms/source review, ResNet-18/MobileNetV2 pilot, and partition protocol remain. See `docs/dataset-model-decision.md`. |
| Initial architecture and key custody | Drafted | `docs/architecture.md`; user confirmed separate authorized decryptor, outside aggregator. |
| Environment and dependency setup | Python 3.11 CPU container verified from Kali WSL | Docker Engine 29.10.2/Compose 5.8.1; Python 3.11.18; pinned dependencies installed; editable package install passed; 10 tests and CKKS smoke passed. The reusable Dockerfile's dependency layer was cached on a subsequent build, and the container run performed no installs. See `docs/environment.md`. |
| Repository structure and Git hygiene | Implemented locally; manual governance documented | Source/config/test/docs/experiment structure, ignore rules, and manual PR/mentor-review rule are present. Project-board inspection lacks the current token's `read:project` scope; admin should confirm the board and labels. |
| Governance and named approvals | Open | Team must confirm owners, weekly cadence, and G1 approver. |

## Gate decision record

- Decision: **HOLD**
- Reviewer/approver: **TBD**
- Date: **TBD**
- Exceptions: **None approved**
- Actions to unblock: project owner/mentor confirms permitted CIFAR-10 academic use; team/mentor signs off the threat assumptions; run the two-model pilot and select the primary model/partition; admin confirms board status; approver reviews evidence.

## Validation evidence collected

- Ten focused configuration tests passed in an isolated Python 3.14 environment using pytest and PyYAML. This validates config parsing/guards only; it is not the selected Python 3.11 runtime.
- Python source compilation and whitespace checks passed.
- The pinned dependencies resolved in a Python 3.11 Windows-wheel dry run.
- A disposable `python:3.11-slim` container installed all pinned CPU dependencies from `requirements.txt`.
- `python -m pip install --no-deps -e .` installed the local FedShield package successfully.
- `python -m pytest -q`: **10 passed**.
- `python scripts/smoke_test.py`: Python 3.11.18; torch 2.16.0+cpu; Flower 1.47.0; Opacus 1.6.0; TenSEAL 0.3.18; FastAPI 0.138.0; Uvicorn 0.49.0; NumPy 1.26.4; PyYAML 6.0.5. CKKS context and encrypted addition/decryption passed; CUDA unavailable as expected in the CPU container.
- Built and ran `fedshield:dev` from Kali WSL using the checked-in `Dockerfile`; all 10 tests and the CKKS smoke check passed. A subsequent build reused the dependency install layer (`CACHED`), confirming code/config changes do not trigger another dependency download.
