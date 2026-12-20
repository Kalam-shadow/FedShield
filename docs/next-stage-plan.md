# Next stage: runtime validation and G1 closeout

This plan follows the approved Module 1 / G1 criteria. It separates tasks executable now from approvals or evidence that must come from the project owner/mentor.

## Stage A — Python 3.11 runtime validation

| Step | Action | Status | Exit evidence |
|---|---|---|---|
| A1 | Verify Docker Desktop engine and Compose from Windows. | Done | Docker Engine 29.10.2 and Compose 5.8.1 respond. |
| A2 | Confirm WSL distro and integration. | Done | Kali Linux Rolling 2026.4 has Python 3.14.10/pip 26.3; Docker CLI reaches Docker Engine 29.10.2 through WSL integration. |
| A3 | Resolve a Python 3.11 container dependency set without downloading a CUDA runtime. | Done | Pip dry-run resolves all pinned packages and selects `torch==2.16.0+cpu` from the official CPU index. |
| A4 | Install dependencies and the local package in a disposable Python 3.11 container. | Done | All pinned dependencies installed; editable install of FedShield succeeded. |
| A5 | Run tests and the CKKS create/encrypt/add/decrypt smoke test. | Done | 10 tests passed; TenSEAL CKKS context/add/decrypt passed; CUDA unavailable in this CPU container as expected. |
| A6 | Record outcome and choose the persistent dev path. | Done | The `Dockerfile` builds a reusable Python 3.11 CPU validation image. The test/CKKS run passed from Kali WSL; a subsequent build reused the cached dependency layer, and `docker run` performs no dependency install. |

The attempted default PyPI install selected a CUDA-enabled PyTorch stack and began downloading a 547 MB torch wheel plus CUDA dependencies. That run was stopped before test execution. It must not be reported as a successful install. The official CPU-only PyTorch build installed successfully; editable package installation succeeded; all 10 tests passed; and the CKKS encrypted-add/decrypt check passed. The first smoke attempt found a missing local package install, which was fixed by adding package metadata in `pyproject.toml`.

## Stage B — Remaining G1 decisions and approvals

| Step | Action | Owner | Exit evidence |
|---|---|---|---|
| B1 | Verify CIFAR-10 source terms and citation requirements before downloading. | Project owner | Official source's citation request is recorded. No explicit license/redistribution grant was found on the reviewed page; project owner/mentor confirmation of intended academic use is pending. Keep data uncommitted. |
| B2 | Sign off the initial threat model: honest-but-curious aggregator and passive network observer in scope; malicious clients and collusion excluded. | Team/mentor | User decision recorded; named team/mentor reviewer and date pending in `docs/g1-review.md`. |
| B3 | Confirm governance/board status and that manual review is the accepted solo-work control. | Repository admin/project owner | Manual branch/review process agreed. Project-board existence/status and labels still unverified due token scope. |
| B4 | Agree model pilot controls and the client partition/split protocol. | Project owner/mentor | Pending. Model comparison and IID/non-IID split protocol need approval before training. |
| B5 | Complete model pilot and select model/partition. | Implementation | Repeatable evidence, model choice, and updated baseline config. |
| B6 | Record G1 pass/hold/exception. | Mentor/team | Named approver/date; no automatic pass from code completion. |

Do not silently treat proposed owners, model choices, threat assumptions, or legal terms as approved.

## Stage C — Week 3 after G1

1. Implement the CIFAR-10 loader with explicit train/validation/test separation and input checks.
2. Implement the deterministic two-client partitioner and a count-only partition manifest.
3. Implement and compare the selected CNN candidates from the approved pilot; add an Opacus compatibility check.
4. Add configured local train/evaluate functions, seeded runs, and safe structured metrics.
5. Test a one-client local run and checkpoint round-trip before starting Flower multi-client orchestration.
6. Preserve the Week 4 G2 target: repeatable two-client Flower/FedAvg round and baseline metrics.

### Ready-to-start rule

Stage A can proceed while owner/mentor decisions are pending. Begin Stage C only after required G1 choices are recorded or a mentor-approved exception is documented.
