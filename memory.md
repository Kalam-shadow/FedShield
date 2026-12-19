# FedShield project memory

## Purpose and source of truth

FedShield is a 16-week prototype investigating federated learning with differential privacy (DP), CKKS homomorphic encryption (HE), and encrypted aggregation for software-based clients. The approved execution plan is `References/FedShield_Approved_Project_Plan_v1_1.html`; its Detailed Activities and G1 criteria are authoritative.

The project review presentation and literature survey are reference material, not approvals for changes to the execution plan. Preserve them as read-only inputs.

## Current repository state

- Git repository: `Kalam-shadow/FedShield`, branch `master`.
- Starting commit observed: `2437e7a Added: Reference docs`.
- Existing untracked reference files observed before work: `References/FedShield Project Review I.pptx` and `References/project literature survey.pdf`. Do not overwrite or remove them.
- Module 1 artifacts have since been added locally: project charter, acceptance criteria, architecture, decisions, dataset/model candidates, environment, glossary, threat model, G1 review, baseline config, Python config/seed utility, tests, smoke test, and dependency pins.

## User-confirmed decisions

- Project scope includes an edge-client evaluation.
- Deployment sequence: prove the client/aggregator flow with Docker Compose on one machine, then test two laptops over a trusted LAN. This is not permission to expose the prototype to the public internet.
- The minimum end-to-end success criteria are: a repeatable FL round with at least two clients; reported DP accounting; CKKS aggregation compared to a plaintext reference at a declared tolerance; and a clean-start documented demo.
- CKKS secret-key custody belongs to a separate authorized decryptor, outside the aggregator.
- Start with two clients.
- Run a pilot before approving numeric epsilon/delta targets.
- Development target is Windows with WSL2/Linux containers.
- CIFAR-10 is selected as the primary dataset; source terms must still be checked. Model and partitioning are to be selected after the agreed pilot.
- User subsequently confirmed the first threat model: honest-but-curious aggregator and passive network observer in scope; malicious clients and collusion out of scope. Team/mentor sign-off remains to be recorded.
- User approved comparing one small image dataset with one software/network telemetry dataset, then benchmarking ResNet-18 and MobileNetV2 before selecting the model.
- Official-source comparison added for CIFAR-10, Fashion-MNIST, and CICIDS2017. CIFAR-10 fits the approved CNN model candidates and workstation resources; CICIDS2017 flow CSV is more domain-relevant but requires sampling and a tabular-model scope adjustment.
- User selected CIFAR-10 as the primary dataset on 2026-12-19. Verify source usage terms before downloading or redistributing.
- User chose to keep GitHub private and use manual PR + mentor review because server-side branch protection is unavailable on the current plan/visibility.
- User clarified that only the user and assistant will actively work on the repository; use short-lived feature branches, review diffs/tests, push branches, and use PRs when requested or mentor review is needed. Do not push work directly to `master`.
- User will install Ubuntu 24.04 in WSL2 and Docker Desktop; this installation has not yet been completed.

## Module 1 definition

Module 1 is Weeks 1–2 (the Foundation/G1 baseline), not Week 3+ implementation of FL. Required outputs include:

1. Project charter, bounded scope, measurable acceptance criteria, glossary.
2. Threat model with assets, trust boundaries, protection claims, limitations, and explicit unresolved assumptions.
3. Initial architecture and authorized-decryptor/key-custody boundary.
4. Repository layout, Git hygiene, and governance/decision record.
5. Environment inventory, proposed pinned runtime/dependencies, smoke-test entry point, reproducibility/config/seed foundation.
6. Dataset/model candidate comparison and a recorded decision or explicit G1 blocker.
7. G1 review record that does not claim a pass without required evidence and team/mentor approval.

## Plan for completing Module 1

1. Create the charter and project docs under `docs/`; record confirmed choices and unresolved decisions without inventing approvals.
2. Add the source/test/config/experiment skeleton and tighten `.gitignore` for generated data, environments, keys, and local secrets.
3. Record the observed development host and inspect Python/WSL/Docker readiness. Target a supported Linux runtime rather than assuming Windows Python 3.14 can run TenSEAL.
4. Add a minimal reproducibility/configuration and dependency smoke-test foundation; pins were selected for Python 3.11 but still need installation/runtime validation.
5. Verify the docs, layout, ignore rules, package resolution, and available checks. Record blockers and next decision owners in this file and the G1 review.

## Execution status

- Module 1: artifacts implemented; dataset terms review, model/partition pilot, environment installation, and team/mentor sign-off still block G1.
- G1: not passed. CIFAR-10 is selected, but source terms, primary model, and client partition remain unresolved; team/mentor threat-model sign-off, clean dependency installation/CKKS smoke-test evidence, project-board confirmation, and gate review remain required.
- Do not begin the Week 3 FL implementation until the required G1 choices and environment are confirmed.
- Observed workstation: Windows 11, 16 logical processors, 13.8 GB RAM, NVIDIA RTX 3050 Laptop GPU with 6 GB; Python 3.14.2 is the only installed interpreter. WSL2 has no installed Linux distribution, and Docker CLI is unavailable. The user will install Ubuntu 24.04 and Docker Desktop.
- GitHub default branch is `master`; current plan/visibility does not permit server-side branch protection, so `docs/governance.md` records the user-approved manual PR/mentor-review rule. The current CLI token cannot inspect Projects (`read:project` scope missing).
- Current work branch: `feature/module-1-foundation`; do not merge to `master` unless explicitly requested.
- Target dependency set in `requirements.txt` uses Python 3.11; PyPI metadata confirmed CPython 3.11 wheels for the pinned TenSEAL and PyTorch releases. A clean install was not possible in the current WSL/Docker target.
- Focused config tests passed: 10 tests in an isolated Python 3.14 test environment with pytest and PyYAML only. Python sources compile, `git diff --check` passes, and Git ignore checks cover data, `.env`, and raw experiment output. The CKKS smoke test and full pinned dependency install have not run.
- Remote GitHub inspection confirmed the default branch is `master`; branch protection is unavailable under the repository's current plan/visibility (403). Project-board inspection is blocked by the CLI token lacking `read:project`. No remote repository settings or visibility were changed.

## Next actions after this module

1. Team/mentor signs off the threat model recorded in `docs/threat-model.md`.
2. Verify CIFAR-10 source terms and citation requirements before downloading or redistribution.
3. After the user's Ubuntu/WSL and Docker setup is ready, install pinned dependencies and run the CKKS smoke test.
4. Repository admin confirms project-board status and labels; follow the manual review rule in `docs/governance.md`.
5. Pilot ResNet-18 vs MobileNetV2 and select the primary model and client partition.
6. Complete and record G1 pass/hold/exception; then begin Week 3 local training.
