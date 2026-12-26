# FedShield project memory

## Current handoff

- 2026-12-26 — The frozen-feature GPU probe completed at commit `af03922` with learning rate 0.5. Seeds 45–47 and the plain, ε=2, ε=4 and ε=8 arms recorded mean validation accuracy 77.27%, 70.99%, 73.25% and 74.81%. The run is local at `experiments/raw/probe-20261226-205006`. This is exploratory only: it does not verify ImageNet terms or overlap, does not compose privacy across trials, and does not change G4 gate status or AC-04.

- 2026-12-26 — The owner authorized non-gate exploratory DP linear-probe work under proposed D-022. The work is on feature/dp-linear-probe; it uses frozen torchvision MobileNetV2 `IMAGENET1K_V2` weights, V2 preprocessing, a 10-class linear head, learning rate 0.5 and the existing provisional 320-step ε schedule. ImageNet terms and ImageNet/CIFAR overlap remain unresolved. No result has been run or approved for G4 gate evidence.

- 2026-12-26 — PR #23 merged into dev at `c546069`. On feature/g4-cohort-controls, [12 fixed GPU trials](docs/cohort-controls.md) at `588f47b` reproduced all 30 plain validation records from seeds 45–47. At 2,048 images per client and ten rounds, plain accuracy was 25.81% versus 10.07%, 10.33% and 10.05% at caps 2, 4 and 8. The audit verified 180 private reports. CPU Docker passed 134 tests, nine subtests, separate CKKS addition and historical G3/G4 replay. [Academic progress](docs/acceptance-criteria.md) is 3/9. G4 remains open. Review utility controls, [probe provenance and conditional accounting](docs/g4-design.md) before adaptive work. No combined budget or deployment.

- 2026-12-26 — PRs [#21](https://github.com/Kalam-shadow/FedShield/pull/21) and [#22](https://github.com/Kalam-shadow/FedShield/pull/22) merged into dev at `2764a4e` and `bc07378`. The [modular migration](docs/modular-architecture.md) on feature/modular-architecture separates core, extensions, entrypoints and studies. CPU Docker passed 129 tests and nine subtests. G3/G4 report replay, small demo weights and gallery matched the pre-migration baseline. CKKS, synthetic CUDA, dashboard and both fixture launch paths passed. [PR #23](https://github.com/Kalam-shadow/FedShield/pull/23) awaits owner review into dev.
- [Academic acceptance](docs/acceptance-criteria.md) stays at 3/9. G4 remains open. [Architecture](docs/architecture-progress.md) is 5/10 from the merged process work. The private tracker remains outside Git. Next evaluate a managed Flower fixture before distributed training. Keep research decisions and new experiments separate from this migration.

- 2026-12-25 — [PR #20](https://github.com/Kalam-shadow/FedShield/pull/20) merged into dev at `a5974a4`. [Plain GPU controls](docs/learning-controls.md) on feature/learning-controls used 30 validation-only trials. Larger fixed cohorts at 0.003 improved both metrics in all six seed pairs. Replication accuracy rose from 16.68% to 25.81%. Review this baseline and [candidate calibration](docs/g4-design.md#candidate-fixed-calibration-for-review) before new fixed DP work. No approved probe or combined budget. G4 remains open, academic acceptance 3/9. CPU Docker passed 108 tests, nine subtests, CKKS and the historical replay check. Pending owner merge into dev.

- 2026-12-25 — [PR #18](https://github.com/Kalam-shadow/FedShield/pull/18) merged at `d64af7f` on `dev`. The owner chose [provisional G4 targets and an architecture direction](docs/decisions.md) (D-020 and D-021). RTX 3050 only. Keep disclosure work outside Git.
- [Duration check](docs/next-stage-plan.md#duration-results) at `5f1fcd1` retained ten rounds at 0.003. [Fixed GPU controls](docs/g4-design.md#gpu-validation-results) at `63f006a` completed 12 trials. The three DP settings stayed near chance. Python 3.11 CPU Docker passed 97 tests, nine subtests and CKKS addition. G4 remains open. Investigate sample diversity and review the probe, bounds and accounting before adaptive implementation.

### Architecture follow-up

- 2026-12-26 — [Managed Grid evidence](docs/grid.md) on feature/grid-runtime after #23 merged at `c546069`. At `b9352c7`, two managed SuperNodes matched simulation on both public fixture rounds and both plain MobileNetV2 CUDA rounds with separate local snapshots. Duplicate identities and a live disconnection aborted the round. Compatibility processes passed. CPU Docker passed 163 tests, nine subtests and CKKS addition. [Architecture progress](docs/architecture-progress.md) stays at 5/10 merged. Review the opt-in extension, [Agent ADR](docs/adr-001-local-agent.md) and O-005 before any network expansion. No persistent deployment.

- 2026-12-25 — [PR #19](https://github.com/Kalam-shadow/FedShield/pull/19) merged into dev at `e7239f5`. [Architecture progress](docs/architecture-progress.md) records four merged milestones. On feature/flower-processes, the [one-host fixture](docs/processes.md) passed two synthetic rounds over loopback and Compose. CPU Docker passed 104 tests, nine subtests and CKKS addition. Pending owner review into dev. Evaluate the supported Flower Grid API before real training or LAN work.

### Earlier G3 evidence

- 2026-12-25 — Abdul Kalam, project owner, approved [G3 and AC-03 with documented limitations](docs/g3-review.md) for the academic prototype on `dev` at `6bff9f2` ([PR #16](https://github.com/Kalam-shadow/FedShield/pull/16)). [D-018](docs/decisions.md) resolves the G3 accounting assumptions. O-004 remains open for final budget selection. Predeclare ε and δ targets before new privacy experiments. The recorded estimates cover one participant's records within a single trial. No client-level, combined or end-to-end guarantee. Secure RNG was off, updates remain plaintext, accuracy is insufficient for practical use and GPU training was unverified at approval.
- The owner merged [PR #17](https://github.com/Kalam-shadow/FedShield/pull/17) into `dev` at `501589e` while CUDA validation was running. The GPU evidence follows in a separate PR into `dev`. Keep `master` unchanged. The [tracker](References/FedShield_Approved_Project_Plan_v1_1.html) advances to Week 7. [G4 design](docs/g4-design.md) is a proposal. Review signals, accounting and targets before implementation and comparison. G4 remains open.
- 2026-12-25 — Python 3.11 CPU Docker passed 91 tests, nine subtests and separate CKKS addition. G3 JSON and SVG replayed exactly. The [CUDA image](docs/environment.md#gpu-training-on-the-owners-workstation) passed a matrix check and one synthetic Opacus step on the RTX 3050. Full GPU DP trials remain unverified.
- [Plain GPU stability](docs/next-stage-plan.md#gpu-validation-results) predeclared at `6298e68`, run at `cf3a6db` with `--require-cuda`. Nine validation-only trials across seeds 42–44. Both lower rates reduced loss for every seed. 0.003 led by mean accuracy (16.20% vs 14.58% at 0.01), driven by seed 44. Treat it as exploratory. Preserve historical configs and use fresh outputs for future comparisons.

- 2026-12-25 — [Dataset and model providers](docs/architecture.md#local-dataset-and-model-providers) now support local classification experiments. The synthetic test swaps both providers. The matched runner retains the original pair. Next is a separate-process runtime on one machine. No network deployment or G4 decision.

## Earlier milestones

- PR #16's runner and reporter use fixed repository paths after SonarQube review. Select the run folder with the Docker mount in the [guide](docs/first-run.md#matched-privacy-comparison). The report command is `python scripts/dp_report.py`.

- 2026-12-24 — Python 3.11 CPU Docker passed 89 tests, nine subtests and standalone CKKS addition. A read-only replay reproduced the matched JSON report and SVG exactly. See [G3 evidence](docs/g3-review.md).

- 2026-12-24 — [PR #15](https://github.com/Kalam-shadow/FedShield/pull/15) merged into `dev` at `54ff606`. The follow-up branch `feature/matched-dp-trials` targets `dev`. Keep `master` unchanged.
- [Matched G3 results](docs/g3-review.md#matched-comparison) at `4744160` cover nine fresh trials, seeds 42–44, two clients with 512 images each and ten rounds. Mean validation accuracy was 13.91%, 9.79% and 9.70% for plain, noise 1.0 and noise 1.5 respectively. The corresponding per-client record-level estimates for the DP runs were ε = 8.8950 and 4.4675 at δ = 10⁻⁵ over 80 steps. Both had lower loss but lower accuracy than plain. No test evaluation. Secure mode was off and model updates stayed plaintext.
- All 90 rounds and 120 DP client reports passed the [report checks](src/fedshield/results.py). An earlier interrupted attempt was excluded. Keep all local artifacts separate. See the [run and recovery guide](docs/first-run.md#matched-privacy-comparison).
- The owner requested GPU training from the next run. Docker sees the 6 GiB RTX 3050. The CPU-only image cannot train on it. Prepare and smoke-test a separate CUDA image first, use `--require-cuda` for matched runs and keep the existing CPU image for tests. See [environment](docs/environment.md).

- 2026-12-24 — [PR #15](https://github.com/Kalam-shadow/FedShield/pull/15) passed SonarQube at `c91f59b` with zero open PR issues. A separate plain FedAvg check at this revision used the G2 defaults with 512 images per client, ten rounds and seeds 42, 43 and 44. Mean validation accuracy rose from 9.87% at round 1 to 13.91% at round 10, while mean loss increased from 2.3651 to 2.4940. Evaluate both metrics when choosing a stronger control. These longer plain runs have no matched DP arm yet.

- 2026-12-24 — PR #14 merged into `dev` at `dd69bd0`. The SonarQube cleanup branch starts there and targets `dev`. Leave `master` unchanged. Dashboard forwarding requires HTTPS outside loopback. The rebuilt Python 3.11 CPU image passed 65 tests, nine subtests and standalone CKKS addition. Headless Chrome rendered all ten prediction choices and the comparison table. G3 remains pending owner review.

- 2026-12-24 — [G3 pilot](docs/g3-review.md) on `feature/fixed-noise-dp` from merged dev (`2aa1cc7`). Owner authorized the standard pilot PR into dev only ([D-017](docs/decisions.md)). Leave master unchanged.
- Settings predeclared at `11725be`, comparison run at `d32ca40`. Two clients, 128 images each, two rounds, 16 optimizer steps per client. At delta 0.00001, per-client RDP estimates were 4.6965 and 2.2345 for noise multipliers 1.0 and 1.5 respectively. Plain and DP validation accuracy ranged from 10.34% to 10.44%. No demonstrated utility advantage. Secure RNG mode was off. No client-level or end-to-end guarantee. The CPU suite passed 63 tests and the separate CKKS check. Plain full G2 results reproduced.
- At pilot review, the next step was to repeat matched trials across seeds with a stronger plain control.

- 2026-12-23 — The owner requested an intermediate branch and authorized a public PR from `feature/simulation-core` into `dev` ([D-016](docs/decisions.md)). Both started from `71b004e`. Leave master unchanged. GitHub reported public visibility despite older private-repository notes.
- The [configurable simulation](docs/first-run.md#run-the-configurable-simulation) separates coordination, local training and Flower aggregation. Python 3.11 CPU Docker passed 47 tests and standalone CKKS addition. The full two-client G2 rerun reproduced 14.22% validation and 13.22% test. At two rounds and 128 images/client, two-client model weights and gallery outputs matched the pre-refactor run exactly. The separate three-client check reached 9.52% validation and 10.00% test. All checks used disposable output storage.
- Next is the matched plain and fixed-noise Opacus pilot with per-client accounting. Training remains a single-process plaintext simulation. No G3 decision or deployment change. See [architecture](docs/architecture.md).

- Dashboard forwarding supports localhost and an exact private tunnel origin. See the local dashboard instructions in README.md.

- The dashboard now records one validation picture per CIFAR-10 class and final predictions from both local models and FedAvg. A 10-round rehearsal with 512 images/client measured 11.64% and 13.08% client validation accuracy and 14.26% combined accuracy on the same 5,000 images. The gallery is available in local presentation run history.

- 2026-12-22 - Presentation demo adds 1-50 terminal rounds and 10/50-round dashboard presets. The 10-round CPU rehearsal (128 images/client) moved from 9.48% to 12.10% validation and finished at 11.51% test accuracy. The dashboard rehearsal completed 50 rounds in 264.2 s (512 images/client), with 24.60% final validation and 25.17% test accuracy. Open Extended demo in local run history for the chart. The saved G2 baseline remains the review reference.

- 2026-12-21 — The owner shared a confidential patent disclosure draft. The proposed parallel task is a prior-art search and feature comparison. Novelty and feasibility remain open. Keep the draft and working papers outside Git. See the [review checklist](docs/next-stage-plan.md#confidential-disclosure-review). No change to approved scope or gates.

- G1 and G2 passed with recorded exceptions. The two-client CPU FedAvg baseline reached 14.22% validation and 13.22% test accuracy after one round on CIFAR-10 (MobileNetV2, seed 42, 22,500 examples per client). See [G2 evidence](docs/g2-review.md).
- Week 5 focus is fixed-noise Opacus DP training and privacy accounting. Adaptive noise, encrypted model aggregation and the two-laptop demo are planned. See the [next steps](docs/next-stage-plan.md).
- 2026-12-21 — [Local dashboard](README.md#local-experiment-dashboard) runs via `python scripts/dashboard.py` at http://127.0.0.1:8765/. The quick demo, three-round CPU trial, CKKS addition and 21 tests passed. Dashboard results live separately under ignored `experiments/raw/dashboard/`. These workflow checks do not change G2 evidence or G3 status. Add future presets only with their matching metrics and privacy assumptions.
- Use [AGENTS.md](AGENTS.md) and [repository governance](docs/governance.md) for feature branches, pull requests and validation. Check Git for the current branch. The branch notes below are historical.
- Use the [README](README.md) for the live demo and the [first-run guide](docs/first-run.md) for experiments that preserve the recorded evidence.

## Purpose and source of truth

FedShield is a 16-week prototype investigating federated learning with differential privacy (DP), CKKS homomorphic encryption (HE), and encrypted aggregation for software-based clients. The approved execution plan is `References/FedShield_Approved_Project_Plan_v1_1.html`; its Detailed Activities and G1 criteria are authoritative.

The project review presentation and literature survey are reference material, not approvals for changes to the execution plan. Preserve them as read-only inputs.

## Historical repository state at G1

- Git repository: `Kalam-shadow/FedShield`, remote `origin` points to `Kalam-shadow/FedShield`.
- `master` is at merged Module 1 PR commit `3d5bc68`. That work used `feature/module1-runtime-validation`, created from that merge.
- Starting commit observed: `2437e7a Added: Reference docs`.
- Existing untracked reference files observed before work: `References/FedShield Project Review I.pptx` and `References/project literature survey.pdf`. Do not overwrite or remove them.
- Module 1 docs/scaffolding are on merged `master`; that branch updated environment records and the next-stage plan.

## User-confirmed decisions

- Project scope includes an edge-client evaluation.
- Deployment sequence: prove the client/aggregator flow with Docker Compose on one machine, then test two laptops over a trusted LAN. This is not permission to expose the prototype to the public internet.
- The minimum end-to-end success criteria are: a repeatable FL round with at least two clients; reported DP accounting; CKKS aggregation compared to a plaintext reference at a declared tolerance; and a clean-start documented demo.
- CKKS secret-key custody belongs to a separate authorized decryptor, outside the aggregator.
- Start with two clients.
- Run a pilot before approving numeric epsilon/delta targets.
- Development target is Windows with WSL2/Linux containers.
- CIFAR-10 is selected as the primary dataset. Its official source page requests a citation to *Learning Multiple Layers of Features from Tiny Images* (Alex Krizhevsky, 2009), but no explicit license/redistribution terms were found on the reviewed page; project owner/mentor must confirm intended academic use before acquisition. Model and partitioning are to be selected after the agreed pilot.
- User subsequently confirmed the first threat model: honest-but-curious aggregator and passive network observer in scope; malicious clients and collusion out of scope. Team/mentor sign-off remains to be recorded.
- User approved comparing one small image dataset with one software/network telemetry dataset, then benchmarking ResNet-18 and MobileNetV2 before selecting the model.
- Official-source comparison added for CIFAR-10, Fashion-MNIST, and CICIDS2017. CIFAR-10 fits the approved CNN model candidates and workstation resources; CICIDS2017 flow CSV is more domain-relevant but requires sampling and a tabular-model scope adjustment.
- User selected CIFAR-10 as the primary dataset on 2026-12-19. Verify source usage terms before downloading or redistributing.
- User chose to keep GitHub private and use manual PR + mentor review because server-side branch protection is unavailable on the current plan/visibility.
- In the solo-work phase, the owner reviews and merges pull requests. Follow the current feature branch workflow in [repository governance](docs/governance.md).
- User installed Docker Desktop and Kali Linux under WSL2 and reports WSL integration fixed. Verified Docker 29.10.2 client/server connectivity from Kali; Kali has Python 3.14.10 and pip 26.3. Use Python 3.11 container for project dependencies.
- Abdul Kalam approved the CIFAR-10 academic-use conditions on 2026-12-20: official University of Toronto Python distribution, Krizhevsky (2009) citation, original files kept out of GitHub, no archive redistribution, and download version/date/checksum record.
- Abdul Kalam signed off the initial threat-model scope on 2026-12-20 and selected the deterministic IID two-client baseline partition (22,500/22,500 training examples, seed 42).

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

- Module 1: docs/scaffolding, clean Python 3.11 CPU runtime validation, dataset/model/partition records and G1 closeout are complete.
- G1: PASS WITH RECORDED EXCEPTION. Abdul Kalam approved the scope, threat model, official CIFAR-10 source/citation/no-redistribution conditions, MobileNetV2 pilot and two-client IID partition on 2026-12-20. The only exception is project-board visibility, blocked by the CLI token's missing `read:project` scope; manual solo-work controls are accepted. Validation suite: 12 passed.
- Week 3 implementation added: official CIFAR-10 loader/split, MobileNetV2 construction, deterministic partitioning, local train/evaluate, checkpoint round-trip, parameter validation and Flower 1.47 FedAvg aggregation primitives. Focused tests: 7 passed; full suite: 17 passed plus CKKS smoke.
- Week 4 pipeline smoke: 2-client × 512-sample, 3-round FedAvg completed from official CIFAR-10; validation accuracy 9.06%, test accuracy 10.00%. This is pipeline evidence only, not a representative G2 baseline.
- G2: PASS WITH RECORDED EXCEPTION by Abdul Kalam on 2026-12-20. Full IID partition run used 22,500 examples per client, 1 round, seed 42: validation 14.22%, test 13.22%; checkpoint and raw round metrics saved.
- Do not begin the Week 3 FL implementation until the required G1 choices and approvals are confirmed.
- Observed workstation: Windows 11, 16 logical processors, 13.8 GB RAM, NVIDIA RTX 3050 Laptop GPU with 6 GB; Windows Python 3.14.2. Kali Linux Rolling 2026.4 in WSL2 has Python 3.14.10/pip 26.3; Docker integration reaches Docker Desktop Engine 29.10.2.
- GitHub default branch is `master`; current plan/visibility does not permit server-side branch protection, so `docs/governance.md` records the user-approved manual PR/mentor-review rule. The current CLI token cannot inspect Projects (`read:project` scope missing).
- Historical work branch: `feature/module1-final-handoff`, created from merged `master` (`dcf05e1`) after G1 PR #4 merged.
- Target dependency set in `requirements.txt` uses Python 3.11 and explicitly pins official CPU wheel `torch==2.16.0+cpu` to avoid CUDA dependencies. The checked-in `Dockerfile` builds a reusable validation image and uses a BuildKit pip cache; a build and test/CKKS smoke run launched from Kali WSL passed (10 tests). A subsequent build showed the dependency-install layer as `CACHED`; running the image installs no packages. CUDA unavailable in CPU container as expected.
- Module 1 G1 pilot: official CIFAR-10 MD5 verified; MobileNetV2 selected over ResNet-18. MobileNetV2 used 2,236,682 parameters, 8.53 MiB and 0.0282 s mean batch-8 CPU forward time on official data; both candidates passed Opacus validation after GroupNorm replacement. Baseline config uses MobileNetV2 and IID partition seed 42.
- Python source compilation and Git ignore checks pass. The first smoke run caught missing local package installation; `pyproject.toml` now defines the installable package.
- Remote GitHub inspection confirmed Module 1 PR #1 merged to `master` at `3d5bc68`. Branch protection is unavailable under the repository's current plan/visibility (403). Project-board inspection is blocked by the CLI token lacking `read:project`. No remote repository settings or visibility were changed.
