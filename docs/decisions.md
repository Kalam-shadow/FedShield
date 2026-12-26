# Decision log

This file is the repository record of project choices. Items attributed to the user are confirmed for planning; technical approvals still require team/mentor review where indicated.

## Confirmed

| ID | Decision | Status / rationale |
|---|---|---|
| D-001 | Include a software-based edge-client evaluation. | User confirmed. Start with Docker Compose on one machine, then test two laptops over a trusted LAN. The LAN is not a public deployment target. |
| D-002 | Start the integrated prototype with two clients. | User confirmed; meets the minimum two-client success criterion. |
| D-003 | Place the CKKS secret key in a separate authorized decryptor, outside the aggregator. | User confirmed. The aggregate-decryption process and operator still need an explicit team review. |
| D-004 | Run a DP pilot before setting numeric epsilon/delta targets. | User confirmed. Report all accountant assumptions and observed utility. |
| D-005 | Use a repeatable two-client FL round, DP accounting, CKKS/plaintext correctness comparison, and clean-start demo as the minimum success outcome. | User confirmed. See acceptance criteria. |
| D-006 | Target Windows development with a Linux/WSL2 runtime. | Owner confirmed. The [CPU container setup](environment.md) is verified. |
| D-007 | Initially defer dataset selection; choose the model and partition after a pilot. | Later refined by D-010, D-011, and D-014: CIFAR-10 is selected; benchmark both planned models and decide the partition after the pilot. |
| D-008 | Include an honest-but-curious aggregator and passive network observer in the initial threat model. | Approved by Abdul Kalam on 2026-12-20. |
| D-009 | Exclude compromised/malicious clients and aggregator/decryptor/client collusion from the first prototype's threat claims. | Approved by Abdul Kalam on 2026-12-20. Explicitly document these exclusions; do not imply poisoning or collusion resistance. |
| D-010 | Compare a small image pilot with a software/network telemetry candidate before selecting the dataset. | User confirmed on 2026-12-19; comparison is documented in `docs/dataset-model-decision.md`. |
| D-011 | Benchmark ResNet-18 and MobileNetV2 on the selected dataset, then choose based on runtime, model size, and Opacus compatibility. | User confirmed on 2026-12-19. The [G1 pilot](dataset-model-decision.md) selected MobileNetV2. |
| D-012 | Keep the repository private and use manual pull-request and mentor review. | User confirmed on 2026-12-19 after GitHub reported server-side branch protection unavailable on the current plan/visibility. |
| D-013 | Install WSL2 and Docker Desktop before continuing environment validation. | Ubuntu 24.04 was originally planned. The verified workstation uses Kali WSL2 and Docker Desktop. |
| D-014 | Use CIFAR-10 as the primary project dataset. | Abdul Kalam selected it on 2026-12-19; approved official University of Toronto Python distribution, citation, no-Git/no-redistribution rules on 2026-12-20. |
| D-015 | Use a deterministic IID two-client partition for the G1/G2 baseline. | Abdul Kalam approval recorded on 2026-12-20: 45,000 train examples split 22,500/22,500 with seed 42; 5,000 validation and 10,000 test held out. |
| D-016 | Isolate the simulation refactor on an intermediate branch. | On 2026-12-23 the owner requested that master stay unchanged and delegated naming. GitHub reported public visibility. The owner authorized pushing dev and feature/simulation-core and opening a public PR into dev for this work. Owner review and merge rules still apply. No settings or gate changes. The usual master workflow remains the default for unrelated work. |
| D-017 | Keep the standard fixed-noise pilot on the development branch workflow. | On 2026-12-24 the owner authorized publishing the standard DP pilot in a PR from feature/fixed-noise-dp into dev. Leave master and repository settings unchanged. No G3 approval or privacy target was granted. |
| D-018 | Pass G3 with documented limitations and accept AC-03 for the academic prototype. | On 2026-12-25 Abdul Kalam (project owner) accepted the [fixed-noise implementation, accounting assumptions and matched validation evidence](g3-review.md) in `dev` at `6bff9f2`. This resolves only the accounting portion of O-004. Retain the fixed-noise controls and defer new DP experiments until targets are predeclared. |
| D-019 | Continue GPU validation, plain baseline stability work and G4 design on a feature branch from `origin/dev`. | On 2026-12-25 the owner requested this follow-up in a PR into `dev`. Preserve the G3 evidence and leave `master` unchanged. Keep CPU Docker for tests and explicit reproduction if GPU validation fails. |
| D-020 | Prepare G4 comparisons at provisional ε ceilings 2, 4 and 8 with δ = 0.00001 per participant per trial. | On 2026-12-25 Abdul Kalam selected these record-level research targets and confirmed the RTX 3050 as the only available test machine. Review the schedule and accounting before private training. G4 remains open. |
| D-021 | Use the balanced architecture as a planning direction. | On 2026-12-25 Abdul Kalam selected distributed clients, Docker, connectors, MQTT and Minikube. Start with local provider interfaces. Keep scope extensions subject to project review and preserve the existing local demo. |
| D-022 | Run a non-gate, validation-only DP linear-probe arm with frozen MobileNetV2 features. | On 2026-12-26 Abdul Kalam authorized an exploratory arm using torchvision `IMAGENET1K_V2` weights, its standard transform, a trainable linear head, learning rate 0.5, and the existing provisional ε caps. This authorizes the experiment only: ImageNet usage terms and overlap with CIFAR-10 splits remain unverified. Do not treat the weights as verified public/independent data or use results as gate evidence. This does not close AC-04 or compose privacy across seeds or runs. |

## Matched comparison scope

On 2026-12-24 the owner requested continuation on the development workflow and a PR after the documentation update. The comparison branched from `origin/dev` after PR #15. It used the two fixed noise levels from the pilot and seeds 42–44 from the plain repeat. These are experimental settings. The original G2 split remains the baseline reference.

## Repository governance constraint

The GitHub repository's default branch is `master`. The earlier branch-protection check returned HTTP 403 while the repository was private. Later checks found public visibility. The [manual review workflow](governance.md) remains in effect. The project board check still needs the appropriate access.

## Open decisions

| ID | Open choice | What must be decided |
|---|---|---|
| O-001 | Complete CIFAR-10 source/terms review. | Closed by Abdul Kalam on 2026-12-20 under the stated academic-use conditions. |
| O-002 | Select the primary model after the pilot. | Closed: MobileNetV2 selected after the CPU pilot. |
| O-003 | Select the split and client partition protocol. | Closed: 45k/5k/10k split; two IID clients with seed 42. |
| O-004 | **Open in part** — select the final privacy budget. | D-018 resolved the [G3 assumptions](g3-review.md#approved-assumptions-and-limits). D-020 sets provisional ceilings for [fixed GPU controls](g4-design.md#fixed-gpu-controls). Final targets, adaptive accounting and any combined release budget remain open. Predeclare each new schedule before training. |
| O-005 | Define LAN transport/authentication controls. | Specify TLS/authentication and firewall configuration before laptop-to-laptop testing. |

## Review process

Record future decisions here with an ID, date, approver, rationale, affected gates, and fallback. Changes to privacy mechanisms, threat model, dataset/model, acceptance criteria, or scope require team review and mentor consultation.
