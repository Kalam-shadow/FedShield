# Acceptance criteria

## Academic progress · 2026-12-26

**3/9 accepted.** AC-01 through AC-03 retain their recorded approvals.
G4 and AC-04 remain open. The approved plan still requires an adaptive
comparison and export feasibility note.

| Evidence level | Scope |
| --- | --- |
| Proposed | [Public confidence signal and resource schedule](g4-design.md). Source, bounds, accounting and release scope await review. |
| Implemented | [Fixed cohort plan](../configs/g4-cohort.yaml), budget preflight, CUDA peak tracking and [replay audit](../scripts/experiments/cohort_report.py). |
| Executed | [Calibration, validation study and limitations](cohort-controls.md). Synthetic schedule checks only for adaptive accounting. |
| Deployment | One-workstation simulation. No adaptive or edge deployment. |

## Criteria

These criteria translate the approved plan and user-confirmed minimum outcome into evidence. Quantitative thresholds not yet approved are marked **TBD**; define them before the corresponding experiment, not after seeing results.

| ID | Criterion | Evidence | Gate |
|---|---|---|---|
| AC-01 | At least two clients complete a repeatable federated round without transferring raw examples to the aggregator. | Run configuration, client/round log, partition manifest, tests, and resulting global checkpoint. | G2 |
| AC-02 | The FedAvg baseline is evaluated on a fixed, documented split; test data is not used for tuning. | Dataset/split record, evaluation command, metrics file, and baseline checkpoint. | G2 |
| AC-03 | The DP-enabled path completes and reports epsilon, delta, sampling/accounting assumptions, clipping norm, noise multiplier, and training steps. | DP configuration, accountant output, and privacy-utility comparison. | G3 |
| AC-04 | Any adaptive-noise result is reproducible and is compared with a fixed-noise baseline. | Policy definition, inputs/bounds, configs, and results. The policy is described as a heuristic unless formally justified. | G4 |
| AC-05 | The encrypted weighted aggregate agrees with a plaintext reference within a numerical tolerance declared before the comparison. | Correctness test, tolerance rationale, and CKKS configuration. The numeric tolerance is TBD until the standalone HE pilot. | G5 |
| AC-06 | The aggregator cannot access the CKKS secret key and does not decrypt individual client updates. | Key-custody diagram, configuration/mount review, and a test or inspection record. | G5/G6 |
| AC-07 | The minimum end-to-end route is repeatable from documented configuration and a clean environment. | Clean-start record, commands, dependency versions, tests, and run logs. | G6/G7 |
| AC-08 | Two laptops can connect as clients to an aggregator over a trusted LAN after the one-machine Compose flow works. | LAN run record, connection configuration, firewall notes, and failure/restart tests. | G7 |
| AC-09 | Privacy, utility, performance, payload size, memory, and known limitations are reported from saved experiment data. | Raw CSV/JSON, scripts/configs, plots, and interpretation. | G7 |

## Current evidence for AC-03

**Approved with documented limitations on 2026-12-25 by Abdul Kalam, project owner.** The [G3 review](g3-review.md) at the close of PR #16 (`dev`, `6bff9f2`) covers fixed-noise DP-SGD, each participant’s cumulative record-level RDP accounting and the matched three-seed validation study. [O-004](decisions.md#open-decisions) remains open for budget selection and predeclaration. AC-04, AC-05 and the full AC-09 performance record remain outstanding.

## Gate rule

Each gate is pass, hold, or pass-with-recorded-exception. G1 specifically requires an approved scope, threat model, dataset/model decision, architecture, and clean setup. A TBD item is not evidence that its criterion passed.
