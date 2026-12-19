# G1 review: requirements baseline

**Status: HOLD / not passed.** This is an evidence checklist, not an approval. A team/mentor review is required to record the final gate decision.

## Required evidence

| G1 item | Status | Evidence / blocker |
|---|---|---|
| Project charter, bounded scope, acceptance criteria, glossary | Drafted | `README.md`, `docs/acceptance-criteria.md`, and `docs/glossary.md`; team review remains required. |
| Threat model and privacy limitations | User-confirmed working baseline; team/mentor sign-off pending | `docs/threat-model.md`; honest-but-curious aggregator and passive network observer are in scope; malicious clients and collusion are excluded. |
| Dataset and model decision | Dataset selected; model/partition pending | User selected CIFAR-10; terms/source review, ResNet-18/MobileNetV2 pilot, and partition protocol remain. See `docs/dataset-model-decision.md`. |
| Initial architecture and key custody | Drafted | `docs/architecture.md`; user confirmed separate authorized decryptor, outside aggregator. |
| Environment and dependency setup | Not validated; user installing prerequisites | `docs/environment.md`; Ubuntu 24.04 in WSL2 and Docker Desktop are pending; no clean install/CKKS smoke-test evidence. |
| Repository structure and Git hygiene | Implemented locally; manual governance documented | Source/config/test/docs/experiment structure, ignore rules, and manual PR/mentor-review rule are present. Project-board inspection lacks the current token's `read:project` scope; admin should confirm the board and labels. |
| Governance and named approvals | Open | Team must confirm owners, weekly cadence, and G1 approver. |

## Gate decision record

- Decision: **HOLD**
- Reviewer/approver: **TBD**
- Date: **TBD**
- Exceptions: **None approved**
- Actions to unblock: team/mentor signs off the threat assumptions; verify CIFAR-10 source/terms; run the two-model pilot and select the primary model/partition; target environment passes clean install and CKKS smoke test; admin confirms board status; approver reviews evidence.

## Validation evidence collected

- Ten focused configuration tests passed in an isolated Python 3.14 environment using pytest and PyYAML. This validates config parsing/guards only; it is not the selected Python 3.11 runtime.
- Python source compilation and whitespace checks passed.
- The pinned dependencies resolved in a Python 3.11 Windows-wheel dry run. The Linux environment has not been installed or validated.
- The CKKS context/arithmetic smoke test has not run because TenSEAL is not installed in the current target environment.
