# Next steps after G2

Both clients completed a plain FedAvg round. See [recorded results and exceptions](g2-review.md).

1. Repeat the same split for more rounds. Choose training settings using validation accuracy and record the run settings.
2. Add fixed-noise DP training with Opacus. Record clipping, sampling, noise, privacy accountant assumptions and the reported privacy budget.
3. Compare adaptive and fixed noise under matching conditions. Document what the accountant supports before claiming a guarantee.
4. Test CKKS aggregation against plaintext results before integrating it with training. Keep the secret key outside the aggregator.

See the [approved plan](../References/FedShield_Approved_Project_Plan_v1_1.html) for milestones and acceptance criteria.

## Week 5 and G3 evidence

Use the [G2 run](g2-review.md) as a reference and save new runs separately. Compare plain training and fixed-noise Opacus training on the same split, model, seed and round schedule. Record any model changes needed for Opacus and run the plain comparison with those changes too.

For the end-of-Week-6 G3 review, capture the training configuration, clipping norm, sampling method and rate, noise multiplier, steps, accountant, delta and resulting epsilon for each client across rounds. State which records the guarantee covers. Tracking record-level DP separately for each client does not establish client-level DP for a whole update.

After G3, compare fixed and adaptive noise under matched privacy assumptions. For encrypted aggregation, first check numerical agreement with the plaintext weighted sum. Record validation accuracy, runtime, peak memory, encryption time and transmitted bytes where applicable. Keep the [threat model](threat-model.md) explicit when reporting results.

## Confidential disclosure review

Proposed alongside Week 5 work on 2026-12-21. No novelty finding, scope expansion or gate approval has been recorded. Keep the disclosure, drawings, contributor history and detailed comparisons in a confidential workspace outside Git.

1. Ask the institutional IP office about review and filing timing before public presentations or publication. Record any previous disclosures and dates privately.
2. Search patent databases and research literature. Log queries, search dates, publication identifiers, relevant claims or passages and links. Build a private matrix with one row per proposed feature and its combination with others. Mark each as disclosed, partially covered or unresolved, with supporting references.
3. Trace one training round. Identify who can observe each input, when it becomes available and whether verification requires access to an individual update. Check the proposed privacy unit and accounting against the actual training mechanism.
4. Document which encryption settings must be compatible for aggregation. Start with a shared configuration and keep the secret key outside the aggregator. Treat alternative configurations and physical IoT tests as proposals requiring scope review.
5. Revise the private draft and diagrams to distinguish demonstrated behavior, planned experiments and hypotheses. Link numerical claims to reproducible evidence. Flag unsupported claims about privacy, performance, novelty or legal compliance for review.

## Earlier setup and baseline work

This plan follows the approved Module 1 / G1 criteria. G1 is complete with one recorded project-board token-scope exception; Abdul Kalam approved the scope on 2026-12-20.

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
| B1 | Verify CIFAR-10 source terms and citation requirements before downloading. | Project owner | Approved by Abdul Kalam on 2026-12-20: official University of Toronto distribution, citation, no Git/no redistribution, and checksum record. |
| B2 | Sign off the initial threat model: honest-but-curious aggregator and passive network observer in scope; malicious clients and collusion excluded. | Abdul Kalam | Signed off on 2026-12-20 in `docs/threat-model.md` and `docs/g1-review.md`. |
| B3 | Confirm governance/board status and that manual review is the accepted solo-work control. | Repository admin/project owner | Manual review approved by Abdul Kalam. Project-board visibility remains a recorded exception because the CLI token lacks `read:project`. |
| B4 | Agree model pilot controls and the client partition/split protocol. | Abdul Kalam | Approved: seed 42, 45k/5k/10k split, 2-client IID 22,500/22,500 training partition. |
| B5 | Complete model pilot and select model/partition. | Implementation | MobileNetV2 selected; official CIFAR-10 pilot and baseline config recorded. |
| B6 | Record G1 pass/hold/exception. | Abdul Kalam | G1 PASS WITH RECORDED EXCEPTION recorded on 2026-12-20. |

Do not silently treat proposed owners, model choices, threat assumptions, or legal terms as approved.

## Stage C — Week 3 after G1

1. Done: implement the CIFAR-10 loader with explicit train/validation/test separation and input checks.
2. Done: implement the deterministic two-client partitioner and a count-only partition manifest.
3. Done: implement and compare the selected CNN candidates from the approved pilot; add an Opacus compatibility check.
4. Done: add configured local train/evaluate functions, seeded runs, and safe structured metrics.
5. Done: test a one-client local run and checkpoint round-trip.
6. Done: complete the repeatable two-client Flower/FedAvg round and baseline metrics for G2. A 3-round pipeline smoke passed, and a full IID partition 1-round run passed with 22,500 examples per client.
