# FedShield contributor instructions

1. Read [memory.md](memory.md) for the current handoff, [README.md](README.md) for setup, and [repository governance](docs/governance.md) for the branch and PR workflow. Verify the current branch and changes with `git status -sb`.
2. Use a short-lived `feature/<topic>` branch from the latest `origin/master` for each coherent task. If work is already in progress on a relevant feature branch, continue there. Preserve unrelated changes. Use a pull request into `master`.
3. Keep changes scoped and test them. Use the Python 3.11 CPU Docker environment. Record commands and outcomes in the PR, including checks you could not run. Review the diff and stage files explicitly.
4. Keep secrets, raw data, plaintext client updates, checkpoints and local results out of Git. Preserve previous experiment evidence. Keep the CKKS secret key outside the aggregator and report privacy claims only when supported by evidence.
5. Update the top of `memory.md` when a task changes project status, decisions, evidence, blockers or the next step. Record gate decisions in the review docs with the approver and evidence. Follow the approved plan in `References/FedShield_Approved_Project_Plan_v1_1.html`.

The owner reviews and merges PRs. Obtain explicit authorization before merging or changing repository settings. Follow any approved exception as scoped to the specific task.

Use the GPU for future training on the owner’s workstation. Verify CUDA and use `--require-cuda` for matched runs. Keep CPU Docker for tests and explicit baseline reproduction. See [environment](docs/environment.md).

For the matched G3 experiments, see the [run and recovery instructions](docs/first-run.md#matched-privacy-comparison) and [review record](docs/g3-review.md). The owner requested a PR into `dev` for this work. Keep `master` unchanged.
