# Repository governance

Abdul Kalam owns merge decisions and approves project gates in the solo-work phase.

## Feature branch workflow

The owner requested an intermediate `dev` branch for the simulation and privacy work. For the matched G3 comparison and [approved follow-up](decisions.md) covering GPU validation, baseline stability and G4 design, the source is `origin/dev` and the PR target is `dev`. Keep `master` unchanged. The steps below describe the default workflow outside that exception.

1. Check `git status -sb`. Fetch from `origin` and start new work with `git switch -c feature/<topic> origin/master`. Keep related changes together and preserve existing local work.
2. Review the diff, stage specific files, and run the relevant checks from the README. Include experiment settings and evidence when results change. Keep raw data, checkpoints, credentials and secret material out of Git.
3. Push with `git push -u origin HEAD` and open a pull request into `master`. Use the PR checklist to explain the change, validation and limitations.
4. The owner reviews the diff and validation results before merging. Use GitHub's squash merge for routine changes. Delete the merged feature branch when its work is finished. Record mentor or gate approval in the relevant review when required.

## Guardrails

- Each clone can activate the versioned push hook with `git config --local core.hooksPath .githooks`. It blocks updates to remote `master` from that clone. If you already use custom hooks, integrate the check with those hooks before changing the hook path.
- GitHub runs the Docker CPU test suite and CKKS smoke check for PRs targeting `master` and for updates to `master`.
- The historical private-repository branch protection check returned HTTP 403. The repository was later observed to be public. Keep private working papers and local outputs out of commits and PRs. The push hook applies only in configured clones. Verify CPU checks locally for PRs into `dev`, which the current master workflow does not cover.
- Record approved process exceptions in [decisions.md](decisions.md) with the approver, rationale and scope.

## AI handoff

[AGENTS.md](../AGENTS.md) contains shared instructions. Claude, Gemini and GitHub Copilot have entry files that point to the same instructions. For other tools, provide `AGENTS.md` and [memory.md](../memory.md) as starting context. Use memory for durable project status, validated evidence, decisions and pending work. Check Git for current branches and file changes.

## Issue board

The CLI token previously lacked the `read:project` scope. Verify the board separately when access is available.
