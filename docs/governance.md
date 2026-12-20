# Repository governance

## Confirmed working rule

Project lead/owner and gate approver for this solo-work phase: **Abdul Kalam**.

The repository stays private. GitHub reported that server-side branch protection requires GitHub Pro or a public repository, so the project will use a documented manual process rather than changing repository visibility or billing. The user confirmed that only the user and assistant will actively work on the repository.

- Use a short-lived feature branch for each coherent change; do not work directly on `master`.
- Review the branch diff and run relevant tests before pushing.
- Push the feature branch to GitHub. Open a pull request when the user requests one or when mentor review is needed; do not treat an unavailable teammate review as a blocker for routine work.
- Keep milestone approvals separate from code review: record mentor/team approval where the plan requires a gate decision.
- Review generated files and secrets before pushing.
- Record any exception, approver, rationale, and affected gate in `docs/decisions.md`.
- Do not merge credentials, keys, raw datasets, checkpoints, or local experiment output.

These are solo-work controls, not GitHub-enforced branch rules. They depend on following the agreed process.

## Issue board

The current CLI token lacks the `read:project` scope, so the existing project board could not be inspected. Do not assume one exists or that it has been populated. A repository admin should verify it and maintain the plan's Backlog, Ready, In Progress, Review, Blocked, and Done workflow with the first two weeks' tasks.

The repository currently has GitHub's default issue labels only. Gate-specific labels and milestones have not been created.
