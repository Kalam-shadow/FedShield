# Loosely coupled architecture progress

## 2026-12-26

**5/10 merged (50%).** [PR #22](https://github.com/Kalam-shadow/FedShield/pull/22)
merged at `bc07378` and completed the independent process entrypoints.
The [module migration](modular-architecture.md) adds no milestone credit.
Count a milestone as complete only when its stated scope is
implemented, tested and merged into dev. Track partial work separately. This
measure is independent of academic acceptance and research review.

The owner supplied the four-of-ten baseline, not a numbered list in this
checkout. The ten rows below reconstruct the grouping from the existing
[architecture](architecture.md) and D-021. Confirm the boundaries before using
this as a roadmap commitment. A demo does not approve a deployment.

| # | Implementation milestone | State and evidence | Next verification |
| --- | --- | --- | --- |
| 1 | Training and coordination separated | Merged, tested in [#15](https://github.com/Kalam-shadow/FedShield/pull/15) | Retain local G2 path |
| 2 | Runtime and full-cohort round validation | Merged, tested in #15 | Keep stale and duplicate rejection |
| 3 | Aggregation strategy behind an interface | Merged, tested in #15 | Maintain weighted Flower parity |
| 4 | Dataset and model providers | Merged, [#19](https://github.com/Kalam-shadow/FedShield/pull/19) at e7239f5, synthetic swap tested | Keep matched studies pinned |
| 5 | Independent coordinator and client entrypoints | Merged in #22, tested with public arithmetic on loopback and Compose | Preserve process and simulation parity |
| 6 | Distributed Flower runtime and one-host Compose execution | Partial, two-round compatibility trial passed | Supported Grid API, local data ownership, real model and failure checks |
| 7 | Client Agent and local policy | Proposed | Validate declarative jobs, capabilities and resource limits locally |
| 8 | REST and CSV connectors | Proposed | Version schema, validate types and split ownership on the client |
| 9 | MQTT gateway and IoT integration | Proposed | Bound buffers, deduplicate event IDs, freeze windows and test disconnected devices |
| 10 | EC2 and Kubernetes deployment | Proposed | Local Minikube first, review credentials, transport, costs and cleanup before cloud use |

No hosted services, public ports, agent, physical devices or multi-host validation.
See the [process guide](processes.md) for limitations and the next decision.
