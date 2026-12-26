# ADR 001 · Local Agent for client-owned training

**Proposed on 2026-12-26.** Owner review pending. D-021 sets the direction.
This record authorizes no connections, devices or deployments. The
[Grid study](grid.md) uses trusted installed code and local mounts. It has
no Agent, enforceable job policy, remote connector or device gateway.

## Context

A coordinator needs compatible updates from machines with different
hardware and data sources. A participant's owner must control data access,
execution and disclosure. A node ID identifies a transport endpoint for a
run. It cannot establish permission to train on a dataset.

## Proposed decision

Run a least-privilege Agent under the participant's control beside a
SuperNode. Keep the same participant, dataset, model and trainer interfaces.
The coordinator requests an approved job by ID. The Agent checks local
policy and starts an installed framework worker in an isolated environment.
Do not grant arbitrary Flower applications direct access to datasets.
Disabling package installation alone does not restrict Python execution.
Require approved application digests and authenticate peers before trust
extends beyond the current one-host experiment.

| Boundary | Local authority and behavior | What can leave |
| --- | --- | --- |
| Identity and capabilities | Bind an enrolled principal to a node, policy version and allowed federation. Inventory CPU, RAM, accelerators, runtime versions, available models, schemas and privacy support. | Only an approved capability profile and coarse accept or decline status. Keep inventory, free memory and sensor state local. |
| Source authorization | Map an opaque dataset ID to an owner-granted, read-only snapshot, allowed purpose, expiry, schema, split and retention. Authenticate source access locally. Disallow coordinator paths, queries, URLs and credentials. | Approved schema version and public counts if separately authorized. Never export records, local paths or credentials. |
| Execution | Resolve a signed, versioned job to a pinned model, transform, optimizer, trainer and output schema. Validate run, round, roster, model digest, limits and expiry before opening data. Reject unknown options. | Only approved metrics and the specified update representation. Keep sample predictions, raw losses and checkpoints local by default. |
| Resources | Enforce owner ceilings for CPU threads, RAM, GPU allocation, disk, transfer bytes, batch, epochs, time and concurrency. Reject unsupported hard limits or insufficient reservations before training. | A coarse failure category. Treat timing and resource disclosures as separate review items. |
| Privacy and keys | Require an approved accounting mode. Persist reservations by job, round, participant, model and snapshot before access. Store secrets separately. Never put a CKKS secret key on the aggregator. | Send only an authorized response. A private mode must refuse unsupported plaintext fallback. |

### Lifecycle and failure handling

1. Validate the authenticated request and fresh execution ID. Check source
   grant and client capabilities. For the current full cohort, a refusal
   aborts the round. Replacing participants changes the experiment.
2. Seal the snapshot, schema and split locally, reserve resources and any
   reviewed privacy cost, and record the job atomically. Recheck revocation.
3. Start the framework worker with only the approved snapshot mounted.
   Disable unrelated network and filesystem access. Check for cancellation
   and deadlines during training. Enforce limits independently of worker reports.
4. Validate the response locally, record completion, then deliver it once.
   On duplicate requests reuse only a previously authorized sealed response
   if policy permits. Otherwise decline. A crash or unknown acknowledgement
   leaves the reservation spent pending review. Never silently retrain.
5. Expire snapshots and temporary outputs under policy. Keep local audit
   records of grants, decisions, versions and resource enforcement. Redact
   records and identifiers from forwarded errors.

### IoT gateway

A gateway can act as one enrolled client for devices that cannot run the
worker. Provision a local adapter per authorized sensor or authenticated
MQTT topic. Enforce device identity, time windows, sequence IDs, duplicate
handling, schema, units, maximum payload, retention and bounded queues.
Close each window once with an explicit late-event policy. Reject unavailable
or incomplete windows when coverage requirements fail. Freeze a disjoint
local split before a job. Reconnect from durable offsets without replaying
a completed training job. Define the privacy unit and consent per use case.
A gateway identity alone says nothing about participant or device privacy.

## Alternatives and verification before adoption

A central collector would require moving raw records and broadening access.
Unrestricted remote scripts would let the sender select executable code.
An Agent adds local provisioning, signing, policy rollout and recovery costs.
Start with a fixed snapshot and test revoked grants, stale jobs, malformed
schemas, unsupported model versions, resource exhaustion, duplicate delivery,
disconnects and restarts. Inspect mounts and outbound messages. Compare a
successful run with simulation under identical settings. Then evaluate CSV
and allowlisted REST snapshots, followed by recorded MQTT replay. Physical
devices, LAN security under O-005 and cloud infrastructure require separate
review. Defer orchestration and scaling decisions until those tests justify them.
