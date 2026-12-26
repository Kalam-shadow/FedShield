# Managed Flower runtime

The optional [GridRuntime](../src/fedshield/extensions/runtimes/grid.py)
implements the existing Runtime interface. The server keeps run_round and
FlowerFedAvg. Simulation, the dashboard and [compatibility processes](processes.md)
keep their original entrypoints. This trial uses the
[Flower deployment runtime](https://flower.ai/docs/framework/how-to-run-flower-with-deployment-engine.html)
and [Grid API](https://flower.ai/docs/framework/ref-api/flwr.serverapp.Grid.html)
in pinned Flower 1.47.0. No deprecated start functions are used on the Grid path.

## Boundaries

Run only on a trusted workstation. The Compose network is internal with
no host port publishing. A local submitter bundles only the manifest and
app entrypoint. SuperLink and two SuperNodes load installed dependencies
and read-only source. Telemetry and runtime dependency installation are
off. Flower still executes submitted Python. Peers self-identify over
plaintext HTTP. Do not use private data or expose the services on a LAN.
There is no DP, HE, signed identity, durable replay ledger or Agent.

A query binds the two configured participant names to distinct node IDs
for this run. The server checks roster continuity before each round.
Grid.push_messages returns the request IDs. Grid.pull_messages filters
pending IDs. A reply must match the request, run, sender, destination,
message type and round group. The payload repeats the participant, round
and public count. Reject missing, duplicate, stale or erroneous responses,
invalid metrics and incompatible model arrays. Validate application sizes
after Flower delivery and before NumPy conversion. This cannot bound memory
already consumed by transport. The deadline is checked between Grid calls.
A blocked transport call can outlast it. The submitter also limits its wait
and checks an explicit success marker because a log stream alone can end
after a server failure.

## Reproduce the synthetic check

With the local [CPU image](environment.md) and Docker Compose, from the root
in PowerShell, use a fresh project. Keep other services off this network.

```powershell
$dc = @('compose', '-p', 'fedshield-grid-check', '-f', 'deployments/compose/grid.yaml')
docker @dc up -d
try {
    Start-Sleep -Seconds 6
    docker @dc run --rm submit
    if ($LASTEXITCODE) { throw 'Fixture failed' }
} finally { docker @dc down }
```

Require an explicit fixture pass, identical simulation metrics and the
vectors [2.5, 1.5] then [5, 4]. Run the [original process check](processes.md)
separately. It asserts the same two vectors and full participation.

## Plain model comparison

Use the [CUDA image and smoke check](environment.md#gpu-training-on-the-owners-workstation)
and prepared local CIFAR-10. Stop other GPU jobs first. Use a clean revision.
The script accepts the directory containing cifar-10-batches-py.

```powershell
.\scripts\checks\grid-training.ps1 -DataDirectory .\data
```

The offline preparer has access to the original data. It creates fresh,
disjoint 128-image snapshots for two participants and runs the original
simulation with validation only. The distributed phase mounts just one
read-only snapshot per SuperNode. SuperLink gets a separate empty output
directory and no dataset or reference files. Each client checks its local
owner tag, schema and count. The model travels as plaintext. Both clients
use the same physical GPU. This tests isolation by container mounts on one
trusted host. No independent data owners or remote machines were involved.

The [study](../src/fedshield/entrypoints/grid_training.py) fixes seed 42,
MobileNetV2 with GroupNorm, IID partitions, one epoch per round, batch 64,
learning rate 0.003 and two rounds. Both paths require deterministic CUDA
training. The server initializes and aggregates on CPU. Require identical
SHA-256 digests of ordered aggregate tensor bytes and identical ordered
participant IDs, counts and training losses after **each** round. Validation
uses the matching local model on 5,000 examples. The distributed server
does no evaluation. Timers cover different work, including validation only
locally and excluding node discovery on Grid. Do not infer a speedup.
Fresh snapshots, checkpoints, metrics and digests stay in ignored local
storage under experiments/raw. Never attach them to a PR.

## Executed checks · 2026-12-26

- The CPU Docker suite passed 163 tests and nine subtests. Standalone CKKS
  addition also passed. [Injected faults](../tests/test_grid.py) cover late
  and missing replies, roster swaps, out-of-order delivery, bad metadata,
  malformed payloads and failure before aggregation.
- Both the managed fixture and existing compatibility process check passed.
  The managed fixture also matched simulation on both rounds. With both
  SuperNodes configured as index 0 the server rejected the duplicate identity
  during discovery and the submitter exited 1.
- In a separate live fixture, stopping the second SuperNode after receipt
  of its first train request caused an incomplete-cohort timeout at the
  45-second deadline. No partial model was aggregated. The original Flower
  log stream allowed a failed run to end without a reliable pass signal.
  The final wrapper now requires the marker and the positive case passed again.
- The local [Agent design](adr-001-local-agent.md) remains a proposal. No
  laptop-to-laptop, authenticated, physical IoT, cloud or Kubernetes run.

### Model parity result

At `b9352c7`, the PowerShell check completed both CUDA training rounds on the
RTX 3050. The aggregate digests and every ordered client ID, count and
training loss agreed exactly in each round. Local validation for those
weights was 9.56% / 2.3319 in round 1 and 9.68% / 2.3197 in round 2.
This small control tests transport correctness. It provides no utility
benchmark. The simulator took 5.80 s including validation. Managed training
and aggregation took 35.50 s excluding discovery and validation. Compose
configuration inspection confirmed an internal network, no published
ports, distinct read-only client snapshots and no dataset on SuperLink.
The services and network were torn down. Flower recommended a license field
in the app manifest. No license was assigned by this experiment.

Keep Grid opt-in pending broader parity, review of the trust boundary and
O-005. The legacy compatibility transport remains limited to public vectors.
No private training was attempted over Grid.
