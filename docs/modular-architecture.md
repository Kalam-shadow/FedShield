# FedShield module migration

## Scope and baseline

The starting point was dev `bc07378`, after PRs #21 and #22. The original
coordinator already accepted a runtime and aggregator. No static import cycle was
found. The simulator still chose concrete components inline. The local participant
imported gallery code and the distributed transport also owned the fixture server.
That made transport changes affect training and reporting imports.

### Before

```mermaid
flowchart LR
    CLI[Scripts and dashboard] --> S[simulation.py]
    S --> F[federation.py]
    S --> P[providers.py and privacy.py]
    F --> G[predictions.py]
    F --> A[flower.py]
    S --> C[core.py]
    D[distributed.py and fixture] --> C
    D --> A
```

### After

```mermaid
flowchart LR
    E[Study commands] --> S[Simulation entrypoint]
    S --> X[Study metrics and gallery]
    S --> T[Dataset, model and training extensions]
    S --> L[Local runtime]
    H[Client and coordinator entrypoints] --> R[Flower transport]
    H --> A[FedAvg adapter]
    S --> A
    S --> C[Round coordinator]
    H --> C
    T --> P[Contracts and types]
    L --> P
    R --> P
    A --> P
    C --> P
```

Arrows show dependencies. At execution time the coordinator calls
`Runtime.collect`, validates the complete cohort and passes ordered updates to
`Aggregator.aggregate`. A client receives a round request through its installed
participant implementation. There is no network dependency in that contract.

## File map and extension rules

Paths in the first eight rows are relative to `src/fedshield`.

| Original | Current owner | Compatibility and change boundary |
| --- | --- | --- |
| core.py | core/contracts.py, types.py, coordinator.py, exceptions.py | Existing imports through core/__init__.py. InvalidRound is a ValueError. |
| providers.py, data.py, CifarDataset | core/contracts.py, extensions/datasets/{partition,cifar10}.py | Explicit provider objects, seeded partitioning and source-specific loading. |
| model.py | extensions/models/{mobilenet,pytorch}.py | Classifier factory separate from parameter and checkpoint handling. |
| training.py, federation.py | extensions/training/{pytorch,client}.py and extensions/runtimes/simulation.py | Prediction inference stays with PyTorch. The original single-round helper remains callable. |
| privacy.py | extensions/privacy/opacus.py | A fresh fixed trainer and cumulative accountant per participant. |
| flower.py, distributed.py | extensions/aggregation/fedavg.py, extensions/runtimes/flower.py, entrypoints/fixture.py | Fixture defaults and server wiring stay out of the runtime. |
| simulation.py | entrypoints/simulation.py | Inject models, datasets and training and aggregation strategies here. |
| comparison.py, results.py, predictions.py, plot.py | experiments/ plus metrics.py and controls.py | Study validation, reporting and CIFAR gallery stay outside the transport. |
| scripts/baseline_run.py, coordinator.py, client.py | fedshield.entrypoints.baseline, coordinator, client | Old commands delegate to the same main functions as `python -m fedshield.entrypoints.<module>`. |
| Study and check scripts | scripts/experiments/ and scripts/checks/ | Original paths remain wrappers. Fixed paths still resolve from the repository root. |
| compose.flower.yaml | deployments/compose/flower.yaml | Root include preserves the one-host command. No published ports. |

- Core accepts the standard library and NumPy for the existing dense array
  contract. It knows no backend, config loader, transport or deployment.
  [Boundary tests](../tests/contracts/test_boundaries.py) check static imports,
  extension direction and module cycles. Dynamic code loading is outside this check.
- Extensions may use other extensions, core contracts and shared settings.
  The plain participant and Opacus share the same optimizer implementation.
  Neither runtime imports experiments or entrypoints. Study runners can call the
  application. The academic simulation assembles an optional CIFAR gallery.
- The [composition root](../src/fedshield/entrypoints/simulation.py) accepts
  trusted `DatasetProvider`, `ModelProvider` and `Strategies` objects. The CLI
  registers only the approved pair by default. Names in YAML must match the
  supplied pair. No dynamic discovery or module paths. A separate registry would
  duplicate the current explicit selection. Keep study commands pinned.
- Supply a new aggregator factory or plain trainer as shown in the
  [contract test](../tests/contracts/test_strategies.py). A privacy factory
  receives fixed settings and the declared schedule for each client. An adaptive
  release needs new accounting and review. A ciphertext transport would need a
  distinct payload contract and validation before this dense coordinator could
  support it. The standalone CKKS check is still separate.
- Existing public Python imports remain available through compatibility modules.
  Patch concrete implementation modules in tests. Historical configurations,
  lock files, dashboard assets, host-only dashboard server, root Dockerfiles and
  rehearsal command keep their paths. Installed runtime modules avoid an extra
  scripts/runtime wrapper layer. Existing tests keep their paths. Future
  packages are deferred until they own real behavior.

## Future local Agent and connectors

These are proposed responsibilities. No Agent or connector runs today.

1. Register a participant identity and supported model, schema, runtime and
   resource limits through an authenticated channel. Authorize each signed job
   against a local policy and installed implementations. Clients supply an
   authorized source. They do not supply executable training code.
2. Let an ingestion adapter freeze a bounded local snapshot for a requested
   schema and window. Validate types, consent, permissions, labels, timestamps,
   counts and split isolation before handing the snapshot to a dataset provider.
   CSV uses an authorized local file, REST uses scoped credentials and stable
   pagination, MQTT uses a bounded buffer, event IDs and a declared cutoff.
   Credentials and raw data stay local. A trusted gateway may train for constrained
   devices only if the gateway is explicitly inside the participant boundary.
3. Admit work only within the local resource quota and reviewed privacy scope.
   Track accepted, running, committed, failed and cancelled jobs by stable IDs.
   Persist privacy reservations and release state before transmission. On crash
   or duplicate delivery reconcile the ledger before retrying. Fail closed on
   unknown spend. The existing in-memory accountant cannot provide this recovery.
4. Send only authorized updates and metadata. Keep the CKKS secret key outside
   the coordinator. Review identity, TLS, firewall, timeout, replay and recovery
   controls before leaving loopback or isolated Compose.

## Deployment and priorities

The same client and server modules run in the pinned Linux environment and
Compose. Hostnames and process launch belong to entrypoints and deployment
configuration. Mixed host/container and trusted LAN use would require explicit
address mapping and authenticated endpoints. Remote hosts and EC2 would supply
private networking, workload identity and durable storage. Minikube and Kubernetes
would also need stable participant identities, protected volumes and job restart
rules. These environments are unverified.

1. Exercise [managed Flower messages](processes.md#flower-evaluation-and-decision)
   with the existing vector fixture. Test correlation, dropped replies and
   timeouts before considering real distributed training.
2. Compare a plain GPU round with local simulation under reviewed data ownership
   and message limits. Keep the local demo available independently.
3. Review Agent policy and durable state before connectors. Review LAN and cloud
   deployments separately. No deployment, privacy claim or gate follows from this move.

## Regression evidence · 2026-12-26

| Revision | Python 3.11 CPU pytest | Additional subtests | Replays, demo, processes, Compose, dashboard, CKKS, CUDA |
| --- | ---: | ---: | --- |
| bc07378 · baseline | 111 | 9 | Passed |
| c050c84 · core | 112 | 9 | Passed |
| 2b16d69 · extensions and composition | 116 | 9 | Passed |
| 993e142 · commands and deployment | 126 | 9 | Passed |
| PR #23 · replication type fix and command regressions | 129 | 9 | Passed |

The checks used a read-only checkout and network-disabled Docker except for the
internal Compose network. Each stage ran the complete suite including the contract
checks available at that revision. Commands and acceptance checks follow.

- `python -m pytest -q -p no:cacheprovider` and `python scripts/smoke_test.py`.
  Existing synthetic three-client and fixed accounting tests passed.
- Read-only G3 matched and G4 fixed GPU replay with `compare` and `comparison_svg`.
  Parsed JSON and SVG text matched the saved reports at every stage.
- `python scripts/baseline_run.py --rounds 1 --samples-per-client 128 --epochs 1 --show-predictions --output-dir /tmp/demo`.
  Two CPU threads, 9.58% validation and 9.89% test throughout. Ordered model tensor
  bytes and sorted gallery JSON had identical SHA-256 digests at all stages.
  This is a small presentation regression, separate from model selection.
- `python scripts/check_processes.py` and `docker compose -p <fresh-name> -f compose.flower.yaml up --abort-on-container-failure`.
  Two verified weighted rounds, three zero exits and project teardown each time.
  `python scripts/dashboard.py` served the home page and JSON state on loopback.
- `python scripts/cuda_smoke.py` in the CUDA image passed the RTX 3050 matrix
  check and one synthetic Opacus update. No new study training.
- After the move, `python scripts/learning_report.py` replayed the four read-only
  study mounts and `scripts/review-demo.ps1 -Rounds 1` passed with default CPU
  threading (9.48% validation). The dashboard uses the original wrapper paths.

The PR's initial SonarCloud analysis flagged three related type issues when
inferring the result of dataclass replacement. Replication now constructs an
ExperimentConfig from the original values with only seed and cohort size
overridden. A regression test compares all six calls with the previous settings.
SonarCloud reported zero new lines to cover. A separate coverage.py 7.10.7
image measured pytest execution of changed statements using the added lines
from `git diff --no-renames -U0 origin/dev -- src scripts`. Results were
878/959 (91.55%) under src and 188/411 (45.74%) under scripts. This measurement
excludes the separate process, CUDA, replay and dashboard smoke commands.
The tracked-file CPU image also passed tests, CKKS and loopback without any
checkout mount at the commands and deployment stage.

No full G2 retraining, managed networked Grid trial, native Windows trainer,
multi-host test, real device or cloud execution. See [architecture progress](architecture-progress.md).
