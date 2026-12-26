# FedShield architecture

Start with the [module map](modular-architecture.md) for dependency direction,
extension points, future Agent responsibilities and migration evidence.

## Working simulation

The [CLI](../scripts/baseline_run.py) reads an [experiment configuration](../configs/simulation.yaml). The [simulation](../src/fedshield/entrypoints/simulation.py) creates the global model and a fixed CIFAR-10 subset per participant. Each participant uses the installed MobileNetV2 trainer. All participants share a Python process. Separate data subsets provide reproducibility but do not enforce isolation.

1. The [coordinator](../src/fedshield/core/coordinator.py) sends the current parameters and round number through the runtime interface.
2. The [local runtime](../src/fedshield/extensions/runtimes/simulation.py) trains each participant sequentially. Its response includes the participant ID, round, plaintext model parameters, sample count and duration. Plain training reports local loss. The [fixed-noise trainer](../src/fedshield/extensions/privacy/opacus.py) reports cumulative accounting and withholds training loss.
3. The coordinator requires one compatible response per participant. Missing, repeated, unexpected or stale responses stop the round before aggregation. There is no retry or partial participation policy.
4. The [Flower adapter](../src/fedshield/extensions/aggregation/fedavg.py) runs example-weighted FedAvg. The simulation applies the result, evaluates it and records the settings and metrics. Final gallery predictions use participant methods on the shared validation images.

## Local dataset and model providers

The [providers](../src/fedshield/core/contracts.py) are trusted Python factories. Call `run_simulation` with `dataset_provider=` and `model_provider=` to substitute either one. Names must match the experiment configuration. The CLI and matched studies use the built-in CIFAR-10 and MobileNetV2 pair. Configuration cannot import code.

- A dataset loader receives the test-evaluation flag and returns the training population size, a factory for a local dataset given partition indices, validation data and an optional test split. The simulator owns seeded IID partitioning and checks the population, the privacy delta limit and each client count. The provider owns split isolation and must return only the requested examples. The built-in loader still reads the CIFAR-10 files, including the test batch. Validation-only runs omit test evaluation.
- A model factory creates a fresh PyTorch classifier for the global model and each participant. It must accept the dataset's inputs and produce class logits with compatible floating-point state across instances. DP requires an Opacus-compatible model. The original checkpoint name stays in use for MobileNetV2. Custom model providers save to `model-fedavg-final.pt`.
- The [synthetic example](../tests/test_simulation.py) replaces both factories for a two-feature classifier. The gallery is specific to CIFAR-10. The matched report still assumes the original split and model. Substituting a provider requires separate evidence before making comparisons.

The [independent process check](processes.md) runs a coordinator and two clients
on one host using synthetic updates and the same round contract. It leaves the
simulation and its CLI unchanged. See [architecture progress](architecture-progress.md)
for the implementation milestones, supported runtime proposal and outstanding
integration work. Multi-host and physical IoT testing remain unverified.

## Matched runs

The [comparison runner](../src/fedshield/experiments/comparison.py) expands a [plan](../configs/dp-comparison.yaml) into one plain run and two fixed-noise runs per seed. Each starts from new model and accountant state. The simulator evaluates only validation images in this mode. The dashboard and original pilot retain their evaluation paths.

The runner writes each attempt to a separate directory and gives it its final name after the last checkpoint and result file are written. The [report reader](../src/fedshield/experiments/results.py) verifies the complete matrix and replays each declared schedule through a fresh RDP accountant. An interrupted attempt is excluded. See [recovery](first-run.md#matched-privacy-comparison).

## Development sequence

| Step | Evidence to collect |
| --- | --- |
| Local simulation | Reproduce G2, check identical model and gallery outputs on a small run, then exercise a third participant. |
| Fixed-noise training for G3 | Review the [repeated comparison](g3-review.md) with per-participant accounting and matched plain training. |
| Encrypted aggregation | Use a separate ciphertext representation and compatible aggregation path. Compare with the plaintext weighted sum at a declared tolerance. |
| Separate processes | Evaluate a Flower runtime with one coordinator and two clients under Docker Compose. Verify round and model agreement, local data ownership, authentication and transport before the trusted LAN trial. |

Keep training code installed locally. A future agent could accept a declarative experiment, check local participation and resource policies, and supply a compatible local data snapshot. REST, CSV, MQTT, cloud provisioning and Kubernetes are proposals outside this first implementation. No agent or remote execution is active.

## Planned privacy architecture

The following diagram describes the target system. Training currently uses plaintext updates. The standalone CKKS arithmetic check does not protect a training round.

```mermaid
flowchart LR
    subgraph C1[Client 1]
        D1[Local data partition]
        T1[Local training]
        P1[DP clipping and noise]
        E1[CKKS encryption]
        D1 --> T1 --> P1 --> E1
    end
    subgraph C2[Client 2 or more]
        D2[Local data partition]
        T2[Local training]
        P2[DP clipping and noise]
        E2[CKKS encryption]
        D2 --> T2 --> P2 --> E2
    end
    E1 --> A[Aggregator: ciphertext-only weighted sum]
    E2 --> A
    A --> X[Encrypted aggregate]
    X --> K[Authorized decryptor: separate process]
    K --> G[Apply aggregate and publish next global model]
    G --> T1
    G --> T2
```

## Round flow

1. The coordinator distributes the current global model and round configuration.
2. Each client trains on its local partition with the configured DP mechanism during optimization.
3. The client creates a model update and records accountant inputs and results.
4. The client encodes and encrypts the update with CKKS.
5. The aggregator validates round/client metadata and performs only supported weighted arithmetic on ciphertexts.
6. A separate authorized decryptor decrypts the aggregate, never an individual update. The aggregate is applied to form the next global model.
7. The next model is redistributed. Metrics and logs must not contain raw examples or secret material.

## Trust boundaries

- **Client boundary:** raw examples and local training remain client-side. Client identity and metadata may still be visible to the coordinator.
- **Network boundary:** the initial laptop test is limited to a trusted LAN. Transport encryption/authentication is an open implementation decision; do not claim the network is protected until it is implemented and verified.
- **Aggregator boundary:** receives encrypted update payloads and permitted metadata; must not receive the CKKS secret key.
- **Decryptor boundary:** separate process/role receives the encrypted aggregate only and holds the secret key. Its operator and trust assumptions must be recorded.

## Integration boundary

The HE proof starts with a small numeric vector. The team must approve how model updates are represented (full update, selected tensors, or a compact vector) and what precision tolerance is acceptable before integration. Do not imply that CKKS can efficiently encrypt and aggregate an entire neural-network model until measured.
