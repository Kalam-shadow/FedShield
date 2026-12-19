# Initial architecture

This is the bounded architecture for the prototype. Dataset, model, transport security, and final update representation remain open until their decision points.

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
2. Each client trains on its local partition and creates a model update.
3. The client applies the configured DP mechanism and records accountant inputs/results.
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
