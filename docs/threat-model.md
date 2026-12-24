# Initial threat model

**Status: working baseline confirmed and signed off by Abdul Kalam on 2026-12-20.** Abdul Kalam selected an honest-but-curious aggregator and passive network observer as in scope, with malicious clients and collusion out of scope for the first prototype.

## System and assets

| Asset | Examples | Primary protection / concern |
|---|---|---|
| Raw local data | Training and validation examples | Remains on the client; never sent to the aggregator. |
| Client model updates | Gradients, weights, or deltas | Can leak information; DP and CKKS are intended to protect different aspects. Final representation is TBD. |
| Global model and aggregate | Current model, decrypted aggregate | Can still encode information about training participants; evaluate and document exposure. |
| CKKS secret key | Decryption key material | Must remain with a separate authorized decryptor; never mount or copy into the aggregator. |
| Client metadata | Identity, sample count, round, timing, resource values | May be visible to coordinator/aggregator even when update values are encrypted. |
| DP configuration/accounting | Clip norm, noise multiplier, sampling, steps, epsilon, delta | Must be recorded accurately; privacy claims are only as strong as stated assumptions. |
| Experiment artifacts | Configs, checkpoints, logs, metrics | Avoid secrets, raw records, and plaintext individual updates. |

## Roles and trust boundaries

- **Client:** stores a local partition, trains locally, applies the approved DP mechanism, and encrypts the update.
- **Aggregator:** coordinates rounds and performs supported ciphertext-only weighted aggregation. It must not possess the CKKS secret key.
- **Authorized decryptor:** separate process/role that decrypts only an aggregate and has access to the secret key. Its operator and trust relationship require team approval.
- **Network:** initial laptop test is a trusted LAN. Transport encryption/authentication is not yet specified or implemented; until tested, do not claim network-level protection.

The boundary is diagrammed in [architecture.md](architecture.md).

## Approved working adversary scope

| Adversary | Proposed status | What the prototype should address / not claim |
|---|---|---|
| Honest-but-curious aggregator | In scope (approved by Abdul Kalam) | Must not read individual plaintext updates or hold the CKKS secret key. It may still observe identities, timing, sample counts, round state, and ciphertext sizes. |
| Passive network observer | In scope (approved by Abdul Kalam) | CKKS protects encrypted update values in the aggregation path. Metadata and protocol traffic may remain visible. TLS/authentication are separate open requirements. Active network attackers are not included by this selection. |
| Compromised or malicious client | Out of scope (approved by Abdul Kalam) | No claim of poisoning, Sybil, malicious-update, or compromised-endpoint resistance. Add explicit validation and failure tests, but these are not a defense against a strategic attacker. |
| Aggregator/decryptor/client collusion | Out of scope (approved by Abdul Kalam) | A decryptor can see the aggregate, and collusion can defeat intended separation. Do not claim protection against this collusion. |
| Public internet attacker | Out of scope | The LAN demo is not production-ready and must not be exposed publicly. |

## Protection claims and limitations

1. **FL:** raw examples remain client-side. Model updates can still leak information without protections.
2. **DP:** report the adjacency/unit, sampling assumptions, clipping, noise, steps, epsilon, and delta. Do not claim a client-level guarantee if only sample-level DP is implemented.
3. **CKKS:** hides supported update values from a party lacking the secret key while performing supported approximate arithmetic. It does not hide metadata, prevent malformed or malicious inputs, ensure availability, or eliminate leakage from a decrypted aggregate.
4. **Key custody:** the aggregator must never receive the secret key. The authorized decryptor sees the aggregate; this is a trust assumption, not a cryptographic elimination of all leakage.
5. **Transport:** do not assume Docker/LAN networking is secure. Authentication, TLS, firewall policy, and client identity must be decided and verified before multi-laptop testing.
6. **Resource adaptation:** any confidence/resource-based noise scaling is a proposed heuristic until defined, justified, tested, and accounted for. It must not be presented as a stronger formal DP guarantee without analysis.

## Sign-off and remaining implementation controls

- User/approved project lead sign-off: Abdul Kalam, 2026-12-20.

- Review the [G3 record-level estimates](g3-review.md). Each run starts a separate accountant per client. Correct replay of the step counts does not establish a bound for all runs together. The same records can participate in multiple runs. Timing, plain controls, sensitivity of validation data and outputs from interrupted attempts require separate consideration before release.
- Confirm what update representation is protected by CKKS.
- Approve who operates the decryptor and what aggregate they may observe.
- Define LAN authentication/transport controls before running clients across devices.
