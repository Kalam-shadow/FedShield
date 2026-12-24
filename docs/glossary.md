# Glossary

| Term | Meaning in this project |
|---|---|
| Federated learning (FL) | Collaborative model training in which clients train locally and share model updates rather than raw examples. |
| FedAvg | Federated averaging; combines client model updates, commonly weighted by each client's number of training examples. |
| Client update / delta | The model parameter change produced by one client's local training for a round. The exact representation is an open integration decision. |
| Differential privacy (DP) | A bound on how much the output distribution can change between neighboring datasets. The fixed-noise pilot considers adding or removing one training record within one client. |
| Epsilon (ε) and delta (δ) | The probability of any output event on one neighboring dataset is bounded by exp(ε) times its probability on the other plus δ. Compare ε at a fixed δ under the same assumptions. |
| RDP accountant | Opacus tracks Rényi differential privacy costs across optimizer steps and converts them to an ε estimate at the chosen δ. FedShield uses one accountant per client per trial. |
| Noise multiplier | Ratio of Gaussian noise standard deviation on the summed gradients to the clipping norm. |
| Paired difference | For a given seed, subtract the plain result from the fixed-noise result. Accuracy differences are reported in percentage points (pp). |
| Sample SD | Standard deviation across seeds with denominator one less than the seed count. It describes variation in these runs. |
| CKKS | An approximate-number homomorphic encryption scheme used for arithmetic on encrypted vectors; results have approximation error. |
| Homomorphic encryption (HE) | Encryption that permits supported computations on ciphertexts without first decrypting them. |
| Secret key | The CKKS key used to decrypt. It is held by the separate authorized decryptor, not the aggregator. |
| Secure aggregation | In this prototype, ciphertext-only weighted aggregation that prevents the aggregator from reading an individual plaintext update. It does not imply protection from all metadata, collusion, or malicious inputs. |
| Honest-but-curious aggregator | A server that follows the protocol but may inspect information it receives. Approved as in scope by Abdul Kalam on 2026-12-20. |
| IID / non-IID | Independent and identically distributed / statistically heterogeneous client data partitions. FedShield uses a seeded random IID split for G2 and G3. |
| Run ID | Unique label joining a configuration, outputs, logs, metrics, and source commit for one experiment. |
