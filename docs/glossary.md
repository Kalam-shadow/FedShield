# Glossary

| Term | Meaning in this project |
|---|---|
| Federated learning (FL) | Collaborative model training in which clients train locally and share model updates rather than raw examples. |
| FedAvg | Federated averaging; combines client model updates, commonly weighted by each client's number of training examples. |
| Client update / delta | The model parameter change produced by one client's local training for a round. The exact representation is an open integration decision. |
| Differential privacy (DP) | A formal privacy framework; this project plans clipped gradients and calibrated noise with an accountant. The guarantee depends on the unit, sampling, mechanism, and accounting assumptions. |
| Epsilon (epsilon) / delta | Parameters reported by the DP accountant. Smaller epsilon generally indicates a stronger bound under the stated assumptions; delta is the allowed probability of exceeding that bound. |
| CKKS | An approximate-number homomorphic encryption scheme used for arithmetic on encrypted vectors; results have approximation error. |
| Homomorphic encryption (HE) | Encryption that permits supported computations on ciphertexts without first decrypting them. |
| Secret key | The CKKS key used to decrypt. It is held by the separate authorized decryptor, not the aggregator. |
| Secure aggregation | In this prototype, ciphertext-only weighted aggregation that prevents the aggregator from reading an individual plaintext update. It does not imply protection from all metadata, collusion, or malicious inputs. |
| Honest-but-curious aggregator | A server that follows the protocol but may inspect information it receives. User-confirmed as in scope; team/mentor sign-off remains pending. |
| IID / non-IID | Independent and identically distributed / statistically heterogeneous client data partitions. The primary condition is to be chosen after the pilot. |
| Run ID | Unique label joining a configuration, outputs, logs, metrics, and source commit for one experiment. |
