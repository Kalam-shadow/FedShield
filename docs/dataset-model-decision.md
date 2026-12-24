# Dataset and model decision

**G1 selected CIFAR-10 and MobileNetV2.** On 2026-12-19, Abdul Kalam selected CIFAR-10 after comparing image and software/network telemetry directions. On 2026-12-20 he approved the official University of Toronto Python distribution for local use with a citation to Krizhevsky (2009). Record the version, download date and checksum. Keep dataset files out of GitHub and do not redistribute the archive.

## Acquisition record

| Item | Recorded value |
|---|---|
| Source | University of Toronto, official CIFAR-10 Python archive |
| URL | `https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz` |
| Download date | 2026-12-20 |
| Expected page size | 163 MB |
| Verified archive size | 170,498,071 bytes |
| MD5 | `c58f30108f718f92721af3b95e74349a` |
| Git handling | Archive and extracted directory are under `data/`, ignored by Git |
| Redistribution | Not permitted as part of FedShield |
| Citation | Krizhevsky, A. (2009). *Learning Multiple Layers of Features from Tiny Images*. |

The page-reported archive size and MD5 were checked after download. The verified MD5 matched the official value; the original archive and extracted files remain local and must not be committed or redistributed.

## Dataset candidates for discussion

| Candidate | Evidence and fit | Risks / checks before selection |
|---|---|---|
| CIFAR-10 (image) | Official page reports 60,000 color images at 32x32, 10 classes, and a 163 MB Python archive. Balanced classes and directly fits the plan's ResNet-18/MobileNetV2 comparison. | Image classification is indirect for software-based systems. Cite the source and verify usage terms before distribution. |
| Fashion-MNIST (image) | Official repository reports 60,000 train and 10,000 test grayscale images at 28x28; its repository carries an MIT license. Very small and fast for plumbing checks. | Easier task and weak fit to software/network telemetry; verify that the dataset itself is covered by the intended terms. |
| CICIDS2017 (network telemetry) | Official dataset page describes labeled benign/attack flow CSVs with 80+ features and five days of traffic, making it more relevant to software/network systems. | The same page lists daily raw PCAP sizes totaling over 51 GB. Use flow CSVs only and a documented subset for this workstation; confirm terms, class imbalance, feature leakage, preprocessing, and split strategy. Tabular data does not naturally fit ResNet-18/MobileNetV2. |

Sources: [CIFAR-10 official dataset page](https://cave.cs.toronto.edu/kriz/cifar.html), [Fashion-MNIST official repository](https://github.com/zalandoresearch/fashion-mnist), and [CICIDS2017 official dataset page](https://www.unb.ca/cic/datasets/ids-2017.html). The CIFAR-10 page requests citation of *Learning Multiple Layers of Features from Tiny Images* (Alex Krizhevsky, 2009). The reviewed page provides no explicit license/redistribution grant; this is not a completed project-specific legal review.

## Selection rationale and remaining review

CIFAR-10 fits the approved CNN model comparison and workstation. CICIDS2017 flow CSV remains a domain-relevance alternative, but it would require a documented subset and tabular model. The approved acquisition controls above apply throughout the G3 work.

If the team later changes the primary dataset to CICIDS2017, revise the model comparison to a compact MLP (or another suitable tabular model) instead of forcing image CNNs onto tabular features. Record the scope adjustment and mentor approval. Do not mix image and telemetry data into a single experiment or claim apples-to-apples model comparisons.

## Model selection experiment

The approved plan names ResNet-18 and MobileNetV2 as candidates. On the chosen dataset and a fixed small sample:

1. Record input shape, preprocessing, trainable parameter count, model size, peak memory, and local epoch time.
2. Test Opacus module validation and a short DP training step for each candidate.
3. Record accuracy/loss only as pilot evidence; do not tune on the final test split.
4. Select one primary model based on fit, repeatability, Opacus compatibility, and resource budget. Record the decision and fallback.

Do not assume the candidate architectures fit a tabular telemetry dataset; if a telemetry dataset is chosen, approve an appropriate compact architecture as a documented scope refinement.

## Completed G1 pilot

On 2026-12-20, a CPU batch-forward pilot used official CIFAR-10 `data_batch_1` images and deterministic seed 42:

| Candidate | Parameters | Parameter storage | Mean batch-8 forward time | Opacus result |
|---|---:|---:|---:|---|
| ResNet-18 | 11,181,642 | 42.65 MiB | 0.0292 s | Passed after Opacus `GroupNorm`/BatchNorm replacement |
| MobileNetV2 | 2,236,682 | 8.53 MiB | 0.0282 s | Passed after Opacus `GroupNorm`/BatchNorm replacement |

**Primary model: MobileNetV2.** It is materially smaller and faster in this CPU pilot, and Opacus validation passed after the standard BatchNorm-to-privacy-safe replacement. This is a forward-pass/pilot decision, not a claim of trained accuracy.

## Client partition and split

- Initial integrated client count: **2** (user-confirmed).
- Train/validation/test protocol: freeze before tuning; keep test data out of model selection.
- IID vs non-IID partition and per-client sample counts: **IID baseline selected for G1**. The 45,000-example training portion is split deterministically between two clients as 22,500 / 22,500 examples; seed 42. The 5,000-example validation portion is fixed and the official 10,000-example test set remains held out. Non-IID is a later controlled comparison, not a silent default.
- Record partition seed and a manifest of counts without including private examples.

## G3 comparison subsets

The [matched comparison](g3-review.md#matched-comparison) takes the first 512 indices from each client's seeded partition. Within a seed all three settings use the same training subsets and initial weights. Seeds 42, 43 and 44 vary both initialization and partitioning. The validation set stays fixed at 5,000 images. The comparison skips test evaluation. The [G1 decision](g1-review.md) and [G2 reference](g2-review.md) are unchanged.
