# Dataset and model decision

**Status: primary dataset selected; model and partition still open.** On 2026-12-19, the user selected CIFAR-10 as the primary dataset after comparing image and software/network telemetry directions. The user approved benchmarking ResNet-18 and MobileNetV2 on CIFAR-10. The official page requests citation of the dataset report, but no explicit license/redistribution terms were found on the reviewed page. Confirm intended academic use with the project owner/mentor before downloading; do not redistribute the dataset. Do not claim G1 approval until the model pilot, partition plan, and required reviews are complete.

## Dataset candidates for discussion

| Candidate | Evidence and fit | Risks / checks before selection |
|---|---|---|
| CIFAR-10 (image) | Official page reports 60,000 color images at 32x32, 10 classes, and a 163 MB Python archive. Balanced classes and directly fits the plan's ResNet-18/MobileNetV2 comparison. | Image classification is indirect for software-based systems. Cite the source and verify usage terms before distribution. |
| Fashion-MNIST (image) | Official repository reports 60,000 train and 10,000 test grayscale images at 28x28; its repository carries an MIT license. Very small and fast for plumbing checks. | Easier task and weak fit to software/network telemetry; verify that the dataset itself is covered by the intended terms. |
| CICIDS2017 (network telemetry) | Official dataset page describes labeled benign/attack flow CSVs with 80+ features and five days of traffic, making it more relevant to software/network systems. | The same page lists daily raw PCAP sizes totaling over 51 GB. Use flow CSVs only and a documented subset for this workstation; confirm terms, class imbalance, feature leakage, preprocessing, and split strategy. Tabular data does not naturally fit ResNet-18/MobileNetV2. |

Sources: [CIFAR-10 official dataset page](https://cave.cs.toronto.edu/kriz/cifar.html), [Fashion-MNIST official repository](https://github.com/zalandoresearch/fashion-mnist), and [CICIDS2017 official dataset page](https://www.unb.ca/cic/datasets/ids-2017.html). The CIFAR-10 page requests citation of *Learning Multiple Layers of Features from Tiny Images* (Alex Krizhevsky, 2009). The reviewed page provides no explicit license/redistribution grant; this is not a completed project-specific legal review.

## Selection rationale and remaining review

The user selected **CIFAR-10 as the primary prototype dataset** because it fits the approved CNN model comparison and inspected workstation. CICIDS2017 flow CSV remains a domain-relevance alternative, but it would require a documented subset and tabular model. The source citation is recorded above; usage/redistribution terms remain for the project owner/mentor to confirm before acquisition.

If the team later changes the primary dataset to CICIDS2017, revise the model comparison to a compact MLP (or another suitable tabular model) instead of forcing image CNNs onto tabular features. Record the scope adjustment and mentor approval. Do not mix image and telemetry data into a single experiment or claim apples-to-apples model comparisons.

## Model selection experiment

The approved plan names ResNet-18 and MobileNetV2 as candidates. On the chosen dataset and a fixed small sample:

1. Record input shape, preprocessing, trainable parameter count, model size, peak memory, and local epoch time.
2. Test Opacus module validation and a short DP training step for each candidate.
3. Record accuracy/loss only as pilot evidence; do not tune on the final test split.
4. Select one primary model based on fit, repeatability, Opacus compatibility, and resource budget. Record the decision and fallback.

Do not assume the candidate architectures fit a tabular telemetry dataset; if a telemetry dataset is chosen, approve an appropriate compact architecture as a documented scope refinement.

## Client partition and split

- Initial integrated client count: **2** (user-confirmed).
- Train/validation/test protocol: freeze before tuning; keep test data out of model selection.
- IID vs non-IID partition and per-client sample counts: **TBD after pilot**.
- Record partition seed and a manifest of counts without including private examples.

## Required decision record

Before passing G1, record CIFAR-10 source/terms review, preprocessing, fixed split, primary model and pilot results, client partition plan, and approval date/owner.
