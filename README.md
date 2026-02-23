# Assignment-Driven Hash Learning in a Hyper-Semantic Space for On-the-Fly Category Discovery

This repository contains the official PyTorch implementation of:

> **“Assignment-Driven Hash Learning in a Hyper-Semantic Space for On-the-Fly Category Discovery”**  
> *CVPR 2025 (Camera Ready).*

Our method targets the **On-the-fly Category Discovery (OCD)** setting, where the model is trained only on a labeled support set of known classes and must dynamically discover and recognize both known and novel categories from a streaming query set.

We identify two fundamental limitations of existing hash-based OCD methods:

- **Cascading degradation from features to hash codes**, which amplifies small feature perturbations into severe hash instability and category fragmentation.
- **Monopolization of the representation space by known classes**, which squeezes novel categories into peripheral or overlapping regions, preventing distinct cluster formation.

To address these issues, we propose a **two-stage plug-and-play framework** that can be seamlessly integrated into existing OCD baselines such as SMILE and PHE.

---

## 1. Method Overview

### 1.1 Hyper-Semantic Space

We first construct a **Hyper-Semantic Space** consisting of two complementary subspaces:

1. **Derived Subspace**  
   For each known class \(c\), we build a **parent–derived prototype pair** \((P^{par}_c, P^{aug}_c)\):
   - \(P^{par}_c\): prototype of original images.
   - \(P^{aug}_c\): prototype of augmented images.

   This subspace explicitly models fine-grained **intra-class diversity** and provides a structured semantic basis for soft prototype assignments.

2. **Calibrated Subspace**  
   To prevent known classes from monopolizing the embedding space and to reserve capacity for novel categories, we synthesize **out-of-distribution (OOD)** prototypes via cross-class interpolation:

   \[
   P^{ood} = \lambda P^{par}_i + (1 - \lambda) P^{par}_j,\quad i \neq j,\; \lambda \in [0, 1].
   \]

   These interpolated prototypes define **semantically ambiguous regions** that regularize global space usage and act as a buffer for emerging unknown classes.

We further impose a margin-based separation loss \(L_{\text{OOD}}\) that pulls features towards in-distribution (ID) prototypes while pushing them away from OOD prototypes.

---

### 1.2 Assignment-Driven Hash Learning

Within the Hyper-Semantic Space, we perform **Assignment-Driven Hash Learning** composed of two key components.

#### Flexible Prototype Assignment (FPA)

- Each class maintains **\(K = 2\)** prototypes on the hypersphere.
- We model sample–prototype relations using a mixture of von Mises–Fisher (vMF) distributions and obtain **soft assignment weights** via Sinkhorn-Knopp normalization.
- FPA jointly optimizes:
  - A **soft MLE term** for intra-class compactness.
  - A **prototype contrastive term** for inter-class separation at the prototype level.

This flexible assignment mitigates the limitations of hard one-hot prototype mapping and better captures intra-class variations in OCD.

#### Binary Hash Regularization (BHR)

- We maintain **hash centers** for each class in the hash space.
- BHR encourages both continuous hash features \(h_i\) and hash centers \(c_k\) to be close to discrete binary values in \(\{-1, +1\}\):

\[
L_{\text{BHR}} = \frac{1}{KD} \sum_{k,d} \bigl\lVert\,|c_{k,d}| - 1\,\bigr\rVert
+ \frac{1}{ND} \sum_{i,d} \bigl\lVert\,|h_{i,d}| - 1\,\bigr\rVert.
\]

This regularization produces compact and discriminative hash codes that are robust to small perturbations.

---

### 1.3 Overall Objective

For the SMILE+Ours variant, the training objective is:

\[
L = L_{\text{sup}} + L_{\text{reg}}
+ \alpha L_{\text{OOD}} + \beta L_{\text{BHR}} + \gamma L_{\text{FPA}},
\]

where:

- \(L_{\text{sup}}\): supervised contrastive loss from SMILE.
- \(L_{\text{reg}}\): hash quantization regularization term from SMILE.
- \(L_{\text{OOD}}\): margin-based separation between ID and OOD prototypes.
- \(L_{\text{BHR}}\): binary hash regularization.
- \(L_{\text{FPA}}\): FPA loss (soft assignment + prototype contrastive).

Unless otherwise specified, we use:

- \(\alpha = 0.2\),
- \(\beta = 0.2\),
- \(\gamma = 0.1\),

which provide a good trade-off between hash compactness, intra-class modeling, and OOD robustness on CUB-200-2011.

---

## 2. Repository Structure

A typical structure of this repository is as follows:

```text
.
├── train_smile_camera_ready.py   # Main training & evaluation script (SMILE+Ours)
├── config.py                     # Global configuration and path settings
├── data/
│   ├── augmentations.py          # Data augmentation utilities
│   └── get_datasets.py           # Dataset loading and split generation
├── project_utils/
│   ├── general_utils.py          # init_experiment, str2bool, get_mean_lr, etc.
│   ├── cluster_utils.py          # AverageMeter and clustering utilities
│   └── cluster_and_log_utils.py  # log_accs_from_preds and evaluation metrics
├── vision_transformer.py         # ViT-B/16 backbone and HASHHead definition
├── FPA.py                        # Flexible Prototype Assignment module
└── Augmented_transformation.py   # rot_color_perm24: prototype-level augmentations
