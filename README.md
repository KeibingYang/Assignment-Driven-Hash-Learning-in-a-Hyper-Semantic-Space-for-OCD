# Assignment-Driven Hash Learning in a Hyper-Semantic Space for On-the-Fly Category Discovery

This repository provides the official implementation of **Assignment-Driven Hash Learning in a Hyper-Semantic Space for On-the-Fly Category Discovery**.

<p align="center">
  <img src="pipeline-final.png" width="800"/>
</p>

## Overview

**On-the-Fly Category Discovery (OCD)** aims to recognize both known categories and emerging novel categories from streaming data, given supervision from only a limited set of labelled classes. In this setting, the model must preserve discrimination on known classes while retaining enough flexibility to separate previously unseen categories.

Existing hash-based OCD methods often suffer from two coupled issues:

- **Feature-to-hash degradation**, where small perturbations in feature space are amplified after binarization and lead to unstable category assignments.
- **Representation-space monopolization by known classes**, where known categories occupy most of the embedding space and leave insufficient room for emerging novel categories.

To address these limitations, we introduce a two-stage framework that can be integrated into the existing SMILE-style training pipeline with minimal structural changes.

## Method

### 1. Hyper-Semantic Space

We first construct a **Hyper-Semantic Space** with two complementary subspaces:

- **Derived Subspace**: for each known class, we build prototype pairs from original and augmented samples to model intra-class diversity.
- **Calibrated Subspace**: we synthesize interpolated OOD prototypes across classes to regularize the global feature layout and reserve space for novel categories.

This stage provides a more stable semantic structure before the hash learning stage.

### 2. Assignment-Driven Hash Learning

On top of the Hyper-Semantic Space, we perform assignment-driven hash optimization with two main components:

- **Flexible Prototype Assignment (FPA)** for soft prototype-based assignment and improved class separation.
- **Binary Hash Regularization (BHR)** for constraining continuous hash features and class centers toward compact binary representations.

Together, these modules improve both representational stability and novel-category discoverability while preserving the original training workflow.

## Requirements

- Python 3.8
- CUDA 10.2
- PyTorch 1.10.0
- torchvision 0.11.1

## Dataset Preparation

All dataset roots, split paths, pretrained weights, and experiment output paths should be configured in:

```python
config.py
```

The repository keeps the existing dataset-loading structure under `data/`. Please prepare the datasets according to the paths expected by the corresponding dataset scripts.

## Data & Pre-trained Weights

You may refer to this [repo](https://github.com/sgvaze/generalized-category-discovery) to download the datasets and pre-trained model weights, as this codebase follows the general setup used in **Generalized Category Discovery**.

## Training

A minimal training example is provided in:

```bash
bash train.sh
```

You can also run the main entry directly:

```bash
python train_smile.py --dataset_name cub --base_model vit_dino
```

For other datasets, update the dataset-related arguments and make sure the corresponding paths in `config.py` are set correctly.

## Repository Structure

```text
.
├── train_smile.py              # Main training and evaluation entry
├── train.sh                    # Minimal training example
├── config.py                   # Dataset roots, pretrained weights, output paths
├── data/                       # Dataset definitions and split utilities
├── project_utils/              # Logging, evaluation, and helper utilities
├── vision_transformer.py       # Vision Transformer backbone and related modules
├── FPA.py                      # Flexible Prototype Assignment module
├── PHE.py                      # Hash-related components
└── Augmented_transformation.py # Prototype augmentation utilities
```
