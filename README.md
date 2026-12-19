# Curvature-Guided Neural Network Growth

## Overview

This project investigates curvature-guided neural network growth using a Multi-Layer Perceptron (MLP) trained on the CIFAR-10 dataset.

The main objective is to evaluate whether adding learnable skip connections between non-adjacent layers, guided by weight curvature, can improve model performance compared with a baseline network.

The project also explores pruning and growth combinations through additional experiments.

## Project Objectives

- Implement curvature-guided connections between neurons in different layers.
- Compare a baseline MLP with a curvature-guided growth model.
- Evaluate performance using multiple random seeds.
- Investigate the effects of combining network pruning and growth.
- Document experimental settings and results.

## Methodology

### 1. Baseline vs. Curvature-Guided Growth

Two models are compared:

- **Baseline:** A standard MLP without additional growth connections.
- **Growth Model:** An MLP that adds learnable skip connections using curvature-guided selection.

Both models use matched initializations and train/validation splits for a fair comparison.

### 2. Curvature-Guided Growth

The `CurvatureGrowth` implementation:

- Estimates weight curvature using Hessian-vector products.
- Identifies suitable connections between non-adjacent layers.
- Adds new learnable connections to the network.
- Initializes new connection weights and registers them with the optimizer.

The implementation uses forward hooks to add connections without structurally modifying the original model.

### 3. Pruning and Growth Experiments

An additional notebook investigates different pruning and growth configurations.

It compares dense training, growth-only configurations, pruning-only configurations, and combinations of pruning with growth.

## Experimental Setup

| Setting | Value |
|---|---|
| Dataset | CIFAR-10 |
| Model | Multi-Layer Perceptron (MLP) |
| Epochs | 100 |
| Batch size | 256 |
| Learning rate | 0.001 |
| Weight decay | 0.0001 |
| Random seeds | 17, 23, 42 |
| Validation fraction | 10% |
| Maximum new edges | 2,000 |

The baseline and growth models use matched random seeds to support a fair comparison.

## Results

### Baseline vs. Growth Model

The following results summarize the experiments across three random seeds.

| Seed | Baseline Accuracy | Growth Accuracy | Improvement |
|---|---:|---:|---:|
| 17 | 54.75% | 56.32% | +1.57 pp |
| 23 | 54.21% | 56.35% | +2.14 pp |
| 42 | 54.86% | 55.95% | +1.09 pp |
| **Mean improvement** | | | **+1.60 pp** |

The growth model achieved an average accuracy improvement of **1.60 percentage points** across the three seeds.

These results indicate an improvement in the reported experiments; further experiments would be needed to establish how consistently the approach generalizes.

Detailed results are available in `results/summary.json`.

## Installation

Clone the repository:

```bash
git clone <repository-url>
cd curvature-guided-neural-network-growth
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Running the Project

### Baseline vs. Growth Experiment

Run the training script from the repository root:

```bash
python src/train_mlp_cifar10.py
```

The CIFAR-10 dataset will be downloaded or accessed through the configured data directory. Training outputs are saved in the configured output directory.

### Notebooks

Open the notebooks in Jupyter Notebook or Google Colab.

The `ann-pbl-shortened-grid-search.ipynb` notebook was configured for Kaggle paths. If running it outside Kaggle, update its dataset and output paths accordingly.

## Limitations

- Experiments are conducted on CIFAR-10 using an MLP architecture.
- Results are based on three random seeds for the baseline-versus-growth comparison.
- CUDA scatter-add operations may introduce some nondeterminism.
- Results from the pruning and growth experiments depend on the configurations and runs completed.

## Technologies Used

- Python
- PyTorch
- Torchvision
- NumPy
- Pandas
- Jupyter Notebook
