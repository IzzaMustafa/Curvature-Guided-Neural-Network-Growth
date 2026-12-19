# Curvature-Guided Neural Network Growth

A PyTorch-based research project exploring whether neural networks can improve their learning capacity through curvature-guided connection growth and weight pruning.

The project implements a method for adding new neuron-to-neuron connections to an existing neural network using curvature information, and evaluates it through CIFAR-10 experiments.

## Team Members

- Izza Mustafa
- Ayesha Siddiqa
- Muhammad Awais
- Saifullah Umar

## Project Overview

Traditional neural networks use a fixed architecture during training. This project explores a more flexible approach in which new connections can be introduced between neurons in different layers.

The implemented curvature-guided growth method:

- Estimates weight curvature using a Hutchinson-based Hessian diagonal estimator.
- Identifies eligible connections between different layers.
- Adds learnable neuron-to-neuron connections.
- Initializes new connections using Kaiming initialization.
- Registers new connection weights with the optimizer so they can be trained through backpropagation.

The project also investigates how pruning existing weights, followed by connection growth, affects model performance.

## Experiments

Experiments are conducted using a fully connected Multi-Layer Perceptron (MLP) on the CIFAR-10 dataset.

The experimental configurations investigate:

- **Dense baseline:** A network trained without pruning or additional connections.
- **Growth-only:** Additional connections introduced without pruning.
- **Pruning-only / pruning with growth:** Different pruning levels combined with different connection-growth strategies.
- **Random-growth controls:** Randomly selected connections used as a comparison against curvature-guided growth.

The experiments vary pruning targets, layer-gap strategies, and random seeds.

### Experimental Setup

| Setting | Value |
|---|---|
| Dataset | CIFAR-10 |
| Model | Fully Connected MLP |
| Training epochs | 100 |
| Random seeds | 17, 23, 42 |
| Pruning targets | 30%, 50%, 70% |
| Growth strategies | Curvature-guided and random |
| Evaluation | Validation and held-out test accuracy |
| Configurations | 60 |
| Total runs | 180 |

Each configuration is evaluated across three random seeds.

## Results

The experiments show that some pruning and growth configurations achieve higher test accuracy than the dense baseline.

Selected results from the experiment summary:

| Method | Mean Test Accuracy | Difference vs. Dense |
|---|---:|---:|
| Dense baseline | 59.47% | — |
| Best curvature-guided configuration (`prune70_exactL3`) | 62.67% | +3.20 pp |
| Best random-control configuration (`random_prune70_upToL5`) | 63.10% | +3.63 pp |

*pp = percentage points.*

These results suggest that combining pruning and connection growth can be beneficial in the tested configurations. However, random-growth controls also achieve strong results, so the current experiments do not establish that curvature-guided growth consistently outperforms random growth.

**Experimental consideration:** Some random-control runs used a different batch size from other configurations. This limits the fairness of direct comparisons and should be considered when interpreting the results.

## Installation

Clone the repository:

```bash
git clone <repository-url>
cd curvature-guided-neural-network-growth
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

For GPU acceleration, install a PyTorch build compatible with your CUDA environment.

## Running the Experiments

Run the CIFAR-10 ablation script from the project root:

```bash
python src/train_cifar10_ablation.py
```

The script uses CIFAR-10 and may download the dataset if it is not already available.

Training outputs, checkpoints, and generated experiment files are stored in the configured output directory. The committed JSON files in `results/` contain the experiment records and aggregate summary.

## Technologies Used

- Python
- PyTorch
- Torchvision
- NumPy
- Jupyter Notebook
- CIFAR-10

## Project Goal

The main goal is to investigate how curvature-guided neural network growth, combined with pruning, influences learning performance compared with dense networks and random-growth controls.
