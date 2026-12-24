# Curvature-Guided Neural Network Growth

A PyTorch-based research project investigating whether curvature information can guide the structural growth of neural networks through the addition of neuron-to-neuron skip connections, and how connection growth interacts with weight pruning.

The project introduces a curvature-similarity-based connection selection mechanism using Hessian diagonal estimates and evaluates its effectiveness against random-growth controls on CIFAR-10.

## Team Members

- Izza Mustafa Jadoon
- Ayesha Siddiqa
- Muhammad Awais
- Saifullah Umar

## Project Overview

Traditional neural networks generally maintain a fixed architecture throughout training. Their weights are updated through backpropagation, but their connection structures typically remain unchanged.

This project investigates **structural plasticity in neural networks** by introducing new trainable connections between neurons in non-adjacent layers during training.

The proposed curvature-guided growth mechanism:

- Estimates weight curvature using a Hutchinson-based Hessian diagonal estimator.
- Identifies eligible weights across non-adjacent layers.
- Pairs weights based on the similarity of their estimated Hessian-diagonal values.
- Converts selected pairs into new neuron-to-neuron skip connections.
- Initializes new connection weights using scaled Kaiming initialization.
- Integrates newly created parameters with the optimizer for subsequent backpropagation.

An additional objective is to investigate whether pruning existing network weights before introducing new connections can preserve or improve classification performance.

**Important distinction:** The proposed selection mechanism uses similarity between curvature values, rather than selecting connections simply because they have high curvature.

## Research Objectives

1. Implement curvature-guided neural network connection growth.
2. Estimate weight curvature using Hessian diagonal approximations.
3. Introduce new trainable connections between non-adjacent network layers.
4. Investigate the effects of magnitude-based weight pruning.
5. Compare curvature-guided growth against random-growth controls.
6. Evaluate different pruning levels and layer-gap strategies.
7. Analyze experimental outcomes across multiple random seeds.

## Methodology

### 1. Curvature Estimation

The project estimates the diagonal of the Hessian using Hutchinson's method.

Instead of explicitly constructing the full Hessian matrix, the implementation uses random Rademacher vectors and Hessian-vector products to approximate individual weight-curvature values.

Each growth event uses:
- Two batches of 16 training images.
- Two random Hutchinson probes.

### 2. Connection Selection

The proposed method identifies new connections through the following procedure:

1. Estimate Hessian-diagonal values for eligible network weights.
2. Sort eligible weights according to their estimated curvature values.
3. Pair each weight with the closest curvature-value match in an allowed non-adjacent layer.
4. Convert the paired weights into directed neuron-to-neuron connections.
5. Remove duplicate connections and connections that already exist.
6. Uniformly sample up to 2,000 candidates when the candidate pool exceeds the limit.

The resulting connections create additional information pathways across intermediate network layers.

### 3. Connection Initialization

New connection weights are initialized using Kaiming initialization based on the enlarged fan-in of the destination neuron.

The initialization is scaled by 0.01 using the script defaults.

New weights initially receive ten times the base learning rate, which decays to the base learning rate over ten epochs.

### 4. Optimizer Integration

New connections introduce additional trainable parameters.

The implementation registers these parameters with the optimizer, allowing them to participate in backpropagation and subsequent optimization steps.

### 5. Pruning and Growth

The project investigates different combinations of magnitude-based pruning and connection growth.

Pruning is applied per layer using a cubic schedule up to epoch 75.

Growth introduces up to 2,000 new connections per epoch over the same 75 epochs, allowing a maximum of 150,000 added connections per run.

## Experimental Setup

| Setting | Configuration |
|---|---|
| Dataset | CIFAR-10 |
| Architecture | Fully Connected MLP |
| Hidden-layer architecture | 3072-1024-768-512-384-256 |
| Classifier | 10 output classes |
| Framework | PyTorch |
| Optimizer | AdamW |
| Base learning rate | 0.001 |
| Weight decay | 0.0001 |
| Training epochs | 100 |
| Random seeds | 17, 23, 42 |
| Pruning targets | 0%, 30%, 50%, 70% |
| Growth methods | Curvature-guided and random |
| Layer-gap strategies | Seven |
| Configurations | 60 |
| Total experimental runs | 180 |

Each configuration is evaluated across three random seeds.

The network contains approximately 4.62 million hidden-layer weights before pruning.

The experimental evaluation uses:
- Random crop and horizontal flip augmentation.
- A 10% validation split from the training data.
- Learning-rate halving on validation plateaus.
- Best-validation-epoch test accuracy.
- Mean and sample standard deviation across random seeds.

## Experimental Approaches

The experiments investigate five principal approaches.

**1. Dense Baseline**

The original MLP is trained without pruning or additional connections.

**2. Growth-Only**

New connections are introduced without pruning the existing network weights.

**3. Pruning-Only**

Existing weights are removed using different magnitude-based pruning targets without introducing additional connections.

**4. Pruning with Curvature-Guided Growth**

Existing weights are pruned, followed by the introduction of connections selected using Hessian-diagonal similarity.

**5. Random-Growth Control**

New connections are selected randomly, providing a comparison against the proposed curvature-guided selection mechanism.

The growth experiments investigate seven layer-gap strategies:

- ≤L+2
- ≤L+3
- ≤L+4
- ≤L+5
- L+3
- L+4
- L+5

Here, cumulative gap strategies allow connections across multiple eligible layer distances, while exact-gap strategies restrict connections to a particular layer distance.

## Results

### Overall Comparison

The following table summarizes the mean test accuracy across experimental configurations.

| Method | Mean Test Accuracy | Gain over Dense |
|---|---:|---:|
| Dense baseline | 59.47% | — |
| Pruning only | 59.47% | 0.00 pp |
| Curvature-guided growth | 61.88% | +2.41 pp |
| Random growth | 61.71% | +2.24 pp |

**Key finding:** All 168 growth runs outperformed their corresponding no-growth runs with the same seed and pruning level.

The average improvement from introducing additional connections was approximately 2.33 percentage points.

### Effect of Pruning

Pruning alone did not measurably reduce classification accuracy.

| Pruning Target | Test Accuracy |
|---|---:|
| Dense baseline (0%) | 59.47% |
| 30% | 59.39% |
| 50% | 59.28% |
| 70% | 59.74% |

When combined with growth, performance generally improved as the pruning target increased.

This suggests that the investigated MLP can tolerate substantial removal of its original hidden-layer weights when additional connections are introduced.

### Curvature-Guided versus Random Growth

The comparison between the two growth mechanisms is an important part of this investigation.

Random-growth experiments with seed 23 used a batch size of 768, whereas the corresponding curvature-guided experiments used 256.

Consequently, the fairest comparison uses seeds 17 and 42, where both methods share the same batch size.

| Comparison | Pairs | Mean Difference (Curvature − Random) |
|---|---:|---:|
| All layer-gap strategies | 56 | +0.06 pp |
| Excluding ≤L+5 | 48 | +0.24 pp |
| ≤L+5 only | 8 | −1.00 pp |

Curvature-guided growth was ahead in 31 of the 56 equal-batch-size comparisons.

Although curvature-guided growth showed a small advantage in some configurations, the overall difference was too small and inconsistent to establish a reliable advantage over random selection.

### Best Configurations

The best configuration of each experimental category was selected using mean validation accuracy rather than test accuracy.

| Method | Configuration | Validation Accuracy | Test Accuracy |
|---|---|---:|---:|
| Dense baseline | dense | 60.34% | 59.47 ± 0.16% |
| Pruning only | prune70 | 60.58% | 59.74 ± 0.50% |
| Curvature-guided | prune70_upToL4 | 64.08% | 62.49 ± 0.55% |
| Random growth | random_prune70_upToL5 | 64.19% | 63.10 ± 0.36% |

The best curvature-guided configuration achieved a 3.02 percentage-point improvement over the dense baseline.

The best random-growth configuration achieved a 3.63 percentage-point improvement.

A curvature-guided configuration, `prune70_exactL3`, achieved 62.67% test accuracy, but it was not selected as the headline result because its validation accuracy was lower.

### Model Connectivity

The best growth configurations also demonstrate that higher accuracy can be achieved with substantially fewer active connections.

With 70% pruning and 150,000 additional connections, approximately 1.54 million connections remained active, compared with approximately 4.62 million hidden-layer connections in the dense network.

This represents approximately one-third of the original active connection count.

However, the implementation uses masked dense matrices. Therefore, this reduction in active connections does not establish a corresponding reduction in actual memory consumption or training time.

## Discussion and Key Findings

The experimental findings support several observations:

1. **Connection growth improves learning performance.** Both curvature-guided and random growth consistently outperform their corresponding no-growth configurations.
2. **The network tolerates substantial pruning.** Removing up to 70% of hidden-layer weights does not measurably reduce baseline accuracy.
3. **Curvature similarity offers no established advantage over random selection.** The difference between the methods is small in equal-batch-size comparisons.
4. **Connection placement matters.** The ≤L+5 strategy exhibits substantially different behavior, particularly when connections can reach the classifier.
5. **Additional experiments are necessary.** The current results do not establish whether curvature-guided selection is inherently superior to random selection.

One possible explanation for the strong random-growth performance is that random and curvature-guided methods distribute connections differently across layer pairs. In particular, the ≤L+5 results suggest that connections reaching the classifier may contribute significantly to performance.

This remains a hypothesis requiring further investigation.

## Limitations

The current investigation has several limitations:

- Only one dataset and one fully connected MLP architecture were evaluated.
- Three random seeds were used, with only two available for the fairest growth-method comparison.
- Seed 23 contains a batch-size mismatch between random and curvature-guided experiments.
- The random-growth control does not perfectly match the curvature-guided method's layer-pair distribution.
- Curvature estimates use relatively few images and Hutchinson probes.
- No fixed skip-connection baseline was evaluated.
- Distribution-shift and corrupted-data experiments were not conducted.
- Training time, memory consumption, and detailed training curves were not recorded.

These limitations are important when interpreting the experimental findings.

## Future Work

Potential extensions include:

1. **Matched random controls:** Match random connection selection to the curvature-guided method's layer-pair distribution.
2. **Improved experimental consistency:** Use identical batch sizes and at least five random seeds.
3. **Curvature-ranked selection:** Investigate ranking candidates using curvature magnitude or first- and second-order estimates of expected loss reduction.
4. **Improved curvature estimation:** Increase the number of samples and Hutchinson probes to investigate selection stability.
5. **Mechanism ablations:** Study connection count, growth frequency, initialization scale, and learning-rate multipliers independently.
6. **Fixed skip-connection baselines:** Compare dynamically grown networks with architectures containing the same connections from the beginning.
7. **Distribution-shift evaluation:** Investigate adaptation and retention using datasets such as CIFAR-10-C or WILDS.
8. **Broader evaluation:** Extend experiments to CIFAR-100, Fashion-MNIST, and convolutional architectures.
9. **Computational analysis:** Measure actual memory consumption, training time, and computational overhead.

## Installation

Clone the repository:

```bash
git clone https://github.com/IzzaMustafa/Curvature-Guided-Neural-Network-Growth.git

cd Curvature-Guided-Neural-Network-Growth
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

The script uses CIFAR-10 and may download the dataset if it is not already available locally.

Experimental configurations, source code, notebooks, and JSON result records are included in the repository.

## Repository Structure

| Directory/File | Description |
|---|---|
| `configs/` | Experimental configuration files |
| `notebooks/` | Jupyter notebooks |
| `results/` | Experiment records and aggregate summaries |
| `src/` | Main implementation and training scripts |
| `README.md` | Project documentation |
| `requirements.txt` | Python dependencies |

## Technologies Used

- Python
- PyTorch
- Torchvision
- NumPy
- Jupyter Notebook
- CIFAR-10

## Research Contribution

The main contribution of this project is a neuron-level connection-growth mechanism based on nearest-neighbour pairing in Hessian-diagonal space, together with a controlled experimental evaluation involving 180 runs.

The findings demonstrate that adding skip connections can improve the performance of a pruned MLP. However, they also show that the proposed curvature-similarity criterion does not establish a reliable performance advantage over random connection selection.

**The central research question is therefore only partially answered:** structural growth is beneficial in the investigated setting, but whether curvature can reliably identify better connections remains an open question.

## Project Repository

[Curvature-Guided Neural Network Growth — GitHub](https://github.com/IzzaMustafa/Curvature-Guided-Neural-Network-Growth)
