# ACA-CC: Adaptive Cost Algorithm for Class-Constrained Classification

Official implementation of the paper:

> **Adaptive Mechanism for Cost-Sensitive Learning Classifiers in Classification Problems with Resource Constraints**  
> Danit Abukasis Shifman, Ronit Gross, Hila Levy, Itay Margolin, and Gonen Singer

## Overview

Class-constrained classification problems arise in scenarios where predictions must satisfy resource limitations. For example, classifying loan applicants to decide who receives funding within a limited budget, or prioritizing emergency room patients when only a few critical care beds are available.

**ACA-CC** (Adaptive Cost Algorithm for Class-Constrained classification) addresses these problems by dynamically adjusting misclassification costs using an adaptive mechanism driven by the gap between the number of positive classifications produced by the model and the number required by the resource constraint. Unlike constant-step methods, the adaptive update rule modulates the adjustment magnitude based on how far the current solution is from feasibility, enabling efficient convergence toward a feasible solution while maintaining competitive classification performance.

The algorithm is implemented for both **cost-sensitive decision trees (CS-DT)** and **cost-sensitive random forests (CS-RF)**, demonstrating its applicability to a broad class of tree-based classifiers.

## Key Features

- **Adaptive cost adjustment**: Constraint-aware update mechanism that dynamically modulates misclassification costs
- **Multiple convergence methods**: Adaptive (ACA-CC), bisection search, and fixed-step cost change
- **Two classifier types**: Cost-sensitive decision tree and random forest implementations
- **Comprehensive baselines**: Predict-then-Optimize (PtO), SPO+, and TUBE-CS
- **Sensitivity analysis**: Built-in gamma parameter study
- **Reproducible experiments**: Checkpoint-based result caching with 10-fold stratified cross-validation

## Installation

```bash
git clone https://github.com/ACA-CC/ACA-CC.git
cd ACA-CC
pip install -r requirements.txt
```

### Requirements

- Python >= 3.8
- NumPy, Pandas, SciPy, scikit-learn
- Matplotlib (for figure generation)
- six (Python compatibility utilities)
- PyTorch (for SPO+ baseline)

## Quick Start

### 1. Prepare Datasets

Download and preprocess all five datasets used in the paper:

```bash
python prepare_data.py
```

This downloads the datasets from their original sources and creates the preprocessed train/test splits in `data/`.

### 2. Run Experiment 1: Convergence Comparison

Compare ACA-CC against fixed-step and bisection methods:

```bash
# Run all methods on all datasets with CS-DT
python run_experiment.py --dataset booking --model decision_tree --run_all

# Run all methods on all datasets with CS-RF
python run_experiment.py --dataset booking --model random_forest --run_all

# Run a single method
python run_experiment.py --dataset smoking --model decision_tree --method adaptive_cost_change
```

### 3. Run Experiment 2: Baseline Comparison

Compare ACA-CC against state-of-the-art constrained classification methods:

```bash
# Predict-then-Optimize baseline
python run_baselines.py --dataset booking --method pto --model decision_tree

# SPO+ baseline
python run_baselines.py --dataset booking --method spo_plus

# TUBE-CS baseline
python run_baselines.py --dataset booking --method tube_cs

# Run all baselines on all datasets
python run_baselines.py --run_all
```

### 4. Gamma Sensitivity Analysis

```bash
python run_gamma_study.py --dataset booking --model decision_tree
python run_gamma_study.py --dataset booking --model random_forest
```

### 5. Generate Figures

```bash
python generate_figures.py
```

## Datasets

The paper evaluates ACA-CC on five real-world datasets from diverse domains:

| Dataset | Instances | Features | Positive % | Domain | Reference |
|---------|-----------|----------|------------|--------|-----------|
| Bank Marketing | 41,188 | 21 | 11.2% | Banking | [Moro et al., 2014](https://doi.org/10.1016/j.dss.2014.03.001) |
| Hotel Booking | 36,285 | 17 | 32.7% | Hospitality | [Antonio et al., 2019](https://doi.org/10.1016/j.dib.2018.11.126) |
| Smoking | 55,693 | 27 | 36.7% | Healthcare | [Korean NHIS](https://nhiss.nhis.or.kr/) |
| Credit Card Default | 30,000 | 23 | 22.1% | Finance | [Yeh & Lien, 2009](https://doi.org/10.1016/j.eswa.2008.01.039) |
| Online Shoppers | 12,330 | 17 | 15.5% | E-commerce | [Sakar et al., 2019](https://doi.org/10.1007/s00521-018-3523-0) |

## Methods

### Experiment 1: Convergence Methods (ACA-CC Framework)

All methods iteratively adjust the false-positive cost `c(1,0)` to satisfy the resource constraint:

| Method | Description |
|--------|-------------|
| **Adaptive (ACA-CC)** | Proposed method: constraint-driven exponential update with parameter gamma |
| Fixed epsilon=1 | Constant step-size increment (AdaCSL-WRC baseline) |
| Fixed epsilon=0.1 | Small constant step-size increment |
| Bisection | Binary search over the cost parameter |

### Experiment 2: Constrained Classification Baselines

| Method | Paradigm | Reference |
|--------|----------|-----------|
| **ACA-CC (CS-DT / CS-RF)** | Iterative cost-sensitive learning | This paper |
| PtO (CS-DT / CS-RF) | Predict-then-Optimize | Rabkin & Singer, 2024 |
| SPO+ | Decision-focused learning | [Elmachtoub & Grigas, 2022](https://doi.org/10.1287/mnsc.2020.3922) |
| TUBE-CS | Neyman-Pearson paradigm | [Li et al., 2020](https://arxiv.org/abs/2012.14951) |

## Experimental Settings

- **Cost matrix**: `c(0,1) = 10` (false negative), `c(1,0) = 1` (false positive)
- **Constraint fractions**: 0.2, 0.5, 0.7, 0.9 (fraction of positive rate)
- **Cross-validation**: 10-fold stratified CV
- **Gamma**: 0.3 (CS-DT), 0.5 (CS-RF)
- **Decision tree parameters**: criterion=entropy, max_depth=15, min_samples_leaf=30

## Repository Structure

```
ACA-CC/
├── README.md                 # This file
├── LICENSE                   # MIT License
├── requirements.txt          # Python dependencies
├── .gitignore               # Git ignore rules
├── prepare_data.py          # Download and preprocess datasets
├── run_experiment.py        # Experiment 1: ACA-CC convergence comparison
├── run_baselines.py         # Experiment 2: Baseline comparison (PtO, SPO+, TUBE-CS)
├── run_gamma_study.py       # Gamma sensitivity analysis
├── generate_figures.py      # Generate all paper figures
└── src/
    ├── __init__.py
    ├── models.py            # Cost-sensitive DT, RF, and ConstrainedCS framework
    ├── experiment.py        # K-fold cross-validation runner
    ├── metrics.py           # Evaluation metrics (cost, accuracy, precision)
    ├── utils.py             # Utility functions (top-k selection, threshold computation)
    ├── spo_baseline.py      # SPO+ implementation (Elmachtoub & Grigas, 2022)
    ├── tube_baseline.py     # TUBE-CS implementation (Li et al., 2020)
    └── pto_baseline.py      # Predict-then-Optimize baseline
```

## Results

Results are saved as JSON checkpoints in `checkpoints/` and can be used to generate all figures from the paper. Each checkpoint file contains per-fold results for all constraint levels and methods.

## Citation

If you use this code in your research, please cite:

```bibtex
@article{shifman2026adaptive,
  title={Adaptive Mechanism for Cost-Sensitive Learning Classifiers in Classification Problems with Resource Constraints},
  author={Shifman, Danit Abukasis and Gross, Ronit and Levy, Hila and Margolin, Itay and Singer, Gonen},
  year={2026}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contact

For questions or issues, please open a GitHub issue or contact the authors.
