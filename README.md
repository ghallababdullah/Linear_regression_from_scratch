# Linear Regression from Scratch & Model Validation

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white)

## Overview

An educational machine learning project focused on implementing linear regression from scratch using NumPy and exploring the mathematical foundations of optimization, regularization, robust loss functions, and reliable model evaluation.

The custom `MyLinearRegression` estimator follows the scikit-learn API, enabling integration with pipelines, cross-validation, and hyperparameter search. Its numerical results are compared against established scikit-learn implementations.

The notebook also summarizes a related Bank Marketing classification experiment, with the full implementation linked externally in Google Colab.

## 1. Linear Regression from Scratch

### Features

| Component | Implementation |
|---|---|
| Gradient descent | Batch, stochastic (SGD), mini-batch |
| Optimizers | Standard gradient updates, Adam |
| Loss functions | MSE, MAE, Huber |
| Regularization | L1 (proximal gradient), L2 |
| Solvers | Gradient descent, normal equation |
| Training strategies | Learning rate decay, early stopping |
| Sample weighting | `sample_weight` support |
| scikit-learn compatibility | `BaseEstimator`, `RegressorMixin`, `Pipeline` |
| Hyperparameter tuning | `GridSearchCV`, `RandomizedSearchCV` |

### Dataset

**California Housing** — a regression dataset based on the 1990 US census.

- 20,640 observations and 8 numerical features
- Target: median house value (in units of $100,000)
- 80/20 train-test split
- Feature standardization fitted only on training data; preprocessing inside the pipeline during cross-validation

The dataset is loaded through `sklearn.datasets.fetch_california_housing`.

### Mathematical foundations

The notebook derives and implements gradients for MSE and Huber loss, subgradients for MAE, and proximal updates for L1 regularization.

The regularized MSE objective is:

$$
L(w,b)=\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2+\alpha\lVert w\rVert_2^2
$$

To compare the custom L2 implementation with scikit-learn's `Ridge`, the regularization parameter is rescaled as $\alpha_{\mathrm{Ridge}}=n\alpha$.

### Experimental results

| Experiment | Recorded result |
|---|---|
| Comparison with `LinearRegression` and `Ridge` | Coefficient differences on the order of 10⁻⁹–10⁻¹¹ |
| Gradient descent variants | Test R² ≈ 0.58 |
| MAE loss | Test MAE = 0.5175 |
| Early stopping | Stopped at epoch 625 of 1,000; test R² = 0.5759 |
| Weighted MSE with corrupted targets | Test R² recovered from 0.3923 to 0.5761 |
| Randomized hyperparameter search | Cross-validation R² = 0.61148 |

### Robustness to outliers

To evaluate model robustness, 2.5% of the training targets were multiplied by 10 while the test set remained unchanged.

| Approach | Test R² after target corruption |
|---|---:|
| Standard MSE | 0.3923 |
| Huber / MAE | ≈ 0.569 |
| MSE with downweighted corrupted samples | 0.5761 |

The sample-weighting experiment assumes that the corrupted samples are known. Huber and MAE demonstrate robustness without requiring these explicit labels.

### Additional experiments

- Convergence speed and learning rate sensitivity across gradient descent variants.
- L1 regularization and feature selection through soft-thresholding.
- Analytical solution versus iterative optimization as feature dimensionality increases.
- Grid search versus randomized search under an equal evaluation budget.
- Validation overfitting through repeated model selection on a small validation set.
- Adaptive optimization with Adam and early stopping.

## 2. Time-Aware Model Validation

The second part summarizes an externally linked experiment in binary classification using the **Bank Marketing** dataset, predicting whether a client will subscribe to a term deposit.

The experiment addresses class imbalance (11.3% positive responses), chronological train-test splitting, `TimeSeriesSplit`, out-of-fold predictions, regularization tuning, and classification threshold selection using the F₂ score.

[Open the separate validation notebook in Google Colab](https://colab.research.google.com/drive/1bEtMYnmqi0OlFRmCbefxOX2KPqEMKInD?usp=sharing)

### Classification results

| Metric | Baseline | Improved model |
|---|---:|---:|
| Average Precision (AP) | 0.3083 | **0.5266** |
| ROC-AUC | 0.5000 | **0.7325** |

### Limitations and future improvements

Although the improved model provides better ranking performance, the selected F₂ threshold classified all 8,236 test clients as positive, making it unsuitable for a limited call budget.

Additionally, the evaluation period was previously used in an earlier assignment, so the results should not be treated as a fully independent final evaluation.

Future improvements include budget-constrained Top-K selection, Precision@K and Recall@K evaluation, and testing on a previously unseen chronological period.

## Tech Stack

- Python
- NumPy — numerical computations and model implementation
- pandas — data manipulation and analysis
- scikit-learn — preprocessing, validation, benchmarking, and hyperparameter tuning
- Matplotlib and Seaborn — visualization
- Jupyter Notebook — experiments and mathematical explanations

## Repository Structure

```text
linear-regression-from-scratch/
├── linear_regression.ipynb
└── README.md
```

The repository contains one notebook. The full temporal validation experiment is linked in Google Colab and is not included as a separate local file.

## Getting Started

Install the dependencies:

```bash
pip install numpy pandas scipy scikit-learn matplotlib seaborn notebook
```

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Open `linear_regression.ipynb` and run the code cells in order. An internet connection may be required to download California Housing on the first run.

## Key Takeaways

- Understanding and implementing machine learning algorithms beyond high-level library APIs.
- Verifying mathematical correctness against reference implementations.
- Analyzing the impact of outliers, regularization, and learning rates on model behavior.
- Recognizing validation overfitting and the importance of independent evaluation.
- Connecting classification metrics and decision thresholds with practical business constraints.

## Project Context

Developed as part of university coursework in Machine Learning at Peter the Great St. Petersburg Polytechnic University (SPbPU).
