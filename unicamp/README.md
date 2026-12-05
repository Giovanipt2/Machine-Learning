# MC886 - Machine Learning

Coursework repository for **MC886 - Machine Learning** at the University of Campinas (UNICAMP). The repository contains three notebook-based assignments covering exploratory data analysis, classical statistical learning, regularization, neural networks, and out-of-distribution generalization.

> The notebooks are the authoritative record of the analyses, implementations, visualizations, and discussions. The repository currently does not identify the student authors or the course instructor in the notebooks.

## Table of Contents

- [MC886 - Machine Learning](#mc886---machine-learning)
  - [Table of Contents](#table-of-contents)
  - [Repository Overview](#repository-overview)
  - [Repository Structure](#repository-structure)
  - [Assignments](#assignments)
    - [Assignment 1 - Linear Models](#assignment-1---linear-models)
      - [Workflow](#workflow)
      - [Main concepts](#main-concepts)
    - [Assignment 2 - Model Selection and Regularization](#assignment-2---model-selection-and-regularization)
      - [Workflow](#workflow-1)
      - [Main concepts](#main-concepts-1)
    - [Assignment 3 - Neural Networks and Overparameterization](#assignment-3---neural-networks-and-overparameterization)
      - [Data exploration](#data-exploration)
      - [Experiments](#experiments)
      - [Main conclusions documented in the notebook](#main-conclusions-documented-in-the-notebook)
  - [How to Run](#how-to-run)
  - [Reproducibility Notes](#reproducibility-notes)

## Repository Overview

The work progresses from interpretable regression models for bike-sharing demand to image classification under corruption and, finally, domain shift across hospitals in histopathology data.

| Assignment | Main topic                                          | Primary dataset or task                                 |
| ---------- | --------------------------------------------------- | ------------------------------------------------------- |
| 1          | Linear, polynomial, and Poisson regression          | Bike-sharing demand prediction                          |
| 2          | Multinomial logistic regression and regularization  | Image classification with corrupted images              |
| 3          | Neural networks, inductive bias, and generalization | Camelyon17 tumor classification across hospital centers |

## Repository Structure

```text
Machine-Learning/
├── README.md
├── Assignment 1/
│   ├── bike_share.csv
│   └── mc886_1s2026-assignment_1.ipynb
├── Assignment 2/
│   ├── mc886_1s2025_assignment_2.ipynb
│   ├── data/
│   │   ├── test/
│   │   └── train/
│   └── weight_plots/
└── Assignment 3/
		├── mc886_1s2026_assignment_3.ipynb
		├── checkpoints/
		│   ├── cnn_model/
		│   ├── experiment_3/
		│   ├── gray_cnn_model/
		│   ├── mlp_model/
		│   └── transfer_model/
		├── data/
		│   └── camelyon17_v1.0/
		└── figures/
				├── EDA/
				├── exp2/
				├── exp3/
				├── final_model/
				└── transfer_model_results/
```

- **Assignment 1** contains the bike-sharing CSV used for demand analysis and regression.
- **Assignment 2** stores NumPy image and label arrays in separate training and test directories. Generated model weight plots are kept in `weight_plots/`.
- **Assignment 3** includes the Camelyon17 metadata, saved PyTorch checkpoints for the evaluated models, and figures organized by experiment.

## Assignments

### Assignment 1 - Linear Models

Notebook: [mc886_1s2026-assignment_1.ipynb](Assignment%201/mc886_1s2026-assignment_1.ipynb)

This assignment studies bike-sharing demand using the `bike_share.csv` dataset. It emphasizes how exploratory analysis and distributional assumptions influence model choice.

#### Workflow

1. Load the data and split it into training and test sets.
2. Perform exploratory data analysis over temporal, weather, categorical, and continuous variables.
3. Investigate missing values, outliers, feature relevance, correlations, and the relationship between predictors and rental count.
4. Preprocess the features, including the treatment of categorical variables and redundant predictors such as temperature measurements.
5. Implement and evaluate ordinary linear regression.
6. Extend the analysis to polynomial models and investigate model capacity and overfitting.
7. Model the count-valued target with Poisson regression, including polynomial Poisson regression.
8. Compare the candidate models on the test set and discuss differences between training and test behavior.

#### Main concepts

- Exploratory data analysis and feature selection
- Linear regression and residual diagnostics
- Polynomial features and overfitting
- Gaussian assumptions versus count-data assumptions
- Poisson likelihood and Poisson regression
- Train/test model comparison

### Assignment 2 - Model Selection and Regularization

Notebook: [mc886_1s2025_assignment_2.ipynb](Assignment%202/mc886_1s2025_assignment_2.ipynb)

This assignment investigates image classification when the input data may be corrupted. The analysis moves from understanding the corruption to implementing multinomial logistic regression and selecting regularization strength through cross-validation.

#### Workflow

1. Explore corruption patterns using per-pixel mean and variance maps, pixel-intensity distributions, image-level statistics, and extreme-pixel fractions.
2. Preprocess the image arrays for classification.
3. Implement multinomial logistic regression and examine its baseline behavior without regularization.
4. Compare the scarce, partial, and full data regimes using accuracy curves, heatmaps, and weight distributions.
5. Use K-fold cross-validation to select the regularization coefficient from a lambda grid.
6. Train final models for each regime and inspect their learned weights.
7. Evaluate the selected models on the test data and summarize the model-selection results.

#### Main concepts

- Data corruption analysis
- Multinomial logistic regression
- L2 regularization
- K-fold cross-validation
- Underfitting and convergence behavior
- Data-regime comparison and test-set evaluation

### Assignment 3 - Neural Networks and Overparameterization

Notebook: [mc886_1s2026_assignment_3.ipynb](Assignment%203/mc886_1s2026_assignment_3.ipynb)

This assignment examines neural-network generalization under domain shift using Camelyon17 histopathology patches collected from different hospital centers. The central theme is whether model structure and input representations support transfer to an unseen domain.

#### Data exploration

The notebook investigates:

- Label and whole-slide-image distributions by hospital
- Possible single-slice or data-leakage issues
- RGB color signatures and color-distribution shifts
- Domain separation using t-SNE over color statistics
- Hue and value distributions in HSV space
- Image sharpness using the variance of a Laplacian filter

#### Experiments

1. **Transfer model baseline:** extract frozen ResNet-18 features and train a linear classifier. Learning curves, ROC-AUC, accuracy, confusion matrices, and PCA visualizations are used to assess the representation.
2. **CNN versus MLP:** compare a spatially structured CNN with a higher-capacity non-spatial MLP. The experiment evaluates whether convolutional inductive bias reduces the train-to-validation generalization gap.
3. **RGB versus grayscale:** remove color as an ablation while keeping the model architecture fixed, then compare in-domain and out-of-domain performance.
4. **Final model selection:** use the evidence from the previous experiments to choose and evaluate a final neural-network configuration.

#### Main conclusions documented in the notebook

- The SmallCNN generalizes better to the held-out hospital than the much larger MLP.
- The MLP's larger parameter count improves its fit to the training distribution but does not improve out-of-domain generalization.
- The grayscale ablation reduces the generalization gap and improves out-of-domain accuracy in the reported comparison, suggesting that color can act as a hospital-specific shortcut.
- The convolutional inductive bias is competitive with the frozen ResNet baseline while using substantially fewer parameters.

## How to Run

The assignments are Jupyter notebooks and can be opened with JupyterLab, Jupyter Notebook, or VS Code's Jupyter extension.

```bash
git clone <repository-url>
cd Machine-Learning

python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install jupyter numpy pandas matplotlib seaborn scipy scikit-learn statsmodels pillow torch torchvision
jupyter lab
```

Open the notebook for the assignment you want to reproduce. Run cells from top to bottom so that data loading, preprocessing, model definitions, training, and visualizations are initialized in the intended order.

## Reproducibility Notes

- Use the relative paths already present in each notebook by launching Jupyter from the repository root or from the corresponding assignment directory, as required by the notebook's path configuration.
- Assignment 2 expects the `.npy` files under `Assignment 2/data/`.
- Assignment 3 expects the Camelyon17 metadata under `Assignment 3/data/` and may require substantial compute for neural-network training.
- Existing checkpoints and figures in Assignment 3 document previous runs; they are useful for inspection but do not replace executing the notebooks.
- Some results depend on random initialization, data shuffling, device availability, and training configuration. For comparable reruns, keep the notebook configuration and random seeds unchanged.
