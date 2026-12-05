# Machine Learning

Six machine learning projects in Jupyter: generalized linear models written from scratch, regularization under data corruption, CNNs under hospital domain shift, ensemble methods, Bayesian networks and recommender systems.

Coursework from **MC886 Machine Learning** at the University of Campinas (UNICAMP, Brazil, 1st semester 2026) and **Advanced Machine Learning** at IMT Mines Alès (France, fall 2026).

## Highlights

- **Domain shift in histopathology (Camelyon17, 302k patches).** A 93,825-parameter grayscale CNN reaches **AUC 0.968** on a hospital never seen in training, against AUC 0.829 for a 14.3M-parameter MLP on the held-out validation hospital. Controlled ablations show that the convolutional inductive bias and the removal of stain colour, not model size, drive generalization.
- **GLMs from scratch with NumPy gradient descent.** On hourly bike-sharing demand, polynomial Poisson regression raises test R² from 0.44 (linear regression) to **0.88** and cuts the MAE from 121 to 50 rentals per hour.
- **Regularization under corruption.** Softmax regression in PyTorch on corrupted MNIST, with L1/L2 selected by 10-fold CV in three data regimes (1k, 10k, 60k images), evaluated on corrupted and clean test sets (best clean accuracy 0.870).
- **Ensembles and explainability.** Random forest reaches **98.9%** nested-CV accuracy on Wine. Gini, permutation and SHAP importances are compared for random forest and XGBoost.
- **Recommenders and Bayesian networks.** Collaborative filtering on MovieLens (SVD RMSE 0.873), content-based profiles, and a naive Bayes network that measures the cost of a sensor outage on room occupancy.

## Contents

| # | Project | Topic | Methods and libraries |
|---|---|---|---|
| U1 | [Bike-sharing demand](unicamp/01-linear-models-bike-sharing/bike_sharing_linear_models.ipynb) | Regression, GLMs | Linear, polynomial and Poisson regression implemented with NumPy gradient descent |
| U2 | [Regularization on corrupted MNIST](unicamp/02-regularization-mnist-c/regularization_corrupted_mnist.ipynb) | Model selection, robustness | Softmax regression (PyTorch), L1/L2, K-fold CV |
| U3 | [Domain shift on Camelyon17](unicamp/03-domain-shift-camelyon17/camelyon17_domain_shift.ipynb) | Deep learning, OOD generalization | ResNet-18 linear probe, MLP vs CNN, grayscale ablation (PyTorch, WILDS) |
| I1 | [Room occupancy under a sensor outage](imt/01-bayesian-networks-occupancy/occupancy_bayesian_network.ipynb) | Probabilistic graphical models | Naive Bayes network, Dirichlet smoothing, variable elimination (pgmpy) |
| I2 | [Ensemble learning](imt/02-ensemble-learning/ensemble_learning.ipynb) | Bagging, boosting, stacking | scikit-learn, XGBoost, SHAP, grid and Bayesian search, nested CV |
| I3 | [Recommender systems](imt/03-recommender-systems/recommender_systems.ipynb) | Collaborative and content-based filtering | surprise (KNN, SVD, SVD++), genre profiles, regression trees, cosine kNN |

## UNICAMP: MC886 Machine Learning

### U1. Linear models for bike-sharing demand

**Problem.** Predict the hourly number of rented bikes in Washington, D.C. (UCI Bike Sharing, 17,379 hours, 2011–2012) from calendar and weather features only. The split is chronological: the first 80% of the hours for training, the last 20% for testing.

**Approach.** Exploratory analysis of the target, the weather variables and the daily and weekly cycles. Leakage-free preprocessing: cyclical sine/cosine encoding of hour, month and weekday, one-hot season and weather, and standardization fitted on the training period only. Linear and Poisson (log-link) regression are written from scratch with batch gradient descent, then extended with polynomial feature expansions whose degree and learning rate are selected by grid search. Residuals are diagnosed with predicted-vs-observed and Q–Q plots.

**Results on the test period.**

| Model | MSE | R² | MAE |
|---|---:|---:|---:|
| Linear regression | 27,057.63 | 0.4434 | 120.92 |
| Poisson regression | 26,450.21 | 0.4559 | 118.12 |
| Polynomial regression | 9,643.23 | 0.8016 | 72.40 |
| **Polynomial Poisson regression** | **5,822.66** | **0.8802** | **49.51** |

<img src="unicamp/01-linear-models-bike-sharing/figures/polynomial_poisson_test_predictions.png" alt="Predicted vs observed hourly rentals of the polynomial Poisson model on the test period" width="600">

### U2. Model selection and regularization on corrupted MNIST

**Problem.** Every training image is corrupted (MNIST-C, impulse noise). How do the amount of data and the regularization affect accuracy on corrupted test images and on clean ones?

**Approach.** Analysis of the corruption: per-pixel mean and variance maps, intensity distributions and extreme-pixel fractions. Multinomial logistic regression (`nn.Linear(784, 10)`, SGD) is trained in three regimes (1,000, 10,000 and 60,000 images). The L1 and L2 strengths are chosen by 10-fold cross-validation on corrupted data only. The final models are then evaluated on corrupted and clean test sets, and their learned weights are visualized as images.

**Results.** CV accuracy is flat for λ from 10⁻⁵ to 10⁻² (L2) or 10⁻³ (L1), so the most regularized value of the plateau is kept. All models do better on clean images than on corrupted ones. The full-data L2 model reaches 0.858 (corrupted) and 0.866 (clean); the best clean accuracy is 0.870 (10k images, no regularization). L2 beats L1 on clean images in all three regimes, against the prediction made from the sparser L1 weight images.

<img src="unicamp/02-regularization-mnist-c/figures/weight_plots/Full_L2_lambda_1_0e-02.png" alt="Weights of the L2-regularized softmax regression trained on 60,000 corrupted images, one 28x28 map per digit" width="700">

### U3. Neural networks under domain shift (Camelyon17)

**Problem.** Classify 96×96 histopathology patches as tumor or normal. The model is trained on three hospitals (centers 0, 3, 4), selected on a fourth (center 1) and tested on a fifth that it never sees (center 2). Each hospital has its own scanner and staining protocol.

**Approach.** The EDA (label and slide counts per hospital, RGB and HSV histograms, t-SNE of colour statistics, Laplacian sharpness) shows that stain colour identifies the hospital. Each experiment states a falsifiable hypothesis and runs a controlled ablation:

1. **Frozen ResNet-18 + linear probe** (baseline): validation accuracy 0.88, AUC 0.95.
2. **MLP vs SmallCNN**, same data and optimizer: the 14.3M-parameter MLP fits the training hospitals (AUC 0.9995) but drops to AUC 0.829 on the validation hospital. The 93,825-parameter CNN keeps AUC 0.950.
3. **RGB vs grayscale** with the same CNN: removing colour raises validation AUC to 0.976 and shrinks the train→validation accuracy gap from 0.122 to 0.0625.
4. **Final model** (grayscale SmallCNN), evaluated once on the unseen test hospital: **accuracy 0.9105, AUC 0.9675**, a gap of only 0.0089 AUC with the validation hospital.

<img src="unicamp/03-domain-shift-camelyon17/figures/final_model/roc.png" alt="ROC curve of the final grayscale CNN on the unseen test hospital, AUC 0.9675" width="420">

## IMT Mines Alès: Advanced Machine Learning

### I1. Room occupancy under a sensor outage (Bayesian network)

**Problem.** Estimate whether a room is occupied from five discretized sensors (temperature, light, sound, CO₂, motion; UCI Room Occupancy Estimation), and measure what happens when the light sensor fails.

**Approach.** A naive Bayes network built with pgmpy. The CPDs are learned with a Dirichlet prior (one pseudocount per cell) and checked by hand, and occupancy is queried by variable elimination. The same fitted model is compared on the same 3,039 test records with the prior only, with all sensors, and without light. Decisions use a cost-sensitive threshold (a missed occupant costs 5, a false alarm costs 1).

**Results.** All sensors: Brier 0.0235, mean cost 0.083, accuracy 0.983. Without the light sensor, the Brier score (0.0112) and mean cost (0.047) improve even though accuracy drops (0.955): recall rises from 0.830 to 0.997 because all 50 missed occupants had the light off. The notebook discusses why this does not show that the sensor is harmful.

### I2. Ensemble learning

- **Feature importance (diabetes).** Random forest and XGBoost with 500 trees (repeated CV RMSE 57.7 and 63.7, against 77.1 for the mean predictor). Gini, permutation and SHAP importances agree that `s5` and `bmi` carry 54–64% of the total importance, followed by `bp`.
- **Model comparison (Wine, 100 random splits).** Dummy, decision stump, kNN and MLP, then hard and soft voting, stacking, random forest, AdaBoost, gradient boosting and XGBoost. Forest size is tuned with grid and Bayesian search. The notebook explains why tuning on the whole dataset biases the evaluation and fixes it with nested CV (random forest: 98.9% ± 2.2%).
- **Order of ensembling (breast cancer).** With a budget of 10 trees, one forest of 10 trees beats 2 × 5 and 5 × 2 sub-forests under voting, stacking and boosting.

<img src="imt/02-ensemble-learning/figures/wine_model_comparison.png" alt="Accuracy boxplots of eleven classifiers and ensembles over 100 random splits of the Wine dataset" width="750">

### I3. Recommender systems (MovieLens)

- **Collaborative filtering** with surprise on MovieLens latest-small (100,836 ratings, 9,742 movies). In 5-fold CV, KNN-baseline (RMSE 0.875) is the best of the KNN variants. SVD reaches 0.873, and SVD++ 0.862 but at about 50 times the cost (14.7 s vs 0.29 s per fold).
- **Content-based filtering.** One-hot genre profiles, a depth-5 regression tree per user, and a cosine-similarity kNN.
- **Personal recommendations.** My own ratings are added, then the top-15 lists from KNN-baseline, SVD and the content-based profile are compared. The out-of-sample RMSE of the genre profile (2.08) shows why collaborative filtering wins.

## Tech stack

Python 3.12 · NumPy · pandas · Matplotlib · seaborn · scikit-learn · PyTorch · torchvision · WILDS · OpenCV · XGBoost · SHAP · scikit-optimize · pgmpy · surprise · Jupyter · uv

## Installation and usage

```bash
git clone https://github.com/Giovanipt2/Machine-Learning.git && cd Machine-Learning
uv sync                                                      # create the environment from uv.lock
uv run python imt/03-recommender-systems/download_data.py    # MovieLens (not redistributable)
uv run jupyter lab                                           # open any notebook and run all cells
```

The other datasets are in the repository, except the Camelyon17 patches (about 10 GB): the U3 notebook downloads them with WILDS. Training U3 needs a GPU, so the trained checkpoints are published in the [`camelyon17-checkpoints` release](https://github.com/Giovanipt2/Machine-Learning/releases/tag/camelyon17-checkpoints); unzip them into `unicamp/03-domain-shift-camelyon17/` to reuse them without retraining.

## Repository structure

```text
Machine-Learning/
├── unicamp/                              # MC886 Machine Learning (UNICAMP)
│   ├── 01-linear-models-bike-sharing/    # notebook, data/, figures/
│   ├── 02-regularization-mnist-c/        # notebook, data/ (.npy), figures/weight_plots/
│   └── 03-domain-shift-camelyon17/       # notebook, data/ (metadata), figures/
├── imt/                                  # Advanced Machine Learning (IMT Mines Alès)
│   ├── 01-bayesian-networks-occupancy/   # notebook, data/
│   ├── 02-ensemble-learning/             # notebook, figures/
│   └── 03-recommender-systems/           # notebook, download_data.py
├── pyproject.toml
└── uv.lock
```

## Authors and acknowledgements

All projects are coursework. The problem statements, datasets and starter code come from the courses; the implementations, experiments and analyses are ours.

- **UNICAMP, MC886 Machine Learning** (Prof. Marcelo da Silva Reis), group work by **Giovani Mambrim Leme**, Pietro Fernandes Magaldi and Rafael Martins Ruas.
- **IMT Mines Alès, Advanced Machine Learning** (Prof. Nicolas Sutton-Charani, Prof. Andon Tchechmedjiev). Ensemble learning and recommender systems by **Giovani Mambrim Leme**. The occupancy Bayesian network was group G12: Giovani Mambrim Leme, Yanis Blot--EL Mazouzi, Abdelbasset El Hamrit and Dhruv Gupta. The data-loading and scoring helpers of that notebook were supplied by the lecturer.

Datasets: [UCI Bike Sharing](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset), [MNIST-C](https://github.com/google-research/mnist-c), [Camelyon17-WILDS](https://wilds.stanford.edu/datasets/#camelyon17), [UCI Room Occupancy Estimation](https://doi.org/10.24432/C5P605) (CC BY 4.0), [MovieLens](https://grouplens.org/datasets/movielens/) (GroupLens Research), and scikit-learn's diabetes, wine and breast cancer datasets.
