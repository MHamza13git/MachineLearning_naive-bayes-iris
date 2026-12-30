# Naive Bayes Classification on the Iris Dataset

A Gaussian Naive Bayes classifier built with scikit-learn on the classic Iris dataset. The project looks at what the model actually learns (class priors, and a mean and variance for each feature in each class), how confident its predictions are, where its decision boundaries fall, and how far its "independent features" assumption holds on real data.

![Decision regions and posterior confidence](images/decision_boundary.png)

## Results

| Metric | Value |
|---|---|
| Test accuracy (4 features) | **92.11%** (35 / 38) |
| Test accuracy (2 features: sepal and petal length) | 89.47% |
| Train / test split | 112 / 38 (75% / 25%, stratified) |

| Class | Precision | Recall | F1-score |
|---|---|---|---|
| Setosa | 1.0000 | 1.0000 | 1.0000 |
| Versicolor | 0.8571 | 0.9231 | 0.8889 |
| Virginica | 0.9167 | 0.8462 | 0.8800 |

## Key Findings

- **Setosa is perfectly separated.** Its petal-length distribution is narrow (σ = 0.15 cm) and far from the other two species, so all 12 test samples are classified correctly.
- **All errors fall between Versicolor and Virginica.** Their petal-length distributions overlap at around 4.8 to 5.1 cm, and the least confident predictions (max posterior 0.61 to 0.64) all fall in this zone.
- **The independence assumption breaks, but the model still works.** Within Versicolor, sepal length and petal length have a correlation of about 0.73, yet accuracy stays above 92%. The model only needs the correct class to score highest. It doesn't need perfectly calibrated probabilities.
- **Hyperparameters.** `var_smoothing` from 1e-12 to 1e-3 has no effect, while large values (0.1 and 1) flatten the distributions and drop accuracy to 89.47%. Strongly skewed `priors` push borderline flowers toward the favoured class.

## Visualizations

| Class-conditional likelihoods | Confusion matrix |
|---|---|
| ![Likelihood curves](images/likelihood_curves.png) | ![Confusion matrix](images/confusion_matrix.png) |

| Feature pair plot | Feature correlation within Versicolor |
|---|---|
| ![Pair plot](images/pairplot.png) | ![Feature correlation](images/feature_correlation.png) |

## How Gaussian Naive Bayes Works

Naive Bayes applies Bayes' theorem and assumes the features are conditionally independent within each class:

$$P(y=c \mid \mathbf{x}) \propto P(y=c)\prod_{j=1}^{d} P(x_j \mid y=c)$$

The Gaussian variant models each feature in each class as a normal distribution. Training simply means computing the mean and variance of every feature for every class, with no iterative optimisation, so the model is extremely fast. The prediction is the class with the highest posterior probability.

## Project Structure

```
naive-bayes-iris/
├── naive_bayes_iris.ipynb   # full notebook: code, outputs and discussion
├── images/                  # figures used in this README
├── requirements.txt
└── README.md
```

## Run It Yourself

```bash
git clone <this-repository-url>
cd naive-bayes-iris
pip install -r requirements.txt
jupyter notebook naive_bayes_iris.ipynb
```

The dataset is loaded with `sklearn.datasets.load_iris()`, so you don't need to download anything. All randomness uses `random_state=42`, so the results can be reproduced.

## Tech Stack

Python · NumPy · pandas · scikit-learn · SciPy · Matplotlib · Seaborn

## Dataset

Fisher's Iris dataset (UCI Machine Learning Repository) has 150 samples, 3 species with 50 each, and 4 continuous measurements in cm: sepal length, sepal width, petal length and petal width.
