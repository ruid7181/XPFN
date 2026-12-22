# XPFN: Zero-Shot Prediction and Explanation for Tabular Regression

[![arXiv:2612.34571](https://img.shields.io/badge/arXiv-2612.34571-b31b1b.svg)](https://arxiv.org/abs/2612.34571)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ruid7181/XPFN/blob/main/examples/xpfn-quickstart.ipynb)
[![Model on Hugging Face](https://huggingface.co/datasets/huggingface/badges/resolve/main/model-on-hf-sm.svg)](https://huggingface.co/ruid3768/xpfn-10m)

## Introduction

XPFN is a pretrained model for tabular regression that **predicts and explains in a single forward pass**.
Given labeled examples from a new dataset, XPFN estimates a SHAP value for each
feature and sums these values with a baseline to form the prediction.
This requires neither retraining nor a separate explainer.

## Runtime

Across 40 datasets, XPFN achieved a geometric mean speedup of **90×** over TabPFN-v3 + KernelSHAP
and **2.39×** over XGBoost + TreeSHAP, excluding tuning.
These times include fitting, prediction and explanation, with up to 128 query rows per split.
The paper (Figure 4) times explanation alone on synthetic tables with up to 2,048 query rows,
where the speedups are larger.

![Real-40: XPFN speedup vs XGBoost + TreeSHAP without tuning (2.39x), with tuning (329.5x), and TabPFN-v3 + KernelSHAP (90x)](examples/speed.svg)

## Quick start

In Colab, select **Runtime → Run all**. No GitHub or Hugging Face token is required.

### Local installation

Python 3.10+ on macOS or Linux:

```sh
git clone https://github.com/ruid7181/XPFN.git
cd XPFN
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[examples]"
```

### Predict and explain in a single forward pass

```python
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from xpfn import XPFNRegressor

data = load_diabetes(as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.2, random_state=42
)

model = XPFNRegressor(repo_id="ruid3768/xpfn-10m").fit(X_train, y_train)
result = model.explain(X_test)

# One patient: the baseline plus the ten contributions gives the prediction.
print("Prediction:", result.predictions[0])
print("Baseline:", result.base_values[0])
for name, value in zip(data.feature_names, result.values[0]):
    print(f"{name}: {value:+.2f}")
```

### Categorical features

XPFN automatically encodes text labels and pandas `category` columns.
Use zero-based indices to mark additional columns, including numeric codes.
For example, the second column in the diabetes dataset is `sex`:

```python
model = XPFNRegressor(repo_id="ruid3768/xpfn-10m", categorical_features_indices=[1])
model.fit(X_train, y_train)
result = model.explain(X_test)
```

Each categorical feature must have **2–12 distinct non-missing values**
in the training split. If a column is constant or has more than 12 levels,
`fit` raises an error. Unseen categories at prediction time count as missing.

### Missing values

XPFN natively supports missing values (`NaN`) in both numerical and categorical features.

### Visualize with SHAP

```python
import shap

s = result.to_shap()
shap.plots.waterfall(s[0])
shap.plots.beeswarm(s)
```

## Examples

We use **Airfoil Self-Noise** to compare how XPFN, TabPFN-v3 and tuned XGBoost
predict and explain airfoil noise. With the SHAP values returned by XPFN,
you can create standard waterfall, beeswarm and dependence plots.

**Waterfall and beeswarm plots**

![Airfoil noise: waterfall and beeswarm plots for XPFN, TabPFN-v3 and XGBoost](examples/airfoil_self_noise.png)

**Feature dependence: frequency and chord length**

![Frequency and chord length across three predictors](examples/airfoil_self_noise_dependence.png)

[Explore all six datasets](examples/)

## Benchmarks

### Real-40: prediction accuracy

Mean test R² across 40 regression datasets, using the full training split.

| Model | Mean R² |
| --- | ---: |
| **XPFN** | 0.772 |
| TabPFN-v3 | 0.796 |
| TabICLv2 | 0.792 |
| CatBoost | 0.773 |
| XGBoost | 0.765 |
| Random Forest | 0.756 |

### XAI-Bench: attribution accuracy

**Pearson correlation (r)** between each method’s feature contributions and
the exact Shapley values of the function that generated the data.

| Method | 5 features | 10 features |
| --- | ---: | ---: |
| **XPFN** | 0.973 | 0.971 |
| TabPFN-v3 + KernelSHAP | 0.970 | 0.957 |
| TabICLv2 + KernelSHAP | 0.954 | 0.940 |
| CatBoost + TreeSHAP | 0.948 | 0.907 |
| XGBoost + TreeSHAP | 0.975 | 0.943 |
| Random Forest + TreeSHAP | 0.925 | 0.860 |

## License

The code and the model weights ([ruid3768/xpfn-10m](https://huggingface.co/ruid3768/xpfn-10m)) are released under the [Apache License 2.0](LICENSE).
