# XPFN: Real-world examples

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ruid7181/XPFN/blob/main/examples/xpfn-quickstart.ipynb)

Compare XPFN with TabPFN-v3 + KernelSHAP and tuned XGBoost + TreeSHAP
on six regression datasets. XPFN returns predictions and SHAP values in a single forward pass.

## Prediction accuracy

Test R² on the same held-out rows for each model (Real-40, seed 20260408).
Select a dataset to compare its explanations.

| Dataset | XPFN | TabPFN-v3 | XGBoost (tuned) | CatBoost (tuned) | Random Forest (tuned) |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Airfoil noise](#airfoil-noise) | 0.960 | 0.984 | 0.956 | 0.963 | 0.933 |
| [Diabetes progression](#diabetes-progression) | 0.473 | 0.471 | 0.451 | 0.459 | 0.424 |
| [Fuel economy](#fuel-economy) | 0.875 | 0.888 | 0.834 | 0.874 | 0.845 |
| [Red wine quality](#red-wine-quality) | 0.375 | 0.454 | 0.389 | 0.428 | 0.415 |
| [Penguin body mass](#penguin-body-mass) | 0.824 | 0.831 | 0.809 | 0.807 | 0.822 |
| [Restaurant tips](#restaurant-tips) | 0.292 | 0.361 | 0.330 | 0.305 | 0.312 |

For each tuned model and dataset, we tested 50 configurations using
3-fold cross-validation on the training split.

## SHAP plots

Use the waterfall plot to inspect one prediction and the beeswarm to compare
contributions across the test set. Dependence plots show how each feature’s
contribution changes with its value.

### Airfoil noise

![Airfoil noise: waterfall and beeswarm plots for three models](airfoil_self_noise.png)

![Airfoil noise: Frequency and chord length](airfoil_self_noise_dependence.png)

### Diabetes progression

![Diabetes progression: waterfall and beeswarm plots for three models](diabetes.png)

![Diabetes progression: BMI and blood pressure](dependence.png)

### Fuel economy

![Fuel economy: waterfall and beeswarm plots for three models](mpg.png)

![Fuel economy: Weight and model year](mpg_dependence.png)

### Red wine quality

![Red wine quality: waterfall and beeswarm plots for three models](wine_quality_red.png)

![Red wine quality: Alcohol and volatile acidity](wine_quality_red_dependence.png)

### Penguin body mass

![Penguin body mass: waterfall and beeswarm plots for three models](penguins_body_mass.png)

![Penguin body mass: Flipper and bill length](penguins_body_mass_dependence.png)

### Restaurant tips

![Restaurant tips: waterfall and beeswarm plots for three models](seaborn_tips.png)

![Restaurant tips: Bill and party size](seaborn_tips_dependence.png)

## Model usage

The [quick start](../README.md#quick-start) uses `XPFNRegressor`, which automatically
encodes text labels and pandas categories. Use `categorical_features_indices` for
additional categorical inputs. XPFN natively supports missing values (`NaN`).

### PyTorch API

With `XPFN`, encode each categorical feature as integers starting at 0 (2–12 levels).

[Weights](https://huggingface.co/ruid3768/xpfn-10m) download automatically. To use a local copy, pass `weights="xpfn-10m.pt"`.

```python
from xpfn import XPFN

X = [[1., 0], [2., 1], [3., 2], [4., 0], [5., 1], [6., 2]]
y = [1.5, 3., 2.5, 5., 6., 5.5]

model = XPFN(repo_id="ruid3768/xpfn-10m")
model.fit(X, y, categories={1: 3})  # Second column: three categories (0, 1, 2).
out = model.explain([[2.5, 0], [4.5, 2]])
print(out.prediction, out.base, out.contributions)
```

## Reproduce the plots

From the repository root, rebuild the six comparisons from [saved SHAP values](comparisons.csv):

```sh
python -m pip install -e ".[examples]"
python examples/plot.py
```

For PDP, ICE, force, decision, violin and heatmap plots, place
[`xpfn-10m.pt`](https://huggingface.co/ruid3768/xpfn-10m/tree/main) beside `xpfn.py`
and run `python examples/plot.py --gallery`.

## Runtime

[Runtime chart](speed.svg) · 40 datasets · 3 seeds · Up to 2,048 training and 128 test rows per split

- **Runtime:** fitting, prediction and explanation. Average over seeds first, then datasets.
- **Speedup:** geometric mean of each baseline’s runtime divided by XPFN’s per dataset.
- **XGBoost:** same final model, with or without search time (50 candidates, 3-fold CV).
- **TabPFN-v3:** one estimator, 64 background rows, up to 256 coalitions.

## Evaluation

Evaluation requires the same local weights and separate benchmark data.

```sh
python -m pip install -e ".[evaluation]"
python evaluate.py full /path/to/real40 --device cuda
python evaluate.py fidelity /path/to/real40 --device cuda --batch 512
python evaluate.py xai /path/to/xai-bench --device cuda
```

| Mode | Data | Metric |
| --- | --- | --- |
| `full` | Real-40, 70/30 splits | Prediction R² |
| `fidelity` | Real-40, 64 background rows | Pearson r and NRMSE vs. XPFN KernelSHAP |
| `xai` | XAI-Bench, 5/10/20 features | Agreement with reference attributions |
