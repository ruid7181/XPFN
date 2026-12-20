# Real-world explanations

[Notebook](xpfn-quickstart.ipynb) · [Results](#model-comparison) · [PyTorch](#model-usage) · [Timing](#timing) · [Evaluation](#evaluation)

## Feature dependence

### Diabetes progression

![BMI and blood pressure contributions from three predictors](dependence.png)

### Fuel economy

![Weight and model year](mpg_dependence.png)

### Airfoil noise

![Frequency on a log scale and chord length](airfoil_self_noise_dependence.png)

### Red wine quality

![Alcohol and volatile acidity](wine_quality_red_dependence.png)

### Penguin body mass

![Flipper and bill length](penguins_body_mass_dependence.png)

### Restaurant tips

![Bill and party size](seaborn_tips_dependence.png)

## Model comparison

Query R² on the same held-out rows for all five models (Real-40, seed 20260408).

**Tuned** means 50 configurations per tree model per dataset, evaluated by
3-fold cross-validation on the training rows only. The six examples reuse
the September 2026 benchmark predictions and attributions for these models
(6 datasets × 3 models × 50 configurations × 3 folds = 2,700 CV fits).

| Dataset | XPFN | TabPFN-v3 | XGBoost (tuned) | CatBoost (tuned) | Random Forest (tuned) |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Fuel economy](mpg.png) | 0.875 | 0.888 | 0.834 | 0.874 | 0.845 |
| [Airfoil noise](airfoil_self_noise.png) | 0.960 | 0.984 | 0.956 | 0.963 | 0.933 |
| [Diabetes progression](diabetes.png) | 0.473 | 0.471 | 0.451 | 0.459 | 0.424 |
| [Red wine quality](wine_quality_red.png) | 0.375 | 0.454 | 0.389 | 0.428 | 0.415 |
| [Penguin body mass](penguins_body_mass.png) | 0.824 | 0.831 | 0.809 | 0.807 | 0.822 |
| [Restaurant tips](seaborn_tips.png) | 0.292 | 0.361 | 0.330 | 0.305 | 0.312 |

**Waterfall:** first query. **Beeswarm:** all queries (73–128 per dataset).

![Fuel economy](mpg.png)
![Airfoil noise](airfoil_self_noise.png)
![Diabetes progression](diabetes.png)
![Red wine quality](wine_quality_red.png)
![Penguin body mass](penguins_body_mass.png)
![Restaurant tips](seaborn_tips.png)

### Reproduce the plots

[Plot data](comparisons.csv) · [Plotting code](plot.py)

```sh
python -m pip install -e ".[examples]"
python examples/plot.py
python examples/plot.py --gallery  # PDP, ICE, force, decision, violin, heatmap
```

## Model usage

Weights download from the [Hugging Face Hub](https://huggingface.co/ruid3768/xpfn-10m); pass `weights="xpfn-10m.pt"` for a local copy.

```python
from xpfn import XPFN

X = [[1., 0], [2., 1], [3., 2], [4., 0], [5., 1], [6., 2]]
y = [1.5, 3., 2.5, 5., 6., 5.5]

model = XPFN(repo_id="ruid3768/xpfn-10m")
model.fit(X, y, categories={1: 3})  # Column 1 has three categories: 0, 1, 2.
out = model.explain([[2.5, 0], [4.5, 2]])
print(out.prediction, out.base, out.contributions)
```

## Timing

[Runtime chart](speed.svg) · 40 datasets · 3 seeds · Up to 2,048 training and 128 query rows per split

- **Runtime:** fit, predict and explain. Average seeds first, then datasets.
- **Speedup:** geometric mean of each baseline’s runtime divided by XPFN’s per dataset.
- **XGBoost:** same final model, with or without search time (50 candidates, 3-fold CV).
- **TabPFN-v3:** one estimator, 64 background rows, up to 256 coalitions.

## Evaluation

Place `xpfn-10m.pt` beside `xpfn.py` and supply the benchmark data separately.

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
