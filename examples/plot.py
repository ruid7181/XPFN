"""Rebuild the gallery from the released query contributions."""
import csv
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import numpy as np
import shap

ROOT = Path(__file__).resolve().parent
RED, BLUE, INK, MUTED = "#ff0051", "#008bfb", "#192230", "#596679"
LABELS = {"suction_side_displacement_thickness": "Displacement thickness",
          "free_stream_velocity": "Free-stream velocity", "angle_of_attack": "Angle of attack",
          "free sulfur dioxide": "Free SO2", "total sulfur dioxide": "Total SO2"}


def model_title(row):
    if row["method"] == "Direct":
        return row["model"]
    tuned = " (tuned)" if row["model"] in {"XGBoost", "CatBoost", "Random Forest"} else ""
    return f'{row["model"]}{tuned}\n+ {row["method"].removesuffix(" (WLS)")}'


def plot(rows):
    info = rows[0]
    models = list(dict.fromkeys(r["model"] for r in rows))
    groups = [[r for r in rows if r["model"] == m] for m in models]
    labels = [r["feature"] for r in groups[0]]
    for group in groups:
        assert [r["feature"] for r in group] == labels
    phi = np.array([[np.fromstring(r["contributions"], sep=" ") for r in g] for g in groups])
    levels = np.stack([np.fromstring(r["levels"], sep=" ") for r in groups[0]])
    assert phi.shape == (len(models), len(labels), int(info["unique"])) and levels.shape == phi.shape[1:]
    values = phi[:, :, 0]
    extent = abs(phi).max() * 1.05
    bases = np.array([float(g[0]["base"]) for g in groups])
    predictions = np.array([float(g[0]["prediction"]) for g in groups])
    local = np.argsort(-abs(values).mean(0))
    global_order = np.argsort(-abs(phi).mean(axis=(0, 2)))
    totals = np.column_stack([bases, bases[:, None] + values[:, local].cumsum(1)])
    np.testing.assert_allclose(totals[:, -1], predictions, atol=1e-5)
    width = np.ptp(totals)
    left, right = totals.min() - .06 * width, totals.max() + .06 * width
    n = len(labels)
    height = 2.04 + .65 * n
    stride = .735 / len(models)
    fig = plt.figure(figsize=(15, height), facecolor="white")
    title = "Diabetes" if info["dataset"] == "diabetes" else info["title"]
    fig.text(.18, 1-.44/height, title, ha="right", va="center", weight="bold", size=16, color=INK)
    for section, order in enumerate((local, global_order)):
        top = 1 - (.86 + section * (.29*n + .56)) / height
        bottom = top - (.36 if section else .29)*n/height
        for j, model in enumerate(models):
            x = .19 + j * stride
            panel = stride - .012
            ax = fig.add_axes([x, bottom, panel, top-bottom])
            if section:
                np.random.seed(42)
                explanation = shap.Explanation(values=phi[j].T, data=levels.T,
                                               feature_names=labels)
                with warnings.catch_warnings():
                    # Unordered categories deliberately have no numeric color scale.
                    if np.isnan(levels).all(axis=1).any():
                        warnings.filterwarnings("ignore", "All-NaN slice encountered", RuntimeWarning)
                    shap.plots.beeswarm(explanation, order=order, max_display=n, ax=ax,
                                        show=False, plot_size=None, color_bar=False, s=12)
                ax.set_xlabel("Attribution" if j == len(models)//2 else "", fontsize=14, color=MUTED)
                ax.set(ylim=(-.6, n-.4), xlim=(-extent, extent))
            else:
                ax.set(ylim=(n-.5, -.5), xlim=(left, right))
            ax.set_yticks(range(n))
            display = order[::-1] if section else order
            ax.set_yticklabels([LABELS.get(labels[i], labels[i].replace("_", " ")) for i in display]
                               if j == 0 else [], color=INK, fontsize=14)
            ax.tick_params(length=0, pad=5)
            ax.tick_params(axis="x", colors=MUTED, labelsize=12)
            ax.locator_params(axis="x", nbins=4)
            ax.spines[:].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis="x", color="#e8edf2", lw=.8)
            if section:
                continue
            fig.text(x+panel/2, 1-.44/height, model_title(groups[j][0]), ha="center", va="center", fontsize=19 if j == 0 else 16,
                     weight="bold" if model == "XPFN" else "normal", color=INK)
            ax.axvline(bases[j], color="#8290a0", lw=1, ls=":")
            for i, feature in enumerate(order):
                v = values[j, feature]
                start, end = totals[j, i:i+2]
                color = RED if v >= 0 else BLUE
                tip = np.sign(v)*min(abs(v)*.5, width*.023)
                ax.add_patch(Polygon([(start,i-.32),(end-tip,i-.32),(end,i),
                                      (end-tip,i+.32),(start,i+.32)], color=color, lw=0))
                if i < n-1:
                    ax.plot([end,end], [i,i+1-.32], color="#8d99a6", ls=":", lw=1)
    bar = fig.add_axes([.928, bottom+.06*(top-bottom), .006, .88*(top-bottom)])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=shap.plots.colors.red_blue), cax=bar)
    cb.set_ticks([0, 1], labels=["Low", "High"])
    cb.set_label("Feature value", color=MUTED, fontsize=13)
    cb.outline.set_visible(False)
    bar.tick_params(length=0, colors=MUTED, labelsize=12)
    fig.savefig(ROOT / (info["dataset"] + ".png"), dpi=155)
    plt.close(fig)


PAIRS = {
    "diabetes": ("bmi", "BMI", "bp", "Blood pressure"),
    "mpg": ("weight", "Weight (lb)", "model_year", "Model year"),
    "airfoil_self_noise": ("frequency", "Frequency (Hz)", "chord_length", "Chord length (m)"),
    "penguins_body_mass": ("flipper_length_mm", "Flipper length (mm)", "bill_length_mm", "Bill length (mm)"),
    "wine_quality_red": ("alcohol", "Alcohol (%)", "volatile acidity", "Volatile acidity (g/L)"),
    "seaborn_tips": ("total_bill", "Bill (USD)", "size", "Party size"),
}


def dependence(rows):
    """Use aligned query rows and common contribution scales across models."""
    import pandas as pd
    from matplotlib.ticker import MaxNLocator, ScalarFormatter
    from matplotlib.colors import LogNorm

    name = rows[0]["dataset"]
    if name == "diabetes":
        from sklearn.datasets import load_diabetes
        ids = np.fromstring(next(r["query_ids"] for r in rows if r["query_ids"]), sep=" ", dtype=int)
        x = load_diabetes(scaled=False, as_frame=True).data.iloc[ids]
    else:
        x = pd.DataFrame({r["feature"]: np.fromstring(r["feature_values"], sep=" ")
                          for r in rows if r["feature_values"]})
    count = len({r["model"] for r in rows})
    fig, axes = plt.subplots(2, count, figsize=(14, 7), sharey="row", layout="constrained")
    first, a, second, b = PAIRS[name]
    for i, (key, label, color, legend) in enumerate([
        (first, a, second, b), (second, b, first, a)
    ]):

        for j, r in enumerate(r for r in rows if r["feature"] == key):
            ax = axes[i, j]
            values = np.fromstring(r["contributions"], sep=" ")
            levels = np.fromstring(r["levels"], sep=" ")
            ranks = x[key].rank(method="dense").to_numpy() - 1
            np.testing.assert_allclose(levels, ranks / ranks.max(), atol=1e-6)
            ax.axhline(0, color="#94a1ae", lw=1)
            dots = ax.scatter(x[key], values, c=x[color], cmap=shap.plots.colors.red_blue,
                              norm=LogNorm() if color == "frequency" else None,
                              s=33, edgecolors="white", linewidths=.3)
            if key == "frequency":
                ax.set_xscale("log")
                ax.set_xticks([200, 500, 1000, 2500, 5000, 10000, 20000],
                              ["200", "500", "1k", "2.5k", "5k", "10k", "20k"])
            elif key in ("model_year", "size"):
                ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
            ax.set_axisbelow(True)
            ax.grid(color="#e8edf2")
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, colors=MUTED, labelsize=12)
            ax.set_xlabel(label, fontsize=13)
            if j == 0:
                ax.set_ylabel("Contribution", fontsize=13)
            if i == 0:
                ax.set_title(model_title(r), fontsize=18 if j == 0 else 16, weight="bold" if j == 0 else "normal")
        bar = fig.colorbar(dots, ax=axes[i, :], pad=.012, aspect=25)
        if color in ("model_year", "size"):
            bar.locator = MaxNLocator(5, integer=True)
            bar.formatter = ScalarFormatter(useOffset=False)
            bar.update_ticks()
        bar.set_label(legend, fontsize=12)
        bar.outline.set_visible(False)
    filename = "dependence.png" if name == "diabetes" else f"{name}_dependence.png"
    fig.savefig(ROOT / filename, dpi=160)
    plt.close(fig)


def gallery():
    """Use the same held-out rows as the quick start; no external data files."""
    from sklearn.datasets import load_diabetes
    from sklearn.model_selection import train_test_split
    from xpfn import XPFNRegressor

    X, y = load_diabetes(as_frame=True, return_X_y=True)
    train, test, target, observed = train_test_split(X, y, test_size=.2, random_state=42)
    model = XPFNRegressor().fit(train, target)
    result = model.explain(test)
    phi, pred = result.values, result.predictions
    names = np.array(result.feature_names)
    order = np.argsort(abs(phi).mean(0))
    cmap = shap.plots.colors.red_blue
    bmi = test.bmi.to_numpy()
    raw = load_diabetes(scaled=False, as_frame=True).data.loc[test.index]
    scale, offset = np.polyfit(raw.bmi, bmi, 1)

    def canvas(rows, cols, size):
        fig, axes = plt.subplots(rows, cols, figsize=size, layout="constrained")
        for ax in axes.flat:
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, pad=6, colors=MUTED, labelsize=12)
            ax.set_axisbelow(True)
            ax.grid(color="#e8edf2", lw=.8)
        return fig, axes

    def save(fig, name):
        fig.savefig(ROOT / name, dpi=160, facecolor="white")
        plt.close(fig)


    # Replace BMI only, keeping the fitted context and all other columns fixed.
    grid = np.linspace(*np.percentile(raw.bmi, [5, 95]), 21)
    changed = test.iloc[np.tile(np.arange(len(test)), len(grid))].copy()
    changed["bmi"] = np.repeat(grid * scale + offset, len(test))
    ice = model.predict(changed).reshape(len(grid), len(test))
    fig, axes = canvas(2, 2, (12, 7.3))
    a, b, c, d = axes.flat
    for ax in axes.flat:
        ax.set_xlabel("BMI")
    for ax in (a, b):
        ax.axhline(0, color=MUTED, lw=1)
        ax.set_ylabel("BMI contribution")
    contribution = phi[:, list(names).index("bmi")]
    a.scatter(raw.bmi, contribution, color=BLUE, s=34, alpha=.8)
    dots = b.scatter(raw.bmi, contribution, c=raw.bp, cmap=cmap, s=34)
    fig.colorbar(dots, ax=b, label="Blood pressure", aspect=28, pad=.02)
    c.plot(grid, ice.mean(1), color=RED, lw=3)
    c.set_ylabel("Mean prediction")
    d.plot(grid, ice, color=BLUE, lw=1, alpha=.16)
    d.plot(grid, ice.mean(1), color=RED, lw=2.5)
    d.set_ylabel("Prediction")
    save(fig, "response.png")

    fig, axes = canvas(2, 2, (13, 8.3))
    a, b, c, d = axes.flat
    # A force strip: positives push right, negatives push left to the prediction.
    base = float(result.base_values[0])
    row = phi[0]
    a.grid(False)
    a.set(ylim=(-1, 1), yticks=[], xlabel="Prediction")
    for sign, color in [(1, RED), (-1, BLUE)]:
        cursor = float(pred[0])
        for k in np.argsort(-abs(row)):
            if sign * row[k] <= 0:
                continue
            end = cursor - row[k]
            tip = min(1., abs(row[k]) / 3) * sign
            a.add_patch(Polygon([(end,-.18),(cursor-tip,-.18),(cursor,0),
                                 (cursor-tip,.18),(end,.18),(end+tip,0)],
                                fc=color, ec="white", lw=.7))
            if abs(row[k]) >= 4:
                a.text((end+cursor)/2, -.31, names[k], ha="center", fontsize=11, color=INK)
            cursor = end
    a.autoscale_view()
    a.axvline(base, color=MUTED, ls=":", lw=1, ymax=.74)
    a.text(base, .64, f"Baseline {base:.2f}", ha="center", color=MUTED)
    a.text(pred[0], .29, f"{pred[0]:.2f}", ha="center", weight="bold", fontsize=16)
    paths = np.column_stack([result.base_values, base + phi[:, order].cumsum(1)])
    colors = cmap((pred - pred.min()) / np.ptp(pred))
    for path, color in zip(paths, colors):
        b.plot(path, range(len(path)), color=color, alpha=.55, lw=1.1)
    b.set_yticks(range(len(order)+1), ["Base", *names[order]])
    b.set_xlabel("Cumulative prediction")
    c.axvline(0, color=MUTED, lw=1)
    for i, k in enumerate(order):
        parts = c.violinplot(phi[:, k], positions=[i], vert=False, widths=.84, showextrema=False)
        body = parts["bodies"][0]
        body.set_facecolor(BLUE)
        body.set_alpha(.65)
        c.scatter(np.median(phi[:, k]), i, c=INK, s=12, zorder=3)
    c.set_yticks(range(len(order)), names[order])
    c.set_xlabel("Contribution")
    limit = abs(phi).max()
    d.grid(False)
    from matplotlib.colors import LinearSegmentedColormap
    signed = LinearSegmentedColormap.from_list("signed", [BLUE, "white", RED])
    im = d.imshow(phi[np.argsort(pred)][:, order].T, origin="lower", aspect="auto",
                  interpolation="nearest", cmap=signed, vmin=-limit, vmax=limit)
    d.set_yticks(range(len(order)), names[order])
    d.set_xlabel("Queries ordered by prediction")
    fig.colorbar(im, ax=d, label="Contribution", pad=.02)
    save(fig, "explanations.png")


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["--gallery"]:
        with plt.rc_context({"axes.labelsize": 13, "axes.labelcolor": INK}):
            gallery()
        sys.exit()
    with (ROOT / "comparisons.csv").open() as f:
        plotted = {"XPFN", "TabPFN-v3", "XGBoost"}
        data = [row for row in csv.DictReader(f) if row["model"] in plotted]
    for name in dict.fromkeys(r["dataset"] for r in data):
        rows = [r for r in data if r["dataset"] == name]
        dependence(rows)
        plot(rows)
