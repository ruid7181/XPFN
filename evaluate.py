"""Evaluate XPFN on frozen public benchmark inputs. No output files are written."""
import argparse
import hashlib
import math
from pathlib import Path

import numpy as np
import torch

from xpfn import XPFN


def checked(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != str(expected):
        raise ValueError(f"Benchmark input checksum mismatch: {path}")
    return path


def r2(y, pred):
    y = y.astype(np.float64).reshape(-1)
    total = ((y - y.mean()) ** 2).sum()
    return 1 - ((y - pred) ** 2).sum() / total if total > 1e-12 else np.nan


def fidelity(phi, truth):
    left, right = phi.astype(np.float64), truth.astype(np.float64)
    valid = (left.std(1) > 1e-12) & (right.std(1) > 1e-12)
    a = left[valid] - left[valid].mean(1, keepdims=True)
    b = right[valid] - right[valid].mean(1, keepdims=True)
    corr = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    error = np.sqrt(np.mean((left - right) ** 2)) / max(right.std(), 1e-12)
    return corr.mean() if valid.any() else np.nan, error


def kernel_shap(model, queries, background, masks, batch):
    """Weighted regression on the frozen evaluation coalitions of this predictor."""
    d = masks.shape[1]
    weights = [1e6 if k in (0, d) else (d - 1) / (math.comb(d, k) * k * (d - k))
               for k in map(int, masks.sum(1))]
    w = np.sqrt(weights)
    design = np.column_stack((np.ones(len(masks)), masks)) * w[:, None]
    result = []
    for query in queries:
        values = []
        for start in range(0, len(masks), 64):
            rows = np.where(masks[start:start + 64, None, :], query, background)
            pred = model.predict(rows.reshape(-1, d), batch).cpu().numpy()
            values.extend(pred.astype(np.float64).reshape(-1, len(background)).mean(1))
        coef = np.linalg.lstsq(design, w * values, rcond=None)[0]
        result.append(coef[1:])
    return np.stack(result)


def real40(model, args, index):
    import h5py

    names = sorted(k.split('/')[0] for k in index.files if k.endswith('/sha'))
    if args.dataset:
        if args.dataset not in names:
            raise ValueError(f"Unknown dataset: {args.dataset}")
        names = [args.dataset]
    full = args.mode == "full"
    scores, expected = [], []
    for name in names:
        path = checked(args.data / (name + ".h5"), index[name + "/sha"])
        with h5py.File(path, "r") as f:
            x, y = f["x"][0].astype("float32"), f["y"][0].astype("float32")
        for seed in (20260408, 20260409, 20260410):
            prefix = f"{name}/{seed}/"

            def get(key):
                return index[prefix + key]

            context = get("outer_support_indices" if full else "context_indices")
            query = get("test_indices" if full else "query_indices")
            cards = get("categorical_cardinalities")
            cats = {int(i): int(cards[i]) for i in np.flatnonzero(get("categorical_feature_mask"))}
            model.fit(x[context], y[context], categories=cats)
            output = model.explain(x[query], args.batch)
            score = [r2(y[query], output.prediction.cpu().numpy())]
            ref = [float(get("full" if full else "query_prediction_r2"))]
            if args.mode == "fidelity":
                truth = kernel_shap(model, x[query], x[get("background_indices")], get("masks"), args.batch)
                score.extend(fidelity(output.contributions.cpu().numpy(), truth))
                ref.extend([float(get("pearson_row_mean")), float(get("nrmse"))])
            print(name, seed, score, flush=True)
            scores.append(score)
            expected.append(ref)
    # Three equally weighted splits per dataset; constant targets have undefined R2.
    for label, rows in (("measured", scores), ("paper", expected)):
        means = np.asarray(rows).reshape(len(names), 3, -1).mean(1)
        print(label, "R2 [Pearson NRMSE]", np.nanmean(means, axis=0))


def speed(args, index):
    """Warm latency on the same nested California Housing queries; excludes fit."""
    import h5py
    import json
    import time
    import xgboost as xgb
    from tabpfn import TabPFNRegressor
    from xpfn import XPFNRegressor

    name = "california_housing"
    path = checked(args.data / (name + ".h5"), index[name + "/sha"])
    with h5py.File(path) as f:
        x, y = f["x"][0].astype("float32"), f["y"][0].astype("float32").ravel()
    def get(key):
        return index[f"{name}/20260408/{key}"]

    train, test = get("context_indices"), get("test_indices")[:2048]
    background, masks = x[get("background_indices")], get("masks")
    assert not np.intersect1d(train, test).size and len(test) == 2048
    assert np.isin(get("background_indices"), train).all()
    print("GPU", torch.cuda.get_device_name(), "context", len(train),
          "background", len(background), "masks", len(masks), flush=True)

    def measure(call):
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = call()
        torch.cuda.synchronize()
        return result, time.perf_counter() - start

    def bench(label, predict, explain):
        for n in (1, 16, 128, 512, 2048):
            q = x[test[:n]]
            predict(q)
            explain(q[:1])
            times = [[], []]
            for i in range(3):
                for j in ((0, 1) if i % 2 == 0 else (1, 0)):
                    out, elapsed = measure(lambda: (predict, explain)[j](q))
                    times[j].append(elapsed)
                    if j:
                        joint, phi = out
                    else:
                        pred = out
                np.testing.assert_allclose(pred, joint, rtol=1e-4, atol=1e-5)
                assert phi.shape == q.shape and np.isfinite(phi).all() and np.isfinite(pred).all()
            print(json.dumps(dict(model=label, rows=n, predict_s=times[0], joint_s=times[1],
                                  r2=float(r2(y[test[:n]], pred)) if n == len(test) else None)), flush=True)

    reg = XPFNRegressor(device="cuda", batch_size=args.batch).fit(x[train], y[train])
    def direct(q):
        out = reg.explain(q)
        return out.predictions, out.values

    bench("XPFN", reg.predict, direct)
    del reg
    torch.cuda.empty_cache()
    booster = xgb.XGBRegressor(device="cuda", tree_method="hist", n_estimators=500,
                              max_depth=3, learning_rate=.03, subsample=.9, colsample_bytree=.9,
                              random_state=20260723, n_jobs=8).fit(x[train], y[train]).get_booster()
    def tree(q):
        matrix = xgb.DMatrix(q, nthread=8)
        return booster.predict(matrix), booster.predict(matrix, pred_contribs=True)[:, :-1]

    bench("XGBoost+TreeSHAP", lambda q: booster.predict(xgb.DMatrix(q, nthread=8)), tree)
    del booster
    tab = TabPFNRegressor(device="cuda", n_estimators=1, auto_scale_n_estimators=False,
                          model_path=args.tabpfn_model, random_state=20260723,
                          fit_mode="fit_with_cache").fit(x[train], y[train])
    kernel = tab_kernel(tab, masks, background)
    bench("TabPFN-v3+KernelSHAP", tab.predict, kernel)


def tab_kernel(tab, masks, background):
    d = background.shape[1]
    # Reuse the coalition design and empty coalition across queries.
    masks = masks[(masks.sum(1) > 0) & (masks.sum(1) < d)]
    weights = np.sqrt([(d-1) / (math.comb(d, int(k))*k*(d-k)) for k in masks.sum(1)])
    design = masks[:, :-1].astype(float) - masks[:, -1:]
    solve = np.linalg.pinv(design * weights[:, None]) * weights
    base = float(tab.predict(background).mean())

    def kernel(q):
        pred = tab.predict(q)
        phi = np.empty(q.shape, dtype=float)
        for i, row in enumerate(q):
            rows = np.where(masks[:, None, :], row, background).reshape(-1, d)
            values = np.concatenate([tab.predict(rows[j:j+4096]) for j in range(0, len(rows), 4096)])
            delta = pred[i] - base
            phi[i, :-1] = solve @ (values.reshape(len(masks), -1).mean(1) - base - masks[:, -1]*delta)
            phi[i, -1] = delta - phi[i, :-1].sum()
        return pred, phi

    return kernel


def workflow(args, index):
    """Time each stage once per paired split, including explanation setup."""
    import gc
    import json
    import time
    import h5py
    import pandas as pd
    import xgboost as xgb
    from scipy.stats import randint, loguniform, uniform
    from sklearn.model_selection import KFold, RandomizedSearchCV
    from tabpfn import TabPFNRegressor
    from xpfn import XPFNRegressor

    def clock():
        torch.cuda.synchronize()
        return time.perf_counter()

    names = sorted(k.split("/")[0] for k in index.files if k.endswith("/sha"))
    if args.dataset:
        if args.dataset not in names:
            raise ValueError(args.dataset)
        names = [args.dataset]
    trials = args.trials
    space = dict(n_estimators=randint(200, 2001), max_depth=randint(2, 11),
                 learning_rate=loguniform(.01, .30), min_child_weight=loguniform(.1, 30),
                 subsample=uniform(.6, .4), colsample_bytree=uniform(.5, .5),
                 gamma=uniform(0, 10), reg_alpha=loguniform(1e-8, 10),
                 reg_lambda=loguniform(1e-3, 100))
    records = []

    def run(label, train, target, q, cats, seed):
        tune = 0.
        params = {}
        if label == "XGBoost+TreeSHAP":
            start = clock()
            estimator = xgb.XGBRegressor(device="cuda", tree_method="hist", n_jobs=8,
                                         enable_categorical=bool(cats), random_state=seed)
            search = RandomizedSearchCV(estimator, space, n_iter=trials, refit=False,
                                        cv=KFold(3, shuffle=True, random_state=seed),
                                        scoring="neg_root_mean_squared_error", random_state=seed,
                                        n_jobs=1, error_score="raise")
            search.fit(train, target)
            params = search.best_params_
            tune = clock() - start
        start = clock()
        if label == "XPFN":
            reg = XPFNRegressor(device="cuda", batch_size=args.batch, categories=cats)
            reg.fit(train, target)
            fitted = clock()
            result = reg.explain(q)
            pred, phi = result.predictions, result.values
        elif label == "XGBoost+TreeSHAP":
            booster = estimator.set_params(**params).fit(train, target).get_booster()
            fitted = clock()
            matrix = xgb.DMatrix(q, nthread=8, enable_categorical=bool(cats))
            pred = booster.predict(matrix)
            phi = booster.predict(matrix, pred_contribs=True)[:, :-1]
        else:
            tab = TabPFNRegressor(device="cuda", n_estimators=1, auto_scale_n_estimators=False,
                                 categorical_features_indices=list(cats), model_path=args.tabpfn_model,
                                 random_state=seed, fit_mode="fit_with_cache").fit(train, target)
            fitted = clock()
            pred, phi = tab_kernel(tab, masks, background)(q)
        end = clock()
        if phi.shape != q.shape or not np.isfinite(phi).all() or not np.isfinite(pred).all():
            raise ValueError(f"Invalid output for {label}")
        return dict(model=label, tuning_s=tune, fit_s=fitted-start, joint_s=end-fitted,
                    fit_joint_s=end-start, total_s=tune+end-start, r2=float(r2(truth, pred)),
                    trials=trials if params else 0, folds=3 if params else 0, params=params)

    print("GPU", torch.cuda.get_device_name(), flush=True)
    for seed in (20260408, 20260409, 20260410):
        for name in names:
            def get(key):
                return index[f"{name}/{seed}/{key}"]
            with h5py.File(checked(args.data / (name + ".h5"), index[name + "/sha"])) as f:
                x, y = f["x"][0].astype("float32"), f["y"][0].astype("float32").ravel()
            t, u, b = get("context_indices"), get("query_indices"), get("background_indices")
            assert not np.intersect1d(t, u).size and np.isin(b, t).all()
            cards = get("categorical_cardinalities")
            cats = {int(i): int(cards[i]) for i in np.flatnonzero(get("categorical_feature_mask"))}
            masks = get("masks")
            if len(masks) > 256:
                interior = np.flatnonzero((masks.sum(1) > 0) & (masks.sum(1) < x.shape[1]))
                chosen = np.random.default_rng(seed).choice(interior, 254, replace=False)
                masks = np.vstack([np.zeros_like(masks[0]), masks[chosen], np.ones_like(masks[0])])
            background, truth = x[b], y[u]
            for label in ("XPFN", "XGBoost+TreeSHAP", "TabPFN-v3+KernelSHAP"):
                gc.collect()
                torch.cuda.empty_cache()
                train, q = x[t], x[u]
                if cats and label == "XGBoost+TreeSHAP":
                    train, q = pd.DataFrame(train), pd.DataFrame(q)
                    for i, size in cats.items():
                        for frame in (train, q):
                            frame[i] = pd.Categorical(frame[i], categories=range(size))
                row = run(label, train, y[t], q, cats, seed)
                row.update(dataset=name, seed=seed, context=len(t), queries=len(u), masks=len(masks))
                print(json.dumps(row, default=lambda v: v.item()), flush=True)
                records.append(row)
    cols = ["tuning_s", "fit_s", "joint_s", "fit_joint_s", "total_s", "r2"]
    means = pd.DataFrame(records).groupby(["dataset", "model"])[cols].mean()
    print(means.groupby("model").mean().to_string())
    for metric in ("fit_joint_s", "total_s"):
        paired = means[metric].unstack()
        print(metric, "geometric speedup vs XPFN", np.exp(np.log(paired.div(paired.XPFN, axis=0)).mean()))


def xai(model, args, index):
    for dim in (5, 10, 20):
        scores, expected = [], []
        for name in sorted(k for k in index.files if k.startswith(f"dim{dim}/")):
            inputs = "xai_bench_inputs_v2/" + name
            truth = "xai_bench_dgp_truth_v2_1/" + name
            with np.load(checked(args.data / inputs, index[inputs])) as a, np.load(
                checked(args.data / truth, index[truth])
            ) as b:
                out = model.fit(a["x_context"], a["y_context"]).explain(a["x_test"], args.batch)
                scores.append([r2(a["y_test"], out.prediction.cpu().numpy()),
                               *fidelity(out.contributions.cpu().numpy(), b["dgp_phi"])])
                expected.append(index[name])
        print(dim, "R2 Pearson NRMSE", np.mean(scores, 0), "paper", np.mean(expected, 0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["capped", "full", "fidelity", "xai", "speed", "workflow"])
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--tabpfn-model", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--dataset", help="Single Real-40 dataset stem")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=128)
    args = parser.parse_args()
    if args.mode == "workflow" and (args.device != "cuda" or not args.tabpfn_model or args.trials < 1):
        parser.error("workflow requires --device cuda, --tabpfn-model PATH and positive --trials")
    if args.mode == "speed" and (not args.tabpfn_model or args.dataset or args.device != "cuda"):
        parser.error("speed uses California Housing; supply --device cuda and --tabpfn-model PATH")
    if args.dataset and args.mode == "xai":
        parser.error("--dataset applies only to Real-40")
    torch.set_float32_matmul_precision("highest")
    with np.load(Path(__file__).with_name("benchmark.npz"), allow_pickle=False) as index:
        if args.mode == "workflow":
            workflow(args, index)
        elif args.mode == "speed":
            speed(args, index)
        else:
            (xai if args.mode == "xai" else real40)(XPFN(args.device), args, index)
