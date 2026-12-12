"""Full analysis behind the R134a report.

One run produces:
  * grouped five-fold validation, holding out whole source sheets;
  * a random-row five-fold comparison on the same rows;
  * leave-one-source-out refitting, for a partition-free check;
  * a cluster bootstrap over source sheets for the MAE difference;
  * a constant (training-fold mean) reference model;
  * per-row held-out predictions, used by the scatter figure.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 411
FEATURES = ["T_sat_C", "G_kg_m2s", "q_kW_m2", "Dh_mm", "quality"]
TARGET = "h_W_m2K"


def grow_predict(bins, y, test, rows, depth, rng):
    """Grow one bootstrap tree and route its test rows through the same splits."""
    values = y[rows]
    if len(rows) < 16 or depth == 9:
        return np.full(len(test), values.mean())
    best = None
    best_gain = 0
    for j in rng.choice(bins.shape[1], 3, replace=False):
        codes = bins[rows, j]
        counts = np.bincount(codes, minlength=32).cumsum()[:-1]
        sums = np.bincount(codes, weights=values, minlength=32).cumsum()[:-1]
        right = len(rows) - counts
        valid = (counts >= 8) & (right >= 8)
        gain = (sums - counts * values.mean()) ** 2 * len(rows)
        gain /= np.maximum(counts * right, 1)
        gain[~valid] = 0
        cut = gain.argmax()
        if gain[cut] > best_gain:
            best_gain, best = gain[cut], (j, cut)
    if best is None:
        return np.full(len(test), values.mean())
    j, cut = best
    left = bins[rows, j] <= cut
    left_test = test[:, j] <= cut
    pred = np.empty(len(test))
    for branch, dest in [(left, left_test), (~left, ~left_test)]:
        pred[dest] = grow_predict(bins, y, test[dest], rows[branch], depth + 1, rng)
    return pred


def forest(x, y, test, seed):
    """Quantile borders on training data; average 64 regression trees."""
    train_bins = np.zeros_like(x, dtype=int)
    test_bins = np.zeros_like(test, dtype=int)
    for j in range(x.shape[1]):
        edges = np.unique(np.quantile(x[:, j], np.arange(1, 32) / 32))
        train_bins[:, j] = np.searchsorted(edges, x[:, j])
        test_bins[:, j] = np.searchsorted(edges, test[:, j])
    preds = []
    for tree_seed in np.random.SeedSequence(seed).spawn(64):
        rng = np.random.default_rng(tree_seed)
        rows = rng.integers(len(y), size=len(y))
        preds.append(grow_predict(train_bins, y, test_bins, rows, 0, rng))
    return np.mean(preds, axis=0)


def evaluate(x, y, folds):
    """Predict every observation with both models trained on the other folds."""
    pred = np.zeros((len(y), 2))
    constant = np.zeros(len(y))
    outside = np.zeros(len(y), dtype=bool)
    for i in range(5):
        train, test = folds != i, folds == i
        design = np.column_stack((np.ones(len(y)), x))
        coef = np.linalg.lstsq(design[train], y[train], rcond=None)[0]
        pred[test, 0] = design[test] @ coef
        pred[test, 1] = forest(x[train], y[train], x[test], SEED + i)
        constant[test] = y[train].mean()
        outside[test] = ((x[test] < x[train].min(0)) | (x[test] > x[train].max(0))).any(1)
    return pred, constant, outside


def scores(y, pred):
    """Absolute, quadratic, percentage and signed errors per model."""
    e = pred - y[:, None]
    return dict(n=len(y), mae=np.abs(e).mean(0).tolist(),
                rmse=np.sqrt((e ** 2).mean(0)).tolist(),
                mape=(100 * np.abs(e / y[:, None]).mean(0)).tolist(), bias=e.mean(0).tolist())


def loso(x, y, groups):
    """Leave-one-source-out error for each of the 17 source sheets."""
    out = {}
    for k, s in enumerate(sorted(set(groups))):
        train, test = groups != s, groups == s
        design = np.column_stack((np.ones(len(y)), x))
        coef = np.linalg.lstsq(design[train], y[train], rcond=None)[0]
        lin = design[test] @ coef
        rf = forest(x[train], y[train], x[test], SEED + 100 + k)
        out[s] = scores(y[test], np.column_stack((lin, rf)))
    return out


def cluster_bootstrap(y, pred, groups, reps=2000, seed=7):
    """Resample whole sources with replacement; recompute the pooled MAE difference."""
    rng = np.random.default_rng(seed)
    sources = sorted(set(groups))
    index = {s: np.flatnonzero(groups == s) for s in sources}
    diffs = []
    for _ in range(reps):
        pick = rng.choice(len(sources), len(sources), replace=True)
        rows = np.concatenate([index[sources[i]] for i in pick])
        e = np.abs(pred[rows] - y[rows, None]).mean(0)
        diffs.append(e[0] - e[1])
    diffs = np.array(diffs)
    return dict(reps=reps,
                median=float(np.median(diffs)),
                low=float(np.percentile(diffs, 2.5)),
                high=float(np.percentile(diffs, 97.5)),
                positive=float((diffs > 0).mean()))


def main(workbook, output):
    raw = pd.read_excel(workbook, sheet_name="All_Data", header=1)
    source = raw.loc[raw.refrigerant == "R134a"]
    data = source.drop_duplicates()
    x = data[FEATURES].to_numpy(float)
    y = data[TARGET].to_numpy(float)
    groups = data.source_sheet.to_numpy()
    bad_input = not (np.isfinite(x).all() and np.isfinite(y).all() and (y > 0).all())
    if bad_input:
        raise ValueError("workbook contains non-finite inputs or a non-positive response")
    totals = [0] * 5
    mapping = {}
    sizes = data.source_sheet.value_counts()
    for group, count in sorted(sizes.items(), key=lambda v: (-v[1], v[0])):
        fold = int(np.argmin(totals))
        mapping[group] = fold
        totals[fold] += int(count)
    grouped = np.array([mapping[g] for g in groups])
    random = np.empty(len(y), dtype=int)
    random[np.random.default_rng(SEED).permutation(len(y))] = np.arange(len(y)) % 5
    pred, constant, outside = evaluate(x, y, grouped)
    random_pred, _, _ = evaluate(x, y, random)
    q = data.quality.to_numpy()
    result = dict(sha256=hashlib.sha256(workbook.read_bytes()).hexdigest(),
                  raw=len(raw), selected=len(source), retained=len(y),
                  missing=int(source.isna().sum().sum()),
                  ranges={v: [float(data[v].min()), float(data[v].max())]
                          for v in FEATURES + [TARGET]},
                  shared_inputs=int((data.groupby(FEATURES).source_sheet.nunique() > 1).sum()),
                  distinct_inputs=len(data.groupby(FEATURES)), folds=mapping,
                  grouped=scores(y, pred), random=scores(y, random_pred),
                  constant=dict(mae=float(np.abs(constant - y).mean())),
                  bootstrap=cluster_bootstrap(y, pred, groups))
    quality_bands = {"low": q < 0.3,
                     "mid": (q >= 0.3) & (q < 0.7),
                     "high": q >= 0.7}
    for key, masks in dict(source={g: groups == g for g in sorted(set(groups))},
                           fold={str(i + 1): grouped == i for i in range(5)},
                           quality=quality_bands,
                           coverage={"within": ~outside, "outside": outside}).items():
        result[key] = {k: scores(y[m], pred[m]) for k, m in masks.items() if m.any()}
    result["loso"] = loso(x, y, groups)
    output.mkdir(exist_ok=True, parents=True)
    (output / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (output / "predictions.csv").write_text(
        pd.DataFrame({"source_sheet": groups, "quality": q, "h": y,
                      "pred_linear": pred[:, 0], "pred_forest": pred[:, 1],
                      "pred_constant": constant,
                      "pred_linear_random": random_pred[:, 0],
                      "pred_forest_random": random_pred[:, 1]})
        .to_csv(index=False), encoding="utf-8")
    print("grouped MAE", result["grouped"]["mae"])
    print("random  MAE", result["random"]["mae"])
    print("constant MAE", result["constant"]["mae"])
    print("bootstrap", result["bootstrap"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.workbook, args.output)
