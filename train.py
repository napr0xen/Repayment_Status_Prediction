"""Train, compare and record all models.

    python train.py              # run all experiments (refuses to overwrite existing results)
    python train.py --force      # rerun and replace the generated (never the historical) results
    python train.py --evaluate   # reload the saved best model and verify its recorded metrics
"""
import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (average_precision_score, f1_score, log_loss, precision_recall_curve,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.utils.class_weight import compute_sample_weight

from bnpl_ml import (DATA, EXPERIMENTS, LABELS, MODEL_PATH, RAW, REPORTS, SEED, build_pipeline,
                     confusion, decide, load_data, make_model, metrics_from_confusion)

FOLDS = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
ARGMAX = [1.0, 1.0, 1.0]
PRIMARY = "macro_f1"  # the scoring= used by the original GridSearchCV calls

# Tuned on the training split only (log loss). Scaling is irrelevant to trees.
SEARCH = {
    "Logistic Regression": {"C": [0.01, 0.1, 1, 10]},
    "Random Forest": {"n_estimators": [300], "max_depth": [6, 10, 14], "min_samples_leaf": [20, 100]},
    "XGBoost": {"n_estimators": [100, 300], "max_depth": [2, 3, 5], "learning_rate": [0.03, 0.1]},
}

# Exact configurations of the three original scripts.
BASELINES = [
    ("reproduced_logistic_regression", "Logistic Regression", "logistic", True,
     {"C": 0.001, "solver": "saga"}),
    ("reproduced_random_forest", "Random Forest", "forest", True,
     {"n_estimators": 300, "max_depth": 20, "max_features": "sqrt"}),
    ("reproduced_xgboost", "XGBoost", "none", False,
     {"n_estimators": 300, "max_depth": 5, "learning_rate": 0.1, "subsample": 0.9,
      "colsample_bytree": 0.9}),
]


def fit(spec, X, y):
    family, imbalance = spec["family"], spec["imbalance"]
    weighted = imbalance == "class weight"
    pipe = build_pipeline(make_model(family, spec["params"], balanced=weighted),
                          spec["features"], smote=imbalance == "SMOTE", scale=spec["scale"])
    extra = {}
    if weighted and family == "XGBoost":
        extra["model__sample_weight"] = compute_sample_weight("balanced", y)
    return pipe.fit(X, y, **extra)


def out_of_fold(spec, X, y):
    """Each training row is scored by a model that never saw it (SMOTE stays inside the fold)."""
    proba = np.zeros((len(y), len(LABELS)))
    for train_idx, valid_idx in FOLDS.split(X, y):
        model = fit(spec, X.iloc[train_idx], y[train_idx])
        proba[valid_idx] = model.predict_proba(X.iloc[valid_idx])
    return proba / proba.sum(axis=1, keepdims=True)  # float32 rounding from XGBoost


def tune_weights(proba, y):
    grid = np.round(np.geomspace(0.25, 10, 30), 3)
    candidates = [(f1_score(y, decide(proba, [a, b, 1.0]), average="macro"), [float(a), float(b), 1.0])
                  for a in grid for b in grid]
    return max([(f1_score(y, decide(proba, ARGMAX), average="macro"), ARGMAX)] + candidates,
               key=lambda item: item[0])[1]


def thin(*arrays, points=150):
    keep = np.unique(np.linspace(0, len(arrays[0]) - 1, min(points, len(arrays[0]))).astype(int))
    return [np.round(np.asarray(a)[keep], 4).tolist() for a in arrays]


def curves(y, proba):
    """One-vs-rest curves per class, plus 'Any adverse' = Late or Defaulted."""
    targets = {name: ((y == i).astype(int), proba[:, i]) for i, name in enumerate(LABELS[:2])}
    targets[LABELS[2]] = ((y == 2).astype(int), proba[:, 2])
    targets["Any adverse"] = ((y != 2).astype(int), 1 - proba[:, 2])
    out = {}
    for name, (truth, score) in targets.items():
        fpr, tpr, _ = roc_curve(truth, score)
        precision, recall, _ = precision_recall_curve(truth, score)
        fpr, tpr = thin(fpr, tpr)
        precision, recall = thin(precision, recall)
        thresholds = []
        for t in np.round(np.arange(0.05, 0.96, 0.025), 3):
            flag = score >= t
            hit = int((flag & (truth == 1)).sum())
            p = hit / flag.sum() if flag.sum() else None
            r = hit / truth.sum()
            thresholds.append({"threshold": float(t), "precision": p, "recall": r,
                               "f1": 2 * hit / (flag.sum() + truth.sum()), "flagged": float(flag.mean())})
        out[name] = {"roc": {"fpr": fpr, "tpr": tpr}, "pr": {"precision": precision, "recall": recall},
                     "roc_auc": float(roc_auc_score(truth, score)),
                     "pr_auc": float(average_precision_score(truth, score)),
                     "prevalence": float(truth.mean()), "thresholds": thresholds}
    return out


def run(spec, X_train, y_train, X_test, y_test):
    oof = out_of_fold(spec, X_train, y_train)
    weights = tune_weights(oof, y_train) if spec["tune"] else ARGMAX
    start = time.perf_counter()
    model = fit(spec, X_train, y_train)
    seconds = time.perf_counter() - start

    proba = model.predict_proba(X_test)
    proba = proba / proba.sum(axis=1, keepdims=True)
    cm = confusion(y_test, decide(proba, weights))
    curve = curves(y_test, proba)
    test = metrics_from_confusion(cm)
    test.update(
        roc_auc=float(np.mean([curve[c]["roc_auc"] for c in LABELS])),
        pr_auc=float(np.mean([curve[c]["pr_auc"] for c in LABELS])),
        defaulted_pr_auc=curve["Defaulted"]["pr_auc"],
        adverse_pr_auc=curve["Any adverse"]["pr_auc"],
        log_loss=float(log_loss(y_test, proba)),
        brier=float(((proba - np.eye(len(LABELS))[y_test]) ** 2).sum(axis=1).mean()),
        macro_f1_argmax=float(f1_score(y_test, decide(proba, ARGMAX), average="macro")),
    )
    importance = permutation_importance(model, X_test, y_test, scoring="neg_log_loss",
                                        n_repeats=5, random_state=SEED)
    counts = np.bincount(y_train, minlength=len(LABELS)).tolist()
    result = {
        **{k: spec[k] for k in ("id", "name", "stage", "family", "imbalance", "params")},
        "model": spec["family"],
        "features": list(model.named_steps["encode"].get_feature_names_out()),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "fit_seconds": round(seconds, 2),
        "decision_weights": weights,
        "validation": {"method": "5-fold stratified CV on the training split (out-of-fold)",
                       "macro_f1": float(f1_score(y_train, decide(oof, weights), average="macro")),
                       "log_loss": float(log_loss(y_train, oof))},
        "train_macro_f1": float(f1_score(y_train, decide(model.predict_proba(X_train), weights),
                                         average="macro")),
        "test": test,
        "confusion_matrix": cm,
        "curves": curve,
        "importance": [{"feature": f, "mean": float(m), "std": float(s)} for f, m, s in
                       zip(RAW, importance.importances_mean, importance.importances_std)],
        "train_class_counts": {"before": dict(zip(LABELS, counts)),
                               "after": dict(zip(LABELS, [max(counts)] * len(LABELS)
                                                 if spec["imbalance"] == "SMOTE" else counts))},
    }
    return result, model


def specs(X_train, y_train):
    out = [{"id": i, "name": f"{family} (original script)", "stage": "reproduced", "family": family,
            "features": features, "scale": scale,
            "imbalance": "class weight", "params": params, "tune": False}
           for i, family, features, scale, params in BASELINES]
    base = {"stage": "improved", "features": "ratio", "scale": True, "tune": True}
    out.append({**base, "id": "baseline_majority", "name": "Majority-class baseline", "family": "Dummy",
                "imbalance": "none", "params": {}, "tune": False, "stage": "reference"})
    for family, grid in SEARCH.items():
        search = GridSearchCV(build_pipeline(make_model(family, {})),
                              {f"model__{k}": v for k, v in grid.items()},
                              scoring="neg_log_loss", cv=FOLDS)
        search.fit(X_train, y_train)
        params = {k.split("__")[1]: v for k, v in search.best_params_.items()}
        slug = family.lower().replace(" ", "_")
        for imbalance, tag in [("none", "plain"), ("class weight", "weighted"), ("SMOTE", "smote")]:
            out.append({**base, "id": f"improved_{slug}_{tag}", "family": family, "imbalance": imbalance,
                        "name": f"{family} ({'no resampling' if imbalance == 'none' else imbalance})",
                        "params": params})
    return out


def pick_best(results):
    """Highest validation macro F1; within 0.002 (noise), the better-calibrated model. Test is not used."""
    pool = [r for r in results if r["stage"] != "reference"]
    top = max(r["validation"]["macro_f1"] for r in pool)
    return min((r for r in pool if top - r["validation"]["macro_f1"] <= 0.002),
               key=lambda r: r["validation"]["log_loss"])


def split():
    X, y = load_data()
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)


def evaluate():
    if not MODEL_PATH.exists():
        sys.exit("No saved model. Run: python train.py")
    bundle = joblib.load(MODEL_PATH)
    _, X_test, _, y_test = split()
    pred = decide(bundle["pipeline"].predict_proba(X_test), bundle["weights"])
    now = metrics_from_confusion(confusion(y_test, pred))
    recorded = json.loads((EXPERIMENTS / f"{bundle['experiment_id']}.json").read_text())
    print(bundle["experiment_id"], {k: round(now[k], 4) for k in (PRIMARY, "accuracy", "defaulted_f1")})
    if confusion(y_test, pred) != recorded["confusion_matrix"]:
        sys.exit("MISMATCH: saved model does not reproduce the recorded confusion matrix")
    print("OK: matches the recorded confusion matrix")


def main(force):
    if EXPERIMENTS.exists() and any(EXPERIMENTS.glob("*.json")) and not force:
        sys.exit("Results already exist in reports/experiments. Use --force to replace them.")
    EXPERIMENTS.mkdir(parents=True, exist_ok=True)
    X_train, X_test, y_train, y_test = split()
    historical = json.loads((REPORTS / "historical_results.json").read_text())["experiments"]
    results, models = [], {}
    for spec in specs(X_train, y_train):
        result, model = run(spec, X_train, y_train, X_test, y_test)
        old = next((h for h in historical if h["id"] == spec["id"].replace("reproduced", "historical")), None)
        if spec["stage"] == "reproduced" and old:
            result["matches_historical"] = result["confusion_matrix"] == old["confusion_matrix"]
        results.append(result)
        models[result["id"]] = model
        (EXPERIMENTS / f"{result['id']}.json").write_text(json.dumps(result))
        print(f"{result['id']:42s} cv={result['validation']['macro_f1']:.4f} "
              f"test={result['test'][PRIMARY]:.4f} {result.get('matches_historical', '')}")

    best = pick_best(results)
    rows = [{"id": h["id"], "name": h["name"], "stage": "historical", "model": h["model"],
             "imbalance": h["imbalance"], **metrics_from_confusion(h["confusion_matrix"])} for h in historical]
    rows += [{**{k: r[k] for k in ("id", "name", "stage", "model", "imbalance", "fit_seconds", "train_macro_f1")},
              "cv_macro_f1": r["validation"]["macro_f1"], **r["test"]} for r in results]
    table = pd.DataFrame(rows).drop(columns="per_class")
    table.sort_values(PRIMARY, ascending=False).to_csv(REPORTS / "model_comparison.csv", index=False)

    (REPORTS / "best_model.json").write_text(json.dumps({
        "id": best["id"], "name": best["name"], "primary_metric": PRIMARY,
        "selection_rule": pick_best.__doc__,
        "validation_macro_f1": best["validation"]["macro_f1"],
        "test": best["test"]}, indent=2))
    (REPORTS / "metadata.json").write_text(json.dumps({
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": DATA.name, "dataset_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
        "rows": len(y_train) + len(y_test), "train_rows": len(y_train), "test_rows": len(y_test),
        "labels": LABELS, "seed": SEED, "primary_metric": PRIMARY,
        "split": "Stratified 80/20 hold-out, random_state=42",
        "python": platform.python_version(),
        "packages": {p: version(p) for p in ("numpy", "pandas", "scikit-learn", "xgboost", "imbalanced-learn")},
    }, indent=2))
    MODEL_PATH.parent.mkdir(exist_ok=True)
    typical = {c: (X_train[c].median() if X_train[c].dtype.kind in "if" else X_train[c].mode()[0]) for c in RAW}
    ranges = {c: ([int(X_train[c].min()), int(X_train[c].max())] if X_train[c].dtype.kind in "if"
                  else sorted(X_train[c].unique())) for c in RAW}
    joblib.dump({"pipeline": models[best["id"]], "weights": best["decision_weights"],
                 "experiment_id": best["id"], "typical": typical, "ranges": ranges}, MODEL_PATH)
    print("BEST:", best["id"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    evaluate() if args.evaluate else main(args.force)
