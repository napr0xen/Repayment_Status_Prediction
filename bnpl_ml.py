"""Shared data, feature, model and metric code for train.py and app.py."""
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).parent
DATA = ROOT / "bnpl_dataset.csv"
REPORTS = ROOT / "reports"
EXPERIMENTS = REPORTS / "experiments"
MODEL_PATH = ROOT / "models" / "best_model.joblib"

SEED = 42
TARGET = "Repayment_Status"
# Same order as the LabelEncoder used by the original scripts.
LABELS = ["Defaulted", "Late Payment", "Paid On Time"]
NUMERIC = ["Customer_Age", "Annual_Income", "Credit_Score", "Purchase_Amount"]
CATEGORICAL = ["Gender", "Purchase_Category", "BNPL_Provider"]
RAW = NUMERIC + CATEGORICAL


def load_data():
    df = pd.read_csv(DATA)
    y = df[TARGET].map({name: i for i, name in enumerate(LABELS)})
    if y.isna().any():
        raise ValueError(f"Unknown values in {TARGET}: expected {LABELS}")
    return df[RAW], y.astype(int).to_numpy()


def add_features(X, kind):
    """Row-wise features only (nothing is learned from data, so nothing can leak)."""
    X = X.copy()
    ratio = X["Purchase_Amount"] / X["Annual_Income"]
    score = X["Credit_Score"]
    if kind in ("ratio", "logistic", "forest"):
        X["Purchase_Income_Ratio"] = ratio
    if kind == "logistic":  # logistic_regression.py
        X["Credit_Category"] = np.select([score < 580, score < 700], ["Poor", "Average"], "Good")
    if kind == "forest":  # random_forest_NOSMOTE.py
        X["Remaining_Income"] = X["Annual_Income"] - X["Purchase_Amount"]
        X["Purchase_Burden"] = ratio * 100
        X["Age_Income"] = X["Customer_Age"] * X["Annual_Income"]
        X["Credit_Category"] = np.select([score < 550, score < 650, score < 750],
                                         ["Very Poor", "Poor", "Good"], "Excellent")
    return X


def build_pipeline(model, features="ratio", smote=False, scale=True):
    sample = add_features(pd.DataFrame([[30, 50000, 600, 100, "a", "b", "c"]], columns=RAW), features)
    categorical = [c for c in sample.columns if c in CATEGORICAL + ["Credit_Category"]]
    numeric = [c for c in sample.columns if c not in categorical]
    steps = [
        ("features", FunctionTransformer(add_features, kw_args={"kind": features})),
        ("encode", ColumnTransformer([
            ("num", StandardScaler() if scale else "passthrough", numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical)])),
    ]
    if smote:  # imblearn only resamples during fit, never at predict time
        steps.append(("smote", SMOTE(random_state=SEED)))
    steps.append(("model", model))
    return Pipeline(steps)


def make_model(family, params, balanced=False):
    weight = "balanced" if balanced else None
    if family == "Logistic Regression":
        return LogisticRegression(max_iter=5000, class_weight=weight, **params)
    if family == "Random Forest":
        return RandomForestClassifier(random_state=SEED, n_jobs=-1, class_weight=weight, **params)
    if family == "XGBoost":  # balancing is passed to fit() as sample_weight
        return XGBClassifier(random_state=SEED, n_jobs=-1, eval_metric="mlogloss", **params)
    return DummyClassifier(strategy="prior")


def decide(proba, weights):
    """Predicted class = largest probability after per-class decision weights."""
    return np.argmax(proba * np.asarray(weights), axis=1)


def metrics_from_confusion(cm):
    """All label-based metrics from a confusion matrix, so old and new results share one formula."""
    cm = np.asarray(cm)
    actual, predicted = np.indices(cm.shape)
    y_true = np.repeat(actual.ravel(), cm.ravel())
    y_pred = np.repeat(predicted.ravel(), cm.ravel())
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=range(len(LABELS)), zero_division=0)
    weighted = support / support.sum()
    return {
        "macro_f1": float(f1.mean()),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "weighted_f1": float((f1 * weighted).sum()),
        "defaulted_precision": float(precision[0]),
        "defaulted_recall": float(recall[0]),
        "defaulted_f1": float(f1[0]),
        "per_class": [{"class": name, "precision": float(p), "recall": float(r), "f1": float(f),
                       "support": int(s)}
                      for name, p, r, f, s in zip(LABELS, precision, recall, f1, support)],
    }


def confusion(y_true, y_pred):
    return confusion_matrix(y_true, y_pred, labels=range(len(LABELS))).tolist()
