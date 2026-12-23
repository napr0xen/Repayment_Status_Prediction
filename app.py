"""BNPL Credit Risk Intelligence dashboard.  Run:  streamlit run app.py"""
import json

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from bnpl_ml import (CATEGORICAL, DATA, EXPERIMENTS, LABELS, MODEL_PATH, NUMERIC, RAW, REPORTS,
                     decide, metrics_from_confusion)

CLASS_COLORS = alt.Scale(domain=LABELS, range=["#dc3c3d", "#fbb315", "#0aac23"])
STAGE_COLORS = alt.Scale(domain=["historical", "reproduced", "improved", "reference"],
                         range=["#257de0", "#f47230", "#00b894", "#9c9c9c"])
METRICS = {
    "macro_f1": "Macro F1 (primary)", "cv_macro_f1": "Validation macro F1", "accuracy": "Accuracy",
    "balanced_accuracy": "Balanced accuracy", "macro_precision": "Macro precision",
    "macro_recall": "Macro recall", "defaulted_f1": "Defaulted F1", "defaulted_recall": "Defaulted recall",
    "defaulted_precision": "Defaulted precision", "defaulted_pr_auc": "Defaulted PR-AUC",
    "adverse_pr_auc": "Any-adverse PR-AUC", "roc_auc": "ROC-AUC (macro)", "pr_auc": "PR-AUC (macro)",
    "log_loss": "Log loss (lower is better)", "fit_seconds": "Training time (s)",
}


# ---------------------------------------------------------------- data access (cached)
def signature():
    """Changes whenever a report file changes, so new experiments appear without a restart."""
    return tuple(sorted((p.name, p.stat().st_mtime_ns) for p in REPORTS.rglob("*.json")))


def read_json(path, problems):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        problems.append(path.name)
        return None


@st.cache_data
def load_reports(_signature):
    problems, experiments = [], {}
    old = read_json(REPORTS / "historical_results.json", problems) or {"experiments": []}
    for item in old["experiments"]:
        experiments[item["id"]] = {**item, "stage": "historical", "test": metrics_from_confusion(item["confusion_matrix"])}
    for path in sorted(EXPERIMENTS.glob("*.json")):
        item = read_json(path, problems)
        if item and {"id", "test", "confusion_matrix"} <= item.keys():
            experiments[item["id"]] = item
        elif item:
            problems.append(path.name)
    best = read_json(REPORTS / "best_model.json", problems)
    meta = read_json(REPORTS / "metadata.json", problems)
    return experiments, best, meta, problems


def comparison_table(experiments):
    rows = []
    for e in experiments.values():
        rows.append({"id": e["id"], "Experiment": e["name"], "Stage": e["stage"],
                     **{k: v for k, v in e["test"].items() if k != "per_class"},
                     "cv_macro_f1": e.get("validation", {}).get("macro_f1"),
                     "fit_seconds": e.get("fit_seconds")})
    table = pd.DataFrame(rows).reindex(columns=["id", "Experiment", "Stage", *METRICS])
    table["Label"] = table["Experiment"] + " · " + table["Stage"]
    return table.sort_values("macro_f1", ascending=False, ignore_index=True)


@st.cache_data
def load_dataset(_mtime):
    return pd.read_csv(DATA, usecols=RAW + ["Repayment_Status"])  # no transaction IDs


@st.cache_resource
def load_model(_mtime):
    return joblib.load(MODEL_PATH)


def chart(c):
    st.altair_chart(c, width="stretch")


def bars(frame, x, y, color=None, sort="-x", fmt=".3f", height=None):
    enc = dict(y=alt.Y(f"{y}:N", sort=sort, title=None, axis=alt.Axis(labelLimit=380)),
               x=alt.X(f"{x}:Q", title=None), tooltip=[y, alt.Tooltip(f"{x}:Q", format=fmt)])
    if color is not None:
        enc["color"] = color
    c = alt.Chart(frame).mark_bar(cornerRadiusEnd=4).encode(**enc)
    return c.properties(height=height or max(120, 26 * len(frame)))


def pick_experiment(key, need=None):
    usable = {i: e for i, e in experiments.items() if need is None or need in e}
    if not usable:
        st.info("No experiment has this data yet. Run `python train.py`.")
        st.stop()
    ids = list(usable)
    default = ids.index(best["id"]) if best and best["id"] in usable else 0
    chosen = st.selectbox("Experiment", ids, index=default, key=key,
                          format_func=lambda i: f"{usable[i]['name']} · {usable[i]['stage']}")
    return usable[chosen]


def num(value, fmt=".3f"):
    return "not recorded" if value is None or pd.isna(value) else format(value, fmt)


# ---------------------------------------------------------------- pages
def overview():
    st.title("BNPL Credit Risk Intelligence")
    if not best or best["id"] not in experiments:
        st.warning("No trained results found. Run `python train.py` to generate them.")
        st.dataframe(comparison_table(experiments)[["Label", "macro_f1", "accuracy"]], hide_index=True)
        return
    champion, test = experiments[best["id"]], best["test"]
    st.subheader(f"Best model: {champion['name']}")
    st.caption("Chosen on cross-validation of the training data; scores below are on the 20% hold-out test set.")
    cards = [("Macro F1", "macro_f1"), ("Accuracy", "accuracy"), ("Precision (macro)", "macro_precision"),
             ("Recall (macro)", "macro_recall"), ("F1 (weighted)", "weighted_f1"), ("ROC-AUC", "roc_auc"),
             ("PR-AUC (macro)", "pr_auc"), ("Defaulted F1", "defaulted_f1")]
    for row in (cards[:4], cards[4:]):
        for col, (label, key) in zip(st.columns(4), row):
            col.metric(label, num(test.get(key)), border=True)
    a, b, c = st.columns(3)
    a.metric("Dataset rows", f"{meta['rows']:,}" if meta else "unknown", border=True)
    b.metric("Trained runs", sum(e["stage"] != "historical" for e in experiments.values()), border=True)
    c.metric("Historical results", sum(e["stage"] == "historical" for e in experiments.values()), border=True)
    st.warning(f"**What this means:** of every 100 customers who defaulted in the test set, this model flags "
               f"about **{test['defaulted_recall']*100:.0f}** as Defaulted, and only about "
               f"**{test['defaulted_precision']*100:.0f}** of every 100 Defaulted flags are correct. "
               "It is a weak screening signal, not a basis for lending decisions.")
    left, right = st.columns(2)
    with left:
        st.markdown("**Repayment class distribution**")
        if DATA.exists():
            counts = load_dataset(DATA.stat().st_mtime_ns)["Repayment_Status"].value_counts().rename_axis("Class").reset_index(name="Customers")
            chart(bars(counts, "Customers", "Class", alt.Color("Class:N", scale=CLASS_COLORS, legend=None), fmt=",d"))
        else:
            st.info("Dataset file not found.")
    with right:
        st.markdown("**Top experiments by test macro F1**")
        top = comparison_table(experiments).head(6)
        chart(bars(top, "macro_f1", "Label", alt.Color("Stage:N", scale=STAGE_COLORS)))


def dataset():
    st.title("Dataset intelligence")
    if not DATA.exists():
        st.error("Dataset file not found.")
        return
    df = load_dataset(DATA.stat().st_mtime_ns)
    cols = st.columns(3)
    for col, name in zip(cols, CATEGORICAL):
        picked = col.multiselect(name.replace("_", " "), sorted(df[name].dropna().unique()))
        if picked:
            df = df[df[name].isin(picked)]
    if len(df) < 20:
        st.info("Fewer than 20 rows match; hidden to protect individual records.")
        return
    a, b, c = st.columns(3)
    a.metric("Observations", f"{len(df):,}", border=True)
    b.metric("Repayment classes", df["Repayment_Status"].nunique(), border=True)
    c.metric("Missing values", int(df.isna().sum().sum()), border=True)
    counts = df["Repayment_Status"].value_counts().rename_axis("Class").reset_index(name="Customers")
    chart(bars(counts, "Customers", "Class", alt.Color("Class:N", scale=CLASS_COLORS, legend=None), fmt=",d"))

    st.subheader("Feature distributions and outcome rates")
    feature = st.selectbox("Feature", RAW, index=RAW.index("Credit_Score"))
    if feature in NUMERIC:
        groups = pd.cut(df[feature], 12).map(lambda i: f"{i.left:,.0f} – {i.right:,.0f}").astype(str)
        order = list(dict.fromkeys(groups.iloc[np.argsort(df[feature].to_numpy(), kind="stable")]))
    else:
        groups, order = df[feature], sorted(df[feature].unique())
    table = pd.crosstab(groups.rename("Group"), df["Repayment_Status"])
    table = table[table.sum(axis=1) >= 20]
    long = table.reset_index().melt("Group", var_name="Class", value_name="Customers")
    long["Share"] = long["Customers"] / long.groupby("Group")["Customers"].transform("sum")
    base = alt.Chart(long).encode(x=alt.X("Group:N", sort=order, title=feature.replace("_", " ")),
                                  color=alt.Color("Class:N", scale=CLASS_COLORS),
                                  tooltip=["Group", "Class", "Customers", alt.Tooltip("Share:Q", format=".1%")])
    chart(base.mark_bar().encode(y=alt.Y("Customers:Q")))
    chart(base.mark_bar().encode(y=alt.Y("Share:Q", axis=alt.Axis(format="%"), title="Share of group")))

    st.subheader("Correlation between numeric features and outcomes")
    frame = df[NUMERIC].copy()
    frame["Defaulted"] = (df["Repayment_Status"] == "Defaulted").astype(int)
    frame["Any adverse"] = (df["Repayment_Status"] != "Paid On Time").astype(int)
    corr = frame.corr().rename_axis("a").reset_index().melt("a", var_name="b", value_name="r").dropna()
    base = alt.Chart(corr).encode(x=alt.X("a:N", title=None), y=alt.Y("b:N", title=None))
    chart(base.mark_rect().encode(color=alt.Color("r:Q", scale=alt.Scale(domain=[-1, 0, 1], range=["#1757ac", "#d9d9d9", "#dc3c3d"])),
                                  tooltip=["a", "b", alt.Tooltip("r:Q", format=".3f")])
          + base.mark_text(color="#000").encode(text=alt.Text("r:Q", format=".2f")))
    st.caption("Correlation is linear association only; it does not show cause.")

    smote = next((e for e in experiments.values() if e.get("imbalance") == "SMOTE" and "train_class_counts" in e), None)
    if smote:
        st.subheader("SMOTE: training data before and after")
        counts = pd.DataFrame(smote["train_class_counts"]).rename_axis("Class").reset_index().melt("Class", var_name="Stage", value_name="Rows")
        chart(alt.Chart(counts).mark_bar(cornerRadiusEnd=4).encode(
            x=alt.X("Stage:N", sort=["before", "after"], title=None), xOffset=alt.XOffset("Class:N", sort=LABELS),
            y="Rows:Q", color=alt.Color("Class:N", scale=CLASS_COLORS), tooltip=["Class", "Stage", "Rows"]))
        st.caption("Full training split (ignores the filters above). The test set is never resampled.")


def comparison():
    st.title("Model comparison")
    table = comparison_table(experiments)
    stages = st.multiselect("Stages", sorted(table["Stage"].unique()), default=sorted(table["Stage"].unique()))
    metric = st.selectbox("Metric", list(METRICS), format_func=METRICS.get)
    view = table[table["Stage"].isin(stages)]
    plotted = view.dropna(subset=[metric])
    if plotted.empty:
        st.info("No selected experiment recorded this metric.")
    else:
        lower = metric in ("log_loss", "fit_seconds")
        chart(bars(plotted, metric, "Label", alt.Color("Stage:N", scale=STAGE_COLORS), sort="x" if lower else "-x"))
        if len(plotted) < len(view):
            st.caption(f"{len(view) - len(plotted)} experiment(s) did not record this metric.")
    st.subheader("Ranking (test macro F1)")
    if best:
        st.caption(f"★ = selected model. Selection uses validation macro F1, so it need not be rank 1 on test.")
    show = view.copy()
    show.insert(0, "Rank", range(1, len(show) + 1))
    show.insert(1, "★", np.where(best is not None and show["id"] == (best or {}).get("id"), "★", ""))
    st.dataframe(show.drop(columns=["id", "Label"]).rename(columns=METRICS), hide_index=True)
    both = view.dropna(subset=["cv_macro_f1"]).melt(["Label"], ["cv_macro_f1", "macro_f1"], "Split", "Macro F1")
    if not both.empty:
        st.subheader("Validation vs test")
        both["Split"] = both["Split"].map({"cv_macro_f1": "Validation (CV)", "macro_f1": "Test"})
        chart(alt.Chart(both).mark_point(size=90, filled=True).encode(
            y=alt.Y("Label:N", title=None, axis=alt.Axis(labelLimit=380)),
            x=alt.X("Macro F1:Q", scale=alt.Scale(zero=False)), color="Split:N", shape="Split:N",
            tooltip=["Label", "Split", alt.Tooltip("Macro F1:Q", format=".4f")]))


def performance():
    st.title("Classification performance")
    e = pick_experiment("perf")
    test, cm = e["test"], np.array(e["confusion_matrix"])
    st.subheader("Confusion matrix")
    st.caption("Rows are what really happened. A defaulter predicted 'Paid On Time' is a likely loss; "
               "a good payer predicted 'Defaulted' is a lost sale.")
    long = pd.DataFrame([{"Actual": a, "Predicted": p, "Customers": int(cm[i, j]), "Share": cm[i, j] / cm[i].sum()}
                         for i, a in enumerate(LABELS) for j, p in enumerate(LABELS)])
    base = alt.Chart(long).encode(x=alt.X("Predicted:N", sort=LABELS), y=alt.Y("Actual:N", sort=LABELS),
                                  tooltip=["Actual", "Predicted", "Customers", alt.Tooltip("Share:Q", format=".1%")])
    chart((base.mark_rect().encode(color=alt.Color("Share:Q", scale=alt.Scale(range=["#cce3fd", "#0e3d7e"]), title="Share of actual"))
           + base.mark_text(fontSize=15).encode(text="Customers:Q", color=alt.condition("datum.Share > 0.45", alt.value("white"), alt.value("black"))))
          .properties(height=300))
    st.subheader("Classification report")
    report = pd.DataFrame(test["per_class"])
    st.dataframe(report, hide_index=True)
    long = report.melt("class", ["precision", "recall", "f1"], "Measure", "Score")
    chart(alt.Chart(long).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("class:N", sort=LABELS, title=None), xOffset=alt.XOffset("Measure:N", sort=["precision", "recall", "f1"]),
        y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("Measure:N", scale=alt.Scale(range=["#257de0", "#f47230", "#00b894"])),
        tooltip=["class", "Measure", alt.Tooltip("Score:Q", format=".3f")]))
    st.caption("Precision: how many flags are right. Recall: how many real cases are caught.")

    if "curves" not in e:
        st.info("This experiment saved no probabilities, so ROC, PR and threshold views are unavailable.")
        return
    target = st.selectbox("Outcome to detect", list(e["curves"]))
    curve = e["curves"][target]
    left, right = st.columns(2)
    with left:
        st.markdown(f"**ROC curve** (AUC {curve['roc_auc']:.3f})")
        chart(alt.Chart(pd.DataFrame(curve["roc"])).mark_line(strokeWidth=2).encode(
            x=alt.X("fpr:Q", title="False positive rate"), y=alt.Y("tpr:Q", title="True positive rate"), tooltip=["fpr", "tpr"])
            + alt.Chart(pd.DataFrame({"x": [0, 1]})).mark_line(strokeDash=[4, 4], color="gray").encode(x="x", y="x"))
    with right:
        st.markdown(f"**Precision-recall curve** (AP {curve['pr_auc']:.3f}, random = {curve['prevalence']:.3f})")
        chart(alt.Chart(pd.DataFrame(curve["pr"])).mark_line(strokeWidth=2).encode(
            x=alt.X("recall:Q", title="Recall"), y=alt.Y("precision:Q", title="Precision"), order="recall:Q",
            tooltip=["recall", "precision"])
            + alt.Chart(pd.DataFrame({"y": [curve["prevalence"]]})).mark_rule(strokeDash=[4, 4], color="gray").encode(y="y"))
    st.subheader("Threshold analysis")
    st.caption("Flag a customer when the predicted probability of the outcome is at least the threshold. "
               "Exploratory, computed on the test set: do not choose an operating threshold from this chart.")
    frame = pd.DataFrame(curve["thresholds"])
    long = frame.melt("threshold", ["precision", "recall", "f1", "flagged"], "Measure", "Value").dropna()
    value = st.select_slider("Threshold", frame["threshold"].tolist(), value=0.2)
    chart(alt.Chart(long).mark_line(strokeWidth=2).encode(
        x="threshold:Q", y="Value:Q", color="Measure:N", tooltip=["threshold", "Measure", alt.Tooltip("Value:Q", format=".3f")])
        + alt.Chart(pd.DataFrame({"threshold": [value]})).mark_rule(color="gray").encode(x="threshold:Q"))
    row = frame[frame["threshold"] == value].iloc[0]
    for col, key in zip(st.columns(4), ["precision", "recall", "f1", "flagged"]):
        col.metric({"flagged": "Customers flagged"}.get(key, key.title()), num(row[key], ".1%"), border=True)


def features():
    st.title("Feature intelligence")
    e = pick_experiment("feat", need="importance")
    frame = pd.DataFrame(e["importance"])
    st.markdown("**Permutation importance**: how much test log loss worsens when one input is shuffled.")
    chart(bars(frame, "mean", "feature", fmt=".4f"))
    st.caption("This is what the model relies on. It is not proof that a feature causes late payment or default, "
               "and correlated features can share or hide importance.")
    with_data = {i: x for i, x in experiments.items() if "importance" in x}
    others = st.multiselect("Compare experiments", list(with_data), default=[e["id"]],
                            format_func=lambda i: with_data[i]["name"] + " · " + with_data[i]["stage"])
    if others:
        long = pd.concat(pd.DataFrame(with_data[i]["importance"]).assign(Experiment=with_data[i]["name"]) for i in others)
        chart(alt.Chart(long).mark_bar(cornerRadiusEnd=4).encode(
            y=alt.Y("feature:N", sort="-x", title=None), yOffset="Experiment:N", x=alt.X("mean:Q", title="Importance"),
            color=alt.Color("Experiment:N", legend=alt.Legend(orient="bottom", columns=1, labelLimit=500)),
            tooltip=["Experiment", "feature", alt.Tooltip("mean:Q", format=".4f")]))


def predict():
    st.title("Prediction explorer")
    if not MODEL_PATH.exists():
        st.info("No trained model file. Run `python train.py` first.")
        return
    try:
        bundle = load_model(MODEL_PATH.stat().st_mtime_ns)
    except Exception:
        st.error("The saved model could not be loaded. Retrain with `python train.py --force`.")
        return
    st.warning("A model estimate for exploration only. It is not a guaranteed outcome or a lending decision.")
    values = {}
    columns = st.columns(2)
    for i, name in enumerate(RAW):
        col, allowed = columns[i % 2], bundle["ranges"][name]
        label = name.replace("_", " ")
        if name in NUMERIC:
            low, high = allowed
            values[name] = col.number_input(f"{label} ({low:,} – {high:,})", low, high, int(bundle["typical"][name]))
        else:
            values[name] = col.selectbox(label, allowed, index=allowed.index(bundle["typical"][name]))
    if any(v is None for v in values.values()):
        st.error("Please fill in every field.")
        return
    row = pd.DataFrame([values])
    variants = pd.DataFrame([{**values, name: bundle["typical"][name]} for name in RAW])
    proba = bundle["pipeline"].predict_proba(pd.concat([row, variants], ignore_index=True))
    p, weights = proba[0], bundle["weights"]
    st.subheader(f"Predicted class: {LABELS[int(decide(p[None, :], weights)[0])]}")
    b, c = st.columns(2)
    b.metric("Probability of late or default", f"{1 - p[2]:.1%}", border=True)
    c.metric("Probability of default", f"{p[0]:.1%}", border=True)
    chart(bars(pd.DataFrame({"Class": LABELS, "Probability": p}), "Probability", "Class",
               alt.Color("Class:N", scale=CLASS_COLORS, legend=None), fmt=".1%"))
    st.caption("Classification rule: the class with the largest (probability × weight) wins. Weights: "
               + ", ".join(f"{n} ×{w:g}" for n, w in zip(LABELS, weights))
               + ". So a customer can be classed Defaulted even when default is not the likeliest outcome.")
    st.subheader("Why this estimate")
    effect = pd.DataFrame({"Input": [n.replace("_", " ") for n in RAW], "Change": (1 - p[2]) - (1 - proba[1:, 2])})
    if (effect["Change"].abs() < 0.0005).all():
        st.info("Every input is at (or behaves like) its typical value. Change one to see its effect.")
        return
    chart(bars(effect, "Change", "Input", fmt="+.1%", height=260,
               sort=alt.EncodingSortField("Change", order="descending")))
    st.caption("Change in late-or-default probability compared with replacing that one input by the typical "
               "training value. Effects do not add up and are not causal.")


def information():
    st.title("Model information")
    e = pick_experiment("info")
    if e["stage"] == "historical":
        st.write(f"Original script `{e['script']}`; results recovered from `{e['source']}`. "
                 "Training date, parameters found by search and probabilities were not saved.")
    st.table(pd.DataFrame([
        ("Model", e["model"]), ("Trained at (UTC)", e.get("trained_at", "not recorded")),
        ("Class imbalance", e.get("imbalance", "not recorded")),
        ("Parameters", json.dumps(e.get("params")) if "params" in e else "not recorded"),
        ("Model inputs", ", ".join(e.get("features", [])) or "not recorded"),
        ("Decision weights", str(e.get("decision_weights", "not recorded"))),
        ("Validation", e.get("validation", {}).get("method", "not recorded")),
    ], columns=["Field", "Value"]).set_index("Field"))
    st.subheader("Evaluation setup and data source")
    st.json(meta or {"note": "metadata.json not found"})
    st.caption("Numeric inputs are standardised and categorical inputs one-hot encoded, fitted on training data only. "
               "SMOTE, where used, runs inside the training pipeline only.")


st.set_page_config(page_title="BNPL Credit Risk Intelligence", layout="wide")
experiments, best, meta, problems = load_reports(signature())
if problems:
    st.sidebar.error("Unreadable report files skipped: " + ", ".join(problems))
if not experiments:
    st.error("No experiment results found. Run `python train.py`.")
    st.stop()
st.navigation([
    st.Page(overview, title="Executive overview", default=True),
    st.Page(dataset, title="Dataset intelligence"),
    st.Page(comparison, title="Model comparison"),
    st.Page(performance, title="Classification performance"),
    st.Page(features, title="Feature intelligence"),
    st.Page(predict, title="Prediction explorer"),
    st.Page(information, title="Model information"),
]).run()
