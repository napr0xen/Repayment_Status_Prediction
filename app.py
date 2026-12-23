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
ACCENT, ACCENT_SOFT, QUIET = "#2370cd", "#84b9f3", "#8a8a8a"
METRICS = {
    "macro_f1": "Macro F1 (primary)", "cv_macro_f1": "Validation macro F1", "accuracy": "Accuracy",
    "balanced_accuracy": "Balanced accuracy", "macro_precision": "Macro precision",
    "macro_recall": "Macro recall", "defaulted_f1": "Defaulted F1", "defaulted_recall": "Defaulted recall",
    "defaulted_precision": "Defaulted precision", "defaulted_pr_auc": "Defaulted PR-AUC",
    "adverse_pr_auc": "Any-adverse PR-AUC", "roc_auc": "ROC-AUC (macro)", "pr_auc": "PR-AUC (macro)",
    "weighted_f1": "Weighted F1", "log_loss": "Log loss (lower is better)", "fit_seconds": "Training time (s)",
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


def pretty(name):
    return name.replace("_", " ")


def bars(frame, x, y, color=None, sort="-x", fmt=".3f", height=None):
    enc = dict(y=alt.Y(f"{y}:N", sort=sort, title=None, axis=alt.Axis(labelLimit=380, labelOverlap=False)),
               x=alt.X(f"{x}:Q", title=None), tooltip=[y, alt.Tooltip(f"{x}:Q", format=fmt)])
    if color is not None:
        enc["color"] = color
    c = alt.Chart(frame).mark_bar(cornerRadiusEnd=4, color=ACCENT).encode(**enc)
    return c.properties(height=height or max(160, 30 * len(frame)))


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


def dots(table, metric, ascending=False, step=30):
    """Scores on a zoomed axis; the selected model in the accent, everything else quiet."""
    table = table.assign(Selected=table["id"] == (best or {}).get("id"))
    base = alt.Chart(table).encode(
        y=alt.Y("Label:N", sort="x" if ascending else "-x", title=None,
                axis=alt.Axis(labelLimit=380, labelOverlap=False, grid=True)),
        x=alt.X(f"{metric}:Q", title=METRICS[metric], scale=alt.Scale(zero=False, padding=12)),
        color=alt.condition("datum.Selected", alt.value(ACCENT), alt.value(QUIET)),
        tooltip=["Label", alt.Tooltip(f"{metric}:Q", title=METRICS[metric], format=".4f")])
    return base.mark_circle(size=130, opacity=1).properties(height=max(200, step * len(table)))


def defaulters(cm):
    """What happened to every 100 customers who really defaulted, as 100 squares."""
    outcomes = [("Flagged as default", cm[0][0], ACCENT), ("Flagged as late", cm[0][1], ACCENT_SOFT),
                ("Missed: predicted on time", cm[0][2], QUIET)]
    exact = np.array([n for _, n, _ in outcomes]) * 100 / sum(cm[0])
    whole = np.floor(exact).astype(int)
    whole[np.argsort(whole - exact)[: 100 - whole.sum()]] += 1  # largest remainders, so the total is 100
    cells = pd.DataFrame({"Outcome": np.repeat([f"{name}: {n}" for (name, _, _), n in zip(outcomes, whole)], whole)})
    cells["x"], cells["y"] = cells.index % 10, cells.index // 10
    colors = alt.Scale(domain=list(dict.fromkeys(cells["Outcome"])), range=[c for _, n, c in outcomes if n])
    st.altair_chart(alt.Chart(cells).mark_square(size=380, opacity=1).encode(
        x=alt.X("x:O", axis=None), y=alt.Y("y:O", axis=None), tooltip=["Outcome"],
        color=alt.Color("Outcome:N", scale=colors, sort=None,
                        legend=alt.Legend(title=None, orient="top", columns=1, labelLimit=300)))
                    .properties(width=250, height=340).configure_view(strokeWidth=0), width="content")


# ---------------------------------------------------------------- pages
def overview():
    st.title("Repayment risk overview")
    if not best or best["id"] not in experiments:
        st.info("No trained results yet. Run `python train.py` to create them.")
        st.dataframe(comparison_table(experiments)[["Label", "macro_f1", "accuracy"]].rename(columns=METRICS),
                     hide_index=True)
        return
    champion, test = experiments[best["id"]], best["test"]
    originals = [e["test"]["macro_f1"] for e in experiments.values() if e["stage"] == "historical"]
    st.markdown(f"**{champion['name']}** is the selected model. It gives a weak screening signal and "
                "should not decide who gets credit.")
    left, right = st.columns([1, 2], gap="large")
    with left:
        st.metric("Macro F1 on the test set", num(test["macro_f1"]),
                  f"{test['macro_f1'] - max(originals):+.3f} vs best original model" if originals else None)
        st.caption("Average F1 across the three repayment classes. 1.000 would be perfect.")
    with right:
        st.markdown("**Of every 100 customers who defaulted**")
        defaulters(champion["confusion_matrix"])
    st.caption(f"Flags cut both ways: {test['defaulted_precision']:.0%} of customers flagged as default "
               "really did default.")

    st.subheader("Other test scores")
    cards = [("Accuracy", "accuracy"), ("Macro precision", "macro_precision"), ("Macro recall", "macro_recall"),
             ("Weighted F1", "weighted_f1"), ("ROC-AUC", "roc_auc"), ("PR-AUC", "pr_auc"),
             ("Defaulted F1", "defaulted_f1")]
    st.dataframe(pd.DataFrame([{label: num(test.get(key)) for label, key in cards}]), hide_index=True)
    trained = sum(e["stage"] != "historical" for e in experiments.values())
    rows = f"{meta['rows']:,} rows, " if meta else ""
    st.caption(f"Chosen by cross-validation on training data. {rows}{trained} trained runs and "
               f"{len(originals)} results from the original scripts.")

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Repayment outcomes")
        if DATA.exists():
            counts = load_dataset(DATA.stat().st_mtime_ns)["Repayment_Status"].value_counts().rename_axis("Class").reset_index(name="Customers")
            chart(bars(counts, "Customers", "Class", alt.Color("Class:N", scale=CLASS_COLORS, legend=None), fmt=",d", height=180))
        else:
            st.info("Dataset file not found.")
    with right:
        st.subheader("Top runs by test macro F1")
        chart(dots(comparison_table(experiments).head(6), "macro_f1"))


def dataset():
    st.title("Dataset intelligence")
    if not DATA.exists():
        st.error("Dataset file not found.")
        return
    df = load_dataset(DATA.stat().st_mtime_ns)
    cols = st.columns(3)
    for col, name in zip(cols, CATEGORICAL):
        picked = col.multiselect(pretty(name), sorted(df[name].dropna().unique()), placeholder="All")
        if picked:
            df = df[df[name].isin(picked)]
    if len(df) < 20:
        st.info("Fewer than 20 rows match; hidden to protect individual records.")
        return
    a, b, c = st.columns(3)
    a.metric("Observations", f"{len(df):,}")
    b.metric("Repayment classes", df["Repayment_Status"].nunique())
    c.metric("Missing values", int(df.isna().sum().sum()))
    counts = df["Repayment_Status"].value_counts().rename_axis("Class").reset_index(name="Customers")
    chart(bars(counts, "Customers", "Class", alt.Color("Class:N", scale=CLASS_COLORS, legend=None), fmt=",d"))

    st.subheader("Feature distributions and outcome rates")
    feature = st.selectbox("Feature", RAW, index=RAW.index("Credit_Score"), format_func=pretty)
    if feature in NUMERIC:
        groups = pd.cut(df[feature], 12).map(lambda i: f"{i.left:,.0f} – {i.right:,.0f}").astype(str)
        order = list(dict.fromkeys(groups.iloc[np.argsort(df[feature].to_numpy(), kind="stable")]))
    else:
        groups, order = df[feature], sorted(df[feature].unique())
    table = pd.crosstab(groups.rename("Group"), df["Repayment_Status"])
    table = table[table.sum(axis=1) >= 20]
    long = table.reset_index().melt("Group", var_name="Class", value_name="Customers")
    long["Share"] = long["Customers"] / long.groupby("Group")["Customers"].transform("sum")
    base = alt.Chart(long).encode(x=alt.X("Group:N", sort=order, title=pretty(feature), axis=alt.Axis(labelAngle=-40)),
                                  color=alt.Color("Class:N", scale=CLASS_COLORS, legend=alt.Legend(title=None, orient="top")),
                                  tooltip=["Group", "Class", "Customers", alt.Tooltip("Share:Q", format=".1%")])
    share, count = st.tabs(["Share of each group", "Number of customers"])
    with share:
        chart(base.mark_bar().encode(y=alt.Y("Share:Q", axis=alt.Axis(format="%"), title="Share of group")))
    with count:
        chart(base.mark_bar().encode(y=alt.Y("Customers:Q")))

    st.subheader("Correlation between numeric features and outcomes")
    frame = df[NUMERIC].rename(columns=pretty)
    frame["Defaulted"] = (df["Repayment_Status"] == "Defaulted").astype(int)
    frame["Any adverse"] = (df["Repayment_Status"] != "Paid On Time").astype(int)
    corr = frame.corr().rename_axis("a").reset_index().melt("a", var_name="b", value_name="r").dropna()
    base = alt.Chart(corr).encode(x=alt.X("a:N", title=None, sort=list(frame.columns), axis=alt.Axis(labelAngle=-30, labelLimit=200)), y=alt.Y("b:N", title=None, sort=list(frame.columns), axis=alt.Axis(labelLimit=200)))
    chart((base.mark_rect().encode(color=alt.Color("r:Q", scale=alt.Scale(domain=[-1, 0, 1], range=["#1757ac", "#d9d9d9", "#dc3c3d"])),
                                  tooltip=["a", "b", alt.Tooltip("r:Q", format=".3f")])
          + base.mark_text(color="#000").encode(text=alt.Text("r:Q", format=".2f"))).properties(height=380))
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
    stages = sorted(table["Stage"].unique())
    stages = st.pills("Stages", stages, default=stages, selection_mode="multi", format_func=str.title)
    metric = st.selectbox("Metric", list(METRICS), format_func=METRICS.get)
    view = table[table["Stage"].isin(stages)]
    plotted = view.dropna(subset=[metric])
    if plotted.empty:
        st.info("Nothing to show. Pick another stage or metric.")
    else:
        chart(dots(plotted, metric, ascending=metric in ("log_loss", "fit_seconds"), step=26))
        missing = len(view) - len(plotted)
        st.caption("The selected model is in blue. The axis does not start at zero."
                   + (f" {missing} experiments did not record this metric." if missing else ""))
    st.subheader("Ranking by test macro F1")
    st.caption("The model is selected on validation macro F1, so it need not rank first here.")
    show = view.copy()
    show.insert(0, "Rank", range(1, len(show) + 1))
    show.insert(2, "Selected", np.where(show["id"] == (best or {}).get("id"), "Selected", ""))
    st.dataframe(show.drop(columns=["id", "Label"]).rename(columns=METRICS), hide_index=True,
                 column_config={label: st.column_config.NumberColumn(format="%.3f") for label in METRICS.values()},
                 column_order=["Rank", "Experiment", "Stage", "Selected"] + [METRICS[k] for k in (
                     "macro_f1", "cv_macro_f1", "accuracy", "defaulted_recall", "defaulted_precision", "roc_auc", "fit_seconds")])
    st.caption("Every metric is in `reports/model_comparison.csv` and in the chart above.")
    both = view.dropna(subset=["cv_macro_f1"]).melt(["Label"], ["cv_macro_f1", "macro_f1"], "Split", "Macro F1")
    if not both.empty:
        st.subheader("Validation vs test")
        both["Split"] = both["Split"].map({"cv_macro_f1": "Validation (CV)", "macro_f1": "Test"})
        chart(alt.Chart(both).mark_point(size=90, filled=True).encode(
            y=alt.Y("Label:N", title=None, axis=alt.Axis(labelLimit=380)),
            x=alt.X("Macro F1:Q", scale=alt.Scale(zero=False)), shape=alt.Shape("Split:N", legend=alt.Legend(title=None, orient="top")),
            color=alt.Color("Split:N", scale=alt.Scale(range=[ACCENT_SOFT, ACCENT]), legend=alt.Legend(title=None, orient="top")),
            tooltip=["Label", "Split", alt.Tooltip("Macro F1:Q", format=".4f")]))


def performance():
    st.title("Classification performance")
    e = pick_experiment("perf")
    test, cm = e["test"], np.array(e["confusion_matrix"])
    matrix, classes, curves_tab, threshold = st.tabs(["Confusion matrix", "By class", "ROC and precision-recall", "Thresholds"])
    with matrix:
        st.caption("Rows are what really happened. A defaulter predicted 'Paid On Time' is a likely loss; "
                   "a good payer predicted 'Defaulted' is a lost sale.")
        long = pd.DataFrame([{"Actual": a, "Predicted": p, "Customers": int(cm[i, j]), "Share": cm[i, j] / cm[i].sum()}
                             for i, a in enumerate(LABELS) for j, p in enumerate(LABELS)])
        base = alt.Chart(long).encode(x=alt.X("Predicted:N", sort=LABELS, axis=alt.Axis(labelAngle=0)), y=alt.Y("Actual:N", sort=LABELS),
                                      tooltip=["Actual", "Predicted", "Customers", alt.Tooltip("Share:Q", format=".1%")])
        chart((base.mark_rect().encode(color=alt.Color("Share:Q", scale=alt.Scale(range=["#cce3fd", "#0e3d7e"]), title="Share of actual"))
               + base.mark_text(fontSize=15).encode(text="Customers:Q", color=alt.condition("datum.Share > 0.45", alt.value("white"), alt.value("black"))))
              .properties(height=300))
    with classes:
        report = pd.DataFrame(test["per_class"])
        st.dataframe(report.rename(columns={"class": "Class", "precision": "Precision", "recall": "Recall", "f1": "F1", "support": "Customers"}),
                     hide_index=True, column_config={c: st.column_config.NumberColumn(format="%.3f") for c in ("Precision", "Recall", "F1")})
        long = report.rename(columns={"precision": "Precision", "recall": "Recall", "f1": "F1"}).melt(
            "class", ["Precision", "Recall", "F1"], "Measure", "Score")
        chart(alt.Chart(long).mark_bar(cornerRadiusEnd=4).encode(
            x=alt.X("class:N", sort=LABELS, title=None, axis=alt.Axis(labelAngle=0)), xOffset=alt.XOffset("Measure:N", sort=["Precision", "Recall", "F1"]),
            y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("Measure:N", sort=["Precision", "Recall", "F1"], scale=alt.Scale(range=[ACCENT, ACCENT_SOFT, QUIET])),
            tooltip=["class", "Measure", alt.Tooltip("Score:Q", format=".3f")]))
        st.caption("Precision: how many flags are right. Recall: how many real cases are caught.")

    if "curves" not in e:
        for tab in (curves_tab, threshold):
            tab.info("This experiment saved no probabilities, so there is nothing to plot here.")
        return
    with curves_tab:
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
    with threshold:
        target_at = st.selectbox("Outcome to flag", list(e["curves"]), key="threshold_target")
        curve = e["curves"][target_at]
        st.caption("Flag a customer when the predicted probability of the outcome is at least the threshold. "
                   "Exploratory, computed on the test set: do not choose an operating threshold from this chart.")
        frame = pd.DataFrame(curve["thresholds"])
        names = {"precision": "Precision", "recall": "Recall", "f1": "F1", "flagged": "Customers flagged"}
        long = frame.rename(columns=names).melt("threshold", list(names.values()), "Measure", "Value").dropna()
        value = st.select_slider("Threshold", frame["threshold"].tolist(), value=0.2)
        chart(alt.Chart(long).mark_line(strokeWidth=2).encode(
            x=alt.X("threshold:Q", title="Threshold"), y="Value:Q", color=alt.Color("Measure:N", sort=list(names.values()), scale=alt.Scale(range=[ACCENT, "#f47230", "#00b894", QUIET])), tooltip=["threshold", "Measure", alt.Tooltip("Value:Q", format=".3f")])
            + alt.Chart(pd.DataFrame({"threshold": [value]})).mark_rule(color="gray").encode(x="threshold:Q"))
        row = frame[frame["threshold"] == value].iloc[0]
        for col, key in zip(st.columns(4), ["precision", "recall", "f1", "flagged"]):
            col.metric(names[key], num(row[key], ".1%"))


def features():
    st.title("Feature intelligence")
    e = pick_experiment("feat", need="importance")
    frame = pd.DataFrame(e["importance"]).assign(feature=lambda f: f["feature"].map(pretty))
    st.markdown("**Permutation importance**: how much test log loss worsens when one input is shuffled.")
    chart(bars(frame.rename(columns={"feature": "Input", "mean": "Importance"}), "Importance", "Input", fmt=".4f"))
    st.caption("This is what the model relies on. It is not proof that a feature causes late payment or default, "
               "and correlated features can share or hide importance.")
    with_data = {i: x for i, x in experiments.items() if "importance" in x}
    others = st.multiselect("Compare experiments", list(with_data), default=[e["id"]], help="Pick two or more to compare",
                            format_func=lambda i: with_data[i]["name"] + " · " + with_data[i]["stage"])
    if len(others) > 1:
        long = pd.concat(pd.DataFrame(with_data[i]["importance"]).assign(Experiment=with_data[i]["name"]) for i in others)
        long["feature"] = long["feature"].map(pretty)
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
    st.caption("A model estimate for exploration. It is not a guaranteed outcome or a lending decision.")
    inputs, result = st.columns([2, 3], gap="large")
    values = {}
    with inputs:
        for name in RAW:
            allowed, label = bundle["ranges"][name], pretty(name)
            if name in NUMERIC:
                low, high = allowed
                values[name] = st.number_input(label, low, high, int(bundle["typical"][name]),
                                               help=f"From {low:,} to {high:,}")
            else:
                values[name] = st.selectbox(label, allowed, index=allowed.index(bundle["typical"][name]))
    with result:
        if any(v is None for v in values.values()):
            st.error("Fill in every field to get an estimate.")
            return
        row = pd.DataFrame([values])
        variants = pd.DataFrame([{**values, name: bundle["typical"][name]} for name in RAW])
        proba = bundle["pipeline"].predict_proba(pd.concat([row, variants], ignore_index=True))
        p, weights = proba[0], bundle["weights"]
        st.subheader(f"Predicted class: {LABELS[int(decide(p[None, :], weights)[0])]}")
        b, c = st.columns(2)
        b.metric("Probability of late or default", f"{1 - p[2]:.1%}")
        c.metric("Probability of default", f"{p[0]:.1%}")
        chart(bars(pd.DataFrame({"Class": LABELS, "Probability": p}), "Probability", "Class",
                   alt.Color("Class:N", scale=CLASS_COLORS, legend=None), fmt=".1%"))
        with st.expander("How the class is chosen"):
            st.write("The class with the largest probability × weight wins. Weights: "
                     + ", ".join(f"{n} ×{w:.2f}" for n, w in zip(LABELS, weights))
                     + ". A customer can be classed Defaulted even when default is not the likeliest outcome.")
        st.subheader("What moves this estimate")
        effect = pd.DataFrame({"Input": [pretty(n) for n in RAW], "Change": (1 - p[2]) - (1 - proba[1:, 2])})
        if (effect["Change"].abs() < 0.0005).all():
            st.info("These values behave like a typical customer. Change an input to see its effect.")
            return
        chart(bars(effect, "Change", "Input", fmt="+.1%", height=260,
                   sort=alt.EncodingSortField("Change", order="descending")))
        st.caption("Change in late or default probability against the typical training value of that one "
                   "input. Effects do not add up and do not show cause.")


def information():
    st.title("Model information")
    e = pick_experiment("info")
    if e["stage"] == "historical":
        st.write(f"Original script `{e['script']}`; results recovered from `{e['source']}`. "
                 "Training date, parameters found by search and probabilities were not saved.")
    params = e.get("params")
    inputs = [pretty(f.split("__")[-1]) for f in e.get("features", [])]
    weights = e.get("decision_weights")
    facts = [
        ("Model", e["model"]),
        ("Class imbalance", e.get("imbalance", "not recorded")),
        ("Parameters", ", ".join(f"{pretty(k)} {v}" for k, v in params.items()) if params else "not recorded"),
        ("Decision weights", ", ".join(f"{n} ×{w:.2f}" for n, w in zip(LABELS, weights)) if weights else "not recorded"),
        ("Validation", e.get("validation", {}).get("method", "not recorded")),
        ("Trained", e.get("trained_at", "not recorded").replace("T", " ").replace("+00:00", " UTC")),
    ]
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("This run")
        st.table(pd.DataFrame(facts, columns=["Field", "Value"]).set_index("Field"))
        if inputs:
            st.markdown("**Model inputs after encoding**")
            st.caption(", ".join(inputs))
    with right:
        st.subheader("Evaluation setup")
        if not meta:
            st.info("`reports/metadata.json` was not found.")
        else:
            st.table(pd.DataFrame([
                ("Dataset", f"{meta['dataset']}, {meta['rows']:,} rows"),
                ("Fingerprint (SHA-256)", meta["dataset_sha256"][:16]),
                ("Split", meta["split"]),
                ("Train / test rows", f"{meta['train_rows']:,} / {meta['test_rows']:,}"),
                ("Python", meta["python"]),
                *[(name, v) for name, v in meta["packages"].items()],
            ], columns=["Field", "Value"]).set_index("Field"))
        st.caption("Scaling and encoding are fitted on training data only. SMOTE, where used, "
                   "runs inside the training pipeline only.")


st.set_page_config(page_title="BNPL Credit Risk Intelligence", layout="wide")
experiments, best, meta, problems = load_reports(signature())
if problems:
    st.sidebar.error("Unreadable report files skipped: " + ", ".join(problems))
if not experiments:
    st.error("No experiment results found. Run `python train.py`.")
    st.stop()
st.navigation({
    "Results": [st.Page(overview, title="Executive overview", default=True),
                st.Page(comparison, title="Model comparison"),
                st.Page(performance, title="Classification performance"),
                st.Page(features, title="Feature intelligence")],
    "Data": [st.Page(dataset, title="Dataset intelligence")],
    "Model": [st.Page(predict, title="Prediction explorer"),
              st.Page(information, title="Model information")],
}).run()
