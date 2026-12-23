# The pickled model was made with other library versions, so fit the same winner here (same data, seed, settings).
import json
from sklearn.model_selection import train_test_split
from bnpl_ml import EXPERIMENTS, RAW, SEED, build_pipeline, load_data, make_model

def load():
    r = json.loads((EXPERIMENTS / "improved_xgboost_plain.json").read_text())
    X, y = load_data()
    X, _, y, _ = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    num = lambda c: X[c].dtype.kind in "if"
    return {"pipeline": build_pipeline(make_model("XGBoost", r["params"])).fit(X, y), "weights": r["decision_weights"],
            "experiment_id": r["id"], "typical": {c: X[c].median() if num(c) else X[c].mode()[0] for c in RAW},
            "ranges": {c: [int(X[c].min()), int(X[c].max())] if num(c) else sorted(X[c].unique()) for c in RAW}}
