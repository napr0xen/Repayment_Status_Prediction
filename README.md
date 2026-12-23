# BNPL Repayment Status Prediction

Predicts whether a Buy Now, Pay Later transaction ends as **Paid On Time**, **Late Payment** or
**Defaulted** (three classes), compares models, and presents the results in a Streamlit dashboard.

## Demo

**[▶ Try the live demo](https://napr0xen-bnpl-repayment.streamlit.app/)** (the full dashboard, no sign-up; it may take a moment to wake if nobody has used it lately)

![Tour of the dashboard: overview, model comparison, classification performance, prediction explorer](docs/demo/tour.gif)

Hosted on Streamlit Community Cloud from `main` (`app.py`, Python 3.13). Full-size screenshots: [overview](docs/demo/overview.png) · [model comparison](docs/demo/model-comparison.png) · [performance](docs/demo/performance.png) · [prediction explorer](docs/demo/prediction.png)

Run it locally (Python 3.13); the second command creates the model that the Prediction Explorer needs:

```bash
python -m pip install -r requirements.txt
python train.py --force
streamlit run app.py
```

## Setup

Verified with Python 3.13.

```bash
python -m pip install -r requirements.txt
```

## Usage

Start the dashboard:

```bash
streamlit run app.py
```

Retrain every experiment and save the best model (about a minute on a laptop). Without `--force` the
command refuses to replace existing results. `reports/historical_results.json` is never written.

```bash
python train.py --force
```

Check that the saved model reproduces its recorded test result:

```bash
python train.py --evaluate
```

`models/best_model.joblib` is tracked so that a hosted copy can make predictions. Run
`python train.py --force` to rebuild it yourself. Only load model files from a source you trust.

The three original scripts still run (`python logistic_regression.py`,
`python random_forest_NOSMOTE.py`, `python xgboost_classweights.py`). They open plot windows and
**overwrite the original confusion-matrix images** in the project root.

## Architecture

| File | Role |
|---|---|
| `bnpl_dataset.csv` | 50,000 rows: age, gender, income, credit score, category, provider, amount, status |
| `bnpl_ml.py` | Loading, feature engineering, pipeline, metrics (shared by training and dashboard) |
| `train.py` | Split, tuning, training, evaluation, result writing |
| `app.py` | Dashboard |
| `ui.py` | Interactive elements: customer grid, confusion matrix, threshold simulator, risk dial |
| `.streamlit/config.toml` | Dashboard theme; hides internal error details |
| `reports/experiments/*.json` | One file per run: metrics, confusion matrix, ROC/PR curves, thresholds, importance |
| `reports/model_comparison.csv`, `best_model.json`, `metadata.json` | Comparison, selected model, dataset hash and versions |
| `reports/historical_results.json` | Results of the original scripts, transcribed from their images |

- **Ingestion:** the CSV; `Transaction_ID` is dropped. Target order: Defaulted, Late Payment, Paid On Time.
- **Features:** the 7 inputs plus `Purchase_Income_Ratio`. The reproduced baselines keep each original script's features.
- **Preprocessing:** scaling and one-hot encoding inside the pipeline, fitted on training data only.
- **Split:** stratified 80/20 (`random_state=42`), the same as the original scripts: 40,000 train, 10,000 test.
- **Tuning:** 5-fold grid search on the training split (log loss).
- **Imbalance:** each model family is run with nothing, class weights, and SMOTE. SMOTE sits inside an
  `imblearn` pipeline, so it only ever resamples the training part of a fold.
- **Decision weights:** per-class multipliers chosen on out-of-fold training predictions to maximise
  macro F1. The predicted class is the largest `probability × weight`.
- **Selection:** highest cross-validated macro F1; models within 0.002 are separated by validation log
  loss. The test set plays no part.

A new run appears in the dashboard when its JSON file (same shape) is in `reports/experiments/`.

## Model performance

**Primary metric: macro F1**, the score the original scripts tuned with. It weights all three classes
equally. Accuracy is misleading here: always answering "Paid On Time" scores 0.752 accuracy.

**Selected model: XGBoost, depth 2, no resampling**, with decision weights 5.29 / 3.62 / 1.
On the 10,000-row test set:

| Macro F1 | Accuracy | ROC-AUC | PR-AUC | Defaulted precision | Defaulted recall | Defaulted F1 |
|---|---|---|---|---|---|---|
| **0.443** | 0.581 | 0.712 | 0.448 | 0.280 | 0.360 | 0.315 |

Cross-validated macro F1 is 0.445. ROC-AUC and PR-AUC are one-vs-rest averages over the three classes.

| Test set, macro F1 | Original | Reproduced | Best improved variant |
|---|---|---|---|
| Random Forest | 0.431 | 0.431 | 0.447 (class weight) |
| XGBoost | 0.415 | 0.415 | 0.443 (no resampling, selected) |
| Logistic Regression | 0.398 | 0.398 | 0.428 (class weight) |
| Majority-class baseline | | | 0.286 |

All three original confusion matrices reproduce exactly. The full comparison is in
`reports/model_comparison.csv`.

How to read the improvement:

- The gain over the best original model (Random Forest) is +0.012; a bootstrap on the test set gives a
  95% interval of about 0.001 to 0.022. It is real but small.
- Some runs score slightly higher on test than the selected one. Choosing by test score would be
  tuning on the test set.
- The selected model catches **fewer** defaulters (36%) than the original XGBoost (48%) or Logistic
  Regression (59%), with fewer false alarms. If missed defaults cost most, macro F1 is the wrong target.
- Without decision weights the selected model predicts "Paid On Time" almost always (macro F1 0.291);
  its probabilities carry the information, and the weights turn them into useful classes.
- SMOTE gave no clear advantage over class weights or no resampling.

## Project constraints

1. Never introduce data leakage.
2. SMOTE must only operate on training data.
3. Do not tune against the final test dataset.
4. Retain a reproducible evaluation pipeline.
5. Maintain consistent experiment metadata.
6. Do not overwrite historical experimental results.
7. Do not fabricate evaluation metrics.
8. Preserve existing functional model implementations.
9. Do not expose private customer information.
10. Keep the dashboard connected to genuine experiment results.
11. Avoid introducing unnecessary dependencies.
12. Maintain compatibility with the existing environment.
13. Do not create `.claude/` directories or agentic configuration files.
14. Keep necessary project guidance in README files only.

## Limitations

- Predictive power is low. Do not use this model to approve or decline anyone.
- The dataset's origin, collection period and meaning of each status are not documented. Outcomes change
  sharply at a few credit-score and income levels and barely at all with the other inputs, which may
  indicate generated data.
- The test set was already used by the original experiments, and 13 runs have now been scored on it, so
  its figures are somewhat optimistic. New data is needed for an unbiased estimate.
- One split only; no out-of-time validation, fairness review (gender and age are model inputs) or
  calibration study of the class-weighted and SMOTE variants.
- Cross-validated scores for runs with decision weights are slightly optimistic, because the weights
  were chosen on the same out-of-fold predictions.
- The original experiments recorded no ROC/PR curves or training times, and no original SMOTE code or
  results were found; the SMOTE runs here are new.
