import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
'''n_estimators = 300
max_depth = 20
min_samples_split = 2
min_samples_leaf = 1
max_features = "sqrt"
class_weight = "balanced"'''
from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    StratifiedKFold
)

from sklearn.preprocessing import (
    StandardScaler,
    LabelEncoder,
    OneHotEncoder
)

from sklearn.compose import ColumnTransformer

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    balanced_accuracy_score
)

from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings("ignore")
warnings.filterwarnings("ignore", category=UserWarning)

RANDOM_STATE = 42


# =====================================================
# Load Dataset
# =====================================================

df = pd.read_csv("bnpl_dataset.csv")

print("Dataset Shape:")
print(df.shape)


# =====================================================
# Remove ID
# =====================================================

df = df.drop(columns=["Transaction_ID"])


# =====================================================
# Feature Engineering
# =====================================================

df["Purchase_Income_Ratio"] = (
    df["Purchase_Amount"] /
    df["Annual_Income"]
)

df["Remaining_Income"] = (
    df["Annual_Income"] -
    df["Purchase_Amount"]
)

df["Purchase_Burden"] = (
    df["Purchase_Amount"] /
    df["Annual_Income"]
) * 100

df["Age_Income"] = (
    df["Customer_Age"] *
    df["Annual_Income"]
)


def credit_category(score):

    if score < 550:
        return "Very Poor"

    elif score < 650:
        return "Poor"

    elif score < 750:
        return "Good"

    else:
        return "Excellent"


df["Credit_Category"] = (
    df["Credit_Score"]
    .apply(credit_category)
)


# =====================================================
# Encode Target
# =====================================================

encoder = LabelEncoder()

y = encoder.fit_transform(
    df["Repayment_Status"]
)

class_names = encoder.classes_

X = df.drop(
    columns=["Repayment_Status"]
)


# =====================================================
# Features
# =====================================================

numeric_features = [

    "Customer_Age",
    "Annual_Income",
    "Credit_Score",
    "Purchase_Amount",
    "Purchase_Income_Ratio",
    "Remaining_Income",
    "Purchase_Burden",
    "Age_Income"

]

categorical_features = [

    "Gender",
    "Purchase_Category",
    "BNPL_Provider",
    "Credit_Category"

]


# =====================================================
# Preprocessing
# =====================================================

preprocessor = ColumnTransformer(

    transformers=[

        (
            "num",
            StandardScaler(),
            numeric_features
        ),

        (
            "cat",
            OneHotEncoder(
                handle_unknown="ignore"
            ),
            categorical_features
        )

    ]

)


# =====================================================
# Train Test Split
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.20,

    stratify=y,

    random_state=RANDOM_STATE

)


# =====================================================
# Apply Preprocessing
# =====================================================

X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)


# =====================================================
# Cross Validation
# =====================================================

cv = StratifiedKFold(

    n_splits=5,

    shuffle=True,

    random_state=RANDOM_STATE

)


# =====================================================
# Hyperparameter Tuning
# =====================================================

parameters = {

    "n_estimators": [300],

    "max_depth": [20],

    "min_samples_split": [2],

    "min_samples_leaf": [1],

    "max_features": ["sqrt"],

    "class_weight": ["balanced"]

}


grid = GridSearchCV(

    RandomForestClassifier(
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),

    parameters,

    cv=cv,

    scoring="f1_macro",

    n_jobs=-1,

    verbose=1

)


print("\nFinding best parameters...")

grid.fit(
    X_train_processed,
    y_train
)


# =====================================================
# Best Model
# =====================================================

model = grid.best_estimator_

print("\nBest Parameters:")
print(grid.best_params_)

print("\nCross Validation Macro F1:")
print(grid.best_score_)


# =====================================================
# Prediction
# =====================================================

y_pred = model.predict(
    X_test_processed
)


# =====================================================
# Evaluation
# =====================================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

macro_f1 = f1_score(
    y_test,
    y_pred,
    average="macro"
)

balanced_acc = balanced_accuracy_score(
    y_test,
    y_pred
)


print("\n==============================")
print("RANDOM FOREST RESULTS")
print("==============================")

print("Accuracy:", accuracy)
print("Macro F1:", macro_f1)
print("Balanced Accuracy:", balanced_acc)

print("\nClassification Report")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=class_names
    )
)


# =====================================================
# Confusion Matrix
# =====================================================

cm = confusion_matrix(
    y_test,
    y_pred
)

plt.figure(figsize=(6,5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.title(
    "Random Forest Confusion Matrix"
)

plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.tight_layout()

plt.savefig(
    "rf_no_smote_confusion_matrix.png",
    dpi=150
)

plt.show()


# =====================================================
# Feature Importance
# =====================================================

feature_names = preprocessor.get_feature_names_out()

importance = model.feature_importances_

importance_df = pd.DataFrame({

    "Feature": feature_names,
    "Importance": importance

})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)


print("\nTop 15 Features")

print(
    importance_df.head(15)
)


importance_df.to_csv(
    "rf_no_smote_feature_importance.csv",
    index=False
)


plt.figure(figsize=(8,6))

sns.barplot(
    data=importance_df.head(15),
    x="Importance",
    y="Feature"
)

plt.title(
    "Random Forest Feature Importance"
)

plt.tight_layout()

plt.savefig(
    "rf_no_smote_feature_importance.png",
    dpi=150
)

plt.show()