"""
BNPL Repayment Status Prediction using XGBoost + Class Weight
"""
'''use this '''
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.utils.class_weight import compute_sample_weight

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

RANDOM_STATE = 42


# =====================================================
# Load Dataset
# =====================================================

df = pd.read_csv("bnpl_dataset.csv")

print("First 5 Rows")
print(df.head())

print("\nDataset Shape")
print(df.shape)


# =====================================================
# Remove Transaction ID
# =====================================================

df = df.drop(
    columns=["Transaction_ID"]
)


# =====================================================
# Encode Target
# =====================================================

label_encoder = LabelEncoder()

y = label_encoder.fit_transform(
    df["Repayment_Status"]
)

class_names = label_encoder.classes_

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
]


categorical_features = [
    "Gender",
    "Purchase_Category",
    "BNPL_Provider",
]


# =====================================================
# Preprocessing
# =====================================================

preprocessor = ColumnTransformer(
    transformers=[
        ("num",
         "passthrough",
         numeric_features),

        ("cat",
         OneHotEncoder(handle_unknown="ignore"),
         categorical_features),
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


print("\nTraining Samples:", len(X_train))
print("Testing Samples :", len(X_test))


# =====================================================
# Preprocessing
# =====================================================

X_train_processed = preprocessor.fit_transform(
    X_train
)

X_test_processed = preprocessor.transform(
    X_test
)


# =====================================================
# Calculate Class Weights
# =====================================================

sample_weights = compute_sample_weight(
    class_weight="balanced",
    y=y_train
)


print("\nClass Distribution")

for i, name in enumerate(class_names):
    print(
        name,
        ":",
        (y_train == i).sum()
    )


# =====================================================
# Build XGBoost Model
# =====================================================

model = XGBClassifier(

    n_estimators=300,

    max_depth=5,

    learning_rate=0.1,

    subsample=0.9,

    colsample_bytree=0.9,

    objective="multi:softprob",

    num_class=len(class_names),

    eval_metric="mlogloss",

    random_state=RANDOM_STATE,

    n_jobs=-1
)


print("\nTraining XGBoost with Class Weight...")


# =====================================================
# Train Model With Weights
# =====================================================

model.fit(
    X_train_processed,
    y_train,
    sample_weight=sample_weights
)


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


print("\n==============================")
print("XGBOOST + CLASS WEIGHT RESULTS")
print("==============================")


print(
    f"Accuracy : {accuracy:.4f}"
)


print(
    f"Macro F1 : {macro_f1:.4f}"
)


print("\nClassification Report\n")


print(
    classification_report(
        y_test,
        y_pred,
        target_names=class_names,
        digits=3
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
    "XGBoost + Class Weight Confusion Matrix"
)

plt.xlabel(
    "Predicted"
)

plt.ylabel(
    "Actual"
)


plt.tight_layout()


plt.savefig(
    "confusion_matrix_xgboost_class_weight.png",
    dpi=150
)


plt.show()



# =====================================================
# Feature Importance
# =====================================================

feature_names = preprocessor.get_feature_names_out()

importance = model.feature_importances_


feature_importance = pd.DataFrame({

    "Feature": feature_names,

    "Importance": importance

})


feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)


print("\nTop 15 Important Features\n")

print(
    feature_importance.head(15)
)


feature_importance.to_csv(
    "xgboost_class_weight_feature_importance.csv",
    index=False
)


# =====================================================
# Feature Importance Plot
# =====================================================

plt.figure(figsize=(8,6))


sns.barplot(
    data=feature_importance.head(15),

    x="Importance",

    y="Feature"
)


plt.title(
    "Top 15 Feature Importance (XGBoost + Class Weight)"
)


plt.tight_layout()


plt.savefig(
    "xgboost_class_weight_feature_importance.png",
    dpi=150
)


plt.show()



print("\nFiles Saved")
print("-------------------------")
print("confusion_matrix_xgboost_class_weight.png")
print("xgboost_class_weight_feature_importance.png")
print("xgboost_class_weight_feature_importance.csv")