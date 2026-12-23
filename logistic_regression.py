

import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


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

from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)


warnings.filterwarnings("ignore")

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

df = df.drop(
    columns=["Transaction_ID"]
)



# =====================================================
# Feature Engineering
# =====================================================


# How large is purchase compared to income?
df["Purchase_Income_Ratio"] = (
    df["Purchase_Amount"] /
    df["Annual_Income"]
)



# Credit score category

def credit_category(score):

    if score < 580:
        return "Poor"

    elif score < 700:
        return "Average"

    else:
        return "Good"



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
    "Purchase_Income_Ratio"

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

    test_size=0.2,

    stratify=y,

    random_state=RANDOM_STATE

)



# =====================================================
# Pipeline
# =====================================================

pipeline = Pipeline(

    steps=[

        (
            "preprocessor",
            preprocessor
        ),


        (
            "model",
            LogisticRegression(
                max_iter=5000,class_weight={
                                            0: 1.5,
                                            1: 1.2,
                                            2: 1}
            )
        )

    ]

)



# =====================================================
# Hyperparameter Tuning
# =====================================================


parameters = {

    "model__C":
    [
        0.001,
        0.01,
        0.1,
        1,
        10,
        100
    ],


    "model__solver":
    [
        "lbfgs",
        "saga"
    ],


    "model__class_weight":
[
    None,

    "balanced",

    {
        0:1.5,
        1:1.2,
        2:1
    },

    {
        0:2,
        1:1.5,
        2:1
    }
]

}



cv = StratifiedKFold(

    n_splits=5,

    shuffle=True,

    random_state=RANDOM_STATE

)



grid = GridSearchCV(

    pipeline,

    parameters,

    cv=cv,

    scoring="f1_macro",

    n_jobs=-1,

    verbose=1

)



print("\nFinding best parameters...")


grid.fit(

    X_train,

    y_train

)



# =====================================================
# Best Model
# =====================================================

best_model = grid.best_estimator_



print("\nBest Parameters:")
print(grid.best_params_)



print(
    "\nCross Validation Accuracy:",
    grid.best_score_
)



# =====================================================
# Prediction
# =====================================================


y_pred = best_model.predict(

    X_test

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



print("\n============================")
print("LOGISTIC REGRESSION RESULTS")
print("============================")


print(
    "Test Accuracy:",
    accuracy
)


print(
    "Macro F1:",
    macro_f1
)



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
    "Logistic Regression Confusion Matrix"
)


plt.xlabel(
    "Predicted"
)


plt.ylabel(
    "Actual"
)


plt.tight_layout()


plt.savefig(
    "logistic_confusion_matrix_no_smote.png",
    dpi=150
)


plt.show()



# =====================================================
# Feature Importance
# =====================================================


model = best_model.named_steps["model"]


feature_names = (

    best_model

    .named_steps["preprocessor"]

    .get_feature_names_out()

)



importance = np.abs(

    model.coef_

).mean(axis=0)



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

    "logistic_feature_importance_no_smote.csv",

    index=False

)



plt.figure(figsize=(8,6))


sns.barplot(

    data=importance_df.head(15),

    x="Importance",

    y="Feature"

)


plt.title(
    "Feature Importance Logistic Regression"
)


plt.tight_layout()


plt.savefig(
    "logistic_feature_importance_no_smote.png",
    dpi=150
)


plt.show()