
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# --------------------------------------------------
# 1. Load dataset
# --------------------------------------------------

df = pd.read_csv("dataset/features.csv")

train_df = df[df["split"] == "train"].copy()
test_df = df[df["split"] == "test"].copy()

X_train = train_df.drop(
    columns=["filename", "speaker_id", "label", "split"]
)

X_test = test_df.drop(
    columns=["filename", "speaker_id", "label", "split"]
)

X_train = X_train.select_dtypes(include=["number"])
X_test = X_test[X_train.columns]

X_train = X_train.replace([np.inf, -np.inf], np.nan)
X_test = X_test.replace([np.inf, -np.inf], np.nan)

y_train = train_df["label"].values
y_test = test_df["label"].values

groups = train_df["speaker_id"].values

# Dysarthria is the positive class
y_train_binary = (y_train == "dysarthria").astype(int)
y_test_binary = (y_test == "dysarthria").astype(int)

# --------------------------------------------------
# 2. Speaker-independent cross-validation
# --------------------------------------------------

cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# --------------------------------------------------
# 3. Random Forest tuning
# --------------------------------------------------

rf_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", RandomForestClassifier(
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    ))
])

rf_parameters = {
    "classifier__n_estimators": [200, 300, 500],
    "classifier__max_depth": [None, 5, 10, 15, 20],
    "classifier__min_samples_split": [2, 5, 10],
    "classifier__min_samples_leaf": [1, 2, 4],
    "classifier__max_features": ["sqrt", "log2"]
}

rf_search = RandomizedSearchCV(
    rf_pipeline,
    rf_parameters,
    n_iter=20,
    scoring="f1",
    cv=cv,
    random_state=42,
    n_jobs=-1,
    verbose=1
)

print("\nTuning Random Forest...")

rf_search.fit(
    X_train,
    y_train_binary,
    groups=groups
)

best_rf = rf_search.best_estimator_

print("\nBest Random Forest parameters:")
print(rf_search.best_params_)

print("Best CV F1-score:", rf_search.best_score_)

# --------------------------------------------------
# 4. SVM tuning
# --------------------------------------------------

svm_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("classifier", SVC(
        probability=True,
        class_weight="balanced",
        random_state=42
    ))
])

svm_parameters = {
    "classifier__C": [0.1, 1, 10, 50, 100],
    "classifier__gamma": ["scale", "auto", 0.001, 0.01, 0.1],
    "classifier__kernel": ["rbf"]
}

svm_search = RandomizedSearchCV(
    svm_pipeline,
    svm_parameters,
    n_iter=20,
    scoring="f1",
    cv=cv,
    random_state=42,
    n_jobs=-1,
    verbose=1
)

print("\nTuning SVM...")

svm_search.fit(
    X_train,
    y_train_binary,
    groups=groups
)

best_svm = svm_search.best_estimator_

print("\nBest SVM parameters:")
print(svm_search.best_params_)

print("Best CV F1-score:", svm_search.best_score_)

# --------------------------------------------------
# 5. Evaluate both models on untouched test data
# --------------------------------------------------

models = {
    "Tuned Random Forest": best_rf,
    "Tuned SVM": best_svm
}

results = []

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

for name, model in models.items():

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test_binary, predictions)
    precision = precision_score(
        y_test_binary, predictions, zero_division=0
    )
    recall = recall_score(
        y_test_binary, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test_binary, predictions, zero_division=0
    )
    auc = roc_auc_score(y_test_binary, probabilities)

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1,
        "ROC-AUC": auc
    })

    print(f"\n{name}")
    print("------------------------------")
    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1-score:", round(f1, 4))
    print("ROC-AUC:", round(auc, 4))

    filename = (
        "tuned_random_forest_model.pkl"
        if "Random Forest" in name
        else "tuned_svm_model.pkl"
    )

    joblib.dump(model, os.path.join("models", filename))

# --------------------------------------------------
# 6. Save comparison report
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    "reports/tuned_model_comparison.csv",
    index=False
)

print("\nFINAL MODEL COMPARISON")
print(results_df.to_string(index=False))

print("\nTuning completed successfully!")
