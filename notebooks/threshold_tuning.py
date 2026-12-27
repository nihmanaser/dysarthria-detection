
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import (
    StratifiedGroupKFold,
    cross_val_predict
)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# Load data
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

y_train = (train_df["label"] == "dysarthria").astype(int)
y_test = (test_df["label"] == "dysarthria").astype(int)

groups = train_df["speaker_id"]

# Load tuned SVM
model = joblib.load("models/tuned_svm_model.pkl")

# Speaker-independent validation predictions
cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

print("Generating cross-validation predictions...")

oof_probabilities = cross_val_predict(
    model,
    X_train,
    y_train,
    groups=groups,
    cv=cv,
    method="predict_proba",
    n_jobs=-1
)[:, 1]

# Compare thresholds
results = []

for threshold in np.arange(0.20, 0.81, 0.05):

    predictions = (
        oof_probabilities >= threshold
    ).astype(int)

    results.append({
        "Threshold": round(threshold, 2),
        "Accuracy": accuracy_score(y_train, predictions),
        "Precision": precision_score(
            y_train, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_train, predictions, zero_division=0
        ),
        "F1-score": f1_score(
            y_train, predictions, zero_division=0
        )
    })

results_df = pd.DataFrame(results)

print("\nTHRESHOLD COMPARISON")
print(results_df.round(3).to_string(index=False))

# Select threshold with highest validation F1
best_index = results_df["F1-score"].idxmax()
best_threshold = results_df.loc[best_index, "Threshold"]

print("\nSelected threshold:", best_threshold)

# Evaluate selected threshold on untouched test data
test_probabilities = model.predict_proba(X_test)[:, 1]

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

print("\nFINAL TEST PERFORMANCE")
print("Accuracy:", round(
    accuracy_score(y_test, test_predictions), 4
))
print("Precision:", round(
    precision_score(y_test, test_predictions, zero_division=0), 4
))
print("Recall:", round(
    recall_score(y_test, test_predictions, zero_division=0), 4
))
print("F1-score:", round(
    f1_score(y_test, test_predictions, zero_division=0), 4
))

# Save results
results_df.to_csv(
    "reports/threshold_comparison.csv",
    index=False
)

print("\nThreshold analysis completed!")
