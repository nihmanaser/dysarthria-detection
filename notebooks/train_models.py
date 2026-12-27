
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score
)

# --------------------------------
# 1. LOAD DATASET
# --------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(BASE_DIR, "dataset", "features.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
REPORT_DIR = os.path.join(BASE_DIR, "reports")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH)

print("=" * 55)
print("DYSARTHRIA CLASSIFICATION")
print("=" * 55)

print("\nDataset shape:", df.shape)

# Separate training and testing data
train_df = df[df["split"] == "train"].copy()
test_df = df[df["split"] == "test"].copy()

# Select numerical features only
excluded = ["filename", "speaker_id", "label", "split"]

feature_columns = [
    col for col in df.select_dtypes(include=np.number).columns
    if col not in excluded
]

X_train = train_df[feature_columns].replace(
    [np.inf, -np.inf], np.nan
)

X_test = test_df[feature_columns].replace(
    [np.inf, -np.inf], np.nan
)

y_train = train_df["label"]
y_test = test_df["label"]

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))
print("Number of features:", len(feature_columns))

print("\nTraining class distribution:")
print(y_train.value_counts())

print("\nTesting class distribution:")
print(y_test.value_counts())

# Check missing values
print("\nMissing values per feature:")
print(X_train.isnull().sum()[X_train.isnull().sum() > 0])

# --------------------------------
# 2. DEFINE MODELS
# --------------------------------

models = {

    "Random Forest": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1
        ))
    ]),

    "SVM": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", SVC(
            kernel="rbf",
            C=1.0,
            probability=True,
            class_weight="balanced",
            random_state=42
        ))
    ])
}

results = []

# --------------------------------
# 3. TRAIN AND EVALUATE
# --------------------------------

for name, model in models.items():

    print("\n" + "=" * 55)
    print("TRAINING:", name)
    print("=" * 55)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, pos_label="dysarthria"
    )
    recall = recall_score(
        y_test, predictions, pos_label="dysarthria"
    )
    f1 = f1_score(
        y_test, predictions, pos_label="dysarthria"
    )

    dysarthria_index = list(
        model.classes_
    ).index("dysarthria")

    probabilities = model.predict_proba(X_test)[
        :, dysarthria_index
    ]

    auc = roc_auc_score(
        (y_test == "dysarthria").astype(int),
        probabilities
    )

    print("\nAccuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1-score:", round(f1, 4))
    print("ROC-AUC:", round(auc, 4))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        labels=["healthy", "dysarthria"],
        zero_division=0
    ))

    # Save confusion matrix
    cm = confusion_matrix(
        y_test,
        predictions,
        labels=["healthy", "dysarthria"]
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Healthy", "Dysarthria"]
    )

    display.plot(cmap="Blues")
    plt.title(f"{name} - Confusion Matrix")
    plt.tight_layout()

    plot_name = name.lower().replace(" ", "_")

    plt.savefig(
        os.path.join(
            REPORT_DIR,
            f"{plot_name}_confusion_matrix.png"
        )
    )

    plt.close()

    # Save trained model
    joblib.dump(
        model,
        os.path.join(MODEL_DIR, f"{plot_name}_model.pkl")
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1,
        "ROC-AUC": auc
    })

# --------------------------------
# 4. COMPARE MODELS
# --------------------------------

results_df = pd.DataFrame(results)

print("\n" + "=" * 55)
print("MODEL COMPARISON")
print("=" * 55)

print(results_df.to_string(index=False))

results_df.to_csv(
    os.path.join(REPORT_DIR, "model_comparison.csv"),
    index=False
)

print("\nModels saved in:", MODEL_DIR)
print("Reports saved in:", REPORT_DIR)
print("\nMODEL TRAINING COMPLETED!")
