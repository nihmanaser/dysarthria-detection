
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import os

# Load dataset
df = pd.read_csv("dataset/features.csv")

# Separate training data
train_df = df[df["split"] == "train"].copy()

# Select numerical features
exclude_columns = ["label"]

X_train = train_df.drop(
    columns=["filename", "speaker_id", "label", "split"]
)

X_train = X_train.select_dtypes(include=["number"])

# Load trained Random Forest model
rf_model = joblib.load("models/random_forest_model.pkl")

# Extract feature importance from the final pipeline estimator
classifier = rf_model[-1]

importances = classifier.feature_importances_

# Create feature importance dataframe
importance_df = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": importances
})

# Sort by importance
importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

# Display top 15 features
print("\nTOP 15 IMPORTANT FEATURES")
print(importance_df.head(15).to_string(index=False))

# Create reports directory if needed
os.makedirs("reports", exist_ok=True)

# Save feature importance
importance_df.to_csv(
    "reports/feature_importance.csv",
    index=False
)

# Plot top 15 features
top_features = importance_df.head(15).sort_values(
    by="Importance"
)

plt.figure(figsize=(10, 7))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.xlabel("Feature Importance")
plt.ylabel("Speech Features")
plt.title("Top 15 Features - Random Forest")

plt.tight_layout()

plt.savefig(
    "reports/feature_importance.png",
    dpi=300
)

plt.show()

print("\nFeature importance analysis completed!")
print("Saved: reports/feature_importance.csv")
print("Saved: reports/feature_importance.png")
