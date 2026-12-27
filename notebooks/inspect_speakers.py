
import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

df = pd.read_csv(
    os.path.join(BASE_DIR, "dataset", "metadata.csv")
)

# Extract speaker ID from filename
df["speaker_id"] = df["filename"].str.split("_").str[0]

print("TOTAL UNIQUE SPEAKERS:")
print(df["speaker_id"].nunique())

print("\nRECORDINGS PER CLASS:")
print(df["label"].value_counts())

print("\nUNIQUE SPEAKERS PER CLASS:")
print(
    df.groupby("label")["speaker_id"].nunique()
)

print("\nRECORDINGS PER SPEAKER:")
print(
    df.groupby(["speaker_id", "label"])
      .size()
      .unstack(fill_value=0)
)

print("\nSPEAKER INSPECTION COMPLETED!")
