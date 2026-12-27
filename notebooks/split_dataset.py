
import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

df = pd.read_csv(
    os.path.join(BASE_DIR, "dataset", "metadata.csv")
)

df["speaker_id"] = df["filename"].str.split("_").str[0]

# Speakers reserved exclusively for testing
test_speakers = [
    "F03", "M03",       # Dysarthric
    "FC02", "MC02"      # Healthy
]

train_speakers = [
    "F01", "F04", "M01", "M02", "M04", "M05",
    "FC01", "FC03", "MC01", "MC03", "MC04"
]

df["split"] = df["speaker_id"].apply(
    lambda x: "test" if x in test_speakers else "train"
)

train_data = df[df["split"] == "train"]
test_data = df[df["split"] == "test"]

# Sample recordings separately for each speaker
def sample_per_speaker(data, count, seed):
    samples = []

    for speaker, group in data.groupby("speaker_id"):
        samples.append(
            group.sample(
                n=min(count, len(group)),
                random_state=seed
            )
        )

    return pd.concat(samples)

# Training: maximum 80 recordings per speaker
train_sample = sample_per_speaker(
    train_data, 80, 42
)

# Testing: maximum 50 recordings per speaker
test_sample = sample_per_speaker(
    test_data, 50, 42
)

# Balance the training classes
dys_train = train_sample[
    train_sample["label"] == "dysarthria"
].sample(n=400, random_state=42)

healthy_train = train_sample[
    train_sample["label"] == "healthy"
]

# Combine balanced training and testing data
final_data = pd.concat([
    dys_train,
    healthy_train,
    test_sample
])

# Save the split
output_path = os.path.join(
    BASE_DIR, "dataset", "splits.csv"
)

final_data.to_csv(output_path, index=False)

print("\nDATASET SPLIT COMPLETED")

print("\nTraining distribution:")
print(
    final_data[final_data["split"] == "train"]["label"]
    .value_counts()
)

print("\nTesting distribution:")
print(
    final_data[final_data["split"] == "test"]["label"]
    .value_counts()
)

print("\nSpeakers in each split:")
print(
    final_data.groupby("split")["speaker_id"]
    .unique()
)

print("\nTotal selected recordings:", len(final_data))
print("\nSaved to:", output_path)
