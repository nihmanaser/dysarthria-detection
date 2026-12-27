
from datasets import load_dataset, Audio
import pandas as pd

print("=" * 50)
print("TORGO DATASET INSPECTION")
print("=" * 50)

# Load dataset without decoding audio
dataset = load_dataset(
    "abnerh/TORGO-database",
    split="train"
)

# Disable automatic audio decoding
dataset = dataset.cast_column(
    "audio",
    Audio(decode=False)
)

print("\nDataset loaded successfully!")

print("Total recordings:", len(dataset))

print("\nColumns:")
print(dataset.column_names)

print("\nSpeech distribution:")
print(pd.Series(dataset["speech_status"]).value_counts())

print("\nFirst five recordings:")

for i in range(5):
    row = dataset[i]

    print("\nRecording:", i + 1)
    print("Transcript:", row["transcription"])
    print("Label:", row["speech_status"])
    print("Gender:", row["gender"])
    print("Duration:", row["duration"])
    print("Audio information:", row["audio"])

print("\nDataset inspection completed!")

