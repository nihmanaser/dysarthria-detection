
from datasets import load_dataset, Audio
import pandas as pd
import os
import soundfile as sf
import numpy as np
from io import BytesIO
from tqdm import tqdm

# Project directories
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "dataset")

HEALTHY_DIR = os.path.join(DATA_DIR, "healthy")
DYSARTHRIA_DIR = os.path.join(DATA_DIR, "dysarthria")

os.makedirs(HEALTHY_DIR, exist_ok=True)
os.makedirs(DYSARTHRIA_DIR, exist_ok=True)

print("Loading TORGO dataset...")

dataset = load_dataset(
    "abnerh/TORGO-database",
    split="train"
)

dataset = dataset.cast_column(
    "audio",
    Audio(decode=False)
)

metadata = []

print("\nExtracting audio recordings...")

for i, row in enumerate(tqdm(dataset)):

    audio_info = row["audio"]
    label = row["speech_status"]

    filename = os.path.basename(audio_info["path"])

    if not filename.lower().endswith(".wav"):
        filename += ".wav"

    if label == "healthy":
        output_dir = HEALTHY_DIR
    else:
        output_dir = DYSARTHRIA_DIR

    output_path = os.path.join(output_dir, filename)

    # Save decoded WAV audio
    audio_bytes = audio_info["bytes"]

    if audio_bytes is None:
        raise ValueError(
            f"Missing audio bytes for {filename}"
        )

    audio, sr = sf.read(BytesIO(audio_bytes))

    sf.write(output_path, audio, sr)

    metadata.append({
        "filename": filename,
        "label": label,
        "transcription": row["transcription"],
        "gender": row["gender"],
        "duration": row["duration"]
    })

# Save metadata
df = pd.DataFrame(metadata)

df.to_csv(
    os.path.join(DATA_DIR, "metadata.csv"),
    index=False
)

print("\nExtraction completed!")

print("Healthy recordings:", len(os.listdir(HEALTHY_DIR)))
print("Dysarthric recordings:", len(os.listdir(DYSARTHRIA_DIR)))
print("Metadata saved!")
