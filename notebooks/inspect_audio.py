
import os
import pandas as pd
import soundfile as sf

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

metadata = pd.read_csv(
    os.path.join(BASE_DIR, "dataset", "metadata.csv")
)

print("Total recordings:", len(metadata))

print("\nFirst 15 recordings:")

for _, row in metadata.head(15).iterrows():

    filename = row["filename"]
    label = row["label"]

    folder = "healthy" if label == "healthy" else "dysarthria"

    path = os.path.join(
        BASE_DIR, "dataset", folder, filename
    )

    audio, sr = sf.read(path)

    speaker_id = filename.split("_")[0]

    print("\nFilename:", filename)
    print("Speaker ID:", speaker_id)
    print("Label:", label)
    print("Sampling rate:", sr)
    print("Duration:", round(len(audio) / sr, 2), "seconds")
    print("Channels:", 1 if audio.ndim == 1 else audio.shape[1])

print("\nInspection completed!")
