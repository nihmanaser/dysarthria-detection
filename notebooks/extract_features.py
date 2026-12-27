
import os
import numpy as np
import pandas as pd
import librosa
import soundfile as sf
import parselmouth

from parselmouth.praat import call
from tqdm import tqdm

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATASET_DIR = os.path.join(BASE_DIR, "dataset")

# Load selected recordings
df = pd.read_csv(
    os.path.join(DATASET_DIR, "splits.csv")
)

features_list = []


def extract_features(row):

    label = row["label"]
    filename = row["filename"]
    speaker_id = row["speaker_id"]
    split = row["split"]

    folder = "healthy" if label == "healthy" else "dysarthria"

    audio_path = os.path.join(
        DATASET_DIR, folder, filename
    )

    audio, sr = sf.read(audio_path)

    # Convert stereo to mono
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    audio = audio.astype(np.float32)

    # Remove invalid values
    audio = np.nan_to_num(audio)

    duration = len(audio) / sr

    features = {
        "filename": filename,
        "speaker_id": speaker_id,
        "label": label,
        "split": split,
        "duration": duration
    }

    # -----------------------------
    # 1. MFCC FEATURES
    # -----------------------------

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=13
    )

    for i in range(13):
        features[f"mfcc_{i+1}_mean"] = np.mean(mfcc[i])
        features[f"mfcc_{i+1}_std"] = np.std(mfcc[i])

    # -----------------------------
    # 2. PITCH FEATURES
    # -----------------------------

    sound = parselmouth.Sound(
        audio,
        sampling_frequency=sr
    )

    pitch = sound.to_pitch_ac(
        time_step=0.01,
        pitch_floor=75,
        pitch_ceiling=500
    )

    pitch_values = pitch.selected_array["frequency"]
    voiced_pitch = pitch_values[pitch_values > 0]

    if len(voiced_pitch) > 0:
        features["pitch_mean"] = np.mean(voiced_pitch)
        features["pitch_std"] = np.std(voiced_pitch)
    else:
        features["pitch_mean"] = np.nan
        features["pitch_std"] = np.nan

    # -----------------------------
    # 3. JITTER, SHIMMER AND HNR
    # -----------------------------

    try:

        point_process = call(
            sound,
            "To PointProcess (periodic, cc)",
            75,
            500
        )

        jitter = call(
            point_process,
            "Get jitter (local)",
            0, 0, 0.0001, 0.02, 1.3
        )

        shimmer = call(
            [sound, point_process],
            "Get shimmer (local)",
            0, 0, 0.0001, 0.02, 1.3, 1.6
        )

        harmonicity = call(
            sound,
            "To Harmonicity (cc)",
            0.01, 75, 0.1, 1.0
        )

        hnr = call(
            harmonicity,
            "Get mean",
            0, 0
        )

        features["jitter"] = jitter
        features["shimmer"] = shimmer
        features["hnr"] = hnr

    except Exception:
        features["jitter"] = np.nan
        features["shimmer"] = np.nan
        features["hnr"] = np.nan

    # -----------------------------
    # 4. TRANSCRIPT WORD RATE
    # -----------------------------

    transcript = str(row["transcription"])

    word_count = len(transcript.split())

    features["word_rate"] = (
        word_count / duration if duration > 0 else np.nan
    )

    return features


# -----------------------------
# PROCESS ALL RECORDINGS
# -----------------------------

print("Starting acoustic feature extraction...")

for _, row in tqdm(df.iterrows(), total=len(df)):

    try:
        result = extract_features(row)
        features_list.append(result)

    except Exception as e:
        print("\nError:", row["filename"], e)


# -----------------------------
# SAVE FEATURE DATASET
# -----------------------------

features_df = pd.DataFrame(features_list)

output_path = os.path.join(
    DATASET_DIR,
    "features.csv"
)

features_df.to_csv(
    output_path,
    index=False
)

print("\nFEATURE EXTRACTION COMPLETED!")

print("Total processed:", len(features_df))
print("\nClass distribution:")
print(features_df["label"].value_counts())

print("\nSplit distribution:")
print(features_df["split"].value_counts())

print("\nFeature dataset shape:", features_df.shape)

print("\nSaved to:", output_path)