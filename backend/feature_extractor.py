
import numpy as np
import librosa
import parselmouth

from parselmouth.praat import call


def extract_audio_features(audio, sr, transcript=None):
    """
    Extract the same 33 numerical features used during model training.
    """

    if sr <= 0 or len(audio) == 0:
        raise ValueError("Invalid or empty audio recording.")

    # Convert stereo to mono
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    audio = audio.astype(np.float32)
    audio = np.nan_to_num(audio)

    duration = len(audio) / sr

    if duration <= 0:
        raise ValueError("Audio duration must be greater than zero.")

    features = {
        "duration": duration
    }

    # 1. MFCC FEATURES
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=13
    )

    for i in range(13):
        features[f"mfcc_{i+1}_mean"] = float(np.mean(mfcc[i]))
        features[f"mfcc_{i+1}_std"] = float(np.std(mfcc[i]))

    # 2. PITCH FEATURES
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
        features["pitch_mean"] = float(np.mean(voiced_pitch))
        features["pitch_std"] = float(np.std(voiced_pitch))
    else:
        features["pitch_mean"] = np.nan
        features["pitch_std"] = np.nan

    # 3. JITTER, SHIMMER AND HNR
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

    # 4. TRANSCRIPT WORD RATE
    if transcript and transcript.strip():
        word_count = len(transcript.split())
        features["word_rate"] = word_count / duration
    else:
        features["word_rate"] = np.nan

    return features
