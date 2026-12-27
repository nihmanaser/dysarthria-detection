
import os
import json
from io import BytesIO

import joblib
import numpy as np
import pandas as pd
import soundfile as sf
import librosa

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from feature_extractor import extract_audio_features


# --------------------------------------------------
# PATHS AND MODEL CONFIGURATION
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(
    BASE_DIR, "models", "tuned_svm_model.pkl"
)

FEATURE_COLUMNS_PATH = os.path.join(
    BASE_DIR, "models", "feature_columns.json"
)

THRESHOLD = 0.30

# Load model and feature names
model = joblib.load(MODEL_PATH)

with open(FEATURE_COLUMNS_PATH, "r") as file:
    FEATURE_COLUMNS = json.load(file)


# --------------------------------------------------
# FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="Dysarthria Speech Analysis API",
    description="Experimental speech analysis and classification prototype",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


# --------------------------------------------------
# HOME ROUTE
# --------------------------------------------------

@app.get("/")
def home():
    return {
        "message": "Dysarthria Speech Analysis API is running",
        "status": "active"
    }


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model": "Tuned SVM"
    }


# --------------------------------------------------
# SPEECH PREDICTION
# --------------------------------------------------

@app.post("/predict")
async def predict(
    audio_file: UploadFile = File(...),
    transcript: str = Form(default="")
):

    # Validate file type
    if not audio_file.filename.lower().endswith(".wav"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a WAV audio file."
        )

    try:
        contents = await audio_file.read()

        if not contents:
            raise HTTPException(
                status_code=400,
                detail="Uploaded audio file is empty."
            )

        # Read audio
        audio, sr = sf.read(BytesIO(contents))

        if audio.ndim > 1:
            audio = audio.mean(axis=1)

        # Convert audio to 16 kHz to match the training dataset
        TARGET_SAMPLE_RATE = 16000
        
        if sr != TARGET_SAMPLE_RATE:
            audio = librosa.resample(
                audio,
                orig_sr=sr,
                target_sr=TARGET_SAMPLE_RATE
                )
            sr = TARGET_SAMPLE_RATE

        # Extract features
        features = extract_audio_features(
            audio,
            sr,
            transcript
        )

        # Create model input in training feature order
        input_df = pd.DataFrame(
            [[features.get(col, np.nan) for col in FEATURE_COLUMNS]],
            columns=FEATURE_COLUMNS
        )

        # Get dysarthria score
        probabilities = model.predict_proba(input_df)[0]

        positive_index = list(model.classes_).index(1)
        dysarthria_score = float(probabilities[positive_index])

        # Apply selected threshold
        if dysarthria_score >= THRESHOLD:
            prediction = "Dysarthria"
        else:
            prediction = "Healthy"

        # Convert missing values to JSON-safe nulls
        safe_features = {
            key: (
                float(value)
                if np.isfinite(value)
                else None
            )
            for key, value in features.items()
        }

        return {
            "prediction": prediction,
            "dysarthria_score": round(dysarthria_score, 4),
            "threshold": THRESHOLD,
            "model": "Tuned SVM",
            "features": safe_features,
            "message": (
                "Experimental model output only. "
                "This result is not a medical diagnosis."
            )
        }

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Audio processing failed: {str(e)}"
        )
