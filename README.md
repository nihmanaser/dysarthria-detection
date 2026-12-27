# Early Detection of Dysarthria Using Speech Analysis

An experimental speech analysis application that uses machine learning
and acoustic feature extraction to classify healthy and dysarthric speech.

## Tech Stack

- Python
- Librosa
- Parselmouth
- Scikit-learn
- FastAPI
- React.js
- Vite
- Recharts

## Features

- WAV audio file upload
- Microphone-based speech recording
- Acoustic feature extraction
- Healthy and dysarthric speech classification
- Speech analysis dashboard
- Visualisation of extracted acoustic features

## Machine Learning

The project extracts 33 numerical features, including:

- MFCC means and standard deviations
- Pitch mean and standard deviation
- Jitter
- Shimmer
- Harmonics-to-Noise Ratio (HNR)
- Word rate
- Audio duration

Random Forest and Support Vector Machine (SVM) classifiers
were trained and evaluated.

The tuned SVM model achieved the following results on the
held-out test set using a threshold of 0.30:

| Metric | Score |
|---|---:|
| Accuracy | 61% |
| Precision | 69.64% |
| Recall | 39% |
| F1-score | 50% |
| ROC-AUC | 63.77% |

## Project Structure

```text
Dysarthria-Detection/
├── backend/
│   ├── main.py
│   └── feature_extractor.py
├── frontend/
│   ├── src/
│   └── package.json
├── models/
├── notebooks/
├── reports/
├── requirements.txt
└── README.md