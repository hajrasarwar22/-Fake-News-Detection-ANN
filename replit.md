# VERITAS — Fake News Detection App

## Overview
A fake news detection system using NLP and a trained Artificial Neural Network (ANN) to classify news articles as "REAL" or "FAKE". Achieves ~98% accuracy trained on ~45,000 samples using Bigram TF-IDF vectorization.

## Architecture
- **Frontend**: Static HTML (`index.html`) served by FastAPI at the root `/` route
- **Backend**: FastAPI Python API (`api.py`) with a `/predict` endpoint
- **ML Model**: TensorFlow/Keras ANN (`best_model.h5`)
- **Vectorizer**: Scikit-learn TF-IDF vectorizer (`tfidf_vectorizer.pkl`)
- **Scaler**: Scikit-learn StandardScaler (`scaler.pkl`)

## Key Files
- `api.py` — FastAPI server, loads model, serves HTML frontend, handles predictions
- `index.html` — Frontend UI (VERITAS branding, dark theme)
- `app.py` — Streamlit dashboard (alternative UI with audio input, history, quiz mode)
- `best_model.h5` — Trained Keras model
- `tfidf_vectorizer.pkl` — Serialized TF-IDF vectorizer
- `scaler.pkl` — Serialized StandardScaler
- `fake_news_detection.ipynb` — Jupyter notebook for model training/EDA
- `Fake.csv` / `True.csv` — Training datasets

## Running the App
The app runs via uvicorn on port 5000:
```
uvicorn api:app --host 0.0.0.0 --port 5000
```

## API Endpoints
- `GET /` — Serves the HTML frontend
- `POST /predict` — Accepts `{"text": "..."}`, returns `{"label": "REAL"|"FAKE", "confidence": float, "probability": float}`
- `GET /health` — Health check

## Dependencies
- Python 3.12
- fastapi, uvicorn
- tensorflow, keras
- scikit-learn
- pandas, plotly
- streamlit (for app.py dashboard)
- pydantic

## Notes
- The scikit-learn version mismatch warning (1.6.1 vs 1.8.0) is non-critical; the app functions correctly.
- GPU is not available; CPU inference is used.
