# VERITAS — Fake News Detection App

## Overview
A fake news detection system using NLP and a trained Artificial Neural Network (ANN) to classify news articles as "REAL" or "FAKE". Achieves ~98% accuracy trained on ~45,000 samples using Bigram TF-IDF vectorization.

## Architecture
- **Frontend (Replit/Vercel)**: `index.html` — served by FastAPI, deployable as a static site on Vercel
- **API Backend**: `api.py` — FastAPI, runs on port 5000, includes optional API key auth
- **Streamlit Dashboard**: `app.py` — full-featured dashboard for Streamlit Cloud deployment
- **ML Model**: TensorFlow/Keras ANN (`best_model.h5`)
- **Vectorizer**: Scikit-learn TF-IDF vectorizer (`tfidf_vectorizer.pkl`)
- **Scaler**: Scikit-learn StandardScaler (`scaler.pkl`)

## Deployment Targets
| Target | File | How |
|---|---|---|
| Replit | `api.py` + `index.html` | `uvicorn api:app --host 0.0.0.0 --port 5000` |
| Streamlit Cloud | `app.py` | `streamlit run app.py` |
| Vercel | `index.html` | Static deploy via `vercel.json` |

## Features (app.py — Streamlit)
1. **Text Analysis** — paste article, get FAKE/REAL verdict with confidence
2. **URL Analysis** — auto-extract and analyze text from any news URL (via trafilatura)
3. **Batch Analysis** — upload CSV with `text` column, download results
4. **History & Dashboard** — session history with charts and CSV export
5. **Source Credibility** — check domain against 36 known credible/unreliable sources
6. **Language Detection** — warn when article is not in English (via langdetect)
7. **Word Highlights** — top TF-IDF words influencing the prediction
8. **API Key Auth** — optional API key on `/predict` via `VERITAS_API_KEY` env var
9. **Feedback Loop** — report wrong predictions, export feedback CSV
10. **Confidence Alerts** — configurable threshold warning for uncertain predictions

## Key Files
- `api.py` — FastAPI server (v2.1), serves HTML frontend, handles predictions, optional API key auth
- `app.py` — Streamlit full-featured dashboard (10 features)
- `index.html` — Frontend UI with configurable API URL (⚙ API SETTINGS button, saved to localStorage)
- `requirements.txt` — Python dependencies for Streamlit Cloud
- `vercel.json` — Vercel static site configuration
- `best_model.h5` — Trained Keras ANN model
- `tfidf_vectorizer.pkl` — Serialized TF-IDF vectorizer
- `scaler.pkl` — Serialized StandardScaler

## Running
```bash
# Replit (API + HTML frontend)
uvicorn api:app --host 0.0.0.0 --port 5000

# Streamlit Cloud
streamlit run app.py
```

## API Endpoints
- `GET /` — Serves the HTML frontend
- `POST /predict` — `{"text": "..."}` → `{"label", "confidence", "probability"}`
- `GET /health` — Health check (shows API key status)

## API Key Auth
Set the `VERITAS_API_KEY` environment variable to enable auth on `/predict`.
Clients must pass `X-API-Key: <key>` header. If env var is not set, the endpoint is public.

## Vercel Deployment (index.html)
The HTML frontend uses the **⚙ API SETTINGS** button to configure the API base URL.
On Vercel, click the button and enter your deployed API URL (e.g. `https://your-replit-app.replit.app`).
This is saved to `localStorage` in the browser.

## Dependencies
- Python 3.12
- fastapi, uvicorn
- tensorflow 2.x, keras
- scikit-learn, scipy
- pandas, numpy, plotly
- streamlit
- trafilatura (URL text extraction)
- langdetect (language detection)
- pydantic
