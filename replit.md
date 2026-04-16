# VERITAS — Fake News Detection App

## Overview
A fake news detection system using NLP and a trained ANN to classify news articles as "REAL" or "FAKE". ~98% accuracy on ~45,000 samples using Bigram TF-IDF vectorization.

## Architecture
- **Frontend**: `index.html` — full-page multi-tab SPA served by FastAPI, deployable as static site on Vercel
- **API Backend**: `api.py` (FastAPI, port 5000) — predict, fetch-url, batch-predict, optional API key auth
- **Streamlit Dashboard**: `app.py` — separate Streamlit app for Streamlit Cloud deployment
- **ML Model**: `best_model.h5` (TensorFlow/Keras ANN)
- **Vectorizer**: `tfidf_vectorizer.pkl`
- **Scaler**: `scaler.pkl`

## Deployment Targets
| Target | File | Command |
|---|---|---|
| Replit | `api.py` + `index.html` | `uvicorn api:app --host 0.0.0.0 --port 5000` |
| Streamlit Cloud | `app.py` | `streamlit run app.py` |
| Vercel | `index.html` | Static deploy via `vercel.json` |

## Frontend Features (index.html — v3.0)
Full-page app with 5 tabs, no max-width constraint, two-column layout:
1. **🔍 Analyze** — text input, verdict card, confidence gauge, word highlights, confidence alerts, examples
2. **🌐 URL** — paste article URL, server-side extraction via `/fetch-url`, source credibility badge
3. **📊 Batch** — CSV upload with drag-and-drop, per-row predictions, summary stats, download results
4. **📈 History** — session log, pie chart, confidence histogram, export CSV, clear
5. **💬 Feedback** — report wrong predictions, export feedback CSV

## Streamlit Features (app.py)
Same 5 features implemented with Streamlit components + plotly charts.

## API Endpoints (v3.0)
- `GET /` — HTML frontend
- `POST /predict` — `{"text"}` → `{"label","confidence","probability","top_words"}`
- `POST /fetch-url` — `{"url"}` → `{"text","domain","source_status"}`
- `POST /batch-predict` — `{"items":[{"text"},...]}` → `{"results":[...]}`
- `GET /health` — status check

## API Key Auth
Set `VERITAS_API_KEY` env var → requires `X-API-Key` header on `/predict` and `/batch-predict`.
Configure via ⚙ API URL button in the frontend (also sets confidence threshold, saved to localStorage).

## Vercel Deployment (index.html)
1. Deploy `index.html` as static site via `vercel.json`
2. Click ⚙ API URL in the header, enter your deployed Replit API URL
3. Saved to browser localStorage

## Key Files
- `api.py` — FastAPI backend v3.0
- `app.py` — Streamlit dashboard
- `index.html` — Full-page multi-tab frontend v3.0
- `requirements.txt` — Python dependencies
- `vercel.json` — Vercel static config
- `best_model.h5`, `tfidf_vectorizer.pkl`, `scaler.pkl` — ML artefacts

## Dependencies
Python 3.12: fastapi, uvicorn, tensorflow, scikit-learn, pandas, numpy, plotly, streamlit, trafilatura, langdetect, pydantic
