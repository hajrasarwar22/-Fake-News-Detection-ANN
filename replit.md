# VERITAS — Fake News Detection App (v3.1)

## Overview
ANN-based fake news detector. ~98% accuracy, 45K training samples, Bigram TF-IDF.

## Deployment Architecture

```
Vercel (static)          Render (backend)         PostgreSQL (Render DB)
index.html  ──── API calls ────►  api.py  ──── SQLAlchemy ────► analyses / feedback tables
                                 database.py
```

| Target | Command |
|---|---|
| Replit (dev) | `uvicorn api:app --host 0.0.0.0 --port 5000` |
| Streamlit Cloud | `streamlit run app.py` |
| Render (backend) | `uvicorn api:app --host 0.0.0.0 --port $PORT` |
| Vercel (frontend) | Static deploy via `vercel.json`, point to Render URL via ⚙ SETTINGS |

## Database
- **Local / Replit**: SQLite (`veritas.db`, auto-created)
- **Production (Render)**: PostgreSQL via `DATABASE_URL` env var
- **Tables**: `analyses` (all predictions), `feedback` (wrong prediction reports)

## API Endpoints (v3.1)
- `GET /` — HTML frontend
- `POST /predict` — `{text}` → `{label, confidence, probability, top_words}`
- `POST /fetch-url` — `{url}` → `{text, domain, source_status}`
- `POST /batch-predict` — `{items:[{text},...]}` → `{results:[...]}`
- `GET /history` — fetch all saved analyses from DB
- `POST /history` — save analysis entry to DB
- `DELETE /history` — clear all history from DB
- `GET /feedback` — fetch all saved feedback from DB
- `POST /feedback` — save feedback entry to DB
- `GET /health` — status, api_key, db connection

## Frontend Features (index.html v3.1)
Full-page, two-column, 5 tabs. All data saved to backend database:
1. **🔍 Analyze** — text input, vivid red/green result card, word chips, confidence alert
2. **🌐 URL** — fetch + analyze any URL, source credibility badge
3. **📊 Batch** — CSV drag-and-drop, per-row predictions, summary stats
4. **📈 History** — loaded from DB, pie chart, histogram, table, export
5. **💬 Feedback** — saved to DB, export CSV

## Key Files
- `api.py` — FastAPI v3.1 with all endpoints
- `database.py` — SQLAlchemy models (Analysis, Feedback), SQLite/PostgreSQL
- `app.py` — Streamlit dashboard (Streamlit Cloud deployment)
- `index.html` — Full-page SPA v3.1
- `requirements.txt` — All Python dependencies
- `vercel.json` — Vercel static site config
- `render.yaml` — Render web service + PostgreSQL config

## Deploying to Render
1. Push to GitHub
2. Go to render.com → New → Web Service → connect repo
3. Build command: `pip install -r requirements.txt`
4. Start command: `uvicorn api:app --host 0.0.0.0 --port $PORT`
5. Add a PostgreSQL database → DATABASE_URL auto-set

## Deploying to Vercel
1. Deploy `index.html` as static via `vercel.json`
2. Open the live site → click ⚙ SETTINGS → enter your Render backend URL
3. This is stored in browser localStorage

## Environment Variables
- `DATABASE_URL` — PostgreSQL connection string (Render sets this automatically)
- `VERITAS_API_KEY` — Optional: protects `/predict` and `/batch-predict` with `X-API-Key` header
