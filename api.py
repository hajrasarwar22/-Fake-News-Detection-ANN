"""
api.py — VERITAS Fake News Detection API v3.1
Run with: uvicorn api:app --host 0.0.0.0 --port 5000
Optional API key: set VERITAS_API_KEY env var.
Database: SQLite locally, PostgreSQL on Render via DATABASE_URL env var.
"""

import os
import pickle
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import tensorflow as tf
from fastapi import FastAPI, Header, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session
from tensorflow.keras.models import load_model

from database import Analysis, Feedback, get_db, init_db

# ── Database init ──────────────────────────────────────────────────────────────
init_db()

# ── Optional API key ───────────────────────────────────────────────────────────
API_KEY = os.environ.get("VERITAS_API_KEY", "")


def verify_api_key(x_api_key: str = Header(default="")):
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")


# ── Custom Dense (compatibility fix) ───────────────────────────────────────────
class CustomDense(tf.keras.layers.Dense):
    def __init__(self, *args, **kwargs):
        kwargs.pop("quantization_config", None)
        super().__init__(*args, **kwargs)


# ── Load ML artefacts ──────────────────────────────────────────────────────────
with open("tfidf_vectorizer.pkl", "rb") as f:
    tfidf = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

try:
    with tf.keras.utils.custom_object_scope({"Dense": CustomDense}):
        model = load_model("best_model.h5", compile=False)
    print("Model loaded.")
except Exception:
    model = load_model("best_model.h5", compile=False)

FEATURE_NAMES = tfidf.get_feature_names_out()

# ── Source credibility lists ───────────────────────────────────────────────────
CREDIBLE = {
    "reuters.com","apnews.com","bbc.com","bbc.co.uk","npr.org",
    "theguardian.com","nytimes.com","washingtonpost.com","bloomberg.com",
    "economist.com","ft.com","wsj.com","time.com","nature.com",
    "scientificamerican.com","nationalgeographic.com","pbs.org","abc.net.au",
}
UNRELIABLE = {
    "infowars.com","breitbart.com","naturalnews.com","beforeitsnews.com",
    "worldnewsdailyreport.com","yournewswire.com","theonion.com",
    "babylonbee.com","empirenews.net","newslo.com","abcnews.com.co",
}


# ── Core ML helpers ────────────────────────────────────────────────────────────
def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def get_domain(url: str) -> str:
    m = re.search(r"https?://(?:www\.)?([^/]+)", url)
    return m.group(1).lower() if m else ""


def run_predict(text: str) -> dict:
    cleaned = clean_text(text)
    vec = tfidf.transform([cleaned]).toarray()[0]
    scaled = scaler.transform([vec])
    prob = float(model.predict(scaled, verbose=0)[0][0])
    label = "REAL" if prob >= 0.5 else "FAKE"
    confidence = prob if prob >= 0.5 else 1 - prob
    top_idx = np.argsort(vec)[::-1][:15]
    top_words = [
        {"word": str(FEATURE_NAMES[i]), "weight": round(float(vec[i]), 4)}
        for i in top_idx if vec[i] > 0
    ]
    return {
        "label":       label,
        "confidence":  round(confidence * 100, 2),
        "probability": round(prob, 4),
        "top_words":   top_words,
    }


# ── Pydantic schemas ───────────────────────────────────────────────────────────
class NewsRequest(BaseModel):
    text: str

class UrlRequest(BaseModel):
    url: str

class BatchItem(BaseModel):
    text: str

class BatchRequest(BaseModel):
    items: list[BatchItem]

class HistoryEntry(BaseModel):
    source:      str = "text"
    label:       str
    confidence:  float
    probability: float
    snippet:     str = ""
    lang:        str = "—"

class FeedbackEntry(BaseModel):
    snippet:         str
    model_predicted: str
    correct_label:   str
    note:            str = ""


# ── FastAPI app ────────────────────────────────────────────────────────────────
app = FastAPI(title="VERITAS API", version="3.1")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Frontend ───────────────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
def serve_ui():
    html_path = Path(__file__).parent / "index.html"
    if not html_path.exists():
        return HTMLResponse("<h2>index.html not found</h2>", status_code=404)
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


# ── Predict ────────────────────────────────────────────────────────────────────
@app.post("/predict", dependencies=[Depends(verify_api_key)])
def predict_news(req: NewsRequest):
    if not req.text.strip():
        return {"error": "No text provided"}
    return run_predict(req.text)


# ── URL fetch + predict ────────────────────────────────────────────────────────
@app.post("/fetch-url")
def fetch_url(req: UrlRequest):
    try:
        import trafilatura
        downloaded = trafilatura.fetch_url(req.url)
        if not downloaded:
            return {"error": "Could not download the page."}
        text = trafilatura.extract(downloaded, include_comments=False, include_tables=False)
        if not text:
            return {"error": "Could not extract article text from this URL."}
        domain = get_domain(req.url)
        source_status = "credible" if domain in CREDIBLE else ("unreliable" if domain in UNRELIABLE else "unknown")
        return {"text": text, "domain": domain, "source_status": source_status}
    except Exception as e:
        return {"error": str(e)}


# ── Batch predict ──────────────────────────────────────────────────────────────
@app.post("/batch-predict", dependencies=[Depends(verify_api_key)])
def batch_predict(req: BatchRequest):
    results = []
    for item in req.items:
        if item.text.strip():
            results.append(run_predict(item.text))
        else:
            results.append({"label": "ERROR", "confidence": 0, "probability": 0, "top_words": []})
    return {"results": results}


# ── History endpoints ──────────────────────────────────────────────────────────
@app.post("/history")
def save_history(entry: HistoryEntry, db: Session = Depends(get_db)):
    row = Analysis(
        source=entry.source, label=entry.label,
        confidence=entry.confidence, probability=entry.probability,
        snippet=entry.snippet[:300], lang=entry.lang,
    )
    db.add(row); db.commit(); db.refresh(row)
    return {"id": row.id}


@app.get("/history")
def get_history(limit: int = 200, db: Session = Depends(get_db)):
    rows = db.query(Analysis).order_by(Analysis.created_at.desc()).limit(limit).all()
    return {"history": [
        {
            "id": r.id,
            "time": r.created_at.strftime("%Y-%m-%d %H:%M"),
            "source": r.source or "—",
            "label": r.label,
            "confidence": r.confidence,
            "probability": r.probability,
            "snippet": r.snippet or "—",
            "lang": r.lang or "—",
        }
        for r in rows
    ]}


@app.delete("/history")
def clear_history(db: Session = Depends(get_db)):
    db.query(Analysis).delete(); db.commit()
    return {"message": "History cleared."}


# ── Feedback endpoints ─────────────────────────────────────────────────────────
@app.post("/feedback")
def save_feedback(entry: FeedbackEntry, db: Session = Depends(get_db)):
    row = Feedback(
        snippet=entry.snippet[:500],
        model_predicted=entry.model_predicted,
        correct_label=entry.correct_label,
        note=entry.note,
    )
    db.add(row); db.commit(); db.refresh(row)
    return {"id": row.id}


@app.get("/feedback")
def get_feedback(limit: int = 200, db: Session = Depends(get_db)):
    rows = db.query(Feedback).order_by(Feedback.created_at.desc()).limit(limit).all()
    return {"feedback": [
        {
            "id": r.id,
            "time": r.created_at.strftime("%Y-%m-%d %H:%M"),
            "snippet": r.snippet,
            "model_predicted": r.model_predicted,
            "correct_label": r.correct_label,
            "note": r.note or "",
        }
        for r in rows
    ]}


# ── Health check ───────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {
        "status":  "ok",
        "model":   "best_model.h5",
        "api_key": "enabled" if API_KEY else "disabled",
        "db":      "connected",
    }
