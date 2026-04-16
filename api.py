"""
api.py — VERITAS Fake News Detection API v3.0
Run with: uvicorn api:app --host 0.0.0.0 --port 5000
Optional API key auth: set VERITAS_API_KEY env var to enable.
"""

import os
import pickle
import re
from pathlib import Path

import numpy as np
import tensorflow as tf
from fastapi import FastAPI, Header, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from tensorflow.keras.models import load_model

# ── Optional API key ───────────────────────────────────────────────────────────
API_KEY = os.environ.get("VERITAS_API_KEY", "")


def verify_api_key(x_api_key: str = Header(default="")):
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")


# ── Custom Dense (compatibility) ───────────────────────────────────────────────
class CustomDense(tf.keras.layers.Dense):
    def __init__(self, *args, **kwargs):
        kwargs.pop("quantization_config", None)
        super().__init__(*args, **kwargs)


# ── Load artefacts ─────────────────────────────────────────────────────────────
with open("tfidf_vectorizer.pkl", "rb") as f:
    tfidf = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

try:
    with tf.keras.utils.custom_object_scope({"Dense": CustomDense}):
        model = load_model("best_model.h5", compile=False)
    print("Model loaded successfully.")
except Exception:
    model = load_model("best_model.h5", compile=False)
    print("Model loaded (fallback).")

FEATURE_NAMES = tfidf.get_feature_names_out()

# ── Known sources ──────────────────────────────────────────────────────────────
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


# ── Helpers ────────────────────────────────────────────────────────────────────
def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def get_domain(url: str) -> str:
    m = re.search(r"https?://(?:www\.)?([^/]+)", url)
    return m.group(1).lower() if m else ""


def run_predict(text: str):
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
        "label": label,
        "confidence": round(confidence * 100, 2),
        "probability": round(prob, 4),
        "top_words": top_words,
    }


# ── Schemas ────────────────────────────────────────────────────────────────────
class NewsRequest(BaseModel):
    text: str

class UrlRequest(BaseModel):
    url: str

class BatchItem(BaseModel):
    text: str

class BatchRequest(BaseModel):
    items: list[BatchItem]


# ── App ────────────────────────────────────────────────────────────────────────
app = FastAPI(title="VERITAS API", version="3.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", response_class=HTMLResponse)
def serve_ui():
    html_path = Path(__file__).parent / "index.html"
    if not html_path.exists():
        return HTMLResponse("<h2>index.html not found</h2>", status_code=404)
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.post("/predict", dependencies=[Depends(verify_api_key)])
def predict_news(req: NewsRequest):
    if not req.text.strip():
        return {"error": "No text provided"}
    return run_predict(req.text)


@app.post("/fetch-url")
def fetch_url(req: UrlRequest):
    """Fetch and extract text from a news article URL."""
    try:
        import trafilatura
        downloaded = trafilatura.fetch_url(req.url)
        if not downloaded:
            return {"error": "Could not download the page."}
        text = trafilatura.extract(downloaded, include_comments=False, include_tables=False)
        if not text:
            return {"error": "Could not extract article text from this URL."}
        domain = get_domain(req.url)
        if domain in CREDIBLE:
            source_status = "credible"
        elif domain in UNRELIABLE:
            source_status = "unreliable"
        else:
            source_status = "unknown"
        return {"text": text, "domain": domain, "source_status": source_status}
    except Exception as e:
        return {"error": str(e)}


@app.post("/batch-predict", dependencies=[Depends(verify_api_key)])
def batch_predict(req: BatchRequest):
    results = []
    for item in req.items:
        if item.text.strip():
            r = run_predict(item.text)
            results.append(r)
        else:
            results.append({"label": "ERROR", "confidence": 0, "probability": 0, "top_words": []})
    return {"results": results}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": "best_model.h5",
        "api_key": "enabled" if API_KEY else "disabled",
    }
