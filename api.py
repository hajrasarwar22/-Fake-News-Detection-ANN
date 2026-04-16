"""
api.py — VERITAS Fake News Detection API
─────────────────────────────────────────
Run with:
    uvicorn api:app --host 0.0.0.0 --port 5000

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

# ── Optional API key from environment ─────────────────────────────────────────
API_KEY = os.environ.get("VERITAS_API_KEY", "")


def verify_api_key(x_api_key: str = Header(default="")):
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")


# ── Custom Dense layer to handle quantization_config parameter ─────────────────
class CustomDense(tf.keras.layers.Dense):
    def __init__(self, *args, **kwargs):
        kwargs.pop("quantization_config", None)
        super().__init__(*args, **kwargs)


# ── Load artefacts once at startup ────────────────────────────────────────────
with open("tfidf_vectorizer.pkl", "rb") as f:
    tfidf = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

try:
    with tf.keras.utils.custom_object_scope({"Dense": CustomDense}):
        model = load_model("best_model.h5", compile=False)
    print("✅ Model and artefacts loaded successfully.")
except Exception as e:
    print(f"⚠️ Error loading model: {e}")
    model = load_model("best_model.h5", compile=False)
    print("✅ Model loaded with fallback method.")


# ── Text cleaning ──────────────────────────────────────────────────────────────
def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ── Request schema ─────────────────────────────────────────────────────────────
class NewsRequest(BaseModel):
    text: str


# ── App ────────────────────────────────────────────────────────────────────────
app = FastAPI(title="VERITAS — News Authenticity API", version="2.1")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Serve frontend ─────────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
def serve_ui():
    html_path = Path(__file__).parent / "index.html"
    if not html_path.exists():
        return HTMLResponse("<h2>index.html not found</h2>", status_code=404)
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


# ── Prediction endpoint ────────────────────────────────────────────────────────
@app.post("/predict", dependencies=[Depends(verify_api_key)])
def predict_news(req: NewsRequest):
    """
    POST { "text": "..." }
    Returns { "label": "REAL"|"FAKE", "confidence": float, "probability": float }
    Requires X-API-Key header if VERITAS_API_KEY env var is set.
    """
    if not req.text.strip():
        return {"error": "No text provided"}

    cleaned    = clean_text(req.text)
    vectorized = tfidf.transform([cleaned]).toarray()
    scaled     = scaler.transform(vectorized)
    prob       = float(model.predict(scaled, verbose=0)[0][0])

    label      = "REAL" if prob >= 0.5 else "FAKE"
    confidence = prob if prob >= 0.5 else 1 - prob

    return {
        "label":       label,
        "confidence":  round(confidence * 100, 2),
        "probability": round(prob, 4),
    }


# ── Health check ───────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {
        "status":    "ok",
        "model":     "best_model.h5",
        "api_key":   "enabled" if API_KEY else "disabled",
    }
