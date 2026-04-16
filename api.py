"""
api.py — VERITAS Fake News Detection API
─────────────────────────────────────────
Run with:
    uvicorn api:app --reload

Then open:  http://localhost:8000
"""

import pickle
import re
from pathlib import Path

import numpy as np
import tensorflow as tf
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from tensorflow.keras.models import load_model

# ── Custom Dense layer to handle quantization_config parameter ───────────
class CustomDense(tf.keras.layers.Dense):
    def __init__(self, *args, **kwargs):
        # Remove quantization_config if present (compatibility fix)
        kwargs.pop('quantization_config', None)
        super().__init__(*args, **kwargs)


# ── Load artefacts once at startup ────────────────────────────────────────
with open("tfidf_vectorizer.pkl", "rb") as f:
    tfidf = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

# Load model with custom object scope to handle version compatibility
try:
    with tf.keras.utils.custom_object_scope({'Dense': CustomDense}):
        model = load_model("best_model.h5", compile=False)
    print("✅ Model and artefacts loaded successfully.")
except Exception as e:
    print(f"⚠️ Error loading model: {e}")
    # Fallback: try loading without custom scope
    model = load_model("best_model.h5", compile=False)
    print("✅ Model loaded with fallback method.")


# ── Text cleaning (same as notebook) ─────────────────────────────────────
def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"https?://\S+", "", text)   # remove URLs
    text = re.sub(r"[^a-z\s]", "", text)       # keep only letters
    text = re.sub(r"\s+", " ", text).strip()   # collapse whitespace
    return text


# ── Request schema ────────────────────────────────────────────────────────
class NewsRequest(BaseModel):
    text: str


# ── App ───────────────────────────────────────────────────────────────────
app = FastAPI(title="VERITAS — News Authenticity API", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Serve frontend at root ────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
def serve_ui():
    """Serve the index.html frontend."""
    html_path = Path(__file__).parent / "index.html"
    if not html_path.exists():
        return HTMLResponse("<h2>index.html not found — place it next to api.py</h2>", status_code=404)
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


# ── Prediction endpoint ───────────────────────────────────────────────────
@app.post("/predict")
def predict_news(req: NewsRequest):
    """
    POST { "text": "..." }
    Returns { "label": "REAL"|"FAKE", "confidence": float, "probability": float }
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


# ── Health check ──────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok", "model": "best_model.h5"}