"""
app.py — VERITAS Fake News Detector (Streamlit UI)
Deploy to Streamlit Community Cloud.
"""

import os
import pickle
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model

from database import Analysis, Feedback, SessionLocal, init_db

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="VERITAS — Fake News Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Init DB ────────────────────────────────────────────────────────────────────
init_db()

# ── Source credibility lists ───────────────────────────────────────────────────
CREDIBLE = {
    "reuters.com", "apnews.com", "bbc.com", "bbc.co.uk", "npr.org",
    "theguardian.com", "nytimes.com", "washingtonpost.com", "bloomberg.com",
    "economist.com", "ft.com", "wsj.com", "time.com", "nature.com",
    "scientificamerican.com", "nationalgeographic.com", "pbs.org", "abc.net.au",
}
UNRELIABLE = {
    "infowars.com", "breitbart.com", "naturalnews.com", "beforeitsnews.com",
    "worldnewsdailyreport.com", "yournewswire.com", "theonion.com",
    "babylonbee.com", "empirenews.net", "newslo.com", "abcnews.com.co",
}


# ── Load ML artefacts (cached) ─────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading model…")
def load_artifacts():
    with open("tfidf_vectorizer.pkl", "rb") as f:
        tfidf = pickle.load(f)
    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    class CustomDense(tf.keras.layers.Dense):
        def __init__(self, *args, **kwargs):
            kwargs.pop("quantization_config", None)
            super().__init__(*args, **kwargs)

    try:
        with tf.keras.utils.custom_object_scope({"Dense": CustomDense}):
            model = load_model("best_model.h5", compile=False)
    except Exception:
        model = load_model("best_model.h5", compile=False)

    return tfidf, scaler, model


tfidf, scaler, model = load_artifacts()
FEATURE_NAMES = tfidf.get_feature_names_out()


# ── Core helpers ───────────────────────────────────────────────────────────────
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
        "label": label,
        "confidence": round(confidence * 100, 2),
        "probability": round(prob, 4),
        "top_words": top_words,
    }


def save_analysis(source, label, confidence, probability, snippet, lang="—"):
    db = SessionLocal()
    try:
        row = Analysis(
            source=source, label=label,
            confidence=confidence, probability=probability,
            snippet=snippet[:300], lang=lang,
        )
        db.add(row)
        db.commit()
    finally:
        db.close()


def get_history(limit=200):
    db = SessionLocal()
    try:
        rows = db.query(Analysis).order_by(Analysis.created_at.desc()).limit(limit).all()
        return [
            {
                "Time": r.created_at.strftime("%Y-%m-%d %H:%M"),
                "Source": r.source or "—",
                "Label": r.label,
                "Confidence": f"{r.confidence:.1f}%",
                "Snippet": (r.snippet or "—")[:80],
            }
            for r in rows
        ]
    finally:
        db.close()


def clear_history():
    db = SessionLocal()
    try:
        db.query(Analysis).delete()
        db.commit()
    finally:
        db.close()


def save_feedback(snippet, model_predicted, correct_label, note=""):
    db = SessionLocal()
    try:
        row = Feedback(
            snippet=snippet[:500],
            model_predicted=model_predicted,
            correct_label=correct_label,
            note=note,
        )
        db.add(row)
        db.commit()
    finally:
        db.close()


# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .real-badge  { background:#16a34a; color:#fff; padding:6px 18px; border-radius:20px; font-size:1.3rem; font-weight:700; }
    .fake-badge  { background:#dc2626; color:#fff; padding:6px 18px; border-radius:20px; font-size:1.3rem; font-weight:700; }
    .conf-text   { font-size:1.1rem; color:#94a3b8; margin-top:6px; }
    .credible-tag   { color:#16a34a; font-weight:600; }
    .unreliable-tag { color:#dc2626; font-weight:600; }
    .unknown-tag    { color:#f59e0b; font-weight:600; }
</style>
""", unsafe_allow_html=True)

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🔍 VERITAS")
    st.caption("Fake News Detection System · v3.1")
    st.divider()
    page = st.radio(
        "Navigate",
        ["Analyse Text", "Fetch from URL", "Batch Analysis", "History", "Feedback"],
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown("**Model:** Deep ANN · ~98% accuracy")
    st.markdown("**Vectoriser:** Bigram TF-IDF")
    st.markdown("**Training data:** ~45,000 samples")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — Analyse Text
# ══════════════════════════════════════════════════════════════════════════════
if page == "Analyse Text":
    st.header("Analyse a News Article")
    st.write("Paste a news headline or full article text below and click **Analyse**.")

    text_input = st.text_area("Article text", height=200, placeholder="Paste news text here…")

    if st.button("Analyse", type="primary", use_container_width=True):
        if not text_input.strip():
            st.warning("Please enter some text first.")
        else:
            with st.spinner("Analysing…"):
                result = run_predict(text_input)
                save_analysis(
                    source="text",
                    label=result["label"],
                    confidence=result["confidence"],
                    probability=result["probability"],
                    snippet=text_input[:300],
                )

            col1, col2 = st.columns([1, 2])
            with col1:
                badge_cls = "real-badge" if result["label"] == "REAL" else "fake-badge"
                st.markdown(f'<div class="{badge_cls}">{result["label"]}</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="conf-text">Confidence: <b>{result["confidence"]}%</b></div>', unsafe_allow_html=True)
                st.progress(result["confidence"] / 100)
                st.metric("Raw probability", result["probability"])

            with col2:
                if result["top_words"]:
                    st.subheader("Top contributing words")
                    words_df = pd.DataFrame(result["top_words"])
                    st.bar_chart(words_df.set_index("word")["weight"])

            st.session_state["last_result"] = result
            st.session_state["last_snippet"] = text_input[:300]

    if "last_result" in st.session_state:
        st.divider()
        st.subheader("Submit Feedback")
        with st.form("feedback_form_text"):
            correct_label = st.selectbox("What is the correct label?", ["REAL", "FAKE"])
            note = st.text_input("Optional note")
            submitted = st.form_submit_button("Submit Feedback")
            if submitted:
                save_feedback(
                    snippet=st.session_state["last_snippet"],
                    model_predicted=st.session_state["last_result"]["label"],
                    correct_label=correct_label,
                    note=note,
                )
                st.success("Feedback saved — thank you!")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — Fetch from URL
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Fetch from URL":
    st.header("Fetch & Analyse from URL")
    st.write("Enter a news article URL and we'll extract the text and analyse it.")

    url_input = st.text_input("Article URL", placeholder="https://example.com/news/article")

    if st.button("Fetch & Analyse", type="primary", use_container_width=True):
        if not url_input.strip():
            st.warning("Please enter a URL first.")
        else:
            with st.spinner("Fetching article…"):
                try:
                    import trafilatura
                    downloaded = trafilatura.fetch_url(url_input)
                    if not downloaded:
                        st.error("Could not download the page. Check the URL and try again.")
                        st.stop()
                    text = trafilatura.extract(downloaded, include_comments=False, include_tables=False)
                    if not text:
                        st.error("Could not extract article text from this URL.")
                        st.stop()
                except Exception as e:
                    st.error(f"Error fetching URL: {e}")
                    st.stop()

            domain = get_domain(url_input)
            if domain in CREDIBLE:
                source_status = "credible"
            elif domain in UNRELIABLE:
                source_status = "unreliable"
            else:
                source_status = "unknown"

            tag_cls = {"credible": "credible-tag", "unreliable": "unreliable-tag", "unknown": "unknown-tag"}[source_status]
            st.markdown(
                f"**Domain:** `{domain}` — "
                f'<span class="{tag_cls}">{source_status.upper()}</span>',
                unsafe_allow_html=True,
            )

            with st.expander("Extracted article text"):
                st.write(text[:2000] + ("…" if len(text) > 2000 else ""))

            with st.spinner("Analysing…"):
                result = run_predict(text)
                save_analysis(
                    source=domain or "url",
                    label=result["label"],
                    confidence=result["confidence"],
                    probability=result["probability"],
                    snippet=text[:300],
                )

            col1, col2 = st.columns([1, 2])
            with col1:
                badge_cls = "real-badge" if result["label"] == "REAL" else "fake-badge"
                st.markdown(f'<div class="{badge_cls}">{result["label"]}</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="conf-text">Confidence: <b>{result["confidence"]}%</b></div>', unsafe_allow_html=True)
                st.progress(result["confidence"] / 100)
                st.metric("Raw probability", result["probability"])

            with col2:
                if result["top_words"]:
                    st.subheader("Top contributing words")
                    words_df = pd.DataFrame(result["top_words"])
                    st.bar_chart(words_df.set_index("word")["weight"])


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — Batch Analysis
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Batch Analysis":
    st.header("Batch Analysis")
    st.write("Upload a CSV file with a `text` column to analyse multiple articles at once.")

    uploaded = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded:
        try:
            df = pd.read_csv(uploaded)
        except Exception as e:
            st.error(f"Could not read CSV: {e}")
            st.stop()

        if "text" not in df.columns:
            st.error("CSV must have a `text` column.")
            st.stop()

        st.info(f"Loaded {len(df)} rows. Running analysis…")
        progress_bar = st.progress(0)
        results = []

        for i, row_text in enumerate(df["text"]):
            if str(row_text).strip():
                r = run_predict(str(row_text))
            else:
                r = {"label": "ERROR", "confidence": 0, "probability": 0, "top_words": []}
            results.append(r)
            progress_bar.progress((i + 1) / len(df))

        df["label"] = [r["label"] for r in results]
        df["confidence"] = [r["confidence"] for r in results]
        df["probability"] = [r["probability"] for r in results]

        st.success("Batch analysis complete!")
        st.dataframe(df[["text", "label", "confidence", "probability"]], use_container_width=True)

        real_count = (df["label"] == "REAL").sum()
        fake_count = (df["label"] == "FAKE").sum()
        col1, col2 = st.columns(2)
        col1.metric("REAL articles", real_count)
        col2.metric("FAKE articles", fake_count)

        csv_out = df.to_csv(index=False)
        st.download_button(
            "Download Results CSV",
            data=csv_out,
            file_name="veritas_batch_results.csv",
            mime="text/csv",
        )


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — History
# ══════════════════════════════════════════════════════════════════════════════
elif page == "History":
    st.header("Analysis History")

    history = get_history()
    if not history:
        st.info("No analysis history yet. Run some predictions first.")
    else:
        st.write(f"Showing the last **{len(history)}** analyses.")
        df_hist = pd.DataFrame(history)
        st.dataframe(df_hist, use_container_width=True)

        real_pct = (df_hist["Label"] == "REAL").mean() * 100
        fake_pct = (df_hist["Label"] == "FAKE").mean() * 100
        col1, col2, col3 = st.columns(3)
        col1.metric("Total analyses", len(history))
        col2.metric("REAL", f"{real_pct:.1f}%")
        col3.metric("FAKE", f"{fake_pct:.1f}%")

        if st.button("Clear History", type="secondary"):
            clear_history()
            st.success("History cleared.")
            st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 5 — Feedback
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Feedback":
    st.header("Submit Feedback")
    st.write("Help improve the model by flagging incorrect predictions.")

    with st.form("feedback_form_manual"):
        snippet = st.text_area("Article snippet (paste the text that was analysed)", height=120)
        col1, col2 = st.columns(2)
        model_predicted = col1.selectbox("Model predicted", ["REAL", "FAKE"])
        correct_label = col2.selectbox("Correct label", ["REAL", "FAKE"])
        note = st.text_input("Optional note / explanation")
        submitted = st.form_submit_button("Submit Feedback", type="primary")

        if submitted:
            if not snippet.strip():
                st.warning("Please paste the article snippet.")
            else:
                save_feedback(snippet, model_predicted, correct_label, note)
                st.success("Feedback saved — thank you!")

    st.divider()
    st.subheader("Feedback Records")
    db = SessionLocal()
    try:
        rows = db.query(Feedback).order_by(Feedback.created_at.desc()).limit(200).all()
    finally:
        db.close()

    if not rows:
        st.info("No feedback submitted yet.")
    else:
        fb_data = [
            {
                "Time": r.created_at.strftime("%Y-%m-%d %H:%M"),
                "Model predicted": r.model_predicted,
                "Correct label": r.correct_label,
                "Note": r.note or "—",
                "Snippet": (r.snippet or "—")[:60],
            }
            for r in rows
        ]
        st.dataframe(pd.DataFrame(fb_data), use_container_width=True)
