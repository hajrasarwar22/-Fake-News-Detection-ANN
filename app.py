"""
app.py — VERITAS Fake News Detector (Full Edition)
Features: Text, URL, Batch, History, Source Check, Language, Highlights, Feedback, Alerts
Deploy: streamlit run app.py
"""

import re
import pickle
import time
import json
import hashlib
import io
import csv
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="VERITAS — Fake News Detector",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Load model + artefacts ─────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading model…")
def load_model_and_artefacts():
    import tensorflow as tf
    from tensorflow.keras.models import load_model

    class CustomDense(tf.keras.layers.Dense):
        def __init__(self, *args, **kwargs):
            kwargs.pop("quantization_config", None)
            super().__init__(*args, **kwargs)

    with open("tfidf_vectorizer.pkl", "rb") as f:
        tfidf = pickle.load(f)
    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    try:
        with tf.keras.utils.custom_object_scope({"Dense": CustomDense}):
            model = load_model("best_model.h5", compile=False)
    except Exception:
        model = load_model("best_model.h5", compile=False)
    return tfidf, scaler, model

tfidf, scaler, model = load_model_and_artefacts()

# ── Known credible / unreliable domains ────────────────────────────────────────
CREDIBLE_SOURCES = {
    "reuters.com", "apnews.com", "bbc.com", "bbc.co.uk", "npr.org",
    "theguardian.com", "nytimes.com", "washingtonpost.com", "bloomberg.com",
    "economist.com", "ft.com", "wsj.com", "time.com", "nature.com",
    "scientificamerican.com", "nationalgeographic.com", "pbs.org", "abc.net.au",
}
UNRELIABLE_SOURCES = {
    "infowars.com", "breitbart.com", "naturalnews.com", "beforeitsnews.com",
    "worldnewsdailyreport.com", "yournewswire.com", "theonion.com",
    "babylonbee.com", "empirenews.net", "newslo.com", "abcnews.com.co",
}

# ── Helper functions ───────────────────────────────────────────────────────────
def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def predict(text: str):
    cleaned = clean_text(text)
    vec = tfidf.transform([cleaned]).toarray()
    scaled = scaler.transform(vec)
    prob = float(model.predict(scaled, verbose=0)[0][0])
    label = "REAL" if prob >= 0.5 else "FAKE"
    confidence = prob if prob >= 0.5 else 1 - prob
    return {
        "label": label,
        "confidence": round(confidence * 100, 2),
        "probability": round(prob, 4),
        "cleaned": cleaned,
        "vec": vec[0],
    }


def get_top_words(vec, n=15):
    feature_names = np.array(tfidf.get_feature_names_out())
    indices = np.argsort(vec)[::-1][:n]
    return [(feature_names[i], float(vec[i])) for i in indices if vec[i] > 0]


def detect_language(text: str) -> str:
    try:
        from langdetect import detect
        return detect(text)
    except Exception:
        return "unknown"


def extract_url_text(url: str):
    try:
        import trafilatura
        downloaded = trafilatura.fetch_url(url)
        if not downloaded:
            return None, "Could not download the page."
        extracted = trafilatura.extract(downloaded, include_comments=False, include_tables=False)
        if not extracted:
            return None, "Could not extract text from the page."
        return extracted, None
    except Exception as e:
        return None, str(e)


def get_domain(url: str) -> str:
    m = re.search(r"https?://(?:www\.)?([^/]+)", url)
    return m.group(1).lower() if m else ""


def check_source(domain: str):
    if domain in CREDIBLE_SOURCES:
        return "credible", f"✅ {domain} is a known credible source."
    if domain in UNRELIABLE_SOURCES:
        return "unreliable", f"🚨 {domain} is flagged as an unreliable source."
    return "unknown", f"ℹ️ {domain} is not in our credibility database."


def confidence_alert(confidence: float, threshold: float):
    if confidence < threshold:
        st.warning(
            f"⚠️ Low confidence ({confidence:.1f}%). The model is uncertain — treat this prediction with caution.",
            icon="⚠️",
        )


def add_to_history(entry: dict):
    if "history" not in st.session_state:
        st.session_state.history = []
    st.session_state.history.insert(0, entry)
    if len(st.session_state.history) > 200:
        st.session_state.history = st.session_state.history[:200]


def render_verdict_badge(label: str, confidence: float):
    color = "#c8f7d0" if label == "REAL" else "#f7c8c8"
    bg = "#0d2b15" if label == "REAL" else "#2b0d0d"
    icon = "✓" if label == "REAL" else "✕"
    st.markdown(
        f"""
        <div style="
            background:{bg};border:1px solid {color};border-radius:8px;
            padding:20px 28px;display:flex;align-items:center;gap:20px;
            font-family:monospace;">
          <span style="font-size:2rem;color:{color}">{icon}</span>
          <div>
            <div style="font-size:1.6rem;font-weight:700;color:{color}">{label} NEWS</div>
            <div style="color:#aaa;font-size:.85rem">Confidence: {confidence:.1f}%</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_word_highlights(top_words):
    if not top_words:
        st.info("No significant words found.")
        return
    max_w = max(w for _, w in top_words) if top_words else 1
    html = "<div style='display:flex;flex-wrap:wrap;gap:8px;margin-top:8px;'>"
    for word, weight in top_words:
        alpha = 0.3 + 0.7 * (weight / max_w)
        html += (
            f"<span style='background:rgba(245,245,240,{alpha:.2f});color:#0a0a0a;"
            f"padding:4px 10px;border-radius:4px;font-family:monospace;font-size:.8rem'>"
            f"{word} <b>({weight:.3f})</b></span>"
        )
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)


# ── Session state defaults ─────────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []
if "feedback" not in st.session_state:
    st.session_state.feedback = []
if "api_key" not in st.session_state:
    st.session_state.api_key = ""

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Settings")

    conf_threshold = st.slider(
        "Confidence alert threshold (%)",
        min_value=50, max_value=90, value=70, step=5,
        help="Warn when model confidence is below this level.",
    )

    st.divider()
    st.subheader("🔑 API Key")
    api_key_input = st.text_input(
        "API Key (optional)",
        value=st.session_state.api_key,
        type="password",
        help="Set an API key to protect the /predict endpoint (configure in api.py).",
    )
    if api_key_input != st.session_state.api_key:
        st.session_state.api_key = api_key_input
        st.success("API key saved for this session.")

    st.divider()
    st.subheader("📚 Source Credibility DB")
    st.markdown(f"✅ **{len(CREDIBLE_SOURCES)}** credible sources tracked")
    st.markdown(f"🚨 **{len(UNRELIABLE_SOURCES)}** unreliable sources tracked")

    st.divider()
    st.caption("VERITAS — Fake News Detector\nModel accuracy: ~98%")

# ── Tabs ───────────────────────────────────────────────────────────────────────
tabs = st.tabs([
    "🔍 Analyze Text",
    "🌐 Analyze URL",
    "📊 Batch Analysis",
    "📈 History & Dashboard",
    "💬 Feedback",
])

# ════════════════════════════════════════════════════════════════════════════════
# TAB 1 — ANALYZE TEXT
# ════════════════════════════════════════════════════════════════════════════════
with tabs[0]:
    st.header("🔍 Analyze Text")
    st.caption("Paste any news article or headline below.")

    text_input = st.text_area(
        "News text",
        height=200,
        placeholder="Paste a news article, headline, or any text here…",
        label_visibility="collapsed",
    )

    col1, col2 = st.columns([1, 5])
    analyze_btn = col1.button("Analyze", type="primary", use_container_width=True)
    col2.empty()

    if analyze_btn:
        if not text_input.strip():
            st.error("Please enter some text.")
        else:
            with st.spinner("Analyzing…"):
                result = predict(text_input)

            lang = detect_language(text_input)
            if lang != "en":
                st.warning(
                    f"🌐 Detected language: **{lang}**. This model is trained on English — accuracy may be reduced.",
                    icon="🌐",
                )

            confidence_alert(result["confidence"], conf_threshold)
            render_verdict_badge(result["label"], result["confidence"])

            c1, c2, c3 = st.columns(3)
            c1.metric("Verdict", result["label"])
            c2.metric("Confidence", f"{result['confidence']:.1f}%")
            c3.metric("Raw Prob (REAL)", f"{result['probability']:.4f}")

            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=result["confidence"],
                number={"suffix": "%"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#c8f7d0" if result["label"] == "REAL" else "#f7c8c8"},
                    "bgcolor": "#1a1a1a",
                    "bordercolor": "#333",
                },
                title={"text": "Confidence"},
            ))
            fig.update_layout(paper_bgcolor="#0a0a0a", font_color="#f5f5f0", height=200, margin=dict(t=40, b=0))
            st.plotly_chart(fig, use_container_width=True)

            with st.expander("🔑 Top influencing words"):
                top_words = get_top_words(result["vec"])
                render_word_highlights(top_words)

            add_to_history({
                "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "source": "text",
                "label": result["label"],
                "confidence": result["confidence"],
                "probability": result["probability"],
                "snippet": text_input[:120].replace("\n", " "),
                "lang": lang,
            })

# ════════════════════════════════════════════════════════════════════════════════
# TAB 2 — ANALYZE URL
# ════════════════════════════════════════════════════════════════════════════════
with tabs[1]:
    st.header("🌐 Analyze URL")
    st.caption("Paste a news article URL and we'll extract & analyze the text automatically.")

    url_input = st.text_input(
        "Article URL",
        placeholder="https://www.example.com/news-article",
        label_visibility="collapsed",
    )

    url_btn = st.button("Fetch & Analyze", type="primary")

    if url_btn:
        if not url_input.strip():
            st.error("Please enter a URL.")
        else:
            domain = get_domain(url_input)

            src_status, src_msg = check_source(domain)
            if src_status == "credible":
                st.success(src_msg)
            elif src_status == "unreliable":
                st.error(src_msg)
            else:
                st.info(src_msg)

            with st.spinner("Fetching article…"):
                article_text, err = extract_url_text(url_input)

            if err:
                st.error(f"Could not extract text: {err}")
            else:
                with st.expander("📄 Extracted text preview"):
                    st.write(article_text[:1500] + ("…" if len(article_text) > 1500 else ""))

                with st.spinner("Analyzing…"):
                    result = predict(article_text)

                lang = detect_language(article_text)
                if lang != "en":
                    st.warning(f"🌐 Detected language: **{lang}**. Model is English-trained.")

                confidence_alert(result["confidence"], conf_threshold)
                render_verdict_badge(result["label"], result["confidence"])

                c1, c2, c3 = st.columns(3)
                c1.metric("Verdict", result["label"])
                c2.metric("Confidence", f"{result['confidence']:.1f}%")
                c3.metric("Raw Prob (REAL)", f"{result['probability']:.4f}")

                with st.expander("🔑 Top influencing words"):
                    render_word_highlights(get_top_words(result["vec"]))

                add_to_history({
                    "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "source": domain or "url",
                    "label": result["label"],
                    "confidence": result["confidence"],
                    "probability": result["probability"],
                    "snippet": (article_text[:120]).replace("\n", " "),
                    "lang": lang,
                })

# ════════════════════════════════════════════════════════════════════════════════
# TAB 3 — BATCH ANALYSIS
# ════════════════════════════════════════════════════════════════════════════════
with tabs[2]:
    st.header("📊 Batch Analysis")
    st.caption("Upload a CSV with a `text` column. Results will be downloadable.")

    st.markdown(
        "**CSV format:** one column named `text`, one article per row. "
        "Optional columns: `id`, `title`, `source`."
    )

    uploaded = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded:
        try:
            df_in = pd.read_csv(uploaded)
        except Exception as e:
            st.error(f"Could not read CSV: {e}")
            df_in = None

        if df_in is not None:
            if "text" not in df_in.columns:
                st.error("CSV must have a column named `text`.")
            else:
                st.info(f"Found **{len(df_in)}** rows. Starting analysis…")
                progress = st.progress(0)
                results = []
                for i, row in df_in.iterrows():
                    text_val = str(row["text"])
                    res = predict(text_val)
                    results.append({
                        "label": res["label"],
                        "confidence": res["confidence"],
                        "probability": res["probability"],
                        "language": detect_language(text_val),
                    })
                    progress.progress((i + 1) / len(df_in))

                df_out = df_in.copy()
                df_out["label"] = [r["label"] for r in results]
                df_out["confidence"] = [r["confidence"] for r in results]
                df_out["probability"] = [r["probability"] for r in results]
                df_out["language"] = [r["language"] for r in results]

                progress.empty()
                st.success(f"✅ Analysis complete for {len(df_out)} articles.")

                fake_count = (df_out["label"] == "FAKE").sum()
                real_count = (df_out["label"] == "REAL").sum()
                ca, cb, cc = st.columns(3)
                ca.metric("Total", len(df_out))
                cb.metric("FAKE", fake_count)
                cc.metric("REAL", real_count)

                fig_pie = px.pie(
                    values=[fake_count, real_count],
                    names=["FAKE", "REAL"],
                    color_discrete_sequence=["#f7c8c8", "#c8f7d0"],
                    title="Batch Results Distribution",
                )
                fig_pie.update_layout(paper_bgcolor="#0a0a0a", font_color="#f5f5f0")
                st.plotly_chart(fig_pie, use_container_width=True)

                st.dataframe(df_out, use_container_width=True)

                csv_buf = io.StringIO()
                df_out.to_csv(csv_buf, index=False)
                st.download_button(
                    "⬇️ Download Results CSV",
                    data=csv_buf.getvalue(),
                    file_name="veritas_batch_results.csv",
                    mime="text/csv",
                )

                for _, row in df_out.iterrows():
                    add_to_history({
                        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "source": "batch",
                        "label": row["label"],
                        "confidence": row["confidence"],
                        "probability": row["probability"],
                        "snippet": str(row["text"])[:80],
                        "lang": row["language"],
                    })

# ════════════════════════════════════════════════════════════════════════════════
# TAB 4 — HISTORY & DASHBOARD
# ════════════════════════════════════════════════════════════════════════════════
with tabs[3]:
    st.header("📈 History & Dashboard")

    history = st.session_state.history
    if not history:
        st.info("No analysis history yet. Start analyzing articles in the other tabs!")
    else:
        df_hist = pd.DataFrame(history)

        total = len(df_hist)
        fake_c = (df_hist["label"] == "FAKE").sum()
        real_c = (df_hist["label"] == "REAL").sum()
        avg_conf = df_hist["confidence"].mean()

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Analyzed", total)
        c2.metric("FAKE", fake_c)
        c3.metric("REAL", real_c)
        c4.metric("Avg Confidence", f"{avg_conf:.1f}%")

        col_a, col_b = st.columns(2)
        with col_a:
            fig1 = px.pie(
                values=[fake_c, real_c],
                names=["FAKE", "REAL"],
                color_discrete_sequence=["#f7c8c8", "#c8f7d0"],
                title="Label Distribution",
            )
            fig1.update_layout(paper_bgcolor="#0a0a0a", font_color="#f5f5f0")
            st.plotly_chart(fig1, use_container_width=True)

        with col_b:
            fig2 = px.histogram(
                df_hist,
                x="confidence",
                nbins=20,
                color="label",
                color_discrete_map={"FAKE": "#f7c8c8", "REAL": "#c8f7d0"},
                title="Confidence Distribution",
            )
            fig2.update_layout(paper_bgcolor="#0a0a0a", font_color="#f5f5f0", bargap=0.05)
            st.plotly_chart(fig2, use_container_width=True)

        st.subheader("Analysis Log")
        display_cols = ["time", "source", "label", "confidence", "probability", "lang", "snippet"]
        display_cols = [c for c in display_cols if c in df_hist.columns]
        st.dataframe(df_hist[display_cols], use_container_width=True)

        csv_buf = io.StringIO()
        df_hist.to_csv(csv_buf, index=False)
        st.download_button(
            "⬇️ Export History CSV",
            data=csv_buf.getvalue(),
            file_name="veritas_history.csv",
            mime="text/csv",
        )

        if st.button("🗑️ Clear History", type="secondary"):
            st.session_state.history = []
            st.rerun()

# ════════════════════════════════════════════════════════════════════════════════
# TAB 5 — FEEDBACK
# ════════════════════════════════════════════════════════════════════════════════
with tabs[4]:
    st.header("💬 Feedback")
    st.caption(
        "Help improve the model. If you believe a prediction was wrong, report it here. "
        "Feedback is collected to retrain and improve future model versions."
    )

    with st.form("feedback_form"):
        fb_text = st.text_area(
            "Article text (paste the text you analyzed)",
            height=150,
            placeholder="Paste the article text here…",
        )
        fb_model_pred = st.selectbox("What did the model predict?", ["FAKE", "REAL"])
        fb_correct_label = st.selectbox("What is the correct label?", ["REAL", "FAKE"])
        fb_note = st.text_input("Additional notes (optional)")
        submitted = st.form_submit_button("Submit Feedback", type="primary")

    if submitted:
        if not fb_text.strip():
            st.error("Please paste the article text.")
        elif fb_model_pred == fb_correct_label:
            st.info("Great — the model prediction was correct! No correction needed.")
        else:
            entry = {
                "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "text_snippet": fb_text[:200],
                "model_predicted": fb_model_pred,
                "correct_label": fb_correct_label,
                "note": fb_note,
            }
            st.session_state.feedback.append(entry)
            st.success("✅ Thank you! Your feedback has been recorded.")

    if st.session_state.feedback:
        st.subheader("Submitted Feedback This Session")
        df_fb = pd.DataFrame(st.session_state.feedback)
        st.dataframe(df_fb, use_container_width=True)

        csv_buf = io.StringIO()
        df_fb.to_csv(csv_buf, index=False)
        st.download_button(
            "⬇️ Export Feedback CSV",
            data=csv_buf.getvalue(),
            file_name="veritas_feedback.csv",
            mime="text/csv",
        )
