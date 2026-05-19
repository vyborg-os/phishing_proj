import os
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import streamlit as st


EMAIL_RF_PATH = "email_random_forest.pkl"
EMAIL_VECTORIZER_PATH = "email_tfidf_vectorizer.pkl"
URL_RF_PATH = "url_random_forest.pkl"
URL_VECTORIZER_PATH = "url_tfidf_vectorizer.pkl"


def _load_pickle(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing file: {path}")
    return joblib.load(path)


@st.cache_resource
def load_artifacts():
    return {
        "email": {
            "model": _load_pickle(EMAIL_RF_PATH),
            "vectorizer": _load_pickle(EMAIL_VECTORIZER_PATH),
        },
        "url": {
            "model": _load_pickle(URL_RF_PATH),
            "vectorizer": _load_pickle(URL_VECTORIZER_PATH),
        },
    }


def _predict_proba(text: str, artifacts: dict) -> float:
    model = artifacts["model"]
    vectorizer = artifacts["vectorizer"]

    X = vectorizer.transform([text])

    if hasattr(model, "predict_proba"):
        proba = float(model.predict_proba(X)[0, 1])
        return proba

    pred = int(model.predict(X)[0])
    return float(pred)


def _local_terms(text: str, artifacts: dict, top_k: int = 12) -> pd.DataFrame:
    model = artifacts["model"]
    vectorizer = artifacts["vectorizer"]

    if not hasattr(model, "feature_importances_"):
        return pd.DataFrame(columns=["term", "score", "tfidf", "importance"])

    X = vectorizer.transform([text])
    x_row = X.tocoo()

    if x_row.nnz == 0:
        return pd.DataFrame(columns=["term", "score", "tfidf", "importance"])

    importances = np.asarray(model.feature_importances_, dtype=float)
    cols = x_row.col
    tfidf_vals = x_row.data
    local_scores = tfidf_vals * importances[cols]

    if local_scores.size == 0:
        return pd.DataFrame(columns=["term", "score", "tfidf", "importance"])

    top_idx = np.argsort(local_scores)[-top_k:][::-1]
    feature_names = vectorizer.get_feature_names_out()

    rows = []
    for i in top_idx:
        col = int(cols[i])
        rows.append(
            {
                "term": str(feature_names[col]),
                "score": float(local_scores[i]),
                "tfidf": float(tfidf_vals[i]),
                "importance": float(importances[col]),
            }
        )

    return pd.DataFrame(rows)


def _render_result(mode: str, text: str, proba: float, threshold: float):
    is_phishing = proba >= threshold

    left, right = st.columns([1, 1])
    with left:
        st.subheader("Result")
        if is_phishing:
            st.error("Phishing detected")
        else:
            st.success("Legitimate")

        st.metric("Phishing probability", f"{proba:.3f}")
        st.progress(min(max(proba, 0.0), 1.0))

        st.caption(
            f"Decision threshold: {threshold:.2f}. "
            f"Mode: {mode.upper()}. "
            f"Saved models: Random Forest + TF-IDF."
        )

    with right:
        st.subheader("Input preview")
        if mode == "url":
            st.code(text.strip(), language="text")
        else:
            preview = text.strip()
            st.code(preview[:2000] + ("\n…" if len(preview) > 2000 else ""), language="text")


def _add_history(mode: str, text: str, proba: float, threshold: float):
    if "history" not in st.session_state:
        st.session_state.history = []

    st.session_state.history.insert(
        0,
        {
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "mode": mode,
            "prob_phishing": round(float(proba), 4),
            "label": "phishing" if proba >= threshold else "legitimate",
            "snippet": (text.strip().replace("\n", " ")[:120] + ("…" if len(text.strip()) > 120 else "")),
        },
    )


def main():
    st.set_page_config(
        page_title="Phishing AI Detector",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(
        """
        <style>
          .block-container { padding-top: 1.2rem; }
          div[data-testid="stMetricValue"] { font-size: 2rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("Phishing AI Detector")
    st.caption("Test emails and URLs using your trained baseline models (TF-IDF + Random Forest).")

    with st.sidebar:
        st.header("Settings")
        threshold = st.slider("Phishing threshold", 0.0, 1.0, 0.5, 0.01)
        show_explanation = st.checkbox("Show token contribution explanation", value=True)
        top_k = st.slider("Top tokens", 5, 30, 12, 1, disabled=not show_explanation)
        st.divider()
        st.write("Artifacts expected in project folder:")
        st.code(
            "\n".join(
                [
                    EMAIL_RF_PATH,
                    EMAIL_VECTORIZER_PATH,
                    URL_RF_PATH,
                    URL_VECTORIZER_PATH,
                ]
            )
        )

    try:
        artifacts = load_artifacts()
    except Exception as e:
        st.error(f"Failed to load model artifacts: {e}")
        st.stop()

    tab_email, tab_url, tab_history = st.tabs(["Email", "URL", "History"])

    with tab_email:
        st.subheader("Analyze an email")
        c1, c2 = st.columns([3, 2])
        with c1:
            default_email = st.session_state.get("email_input", "")
            email_text = st.text_area(
                "Paste email content",
                value=default_email,
                height=220,
                placeholder="Paste the email body here…",
            )
        with c2:
            uploaded = st.file_uploader("Upload .txt email", type=["txt"])
            if uploaded is not None:
                try:
                    email_text = uploaded.read().decode("utf-8", errors="replace")
                    st.session_state.email_input = email_text
                    st.success("Loaded file into the input box.")
                except Exception as e:
                    st.error(f"Failed to read file: {e}")

            st.write("Examples")
            if st.button("Load phishing example", use_container_width=True, key="ex_phish"):
                st.session_state.email_input = "URGENT: Your account will be suspended. Verify immediately at http://example.com/login"
                st.rerun()
            if st.button("Load safe example", use_container_width=True, key="ex_safe"):
                st.session_state.email_input = "Hi team, here are the meeting notes from today. Please review and send feedback." 
                st.rerun()

        analyze = st.button("Analyze email", type="primary")
        if analyze:
            if not email_text or not email_text.strip():
                st.warning("Please paste an email first.")
            else:
                proba = _predict_proba(email_text, artifacts["email"])
                _render_result("email", email_text, proba, threshold)
                _add_history("email", email_text, proba, threshold)

                if show_explanation:
                    st.subheader("Explanation (heuristic)")
                    df_terms = _local_terms(email_text, artifacts["email"], top_k=top_k)
                    if df_terms.empty:
                        st.info("No token contributions available for this input.")
                    else:
                        st.dataframe(df_terms, use_container_width=True, hide_index=True)
                        st.bar_chart(df_terms.set_index("term")["score"], height=280)

    with tab_url:
        st.subheader("Analyze a URL")
        url = st.text_input(
            "Enter URL",
            value=st.session_state.get("url_input", ""),
            placeholder="https://example.com/login",
        )

        c1, c2, c3 = st.columns([1, 1, 2])
        with c1:
            if st.button("Example: suspicious", use_container_width=True):
                st.session_state.url_input = "http://secure-paypal.example.com/login/verify"
                st.rerun()
        with c2:
            if st.button("Example: safe", use_container_width=True):
                st.session_state.url_input = "https://www.paypal.com/"
                st.rerun()

        analyze_url = st.button("Analyze URL", type="primary")
        if analyze_url:
            if not url or not url.strip():
                st.warning("Please enter a URL first.")
            else:
                proba = _predict_proba(url.strip(), artifacts["url"])
                _render_result("url", url.strip(), proba, threshold)
                _add_history("url", url.strip(), proba, threshold)

                if show_explanation:
                    st.subheader("Explanation (heuristic)")
                    df_terms = _local_terms(url.strip(), artifacts["url"], top_k=top_k)
                    if df_terms.empty:
                        st.info("No token contributions available for this input.")
                    else:
                        st.dataframe(df_terms, use_container_width=True, hide_index=True)
                        st.bar_chart(df_terms.set_index("term")["score"], height=280)

    with tab_history:
        st.subheader("Recent analyses")
        if "history" not in st.session_state or len(st.session_state.history) == 0:
            st.info("No analyses yet.")
        else:
            st.dataframe(pd.DataFrame(st.session_state.history), use_container_width=True, hide_index=True)
            if st.button("Clear history"):
                st.session_state.history = []
                st.rerun()


if __name__ == "__main__":
    main()
