import json
import os
import re
import string
import joblib
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


def simple_lemmatize(word: str) -> str:
    if len(word) <= 3:
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("ing") and len(word) > 5:
        base = word[:-3]
        if len(base) >= 2 and base[-1] == base[-2]:
            base = base[:-1]
        return base
    if word.endswith("ed") and len(word) > 4:
        base = word[:-2]
        if len(base) >= 2 and base[-1] == base[-2]:
            base = base[:-1]
        return base
    if word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def preprocess(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", " url ", text)
    text = re.sub(r"\d+", " num ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = [
        simple_lemmatize(word)
        for word in text.split()
        if word not in ENGLISH_STOP_WORDS
    ]
    return " ".join(tokens)


def char_clean(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", " url ", text)
    return re.sub(r"\s+", " ", text).strip()


@st.cache_resource
def load_artifacts():
    vectorizer = joblib.load("tfidf_vectorizer.pkl")
    model = joblib.load("spam_classifier_model.pkl")
    metrics = None
    if os.path.exists("model_metrics.json"):
        with open("model_metrics.json", "r", encoding="utf-8") as f:
            metrics = json.load(f)
    return vectorizer, model, metrics


def get_top_triggers(vectorizer, model, text: str, top_n: int = 6):
    vec = vectorizer.transform([text])
    feature_names = vectorizer.get_feature_names_out()
    nonzero_indices = vec.nonzero()[1]
    if len(nonzero_indices) == 0:
        return []

    # Extract linear weights if available (LogisticRegression or Calibrated LinearSVC)
    if hasattr(model, "coef_"):
        weights = model.coef_[0]
    elif hasattr(model, "calibrated_classifiers_"):
        weights = sum(
            c.estimator.coef_[0] for c in model.calibrated_classifiers_
        ) / len(model.calibrated_classifiers_)
    elif hasattr(model, "feature_log_prob_"):
        weights = model.feature_log_prob_[1] - model.feature_log_prob_[0]
    else:
        return []

    scored = []
    for idx in nonzero_indices:
        raw_name = feature_names[idx]
        clean_name = raw_name.replace("word_tfidf__", "[Word] ").replace("char_tfidf__", "[Char] ")
        impact = float(vec[0, idx] * weights[idx])
        scored.append((clean_name, impact))

    scored.sort(key=lambda x: abs(x[1]), reverse=True)
    return scored[:top_n]


st.set_page_config(page_title="SMS Spam Classifier", page_icon="📱", layout="centered")
st.title("📱 Intelligent SMS Spam Classifier")
st.caption("Powered by Word + Character N-Gram TF-IDF to detect standard and obfuscated spam.")

vectorizer, model, metrics_data = load_artifacts()

if "sms_box" not in st.session_state:
    st.session_state.sms_box = ""

tab_classify, tab_metrics = st.tabs(["🔍 Live Classifier", "📊 Model Performance"])

with tab_classify:
    st.markdown("**Quick Test Samples:**")
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("🚨 Classic Spam", use_container_width=True):
            st.session_state.sms_box = (
                "URGENT! You have won a FREE £1,000 cash prize. Call 09061701461 now to claim!"
            )
    with col2:
        if st.button("🕵️ Obfuscated Spam", use_container_width=True):
            st.session_state.sms_box = (
                "C0ngrats w1nner! Claim ur fr33 iPhone reward now at http://bit.ly"
            )
    with col3:
        if st.button("✅ Normal Ham", use_container_width=True):
            st.session_state.sms_box = (
                "Hey, are we still meeting at the library at 5 pm for the project review?"
            )

    sms_input = st.text_area("Enter your SMS text:", key="sms_box", height=120)

    if st.button("Predict", type="primary"):
        if not sms_input.strip():
            st.warning("Please enter or select an SMS message first.")
        else:
            vectorized = vectorizer.transform([sms_input])
            prediction = model.predict(vectorized)[0]
            probs = model.predict_proba(vectorized)[0]
            spam_prob = float(probs[1])

            if prediction == 1:
                st.error(f"🚨 **SPAM DETECTED** (Spam Probability: {spam_prob * 100:.2f}%)")
            else:
                st.success(f"✅ **HAM — Safe Message** (Spam Probability: {spam_prob * 100:.2f}%)")

            st.progress(spam_prob)

            triggers = get_top_triggers(vectorizer, model, sms_input)
            if triggers:
                st.markdown("#### 🔎 Key Signal Features Detected")
                trigger_df = pd.DataFrame(
                    [
                        {
                            "Feature": name,
                            "Direction": "🚨 Pushes toward Spam" if score > 0 else "✅ Pushes toward Ham",
                            "Impact Score": round(score, 4),
                        }
                        for name, score in triggers
                    ]
                )
                st.dataframe(trigger_df, use_container_width=True, hide_index=True)

with tab_metrics:
    if metrics_data:
        st.subheader(f"Active Model: {metrics_data['best_model']}")
        df_metrics = pd.DataFrame(metrics_data["models"]).T
        st.dataframe(df_metrics, use_container_width=True)
        st.bar_chart(df_metrics[["Accuracy", "Precision", "Recall", "F1-Score"]])
    else:
        st.info("Run `py train_model.py` first to generate `model_metrics.json`.")
