import re
import string
import joblib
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


@st.cache_resource
def load_artifacts():
    vectorizer = joblib.load("tfidf_vectorizer.pkl")
    model = joblib.load("spam_classifier_model.pkl")
    return vectorizer, model


st.set_page_config(page_title="SMS Spam Classifier", page_icon="📱")
st.title("📱 SMS Spam Classifier")

vectorizer, model = load_artifacts()

sms_input = st.text_area("Enter your SMS text:", height=120)

if st.button("Predict"):
    if not sms_input.strip():
        st.warning("Please enter an SMS message first.")
    else:
        cleaned = preprocess(sms_input)
        vectorized = vectorizer.transform([cleaned])
        prediction = model.predict(vectorized)[0]
        probability = model.predict_proba(vectorized)[0][prediction]

        if prediction == 1:
            st.error(f"🚨 **SPAM** (Confidence: {probability * 100:.2f}%)")
        else:
            st.success(f"✅ **HAM (Not Spam)** (Confidence: {probability * 100:.2f}%)")
