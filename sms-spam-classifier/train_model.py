import json
import re
import string
import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC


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
    # Keep alphanumeric leetspeak intact (e.g., fr33, w1nner) for char n-grams
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", " url ", text)
    return re.sub(r"\s+", " ", text).strip()


def main():
    df = pd.read_csv(
        "SMSSpamCollection",
        sep="\t",
        names=["label", "message"],
        encoding="utf-8",
    )
    df["target"] = df["label"].map({"ham": 0, "spam": 1})

    X_train, X_test, y_train, y_test = train_test_split(
        df["message"],
        df["target"],
        test_size=0.2,
        random_state=42,
        stratify=df["target"],
    )

    # Combine word-level features + character n-grams to catch obfuscated spam
    vectorizer = FeatureUnion(
        [
            (
                "word_tfidf",
                TfidfVectorizer(
                    preprocessor=preprocess,
                    ngram_range=(1, 2),
                    max_features=3500,
                ),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    preprocessor=char_clean,
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    max_features=4500,
                ),
            ),
        ]
    )

    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    candidates = {
        "Multinomial Naive Bayes": MultinomialNB(alpha=0.5),
        "Logistic Regression": LogisticRegression(max_iter=1000, C=2.0),
        "Linear SVM (Calibrated)": CalibratedClassifierCV(LinearSVC(C=1.0, random_state=42)),
    }

    results = {}
    best_model = None
    best_name = ""
    best_f1 = -1.0

    print("Model Comparison (Word + Char N-Gram TF-IDF):")
    print("-" * 62)

    for name, clf in candidates.items():
        clf.fit(X_train_vec, y_train)
        y_pred = clf.predict(X_test_vec)

        metrics = {
            "Accuracy": round(accuracy_score(y_test, y_pred) * 100, 2),
            "Precision": round(precision_score(y_test, y_pred) * 100, 2),
            "Recall": round(recall_score(y_test, y_pred) * 100, 2),
            "F1-Score": round(f1_score(y_test, y_pred) * 100, 2),
        }
        results[name] = metrics
        print(
            f"{name:25s} | Acc: {metrics['Accuracy']}% | "
            f"Prec: {metrics['Precision']}% | Rec: {metrics['Recall']}% | F1: {metrics['F1-Score']}%"
        )

        if metrics["F1-Score"] > best_f1:
            best_f1 = metrics["F1-Score"]
            best_model = clf
            best_name = name

    print("-" * 62)
    print(f"Selected Best Model: {best_name} (F1-Score: {best_f1}%)")

    joblib.dump(vectorizer, "tfidf_vectorizer.pkl")
    joblib.dump(best_model, "spam_classifier_model.pkl")

    with open("model_metrics.json", "w", encoding="utf-8") as f:
        json.dump({"best_model": best_name, "models": results}, f, indent=2)

    print("Saved 'tfidf_vectorizer.pkl', 'spam_classifier_model.pkl', and 'model_metrics.json'.")


if __name__ == "__main__":
    main()
